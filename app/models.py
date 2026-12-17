from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

# Disable hf-xet CAS client (unstable on high-latency/campus networks and lacks clean resume)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from PIL import Image

from .config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def _extract_feature_tensor(output: Any):
    """Handle both raw Tensor returns and BaseModelOutputWithPooling across transformers versions."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if pooler is not None:
        return pooler
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unexpected model feature output type: {type(output)}")


class SiglipEmbedder:
    """Multilingual SigLIP 2 image + text embedder with GPU acceleration."""

    def __init__(self, model_id: str = "google/siglip2-so400m-patch14-384") -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._model = None
        self._processor = None
        self._device: str = "cpu"
        self._dtype = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_info(self) -> str:
        return self._device

    def _resolve_model_source(self) -> tuple[str, bool]:
        """Resolve local model directory if available; returns (model_path_or_id, local_only)."""
        p = Path(self.model_id)
        if not p.is_absolute():
            candidate = PROJECT_ROOT / p
            if (candidate / "model.safetensors").is_file():
                return (str(candidate), True)
        elif (p / "model.safetensors").is_file():
            return (str(p), True)

        # Also check models/<repo_name> automatically (e.g. models/siglip2-so400m-patch14-384)
        short_name = self.model_id.split("/")[-1]
        local_dir = PROJECT_ROOT / "models" / short_name
        if (local_dir / "model.safetensors").is_file():
            return (str(local_dir), True)

        return (self.model_id, False)

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            import torch
            from transformers import AutoModel, AutoProcessor

            if torch.cuda.is_available():
                self._device = "cuda"
                # RTX 5070 (Blackwell) and Ampere+ natively accelerate bfloat16
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                torch.backends.cuda.matmul.allow_tf32 = True
            else:
                self._device = "cpu"
                self._dtype = torch.float32

            model_src, local_only = self._resolve_model_source()
            logger.info(
                "Loading SigLIP 2 model %s on %s (%s, local_only=%s)...",
                model_src,
                self._device,
                self._dtype,
                local_only,
            )
            last_exc: Exception | None = None
            attempts = 1 if local_only else 5
            for attempt in range(1, attempts + 1):
                try:
                    self._processor = AutoProcessor.from_pretrained(model_src, local_files_only=local_only)
                    try:
                        self._model = AutoModel.from_pretrained(
                            model_src, dtype=self._dtype, local_files_only=local_only
                        )
                    except TypeError:
                        self._model = AutoModel.from_pretrained(
                            model_src, torch_dtype=self._dtype, local_files_only=local_only
                        )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < attempts:
                        logger.warning(
                            "Model load/download attempt %d/%d failed (%s); resuming in 3s...",
                            attempt,
                            attempts,
                            exc,
                        )
                        time.sleep(3.0)
            if last_exc is not None:
                raise last_exc
            self._model.to(self._device)
            self._model.eval()
            self._loaded = True
            logger.info("SigLIP 2 model loaded on %s.", self._device)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single search query (Chinese, English, or mixed) into an L2-normalized float32 vector."""
        self.ensure_loaded()
        import torch

        cleaned = text.strip().lower()
        # SigLIP 2 models expect padding="max_length" and max_length=64 for optimal retrieval
        inputs = self._processor(
            text=[cleaned],
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        )
        model_inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with self._lock, torch.inference_mode():
            out = self._model.get_text_features(**model_inputs)
            feats = _extract_feature_tensor(out).float()
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            vec = feats[0].cpu().numpy().astype(np.float32)
        return vec

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Encode a batch of RGB PIL images into L2-normalized float32 vectors of shape (N, D)."""
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        self.ensure_loaded()
        import torch

        inputs = self._processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self._device, dtype=self._dtype)

        with self._lock, torch.inference_mode():
            out = self._model.get_image_features(pixel_values=pixel_values)
            feats = _extract_feature_tensor(out).float()
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            vecs = feats.cpu().numpy().astype(np.float32)
        return vecs


class OcrEngine:
    """Thread-local RapidOCR wrapper supporting PP-OCRv5 / PP-OCRv4."""

    def __init__(self, ocr_version: str = "PPOCRV5", min_score: float = 0.52) -> None:
        self.ocr_version = ocr_version
        self.min_score = min_score
        self._tls = threading.local()
        self._init_lock = threading.Lock()
        self._warmed = False

    def _create_instance(self):
        from rapidocr import RapidOCR

        params: dict[str, Any] = {
            "Global.use_cls": False,
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        try:
            from rapidocr import EngineType, ModelType, OCRVersion

            ver_key = self.ocr_version.upper()
            ver_map = {
                "PPOCRV4": (OCRVersion.PPOCRV4, ModelType.MOBILE),
                "PPOCRV5": (OCRVersion.PPOCRV5, ModelType.MOBILE),
            }
            if hasattr(OCRVersion, "PPOCRV6") and hasattr(ModelType, "SMALL"):
                ver_map["PPOCRV6"] = (OCRVersion.PPOCRV6, ModelType.SMALL)

            ver, mtype = ver_map.get(ver_key, (OCRVersion.PPOCRV5, ModelType.MOBILE))
            params.update(
                {
                    "Det.engine_type": EngineType.ONNXRUNTIME,
                    "Rec.engine_type": EngineType.ONNXRUNTIME,
                    "Det.ocr_version": ver,
                    "Rec.ocr_version": ver,
                    "Det.model_type": mtype,
                    "Rec.model_type": mtype,
                    "Det.limit_type": "max",
                    "Det.limit_side_len": 960,
                    "Rec.rec_batch_num": 12,
                }
            )
            # Use local ONNX files in models/rapidocr/ if user manually placed them
            local_ocr_dir = PROJECT_ROOT / "models" / "rapidocr"
            local_det = local_ocr_dir / "PP-OCRv6_det_small.onnx"
            local_rec = local_ocr_dir / "PP-OCRv6_rec_small.onnx"
            if ver_key == "PPOCRV6" and local_det.is_file() and local_rec.is_file():
                params["Det.model_path"] = str(local_det)
                params["Rec.model_path"] = str(local_rec)
            return RapidOCR(params=params)
        except Exception as exc:
            logger.warning("Falling back to default RapidOCR config (%s)", exc)
            return RapidOCR(params={"Global.use_cls": False, "Global.log_level": "warning"})

    def _get_engine(self):
        eng = getattr(self._tls, "engine", None)
        if eng is None:
            # Serialize first initialization so model weights download once cleanly
            if not self._warmed:
                with self._init_lock:
                    eng = self._create_instance()
                    self._warmed = True
            else:
                eng = self._create_instance()
            self._tls.engine = eng
        return eng

    def warmup(self) -> None:
        """Ensure OCR models are downloaded and ready before spawning parallel worker threads."""
        self._get_engine()

    def recognize_pil(self, img: Image.Image) -> str:
        """Run OCR on a single RGB PIL Image and return cleaned newline-joined text."""
        w, h = img.size
        if w < 24 or h < 24:
            return ""

        # Cap huge screenshots at 1280px longest side for fast, sharp recognition
        max_side = max(w, h)
        if max_side > 1280:
            scale = 1280.0 / max_side
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        # RapidOCR expects BGR numpy array (OpenCV convention)
        bgr = arr[:, :, ::-1].copy()

        engine = self._get_engine()
        res = engine(bgr)
        if res is None:
            return ""

        lines: list[str] = []
        # rapidocr >= 2.x returns RapidOCROutput with .txts and .scores
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if txts is not None:
            if scores is None:
                scores = [1.0] * len(txts)
            for txt, sc in zip(txts, scores):
                t = (txt or "").strip()
                if t and float(sc) >= self.min_score:
                    lines.append(t)
        elif isinstance(res, tuple) and res and isinstance(res[0], list):
            # Legacy rapidocr_onnxruntime format: ([[box, text, score], ...], elapse)
            for item in res[0]:
                if len(item) >= 3:
                    t = str(item[1]).strip()
                    if t and float(item[2]) >= self.min_score:
                        lines.append(t)

        return "\n".join(lines)

    def recognize_frames(self, frames: list[Image.Image]) -> str:
        """Run OCR on 1..N frames (e.g., GIF keyframes) and deduplicate lines preserving order."""
        seen: set[str] = set()
        merged: list[str] = []
        for frame in frames:
            txt = self.recognize_pil(frame)
            if not txt:
                continue
            for line in txt.splitlines():
                norm = line.strip()
                if norm and norm.lower() not in seen:
                    seen.add(norm.lower())
                    merged.append(norm)
        return "\n".join(merged)
