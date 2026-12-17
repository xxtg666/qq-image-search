from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

SIGLIP_PRESETS: list[dict[str, Any]] = [
    {
        "id": "google/siglip2-so400m-patch14-384",
        "name": "SigLIP 2 SO400M (384px) · 推荐旗舰",
        "size_gb": 4.3,
        "vram_gb": 2.2,
        "desc": "中英多语言画面理解最强，适合 6GB+ 显存 NVIDIA GPU。",
        "hf_url": "https://huggingface.co/google/siglip2-so400m-patch14-384/resolve/main/model.safetensors",
        "mirror_url": "https://hf-mirror.com/google/siglip2-so400m-patch14-384/resolve/main/model.safetensors",
    },
    {
        "id": "google/siglip2-base-patch16-384",
        "name": "SigLIP 2 Base (384px) · 轻量高速",
        "size_gb": 1.5,
        "vram_gb": 1.0,
        "desc": "下载体积小 3 倍、建索引快 2.5 倍，适合 4GB 显存或纯 CPU 用户。",
        "hf_url": "https://huggingface.co/google/siglip2-base-patch16-384/resolve/main/model.safetensors",
        "mirror_url": "https://hf-mirror.com/google/siglip2-base-patch16-384/resolve/main/model.safetensors",
    },
]

OCR_DOWNLOAD_LINKS: dict[str, list[dict[str, str]]] = {
    "PPOCRV6": [
        {
            "filename": "PP-OCRv6_det_small.onnx",
            "url": "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
        },
        {
            "filename": "PP-OCRv6_rec_small.onnx",
            "url": "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
        },
    ]
}


@dataclass
class QQSource:
    name: str
    label: str
    path: Path
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "path": str(self.path),
            "enabled": self.enabled,
        }


@dataclass
class AppConfig:
    qq_sources: list[QQSource] = field(default_factory=list)
    data_dir: Path = PROJECT_ROOT / "data"
    host: str = "127.0.0.1"
    port: int = 8765
    siglip_model: str = "google/siglip2-so400m-patch14-384"
    hf_endpoint: str = ""
    ocr_version: str = "PPOCRV6"
    ocr_workers: int = 6
    embed_batch_size: int = 32
    index_chunk_size: int = 200
    auto_start_indexing: bool = True
    watch_realtime: bool = True
    default_search_mode: str = "hybrid"
    setup_completed: bool = False
    config_path: Path = DEFAULT_CONFIG_PATH

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def clipboard_cache_dir(self) -> Path:
        return self.data_dir / "clipboard_cache"

    @property
    def thumb_cache_dir(self) -> Path:
        return self.data_dir / "web_thumbs"

    @property
    def needs_setup(self) -> bool:
        if self.setup_completed and any(s.enabled and s.path.exists() for s in self.qq_sources):
            return False
        return not any(s.enabled and s.path.exists() for s in self.qq_sources)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.clipboard_cache_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_cache_dir.mkdir(parents=True, exist_ok=True)
        (PROJECT_ROOT / "models" / "rapidocr").mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        try:
            rel_data = str(self.data_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            rel_data = str(self.data_dir)
        return {
            "qq_sources": [s.to_dict() for s in self.qq_sources],
            "data_dir": rel_data,
            "host": self.host,
            "port": self.port,
            "siglip_model": self.siglip_model,
            "hf_endpoint": self.hf_endpoint,
            "ocr_version": self.ocr_version,
            "ocr_workers": self.ocr_workers,
            "embed_batch_size": self.embed_batch_size,
            "index_chunk_size": self.index_chunk_size,
            "auto_start_indexing": self.auto_start_indexing,
            "watch_realtime": self.watch_realtime,
            "default_search_mode": self.default_search_mode,
            "setup_completed": self.setup_completed,
        }


def save_config(cfg: AppConfig, config_path: Path | None = None) -> Path:
    target = config_path or cfg.config_path or DEFAULT_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    cfg.config_path = target
    return target


def load_config(config_path: Path | None = None) -> AppConfig:
    path = config_path or Path(os.environ.get("QQ_SEARCH_CONFIG", DEFAULT_CONFIG_PATH))
    if not path.exists():
        # First launch on a fresh GitHub clone: boot cleanly into Setup Wizard!
        cfg = AppConfig(config_path=path, setup_completed=False)
        cfg.ensure_dirs()
        return cfg

    raw = json.loads(path.read_text(encoding="utf-8"))

    sources: list[QQSource] = []
    for item in raw.get("qq_sources", []):
        p_str = (item.get("path") or "").strip()
        if not p_str:
            continue
        sources.append(
            QQSource(
                name=item.get("name", "pic"),
                label=item.get("label", item.get("name", "群聊图片")),
                path=Path(p_str),
                enabled=bool(item.get("enabled", True)),
            )
        )

    data_dir = Path(raw.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    # Existing configs that already have valid sources count as setup_completed unless explicitly false
    has_valid_src = any(s.enabled and s.path.exists() for s in sources)
    setup_done = bool(raw.get("setup_completed", has_valid_src))

    cfg = AppConfig(
        qq_sources=sources,
        data_dir=data_dir,
        host=raw.get("host", "127.0.0.1"),
        port=int(raw.get("port", 8765)),
        siglip_model=raw.get("siglip_model", "google/siglip2-so400m-patch14-384"),
        hf_endpoint=raw.get("hf_endpoint", ""),
        ocr_version=raw.get("ocr_version", "PPOCRV6"),
        ocr_workers=int(raw.get("ocr_workers", 6)),
        embed_batch_size=int(raw.get("embed_batch_size", 32)),
        index_chunk_size=int(raw.get("index_chunk_size", 200)),
        auto_start_indexing=bool(raw.get("auto_start_indexing", True)),
        watch_realtime=bool(raw.get("watch_realtime", True)),
        default_search_mode=raw.get("default_search_mode", "hybrid"),
        setup_completed=setup_done,
        config_path=path,
    )
    if cfg.hf_endpoint:
        os.environ["HF_ENDPOINT"] = cfg.hf_endpoint
    cfg.ensure_dirs()
    return cfg
