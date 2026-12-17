from __future__ import annotations

import io
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .clipboard import copy_image_to_clipboard, reveal_in_explorer
from .config import (
    AppConfig,
    OCR_DOWNLOAD_LINKS,
    PROJECT_ROOT,
    QQSource,
    SIGLIP_PRESETS,
    load_config,
    save_config,
)
from .db import ImageDatabase
from .indexer import IndexerService
from .models import OcrEngine, SiglipEmbedder
from .qq_detect import detect_qq_accounts, resolve_user_input_path
from .scanner import MIME_BY_FORMAT, composite_alpha_smart, detect_header_info

logger = logging.getLogger(__name__)
WEB_DIR = PROJECT_ROOT / "web"


def _check_siglip_local_ready(model_id: str) -> dict[str, Any]:
    short = model_id.split("/")[-1]
    local_dir = PROJECT_ROOT / "models" / short
    weights = local_dir / "model.safetensors"
    if weights.is_file() and weights.stat().st_size > 100_000_000:
        return {
            "ready": True,
            "location": "local",
            "local_dir": str(local_dir),
            "size_mb": round(weights.stat().st_size / 1024 / 1024, 1),
        }

    # Check HuggingFace default cache
    hf_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cache_dir = hf_root / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if cache_dir.is_dir():
        for snap in cache_dir.iterdir():
            w = snap / "model.safetensors"
            if w.is_file() and w.stat().st_size > 100_000_000:
                return {
                    "ready": True,
                    "location": "hf_cache",
                    "local_dir": str(local_dir),
                    "size_mb": round(w.stat().st_size / 1024 / 1024, 1),
                }

    return {
        "ready": False,
        "location": "none",
        "local_dir": str(local_dir),
        "size_mb": 0.0,
    }


def _check_ocr_local_ready() -> dict[str, Any]:
    ocr_dir = PROJECT_ROOT / "models" / "rapidocr"
    det = ocr_dir / "PP-OCRv6_det_small.onnx"
    rec = ocr_dir / "PP-OCRv6_rec_small.onnx"
    ready = det.is_file() and rec.is_file()
    return {
        "ready": ready,
        "local_dir": str(ocr_dir),
        "det_exists": det.is_file(),
        "rec_exists": rec.is_file(),
    }


def _inspect_environment(cfg: AppConfig) -> dict[str, Any]:
    gpu_available = False
    gpu_name = ""
    vram_gb = 0.0
    torch_ver = ""
    try:
        import torch

        torch_ver = torch.__version__
        gpu_available = bool(torch.cuda.is_available())
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 1)
    except Exception:
        pass

    presets_out = []
    for preset in SIGLIP_PRESETS:
        info = _check_siglip_local_ready(preset["id"])
        presets_out.append({**preset, **info})

    current_siglip = _check_siglip_local_ready(cfg.siglip_model)
    ocr_info = _check_ocr_local_ready()

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch_ver,
        "cpu_count": os.cpu_count() or 4,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "recommended_model": (
            "google/siglip2-so400m-patch14-384"
            if (gpu_available and vram_gb >= 5.5)
            else "google/siglip2-base-patch16-384"
        ),
        "models_root": str(PROJECT_ROOT / "models"),
        "config_path": str(cfg.config_path),
        "current_siglip": current_siglip,
        "siglip_presets": presets_out,
        "ocr_local": ocr_info,
        "ocr_downloads": OCR_DOWNLOAD_LINKS,
    }


def _pick_folder_windows(title: str = "选择 QQ 图片目录（或 QQ 账号根目录）") -> str | None:
    """Open native Windows folder browser dialog using PowerShell WinForms."""
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$d.Description = '{title.replace(chr(39), '')}'; "
        "$d.UseDescriptionForTitle = $true; "
        "$d.ShowNewFolderButton = $false; "
        "$top = New-Object System.Windows.Forms.Form; $top.TopMost = $true; "
        "if ($d.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { "
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Write-Output $d.SelectedPath }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    out = (proc.stdout or "").strip()
    return out if out else None


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    db = ImageDatabase(cfg.db_path)
    embedder = SiglipEmbedder(cfg.siglip_model)
    ocr = OcrEngine(ocr_version=cfg.ocr_version)
    indexer = IndexerService(cfg, db, embedder, ocr)

    from .search import HybridSearchEngine

    search_engine = HybridSearchEngine(db, embedder)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not cfg.needs_setup:
            indexer.start(
                scan_first=True,
                start_indexing=cfg.auto_start_indexing,
                start_watcher=cfg.watch_realtime,
            )
        else:
            logger.info("First-run setup required; waiting for user to configure QQ folders in Web UI.")
        try:
            yield
        finally:
            indexer.stop()

    app = FastAPI(title="QQ 群图 & 表情包本地搜索", lifespan=lifespan)
    app.state.config = cfg
    app.state.db = db
    app.state.indexer = indexer
    app.state.search_engine = search_engine

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page():
        html_path = WEB_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Web UI not found</h1>", status_code=404)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        status = indexer.get_status()
        status["needs_setup"] = cfg.needs_setup
        status["default_search_mode"] = cfg.default_search_mode
        status["sources"] = [s.to_dict() for s in cfg.qq_sources]
        return status

    # -------------------- Settings & Setup Wizard APIs --------------------
    @app.get("/api/system/env")
    def api_system_env() -> dict[str, Any]:
        return _inspect_environment(cfg)

    @app.get("/api/system/detect-qq")
    def api_detect_qq() -> dict[str, Any]:
        accounts = detect_qq_accounts()
        return {"accounts": accounts, "count": len(accounts)}

    @app.post("/api/system/resolve-path")
    def api_resolve_path(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw_path = str(payload.get("path") or "")
        return resolve_user_input_path(raw_path)

    @app.post("/api/system/pick-folder")
    def api_pick_folder() -> dict[str, Any]:
        try:
            chosen = _pick_folder_windows()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"无法打开文件夹选择框: {exc}")
        if not chosen:
            return {"ok": False, "cancelled": True, "path": ""}
        resolved = resolve_user_input_path(chosen)
        return {"ok": True, "cancelled": False, "path": chosen, "resolved": resolved}

    @app.post("/api/system/open-folder")
    def api_open_folder(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        target_key = str(payload.get("target") or "")
        custom_path = str(payload.get("path") or "")

        if target_key == "models":
            folder = PROJECT_ROOT / "models"
        elif target_key == "siglip":
            short = str(payload.get("model_id") or cfg.siglip_model).split("/")[-1]
            folder = PROJECT_ROOT / "models" / short
        elif target_key == "rapidocr":
            folder = PROJECT_ROOT / "models" / "rapidocr"
        elif target_key == "data":
            folder = cfg.data_dir
        elif target_key == "source" and custom_path:
            # Allow opening only configured/existing directories
            folder = Path(custom_path)
            if not folder.is_dir():
                raise HTTPException(status_code=404, detail="目录不存在")
        else:
            raise HTTPException(status_code=400, detail="无效的目录目标")

        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(os.path.normpath(str(folder)))
        return {"ok": True, "path": str(folder)}

    @app.post("/api/system/clear-thumb-cache")
    def api_clear_thumb_cache() -> dict[str, Any]:
        removed = 0
        freed_bytes = 0
        if cfg.thumb_cache_dir.is_dir():
            for f in cfg.thumb_cache_dir.iterdir():
                if f.is_file():
                    try:
                        freed_bytes += f.stat().st_size
                        f.unlink()
                        removed += 1
                    except OSError:
                        pass
        return {"ok": True, "removed": removed, "freed_mb": round(freed_bytes / 1024 / 1024, 2)}

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return {
            "settings": cfg.to_dict(),
            "needs_setup": cfg.needs_setup,
            "model_loaded": embedder.is_loaded,
        }

    @app.post("/api/settings")
    def api_save_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        restart_reasons: list[str] = []
        sources_changed = False

        if "qq_sources" in payload and isinstance(payload["qq_sources"], list):
            new_sources: list[QQSource] = []
            seen_paths: set[str] = set()
            for item in payload["qq_sources"]:
                p_str = str(item.get("path") or "").strip()
                if not p_str:
                    continue
                norm = os.path.normcase(os.path.normpath(p_str))
                if norm in seen_paths:
                    continue
                seen_paths.add(norm)
                name = str(item.get("name") or "pic").strip()
                if name not in ("pic", "emoji"):
                    name = "emoji" if "emoji" in p_str.lower() else "pic"
                label = str(item.get("label") or ("群聊表情包" if name == "emoji" else "群聊图片")).strip()
                new_sources.append(
                    QQSource(
                        name=name,
                        label=label,
                        path=Path(p_str),
                        enabled=bool(item.get("enabled", True)),
                    )
                )
            old_sig = [(s.name, str(s.path), s.enabled) for s in cfg.qq_sources]
            new_sig = [(s.name, str(s.path), s.enabled) for s in new_sources]
            if old_sig != new_sig:
                sources_changed = True
                cfg.qq_sources = new_sources

        if "siglip_model" in payload:
            new_model = str(payload["siglip_model"] or "").strip()
            if new_model and new_model != cfg.siglip_model:
                cfg.siglip_model = new_model
                if embedder.is_loaded:
                    restart_reasons.append("已更换视觉模型（重启服务生效；若更换不同维度模型需重建索引）")
                else:
                    embedder.model_id = new_model

        if "hf_endpoint" in payload:
            ep = str(payload["hf_endpoint"] or "").strip().rstrip("/")
            cfg.hf_endpoint = ep
            if ep:
                os.environ["HF_ENDPOINT"] = ep
            else:
                os.environ.pop("HF_ENDPOINT", None)

        if "ocr_version" in payload:
            ov = str(payload["ocr_version"] or "PPOCRV6").upper()
            if ov in ("PPOCRV4", "PPOCRV5", "PPOCRV6") and ov != cfg.ocr_version:
                cfg.ocr_version = ov
                ocr.ocr_version = ov
                restart_reasons.append("OCR 版本变更将在重启服务后完全生效")

        if "ocr_workers" in payload:
            cfg.ocr_workers = max(1, min(16, int(payload["ocr_workers"])))

        if "embed_batch_size" in payload:
            cfg.embed_batch_size = max(1, min(128, int(payload["embed_batch_size"])))

        if "index_chunk_size" in payload:
            cfg.index_chunk_size = max(20, min(1000, int(payload["index_chunk_size"])))

        if "auto_start_indexing" in payload:
            cfg.auto_start_indexing = bool(payload["auto_start_indexing"])

        watch_changed = False
        if "watch_realtime" in payload:
            new_watch = bool(payload["watch_realtime"])
            if new_watch != cfg.watch_realtime:
                watch_changed = True
                cfg.watch_realtime = new_watch

        if "default_search_mode" in payload:
            dm = str(payload["default_search_mode"] or "hybrid")
            if dm in ("hybrid", "semantic", "ocr"):
                cfg.default_search_mode = dm

        if "host" in payload:
            new_host = str(payload["host"] or "127.0.0.1").strip()
            if new_host and new_host != cfg.host:
                cfg.host = new_host
                restart_reasons.append("监听地址变更将在下次启动生效")

        if "port" in payload:
            new_port = max(1024, min(65535, int(payload["port"])))
            if new_port != cfg.port:
                cfg.port = new_port
                restart_reasons.append(f"端口已修改为 {new_port}，下次启动生效")

        if "setup_completed" in payload:
            cfg.setup_completed = bool(payload["setup_completed"])
        elif any(s.enabled and s.path.exists() for s in cfg.qq_sources):
            cfg.setup_completed = True

        save_config(cfg)

        # Hot-apply watcher / rescan / start indexing cleanly
        start_now = bool(payload.get("start_now", False))
        if sources_changed or watch_changed or start_now:
            indexer.reload_watcher()
        if start_now or sources_changed:
            def _scan_and_go() -> None:
                indexer.scan_now()
                if cfg.auto_start_indexing:
                    indexer.wake_workers()

            threading.Thread(target=_scan_and_go, name="qq-settings-apply", daemon=True).start()

        return {
            "ok": True,
            "settings": cfg.to_dict(),
            "needs_setup": cfg.needs_setup,
            "restart_required": len(restart_reasons) > 0,
            "restart_reasons": restart_reasons,
        }

    # -------------------- Search & Image APIs --------------------
    @app.get("/api/search")
    def api_search(
        q: str = Query(default="", description="Search query (text, meme description, OCR)"),
        mode: str = Query(default="hybrid", pattern="^(hybrid|semantic|ocr)$"),
        source: str | None = Query(default=None),
        month: str | None = Query(default=None),
        days: int | None = Query(default=None, ge=0),
        animated: bool = Query(default=False),
        has_text: bool = Query(default=False),
        limit: int = Query(default=80, ge=1, le=300),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        src = source if source in ("pic", "emoji") else None
        m = month if (month and month != "all") else None

        if not q.strip():
            since_ts = (time.time() - days * 86400.0) if (days and days > 0) else None
            rows, total = db.browse_recent(
                offset=offset,
                limit=limit,
                source=src,
                month=m,
                since_ts=since_ts,
                only_animated=animated,
                only_has_text=has_text,
            )
            return {
                "query": "",
                "mode": "recent",
                "elapsed_ms": 0.0,
                "total": total,
                "offset": offset,
                "items": [search_engine._format_item(r, 0.0, "recent") for r in rows],
            }

        return search_engine.search_text(
            query=q,
            mode=mode,
            limit=limit,
            source=src,
            month=m,
            days=days,
            only_animated=animated,
            only_has_text=has_text,
        )

    @app.post("/api/search/image")
    async def api_search_image(
        file: UploadFile = File(...),
        source: str | None = Form(default=None),
        month: str | None = Form(default=None),
        days: int | None = Form(default=None),
        animated: bool = Form(default=False),
        limit: int = Form(default=80),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传的图片为空")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法解析图片: {exc}")

        src = source if source in ("pic", "emoji") else None
        m = month if (month and month != "all") else None
        return search_engine.search_by_image(
            image=img,
            limit=min(max(limit, 1), 200),
            source=src,
            month=m,
            days=days,
            only_animated=animated,
        )

    @app.get("/api/images/{image_id}/similar")
    def api_similar(
        image_id: int,
        source: str | None = Query(default=None),
        animated: bool = Query(default=False),
        limit: int = Query(default=60, ge=1, le=200),
    ) -> dict[str, Any]:
        src = source if source in ("pic", "emoji") else None
        return search_engine.search_similar_to_id(
            image_id=image_id,
            limit=limit,
            source=src,
            only_animated=animated,
        )

    @app.get("/api/images/{image_id}")
    def api_image_detail(image_id: int) -> dict[str, Any]:
        row = db.get_image(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        item = search_engine._format_item(row, 0.0, "detail")
        item["best_path"] = row["best_path"]
        item["thumb_path"] = row["thumb_path"]
        return item

    @app.get("/api/images/{image_id}/thumb")
    def api_image_thumb(image_id: int):
        row = db.get_image(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")

        best_path = row["best_path"]
        thumb_path = row["thumb_path"]
        headers = {"Cache-Control": "public, max-age=86400"}

        if row["is_animated"] and best_path and os.path.isfile(best_path):
            if os.path.getsize(best_path) <= 2_500_000:
                mime = MIME_BY_FORMAT.get(row["real_format"], "image/gif")
                return FileResponse(best_path, media_type=mime, headers=headers)

        if thumb_path and os.path.isfile(thumb_path) and os.path.getsize(thumb_path) <= 650_000:
            fmt, _, _, _ = detect_header_info(thumb_path)
            mime = MIME_BY_FORMAT.get(fmt, "image/png")
            return FileResponse(thumb_path, media_type=mime, headers=headers)

        src_path = thumb_path if (thumb_path and os.path.isfile(thumb_path)) else best_path
        if not src_path or not os.path.isfile(src_path):
            raise HTTPException(status_code=404, detail="File missing on disk")

        cached_thumb = cfg.thumb_cache_dir / f"{row['md5']}.webp"
        if cached_thumb.is_file():
            return FileResponse(str(cached_thumb), media_type="image/webp", headers=headers)

        try:
            with Image.open(src_path) as im:
                im = ImageOps.exif_transpose(im)
                rgb = composite_alpha_smart(im, for_ocr=False)
                rgb.thumbnail((480, 480), Image.Resampling.LANCZOS)
                rgb.save(cached_thumb, format="WEBP", quality=82)
            return FileResponse(str(cached_thumb), media_type="image/webp", headers=headers)
        except Exception:
            fmt, _, _, _ = detect_header_info(src_path)
            mime = MIME_BY_FORMAT.get(fmt, "application/octet-stream")
            return FileResponse(src_path, media_type=mime, headers=headers)

    @app.get("/api/images/{image_id}/full")
    def api_image_full(image_id: int):
        row = db.get_image(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        path = row["best_path"]
        if not path or not os.path.isfile(path):
            path = row["thumb_path"]
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="File missing on disk")

        fmt = row["real_format"]
        if not fmt:
            fmt, _, _, _ = detect_header_info(path)
        mime = MIME_BY_FORMAT.get(fmt, "application/octet-stream")
        return FileResponse(path, media_type=mime, headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/images/{image_id}/copy")
    def api_copy_image(
        image_id: int,
        mode: str = Query(default="auto", pattern="^(auto|image|file)$"),
    ) -> dict[str, Any]:
        row = db.get_image(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        path = row["best_path"] if (row["best_path"] and os.path.isfile(row["best_path"])) else row["thumb_path"]
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="图片文件在磁盘上已不存在")
        try:
            res = copy_image_to_clipboard(
                path=path,
                md5=row["md5"],
                real_format=row["real_format"],
                is_animated=bool(row["is_animated"]),
                cache_dir=cfg.clipboard_cache_dir,
                mode=mode,
            )
            return {"ok": True, **res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/images/{image_id}/reveal")
    def api_reveal_image(image_id: int) -> dict[str, Any]:
        row = db.get_image(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        path = row["best_path"] if (row["best_path"] and os.path.isfile(row["best_path"])) else row["thumb_path"]
        if not path or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="图片文件在磁盘上已不存在")
        try:
            reveal_in_explorer(path)
            return {"ok": True, "path": path}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # -------------------- Indexer Control APIs --------------------
    @app.post("/api/indexer/pause")
    def api_indexer_pause() -> dict[str, Any]:
        indexer.pause()
        return {"ok": True, "state": "paused"}

    @app.post("/api/indexer/resume")
    def api_indexer_resume() -> dict[str, Any]:
        indexer.resume()
        return {"ok": True, "state": "indexing"}

    @app.post("/api/indexer/rescan")
    def api_indexer_rescan() -> dict[str, Any]:
        indexer.trigger_rescan()
        return {"ok": True, "state": "scanning"}

    @app.post("/api/indexer/retry-failed")
    def api_indexer_retry_failed() -> dict[str, Any]:
        count = db.retry_failed()
        if count > 0:
            indexer.wake_workers()
        return {"ok": True, "reset_count": count}

    return app
