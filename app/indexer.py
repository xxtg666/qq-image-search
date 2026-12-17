from __future__ import annotations

import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .config import AppConfig, QQSource
from .db import ImageDatabase
from .models import OcrEngine, SiglipEmbedder
from .scanner import (
    ScannedImage,
    detect_header_info,
    load_representative_frames,
    parse_qq_image_path,
    scan_qq_sources,
)

logger = logging.getLogger(__name__)


class _QQFileHandler(FileSystemEventHandler):
    """Watches QQ Pic and Emoji/emoji-recv folders for newly written images."""

    def __init__(self, source: QQSource, on_candidate) -> None:
        super().__init__()
        self.source = source
        self.on_candidate = on_candidate

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.on_candidate(self.source, Path(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory and getattr(event, "dest_path", None):
            self.on_candidate(self.source, Path(event.dest_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self.on_candidate(self.source, Path(event.src_path))


class IndexerService:
    """Dual-track background indexer + real-time file watcher.

    - GPU track (SigLIP 2): runs nonstop newest-first (~25-30 img/s on RTX 5070) so
      visual semantic search + image-to-image search covers all 72k images quickly.
    - CPU track (RapidOCR): runs concurrently in its own thread pool newest-first
      without ever blocking the GPU.
    - Real-time watchdog pushes newly received QQ images to BOTH priority queues so
      they become searchable within ~1 second.
    """

    def __init__(
        self,
        config: AppConfig,
        db: ImageDatabase,
        embedder: SiglipEmbedder,
        ocr: OcrEngine,
    ) -> None:
        self.config = config
        self.db = db
        self.embedder = embedder
        self.ocr = ocr

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._embed_wake = threading.Event()
        self._ocr_wake = threading.Event()

        self._embed_thread: threading.Thread | None = None
        self._ocr_thread: threading.Thread | None = None
        self._observer: Observer | None = None
        self._embed_priority_q: queue.Queue[int] = queue.Queue()
        self._ocr_priority_q: queue.Queue[int] = queue.Queue()

        # Debounce map for watchdog file writes
        self._pending_paths_lock = threading.Lock()
        self._pending_paths: dict[str, tuple[QQSource, Path, float]] = {}
        self._debounce_thread: threading.Thread | None = None

        # Runtime status telemetry
        self._status_lock = threading.Lock()
        self._scanning: bool = False
        self._embed_state: str = "idle"
        self._ocr_state: str = "idle"
        self._last_error: str = ""
        self._embed_rate: float = 0.0
        self._ocr_rate: float = 0.0
        self._realtime_indexed: int = 0

    def _set_embed_state(self, state: str, error: str = "") -> None:
        with self._status_lock:
            self._embed_state = state
            if error:
                self._last_error = error
            elif state != "error" and self._ocr_state != "error":
                self._last_error = ""

    def _set_ocr_state(self, state: str, error: str = "") -> None:
        with self._status_lock:
            self._ocr_state = state
            if error:
                self._last_error = error
            elif state != "error" and self._embed_state != "error":
                self._last_error = ""

    def get_status(self) -> dict[str, Any]:
        stats = self.db.get_stats()
        with self._status_lock:
            scanning = self._scanning
            es = self._embed_state
            os_ = self._ocr_state
            last_error = self._last_error
            embed_rate = self._embed_rate
            ocr_rate = self._ocr_rate
            rt_cnt = self._realtime_indexed

        if scanning:
            state = "scanning"
        elif es == "error" or os_ == "error":
            state = "error"
        elif es == "loading_models" or os_ == "loading_models":
            state = "loading_models"
        elif self._pause_event.is_set():
            state = "paused"
        elif es == "indexing" or os_ == "indexing":
            state = "indexing"
        elif es == "watching" or os_ == "watching":
            state = "watching"
        else:
            state = "idle"

        total = stats["total"]
        pending_embed = max(0, total - stats["embedded"] - stats["embed_failed"])
        pending_ocr = max(0, total - stats["ocr_done"] - stats["ocr_failed"])
        embed_eta = int(pending_embed / embed_rate) if (embed_rate > 0.1 and pending_embed > 0) else None
        ocr_eta = int(pending_ocr / ocr_rate) if (ocr_rate > 0.1 and pending_ocr > 0) else None

        return {
            "state": state,
            "embed_state": es,
            "ocr_state": os_,
            "paused": self._pause_event.is_set(),
            "watching": self._observer is not None and self._observer.is_alive(),
            "device": self.embedder.device_info,
            "model_loaded": self.embedder.is_loaded,
            "siglip_model": self.config.siglip_model,
            "ocr_version": self.config.ocr_version,
            "embed_rate": round(embed_rate, 1),
            "ocr_rate": round(ocr_rate, 1),
            "rate_per_sec": round(embed_rate if pending_embed > 0 else ocr_rate, 1),
            "embed_eta_seconds": embed_eta,
            "ocr_eta_seconds": ocr_eta,
            "eta_seconds": embed_eta if pending_embed > 0 else ocr_eta,
            "realtime_indexed": rt_cnt,
            "last_error": last_error,
            "stats": stats,
        }

    def start(self, scan_first: bool = True, start_indexing: bool = True, start_watcher: bool = True) -> None:
        self._stop_event.clear()
        if start_watcher:
            self._start_watcher()

        def _bootstrap() -> None:
            if scan_first:
                self.scan_now()
            if start_indexing and not self._stop_event.is_set():
                self._pause_event.clear()
                self._ensure_worker_threads()

        threading.Thread(target=_bootstrap, name="qq-bootstrap", daemon=True).start()

    def _ensure_worker_threads(self) -> None:
        if self._embed_thread is None or not self._embed_thread.is_alive():
            self._embed_thread = threading.Thread(
                target=self._run_embed_loop,
                name="qq-embed-worker",
                daemon=True,
            )
            self._embed_thread.start()

        if self._ocr_thread is None or not self._ocr_thread.is_alive():
            self._ocr_thread = threading.Thread(
                target=self._run_ocr_loop,
                name="qq-ocr-worker",
                daemon=True,
            )
            self._ocr_thread.start()

    def pause(self) -> None:
        self._pause_event.set()
        self._embed_wake.set()
        self._ocr_wake.set()

    def resume(self) -> None:
        self._pause_event.clear()
        self._ensure_worker_threads()
        self._embed_wake.set()
        self._ocr_wake.set()

    def reload_watcher(self) -> None:
        """Restart real-time folder watcher after settings changes."""
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=2.0)
            except Exception:
                pass
            self._observer = None
        if self.config.watch_realtime:
            self._start_watcher()

    def wake_workers(self) -> None:
        """Wake or launch background workers after adding sources or retrying failed rows."""
        if not self._pause_event.is_set() and self.config.auto_start_indexing:
            self._ensure_worker_threads()
        self._embed_wake.set()
        self._ocr_wake.set()

    def trigger_rescan(self) -> None:
        threading.Thread(target=self.scan_now, name="qq-rescan", daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()
        self._embed_wake.set()
        self._ocr_wake.set()
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=3.0)
            except Exception:
                pass
            self._observer = None

    def scan_now(self) -> dict[str, int]:
        with self._status_lock:
            if self._scanning:
                return {"scanned": 0, "inserted": 0, "updated": 0}
            self._scanning = True
        t0 = time.perf_counter()
        try:
            known = self.db.get_known_headers()
            scanned = scan_qq_sources(self.config.qq_sources, known_headers=known)
            inserted, updated = self.db.upsert_scanned_images(scanned)
            elapsed = time.perf_counter() - t0
            logger.info(
                "Scanned %d unique QQ images in %.1fs (inserted=%d, updated=%d)",
                len(scanned),
                elapsed,
                inserted,
                updated,
            )
            self._embed_wake.set()
            self._ocr_wake.set()
            return {"scanned": len(scanned), "inserted": inserted, "updated": updated}
        except Exception as exc:
            logger.exception("Scan failed")
            self._set_embed_state("error", str(exc))
            return {"scanned": 0, "inserted": 0, "updated": 0}
        finally:
            with self._status_lock:
                self._scanning = False

    def _start_watcher(self) -> None:
        if self._observer is not None and self._observer.is_alive():
            return
        observer = Observer()
        watched_any = False
        for src in self.config.qq_sources:
            if src.enabled and src.path.exists():
                handler = _QQFileHandler(src, self._on_fs_candidate)
                observer.schedule(handler, str(src.path), recursive=True)
                watched_any = True
                logger.info("Watching QQ folder in real time: %s", src.path)

        if watched_any:
            observer.daemon = True
            observer.start()
            self._observer = observer
            if self._debounce_thread is None or not self._debounce_thread.is_alive():
                self._debounce_thread = threading.Thread(
                    target=self._debounce_loop,
                    name="qq-watch-debounce",
                    daemon=True,
                )
                self._debounce_thread.start()

    def _on_fs_candidate(self, source: QQSource, path: Path) -> None:
        parsed = parse_qq_image_path(path, source.path, source.name)
        if parsed is None:
            return
        with self._pending_paths_lock:
            self._pending_paths[str(path)] = (source, path, time.time())

    def _debounce_loop(self) -> None:
        """Wait ~0.8s after last write event so QQ finishes flushing the file before indexing."""
        while not self._stop_event.is_set():
            time.sleep(0.5)
            now = time.time()
            ready: list[tuple[QQSource, Path]] = []
            with self._pending_paths_lock:
                for key, (src, p, ts) in list(self._pending_paths.items()):
                    if now - ts >= 0.8:
                        ready.append((src, p))
                        del self._pending_paths[key]

            for src, p in ready:
                if not p.exists():
                    continue
                parsed = parse_qq_image_path(p, src.path, src.name)
                if parsed is None:
                    continue
                md5_key, tier, month = parsed
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size < 32:
                    continue
                fmt, w, h, is_anim = detect_header_info(p)
                if not fmt:
                    continue

                item = ScannedImage(
                    md5=md5_key,
                    best_path=str(p),
                    thumb_path=str(p) if tier in (1, 2) else None,
                    quality_tier=tier,
                    source=src.name,
                    in_pic=src.name == "pic",
                    in_emoji=src.name == "emoji",
                    month=month,
                    file_size=st.st_size,
                    mtime=st.st_mtime,
                    real_format=fmt,
                    width=w,
                    height=h,
                    is_animated=is_anim,
                )
                img_id = self.db.upsert_single_scanned(item)
                self._embed_priority_q.put(img_id)
                self._ocr_priority_q.put(img_id)
                self._embed_wake.set()
                self._ocr_wake.set()

    @staticmethod
    def _drain_queue(q: queue.Queue[int], max_items: int = 32) -> list[int]:
        ids: list[int] = []
        seen: set[int] = set()
        while len(ids) < max_items:
            try:
                iid = q.get_nowait()
            except queue.Empty:
                break
            if iid not in seen:
                seen.add(iid)
                ids.append(iid)
        return ids

    # -------------------- Track 1: GPU SigLIP 2 Loop --------------------
    def _run_embed_loop(self) -> None:
        try:
            self._set_embed_state("loading_models")
            self.embedder.ensure_loaded()
        except Exception as exc:
            logger.exception("Failed to load SigLIP 2 model")
            self._set_embed_state("error", f"SigLIP 2 加载失败: {exc}")
            return

        # Small IO thread pool to decode/resize images ahead of GPU batching
        decode_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="img-decode")
        try:
            while not self._stop_event.is_set():
                rt_ids = self._drain_queue(self._embed_priority_q, 32)
                if rt_ids:
                    rows = self.db.get_images_by_ids_for_indexing(rt_ids)
                    need = [r for r in rows if r["embed_status"] == 0]
                    if need:
                        self._run_embed_batches(need, decode_pool)
                        with self._status_lock:
                            self._realtime_indexed += len(need)
                    continue

                if self._pause_event.is_set():
                    self._set_embed_state("paused")
                    self._embed_wake.wait(timeout=1.0)
                    self._embed_wake.clear()
                    continue

                chunk = self.db.get_pending_embed_chunk(limit=self.config.index_chunk_size)
                if not chunk:
                    self._set_embed_state("watching")
                    self._embed_wake.wait(timeout=2.0)
                    self._embed_wake.clear()
                    continue

                self._set_embed_state("indexing")
                t0 = time.perf_counter()
                self._run_embed_batches(chunk, decode_pool)
                dt = max(0.05, time.perf_counter() - t0)
                rate = len(chunk) / dt
                with self._status_lock:
                    self._embed_rate = rate if self._embed_rate <= 0 else (0.7 * self._embed_rate + 0.3 * rate)
        except Exception as exc:
            logger.exception("Embed worker loop crashed")
            self._set_embed_state("error", str(exc))
        finally:
            decode_pool.shutdown(wait=False)

    # -------------------- Track 2: CPU RapidOCR Loop --------------------
    def _run_ocr_loop(self) -> None:
        try:
            self._set_ocr_state("loading_models")
            self.ocr.warmup()
        except Exception as exc:
            logger.exception("Failed to initialize RapidOCR")
            self._set_ocr_state("error", f"RapidOCR 加载失败: {exc}")
            return

        ocr_pool = ThreadPoolExecutor(
            max_workers=max(1, self.config.ocr_workers),
            thread_name_prefix="ocr-worker",
        )
        try:
            while not self._stop_event.is_set():
                rt_ids = self._drain_queue(self._ocr_priority_q, 16)
                if rt_ids:
                    rows = self.db.get_images_by_ids_for_indexing(rt_ids)
                    need = [r for r in rows if r["ocr_status"] == 0]
                    if need:
                        self._run_ocr_batch(need, ocr_pool)
                    continue

                if self._pause_event.is_set():
                    self._set_ocr_state("paused")
                    self._ocr_wake.wait(timeout=1.0)
                    self._ocr_wake.clear()
                    continue

                ocr_chunk_sz = max(24, self.config.ocr_workers * 8)
                chunk = self.db.get_pending_ocr_chunk(limit=ocr_chunk_sz)
                if not chunk:
                    self._set_ocr_state("watching")
                    self._ocr_wake.wait(timeout=2.0)
                    self._ocr_wake.clear()
                    continue

                self._set_ocr_state("indexing")
                t0 = time.perf_counter()
                self._run_ocr_batch(chunk, ocr_pool)
                dt = max(0.05, time.perf_counter() - t0)
                rate = len(chunk) / dt
                with self._status_lock:
                    self._ocr_rate = rate if self._ocr_rate <= 0 else (0.7 * self._ocr_rate + 0.3 * rate)
        except Exception as exc:
            logger.exception("OCR worker loop crashed")
            self._set_ocr_state("error", str(exc))
        finally:
            ocr_pool.shutdown(wait=False)

    # -------------------- Batch Execution Helpers --------------------
    def _process_chunk(
        self,
        chunk: list[dict[str, Any]],
        ocr_pool: ThreadPoolExecutor,
        is_realtime: bool = False,
    ) -> None:
        """Process both embedding and OCR for CLI `index` command."""
        need_embed = [r for r in chunk if r["embed_status"] == 0]
        need_ocr = [r for r in chunk if r["ocr_status"] == 0]

        ocr_futures = [(r["id"], ocr_pool.submit(self._run_single_ocr, r)) for r in need_ocr]
        if need_embed:
            self._run_embed_batches(need_embed, decode_pool=None)

        if ocr_futures:
            ocr_results: list[tuple[int, str | None]] = []
            for img_id, fut in ocr_futures:
                try:
                    ocr_results.append((img_id, fut.result()))
                except Exception:
                    ocr_results.append((img_id, None))
            self.db.save_ocr_results(ocr_results)

        if is_realtime:
            logger.info("Real-time indexed %d new image(s)", len(chunk))

    def _run_ocr_batch(self, rows: list[dict[str, Any]], ocr_pool: ThreadPoolExecutor) -> None:
        futures = [(r["id"], ocr_pool.submit(self._run_single_ocr, r)) for r in rows]
        ocr_results: list[tuple[int, str | None]] = []
        for img_id, fut in futures:
            try:
                ocr_results.append((img_id, fut.result()))
            except Exception as exc:
                logger.debug("OCR failed for id=%d: %s", img_id, exc)
                ocr_results.append((img_id, None))
        if ocr_results:
            self.db.save_ocr_results(ocr_results)

    def _decode_for_embed(self, row: dict[str, Any]):
        path = self._resolve_readable_path(row)
        if not path:
            return (row["id"], None, 0, 0, False)
        try:
            frames, (w, h), is_anim = load_representative_frames(path, max_frames=3, for_ocr=False)
            return (row["id"], frames, w, h, is_anim)
        except Exception as exc:
            logger.debug("Failed to open image %s: %s", path, exc)
            return (row["id"], None, 0, 0, False)

    def _run_embed_batches(
        self,
        rows: list[dict[str, Any]],
        decode_pool: ThreadPoolExecutor | None = None,
    ) -> None:
        batch_size = max(1, self.config.embed_batch_size)
        embed_results: list[tuple[int, np.ndarray | None, int, int, bool]] = []

        if decode_pool is not None:
            decoded_iter = decode_pool.map(self._decode_for_embed, rows)
        else:
            decoded_iter = (self._decode_for_embed(r) for r in rows)

        batch_frames: list[Image.Image] = []
        batch_slices: list[tuple[int, int, int, int, int, bool]] = []

        def flush_batch() -> None:
            if not batch_frames:
                return
            try:
                vecs = self.embedder.encode_images(batch_frames)
                for img_id, s, e, w, h, is_anim in batch_slices:
                    sub = vecs[s:e]
                    if sub.shape[0] == 1:
                        v = sub[0]
                    else:
                        v = sub.mean(axis=0)
                        norm = float(np.linalg.norm(v))
                        if norm > 0:
                            v = v / norm
                    embed_results.append((img_id, v, w, h, is_anim))
            except Exception as exc:
                logger.warning("GPU embed batch failed (%s); falling back per-image", exc)
                for img_id, s, e, w, h, is_anim in batch_slices:
                    try:
                        sub = self.embedder.encode_images(batch_frames[s:e])
                        v = sub.mean(axis=0)
                        embed_results.append((img_id, v, w, h, is_anim))
                    except Exception:
                        embed_results.append((img_id, None, w, h, is_anim))
            batch_frames.clear()
            batch_slices.clear()

        for img_id, frames, w, h, is_anim in decoded_iter:
            if self._stop_event.is_set():
                break
            if not frames:
                embed_results.append((img_id, None, 0, 0, False))
                continue

            if batch_frames and len(batch_frames) + len(frames) > batch_size:
                flush_batch()

            start_idx = len(batch_frames)
            batch_frames.extend(frames)
            end_idx = len(batch_frames)
            batch_slices.append((img_id, start_idx, end_idx, w, h, is_anim))

            if len(batch_frames) >= batch_size:
                flush_batch()

        flush_batch()
        if embed_results:
            self.db.save_embeddings(embed_results)

    def _run_single_ocr(self, row: dict[str, Any]) -> str | None:
        path = self._resolve_readable_path(row)
        if not path:
            return None
        try:
            frames, _, _ = load_representative_frames(path, max_frames=2, for_ocr=True)
            return self.ocr.recognize_frames(frames)
        except Exception as exc:
            logger.debug("OCR open/infer failed for %s: %s", path, exc)
            return None

    @staticmethod
    def _resolve_readable_path(row: dict[str, Any]) -> str | None:
        bp = row.get("best_path")
        if bp and os.path.isfile(bp):
            return bp
        tp = row.get("thumb_path")
        if tp and os.path.isfile(tp):
            return tp
        return None
