from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import uvicorn

from .config import load_config


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep noisy HTTP/PIL loggers tidy
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("rapidocr").setLevel(logging.WARNING)


def cmd_serve(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.config) if args.config else None)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.no_index:
        cfg.auto_start_indexing = False
    if args.no_watch:
        cfg.watch_realtime = False

    from .server import create_app

    app = create_app(cfg)
    url = f"http://{cfg.host}:{cfg.port}"
    logging.info("Starting QQ Image Search at %s", url)

    if args.open_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


def cmd_scan(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.config) if args.config else None)
    from .db import ImageDatabase
    from .scanner import scan_qq_sources

    db = ImageDatabase(cfg.db_path)
    t0 = time.perf_counter()
    scanned = scan_qq_sources(cfg.qq_sources, known_headers=db.get_known_headers())
    inserted, updated = db.upsert_scanned_images(scanned)
    dt = time.perf_counter() - t0
    stats = db.get_stats()
    print(f"Scan finished in {dt:.1f}s: scanned={len(scanned)}, inserted={inserted}, updated={updated}")
    print(f"DB totals: total={stats['total']}, pic={stats['pic_count']}, emoji={stats['emoji_count']}, gif={stats['gif_count']}")


def cmd_index(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.config) if args.config else None)
    from concurrent.futures import ThreadPoolExecutor
    from .db import ImageDatabase
    from .indexer import IndexerService
    from .models import OcrEngine, SiglipEmbedder

    db = ImageDatabase(cfg.db_path)
    embedder = SiglipEmbedder(cfg.siglip_model)
    ocr = OcrEngine(ocr_version=cfg.ocr_version)
    svc = IndexerService(cfg, db, embedder, ocr)

    if not args.skip_scan:
        res = svc.scan_now()
        print(f"Scanned {res['scanned']} unique images (inserted={res['inserted']}, updated={res['updated']})")

    embedder.ensure_loaded()
    ocr.warmup()
    pool = ThreadPoolExecutor(max_workers=max(1, cfg.ocr_workers))
    processed = 0
    limit_total = args.limit or 0
    t_start = time.perf_counter()

    try:
        while True:
            batch_lim = cfg.index_chunk_size
            if limit_total > 0:
                rem = limit_total - processed
                if rem <= 0:
                    break
                batch_lim = min(batch_lim, rem)

            chunk = db.get_pending_chunk(limit=batch_lim)
            if not chunk:
                break
            svc._process_chunk(chunk, pool, is_realtime=False)
            processed += len(chunk)
            elapsed = time.perf_counter() - t_start
            rate = processed / max(elapsed, 0.1)
            stats = db.get_stats()
            print(
                f"Indexed {processed} (rate={rate:.1f} img/s) | "
                f"embed={stats['embedded']}/{stats['total']} | "
                f"ocr={stats['ocr_done']}/{stats['total']} | has_text={stats['has_text']}"
            )
    finally:
        pool.shutdown(wait=False)


def cmd_stats(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.config) if args.config else None)
    from .db import ImageDatabase

    db = ImageDatabase(cfg.db_path)
    stats = db.get_stats()
    for k, v in stats.items():
        if k != "months":
            print(f"{k:16s}: {v}")
    print("months:", len(stats["months"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="QQ NT Image & Meme Search Engine")
    parser.add_argument("--config", help="Path to config.json", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")

    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start local web server + background indexer + watcher")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--open", dest="open_browser", action="store_true", help="Open browser on start")
    p_serve.add_argument("--no-index", action="store_true", help="Disable automatic historical indexing")
    p_serve.add_argument("--no-watch", action="store_true", help="Disable real-time folder watching")
    p_serve.set_defaults(func=cmd_serve)

    p_scan = sub.add_parser("scan", help="Scan QQ folders and update SQLite catalog only")
    p_scan.set_defaults(func=cmd_scan)

    p_index = sub.add_parser("index", help="Run CLI indexing (SigLIP 2 + RapidOCR)")
    p_index.add_argument("--limit", type=int, default=0, help="Max number of images to index (0 = all)")
    p_index.add_argument("--skip-scan", action="store_true")
    p_index.set_defaults(func=cmd_index)

    p_stats = sub.add_parser("stats", help="Print index statistics")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if not args.command:
        args.command = "serve"
        args.host = None
        args.port = None
        args.open_browser = False
        args.no_index = False
        args.no_watch = False
        args.func = cmd_serve

    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
