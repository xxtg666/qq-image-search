from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import QQSource
from app.db import ImageDatabase, extract_query_terms, tokenize_for_fts
from app.scanner import ScannedImage, detect_header_info, parse_qq_image_path, scan_qq_sources


def test_cjk_fts_tokenization() -> None:
    toks = tokenize_for_fts("这也太抽象了吧 CUDA OOM 404!")
    assert "cuda" in toks
    assert "oom" in toks
    assert "404" in toks
    assert "抽象" in toks
    assert "太抽" in toks
    assert "猫" not in toks

    strict, relaxed = extract_query_terms("抽象 CUDA")
    assert "抽象" in strict
    assert "cuda" in strict
    assert "抽" not in relaxed  # multi-char CJK must not explode to noisy 1-char terms

    strict1, _ = extract_query_terms("猫")
    assert strict1 == ["猫"]


def test_db_fts_and_vectors() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = ImageDatabase(Path(tmp) / "test.db")
        items = [
            ScannedImage(
                md5="a" * 32,
                best_path="C:\\fake\\a.png",
                thumb_path="C:\\fake\\a_0.png",
                quality_tier=3,
                source="pic",
                in_pic=True,
                in_emoji=False,
                month="2026-12",
                file_size=12345,
                mtime=1700000100.0,
                real_format="png",
                width=800,
                height=600,
                is_animated=False,
            ),
            ScannedImage(
                md5="b" * 32,
                best_path="C:\\fake\\b.gif",
                thumb_path=None,
                quality_tier=3,
                source="emoji",
                in_pic=False,
                in_emoji=True,
                month="2026-12",
                file_size=54321,
                mtime=1700000200.0,
                real_format="gif",
                width=300,
                height=300,
                is_animated=True,
            ),
        ]
        ins, upd = db.upsert_scanned_images(items)
        assert ins == 2 and upd == 0

        pending = db.get_pending_chunk(limit=10)
        assert len(pending) == 2
        # Newest-first ordering
        assert pending[0]["md5"] == "b" * 32

        id_b = pending[0]["id"]
        id_a = pending[1]["id"]

        db.save_ocr_results([
            (id_a, "这也太抽象了吧 CUDA out of memory"),
            (id_b, "赢麻了 哈哈哈哈"),
        ])

        hits_ch = db.search_fts("抽象")
        assert len(hits_ch) == 1 and hits_ch[0][0] == id_a

        hits_en = db.search_fts("CUDA memory")
        assert len(hits_en) == 1 and hits_en[0][0] == id_a

        hits_1char = db.search_fts("赢")
        assert len(hits_1char) == 1 and hits_1char[0][0] == id_b

        # Vectors
        v_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        db.save_embeddings([
            (id_a, v_a, 800, 600, False),
            (id_b, v_b, 300, 300, True),
        ])

        v_hits = db.vectors.search(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32), top_k=2)
        assert v_hits[0][0] == id_a

        # Filtered vector search (emoji only)
        allowed = db.filter_image_ids(source="emoji")
        v_hits_emoji = db.vectors.search(np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32), top_k=2, allowed_ids=allowed)
        assert len(v_hits_emoji) == 1 and v_hits_emoji[0][0] == id_b


def test_scanner_dedup_and_magic_bytes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "Pic"
        ori_dir = root / "2026-12" / "Ori"
        thumb_dir = root / "2026-12" / "Thumb"
        temp_dir = root / "2026-12" / "ThumbTemp"
        ori_dir.mkdir(parents=True)
        thumb_dir.mkdir(parents=True)
        temp_dir.mkdir(parents=True)

        h1 = "0123456789abcdef0123456789abcdef"
        h2 = "fedcba9876543210fedcba9876543210"

        # Save PNG bytes with a lying `.jpg` extension in Thumb _0, and real PNG in Ori
        im = Image.new("RGB", (64, 48), (100, 150, 200))
        im.save(ori_dir / f"{h1}.png", format="PNG")
        im.resize((32, 24)).save(thumb_dir / f"{h1}_0.jpg", format="PNG")
        im.save(thumb_dir / f"{h1}_720.jpg", format="JPEG")

        # Thumb-only hash h2 (only _720 and _0)
        im.save(thumb_dir / f"{h2}_720.jpg", format="JPEG")
        im.resize((32, 24)).save(thumb_dir / f"{h2}_0.jpg", format="PNG")

        # Temp file should be ignored
        (temp_dir / f"{h2}_720.tmp").write_bytes(b"")

        # Verify magic-byte detection catches PNG inside `.jpg`
        fmt, w, h, anim = detect_header_info(thumb_dir / f"{h1}_0.jpg")
        assert fmt == "png" and (w, h) == (32, 24) and not anim

        parsed = parse_qq_image_path(thumb_dir / f"{h2}_720.jpg", root, "pic")
        assert parsed == (h2, 2, "2026-12")

        scanned = scan_qq_sources([QQSource(name="pic", label="Pic", path=root)])
        by_md5 = {s.md5: s for s in scanned}
        assert len(by_md5) == 2
        assert by_md5[h1].quality_tier == 3
        assert by_md5[h1].best_path.endswith(f"{h1}.png")
        assert by_md5[h1].thumb_path and by_md5[h1].thumb_path.endswith(f"{h1}_0.jpg")
        assert by_md5[h2].quality_tier == 2
        assert by_md5[h2].best_path.endswith(f"{h2}_720.jpg")


if __name__ == "__main__":
    test_cjk_fts_tokenization()
    test_db_fts_and_vectors()
    test_scanner_dedup_and_magic_bytes()
    print("ALL CORE TESTS PASSED!")
