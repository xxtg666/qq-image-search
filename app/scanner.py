from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps, ImageSequence

from .config import QQSource

MD5_RE = re.compile(r"^[0-9a-fA-F]{32}$")
MONTH_RE = re.compile(r"^\d{4}-\d{2}$")

IGNORED_SUBDIRS = {"oritemp", "thumbtemp"}
IGNORED_EXTS = {".tmp", ".suf", ".json", ".zip", ".db", ".log"}

MIME_BY_FORMAT = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
    "bmp": "image/bmp",
}

EXT_BY_FORMAT = {
    "jpeg": ".jpg",
    "png": ".png",
    "gif": ".gif",
    "webp": ".webp",
    "bmp": ".bmp",
}


@dataclass
class ScannedImage:
    md5: str
    best_path: str
    thumb_path: str | None
    quality_tier: int  # 3=Ori, 2=Thumb_720, 1=Thumb_0
    source: str  # 'pic' or 'emoji'
    in_pic: bool
    in_emoji: bool
    month: str
    file_size: int
    mtime: float
    real_format: str
    width: int
    height: int
    is_animated: bool


def detect_header_info(path: str | Path) -> tuple[str, int, int, bool]:
    """Fast header-only inspection: returns (real_format, width, height, is_animated).

    Reads only 4 KB first (enough for PNG/GIF/WEBP/BMP and most JPEGs), expanding to
    64 KB only when a JPEG has large EXIF/ICC metadata before its SOF header.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
            n = len(head)
            if n < 12:
                return ("", 0, 0, False)

            # PNG
            if head[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24:
                w, h = struct.unpack(">II", head[16:24])
                is_anim = b"acTL" in head
                return ("png", w, h, is_anim)

            # GIF
            if head[:6] in (b"GIF87a", b"GIF89a"):
                w, h = struct.unpack("<HH", head[6:10])
                is_anim = b"NETSCAPE2.0" in head[:1024] or head.count(b"\x00\x21\xf9\x04") > 1
                if not is_anim and n == 4096:
                    more = f.read(61440)
                    is_anim = (head + more).count(b"\x00\x21\xf9\x04") > 1
                return ("gif", w, h, is_anim)

            # JPEG
            if head[:3] == b"\xff\xd8\xff":
                w, h = _parse_jpeg_size(head)
                if w == 0 and h == 0 and n == 4096:
                    more = f.read(61440)
                    w, h = _parse_jpeg_size(head + more)
                return ("jpeg", w, h, False)

            # WEBP
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                w, h, is_anim = _parse_webp_info(head)
                return ("webp", w, h, is_anim)

            # BMP
            if head[:2] == b"BM" and n >= 26:
                w, h = struct.unpack("<ii", head[18:26])
                return ("bmp", abs(w), abs(h), False)

            return ("", 0, 0, False)
    except OSError:
        return ("", 0, 0, False)


def _parse_jpeg_size(buf: bytes) -> tuple[int, int]:
    i = 2
    n = len(buf)
    while i + 9 < n:
        if buf[i] != 0xFF:
            i += 1
            continue
        while i < n and buf[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = buf[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", buf[i : i + 2])[0]
        if seg_len < 2:
            break
        if marker in (
            0xC0, 0xC1, 0xC2, 0xC3,
            0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB,
            0xCD, 0xCE, 0xCF,
        ):
            if i + 7 <= n:
                h, w = struct.unpack(">HH", buf[i + 3 : i + 7])
                return (w, h)
            break
        i += seg_len
    return (0, 0)


def _parse_webp_info(buf: bytes) -> tuple[int, int, bool]:
    n = len(buf)
    if n < 30:
        return (0, 0, False)
    chunk = buf[12:16]
    if chunk == b"VP8X" and n >= 30:
        flags = buf[20]
        is_anim = bool(flags & 0x02)
        w = 1 + int.from_bytes(buf[24:27], "little")
        h = 1 + int.from_bytes(buf[27:30], "little")
        return (w, h, is_anim)
    if chunk == b"VP8 " and n >= 30:
        w = struct.unpack("<H", buf[26:28])[0] & 0x3FFF
        h = struct.unpack("<H", buf[28:30])[0] & 0x3FFF
        return (w, h, False)
    if chunk == b"VP8L" and n >= 25:
        bits = struct.unpack("<I", buf[21:25])[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h, False)
    return (0, 0, False)


def parse_qq_image_path(path: Path, source_root: Path, source_name: str) -> tuple[str, int, str] | None:
    """Parse a file inside a QQ Pic or Emoji/emoji-recv directory.

    Returns (md5_key, quality_tier, month) or None if the file should be ignored.
    quality_tier: 3 = Ori, 2 = Thumb (*_720), 1 = Thumb (*_0 / other).
    """
    ext = path.suffix.lower()
    if ext in IGNORED_EXTS:
        return None

    try:
        rel = path.relative_to(source_root)
    except ValueError:
        return None

    parts = rel.parts
    if len(parts) < 3:
        return None

    month = parts[0]
    if not MONTH_RE.match(month):
        return None

    subdir = parts[1].lower()
    if subdir in IGNORED_SUBDIRS or subdir not in ("ori", "thumb"):
        return None

    stem = path.stem
    if not stem:
        return None

    if subdir == "ori":
        md5_key = stem.lower()
        tier = 3
    else:
        if "_" in stem:
            base, suffix = stem.split("_", 1)
            md5_key = base.lower()
            tier = 2 if suffix == "720" else 1
        else:
            md5_key = stem.lower()
            tier = 1

    # Skip weird non-hash junk unless it's a valid hex hash or reasonable name
    if len(md5_key) < 8:
        return None

    return (md5_key, tier, month)


def scan_qq_sources(
    sources: Iterable[QQSource],
    known_headers: dict[str, tuple[str, str, int, int, bool]] | None = None,
) -> list[ScannedImage]:
    """Walk enabled QQ NT image directories and deduplicate by MD5 hash.

    Priority for best_path: Ori (3) > Thumb _720 (2) > Thumb _0 (1).
    Also retains Thumb _0 (or _720) as thumb_path for instant gallery loading.
    If `known_headers` maps `md5 -> (best_path, real_format, width, height, is_animated)`,
    already-known unchanged files skip disk header reads for ~1s incremental startup scans.
    """
    records: dict[str, dict] = {}

    for src in sources:
        if not src.enabled or not src.path.exists():
            continue

        root = src.path
        try:
            month_entries = list(os.scandir(root))
        except OSError:
            continue

        for m_entry in month_entries:
            if not m_entry.is_dir() or not MONTH_RE.match(m_entry.name):
                continue
            month = m_entry.name

            for sub_name, is_ori in (("Ori", True), ("Thumb", False)):
                sub_path = os.path.join(m_entry.path, sub_name)
                if not os.path.isdir(sub_path):
                    continue
                try:
                    file_entries = os.scandir(sub_path)
                except OSError:
                    continue

                with file_entries:
                    for f_entry in file_entries:
                        if not f_entry.is_file():
                            continue
                        fname = f_entry.name
                        dot = fname.rfind(".")
                        ext = fname[dot:].lower() if dot != -1 else ""
                        if ext in IGNORED_EXTS:
                            continue
                        stem = fname[:dot] if dot != -1 else fname
                        if not stem:
                            continue

                        if is_ori:
                            md5_key = stem.lower()
                            tier = 3
                        else:
                            u = stem.find("_")
                            if u > 0:
                                md5_key = stem[:u].lower()
                                suf = stem[u + 1 :]
                                tier = 2 if suf == "720" else 1
                            else:
                                md5_key = stem.lower()
                                tier = 1

                        if len(md5_key) < 8:
                            continue

                        try:
                            st = f_entry.stat()
                        except OSError:
                            continue
                        if st.st_size < 32:
                            continue

                        fp = f_entry.path
                        mtime = st.st_mtime
                        fsize = st.st_size

                        rec = records.get(md5_key)
                        if rec is None:
                            rec = {
                                "md5": md5_key,
                                "best_path": fp,
                                "best_tier": tier,
                                "best_size": fsize,
                                "thumb_path": fp if tier == 1 else (fp if tier == 2 else None),
                                "thumb_rank": 2 if tier == 1 else (1 if tier == 2 else 0),
                                "source": src.name,
                                "in_pic": src.name == "pic",
                                "in_emoji": src.name == "emoji",
                                "month": month,
                                "mtime": mtime,
                            }
                            records[md5_key] = rec
                        else:
                            if src.name == "pic":
                                rec["in_pic"] = True
                            elif src.name == "emoji":
                                rec["in_emoji"] = True
                            # Prefer latest mtime & month so recently re-seen memes surface at top
                            if mtime > rec["mtime"]:
                                rec["mtime"] = mtime
                                rec["month"] = month
                            # Upgrade best_path if higher tier (or same tier & larger file)
                            if tier > rec["best_tier"] or (tier == rec["best_tier"] and fsize > rec["best_size"]):
                                rec["best_path"] = fp
                                rec["best_tier"] = tier
                                rec["best_size"] = fsize
                                rec["source"] = src.name
                            # Prefer _0 (rank 2) over _720 (rank 1) as lightweight gallery thumbnail
                            t_rank = 2 if tier == 1 else (1 if tier == 2 else 0)
                            if t_rank > rec["thumb_rank"]:
                                rec["thumb_path"] = fp
                                rec["thumb_rank"] = t_rank

    results: list[ScannedImage] = []
    known = known_headers or {}
    for rec in records.values():
        cached = known.get(rec["md5"])
        if cached is not None and cached[0] == rec["best_path"] and cached[1]:
            fmt, w, h, is_anim = cached[1], cached[2], cached[3], cached[4]
        else:
            fmt, w, h, is_anim = detect_header_info(rec["best_path"])
            if not fmt:
                # Best path might be corrupt or non-image; try thumb_path as fallback
                if rec["thumb_path"] and rec["thumb_path"] != rec["best_path"]:
                    fmt, w, h, is_anim = detect_header_info(rec["thumb_path"])
                    if fmt:
                        rec["best_path"] = rec["thumb_path"]
                        try:
                            rec["best_size"] = os.path.getsize(rec["best_path"])
                        except OSError:
                            pass
                if not fmt:
                    continue

        results.append(
            ScannedImage(
                md5=rec["md5"],
                best_path=rec["best_path"],
                thumb_path=rec["thumb_path"],
                quality_tier=rec["best_tier"],
                source=rec["source"],
                in_pic=rec["in_pic"],
                in_emoji=rec["in_emoji"],
                month=rec["month"],
                file_size=rec["best_size"],
                mtime=rec["mtime"],
                real_format=fmt,
                width=w,
                height=h,
                is_animated=is_anim,
            )
        )

    # Sort newest-first so indexing starts from the most recent memes
    results.sort(key=lambda r: r.mtime, reverse=True)
    return results


def composite_alpha_smart(img: Image.Image, for_ocr: bool = False) -> Image.Image:
    """Convert any PIL image mode to RGB cleanly.

    For RGBA/LA/PA stickers with transparent backgrounds, chooses a contrasting background
    (white for dark ink, dark gray for white ink when `for_ocr=True`) so transparent memes
    don't turn into unreadable solid-black rectangles.
    """
    if img.mode == "RGB":
        return img

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg_color = (255, 255, 255)
        if for_ocr:
            arr = np.asarray(rgba)
            alpha = arr[:, :, 3]
            visible = alpha > 40
            if np.any(visible):
                mean_luma = float(arr[:, :, :3][visible].mean())
                if mean_luma > 215.0:
                    bg_color = (32, 32, 32)
        bg = Image.new("RGB", rgba.size, bg_color)
        bg.paste(rgba, mask=rgba.split()[3])
        return bg

    return img.convert("RGB")


def load_representative_frames(
    path: str | Path,
    max_frames: int = 3,
    for_ocr: bool = False,
) -> tuple[list[Image.Image], tuple[int, int], bool]:
    """Load up to `max_frames` RGB frames from a static or animated image.

    Returns (frames, (width, height), is_animated).
    """
    with Image.open(path) as im:
        n_frames = getattr(im, "n_frames", 1) or 1
        is_animated = n_frames > 1

        if not is_animated:
            im_fixed = ImageOps.exif_transpose(im)
            rgb = composite_alpha_smart(im_fixed, for_ocr=for_ocr)
            return ([rgb], rgb.size, False)

        # Pick well-spaced indices (avoid only frame 0 which can be blank/fade-in)
        if n_frames <= max_frames:
            indices = list(range(n_frames))
        else:
            indices = sorted({0, n_frames // 2, int(n_frames * 0.8)})[:max_frames]

        frames: list[Image.Image] = []
        size = im.size
        for idx in indices:
            try:
                im.seek(idx)
                frame = composite_alpha_smart(im.copy(), for_ocr=for_ocr)
                frames.append(frame)
                size = frame.size
            except EOFError:
                break

        if not frames:
            im.seek(0)
            frame = composite_alpha_smart(im.copy(), for_ocr=for_ocr)
            frames.append(frame)
            size = frame.size

        return (frames, size, True)
