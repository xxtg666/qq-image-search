from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

QQ_NUM_RE = re.compile(r"^\d{5,13}$")


def _extract_qq_dirs_from_userdata_ini() -> list[Path]:
    """Read Tencent's standard UserDataInfo.ini to find custom Tencent Files root."""
    candidates: list[Path] = []
    ini_paths = [
        Path(r"C:\Users\Public\Documents\Tencent\QQ\UserDataInfo.ini"),
        Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Documents" / "Tencent" / "QQ" / "UserDataInfo.ini",
    ]
    for ini in ini_paths:
        if not ini.is_file():
            continue
        try:
            text = ini.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().lower() in ("userdatasavepath", "userdata"):
                p = Path(v.strip().strip('"'))
                if p.is_dir():
                    candidates.append(p)
    return candidates


def _candidate_tencent_roots() -> list[Path]:
    """Collect common locations where QQ NT stores `Tencent Files` on Windows."""
    roots: list[Path] = []
    roots.extend(_extract_qq_dirs_from_userdata_ini())

    user_profile = Path(os.environ.get("USERPROFILE", str(Path.home())))
    roots.extend(
        [
            user_profile / "Documents" / "Tencent Files",
            user_profile / "OneDrive" / "Documents" / "Tencent Files",
        ]
    )

    # Probe common install drives cleanly (fast directory-existence checks only)
    for drive in ("C", "D", "E", "F", "G"):
        dp = Path(f"{drive}:\\")
        if not dp.exists():
            continue
        roots.extend(
            [
                dp / "Tencent Files",
                dp / "Program Files" / "Tencent" / "Files" / "Tencent Files",
                dp / "Program Files (x86)" / "Tencent" / "Files" / "Tencent Files",
                dp / "Program Files" / "Tencent" / "QQ" / "Tencent Files",
                dp / "QQ" / "Tencent Files",
                dp / "Tencent" / "Tencent Files",
            ]
        )

    # Deduplicate by normalized lowercase path
    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        try:
            if not r.is_dir():
                continue
            key = os.path.normcase(os.path.normpath(str(r)))
            if key not in seen:
                seen.add(key)
                unique.append(r)
        except OSError:
            continue
    return unique


def _count_months_quick(folder: Path) -> int:
    try:
        return sum(1 for e in os.scandir(folder) if e.is_dir() and re.match(r"^\d{4}-\d{2}$", e.name))
    except OSError:
        return 0


def detect_qq_accounts() -> list[dict[str, Any]]:
    """Auto-discover QQ NT accounts containing `nt_qq/nt_data/Pic` or `Emoji/emoji-recv`."""
    accounts: list[dict[str, Any]] = []
    seen_accounts: set[str] = set()

    for root in _candidate_tencent_roots():
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue

        for entry in entries:
            if not entry.is_dir():
                continue
            if not QQ_NUM_RE.match(entry.name):
                continue

            nt_data = Path(entry.path) / "nt_qq" / "nt_data"
            pic_dir = nt_data / "Pic"
            emoji_dir = nt_data / "Emoji" / "emoji-recv"

            has_pic = pic_dir.is_dir()
            has_emoji = emoji_dir.is_dir()
            if not has_pic and not has_emoji:
                continue

            key = os.path.normcase(os.path.normpath(entry.path))
            if key in seen_accounts:
                continue
            seen_accounts.add(key)

            accounts.append(
                {
                    "qq": entry.name,
                    "account_dir": str(Path(entry.path)),
                    "pic_path": str(pic_dir) if has_pic else None,
                    "pic_months": _count_months_quick(pic_dir) if has_pic else 0,
                    "emoji_path": str(emoji_dir) if has_emoji else None,
                    "emoji_months": _count_months_quick(emoji_dir) if has_emoji else 0,
                }
            )

    # Sort accounts with more data months first
    accounts.sort(key=lambda a: (a["pic_months"] + a["emoji_months"]), reverse=True)
    return accounts


def resolve_user_input_path(raw_path: str) -> dict[str, Any]:
    """Inspect a user-supplied path and resolve QQ Pic / emoji-recv folders automatically.

    Accepts any of:
      - QQ account root (`.../Tencent Files/123456789`)
      - `.../nt_qq` or `.../nt_qq/nt_data`
      - Direct `.../Pic` or `.../emoji-recv` folder
    """
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        return {"ok": False, "error": "路径不能为空", "sources": []}

    p = Path(cleaned)
    if not p.exists() or not p.is_dir():
        return {"ok": False, "error": f"目录不存在：{cleaned}", "sources": []}

    sources: list[dict[str, Any]] = []

    # Check if user pasted an account folder, nt_qq, or nt_data
    for rel_pic, rel_emoji in (
        (Path("nt_qq/nt_data/Pic"), Path("nt_qq/nt_data/Emoji/emoji-recv")),
        (Path("nt_data/Pic"), Path("nt_data/Emoji/emoji-recv")),
        (Path("Pic"), Path("Emoji/emoji-recv")),
    ):
        pic_cand = p / rel_pic
        emoji_cand = p / rel_emoji
        if pic_cand.is_dir() or emoji_cand.is_dir():
            if pic_cand.is_dir():
                sources.append(
                    {
                        "name": "pic",
                        "label": "群聊图片",
                        "path": str(pic_cand),
                        "enabled": True,
                        "months": _count_months_quick(pic_cand),
                    }
                )
            if emoji_cand.is_dir():
                sources.append(
                    {
                        "name": "emoji",
                        "label": "群聊表情包",
                        "path": str(emoji_cand),
                        "enabled": True,
                        "months": _count_months_quick(emoji_cand),
                    }
                )
            return {"ok": True, "kind": "qq_account", "sources": sources}

    # Direct Pic / emoji-recv folder
    months = _count_months_quick(p)
    lower_name = p.name.lower()
    is_emoji = "emoji" in lower_name
    sources.append(
        {
            "name": "emoji" if is_emoji else "pic",
            "label": "群聊表情包" if is_emoji else "群聊图片",
            "path": str(p),
            "enabled": True,
            "months": months,
        }
    )
    warning = "" if months > 0 else "该目录下未检测到 YYYY-MM 月份子目录，请确认是否选择了 QQ NT 的 Pic 或 emoji-recv 目录。"
    return {"ok": True, "kind": "direct", "warning": warning, "sources": sources}
