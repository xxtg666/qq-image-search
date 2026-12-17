from __future__ import annotations

import ctypes
import io
import os
import shutil
import struct
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

from PIL import Image, ImageOps

from .scanner import EXT_BY_FORMAT, composite_alpha_smart

CF_DIB = 8
CF_HDROP = 15
GMEM_MOVEABLE = 0x0002
GMEM_ZEROINIT = 0x0040

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)

_kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = ctypes.c_void_p
_kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
_kernel32.GlobalUnlock.restype = wintypes.BOOL
_kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
_kernel32.GlobalFree.restype = ctypes.c_void_p

_user32.OpenClipboard.argtypes = [wintypes.HWND]
_user32.OpenClipboard.restype = wintypes.BOOL
_user32.CloseClipboard.argtypes = []
_user32.CloseClipboard.restype = wintypes.BOOL
_user32.EmptyClipboard.argtypes = []
_user32.EmptyClipboard.restype = wintypes.BOOL
_user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
_user32.SetClipboardData.restype = ctypes.c_void_p


def _set_clipboard_bytes(fmt: int, data: bytes) -> None:
    """Safely write raw bytes to the Windows clipboard under the given Win32 format."""
    # Retry briefly in case another app holds the clipboard lock
    opened = False
    for _ in range(8):
        if _user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.05)
    if not opened:
        raise RuntimeError("无法打开 Windows 剪贴板（可能正被其他程序占用）")

    hmem = None
    try:
        _user32.EmptyClipboard()
        hmem = _kernel32.GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, len(data))
        if not hmem:
            raise MemoryError("GlobalAlloc failed")
        ptr = _kernel32.GlobalLock(hmem)
        if not ptr:
            raise MemoryError("GlobalLock failed")
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            _kernel32.GlobalUnlock(hmem)

        if not _user32.SetClipboardData(fmt, hmem):
            err = ctypes.get_last_error()
            raise RuntimeError(f"SetClipboardData failed (Win32 error {err})")
        # Ownership transferred to Windows upon success
        hmem = None
    finally:
        if hmem:
            _kernel32.GlobalFree(hmem)
        _user32.CloseClipboard()


def _copy_as_dib(path: Path) -> None:
    """Copy a static image as CF_DIB bitmap so Ctrl+V in QQ always pastes an inline picture."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = composite_alpha_smart(im, for_ocr=False)
        buf = io.BytesIO()
        rgb.save(buf, format="BMP")
        dib_bytes = buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER
    _set_clipboard_bytes(CF_DIB, dib_bytes)


def _prepare_clean_extension_path(path: Path, md5: str, real_format: str, cache_dir: Path) -> Path:
    """Ensure the file path has an extension matching its real magic-byte format (critical for GIFs)."""
    desired_ext = EXT_BY_FORMAT.get(real_format, path.suffix.lower() or ".png")
    if path.suffix.lower() == desired_ext:
        return path

    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{md5}{desired_ext}"
    if not target.exists():
        shutil.copy2(path, target)
        _prune_cache_dir(cache_dir, max_files=60)
    return target


def _prune_cache_dir(cache_dir: Path, max_files: int = 60) -> None:
    try:
        files = sorted(cache_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[max_files:]:
            try:
                old.unlink()
            except OSError:
                pass
    except OSError:
        pass


def _copy_as_file_drop(path: Path) -> None:
    """Copy a file path as CF_HDROP (equivalent to Explorer Ctrl+C), preserving GIF animation."""
    norm = os.path.normpath(str(path))
    # DROPFILES header: pFiles=20, pt.x=0, pt.y=0, fNC=0, fWide=1 (UTF-16LE)
    header = struct.pack("<IIIII", 20, 0, 0, 0, 1)
    payload = norm.encode("utf-16-le") + b"\x00\x00\x00\x00"
    _set_clipboard_bytes(CF_HDROP, header + payload)


def copy_image_to_clipboard(
    path: str | Path,
    md5: str,
    real_format: str,
    is_animated: bool,
    cache_dir: Path,
    mode: str = "auto",
) -> dict[str, str]:
    """Copy QQ image to Windows clipboard ready for Ctrl+V into QQ chat.

    - mode='auto': animated GIF/WebP -> CF_HDROP with guaranteed true extension;
                   static image -> CF_DIB bitmap (always pastes inline in QQ).
    - mode='file': always CF_HDROP with corrected extension.
    - mode='image': always CF_DIB bitmap.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"图片文件不存在: {src}")

    use_file = (mode == "file") or (mode == "auto" and (is_animated or real_format == "gif"))
    if use_file:
        clean_path = _prepare_clean_extension_path(src, md5, real_format, cache_dir)
        _copy_as_file_drop(clean_path)
        return {"mode_used": "file", "path": str(clean_path)}

    _copy_as_dib(src)
    return {"mode_used": "image", "path": str(src)}


def reveal_in_explorer(path: str | Path) -> None:
    """Open Windows Explorer and select the exact target file (safe with spaces/commas/Unicode)."""
    norm = os.path.normpath(os.path.abspath(str(path)))
    if not os.path.exists(norm):
        raise FileNotFoundError(f"文件不存在: {norm}")

    try:
        ole32 = ctypes.WinDLL("ole32")
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)

        ole32.CoInitialize.argtypes = [ctypes.c_void_p]
        ole32.CoInitialize.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None

        shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
        shell32.ILCreateFromPathW.restype = ctypes.c_void_p
        shell32.SHOpenFolderAndSelectItems.argtypes = [
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
        shell32.ILFree.argtypes = [ctypes.c_void_p]
        shell32.ILFree.restype = None

        hr_co = ole32.CoInitialize(None)
        co_inited = hr_co in (0, 1)  # S_OK or S_FALSE
        try:
            pidl = shell32.ILCreateFromPathW(norm)
            if pidl:
                try:
                    hr = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
                    if hr == 0:
                        return
                finally:
                    shell32.ILFree(pidl)
        finally:
            if co_inited:
                ole32.CoUninitialize()
    except Exception:
        pass

    # Fallback: pass raw command line string so quotes wrap ONLY the path, not `/select,`
    subprocess.Popen(f'explorer.exe /select,"{norm}"')
