from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .scanner import ScannedImage

# Matches CJK Unified Ideographs, Hiragana, Katakana, Hangul
CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
ASCII_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_fts(text: str) -> str:
    """Convert mixed Chinese/Japanese/English OCR text into FTS5-friendly tokens.

    - Keeps lowercase ASCII/number words intact (e.g. 'cuda', 'oom', '404').
    - For every CJK run, emits all character bigrams AND unigrams so 1-char,
      2-char, and arbitrary Chinese substring queries all hit FTS5 cleanly.
    """
    if not text:
        return ""
    lowered = text.lower()
    tokens: list[str] = []

    for m in ASCII_WORD_RE.finditer(lowered):
        tokens.append(m.group(0))

    for m in CJK_RUN_RE.finditer(lowered):
        run = m.group(0)
        n = len(run)
        for i in range(n):
            tokens.append(run[i])
            if i + 1 < n:
                tokens.append(run[i : i + 2])

    return " ".join(tokens)


def extract_query_terms(query: str) -> tuple[list[str], list[str]]:
    """Extract FTS terms for a user query.

    Returns (strict_terms, relaxed_terms):
      - strict_terms: ASCII words + CJK bigrams (or unigrams only for 1-char CJK segments)
      - relaxed_terms: same bigrams/words (NEVER explodes multi-char Chinese queries into single chars,
        which would cause noisy false positives like matching '二次元' against any text containing '次').
    """
    lowered = query.strip().lower()
    if not lowered:
        return ([], [])

    strict: list[str] = []
    relaxed: list[str] = []

    for m in ASCII_WORD_RE.finditer(lowered):
        w = m.group(0)
        strict.append(w)
        relaxed.append(w)

    for m in CJK_RUN_RE.finditer(lowered):
        run = m.group(0)
        n = len(run)
        if n == 1:
            strict.append(run)
            relaxed.append(run)
        else:
            for i in range(n - 1):
                bg = run[i : i + 2]
                strict.append(bg)
                relaxed.append(bg)

    strict = list(dict.fromkeys(strict))
    relaxed = list(dict.fromkeys(relaxed))
    return (strict, relaxed)


def _fts_quote(term: str) -> str:
    safe = term.replace('"', '""')
    return f'"{safe}"'


class VectorIndex:
    """Thread-safe in-memory float32 matrix of L2-normalized image embeddings.

    At 75,000 images x 1152 dims, float32 uses ~345 MB RAM and exact cosine search
    across all 75,000 vectors takes ~8-12 ms on CPU via BLAS.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self._vecs: np.ndarray | None = None
        self._id_to_row: dict[int, int] = {}
        self._count: int = 0
        self._dim: int = 0

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    @property
    def dim(self) -> int:
        with self._lock:
            return self._dim

    def load_all(self, rows: Iterable[tuple[int, bytes, int]]) -> int:
        ids_list: list[int] = []
        vecs_list: list[np.ndarray] = []
        dim = 0

        for img_id, blob, d in rows:
            if not blob or d <= 0:
                continue
            arr = np.frombuffer(blob, dtype=np.float16)
            if arr.size != d:
                continue
            if dim == 0:
                dim = d
            elif d != dim:
                continue
            ids_list.append(img_id)
            vecs_list.append(arr.astype(np.float32))

        with self._lock:
            if not ids_list:
                self._ids = np.empty((0,), dtype=np.int64)
                self._vecs = None
                self._id_to_row = {}
                self._count = 0
                self._dim = 0
                return 0

            n = len(ids_list)
            cap = max(n, 1024)
            self._ids = np.empty((cap,), dtype=np.int64)
            self._ids[:n] = ids_list
            self._vecs = np.empty((cap, dim), dtype=np.float32)
            self._vecs[:n] = np.vstack(vecs_list)
            self._id_to_row = {img_id: idx for idx, img_id in enumerate(ids_list)}
            self._count = n
            self._dim = dim
            return n

    def upsert_batch(self, items: list[tuple[int, np.ndarray]]) -> None:
        if not items:
            return
        with self._lock:
            for img_id, vec in items:
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(v))
                if norm > 0:
                    v = v / norm
                d = v.size

                if self._vecs is None:
                    cap = max(1024, len(items) * 2)
                    self._ids = np.empty((cap,), dtype=np.int64)
                    self._vecs = np.empty((cap, d), dtype=np.float32)
                    self._dim = d
                elif d != self._dim:
                    continue

                row = self._id_to_row.get(img_id)
                if row is not None:
                    self._vecs[row] = v
                else:
                    if self._count >= self._ids.shape[0]:
                        new_cap = max(self._ids.shape[0] * 2, self._count + 1024)
                        new_ids = np.empty((new_cap,), dtype=np.int64)
                        new_ids[: self._count] = self._ids[: self._count]
                        new_vecs = np.empty((new_cap, self._dim), dtype=np.float32)
                        new_vecs[: self._count] = self._vecs[: self._count]
                        self._ids = new_ids
                        self._vecs = new_vecs

                    idx = self._count
                    self._ids[idx] = img_id
                    self._vecs[idx] = v
                    self._id_to_row[img_id] = idx
                    self._count += 1

    def get_vector(self, img_id: int) -> np.ndarray | None:
        with self._lock:
            row = self._id_to_row.get(img_id)
            if row is None or self._vecs is None:
                return None
            return self._vecs[row].copy()

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 200,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        with self._lock:
            if self._count == 0 or self._vecs is None:
                return []
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            if q.size != self._dim:
                return []
            norm = float(np.linalg.norm(q))
            if norm > 0:
                q = q / norm

            if allowed_ids is not None:
                if not allowed_ids:
                    return []
                rows = [self._id_to_row[i] for i in allowed_ids if i in self._id_to_row]
                if not rows:
                    return []
                row_idx = np.array(rows, dtype=np.int64)
                sub_vecs = self._vecs[row_idx]
                scores = sub_vecs @ q
                k = min(top_k, scores.size)
                if k == scores.size:
                    order = np.argsort(-scores)
                else:
                    part = np.argpartition(-scores, k)[:k]
                    order = part[np.argsort(-scores[part])]
                return [(int(self._ids[row_idx[i]]), float(scores[i])) for i in order]

            active_vecs = self._vecs[: self._count]
            scores = active_vecs @ q
            k = min(top_k, self._count)
            if k == self._count:
                order = np.argsort(-scores)
            else:
                part = np.argpartition(-scores, k)[:k]
                order = part[np.argsort(-scores[part])]
            return [(int(self._ids[i]), float(scores[i])) for i in order]


class ImageDatabase:
    """SQLite metadata + FTS5 OCR index + in-memory VectorIndex wrapper."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.vectors = VectorIndex()
        self._init_schema()
        self._load_vectors()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-32000;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        md5 TEXT UNIQUE NOT NULL,
                        best_path TEXT NOT NULL,
                        thumb_path TEXT,
                        quality_tier INTEGER NOT NULL DEFAULT 1,
                        source TEXT NOT NULL,
                        in_pic INTEGER NOT NULL DEFAULT 0,
                        in_emoji INTEGER NOT NULL DEFAULT 0,
                        month TEXT NOT NULL,
                        file_size INTEGER NOT NULL DEFAULT 0,
                        mtime REAL NOT NULL,
                        real_format TEXT NOT NULL DEFAULT '',
                        width INTEGER NOT NULL DEFAULT 0,
                        height INTEGER NOT NULL DEFAULT 0,
                        is_animated INTEGER NOT NULL DEFAULT 0,
                        ocr_text TEXT,
                        ocr_status INTEGER NOT NULL DEFAULT 0,
                        embed_status INTEGER NOT NULL DEFAULT 0,
                        embedding BLOB,
                        embed_dim INTEGER NOT NULL DEFAULT 0,
                        indexed_at REAL
                    );

                    CREATE INDEX IF NOT EXISTS idx_images_mtime ON images(mtime DESC);
                    CREATE INDEX IF NOT EXISTS idx_images_embed_pending ON images(embed_status, mtime DESC);
                    CREATE INDEX IF NOT EXISTS idx_images_ocr_pending ON images(ocr_status, mtime DESC);
                    CREATE INDEX IF NOT EXISTS idx_images_month ON images(month);
                    CREATE INDEX IF NOT EXISTS idx_images_source ON images(in_pic, in_emoji);
                    CREATE INDEX IF NOT EXISTS idx_images_anim ON images(is_animated);

                    CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
                        tokens,
                        tokenize='unicode61 remove_diacritics 2'
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _load_vectors(self) -> None:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT id, embedding, embed_dim FROM images WHERE embed_status = 1 AND embedding IS NOT NULL"
            )
            self.vectors.load_all((row["id"], row["embedding"], row["embed_dim"]) for row in cur)
        finally:
            conn.close()

    def get_known_headers(self) -> dict[str, tuple[str, str, int, int, bool]]:
        """Return existing md5 -> (best_path, real_format, width, height, is_animated) for fast rescans."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT md5, best_path, real_format, width, height, is_animated FROM images"
            ).fetchall()
            return {
                r["md5"]: (
                    r["best_path"],
                    r["real_format"],
                    int(r["width"]),
                    int(r["height"]),
                    bool(r["is_animated"]),
                )
                for r in rows
            }
        finally:
            conn.close()

    def upsert_scanned_images(self, scanned: list[ScannedImage]) -> tuple[int, int]:
        """Insert new images or upgrade existing ones (higher quality tier / newer mtime).

        Returns (inserted_count, updated_count).
        """
        if not scanned:
            return (0, 0)

        inserted = 0
        updated = 0
        with self._write_lock:
            conn = self._connect()
            try:
                existing: dict[str, tuple[int, int, float, str | None, int, int]] = {}
                for row in conn.execute(
                    "SELECT id, md5, quality_tier, mtime, thumb_path, in_pic, in_emoji FROM images"
                ):
                    existing[row["md5"]] = (
                        row["id"],
                        row["quality_tier"],
                        row["mtime"],
                        row["thumb_path"],
                        row["in_pic"],
                        row["in_emoji"],
                    )

                to_insert: list[tuple] = []
                to_update: list[tuple] = []

                for item in scanned:
                    ex = existing.get(item.md5)
                    if ex is None:
                        to_insert.append(
                            (
                                item.md5,
                                item.best_path,
                                item.thumb_path,
                                item.quality_tier,
                                item.source,
                                1 if item.in_pic else 0,
                                1 if item.in_emoji else 0,
                                item.month,
                                item.file_size,
                                item.mtime,
                                item.real_format,
                                item.width,
                                item.height,
                                1 if item.is_animated else 0,
                            )
                        )
                    else:
                        ex_id, ex_tier, ex_mtime, ex_thumb, ex_pic, ex_emoji = ex
                        need_upgrade = item.quality_tier > ex_tier
                        need_mtime = item.mtime > ex_mtime + 1.0
                        need_thumb = (ex_thumb is None) and (item.thumb_path is not None)
                        new_pic = 1 if (ex_pic or item.in_pic) else 0
                        new_emoji = 1 if (ex_emoji or item.in_emoji) else 0
                        need_flags = (new_pic != ex_pic) or (new_emoji != ex_emoji)

                        if need_upgrade or need_mtime or need_thumb or need_flags:
                            to_update.append(
                                (
                                    item.best_path if need_upgrade else None,
                                    item.quality_tier if need_upgrade else None,
                                    item.file_size if need_upgrade else None,
                                    item.real_format if need_upgrade else None,
                                    item.width if need_upgrade else None,
                                    item.height if need_upgrade else None,
                                    (1 if item.is_animated else 0) if need_upgrade else None,
                                    item.thumb_path if need_thumb else None,
                                    max(ex_mtime, item.mtime),
                                    item.month if need_mtime else None,
                                    new_pic,
                                    new_emoji,
                                    ex_id,
                                )
                            )

                if to_insert:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO images (
                            md5, best_path, thumb_path, quality_tier, source,
                            in_pic, in_emoji, month, file_size, mtime,
                            real_format, width, height, is_animated
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        to_insert,
                    )
                    inserted = len(to_insert)

                if to_update:
                    conn.executemany(
                        """
                        UPDATE images SET
                            best_path = COALESCE(?, best_path),
                            quality_tier = COALESCE(?, quality_tier),
                            file_size = COALESCE(?, file_size),
                            real_format = COALESCE(?, real_format),
                            width = COALESCE(?, width),
                            height = COALESCE(?, height),
                            is_animated = COALESCE(?, is_animated),
                            thumb_path = COALESCE(?, thumb_path),
                            mtime = ?,
                            month = COALESCE(?, month),
                            in_pic = ?,
                            in_emoji = ?
                        WHERE id = ?
                        """,
                        to_update,
                    )
                    updated = len(to_update)

                conn.commit()
            finally:
                conn.close()

        return (inserted, updated)

    def upsert_single_scanned(self, item: ScannedImage) -> int:
        """Upsert a single image (used by real-time watchdog) and return its image id."""
        with self._write_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT id, quality_tier, mtime, thumb_path, in_pic, in_emoji FROM images WHERE md5 = ?",
                    (item.md5,),
                ).fetchone()
                if row is None:
                    cur = conn.execute(
                        """
                        INSERT INTO images (
                            md5, best_path, thumb_path, quality_tier, source,
                            in_pic, in_emoji, month, file_size, mtime,
                            real_format, width, height, is_animated
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item.md5,
                            item.best_path,
                            item.thumb_path,
                            item.quality_tier,
                            item.source,
                            1 if item.in_pic else 0,
                            1 if item.in_emoji else 0,
                            item.month,
                            item.file_size,
                            item.mtime,
                            item.real_format,
                            item.width,
                            item.height,
                            1 if item.is_animated else 0,
                        ),
                    )
                    conn.commit()
                    return int(cur.lastrowid)

                img_id = int(row["id"])
                need_upgrade = item.quality_tier > row["quality_tier"]
                need_mtime = item.mtime > row["mtime"] + 1.0
                need_thumb = (row["thumb_path"] is None) and (item.thumb_path is not None)
                new_pic = 1 if (row["in_pic"] or item.in_pic) else 0
                new_emoji = 1 if (row["in_emoji"] or item.in_emoji) else 0

                if need_upgrade or need_mtime or need_thumb or new_pic != row["in_pic"] or new_emoji != row["in_emoji"]:
                    conn.execute(
                        """
                        UPDATE images SET
                            best_path = COALESCE(?, best_path),
                            quality_tier = COALESCE(?, quality_tier),
                            file_size = COALESCE(?, file_size),
                            real_format = COALESCE(?, real_format),
                            width = COALESCE(?, width),
                            height = COALESCE(?, height),
                            is_animated = COALESCE(?, is_animated),
                            thumb_path = COALESCE(?, thumb_path),
                            mtime = ?,
                            month = COALESCE(?, month),
                            in_pic = ?,
                            in_emoji = ?
                        WHERE id = ?
                        """,
                        (
                            item.best_path if need_upgrade else None,
                            item.quality_tier if need_upgrade else None,
                            item.file_size if need_upgrade else None,
                            item.real_format if need_upgrade else None,
                            item.width if need_upgrade else None,
                            item.height if need_upgrade else None,
                            (1 if item.is_animated else 0) if need_upgrade else None,
                            item.thumb_path if need_thumb else None,
                            max(row["mtime"], item.mtime),
                            item.month if need_mtime else None,
                            new_pic,
                            new_emoji,
                            img_id,
                        ),
                    )
                    conn.commit()
                return img_id
            finally:
                conn.close()

    def get_pending_embed_chunk(self, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch newest-first images that still need SigLIP 2 embedding."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, md5, best_path, thumb_path, real_format, width, height,
                       is_animated, embed_status, ocr_status
                FROM images
                WHERE embed_status = 0
                ORDER BY mtime DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_pending_ocr_chunk(self, limit: int = 64) -> list[dict[str, Any]]:
        """Fetch newest-first images that still need RapidOCR recognition."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, md5, best_path, thumb_path, real_format, width, height,
                       is_animated, embed_status, ocr_status
                FROM images
                WHERE ocr_status = 0
                ORDER BY mtime DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_pending_chunk(self, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch newest-first images that still need embedding or OCR."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, md5, best_path, thumb_path, real_format, width, height,
                       is_animated, embed_status, ocr_status
                FROM images
                WHERE embed_status = 0 OR ocr_status = 0
                ORDER BY mtime DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_images_by_ids_for_indexing(self, ids: list[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        conn = self._connect()
        try:
            placeholders = ",".join("?" for _ in ids)
            rows = conn.execute(
                f"""
                SELECT id, md5, best_path, thumb_path, real_format, width, height,
                       is_animated, embed_status, ocr_status
                FROM images
                WHERE id IN ({placeholders})
                """,
                ids,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def save_embeddings(
        self,
        results: list[tuple[int, np.ndarray | None, int, int, bool]],
    ) -> None:
        """Persist computed embeddings and update in-memory vector store.

        Each tuple: (img_id, vec_or_None, width, height, is_animated).
        """
        if not results:
            return
        now = time.time()
        vec_updates: list[tuple[int, np.ndarray]] = []

        with self._write_lock:
            conn = self._connect()
            try:
                for img_id, vec, w, h, is_anim in results:
                    if vec is None:
                        conn.execute(
                            "UPDATE images SET embed_status = -1, indexed_at = ? WHERE id = ?",
                            (now, img_id),
                        )
                    else:
                        v = np.asarray(vec, dtype=np.float32).reshape(-1)
                        norm = float(np.linalg.norm(v))
                        if norm > 0:
                            v = v / norm
                        blob = v.astype(np.float16).tobytes()
                        conn.execute(
                            """
                            UPDATE images SET
                                embed_status = 1,
                                embedding = ?,
                                embed_dim = ?,
                                width = CASE WHEN ? > 0 THEN ? ELSE width END,
                                height = CASE WHEN ? > 0 THEN ? ELSE height END,
                                is_animated = CASE WHEN ? = 1 THEN 1 ELSE is_animated END,
                                indexed_at = ?
                            WHERE id = ?
                            """,
                            (blob, v.size, w, w, h, h, 1 if is_anim else 0, now, img_id),
                        )
                        vec_updates.append((img_id, v))
                conn.commit()
            finally:
                conn.close()

        if vec_updates:
            self.vectors.upsert_batch(vec_updates)

    def save_ocr_results(self, results: list[tuple[int, str | None]]) -> None:
        """Persist OCR text and update FTS5 table.

        Each tuple: (img_id, ocr_text_or_None_if_failed). Empty string "" means succeeded with no text.
        """
        if not results:
            return
        now = time.time()

        with self._write_lock:
            conn = self._connect()
            try:
                for img_id, text in results:
                    if text is None:
                        conn.execute(
                            "UPDATE images SET ocr_status = -1, indexed_at = ? WHERE id = ?",
                            (now, img_id),
                        )
                        continue

                    cleaned = text.strip()
                    conn.execute(
                        """
                        UPDATE images SET
                            ocr_text = ?,
                            ocr_status = 1,
                            indexed_at = ?
                        WHERE id = ?
                        """,
                        (cleaned, now, img_id),
                    )
                    conn.execute("DELETE FROM images_fts WHERE rowid = ?", (img_id,))
                    if cleaned:
                        tok = tokenize_for_fts(cleaned)
                        if tok:
                            conn.execute(
                                "INSERT INTO images_fts (rowid, tokens) VALUES (?, ?)",
                                (img_id, tok),
                            )
                conn.commit()
            finally:
                conn.close()

    def search_fts(
        self,
        query: str,
        limit: int = 200,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Full-text OCR search using CJK bigram + ASCII FTS5 index.

        Returns list of (image_id, score) sorted descending (higher is better).
        """
        strict_terms, relaxed_terms = extract_query_terms(query)
        if not strict_terms:
            return []

        conn = self._connect()
        try:
            def run_match(expr: str, lim: int) -> list[tuple[int, float]]:
                try:
                    rows = conn.execute(
                        """
                        SELECT rowid AS image_id, bm25(images_fts) AS rank
                        FROM images_fts
                        WHERE images_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (expr, lim),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return []
                out: list[tuple[int, float]] = []
                for r in rows:
                    iid = int(r["image_id"])
                    if allowed_ids is not None and iid not in allowed_ids:
                        continue
                    # bm25() in SQLite FTS5 is negative (more negative = better)
                    out.append((iid, float(-r["rank"])))
                return out

            fetch_limit = limit * 4 if allowed_ids is not None else limit
            strict_expr = " AND ".join(_fts_quote(t) for t in strict_terms)
            hits = run_match(strict_expr, fetch_limit)

            # Fallback to OR when strict AND yields few hits on multi-term query
            if len(hits) < 15 and len(relaxed_terms) > 1:
                seen = {iid for iid, _ in hits}
                relaxed_expr = " OR ".join(_fts_quote(t) for t in relaxed_terms[:24])
                extra = run_match(relaxed_expr, fetch_limit)
                for iid, sc in extra:
                    if iid not in seen:
                        hits.append((iid, sc * 0.45))
                        seen.add(iid)

            return hits[:limit]
        finally:
            conn.close()

    def filter_image_ids(
        self,
        source: str | None = None,
        month: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        only_animated: bool = False,
        only_has_text: bool = False,
    ) -> set[int] | None:
        """Return matching image IDs when any filter is active, or None if unfiltered."""
        clauses: list[str] = []
        params: list[Any] = []

        if source == "pic":
            clauses.append("in_pic = 1")
        elif source == "emoji":
            clauses.append("in_emoji = 1")
        if month:
            clauses.append("month = ?")
            params.append(month)
        if since_ts is not None:
            clauses.append("mtime >= ?")
            params.append(since_ts)
        if until_ts is not None:
            clauses.append("mtime <= ?")
            params.append(until_ts)
        if only_animated:
            clauses.append("is_animated = 1")
        if only_has_text:
            clauses.append("ocr_text IS NOT NULL AND ocr_text != ''")

        if not clauses:
            return None

        where = " AND ".join(clauses)
        conn = self._connect()
        try:
            rows = conn.execute(f"SELECT id FROM images WHERE {where}", params).fetchall()
            return {int(r["id"]) for r in rows}
        finally:
            conn.close()

    def get_images_by_ids(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        conn = self._connect()
        try:
            placeholders = ",".join("?" for _ in ids)
            rows = conn.execute(
                f"""
                SELECT id, md5, best_path, thumb_path, quality_tier, source,
                       in_pic, in_emoji, month, file_size, mtime, real_format,
                       width, height, is_animated, ocr_text, ocr_status, embed_status
                FROM images
                WHERE id IN ({placeholders})
                """,
                ids,
            ).fetchall()
            return {int(r["id"]): dict(r) for r in rows}
        finally:
            conn.close()

    def get_image(self, image_id: int) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT id, md5, best_path, thumb_path, quality_tier, source,
                       in_pic, in_emoji, month, file_size, mtime, real_format,
                       width, height, is_animated, ocr_text, ocr_status, embed_status
                FROM images
                WHERE id = ?
                """,
                (image_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def browse_recent(
        self,
        offset: int = 0,
        limit: int = 60,
        source: str | None = None,
        month: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        only_animated: bool = False,
        only_has_text: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses: list[str] = []
        params: list[Any] = []

        if source == "pic":
            clauses.append("in_pic = 1")
        elif source == "emoji":
            clauses.append("in_emoji = 1")
        if month:
            clauses.append("month = ?")
            params.append(month)
        if since_ts is not None:
            clauses.append("mtime >= ?")
            params.append(since_ts)
        if until_ts is not None:
            clauses.append("mtime <= ?")
            params.append(until_ts)
        if only_animated:
            clauses.append("is_animated = 1")
        if only_has_text:
            clauses.append("ocr_text IS NOT NULL AND ocr_text != ''")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            total = int(conn.execute(f"SELECT COUNT(*) FROM images {where}", params).fetchone()[0])
            rows = conn.execute(
                f"""
                SELECT id, md5, best_path, thumb_path, quality_tier, source,
                       in_pic, in_emoji, month, file_size, mtime, real_format,
                       width, height, is_animated, ocr_text, ocr_status, embed_status
                FROM images
                {where}
                ORDER BY mtime DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            return ([dict(r) for r in rows], total)
        finally:
            conn.close()

    def retry_failed(self) -> int:
        """Reset failed embedding/OCR rows back to pending (0) so the indexer retries them."""
        with self._write_lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE images
                    SET
                        embed_status = CASE WHEN embed_status = -1 THEN 0 ELSE embed_status END,
                        ocr_status = CASE WHEN ocr_status = -1 THEN 0 ELSE ocr_status END
                    WHERE embed_status = -1 OR ocr_status = -1
                    """
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def get_stats(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN embed_status = 1 THEN 1 ELSE 0 END) AS embedded,
                    SUM(CASE WHEN embed_status = -1 THEN 1 ELSE 0 END) AS embed_failed,
                    SUM(CASE WHEN ocr_status = 1 THEN 1 ELSE 0 END) AS ocr_done,
                    SUM(CASE WHEN ocr_status = -1 THEN 1 ELSE 0 END) AS ocr_failed,
                    SUM(CASE WHEN ocr_text IS NOT NULL AND ocr_text != '' THEN 1 ELSE 0 END) AS has_text,
                    SUM(CASE WHEN in_pic = 1 THEN 1 ELSE 0 END) AS pic_count,
                    SUM(CASE WHEN in_emoji = 1 THEN 1 ELSE 0 END) AS emoji_count,
                    SUM(CASE WHEN is_animated = 1 THEN 1 ELSE 0 END) AS gif_count
                FROM images
                """
            ).fetchone()
            months = [
                {"month": r["month"], "count": int(r["cnt"])}
                for r in conn.execute(
                    "SELECT month, COUNT(*) AS cnt FROM images GROUP BY month ORDER BY month DESC"
                ).fetchall()
            ]
            return {
                "total": int(row["total"] or 0),
                "embedded": int(row["embedded"] or 0),
                "embed_failed": int(row["embed_failed"] or 0),
                "ocr_done": int(row["ocr_done"] or 0),
                "ocr_failed": int(row["ocr_failed"] or 0),
                "has_text": int(row["has_text"] or 0),
                "pic_count": int(row["pic_count"] or 0),
                "emoji_count": int(row["emoji_count"] or 0),
                "gif_count": int(row["gif_count"] or 0),
                "vectors_loaded": self.vectors.count,
                "months": months,
            }
        finally:
            conn.close()
