from __future__ import annotations

import time
from typing import Any

from PIL import Image

from .db import ImageDatabase
from .models import SiglipEmbedder
from .scanner import composite_alpha_smart


class HybridSearchEngine:
    """Hybrid meme & image search combining RapidOCR FTS5 and SigLIP 2 semantic vectors."""

    def __init__(self, db: ImageDatabase, embedder: SiglipEmbedder) -> None:
        self.db = db
        self.embedder = embedder

    def search_text(
        self,
        query: str,
        mode: str = "hybrid",  # 'hybrid' | 'semantic' | 'ocr'
        limit: int = 80,
        source: str | None = None,
        month: str | None = None,
        days: int | None = None,
        only_animated: bool = False,
        only_has_text: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = query.strip()

        since_ts = (time.time() - days * 86400.0) if (days and days > 0) else None

        if not q:
            items, total = self.db.browse_recent(
                offset=0,
                limit=limit,
                source=source,
                month=month,
                since_ts=since_ts,
                only_animated=only_animated,
                only_has_text=only_has_text,
            )
            return {
                "query": "",
                "mode": "recent",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "total": total,
                "items": [self._format_item(row, score=0.0, match_type="recent") for row in items],
            }

        allowed_ids = self.db.filter_image_ids(
            source=source,
            month=month,
            since_ts=since_ts,
            only_animated=only_animated,
            only_has_text=only_has_text,
        )

        ocr_hits: list[tuple[int, float]] = []
        vec_hits: list[tuple[int, float]] = []

        if mode in ("hybrid", "ocr"):
            ocr_hits = self.db.search_fts(q, limit=max(limit * 3, 200), allowed_ids=allowed_ids)

        if mode in ("hybrid", "semantic") and self.db.vectors.count > 0:
            q_vec = self.embedder.encode_text(q)
            vec_hits = self.db.vectors.search(q_vec, top_k=max(limit * 3, 250), allowed_ids=allowed_ids)

        # Fetch candidate metadata in one SQL call
        cand_ids = list({iid for iid, _ in ocr_hits} | {iid for iid, _ in vec_hits})
        meta_map = self.db.get_images_by_ids(cand_ids)

        # Rank fusion (RRF + exact OCR substring boost + visual similarity weight)
        ocr_rank = {iid: idx for idx, (iid, _) in enumerate(ocr_hits)}
        vec_rank = {iid: idx for idx, (iid, _) in enumerate(vec_hits)}
        vec_score_map = dict(vec_hits)

        q_lower = q.lower()
        q_compact = "".join(q_lower.split())

        scored: list[tuple[int, float, str, float]] = []
        rrf_k = 30.0

        for iid in cand_ids:
            row = meta_map.get(iid)
            if not row:
                continue
            ocr_txt = (row.get("ocr_text") or "").lower()
            ocr_compact = "".join(ocr_txt.split())

            in_ocr = iid in ocr_rank
            in_vec = iid in vec_rank
            sim = vec_score_map.get(iid, 0.0)

            exact_hit = bool(q_compact and ocr_compact and (q_lower in ocr_txt or q_compact in ocr_compact))

            score = 0.0
            if mode == "ocr":
                if not in_ocr:
                    continue
                score = 1.0 / (rrf_k + ocr_rank[iid])
                if exact_hit:
                    score += 0.15
                match_type = "ocr_exact" if exact_hit else "ocr"
            elif mode == "semantic":
                if not in_vec:
                    continue
                score = sim
                match_type = "semantic"
            else:
                # Hybrid mode: balance OCR text precision and SigLIP 2 visual semantics
                if in_ocr:
                    score += 1.25 / (rrf_k + ocr_rank[iid])
                if exact_hit:
                    # Strong boost so exact text matches on memes/screenshots float to the top
                    score += 0.08
                if in_vec:
                    score += 1.0 / (rrf_k + vec_rank[iid])
                    # Extra nudge when raw SigLIP cosine similarity is notably strong
                    score += max(0.0, sim) * 0.04

                if exact_hit and in_vec:
                    match_type = "both"
                elif exact_hit or (in_ocr and not in_vec):
                    match_type = "ocr"
                elif in_ocr and in_vec:
                    match_type = "both"
                else:
                    match_type = "semantic"

            scored.append((iid, score, match_type, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:limit]

        items = [
            self._format_item(meta_map[iid], score=sc, match_type=mt, visual_sim=sim)
            for iid, sc, mt, sim in top
        ]

        return {
            "query": q,
            "mode": mode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "total": len(scored),
            "ocr_candidates": len(ocr_hits),
            "semantic_candidates": len(vec_hits),
            "items": items,
        }

    def search_by_image(
        self,
        image: Image.Image,
        limit: int = 80,
        source: str | None = None,
        month: str | None = None,
        days: int | None = None,
        only_animated: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.db.vectors.count == 0:
            return {
                "mode": "image",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "total": 0,
                "items": [],
            }

        since_ts = (time.time() - days * 86400.0) if (days and days > 0) else None
        allowed_ids = self.db.filter_image_ids(
            source=source,
            month=month,
            since_ts=since_ts,
            only_animated=only_animated,
        )

        rgb = composite_alpha_smart(image, for_ocr=False)
        q_vec = self.embedder.encode_images([rgb])[0]
        vec_hits = self.db.vectors.search(q_vec, top_k=limit, allowed_ids=allowed_ids)
        meta_map = self.db.get_images_by_ids([iid for iid, _ in vec_hits])

        items = [
            self._format_item(meta_map[iid], score=sim, match_type="similar", visual_sim=sim)
            for iid, sim in vec_hits
            if iid in meta_map
        ]

        return {
            "mode": "image",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "total": len(items),
            "items": items,
        }

    def search_similar_to_id(
        self,
        image_id: int,
        limit: int = 60,
        source: str | None = None,
        only_animated: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        vec = self.db.vectors.get_vector(image_id)
        if vec is None:
            return {
                "mode": "similar",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "total": 0,
                "items": [],
            }

        allowed_ids = self.db.filter_image_ids(source=source, only_animated=only_animated)
        vec_hits = self.db.vectors.search(vec, top_k=limit + 1, allowed_ids=allowed_ids)
        filtered = [(iid, sim) for iid, sim in vec_hits if iid != image_id][:limit]
        meta_map = self.db.get_images_by_ids([iid for iid, _ in filtered])

        items = [
            self._format_item(meta_map[iid], score=sim, match_type="similar", visual_sim=sim)
            for iid, sim in filtered
            if iid in meta_map
        ]
        return {
            "mode": "similar",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "total": len(items),
            "items": items,
        }

    @staticmethod
    def _format_item(
        row: dict[str, Any],
        score: float,
        match_type: str,
        visual_sim: float | None = None,
    ) -> dict[str, Any]:
        return {
            "id": row["id"],
            "md5": row["md5"],
            "source": row["source"],
            "in_pic": bool(row["in_pic"]),
            "in_emoji": bool(row["in_emoji"]),
            "month": row["month"],
            "mtime": row["mtime"],
            "file_size": row["file_size"],
            "real_format": row["real_format"],
            "width": row["width"],
            "height": row["height"],
            "is_animated": bool(row["is_animated"]),
            "quality_tier": row["quality_tier"],
            "ocr_text": row.get("ocr_text") or "",
            "score": round(score, 5),
            "visual_sim": round(visual_sim, 4) if visual_sim is not None else None,
            "match_type": match_type,
            "thumb_url": f"/api/images/{row['id']}/thumb",
            "full_url": f"/api/images/{row['id']}/full",
        }
