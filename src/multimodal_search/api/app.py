"""
@module multimodal_search.api.app
@owns Public FastAPI HTTP endpoints for text, CLIP image, hybrid RRF, DINOv2 visual, and random search.
@invariants Queries <= 300 chars (control-char stripped); movements allowlisted; visual IDs strict UUIDs; no raw exception leaks.
@sideEffects In-memory per-IP rate-limit window + bounded inference semaphore; loads vector store & encoder weights on demand.
@verify uv run pytest tests/test_api.py
"""
from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
from ipaddress import ip_address
from typing import Iterator, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..embed.clip import encode_texts
from ..embed.movement import MOVEMENT_DATES
from ..search.hybrid import hybrid_search
from ..search.query import search as text_search
from ..store.chroma import get_collection

logger = logging.getLogger(__name__)

MAX_QUERY_LEN = 300
UUID_PATTERN = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")
VALID_MOVEMENTS: frozenset[str] = frozenset(MOVEMENT_DATES.keys())

RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("ART_API_RATE_LIMIT_PER_MIN", "120"))
RATE_LIMIT_MAX_TRACKED_IPS = 4096
MAX_CONCURRENT_INFERENCES = int(os.getenv("ART_API_MAX_CONCURRENCY", "4"))
INFERENCE_ACQUIRE_TIMEOUT_SEC = 15.0

_rate_lock = threading.Lock()
_ip_hits: dict[str, deque[float]] = {}
_inference_sem = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)

app = FastAPI(title="NGA Semantic Search")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)


def _extract_peer_ip(request: Request) -> str:
    """Resolve direct peer IP; behind a local reverse proxy, use rightmost XFF hop."""
    direct = request.client.host if request.client and request.client.host else "unknown"
    try:
        addr = ip_address(direct)
        is_trusted_local_proxy = addr.is_loopback or addr.is_private
    except ValueError:
        is_trusted_local_proxy = False

    if is_trusted_local_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            # Rightmost hop is appended by the immediate reverse proxy and cannot be spoofed by client XFF prefixes.
            candidate = xff.split(",")[-1].strip()
            if candidate:
                return candidate[:64]
    return direct[:64]


def _allow_request(ip: str, now: float | None = None) -> bool:
    """Bounded in-memory sliding-window rate check."""
    if RATE_LIMIT_MAX_REQUESTS <= 0:
        return True
    ts = time.monotonic() if now is None else now
    cutoff = ts - RATE_LIMIT_WINDOW_SEC

    with _rate_lock:
        bucket = _ip_hits.get(ip)
        if bucket is not None:
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
        else:
            if len(_ip_hits) >= RATE_LIMIT_MAX_TRACKED_IPS:
                stale = [k for k, v in _ip_hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del _ip_hits[k]
                if len(_ip_hits) >= RATE_LIMIT_MAX_TRACKED_IPS:
                    _ip_hits.pop(next(iter(_ip_hits)))
            bucket = deque()
            _ip_hits[ip] = bucket

        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            return False
        bucket.append(ts)
        return True


def reset_rate_limiter() -> None:
    """Clear rate-limit buckets (used by unit tests)."""
    with _rate_lock:
        _ip_hits.clear()


@contextmanager
def _inference_slot() -> Iterator[None]:
    acquired = _inference_sem.acquire(timeout=INFERENCE_ACQUIRE_TIMEOUT_SEC)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Search server is busy handling concurrent queries. Please retry in a few seconds.",
            headers={"Retry-After": "5"},
        )
    try:
        yield
    finally:
        _inference_sem.release()


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/search") or path == "/random-artwork":
        ip = _extract_peer_ip(request)
        if not _allow_request(ip):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please wait a moment before searching again."},
                headers={
                    "Retry-After": "60",
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                    "Referrer-Policy": "strict-origin-when-cross-origin",
                },
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


def _clean_query(q: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", _CONTROL_CHARS_RE.sub(" ", q)).strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Query must contain at least one non-whitespace character.")
    return cleaned


def _parse_movements(movements: Optional[str]) -> list[str] | None:
    if not movements:
        return None
    items = sorted({m.strip().lower() for m in movements.split(",") if m.strip()})
    if not items:
        return None
    invalid = [m for m in items if m not in VALID_MOVEMENTS]
    if invalid:
        raise HTTPException(status_code=422, detail="Unsupported movement filter value.")
    return items


@lru_cache(maxsize=1)
def _all_image_ids() -> list[str]:
    return get_collection("nga_images").get(include=[])["ids"]


@app.get("/health")
def health():
    dino_count = 0
    try:
        dino_count = get_collection("nga_dino").count()
    except Exception:
        pass
    return {
        "ok": True,
        "text_count": get_collection("nga_artworks").count(),
        "image_count": get_collection("nga_images").count(),
        "dino_count": dino_count,
    }


@app.get("/search/text")
def search_text(
    q: str = Query(..., min_length=1, max_length=MAX_QUERY_LEN),
    k: int = Query(default=10, ge=1, le=100),
):
    clean_q = _clean_query(q)
    with _inference_slot():
        return {"query": clean_q, "mode": "text", "results": text_search(clean_q, k=k)}


@app.get("/search/images")
def search_images(
    q: str = Query(..., min_length=1, max_length=MAX_QUERY_LEN),
    k: int = Query(default=10, ge=1, le=100),
    movements: Optional[str] = Query(
        default=None,
        max_length=200,
        description="Comma-separated movement filter, e.g. baroque,realism",
    ),
):
    clean_q = _clean_query(q)
    mvlist = _parse_movements(movements)
    with _inference_slot():
        vec = encode_texts([clean_q])[0].tolist()
        where = None
        if mvlist:
            if len(mvlist) == 1:
                where = {"pred_movement": mvlist[0]}
            else:
                where = {"pred_movement": {"$in": mvlist}}
        kwargs = {"query_embeddings": [vec], "n_results": k}
        if where:
            kwargs["where"] = where
        res = get_collection("nga_images").query(**kwargs)
        out = [
            {
                "uuid": res["ids"][0][i],
                "score": 1 - res["distances"][0][i],
                "metadata": res["metadatas"][0][i],
            }
            for i in range(len(res["ids"][0]))
        ]
        return {"query": clean_q, "mode": "image", "results": out}


@app.get("/search/hybrid")
def search_hybrid(
    q: str = Query(..., min_length=1, max_length=MAX_QUERY_LEN),
    k: int = Query(default=10, ge=1, le=100),
    w_text: float = Query(default=0.5, ge=0.0, le=1.0),
    w_image: float = Query(default=0.5, ge=0.0, le=1.0),
    movements: Optional[str] = Query(
        default=None,
        max_length=200,
        description="Comma-separated movement filter",
    ),
    exclude_anachronistic: bool = Query(
        default=False,
        description="Exclude historically anachronistic results",
    ),
):
    clean_q = _clean_query(q)
    mvlist = _parse_movements(movements)
    with _inference_slot():
        results = hybrid_search(
            query=clean_q,
            k=k,
            w_text=w_text,
            w_image=w_image,
            movements=mvlist,
            exclude_anachronistic=exclude_anachronistic,
        )
        return {"query": clean_q, "mode": "hybrid", "results": results}


@app.get("/search/visual")
def search_visual(
    id: str = Query(..., min_length=36, max_length=36, pattern=UUID_PATTERN),
    k: int = Query(default=10, ge=1, le=100),
):
    """Find artworks that visually resemble the given artwork (DINOv2 structural similarity)."""
    target_id = id.lower()
    try:
        coll = get_collection("nga_dino")
    except Exception:
        raise HTTPException(status_code=503, detail="DINOv2 visual similarity index is not available.")

    with _inference_slot():
        try:
            seed = coll.get(ids=[target_id], include=["embeddings", "metadatas"])
        except Exception:
            logger.exception("Failed to retrieve DINOv2 seed artwork")
            raise HTTPException(status_code=500, detail="Failed to retrieve seed artwork.")

        if not seed["ids"]:
            raise HTTPException(status_code=404, detail="Artwork not found in visual similarity index.")
        vec = seed["embeddings"][0]
        seed_meta = seed["metadatas"][0] or {}
        res = coll.query(query_embeddings=[vec], n_results=k + 1)
        out = [
            {
                "uuid": res["ids"][0][i],
                "score": 1 - res["distances"][0][i],
                "metadata": res["metadatas"][0][i],
            }
            for i in range(len(res["ids"][0]))
            if res["ids"][0][i] != target_id  # exclude the seed itself
        ][:k]
        return {
            "seed_id": target_id,
            "seed_title": seed_meta.get("title", ""),
            "mode": "visual",
            "results": out,
        }


@app.get("/random-artwork")
def random_artwork():
    ids = _all_image_ids()
    if not ids:
        raise HTTPException(status_code=404, detail="No images indexed.")
    uid = random.choice(ids)
    rec = get_collection("nga_images").get(ids=[uid], include=["metadatas"])
    return {"uuid": uid, "metadata": rec["metadatas"][0]}
