"""Trusted URL cache — ElastiCache (Redis) primary, MongoDB durable backup.

When a user marks a medium/high-risk URL as *wrong* (i.e. they trust it),
the (ip, url) pair is written to both Redis and MongoDB.  Subsequent requests
from the same IP to that URL skip model inference entirely.

Lookup order:  Redis  ->  MongoDB  ->  cache miss (run model).
Write path:    Redis  +  MongoDB  (both on every trust event).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import certifi
from dotenv import load_dotenv

load_dotenv()

import pymongo

from networksecurity.constants.training_pipeline import (
    FEEDBACK_DATABASE_NAME,
    TRUSTED_CACHE_COLLECTION_NAME,
    TRUSTED_CACHE_TTL_SECONDS,
)

logger = logging.getLogger("networksecurity.trusted_cache")

# ---------------------------------------------------------------------------
# Redis connection (lazy singleton)
# ---------------------------------------------------------------------------
_redis_client = None
_redis_lock = threading.Lock()


def _redis():
    global _redis_client
    with _redis_lock:
        if _redis_client is None:
            url = os.getenv("REDIS_URL", "").strip()
            if not url:
                raise RuntimeError("REDIS_URL is not set")
            import redis as _redis_lib

            _redis_client = _redis_lib.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=4,
                socket_timeout=4,
                retry_on_timeout=True,
            )
    return _redis_client


def _redis_available() -> bool:
    try:
        _redis().ping()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# MongoDB connection (lazy singleton — shares the feedback client when possible)
# ---------------------------------------------------------------------------
_mongo_client: Optional[pymongo.MongoClient] = None
_mongo_lock = threading.Lock()

_TZ_UTC = timezone.utc


def _collection():
    global _mongo_client
    with _mongo_lock:
        if _mongo_client is None:
            url = os.getenv("MONGODB_URL")
            if not url:
                raise RuntimeError("MONGODB_URL is not set")
            _mongo_client = pymongo.MongoClient(
                url,
                tlsCAFile=certifi.where(),
                serverSelectionTimeoutMS=8000,
            )
    return _mongo_client[FEEDBACK_DATABASE_NAME][TRUSTED_CACHE_COLLECTION_NAME]


def ensure_index() -> None:
    """Create the TTL index and compound lookup index (idempotent)."""
    col = _collection()
    col.create_index("expiresAt", expireAfterSeconds=0, background=True)
    col.create_index([("ip", pymongo.ASCENDING), ("url", pymongo.ASCENDING)],
                     background=True)


# ---------------------------------------------------------------------------
# Key helpers
# ---------------------------------------------------------------------------
def _cache_key(ip: str, url: str) -> str:
    """Redis key: ``trusted:<sha256(ip+url)>``."""
    h = hashlib.sha256(f"{ip}:{url}".encode()).hexdigest()
    return f"trusted:{h}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def is_trusted(ip: str, url: str) -> bool:
    """Return True if the (ip, url) pair is in the trusted cache.

    Checks Redis first; on Redis miss, falls back to MongoDB and
    back-populates Redis if found there.
    """
    # 1. Redis
    try:
        if _redis_available():
            if _redis().get(_cache_key(ip, url)) is not None:
                return True
    except Exception:
        logger.debug("redis read failed, falling back to mongo", exc_info=True)

    # 2. MongoDB
    try:
        doc = _collection().find_one({"ip": ip, "url": url})
        if doc is not None:
            # Back-populate Redis
            _set_redis(ip, url)
            return True
    except Exception:
        logger.warning("mongo trusted_cache read failed", exc_info=True)

    return False


def mark_trusted(ip: str, url: str, ttl_seconds: int = TRUSTED_CACHE_TTL_SECONDS) -> None:
    """Write (ip, url) to both Redis and MongoDB with a 6-month TTL."""
    now = datetime.now(_TZ_UTC)
    expires_at = now + timedelta(seconds=ttl_seconds)

    # MongoDB
    try:
        col = _collection()
        col.update_one(
            {"ip": ip, "url": url},
            {
                "$set": {
                    "ip": ip,
                    "url": url,
                    "trusted_at": now.isoformat(),
                    "expiresAt": expires_at,
                }
            },
            upsert=True,
        )
    except Exception:
        logger.warning("mongo trusted_cache write failed", exc_info=True)

    # Redis
    _set_redis(ip, url, ttl_seconds)


def _set_redis(ip: str, url: str, ttl: int = TRUSTED_CACHE_TTL_SECONDS) -> None:
    try:
        if _redis_available():
            _redis().setex(_cache_key(ip, url), ttl, "1")
    except Exception:
        logger.debug("redis write failed", exc_info=True)
