"""Check that the app can reach the local Postgres and Redis from docker-compose.

Run: uv run python scripts/check_services.py
"""

import sys

import psycopg
import redis

from lexguard.config import get_settings


def check_postgres() -> bool:
    cfg = get_settings().postgres
    url = cfg.database_url.replace("+psycopg", "")
    try:
        with psycopg.connect(url, connect_timeout=5) as conn:
            version = conn.execute("select version()").fetchone()[0]
            vector = conn.execute(
                "select extversion from pg_extension where extname = 'vector'"
            ).fetchone()
        print(f"[ok]   Postgres {cfg.host}:{cfg.port} -> {version.split(',')[0]}")
        status, detail = ("ok", vector[0]) if vector else ("FAIL", "not installed")
        print(f"[{status}]   pgvector -> {detail}")
        return bool(vector)
    except Exception as exc:
        print(f"[FAIL] Postgres {cfg.host}:{cfg.port} -> {exc}")
        return False


def check_redis() -> bool:
    cfg = get_settings().redis
    try:
        client = redis.Redis.from_url(cfg.url, socket_connect_timeout=5)
        client.set("lexguard:healthcheck", "ok", ex=10)
        assert client.get("lexguard:healthcheck") == b"ok"
        print(f"[ok]   Redis {cfg.host}:{cfg.port} -> ping, set and get work")
        return True
    except Exception as exc:
        print(f"[FAIL] Redis {cfg.host}:{cfg.port} -> {exc}")
        return False


if __name__ == "__main__":
    results = [check_postgres(), check_redis()]
    sys.exit(0 if all(results) else 1)
