"""Fire many parallel /v1/verify requests and report timing and status codes.

The server answers 503 + Retry-After when its queue is full. Like a well-behaved client,
this script waits and retries, and it also retries dropped connections. Every logical
request carries its own Idempotency-Key, so a retry can never be processed twice.

Usage:
    python scripts/load_test.py --url <base-url> --api-key <key> \
        --image1 a.jpg --image2 b.jpg [-n 500] [-c 500]

Use a throwaway API key: command line arguments are visible to other local users.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Result:
    status: str  # HTTP status code, or "error:<ExceptionName>"
    latency_ms: float  # total time including any waiting between retries
    busy_responses: int  # how many 503s were received before the final answer
    network_retries: int = 0  # dropped connections that were retried


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def summarize(results: list[Result], wall_seconds: float) -> dict[str, object]:
    latencies = [r.latency_ms for r in results]
    return {
        "requests": len(results),
        "wall_seconds": round(wall_seconds, 2),
        "requests_per_second": round(len(results) / wall_seconds, 1) if wall_seconds else 0.0,
        "median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_ms": round(percentile(latencies, 95), 1) if latencies else 0.0,
        "max_ms": round(max(latencies), 1) if latencies else 0.0,
        "status_codes": dict(Counter(r.status for r in results)),
        "busy_503_seen": sum(r.busy_responses for r in results),
        "network_retries": sum(r.network_retries for r in results),
    }


def all_succeeded(results: list[Result]) -> bool:
    return bool(results) and all(r.status == "200" for r in results)


async def _one(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    images: tuple[bytes, bytes],
    semaphore: asyncio.Semaphore,
    max_retries: int,
) -> Result:
    started = time.perf_counter()
    busy = 0
    network = 0
    headers = {**headers, "Idempotency-Key": uuid.uuid4().hex}
    async with semaphore:
        for attempt in range(max_retries + 1):
            files = {
                "image1": ("1.jpg", images[0], "image/jpeg"),
                "image2": ("2.jpg", images[1], "image/jpeg"),
            }
            try:
                response = await client.post(url, files=files, headers=headers)
            except httpx.HTTPError as exc:
                status = f"error:{type(exc).__name__}"
                if attempt == max_retries:
                    break
                network += 1
                await asyncio.sleep(min(1.0, 0.1 * (attempt + 1)))
                continue
            status = str(response.status_code)
            if response.status_code != 503 or attempt == max_retries:
                break
            busy += 1
            try:
                delay = float(response.headers.get("Retry-After", "1"))
            except ValueError:
                delay = 1.0
            await asyncio.sleep(delay)
    return Result(status, (time.perf_counter() - started) * 1000, busy, network)


async def run(args: argparse.Namespace) -> tuple[list[Result], float]:
    images = (args.image1.read_bytes(), args.image2.read_bytes())
    concurrency = args.concurrency or args.requests
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    url = args.url.rstrip("/") + "/v1/verify"
    headers = {"X-API-Key": args.api_key}
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        started = time.perf_counter()
        results = await asyncio.gather(
            *(
                _one(client, url, headers, images, semaphore, args.max_retries)
                for _ in range(args.requests)
            )
        )
        return list(results), time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="base URL of the API")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--image1", required=True, type=Path)
    parser.add_argument("--image2", required=True, type=Path)
    parser.add_argument("-n", "--requests", type=int, default=500)
    parser.add_argument("-c", "--concurrency", type=int, default=0, help="default: all at once")
    parser.add_argument("--max-retries", type=int, default=30, help="retries after a 503")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    results, wall = asyncio.run(run(args))
    for key, value in summarize(results, wall).items():
        print(f"{key:>22}: {value}")
    return 0 if all_succeeded(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
