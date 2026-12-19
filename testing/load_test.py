# Run from the repository root with the API running:  python testing/load_test.py [--users 20 --requests 500]
"""Python load test of POST /predict (same scenario as the JMeter plan) - works without installing JMeter.
Prints throughput and latency percentiles and writes testing/load_test_results.csv."""
import argparse
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def one(i, base):
    body = {"dataset": "nhanes", "feature_set": "routine", "attribute": "Sex", "patient_id": f"LOAD-{i}",
            "values": {"age": random.randint(20, 85), "female": random.randint(0, 1), "sbp": random.randint(100, 170),
                       "dbp": random.randint(60, 95), "glucose": random.randint(80, 220), "bun": random.randint(8, 40)}}
    t = time.perf_counter()
    r = requests.post(f"{base}/predict", json=body, timeout=30)
    return r.status_code, 1000 * (time.perf_counter() - t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000"); ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--requests", type=int, default=500)
    a = ap.parse_args()
    requests.post(f"{a.base}/predict", json={"dataset": "nhanes", "feature_set": "routine", "attribute": "Sex",
                                             "values": {"age": 50}, "save": False}, timeout=300)   # warm-up / model load
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.users) as ex:
        res = list(ex.map(lambda i: one(i, a.base), range(a.requests)))
    wall = time.perf_counter() - t0
    ok = [ms for s, ms in res if s == 200]
    q = statistics.quantiles(ok, n=100)
    print(f"{a.requests} requests, {a.users} concurrent users: {len(ok)} OK, {a.requests - len(ok)} errors")
    print(f"throughput {a.requests / wall:.1f} req/s | latency ms: median {q[49]:.0f}, p90 {q[89]:.0f}, p99 {q[98]:.0f}, max {max(ok):.0f}")
    Path("testing/load_test_results.csv").write_text(
        "users,requests,ok,errors,throughput_rps,median_ms,p90_ms,p99_ms,max_ms\n"
        f"{a.users},{a.requests},{len(ok)},{a.requests - len(ok)},{a.requests / wall:.1f},{q[49]:.0f},{q[89]:.0f},{q[98]:.0f},{max(ok):.0f}\n")
