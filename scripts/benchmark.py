"""Accuracy test: builds N random storehouses, counts each one, and compares with the truth.
Usage: python scripts/benchmark.py 20"""
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bagguard.simulator import simulate, ScenarioParams  # noqa: E402
from bagguard.pipeline import run  # noqa: E402
from bagguard.evaluate import evaluate  # noqa: E402
from bagguard.ledger import Ledger  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
first = int(sys.argv[2]) if len(sys.argv) > 2 else 100
tmp = tempfile.mkdtemp(prefix="bagguard_bench_")
rows = []
for seed in range(first, first + n):
    r = random.Random(seed)
    p = ScenarioParams(opening_stock=r.randint(40, 300), bags_out=r.randint(3, 30), bags_returned=r.randint(0, 3),
                       double_carry_trips=r.randint(0, 5), empty_walkers=r.randint(0, 4),
                       after_hours=r.random() < 0.5, camera_glitch=r.random() < 0.6, seed=seed)
    d = os.path.join(tmp, str(seed))
    simulate(p, d)
    L = Ledger(os.path.join(tmp, f"{seed}.db"))
    s = run(d, site={"opening_stock": p.opening_stock}, ledger=L, log=lambda *a: None)
    rep = evaluate(d, ledger=L)
    row = {"seed": seed, "true": rep["true"], "system": rep["system"], "stock_matches": rep["stock_matches"],
           "events_true": rep["events_true"], "events_correct": rep["events_correct"], "mistakes": rep["mistakes"],
           "mistakes_flagged": rep["mistakes_flagged_for_review"], "flagged_total": rep["flagged_for_review_total"],
           "video_s": s["video_seconds"], "processing_s": s["processing_seconds"]}
    rows.append(row)
    print(json.dumps(row), flush=True)
tot = {
    "scenarios": len(rows),
    "stock_correct": sum(r["stock_matches"] for r in rows),
    "events_true": sum(r["events_true"] for r in rows),
    "events_correct": sum(r["events_correct"] for r in rows),
    "bags_out_true": sum(r["true"]["out"] for r in rows),
    "bags_out_system": sum(r["system"]["out"] for r in rows),
    "mistakes": sum(r["mistakes"] for r in rows),
    "mistakes_flagged": sum(r["mistakes_flagged"] for r in rows),
    "flagged_total": sum(r["flagged_total"] for r in rows),
    "video_seconds": round(sum(r["video_s"] for r in rows), 1),
    "processing_seconds": round(sum(r["processing_s"] for r in rows), 1),
}
print("TOTAL", json.dumps(tot))
os.makedirs("results", exist_ok=True)
json.dump({"total": tot, "rows": rows}, open("results/benchmark.json", "w"), indent=1)
