"""Scores the system against the simulator's true answer (ground_truth.json)."""
import json
from datetime import datetime

from .ledger import Ledger


def evaluate(footage_dir, run_id=None, ledger=None, tolerance_s=3.0):
    ledger = ledger or Ledger()
    run_id = run_id or ledger.latest_run()["run_id"]
    gt = json.load(open(f"{footage_dir}/ground_truth.json"))
    sys_ev = ledger.events(run_id)
    t = lambda s: datetime.fromisoformat(s)
    used = set()
    rows = []
    for g in gt["events"]:
        best = None
        for i, e in enumerate(sys_ev):
            if i in used or e["direction"] != g["direction"]:
                continue
            dt = abs((t(e["time"]) - t(g["time"])).total_seconds())
            if dt <= tolerance_s and (best is None or dt < best[0]):
                best = (dt, i)
        if best:
            used.add(best[1])
            e = sys_ev[best[1]]
            rows.append({"true_time": g["time"], "direction": g["direction"], "true_bags": g["bags"],
                         "system_bags": e["bags"], "confidence": e["confidence"], "needs_review": e["needs_review"],
                         "result": "correct" if e["bags"] == g["bags"] else "wrong bag number"})
        else:
            rows.append({"true_time": g["time"], "direction": g["direction"], "true_bags": g["bags"],
                         "system_bags": 0, "result": "missed"})
    for i, e in enumerate(sys_ev):
        if i not in used:
            rows.append({"true_time": None, "system_time": e["time"], "direction": e["direction"], "true_bags": 0,
                         "system_bags": e["bags"], "confidence": e["confidence"], "needs_review": e["needs_review"],
                         "result": "false alarm"})
    sys_out = sum(e["bags"] for e in sys_ev if e["direction"] == "out")
    sys_in = sum(e["bags"] for e in sys_ev if e["direction"] == "in")
    wrong = [r for r in rows if r["result"] != "correct"]
    report = {
        "true": {"opening": gt["opening_stock"], "out": gt["bags_out"], "in": gt["bags_in"], "closing": gt["closing_stock"]},
        "system": {"opening": gt["opening_stock"], "out": sys_out, "in": sys_in, "closing": gt["opening_stock"] - sys_out + sys_in},
        "events_true": len(gt["events"]),
        "events_correct": sum(r["result"] == "correct" for r in rows),
        "mistakes": len(wrong),
        "mistakes_flagged_for_review": sum(bool(r.get("needs_review")) for r in wrong),
        "flagged_for_review_total": sum(e["needs_review"] for e in sys_ev),
        "rows": rows,
    }
    report["stock_matches"] = report["true"]["closing"] == report["system"]["closing"]
    return report
