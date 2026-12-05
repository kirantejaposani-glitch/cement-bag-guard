"""One-command demo.

  python demo.py                     default storehouse (200 bags, 14 taken out)
  python demo.py --random            random numbers (like a judge would pick)
  python demo.py --stock 120 --out 9 --show
      --show      watch the two cameras live in a window (press q to stop)
      --realtime  play at real speed (good for screen-recording the demo video)
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bagguard.simulator import simulate, ScenarioParams  # noqa: E402
from bagguard.pipeline import run  # noqa: E402
from bagguard.evaluate import evaluate  # noqa: E402
from bagguard.ledger import Ledger, data_dir  # noqa: E402

ap = argparse.ArgumentParser(description="Cement Bag Guard demo")
ap.add_argument("--stock", type=int, default=200, help="bags in the store at the start")
ap.add_argument("--out", type=int, default=14, help="bags taken out")
ap.add_argument("--back", type=int, default=1, help="bags brought back in")
ap.add_argument("--doubles", type=int, default=2, help="trips where a worker carries 2 bags")
ap.add_argument("--walkers", type=int, default=2, help="people walking in/out with no bag")
ap.add_argument("--no-after-hours", action="store_true", help="all movements during work hours")
ap.add_argument("--no-glitch", action="store_true", help="camera 2 never loses its picture")
ap.add_argument("--random", action="store_true", help="pick all numbers at random")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--show", action="store_true")
ap.add_argument("--realtime", action="store_true")
a = ap.parse_args()

seed = a.seed if a.seed is not None else (random.randint(1, 10 ** 6) if a.random else 7)
if a.random:
    r = random.Random(seed)
    a.stock = r.randint(20, 400); a.out = r.randint(1, min(40, a.stock)); a.back = r.randint(0, 3)
    a.doubles = r.randint(0, 5); a.walkers = r.randint(0, 4)
    a.no_after_hours = r.random() < 0.5; a.no_glitch = r.random() < 0.5

p = ScenarioParams(opening_stock=a.stock, bags_out=a.out, bags_returned=a.back, double_carry_trips=a.doubles,
                   empty_walkers=a.walkers, after_hours=not a.no_after_hours, camera_glitch=not a.no_glitch, seed=seed)
folder = os.path.join(data_dir(), "footage", f"scenario_{seed}")
print(f"1/3 Filming a pretend storehouse with 2 cameras -> {folder}")
simulate(p, folder)
print("2/3 Counting bags from the videos (the counter never sees the true answer)")
led = Ledger()
summary = run(folder, site={"opening_stock": a.stock}, ledger=led, annotate_path=os.path.join(folder, "annotated.mp4"),
              show=a.show, realtime=a.realtime)
print("3/3 Checking against the true answer")
rep = evaluate(folder, run_id=summary["run_id"], ledger=led)
t, s = rep["true"], rep["system"]
print(f"\n  {'':12}{'TRUE':>8}{'SYSTEM':>8}")
for k in ("opening", "out", "in", "closing"):
    print(f"  {k:12}{t[k]:>8}{s[k]:>8}")
print(f"\n  Movements right: {rep['events_correct']} of {rep['events_true']}.  Flagged for a human check: {rep['flagged_for_review_total']}.")
print(f"  Stock correct: {'YES' if rep['stock_matches'] else 'NO'}")
print(f"  Annotated video: {os.path.join(folder, 'annotated.mp4')}")
json.dump(rep, open(os.path.join(folder, "score.json"), "w"), indent=1)
