"""Count bags in your own footage folder (two camera videos + camN.json + install.json).

  python count.py path/to/footage --stock 200 [--show]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bagguard.pipeline import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--stock", type=int, default=200)
ap.add_argument("--show", action="store_true")
ap.add_argument("--video", default=None, help="save an annotated video here")
a = ap.parse_args()
run(a.folder, site={"opening_stock": a.stock}, show=a.show, annotate_path=a.video)
