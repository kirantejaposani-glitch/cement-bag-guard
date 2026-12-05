"""Cement Bag Guard: counts cement bags leaving a site storehouse from 2 CCTV cameras."""
__version__ = "0.1.0"

import sys as _sys

# Windows terminals sometimes cannot print emojis; never crash because of that.
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass
