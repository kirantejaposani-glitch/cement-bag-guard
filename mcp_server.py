"""MCP server: lets Kaya's agent (Amber) or any MCP client ask the storehouse
"how many cement bags are left?", "what was taken out, when, on which camera?".
Every answer is JSON, cites camera + frame + time, and carries a confidence score.

Run:  python mcp_server.py            (stdio, for Claude Desktop / MCP clients)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bagguard.ledger import Ledger, data_dir  # noqa: E402
from bagguard import pipeline, simulator, evaluate as ev  # noqa: E402

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

server = _Server("cement-bag-guard", instructions=(
    "Counts cement bags leaving a construction-site storehouse using two CCTV cameras. "
    "Use get_stock for the current count, get_withdrawals for each movement with camera/frame proof, "
    "get_alerts for theft/after-hours/camera alerts. Events with needs_review=true must be checked by a person."))

FOOTAGE_ROOT = os.path.join(data_dir(), "footage")


def _ledger():
    return Ledger()


def _run(run_id):
    L = _ledger()
    r = L.run(run_id) if run_id else L.latest_run()
    if not r:
        return L, None
    return L, r


def _no_data():
    return {"error": "no footage analysed yet", "hint": "call simulate_storehouse or analyze_footage first"}


@server.tool()
def get_stock(run_id: int | None = None) -> dict:
    """Current cement bag stock in the storehouse: opening stock (from Kaya's records),
    bags out and in seen by the cameras, and bags left. Includes confidence and how many
    movements need a human check."""
    L, r = _run(run_id)
    if not r:
        return _no_data()
    evs = L.events(r["run_id"])
    out = sum(e["bags"] for e in evs if e["direction"] == "out")
    inn = sum(e["bags"] for e in evs if e["direction"] == "in")
    review = [e for e in evs if e["needs_review"]]
    unsure_bags = sum(e["bags"] for e in review)
    conf = round(min([e["confidence"] for e in evs] + [1.0]) if review else
                 (sum(e["confidence"] for e in evs) / len(evs) if evs else 1.0), 2)
    return {
        "run_id": r["run_id"], "site": r["site"], "zone": r["zone"], "material": r["material"],
        "opening_stock": r["opening_stock"], "bags_out": out, "bags_in": inn,
        "bags_left": r["opening_stock"] - out + inn,
        "bags_left_range": [r["opening_stock"] - out + inn - unsure_bags, r["opening_stock"] - out + inn + unsure_bags],
        "as_of": evs[-1]["time"] if evs else r["video_start"],
        "confidence": conf,
        "needs_human_review": bool(review),
        "events_needing_review": [e["event_id"] for e in review],
        "sources": {"opening_stock": "Kaya stock record (site config)",
                    "movements": f"{len(evs)} camera events in ledger run {r['run_id']}, footage {os.path.basename(r['footage'])}"},
    }


@server.tool()
def get_withdrawals(direction: str = "out", only_needing_review: bool = False, run_id: int | None = None) -> dict:
    """Every bag movement through the storehouse door. direction: 'out', 'in' or 'all'.
    Each event cites the camera(s), frame number and time that prove it, plus a confidence score."""
    L, r = _run(run_id)
    if not r:
        return _no_data()
    evs = L.events(r["run_id"])
    if direction in ("out", "in"):
        evs = [e for e in evs if e["direction"] == direction]
    if only_needing_review:
        evs = [e for e in evs if e["needs_review"]]
    return {"run_id": r["run_id"], "zone": r["zone"], "count_events": len(evs),
            "total_bags": sum(e["bags"] for e in evs),
            "events": [{k: e[k] for k in ("event_id", "time", "direction", "bags", "confidence", "needs_review",
                                           "after_hours", "stock_after", "reasons", "sources")} for e in evs]}


@server.tool()
def get_alerts(level: str | None = None, run_id: int | None = None) -> dict:
    """Alerts raised (and sent to Telegram if set up): after-hours withdrawals, unsure counts,
    camera problems, low stock. level: high, warning, review, info, or empty for all."""
    L, r = _run(run_id)
    if not r:
        return _no_data()
    al = L.alerts(r["run_id"])
    if level:
        al = [a for a in al if a["level"] == level]
    return {"run_id": r["run_id"], "count": len(al), "alerts": al}


@server.tool()
def get_camera_health(run_id: int | None = None) -> dict:
    """Which cameras had no picture or a frozen picture, and when (from the alert log)."""
    L, r = _run(run_id)
    if not r:
        return _no_data()
    cams = [a for a in L.alerts(r["run_id"]) if a["kind"] == "camera"]
    return {"run_id": r["run_id"], "zone": r["zone"], "problems": cams, "all_ok": not cams}


@server.tool()
def simulate_storehouse(opening_stock: int = 200, bags_out: int | None = None, bags_returned: int = 1,
                        double_carry_trips: int = 2, empty_walkers: int = 2, after_hours: bool = True,
                        camera_glitch: bool = True, seed: int | None = None) -> dict:
    """Judge tool. Builds a NEW pretend storehouse video from two CCTV cameras with the numbers
    you choose (leave bags_out empty for a random number), runs the counter on the video pixels,
    and returns the system's answer next to the true answer."""
    seed = seed if seed is not None else random.randint(1, 10 ** 6)
    if bags_out is None:
        bags_out = random.Random(seed).randint(3, min(30, opening_stock))
    p = simulator.ScenarioParams(opening_stock=opening_stock, bags_out=bags_out, bags_returned=bags_returned,
                                 double_carry_trips=double_carry_trips, empty_walkers=empty_walkers,
                                 after_hours=after_hours, camera_glitch=camera_glitch, seed=seed)
    folder = os.path.join(FOOTAGE_ROOT, f"scenario_{seed}")
    simulator.simulate(p, folder)
    summary = pipeline.run(folder, site={"opening_stock": opening_stock}, log=lambda *a: None,
                           annotate_path=os.path.join(folder, "annotated.mp4"))
    rep = ev.evaluate(folder, run_id=summary["run_id"])
    return {"seed": seed, "footage": folder, "annotated_video": os.path.join(folder, "annotated.mp4"),
            "system": summary, "accuracy": {k: v for k, v in rep.items() if k != "rows"}}


@server.tool()
def analyze_footage(folder_name: str, opening_stock: int = 200) -> dict:
    """Count bags in a footage folder (two camera videos + install.json) stored under data/footage/."""
    folder = os.path.realpath(os.path.join(FOOTAGE_ROOT, folder_name))
    if not folder.startswith(os.path.realpath(FOOTAGE_ROOT)) or not os.path.isdir(folder):
        return {"error": "folder not found under data/footage", "available": sorted(os.listdir(FOOTAGE_ROOT)) if os.path.isdir(FOOTAGE_ROOT) else []}
    return pipeline.run(folder, site={"opening_stock": opening_stock}, log=lambda *a: None)


if __name__ == "__main__":
    server.run()
