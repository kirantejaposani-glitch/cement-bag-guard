"""Stock ledger: a small SQLite file that remembers stock, every bag movement and every alert."""
import json
import os
import sqlite3
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT, site TEXT, zone TEXT, material TEXT,
  opening_stock INTEGER, footage TEXT, video_start TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER, time TEXT, direction TEXT, bags INTEGER,
  confidence REAL, needs_review INTEGER, reasons TEXT, sources TEXT,
  stock_after INTEGER, after_hours INTEGER
);
CREATE TABLE IF NOT EXISTS alerts (
  alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER, time TEXT, level TEXT, kind TEXT, message TEXT,
  event_id INTEGER, telegram TEXT
);
"""


def data_dir():
    d = os.environ.get("BAGGUARD_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    os.makedirs(d, exist_ok=True)
    return d


class Ledger:
    def __init__(self, path=None):
        self.path = path or os.path.join(data_dir(), "ledger.db")
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def new_run(self, site, footage, video_start):
        cur = self.db.execute(
            "INSERT INTO runs(created_at, site, zone, material, opening_stock, footage, video_start, status) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), site["site"], site["zone"], site["material"],
             site["opening_stock"], footage, video_start, "running"))
        self.db.commit()
        return cur.lastrowid

    def finish_run(self, run_id):
        self.db.execute("UPDATE runs SET status='done' WHERE run_id=?", (run_id,))
        self.db.commit()

    def add_event(self, run_id, ev):
        cur = self.db.execute(
            "INSERT INTO events(run_id,time,direction,bags,confidence,needs_review,reasons,sources,stock_after,after_hours) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, ev["time"], ev["direction"], ev["bags"], ev["confidence"], int(ev["needs_review"]),
             json.dumps(ev["reasons"]), json.dumps(ev["sources"]), ev["stock_after"], int(ev["after_hours"])))
        self.db.commit()
        return cur.lastrowid

    def add_alert(self, run_id, time, level, kind, message, event_id=None, telegram="not_sent"):
        cur = self.db.execute(
            "INSERT INTO alerts(run_id,time,level,kind,message,event_id,telegram) VALUES (?,?,?,?,?,?,?)",
            (run_id, time, level, kind, message, event_id, telegram))
        self.db.commit()
        return cur.lastrowid

    # ---- reading (used by the MCP server)
    def latest_run(self):
        r = self.db.execute("SELECT * FROM runs ORDER BY run_id DESC LIMIT 1").fetchone()
        return dict(r) if r else None

    def run(self, run_id):
        r = self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(r) if r else None

    def runs(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM runs ORDER BY run_id DESC")]

    def events(self, run_id):
        out = []
        for r in self.db.execute("SELECT * FROM events WHERE run_id=? ORDER BY event_id", (run_id,)):
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            d["sources"] = json.loads(d["sources"])
            d["needs_review"] = bool(d["needs_review"])
            d["after_hours"] = bool(d["after_hours"])
            out.append(d)
        return out

    def alerts(self, run_id):
        return [dict(r) for r in self.db.execute("SELECT * FROM alerts WHERE run_id=? ORDER BY alert_id", (run_id,))]
