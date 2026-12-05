"""Judge panel: a small web page where anyone can set the storehouse numbers,
press Run, and watch the two CCTV views, the count, the alerts and the score.

Run:  python judge_panel.py      then open http://localhost:8000
"""
import json
import os
import random
import sys
import threading
import traceback
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bagguard import simulator, pipeline, evaluate as ev  # noqa: E402
from bagguard.ledger import Ledger, data_dir  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FOOTAGE_ROOT = os.path.join(data_dir(), "footage")
STATE = {"busy": False, "stage": "idle", "progress": 0.0, "result": None, "error": None}


def _job(params):
    try:
        seed = params.get("seed") or random.randint(1, 10 ** 6)
        p = simulator.ScenarioParams(
            opening_stock=int(params["opening_stock"]), bags_out=int(params["bags_out"]),
            bags_returned=int(params["bags_returned"]), double_carry_trips=int(params["double_carry_trips"]),
            empty_walkers=int(params["empty_walkers"]), after_hours=bool(params["after_hours"]),
            camera_glitch=bool(params["camera_glitch"]), seed=int(seed))
        folder = os.path.join(FOOTAGE_ROOT, f"scenario_{seed}")
        STATE.update(stage="1/2 Filming the pretend storehouse with 2 cameras", progress=0.0)
        simulator.simulate(p, folder, progress=lambda f: STATE.update(progress=f))
        STATE.update(stage="2/2 Counting bags from the camera videos", progress=0.0)
        led = Ledger()
        log = []
        summary = pipeline.run(folder, site={"opening_stock": p.opening_stock}, ledger=led,
                               annotate_path=os.path.join(folder, "annotated.mp4"),
                               log=log.append, progress=lambda f: STATE.update(progress=f))
        rep = ev.evaluate(folder, run_id=summary["run_id"], ledger=led)
        STATE["result"] = {"seed": seed, "params": params, "video": f"/video/scenario_{seed}", "summary": summary, "report": rep,
                           "events": led.events(summary["run_id"]), "alerts": led.alerts(summary["run_id"])}
        STATE.update(stage="done", progress=1.0)
    except Exception as e:
        STATE.update(stage="error", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
    finally:
        STATE["busy"] = False


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, open(os.path.join(HERE, "web", "index.html"), encoding="utf-8").read(), "text/html; charset=utf-8")
        if path == "/status":
            return self._send(200, STATE)
        if path.startswith("/video/"):
            name = os.path.basename(path)
            f = os.path.join(FOOTAGE_ROOT, name, "annotated.mp4")
            if not os.path.isfile(f):
                return self._send(404, {"error": "no video"})
            data = open(f, "rb").read()
            return self._send(200, data, "video/mp4")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/run":
            return self._send(404, {"error": "not found"})
        if STATE["busy"]:
            return self._send(409, {"error": "already running"})
        n = int(self.headers.get("Content-Length", 0))
        params = json.loads(self.rfile.read(n) or b"{}")
        try:
            if int(params["bags_out"]) > int(params["opening_stock"]):
                return self._send(400, {"error": "Bags taken out cannot be more than the bags in the store."})
        except (KeyError, ValueError):
            return self._send(400, {"error": "bad numbers"})
        STATE.update(busy=True, stage="starting", progress=0.0, result=None, error=None)
        threading.Thread(target=_job, args=(params,), daemon=True).start()
        self._send(200, {"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://localhost:{port}"
    print(f"Judge panel running at {url}  (press Ctrl+C to stop)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    srv.serve_forever()
