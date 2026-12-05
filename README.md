# Cement Bag Guard

**Kaya AI Grand Challenge, Edition 2. Track 02: Contextual Intelligence. Professionals division.**
Team: Kiran Posani (founder, I WISH) and Srilakshmi.

Cement goes missing from construction-site storehouses one bag at a time. Kaya already knows how many bags were ordered and delivered. Cement Bag Guard watches the storehouse door with the CCTV cameras that are already there, counts every bag that goes **out** (and every bag that comes back **in**), keeps a live stock ledger, and sends a **Telegram alert** the moment bags leave, louder if it happens after work hours. Any AI agent, such as Kaya's Amber, can ask it "how many bags are left, and show me the proof" through **MCP**.

- **Two cameras, one zone.** Both cameras watch the same door. A bag seen by both is counted **once**. If one camera is blocked or loses its picture, the other keeps counting.
- **Every answer has proof.** Each movement cites the camera, the frame number and the time.
- **Honest confidence.** Each movement has a confidence score. When the system is unsure (only one camera saw it, the bag was hidden, the number of bags is unclear) it says `needs_review: true` and asks a person to check the video. It does not guess quietly.
- **Counts bags, not people.** Only bag-coloured shapes are found and followed. People are never detected, counted or identified.

## How we prove it works: a pretend storehouse

No public video of a site storehouse exists, so we made our own. `bagguard/simulator.py` draws a 3D storehouse with a pile of cement bags, a door, a pillar that blocks part of the view, and simple block-shaped workers (not real people) who carry bags out, sometimes two at once, sometimes bring one back, and sometimes walk in and out empty-handed. Two virtual CCTV cameras film it from different corners, with camera noise and flickering light. Camera 2 can lose its picture for 5 seconds.

The simulator also writes the **true answer** (`ground_truth.json`). **The counter never reads it.** The counter only gets the two video files, like real CCTV footage. We compare its answer with the truth afterwards.

**Judges can pick the numbers.** In the judge panel you set the starting stock and how many bags are taken out (or press 🎲 to randomise everything). A new storehouse video is made and counted, and you see the system's count next to the true count.

## Results

On 20 random storehouses (random stock, 3 to 30 bags taken out, bags brought back, workers carrying 2 bags, people walking with no bag, after-hours, camera dropouts). Full details: `results/benchmark.json`.

These 20 storehouses were **new** (seeds 200 to 219); we did not tune the counter on them.

| Measure | Result |
|---|---|
| Bag movements (out or in) counted right | **304 of 306** (99.3%) |
| Bags taken out: true vs system | **331 vs 330** |
| Final stock exactly right | **18 of 20** storehouses (the other 2 were off by 1 and 2 bags) |
| Wrong answers | 3 (1 of them was flagged for a human check) |
| Movements flagged "please check the video" | 23 of 306 (mostly when only one camera could see the bag) |
| Footage processed | 32 minutes of 2-camera video in 72 seconds on a normal laptop CPU |

Run it yourself: `python scripts/benchmark.py 20 200` (about 1 minute per storehouse, mostly for making the videos).

## Setup (Windows, Mac or Linux)

1. Install **Python 3.10 or newer** from https://www.python.org/downloads/ (on Windows, tick "Add Python to PATH").
2. Download this project (green **Code** button, then **Download ZIP**) and unzip it, or `git clone` it.
3. Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

### Try it

```bash
python judge_panel.py
```

Your browser opens the judge panel at http://localhost:8000. Set the numbers, press **Run**, and after about a minute you see both CCTV views with the live count, the log, the alerts and the score.

Or from the terminal:

```bash
python demo.py                 # 200 bags in store, 14 taken out
python demo.py --random        # random numbers
python demo.py --stock 120 --out 9 --show --realtime   # watch it live (press q to stop)
```

### Telegram alerts (optional)

1. In Telegram, open **@BotFather**, send `/newbot`, follow the steps, and copy the **token** it gives you.
2. Open your new bot and send it any message (for example "hi").
3. Open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser (put your token in place of `<TOKEN>`) and copy the number after `"chat":{"id":`. That is your **chat id**.
4. Copy `.env.example` to a new file named `.env` and paste the token and chat id into it.

Without a `.env` file the system still works and marks alerts as `dry_run`. The `.env` file is never uploaded (it is in `.gitignore`).

### MCP server (for Amber or any MCP client)

```bash
python mcp_server.py
```

Claude Desktop example (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "cement-bag-guard": {
      "command": "python",
      "args": ["C:\\path\\to\\cement-bag-guard\\mcp_server.py"]
    }
  }
}
```

| Tool | What it returns (JSON) |
|---|---|
| `get_stock` | Opening stock (from Kaya's record), bags out, bags in, bags left, a min/max range if some movements are unsure, confidence, and which events need a human check |
| `get_withdrawals` | Every movement: time, direction, bags, confidence, `needs_review`, after-hours flag, stock after, reasons, and sources (camera + frame + video time) |
| `get_alerts` | Alerts raised: after-hours withdrawal, unsure count, camera problem, low stock, unusual speed. Shows whether each went to Telegram |
| `get_camera_health` | When a camera had no picture or a frozen picture |
| `simulate_storehouse` | Judge tool: make a new storehouse video with chosen or random numbers, count it, and return system vs truth |
| `analyze_footage` | Count a footage folder in `data/footage/` |

Example `get_withdrawals` event:

```json
{
  "event_id": 7, "time": "2026-12-05T18:59:51+05:30", "direction": "out", "bags": 2,
  "confidence": 0.99, "needs_review": false, "after_hours": false, "stock_after": 191,
  "reasons": ["both cameras agree"],
  "sources": [
    {"camera": "CAM-1", "frame": 860, "video_time_s": 57.33, "bags_seen": 2, "camera_confidence": 0.93},
    {"camera": "CAM-2", "frame": 867, "video_time_s": 57.8, "bags_seen": 2, "camera_confidence": 0.9}
  ]
}
```

## How it works

```
cam1.mp4 ─┐  per camera: find bag-coloured shapes in the door area
          ├─ follow each shape (tracker) ─ crossed the door line? OUT / IN
cam2.mp4 ─┘  how many bags? (size of the shape vs. 1 bag and 2 bags)
                     │
        zone merger: same direction within 2 s on both cameras = ONE event
                     │  (both agree: high confidence; one camera only: lower, flag)
        stock ledger (SQLite)  ──►  Telegram alerts  ──►  MCP tools (JSON)
```

1. **Install step** (`install.json`): once per camera, mark the door line, a watch area around the door (so the bag pile is ignored), and the size of 1 bag and 2 stacked bags on screen. The simulator writes this file; on a real site an installer draws it once.
2. **Detect** (`bagguard/counter.py`): colour filter for kraft-paper cement bags inside the watch area, cleaned up, then grouped into shapes.
3. **Track and count**: each shape is followed frame to frame. When it crosses the door line from inside to outside, that is OUT. A small dead-band around the line stops jitter from counting twice. If a bag vanishes right at the line while walking out (hidden behind the pillar), it is reported as a *probable* exit with low confidence and flagged.
4. **Merge cameras**: crossings from the two cameras in the same direction within 2 seconds are one event. Agreement raises confidence. Disagreement on the number of bags, or a single-camera sighting, lowers it and sets `needs_review`.
5. **Alerts**: every movement (with proof), after-hours withdrawals (after 19:00 by default), camera lost/restored, low stock (20%), unusual speed (more than 30 bags in 10 minutes).

## Models, cost and speed

- **AI models used:** none paid, nothing in the cloud. Detection is classic computer vision (OpenCV colour segmentation), tracking is our own nearest-neighbour tracker, and counting is line-crossing logic. It runs on any laptop CPU, no GPU.
- **Cost per run:** ₹0 (no API calls). Telegram messages are free.
- **Speed:** counting takes about **2 to 3 seconds per minute of footage** for both cameras together (about 25 times faster than real time) on a normal laptop CPU. Making the annotated demo video adds about 8 seconds per minute. Alerts go out within about 2 seconds of a bag crossing the door (the time the system waits to see if the second camera saw the same bag).
- **Making the videos** (simulator only) takes about 30 to 60 seconds per minute of video.

## Data and credits

- All videos are made by our own simulator (`bagguard/simulator.py`). No real people, no client data, no third-party footage.
- Libraries: OpenCV (Apache 2.0), NumPy (BSD), MCP Python SDK (MIT), requests (Apache 2.0), imageio-ffmpeg (BSD).
- Ideas we learned from (no code copied): Roboflow `supervision` LineZone counting, ConveyorVision Bag Counter (BSD-3) and CargoTrackAI (MIT) for line-crossing bag counting, Frigate NVR for camera zones and alerts.

## Limits (honest)

- The colour detector is tuned to our simulated bags. On real cameras it should be replaced by a trained bag detector (for example YOLO trained on the public Roboflow "Cement_Bag_count" dataset, CC BY 4.0). The tracker, line counter, camera merger, ledger, alerts and MCP tools stay the same.
- Counting happens at the door. A bag thrown out of a window is not seen.
- The 2-second merge window assumes both cameras' clocks are in sync (NVRs normally are).

## Future upgrades

Steel rods, bricks and sand bags; pile-size check every hour (does the pile shrink as much as the door count says?); live RTSP camera streams; WhatsApp alerts; connect to Kaya orders and deliveries automatically.

## Project layout

```
bagguard/simulator.py   pretend storehouse + 2 virtual CCTV cameras + true answer
bagguard/counter.py     bag finder, tracker, door-line counter, camera merger
bagguard/pipeline.py    runs everything, writes the annotated demo video
bagguard/ledger.py      SQLite stock ledger
bagguard/alerts.py      Telegram
bagguard/evaluate.py    compares the system with the true answer
mcp_server.py           MCP tools
judge_panel.py, web/    judge panel (sliders + randomise)
demo.py, count.py       command-line demo / count your own footage
scripts/benchmark.py    accuracy test on random storehouses
```

Licence: MIT.
