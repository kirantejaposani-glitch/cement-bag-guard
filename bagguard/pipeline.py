"""Runs the whole system on a folder of CCTV footage:
videos -> bag counter (each camera) -> zone merger -> stock ledger -> alerts (+ annotated demo video)."""
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta

import cv2
import numpy as np

from .alerts import Telegram
from .counter import CameraCounter, ZoneMerger
from .ledger import Ledger

DEFAULT_SITE = {
    "site": "Demo construction site",
    "zone": "STORE-A",
    "material": "Cement, 50 kg bag",
    "opening_stock": 200,
    "work_hours": ["08:00", "19:00"],
    "low_stock_percent": 20,
    "max_bags_per_10_min": 30,
}


def load_footage(folder):
    cams = []
    for name in sorted(os.listdir(folder)):
        if name.startswith("cam") and name.endswith(".json"):
            meta = json.load(open(os.path.join(folder, name)))
            meta["path"] = os.path.join(folder, meta["video"])
            cams.append(meta)
    install = json.load(open(os.path.join(folder, "install.json")))
    return cams, install


def _after_hours(dt, site):
    s, e = site["work_hours"]
    hm = dt.strftime("%H:%M")
    return not (s <= hm < e)


def _fmt_sources(srcs):
    return " + ".join(f"{s['camera']} frame {s['frame']}" for s in srcs)


def run(footage_dir, site=None, ledger=None, annotate_path=None, show=False, realtime=False, log=print, progress=None):
    site = {**DEFAULT_SITE, **(site or {})}
    ledger = ledger or Ledger()
    tg = Telegram()
    cams, install = load_footage(footage_dir)
    caps = [cv2.VideoCapture(c["path"]) for c in cams]
    fps = cams[0]["fps"]
    start = datetime.fromisoformat(cams[0]["start_time"])
    w, h = int(caps[0].get(3)), int(caps[0].get(4))
    nframes = int(min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps))
    counters = [CameraCounter(c["camera_id"], install["cameras"][c["camera_id"]], fps, (w, h)) for c in cams]
    merger = ZoneMerger([c["camera_id"] for c in cams])
    run_id = ledger.new_run(site, os.path.abspath(footage_dir), start.isoformat())
    stock = site["opening_stock"]
    totals = {"out": 0, "in": 0}
    recent_out = []
    feed = []          # lines for the on-screen panel
    alerts_feed = []
    flashes = {}       # camera -> (until_frame, text)
    low_sent = False
    writer = None
    tmp_video = None
    if annotate_path:
        tmp_video = annotate_path + ".tmp.mp4"
        writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * len(cams), h + 230))

    def alert(when, level, kind, msg, event_id=None):
        status = tg.send(msg)
        ledger.add_alert(run_id, when.isoformat(timespec="seconds"), level, kind, msg, event_id, status)
        alerts_feed.append((level, when.strftime("%H:%M:%S") + "  " + msg.split("\n")[0]))
        log(f"[ALERT {level}] {msg}  (telegram: {status})")

    def handle(ev):
        nonlocal stock, low_sent
        when = start + timedelta(seconds=ev.time_s)
        sign = -1 if ev.direction == "out" else 1
        stock += sign * ev.bags
        totals[ev.direction] += ev.bags
        ah = _after_hours(when, site)
        rec = {"time": when.isoformat(timespec="seconds"), "direction": ev.direction, "bags": ev.bags,
               "confidence": ev.confidence, "needs_review": ev.needs_review, "reasons": ev.reasons,
               "sources": ev.sources, "stock_after": stock, "after_hours": ah}
        eid = ledger.add_event(run_id, rec)
        word = "bag" if ev.bags == 1 else "bags"
        tag = " [CHECK]" if ev.needs_review else ""
        feed.append((ev.needs_review, f"{when:%H:%M:%S}  {ev.direction.upper():3} {ev.bags} {word}  conf {ev.confidence:.2f}{tag}  stock {stock}  ({_fmt_sources(ev.sources)})"))
        for s in ev.sources:
            flashes[s["camera"]] = (s["frame"] + int(fps * 1.5), f"{'-' if sign < 0 else '+'}{ev.bags} {ev.direction.upper()}")
        if ev.direction == "out":
            recent_out.append((ev.time_s, ev.bags))
            head = "AFTER-HOURS WITHDRAWAL" if ah else "Cement taken out"
            msg = (f"{'🚨' if ah else '📦'} {head}: {ev.bags} {word} left {site['zone']} at {when:%H:%M:%S}.\n"
                   f"Stock now {stock} of {site['opening_stock']} (out today {totals['out']}).\n"
                   f"Confidence {ev.confidence:.2f}. Proof: {_fmt_sources(ev.sources)}.")
        else:
            msg = (f"↩️ {ev.bags} {word} brought back into {site['zone']} at {when:%H:%M:%S}. Stock now {stock}.\n"
                   f"Confidence {ev.confidence:.2f}. Proof: {_fmt_sources(ev.sources)}.")
        if ev.needs_review:
            msg += "\n⚠️ Not sure: please check the video. " + "; ".join(ev.reasons[:2])
        level = "high" if ah else ("review" if ev.needs_review else "info")
        alert(when, level, "after_hours" if ah and ev.direction == "out" else "movement", msg, eid)
        # unusual speed of withdrawals
        window = [b for t, b in recent_out if ev.time_s - t <= 600]
        if ev.direction == "out" and sum(window) == site["max_bags_per_10_min"] + 1:
            alert(when, "high", "burst", f"🚨 Unusual: more than {site['max_bags_per_10_min']} bags out of {site['zone']} in 10 minutes.")
        if not low_sent and stock <= site["opening_stock"] * site["low_stock_percent"] / 100:
            low_sent = True
            alert(when, "warning", "low_stock", f"📉 Low stock in {site['zone']}: only {stock} bags left. Time to reorder.")

    log(f"Run {run_id}: {len(cams)} cameras, {nframes} frames at {fps} fps, opening stock {stock}. Telegram: {'ON' if tg.enabled else 'off (dry run)'}")
    t0 = time.time()
    cam_status = {c["camera_id"]: "ok" for c in cams}
    for fi in range(nframes):
        frames = []
        for cap in caps:
            ok, fr = cap.read()
            frames.append(fr if ok else np.zeros((h, w, 3), np.uint8))
        now_s = fi / fps
        when = start + timedelta(seconds=now_s)
        for cc, fr in zip(counters, frames):
            status, crossings = cc.update(fi, fr)
            merger.set_health(cc.cam_id, status, now_s)
            if status != cam_status[cc.cam_id]:
                if status != "ok":
                    alert(when, "warning", "camera", f"📷 {cc.cam_id} problem: {status.replace('_', ' ')} at {when:%H:%M:%S}. Counting continues with the other camera.")
                else:
                    alert(when, "info", "camera", f"✅ {cc.cam_id} picture is back at {when:%H:%M:%S}.")
                cam_status[cc.cam_id] = status
            for c in crossings:
                for ev in merger.add(c):
                    handle(ev)
        for ev in merger.flush(now_s):
            handle(ev)
        if writer is not None or show:
            panel = _draw(frames, counters, fi, flashes, stock, totals, site, feed, alerts_feed, when, w, h)
            if writer is not None:
                writer.write(panel)
            if show:
                cv2.imshow("Cement Bag Guard", panel)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if realtime:
            lag = fi / fps - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
        if progress and fi % 30 == 0:
            progress(fi / nframes)
    for ev in merger.flush(nframes / fps, force=True):
        handle(ev)
    for cap in caps:
        cap.release()
    if writer is not None:
        writer.release()
        _to_h264(tmp_video, annotate_path)
    if show:
        cv2.destroyAllWindows()
    ledger.finish_run(run_id)
    secs = time.time() - t0
    summary = {"run_id": run_id, "opening_stock": site["opening_stock"], "bags_out": totals["out"],
               "bags_in": totals["in"], "closing_stock": stock, "events": len(ledger.events(run_id)),
               "needs_review": sum(e["needs_review"] for e in ledger.events(run_id)),
               "processing_seconds": round(secs, 1), "video_seconds": round(nframes / fps, 1)}
    log(f"Done: {json.dumps(summary)}")
    return summary


def _to_h264(src, dst):
    """Re-encode to H.264 so the video plays in any browser."""
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-preset", "veryfast", "-crf", "26", dst], check=True)
        os.remove(src)
    except Exception:
        shutil.move(src, dst)


def _draw(frames, counters, fi, flashes, stock, totals, site, feed, alerts_feed, when, w, h):
    views = []
    for fr, cc in zip(frames, counters):
        v = fr.copy()
        if cc.health.ok:
            cv2.polylines(v, [cc.mask_poly()], True, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.line(v, tuple(np.int32(cc.A)), tuple(np.int32(cc.B)), (0, 0, 255), 2, cv2.LINE_AA)
            for d in cc.last_dets:
                x, y, bw, bh = d.box
                cv2.rectangle(v, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (0, 255, 0), 2)
                cv2.putText(v, "bag", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        f = flashes.get(cc.cam_id)
        if f and fi <= f[0]:
            cv2.putText(v, f[1], (w // 2 - 70, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)
        views.append(v)
    top = np.hstack(views)
    W = top.shape[1]
    panel = np.full((230, W, 3), 245, np.uint8)
    cv2.putText(panel, f"{site['zone']}: cement bags", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    col = (0, 0, 200) if stock <= site["opening_stock"] * site["low_stock_percent"] / 100 else (30, 120, 30)
    cv2.putText(panel, f"{stock}", (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.2, col, 4, cv2.LINE_AA)
    cv2.putText(panel, "bags in store", (15, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(panel, f"start {site['opening_stock']}   out {totals['out']}   in {totals['in']}", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(panel, when.strftime("%H:%M:%S"), (15, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(panel, "LOG (each line cites camera + frame)", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    for i, (rev, line) in enumerate(feed[-6:]):
        cv2.putText(panel, line[:118], (250, 55 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 90, 200) if rev else (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(panel, "ALERTS (sent to Telegram)", (250, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    for i, (lvl, line) in enumerate(alerts_feed[-3:]):
        c = {"high": (0, 0, 210), "warning": (0, 120, 220), "review": (0, 90, 200)}.get(lvl, (30, 30, 30))
        txt = line.encode("ascii", "ignore").decode()
        cv2.putText(panel, txt[:118], (250, 190 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    return np.vstack([top, panel])
