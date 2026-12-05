"""Storehouse simulator.

Draws a pretend construction-site storehouse full of cement bags, with generic
block-shaped workers (never real people) carrying bags out of the door, and
films it with TWO virtual CCTV cameras. Writes:
  cam1.mp4, cam2.mp4          - the two CCTV videos (what the counter watches)
  cam1.json, cam2.json        - recorder info (camera id, fps, start time)
  install.json                - door line + watch area drawn on each camera picture
  ground_truth.json           - the TRUE answer (only used later to score accuracy;
                                the counter never reads it)
"""
import json
import math
import os
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta

import cv2
import numpy as np

from .camera3d import PinholeCamera

FPS = 15
W, H = 640, 360
ROOM_X, ROOM_Y, ROOM_Z = 12.0, 8.0, 3.5
DOOR_Y0, DOOR_Y1, DOOR_Z = 3.3, 4.7, 2.3
LINE_X = 11.3          # counting line on the floor, just inside the door
CARRY_Z = 1.55         # height of a bag carried on the shoulder
BAG = (0.62, 0.42, 0.16)
WALK_SPEED = 1.25      # metres per second
VANISH_X = 12.35       # past this a worker is outside and no longer visible

C_BAG = (95, 160, 200)       # kraft-paper tan (BGR)
C_FLOOR = (105, 108, 112)
C_WALL = (185, 190, 196)
C_OUTSIDE = (225, 205, 170)
C_PILLAR = (140, 142, 148)
C_BODY = (150, 85, 35)
C_LEGS = (60, 50, 45)
C_HEAD = (70, 70, 78)

PILLAR = (8.55, 2.65, 0.30)  # x, y, size


def make_cameras():
    return [
        PinholeCamera("CAM-1", (0.4, 0.4, 3.4), (10.0, 4.6, 0.7), W, H, 430),
        PinholeCamera("CAM-2", (6.0, 7.8, 3.4), (10.6, 3.4, 0.7), W, H, 430),
    ]


# ---------------------------------------------------------------- scenario
@dataclass
class Trip:
    kind: str            # "out" (takes bags out), "return" (brings bags back), "empty" (walks in and out)
    n_bags: int
    start: float
    lane_in: float
    lane_out: float
    pile_y: float
    waypoints: list = field(default_factory=list)  # (t, x, y, carrying)


def _build_path(trip):
    """Turn a trip into timed waypoints."""
    pts = []
    if trip.kind == "out":
        legs = [((VANISH_X + 0.2, trip.lane_in), False), ((9.2, trip.lane_in), False),
                ((4.7, trip.pile_y), False), ("pause", 1.6), ((9.2, trip.lane_out), True),
                ((VANISH_X + 0.2, trip.lane_out), True)]
    elif trip.kind == "return":
        legs = [((VANISH_X + 0.2, trip.lane_in), True), ((9.2, trip.lane_in), True),
                ((4.7, trip.pile_y), True), ("pause", 1.6), ((9.2, trip.lane_out), False),
                ((VANISH_X + 0.2, trip.lane_out), False)]
    else:
        legs = [((VANISH_X + 0.2, trip.lane_in), False), ((7.0, trip.pile_y), False),
                ("pause", 2.0), ((VANISH_X + 0.2, trip.lane_out), False)]
    t = trip.start
    cur = None
    carrying = legs[0][1]
    for leg in legs:
        if leg[0] == "pause":
            t += leg[1]
            # carrying state flips at the pile
            carrying = not carrying
            pts.append((t, cur[0], cur[1], carrying))
            continue
        (x, y), carrying_leg = leg
        if cur is None:
            pts.append((t, x, y, carrying_leg))
        else:
            d = math.hypot(x - cur[0], y - cur[1])
            t += d / WALK_SPEED
            pts.append((t, x, y, carrying_leg))
        cur = (x, y)
    trip.waypoints = pts


def trip_state(trip, t):
    """Position and carrying state of a trip's worker at time t (None if not on screen)."""
    wp = trip.waypoints
    if t < wp[0][0] or t > wp[-1][0]:
        return None
    for a, b in zip(wp, wp[1:]):
        if a[0] <= t <= b[0]:
            if b[0] == a[0]:
                f = 1.0
            else:
                f = (t - a[0]) / (b[0] - a[0])
            x = a[1] + f * (b[1] - a[1])
            y = a[2] + f * (b[2] - a[2])
            moving = (a[1], a[2]) != (b[1], b[2])
            dx, dy = b[1] - a[1], b[2] - a[2]
            carrying = b[3] if moving else a[3]
            # pause segment: carrying flips at the END of the pause
            if not moving:
                carrying = a[3] if f < 1.0 else b[3]
                carrying = not b[3] if f < 1.0 else b[3]
            return x, y, carrying, moving, (dx, dy)
    return None


def _crossing_time(trip, direction):
    """Exact time the bag crosses the door line (ground truth)."""
    wp = trip.waypoints
    for a, b in zip(wp, wp[1:]):
        if direction == "out" and a[1] < LINE_X <= b[1] and b[3]:
            return a[0] + (LINE_X - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
        if direction == "in" and a[1] >= LINE_X > b[1] and b[3]:
            return a[0] + (a[1] - LINE_X) / (a[1] - b[1]) * (b[0] - a[0])
    return None


@dataclass
class ScenarioParams:
    opening_stock: int = 200
    bags_out: int = 14
    bags_returned: int = 1
    double_carry_trips: int = 2     # trips where a worker carries 2 bags at once
    empty_walkers: int = 2          # people walking in/out with no bag (must NOT be counted)
    after_hours: bool = True        # make the last ~25% of withdrawals happen after 7 PM
    camera_glitch: bool = True      # CAM-2 loses signal for a few seconds
    seed: int = 7
    start_time: str = "2026-12-05T14:00:00+05:30"
    work_end: str = "19:00"


def build_scenario(p: ScenarioParams):
    rng = random.Random(p.seed)
    if p.bags_out < 0 or p.bags_returned < 0:
        raise ValueError("numbers must be positive")
    if p.bags_out > p.opening_stock:
        raise ValueError("cannot take out more bags than are in the store")
    # split withdrawals into trips of 1 or 2 bags
    doubles = min(p.double_carry_trips, p.bags_out // 2)
    out_trips = [2] * doubles + [1] * (p.bags_out - 2 * doubles)
    kinds = [("out", n) for n in out_trips] + [("return", 1)] * p.bags_returned + [("empty", 0)] * p.empty_walkers
    rng.shuffle(kinds)
    # keep the very first and last trips as "out" so the story is clear
    trips = []
    t = 1.5
    for kind, n in kinds:
        lane_in = rng.uniform(3.6, 4.4)
        lane_out = rng.uniform(3.6, 4.4)
        pile_y = rng.uniform(1.6, 6.6)
        tr = Trip(kind, n, t, lane_in, lane_out, pile_y)
        _build_path(tr)
        trips.append(tr)
        t += rng.uniform(3.2, 6.5)
    # the door is narrow: workers wait for each other, so two bags never pass the
    # door line within ~2.5 s of each other (in either direction); nudge later trips
    def exit_times():
        out = []
        for tr in trips:
            for d in ("out", "in"):
                ct = _crossing_time(tr, d)
                if ct is not None:
                    out.append((ct, tr))
        return sorted(out, key=lambda e: e[0])
    for _ in range(2000):
        ets = exit_times()
        bumped = False
        for (t1, a), (t2, b) in zip(ets, ets[1:]):
            if a is b:
                continue
            if t2 - t1 < 2.5:
                b.start += 1.0
                _build_path(b)
                bumped = True
                break
        if not bumped:
            break
    duration = max(tr.waypoints[-1][0] for tr in trips) + 2.0

    # truth list
    truth = []
    for tr in trips:
        if tr.kind == "out":
            truth.append({"direction": "out", "bags": tr.n_bags, "t": round(_crossing_time(tr, "out"), 2)})
        elif tr.kind == "return":
            truth.append({"direction": "in", "bags": tr.n_bags, "t": round(_crossing_time(tr, "in"), 2)})
    truth.sort(key=lambda e: e["t"])

    start = datetime.fromisoformat(p.start_time)
    if p.after_hours:
        outs = [e for e in truth if e["direction"] == "out"]
        if outs:
            k = max(0, int(len(outs) * 0.75) - (1 if len(outs) * 0.75 == int(len(outs) * 0.75) else 0))
            k = min(k, len(outs) - 1)
            cut = outs[k]["t"] - 0.8
            hh, mm = map(int, p.work_end.split(":"))
            end_dt = start.replace(hour=hh, minute=mm, second=0)
            start = end_dt - timedelta(seconds=cut)

    glitch = None
    if p.camera_glitch and truth:
        # blank CAM-2 around one of the middle withdrawals
        mid = truth[len(truth) // 2]["t"]
        g0 = max(0.5, mid - rng.uniform(1.5, 3.0))
        glitch = (round(g0, 2), round(g0 + 5.0, 2))

    for e in truth:
        e["time"] = (start + timedelta(seconds=e["t"])).isoformat(timespec="seconds")
    return trips, truth, duration, start, glitch


# ---------------------------------------------------------------- drawing
def _shade(color, k):
    return tuple(int(max(0, min(255, c * k))) for c in color)


LIGHT = np.array([0.35, -0.45, 0.82])
LIGHT /= np.linalg.norm(LIGHT)


def box_faces(x, y, z0, sx, sy, sz):
    x0, x1, y0, y1, z1 = x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2, z0 + sz
    return [
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)),
        ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0)),
        ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
    ]


def draw_box(img, cam, x, y, z0, sx, sy, sz, color, edge=None, layers=0):
    for poly, n in box_faces(x, y, z0, sx, sy, sz):
        poly = np.array(poly)
        c = poly.mean(axis=0)
        if np.dot(np.array(n), cam.pos - c) <= 0:
            continue
        pts, _ = cam.project_polygon(poly)
        if pts is None:
            continue
        k = 0.62 + 0.38 * max(0.0, float(np.dot(n, LIGHT)))
        ipts = np.round(pts * 4).astype(np.int32)
        cv2.fillConvexPoly(img, ipts, _shade(color, k), lineType=cv2.LINE_AA, shift=2)
        if edge is not None:
            cv2.polylines(img, [ipts], True, edge, 1, cv2.LINE_AA, shift=2)
        if layers and n[2] == 0:
            for i in range(1, layers):
                zz = z0 + sz * i / layers
                a = poly[0].copy(); b = poly[1].copy(); a[2] = zz; b[2] = zz
                if min(cam.to_cam(a[None])[0][2], cam.to_cam(b[None])[0][2]) < 0.3:
                    continue
                pa = cam.project(a[None])[0]; pb = cam.project(b[None])[0]
                cv2.line(img, tuple(np.int32(pa)), tuple(np.int32(pb)), _shade(color, 0.45), 1, cv2.LINE_AA)


def render_background(cam):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (40, 40, 40)
    def poly(p, col):
        pts, _ = cam.project_polygon(np.array(p, float))
        if pts is not None:
            cv2.fillPoly(img, [np.round(pts * 4).astype(np.int32)], col, cv2.LINE_AA, shift=2)
    X, Y, Z = ROOM_X, ROOM_Y, ROOM_Z
    poly([(0, 0, 0), (X, 0, 0), (X, Y, 0), (0, Y, 0)], C_FLOOR)
    # walls (only ones facing each camera are visible)
    walls = [([(0, Y, 0), (X, Y, 0), (X, Y, Z), (0, Y, Z)], (0, -1, 0), 0.95),
             ([(X, 0, 0), (X, Y, 0), (X, Y, Z), (X, 0, Z)], (-1, 0, 0), 0.85),
             ([(0, 0, 0), (0, Y, 0), (0, Y, Z), (0, 0, Z)], (1, 0, 0), 0.9),
             ([(0, 0, 0), (X, 0, 0), (X, 0, Z), (0, 0, Z)], (0, 1, 0), 0.8)]
    for p, n, k in walls:
        c = np.array(p).mean(axis=0)
        if np.dot(n, cam.pos - c) > 0:
            poly(p, _shade(C_WALL, k))
    # door opening to the bright outside
    poly([(X - 0.01, DOOR_Y0, 0), (X - 0.01, DOOR_Y1, 0), (X - 0.01, DOOR_Y1, DOOR_Z), (X - 0.01, DOOR_Y0, DOOR_Z)], C_OUTSIDE)
    # painted yellow safety line at the door (just paint, the counter does not use it)
    pa = cam.project(np.array([[LINE_X, DOOR_Y0, 0.0], [LINE_X, DOOR_Y1, 0.0]]))
    cv2.line(img, tuple(np.int32(pa[0])), tuple(np.int32(pa[1])), (40, 200, 230), 2, cv2.LINE_AA)
    # floor grid joints
    for gx in np.arange(1, X, 2.0):
        p = cam.project(np.array([[gx, 0.05, 0], [gx, Y - 0.05, 0]]))
        cv2.line(img, tuple(np.int32(p[0])), tuple(np.int32(p[1])), _shade(C_FLOOR, 0.85), 1, cv2.LINE_AA)
    return img


class Pile:
    """The stack of bags, drawn as columns of bags that shrink as bags are taken."""
    def __init__(self, n):
        self.cols = [(x, y) for x in (1.0, 1.7, 2.4, 3.1, 3.8) for y in np.arange(1.2, 7.21, 0.6)]
        self.heights = [0] * len(self.cols)
        self.cap = 10
        for i in range(min(n, self.cap * len(self.cols))):
            self.heights[i % len(self.cols)] += 1

    def take(self, y, n=1):
        for _ in range(n):
            cand = [i for i, h in enumerate(self.heights) if h > 0]
            if not cand:
                return
            i = min(cand, key=lambda i: (abs(self.cols[i][1] - y), -self.cols[i][0], -self.heights[i]))
            self.heights[i] -= 1

    def put(self, y, n=1):
        for _ in range(n):
            i = min(range(len(self.cols)), key=lambda i: (abs(self.cols[i][1] - y), -self.cols[i][0]))
            self.heights[i] += 1

    def items(self):
        for (x, y), h in zip(self.cols, self.heights):
            if h > 0:
                yield x, y, h


def render_frame(cam, bg, pile, workers, rng_np, t):
    img = bg.copy()
    items = []
    for x, y, h in pile.items():
        items.append(("pile", x, y, h))
    items.append(("pillar", PILLAR[0], PILLAR[1], 0))
    for w in workers:
        items.append(("worker",) + w)
    # far to near
    def depth(it):
        return float(np.linalg.norm(cam.pos[:2] - np.array([it[1], it[2]])))
    items.sort(key=depth, reverse=True)
    for it in items:
        if it[0] == "pile":
            _, x, y, h = it
            draw_box(img, cam, x, y, 0, 0.62, 0.5, 0.15 * h, C_BAG, edge=_shade(C_BAG, 0.55), layers=h)
        elif it[0] == "pillar":
            s = PILLAR[2]
            draw_box(img, cam, PILLAR[0], PILLAR[1], 0, s, s, ROOM_Z, C_PILLAR)
        else:
            _, x, y, carrying, nbags, phase, (dx, dy) = it
            # legs swing a little while walking
            sw = 0.12 * math.sin(phase)
            nd = math.hypot(dx, dy) or 1.0
            ux, uy = dx / nd, dy / nd
            draw_box(img, cam, x + ux * sw, y + uy * sw - 0.1, 0, 0.16, 0.16, 0.85, C_LEGS)
            draw_box(img, cam, x - ux * sw, y - uy * sw + 0.1, 0, 0.16, 0.16, 0.85, C_LEGS)
            draw_box(img, cam, x, y, 0.85, 0.30, 0.46, 0.62, C_BODY)
            hc = cam.project(np.array([[x, y, 1.63]]))[0]
            zc = cam.to_cam(np.array([[x, y, 1.63]]))[0][2]
            if zc > 0.2:
                cv2.circle(img, tuple(np.int32(hc)), max(2, int(cam.f * 0.13 / zc)), C_HEAD, -1, cv2.LINE_AA)
            if carrying:
                for k in range(nbags):
                    draw_box(img, cam, x, y, CARRY_Z - BAG[2] / 2 + 0.17 * k + 0.12, BAG[0], BAG[1], BAG[2], C_BAG,
                             edge=_shade(C_BAG, 0.55))
    # camera noise + small light flicker (like a cheap CCTV)
    flick = 1.0 + 0.04 * math.sin(t * 0.9) + rng_np.normal(0, 0.01)
    noise = _noise_bank(rng_np)[rng_np.integers(0, 12)]
    img = \
        np.clip(cv2.convertScaleAbs(img, alpha=flick).astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


_NOISE = None


def _noise_bank(rng_np):
    global _NOISE
    if _NOISE is None:
        _NOISE = [rng_np.normal(0, 5.0, (H, W, 3)).astype(np.int16) for _ in range(12)]
    return _NOISE


def overlay_osd(img, cam_id, when):
    cv2.putText(img, f"{cam_id}  STORE-A", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, when.strftime("%Y-%m-%d %H:%M:%S"), (W - 200, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def install_config(cams):
    """What an installer draws once on each camera picture: the door line and a
    watch area around the door (so the bag pile is ignored)."""
    out = {"zone": "STORE-A", "cameras": {}}
    for cam in cams:
        a, b = cam.project(np.array([[LINE_X, DOOR_Y0 - 0.4, CARRY_Z], [LINE_X, DOOR_Y1 + 0.4, CARRY_Z]]))
        outside = cam.project(np.array([[ROOM_X, (DOOR_Y0 + DOOR_Y1) / 2, CARRY_Z]]))[0]
        corners = []
        for x in (8.2, ROOM_X):
            for y in (DOOR_Y0 - 1.0, DOOR_Y1 + 1.0):
                for z in (0.9, 2.2):
                    corners.append((x, y, z))
        pts = cam.project(np.array(corners)).astype(np.float32)
        hull = cv2.convexHull(pts).reshape(-1, 2)
        hull[:, 0] = np.clip(hull[:, 0], 0, W - 1)
        hull[:, 1] = np.clip(hull[:, 1], 0, H - 1)
        # typical size of one bag on screen near the door (pixels^2)
        # (an installer does this once: walk past the door with 1 bag, then with 2 stacked bags)
        def area(n):
            px = []
            for y in np.linspace(DOOR_Y0 + 0.3, DOOR_Y1 - 0.3, 5):
                m = np.zeros((H, W, 3), np.uint8)
                for k in range(n):
                    draw_box(m, cam, LINE_X, y, CARRY_Z - BAG[2] / 2 + 0.17 * k + 0.12, BAG[0], BAG[1], BAG[2], (255, 255, 255))
                px.append(int((m[:, :, 0] > 0).sum()))
            return int(np.median(px))
        out["cameras"][cam.cam_id] = {
            "door_line": [[round(float(a[0]), 1), round(float(a[1]), 1)], [round(float(b[0]), 1), round(float(b[1]), 1)]],
            "outside_point": [round(float(outside[0]), 1), round(float(outside[1]), 1)],
            "watch_area": [[round(float(u), 1), round(float(v), 1)] for u, v in hull],
            "one_bag_area_px": area(1),
            "two_bag_area_px": area(2),
        }
    return out


def simulate(params: ScenarioParams, out_dir: str, progress=None):
    os.makedirs(out_dir, exist_ok=True)
    trips, truth, duration, start, glitch = build_scenario(params)
    cams = make_cameras()
    bgs = [render_background(c) for c in cams]
    pile = Pile(params.opening_stock)
    writers = [cv2.VideoWriter(os.path.join(out_dir, f"{c.cam_id.lower().replace('-', '')}.mp4"),
                               cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)) for c in cams]
    rng_np = np.random.default_rng(params.seed)
    nframes = int(duration * FPS)
    picked = set()
    for fi in range(nframes):
        t = fi / FPS
        workers = []
        for i, tr in enumerate(trips):
            st = trip_state(tr, t)
            if st is None:
                continue
            x, y, carrying, moving, d = st
            # pile changes at the pick/drop moment
            if tr.kind in ("out", "return") and not moving and i not in picked:
                if tr.kind == "out":
                    pile.take(y, tr.n_bags)
                else:
                    pile.put(y, tr.n_bags)
                picked.add(i)
            if x > VANISH_X:
                continue
            workers.append((x, y, carrying, max(tr.n_bags, 1), t * 7.0 if moving else 0.0, d))
        when = start + timedelta(seconds=t)
        for ci, (cam, bg, wr) in enumerate(zip(cams, bgs, writers)):
            if ci == 1 and glitch and glitch[0] <= t <= glitch[1]:
                img = np.zeros((H, W, 3), np.uint8)
                cv2.putText(img, "NO SIGNAL", (W // 2 - 70, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 90), 2)
            else:
                img = render_frame(cam, bg, pile, workers, rng_np, t)
                overlay_osd(img, cam.cam_id, when)
            wr.write(img)
        if progress and fi % 30 == 0:
            progress(fi / nframes)
    for wr in writers:
        wr.release()
    for cam in cams:
        with open(os.path.join(out_dir, f"{cam.cam_id.lower().replace('-', '')}.json"), "w") as f:
            json.dump({"camera_id": cam.cam_id, "zone": "STORE-A", "fps": FPS,
                       "start_time": start.isoformat(timespec="seconds"),
                       "video": f"{cam.cam_id.lower().replace('-', '')}.mp4"}, f, indent=2)
    with open(os.path.join(out_dir, "install.json"), "w") as f:
        json.dump(install_config(cams), f, indent=2)
    gt = {
        "note": "TRUE answer made by the simulator. The counter never reads this file; it is only used to score accuracy.",
        "params": asdict(params),
        "video_start": start.isoformat(timespec="seconds"),
        "cam2_no_signal_seconds": glitch,
        "opening_stock": params.opening_stock,
        "bags_out": sum(e["bags"] for e in truth if e["direction"] == "out"),
        "bags_in": sum(e["bags"] for e in truth if e["direction"] == "in"),
        "events": truth,
    }
    gt["closing_stock"] = params.opening_stock - gt["bags_out"] + gt["bags_in"]
    with open(os.path.join(out_dir, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=2)
    return gt
