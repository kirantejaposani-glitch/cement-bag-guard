"""The bag counter. It only looks at the camera pictures (pixels).

For each camera:
  1. find cement-bag coloured shapes inside the watch area near the door,
  2. follow each shape from frame to frame (a simple tracker),
  3. when a shape crosses the door line going OUT (or IN), report a crossing.
Then the zone merger joins the two cameras: if both cameras report the same
crossing within 2 seconds it is ONE event, not two.

People are never detected, counted or followed: only bag-coloured shapes are.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# colour of a kraft-paper cement bag in HSV (OpenCV scale). Tuned on the
# simulator; on a real site this step is replaced by a YOLO bag detector.
BAG_HSV_LO = np.array([10, 80, 70], np.uint8)
BAG_HSV_HI = np.array([24, 190, 255], np.uint8)


@dataclass
class Detection:
    cx: float
    cy: float
    area: int
    box: tuple


@dataclass
class Track:
    tid: int
    points: list = field(default_factory=list)   # (frame, cx, cy, area)
    sides: list = field(default_factory=list)    # +1 outside, -1 inside, 0 off the line
    last_frame: int = 0
    counted: set = field(default_factory=set)


@dataclass
class Crossing:
    camera: str
    frame: int
    time_s: float
    direction: str        # "out" or "in"
    bags: int
    confidence: float
    area_ratio: float
    track_id: int
    reasons: list


class CameraHealth:
    """Notices when a camera shows no picture or a frozen picture."""
    def __init__(self, fps):
        self.fps = fps
        self.prev = None
        self.frozen_frames = 0
        self.ok = True

    def check(self, frame):
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45))
        dark = small.mean() < 25 and small.std() < 20
        if self.prev is not None and cv2.absdiff(small, self.prev).mean() < 0.3:
            self.frozen_frames += 1
        else:
            self.frozen_frames = 0
        self.prev = small
        frozen = self.frozen_frames > 3 * self.fps
        status = "no_signal" if dark else ("frozen" if frozen else "ok")
        self.ok = status == "ok"
        return status


class CameraCounter:
    def __init__(self, cam_id, cfg, fps, frame_size):
        self.cam_id = cam_id
        self.fps = fps
        w, h = frame_size
        self.mask = np.zeros((h, w), np.uint8)
        self._poly = np.array(cfg["watch_area"], np.int32)
        cv2.fillPoly(self.mask, [self._poly], 255)
        self.A = np.array(cfg["door_line"][0], float)
        self.B = np.array(cfg["door_line"][1], float)
        out_pt = np.array(cfg["outside_point"], float)
        self.out_sign = np.sign(self._cross(out_pt))
        self.one = float(cfg["one_bag_area_px"])
        self.two = float(cfg.get("two_bag_area_px", 1.56 * self.one))
        self.min_area = 0.3 * self.one
        self.tracks = {}
        self.next_id = 1
        self.health = CameraHealth(fps)
        self.last_dets = []
        self.recent = []   # recent crossings (frame, x, y, direction)

    def _out_dist(self, x, y):
        """Signed distance to the door line in pixels: positive = outside."""
        d = self.B - self.A
        return self.out_sign * self._cross(np.array([x, y])) / np.linalg.norm(d)

    def _line_dist(self, x, y):
        d = self.B - self.A
        return abs(self._cross(np.array([x, y]))) / np.linalg.norm(d)

    def _vanished_at_door(self, tr):
        """Track ended (or started) right at the door line without a clean crossing."""
        if tr.counted or len(tr.points) < 6:
            return None
        near = 1.6 * math.sqrt(self.one)
        f_last, x1, y1, _ = tr.points[-1]
        f0, x0, y0, _ = tr.points[-6]
        if tr.sides[-1] != -1 or self._out_dist(x1, y1) < -near:
            return None
        # was it moving towards (or over) the line?
        if self._out_dist(x1, y1) <= self._out_dist(x0, y0) + 1.0:
            return None
        for (rf, rx, ry, rd) in self.recent:
            if rd == "out" and abs(rf - f_last) <= 1.5 * self.fps and math.hypot(rx - x1, ry - y1) < 4 * near:
                return None
        areas = [p[3] for p in tr.points[-12:-3]] or [tr.points[-1][3]]
        nb, conf, r1 = self.bags_from_area(float(np.median(areas)))
        self.recent.append((f_last, x1, y1, "out"))
        return Crossing(self.cam_id, f_last, f_last / self.fps, "out", nb, round(min(conf, 0.5), 2), round(r1, 2), tr.tid,
                        ["bag disappeared at the door line (view blocked?); probably went out"])

    def _appeared_at_door(self, tr, fi):
        """A bag that first showed up right at the door line (view was blocked outside it)
        and then walked INTO the store: a probable bag coming in, low confidence."""
        if tr.counted or len(tr.points) != 10:
            return None
        near = 1.6 * math.sqrt(self.one)
        f0, x0, y0, _ = tr.points[0]
        f1, x1, y1, _ = tr.points[-1]
        if 1 in tr.sides or tr.sides[0] != -1 or self._line_dist(x0, y0) > near:
            return None
        if self._line_dist(x1, y1) <= self._line_dist(x0, y0) + 0.25 * near:
            return None   # not walking away from the door
        for (rf, rx, ry, rd) in self.recent:
            if abs(rf - f0) <= 1.5 * self.fps and math.hypot(rx - x0, ry - y0) < 4 * near:
                return None
        nb, conf, r1 = self.bags_from_area(float(np.median([p[3] for p in tr.points])))
        tr.counted.add("in")
        self.recent.append((f0, x0, y0, "in"))
        return Crossing(self.cam_id, f0, f0 / self.fps, "in", nb, round(min(conf, 0.5), 2), round(r1, 2), tr.tid,
                        ["bag appeared at the door line and walked in (view outside the line blocked?)"])

    def mask_poly(self):
        return self._poly

    def _cross(self, p):
        d = self.B - self.A
        return d[0] * (p[1] - self.A[1]) - d[1] * (p[0] - self.A[0])

    def _side(self, cx, cy, prev=0):
        p = np.array([cx, cy])
        d = self.B - self.A
        t = np.dot(p - self.A, d) / np.dot(d, d)
        if t < -0.15 or t > 1.15:
            return 0
        dist = self._cross(p) / np.linalg.norm(d)   # signed distance to the line in pixels
        if abs(dist) < 3.0 and prev != 0:
            return prev   # too close to the line to tell: keep the last side (stops jitter)
        return 1 if np.sign(dist) == self.out_sign else -1

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, BAG_HSV_LO, BAG_HSV_HI)
        m = cv2.bitwise_and(m, self.mask)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        dets = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a >= self.min_area:
                dets.append(Detection(float(cents[i][0]), float(cents[i][1]), int(a), (int(x), int(y), int(w), int(h))))
        return dets

    def bags_from_area(self, area):
        """1 or 2 bags (or more) from the size of the shape, with how sure we are."""
        r1 = area / self.one
        if r1 < 0.55:
            return 1, 0.55, r1
        lr = math.log(area)
        l1, l2 = math.log(self.one), math.log(self.two)
        step = l2 - l1
        n = 1 + (lr - l1) / step
        nb = max(1, int(round(n)))
        nb = min(nb, 4)
        frac = abs(n - nb)                # 0 = exactly the expected size, 0.5 = halfway
        conf = max(0.5, 0.97 - 0.9 * frac)
        return nb, conf, r1

    def update(self, fi, frame):
        """Process one frame. Returns (health_status, list_of_crossings)."""
        status = self.health.check(frame)
        if status != "ok":
            self.last_dets = []
            return status, []
        dets = self.detect(frame)
        self.last_dets = dets
        # match detections to tracks (closest first)
        pairs = []
        for tid, tr in self.tracks.items():
            _, px, py, pa = tr.points[-1]
            for j, d in enumerate(dets):
                dist = math.hypot(d.cx - px, d.cy - py)
                gate = max(25.0, 2.2 * math.sqrt(max(pa, d.area)))
                # a bag already counted through the door that drops out of view, even
                # briefly, is finished: a new bag at the door gets a new track
                max_gap = 2 if tr.counted else int(self.fps * 0.8)
                if dist < gate and fi - tr.last_frame <= max_gap:
                    pairs.append((dist, tid, j))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j)
            self._add(self.tracks[tid], fi, dets[j])
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = Track(self.next_id)
                self.next_id += 1
                self.tracks[tr.tid] = tr
                self._add(tr, fi, d)
        events = []
        # forget old tracks; a bag that vanished right at the door while walking out
        # (view blocked) is reported as a PROBABLE crossing with low confidence
        for tid in [t for t, tr in self.tracks.items() if fi - tr.last_frame > self.fps]:
            tr = self.tracks.pop(tid)
            e = self._vanished_at_door(tr)
            if e:
                events.append(e)
        # look for crossings
        for tr in self.tracks.values():
            if tr.last_frame != fi or len(tr.sides) < 3:
                continue
            e = self._appeared_at_door(tr, fi)
            if e:
                events.append(e)
                continue
            s = tr.sides
            for direction, before, after in (("out", -1, 1), ("in", 1, -1)):
                if tr.counted:
                    continue   # one bag shape is counted once, in one direction
                if s[-1] == after and before in s[:-1] and s[-2] in (after, before):
                    # was on the 'before' side earlier and is now on the 'after' side
                    last_before = max(i for i, v in enumerate(s[:-1]) if v == before)
                    if all(v != before for v in s[last_before + 1:]):
                        ev = self._make_event(tr, fi, direction)
                        events.append(ev)
                        tr.counted.add(direction)
                        self.recent.append((fi, tr.points[-1][1], tr.points[-1][2], direction))
        return "ok", events

    def _add(self, tr, fi, d):
        tr.points.append((fi, d.cx, d.cy, d.area))
        tr.sides.append(self._side(d.cx, d.cy, tr.sides[-1] if tr.sides else 0))
        tr.last_frame = fi

    def _make_event(self, tr, fi, direction):
        areas = [p[3] for p in tr.points[-8:]]
        area = float(np.median(areas))
        nb, conf, r1 = self.bags_from_area(area)
        reasons = []
        if len(tr.points) < 6:
            conf -= 0.12
            reasons.append("bag seen only briefly")
        spread = (max(areas) - min(areas)) / max(1.0, area)
        if spread > 0.6:
            conf -= 0.1
            reasons.append("bag shape changed a lot (partly hidden?)")
        if conf < 0.8:
            reasons.append(f"bag count from size is uncertain (size = {r1:.2f} x one bag)")
        return Crossing(self.cam_id, fi, fi / self.fps, direction, nb, round(max(0.3, conf), 2), round(r1, 2), tr.tid, reasons)


# ------------------------------------------------------------- zone merger
@dataclass
class ZoneEvent:
    direction: str
    bags: int
    time_s: float
    confidence: float
    needs_review: bool
    reasons: list
    sources: list   # [{camera, frame, time_s, bags, confidence}]


class ZoneMerger:
    """Joins crossings from cameras that watch the SAME door so a bag seen by
    two cameras is counted once. Two crossings in the same direction from
    different cameras within `window_s` seconds are the same bag(s)."""

    def __init__(self, camera_ids, window_s=2.0, review_below=0.75):
        self.cams = camera_ids
        self.window = window_s
        self.review_below = review_below
        self.pending = []   # crossings waiting for a partner
        self.health = {c: "ok" for c in camera_ids}
        self.health_log = {c: [] for c in camera_ids}

    def set_health(self, cam, status, t):
        if status != self.health[cam]:
            self.health_log[cam].append((t, status))
        self.health[cam] = status

    def _was_healthy(self, cam, t):
        st = "ok"
        for tt, s in self.health_log[cam]:
            if tt <= t:
                st = s
        return st == "ok"

    def add(self, c: Crossing):
        for p in self.pending:
            if p.camera != c.camera and p.direction == c.direction and abs(p.time_s - c.time_s) <= self.window:
                self.pending.remove(p)
                return [self._merge(p, c)]
        self.pending.append(c)
        return []

    def flush(self, now_s, force=False):
        out = []
        for p in list(self.pending):
            if force or now_s - p.time_s > self.window:
                self.pending.remove(p)
                out.append(self._single(p))
        return out

    @staticmethod
    def _src(c):
        return {"camera": c.camera, "frame": c.frame, "video_time_s": round(c.time_s, 2),
                "bags_seen": c.bags, "camera_confidence": c.confidence}

    def _merge(self, a, b):
        reasons = []
        if a.bags == b.bags:
            bags = a.bags
            conf = 1 - (1 - a.confidence) * (1 - b.confidence)
            conf = min(0.99, conf)
            reasons.append("both cameras agree")
        else:
            best = a if a.confidence >= b.confidence else b
            bags = best.bags
            conf = min(0.7, best.confidence)
            reasons.append(f"cameras disagree on number of bags ({a.camera}: {a.bags}, {b.camera}: {b.bags}); used {best.camera}")
        conf = round(conf, 2)
        if conf < self.review_below or a.bags != b.bags:
            reasons += [f"{x.camera}: {r}" for x in (a, b) for r in x.reasons]
        return ZoneEvent(a.direction, bags, min(a.time_s, b.time_s), conf, conf < self.review_below, reasons,
                         [self._src(a), self._src(b)])

    def _single(self, c):
        others = [o for o in self.cams if o != c.camera]
        other_down = [o for o in others if not self._was_healthy(o, c.time_s)]
        if other_down:
            conf = c.confidence * 0.9
            reasons = [f"only {c.camera} could see it ({', '.join(other_down)} had no picture)"]
        else:
            conf = c.confidence * 0.72
            reasons = [f"seen by {c.camera} only; the other camera did not see it (blocked view?)"]
        reasons += [f"{c.camera}: {r}" for r in c.reasons]
        conf = round(conf, 2)
        return ZoneEvent(c.direction, c.bags, c.time_s, conf, conf < self.review_below, reasons, [self._src(c)])
