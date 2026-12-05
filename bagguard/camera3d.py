"""Tiny pinhole camera used ONLY by the simulator (to draw the storehouse)
and by the install step that turns the doorway into a line on each camera image
(like an installer drawing a counting line on a real CCTV picture)."""
import numpy as np


class PinholeCamera:
    def __init__(self, cam_id, position, look_at, width=640, height=360, focal=430.0):
        self.cam_id = cam_id
        self.pos = np.array(position, dtype=float)
        self.w, self.h, self.f = width, height, focal
        fwd = np.array(look_at, dtype=float) - self.pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        self.R = np.stack([right, down, fwd])  # world -> camera rows

    def to_cam(self, pts):
        return (np.asarray(pts, dtype=float) - self.pos) @ self.R.T

    def project_cam(self, pc):
        z = pc[..., 2]
        u = self.f * pc[..., 0] / z + self.w / 2
        v = self.f * pc[..., 1] / z + self.h / 2
        return np.stack([u, v], axis=-1)

    def project(self, pts):
        return self.project_cam(self.to_cam(pts))

    def project_polygon(self, poly_world, near=0.15):
        """Project a 3D polygon, clipping it against the near plane."""
        pc = self.to_cam(poly_world)
        out = []
        n = len(pc)
        for i in range(n):
            a, b = pc[i], pc[(i + 1) % n]
            ina, inb = a[2] >= near, b[2] >= near
            if ina:
                out.append(a)
            if ina != inb:
                t = (near - a[2]) / (b[2] - a[2])
                out.append(a + t * (b - a))
        if len(out) < 3:
            return None, None
        out = np.array(out)
        return self.project_cam(out), float(np.mean(out[:, 2]))
