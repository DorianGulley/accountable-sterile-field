"""Heuristic single-view floor calibration without room access ("people as rulers").

Gold-free. Per session, fits the pinhole relation  box_height_px = a * (foot_y - y0)
on all supplied tracked person boxes in that session (central image band, binned
medians, truncated boxes dropped). y0 is the horizon row and a = H_person / H_camera.
Focal length comes from the vertical vanishing point of upright torso axes
(ViTPose shoulder-hip lines), f^2 = (cy - y0) * (yv - cy), or from an explicit value.

Then pixel -> metres on any horizontal plane (floor: 0 m; tabletop: TABLE_M) by
intersecting the camera ray with that plane. Lens distortion is ignored.
These are assumptions, not a measured calibration; sweep them for sensitivity.
"""
import collections
import json
import math
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit/data/inputs_full_min0.4.pkl'
W, H = 3840, 2160
CX, CY = W / 2, H / 2
PERSON_M = 1.70
TABLE_M = 0.90


def fit_sessions(sessions, windows=None):
    windows = windows or pickle.load(open(PKL, 'rb'))
    boxes = collections.defaultdict(list)
    for q in windows.values():
        if q['session'] in sessions:
            b = q['boxes']
            b = b[b.src == 'skel']
            boxes[q['session']].extend(zip(b.x1, b.y1, b.x2, b.y2))
    out = {}
    for s in sessions:
        a = np.array(boxes[s])
        a = a[(a[:, 3] < H - 40) & (a[:, 1] > 20)]
        h, yf, xc = a[:, 3] - a[:, 1], a[:, 3], (a[:, 0] + a[:, 2]) / 2
        rows = []
        for lo in range(900, H - 40, 100):
            m = (yf >= lo) & (yf < lo + 100) & (xc > 1000) & (xc < W - 1000)
            if m.sum() > 50:
                rows.append((lo + 50, float(np.median(h[m]))))
        r = np.array(rows)
        slope, icpt = np.polyfit(r[:, 0], r[:, 1], 1)
        out[s] = dict(a=float(slope), y0=float(-icpt / slope), bins=len(rows), boxes=int(len(a)))
    return out


def vertical_vp(keypoint_rows):
    """Robust vertical vanishing row from upright torso axes (shoulder-mid minus hip-mid)."""
    pts = []
    for r in keypoint_rows:
        k, s = np.array(r['keypoints']), np.array(r['scores'])
        if min(s[[5, 6, 11, 12]]) < .5:
            continue
        sh, hp = (k[5] + k[6]) / 2, (k[11] + k[12]) / 2
        v = sh - hp
        if v[1] < -50:
            pts.append((hp[0], hp[1], v[0] / -v[1]))
    a = np.array(pts)
    grid = np.arange(2500, 40000, 100)
    err = [np.median(np.abs(a[:, 2] - (a[:, 0] - CX) / (g - a[:, 1]))) for g in grid]
    return float(grid[int(np.argmin(err))]), len(a)


class Camera:
    def __init__(self, a, y0, f, person_m=PERSON_M):
        self.f, self.y0 = f, y0
        self.theta = math.atan2(CY - y0, f)
        self.hc = person_m / a

    def to_plane(self, u, v, plane_m=0.0):
        x, y = (u - CX) / self.f, (v - CY) / self.f
        c, s = math.cos(self.theta), math.sin(self.theta)
        dy, dz = -y * c - s, -y * s + c
        if dy >= -1e-6:
            return None  # at/above horizon for this plane
        t = (plane_m - self.hc) / dy
        return (t * x, t * dz)


def point_polygon_distance(p, poly):
    """Distance from p to a convex quadrilateral (0 inside)."""
    def seg(p, a, b):
        ab = (b[0] - a[0], b[1] - a[1])
        L = ab[0] ** 2 + ab[1] ** 2
        t = 0 if L == 0 else max(0, min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / L))
        return math.dist(p, (a[0] + t * ab[0], a[1] + t * ab[1]))
    inside, n = True, len(poly)
    sign = None
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        cr = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if sign is None:
            sign = cr >= 0
        elif (cr >= 0) != sign:
            inside = False
    return 0.0 if inside else min(seg(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def box_on_plane(cam, box, plane_m):
    corners = [(box[0], box[3]), (box[2], box[3]), (box[2], box[1]), (box[0], box[1])]
    pts = [cam.to_plane(u, v, plane_m) for u, v in corners]
    return None if any(p is None for p in pts) else pts


if __name__ == '__main__':
    import sys
    run = Path(sys.argv[1])
    kp = [json.loads(s) for s in (run / 'pose/keypoints.jsonl').read_text().splitlines()]
    yv, n = vertical_vp(kp)
    sessions = sorted({c['session'] for c in json.loads((run / 'tracks.json').read_text())['clips']})
    fits = fit_sessions(sessions)
    for s, v in fits.items():
        v['f_vp'] = math.sqrt(max(1.0, (CY - v['y0']) * (yv - CY)))
        cam = Camera(v['a'], v['y0'], v['f_vp'])
        v['camera_height_m'] = round(cam.hc, 2)
        v['tilt_deg'] = round(math.degrees(cam.theta), 1)
    print(json.dumps(dict(vertical_vp_row=yv, torso_axes=n, sessions=fits), indent=1))
