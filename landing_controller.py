import math
import numpy as np
import cv2

def detect_feature(frame_bgr, dark_features=True, min_area=0.01):
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    H, W = gray.shape
    if H < 5 or W < 5 or np.ptp(gray) < 15:
        return None
    gray = cv2.medianBlur(gray, 3)
    mode = cv2.THRESH_BINARY_INV if dark_features else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    cands = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area * H * W]
    if not cands:
        return None
    cands.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    i = cands[0]
    area = stats[i, cv2.CC_STAT_AREA]
    if len(cands) > 1 and stats[cands[1], cv2.CC_STAT_AREA] > 0.65 * area:
        return None
    x, y, w, h = stats[i, :4]
    cx, cy = centers[i]
    return dict(
        area_ratio=float(area / (H * W)),
        u=2.0 * cx / max(W - 1, 1) - 1.0,
        v=2.0 * cy / max(H - 1, 1) - 1.0,
        border=bool(x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2),
    )

class VisualServo:
    def __init__(self, fov_x=70, fov_y=55, Kxy=0.45, Kd=0.12):
        self.Kxy = Kxy
        self.Kd = Kd
        self.scale = np.tan(np.radians([fov_x, fov_y]) / 2.0)
        self.vmax = 1.0
        self.reset()

    def reset(self):
        self.active = False
        self.lock_time = 0.0
        self.ramp = 0.0
        self.prev = None
        self.deriv = np.zeros(2)

    def step(self, feat, h, dt):
        if feat is None or not (0 < dt <= 0.25 and h > 0):
            self.reset()
            return 0.0, 0.0, 0.0
        A = feat["area_ratio"]
        u, v = feat["u"], feat["v"]
        if not (0.15 < A <= 1.0 and abs(u) <= 1 and abs(v) <= 1 and not feat["border"]):
            self.reset()
            return 0.0, 0.0, 0.0
        if not self.active:
            self.lock_time = self.lock_time + dt if A >= 0.17 else 0.0
            if self.lock_time < 0.15:
                return 0.0, 0.0, 0.0
            self.active = True
        e = h * self.scale * np.array([u, v])
        if self.prev is None:
            self.prev = e.copy()
        raw_d = (e - self.prev) / max(dt, 1e-6)
        alpha = 1.0 - math.exp(-dt / 0.15)
        self.deriv += alpha * (raw_d - self.deriv)
        self.prev = e.copy()
        self.ramp = min(1.0, self.ramp + dt / 0.25)
        p = np.where(np.abs([u, v]) < 0.02, 0.0, e)
        vel = self.ramp * (self.Kxy * p + self.Kd * self.deriv)
        spd = np.linalg.norm(vel)
        if spd > self.vmax:
            vel *= self.vmax / spd
        return float(vel[0]), float(vel[1]), 0.0

def h_burn(vz, Tmax_over_m, g, margin=5.0):
    a_net = Tmax_over_m - g
    return float("inf") if a_net <= 0 else vz * vz / (2 * a_net) + margin

def throttle_cmd(h, vz, g, Tmax_over_m, k=0.8):
    vz_des = -k * math.sqrt(2 * g * max(h, 0.1))
    return float(np.clip(0.5 + 0.3 * (vz - vz_des), 0.0, 1.0))

_servo = VisualServo()

def landing_step(h, vz, g, Tmax_over_m, frame_bgr, dt):
    """
    Returns throttle (0-1), vx, vy, mode ("physics"|"visual")
    h: radar altitude (m)
    vz: vertical speed, positive down (m/s)
    g: local gravity (m/s²)
    Tmax_over_m: max thrust acceleration (m/s²)
    frame_bgr: downward camera BGR image
    dt: timestep (s)
    """
    feat = detect_feature(frame_bgr)
    vx, vy, _ = _servo.step(feat, h, dt)
    thr = throttle_cmd(h, vz, g, Tmax_over_m)
    if not _servo.active and h > h_burn(vz, Tmax_over_m, g):
        thr = 0.0
    mode = "visual" if _servo.active else "physics"
    return thr, vx, vy, mode

def reset():
    _servo.reset()
