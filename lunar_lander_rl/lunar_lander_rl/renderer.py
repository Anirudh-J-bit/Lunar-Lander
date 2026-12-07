"""Cinematic, render-only visualisation for Gymnasium's LunarLander-v3.

This module only *reads* the Box2D state of the environment (lander, legs,
terrain, landing pad).  It never changes physics, rewards, observations or
actions, so a trained agent behaves exactly as it does with the stock renderer.

What you get compared with the built-in renderer:
  * starfield, Earth in the sky, sun glare, distant mountain ranges
  * lit regolith terrain with craters, rocks and a hazard-striped landing pad
    with beacon / runway lights
  * an Apollo-style lander (gold foil descent stage, windows, antennas,
    engine bell, articulated legs with foot pads) with a long cast shadow
  * volumetric-looking engine plume with glow, RCS jets, regolith dust that
    flies in ballistic arcs, touchdown dust and camera shake
  * a camera that smoothly zooms in during the final approach
  * crash explosion with debris, and a mission-style telemetry HUD
  * optional MP4 recording

Rendering uses numpy + OpenCV (already installed with stable-baselines3[extra])
and pygame (installed with gymnasium[box2d]) only for the window.
"""

import math

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Constants (match Gymnasium's LunarLander world: 600x400 px at SCALE 30)
# --------------------------------------------------------------------------
WORLD_W = 600.0 / 30.0
WORLD_H = 400.0 / 30.0
PHYS_FPS = 50.0
DT = 1.0 / PHYS_FPS
UNIT_M = 4.0              # HUD only: 1 world unit is shown as 4 m
ZOOM_MAX = 1.6
SUN_ELEV = math.radians(38.0)
SUN_TOWARD = np.array([-math.cos(SUN_ELEV), math.sin(SUN_ELEV)])  # sun is to the left

DEFAULT_HULL = (17.0 / 30.0, -10.0 / 30.0, 17.0 / 30.0)  # half-width, y_min, y_max
DEFAULT_LEG_END = ((0.0, -8.0 / 30.0), (0.0, 8.0 / 30.0))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fbm(h, w, rng, octaves=5, base=3, gain=0.55):
    """Fractal value noise in [0, 1], shape (h, w)."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * (2 ** o)
        gw = n + 2
        gh = max(2, int(round(n * h / max(w, 1))) + 2)
        small = rng.random((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= gain
    out /= tot
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / (hi - lo + 1e-6)


def _noise1d(n, rng, octaves=5, base=4, gain=0.55):
    out = np.zeros(n, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        k = base * (2 ** o)
        ctrl = rng.random(k + 2).astype(np.float32)
        out += amp * np.interp(np.linspace(0, k, n), np.arange(k + 2), ctrl)
        tot += amp
        amp *= gain
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def _fire_lut():
    keys = [
        (0.00, (255, 255, 255)),
        (0.14, (255, 236, 196)),   # pale blue-white core
        (0.34, (130, 205, 255)),   # yellow-orange
        (0.60, (40, 120, 245)),    # orange
        (0.85, (12, 45, 165)),     # deep red
        (1.00, (0, 0, 0)),
    ]
    xs = np.array([k[0] for k in keys])
    lut = np.zeros((256, 3), np.float32)
    for c in range(3):
        lut[:, c] = np.interp(np.linspace(0, 1, 256), xs, [k[1][c] for k in keys])
    return lut


FIRE_LUT = _fire_lut()


class _Pool:
    """Fixed-size ring buffer of simple particles (numpy based)."""

    NAMES = ("x", "y", "vx", "vy", "life", "s0", "s1", "tmax", "rot", "vrot")

    def __init__(self, cap):
        self.cap = cap
        self.ptr = 0
        for n in self.NAMES:
            setattr(self, n, np.zeros(cap, np.float32))
        self.age = np.ones(cap, np.float32)
        self.life[:] = 0.0

    def clear(self):
        self.age[:] = 1.0
        self.life[:] = 0.0

    def add(self, x, y, vx, vy, life, s0, s1, tmax=1.0, rot=0.0, vrot=0.0):
        vals = [np.atleast_1d(np.asarray(v, np.float32)) for v in
                (x, y, vx, vy, life, s0, s1, tmax, rot, vrot)]
        k = max(v.size for v in vals)
        idx = (self.ptr + np.arange(k)) % self.cap
        for n, v in zip(self.NAMES, vals):
            getattr(self, n)[idx] = np.broadcast_to(v, (k,))
        self.age[idx] = 0.0
        self.ptr = (self.ptr + k) % self.cap

    def alive(self):
        return np.nonzero(self.age < self.life)[0]

    def step(self, dt, gravity=0.0, ground=None, bounce=0.0, friction=1.0, spread=False):
        idx = self.alive()
        if idx.size == 0:
            return
        self.age[idx] += dt
        self.vy[idx] += gravity * dt
        self.x[idx] += self.vx[idx] * dt
        self.y[idx] += self.vy[idx] * dt
        self.rot[idx] += self.vrot[idx] * dt
        if ground is not None:
            gy = ground(self.x[idx])
            hit = self.y[idx] < gy
            if hit.any():
                h = idx[hit]
                self.y[h] = gy[hit]
                if spread:  # hot gas hits the surface and fans out sideways
                    side = np.where(self.vx[h] >= 0, 1.0, -1.0)
                    self.vx[h] += side * np.abs(self.vy[h]) * 0.9
                    self.vy[h] = np.abs(self.vy[h]) * 0.08
                else:
                    self.vy[h] = np.where(np.abs(self.vy[h]) > 1.2, -self.vy[h] * bounce, 0.0)
                    self.vx[h] *= friction
                    self.vrot[h] *= 0.5


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class LunarRenderer:
    def __init__(self, width=1000, fps=50, show=True, video_path=None, seed=11):
        self.W = int(width)
        self.H = int(round(width * WORLD_H / WORLD_W))
        self.S0 = self.W / WORLD_W
        self.BS = self.S0 * ZOOM_MAX
        self.sc = self.W / 1000.0
        self.fps = fps
        self.show = show
        self.seed = seed
        self.margin = int(0.06 * self.W)

        self.u = None
        self.hull = DEFAULT_HULL
        self.leg_ends = [DEFAULT_LEG_END, DEFAULT_LEG_END]
        self.tx = np.array([0.0, WORLD_W])
        self.ty = np.array([WORLD_H / 4.0, WORLD_H / 4.0])
        self.pad = (8.0, 12.0, WORLD_H / 4.0)

        self.fire_pool = _Pool(700)
        self.dust_pool = _Pool(500)
        self.debris_pool = _Pool(120)

        self.fire = np.zeros((self.H // 2, self.W // 2, 3), np.uint8)
        self.dcol = np.zeros((self.H // 2, self.W // 2, 3), np.uint8)
        self.dalpha = np.zeros((self.H // 2, self.W // 2), np.uint8)

        self._pg = None
        self._screen = None
        self._clock = None
        self._writer = None
        self._paused = False
        self.last_frame = None

        self._build_sky()
        self._build_vignette()
        self._build_sprites()
        if self.show:
            self._open_window()
        if video_path:
            self._open_writer(video_path)

    # ------------------------------------------------------------------ io
    def _open_window(self):
        try:
            import pygame
            pygame.init()
            try:
                self._screen = pygame.display.set_mode(
                    (self.W, self.H), pygame.SCALED | pygame.RESIZABLE)
            except pygame.error:
                self._screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("Lunar Lander - PPO agent  (SPACE pause, ESC quit)")
            self._clock = pygame.time.Clock()
            self._pg = pygame
        except Exception as exc:  # no display / pygame missing
            print(f"[renderer] Could not open a window ({exc}). Continuing without one.")
            self.show = False

    def _open_writer(self, path):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, float(self.fps or PHYS_FPS), (self.W, self.H))
        if not self._writer.isOpened():
            print(f"[renderer] Could not open video file {path}")
            self._writer = None

    def close(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._pg is not None:
            self._pg.quit()
            self._pg = None

    def _present(self, frame):
        self.last_frame = frame
        if self._writer is not None:
            self._writer.write(frame)
        if not self.show or self._pg is None:
            return True
        pg = self._pg
        while True:
            for e in pg.event.get():
                if e.type == pg.QUIT:
                    return False
                if e.type == pg.KEYDOWN:
                    if e.key in (pg.K_ESCAPE, pg.K_q):
                        return False
                    if e.key == pg.K_SPACE:
                        self._paused = not self._paused
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            surf = pg.image.frombuffer(rgb.tobytes(), (self.W, self.H), "RGB")
            self._screen.blit(surf, (0, 0))
            pg.display.flip()
            if self._clock is not None:
                self._clock.tick(self.fps if self.fps > 0 else 0)
            if not self._paused:
                return True

    # --------------------------------------------------------- coordinates
    def _ground(self, x):
        return np.interp(x, self.tx, self.ty)

    def _l2w(self, lx, ly):
        return (self.lx + self.lc * lx - self.ls * ly,
                self.ly + self.ls * lx + self.lc * ly)

    def _w2s(self, x, y):
        return ((x - self.cam_x) * self.S + self.W / 2.0,
                self.H / 2.0 - (y - self.cam_y) * self.S)

    @staticmethod
    def _p(x, y, sh=4):
        return (int(round(x * (1 << sh))), int(round(y * (1 << sh))))

    # ------------------------------------------------------------ static sky
    def _build_sky(self):
        W, H, m = self.W, self.H, self.margin
        h, w = H + 2 * m, W + 2 * m
        rng = np.random.default_rng(self.seed)

        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        top = np.array([6, 3, 2], np.float32)
        bot = np.array([18, 13, 11], np.float32)
        sky = np.repeat(top * (1 - t) + bot * t, w, axis=1)

        # stars
        n = int(0.0017 * w * h)
        xs, ys = rng.random(n) * w, rng.random(n) * h
        br = 55 + 200 * rng.random(n) ** 5
        sky8 = np.clip(sky, 0, 255).astype(np.uint8)
        star_layer = np.zeros_like(sky8)
        for x, y, b in zip(xs, ys, br):
            tint = rng.random()
            col = (int(b * (0.80 + 0.2 * tint)), int(b * 0.92), int(b * (1.0 - 0.18 * tint)))
            r = 0.55 + 0.9 * float(b > 175) + 0.5 * float(b > 235)
            cv2.circle(star_layer, (int(x * 16), int(y * 16)), int(r * 16), col, -1, cv2.LINE_AA, 4)
        glow = cv2.GaussianBlur(star_layer, (0, 0), 2.2)
        sky8 = cv2.add(cv2.add(sky8, star_layer), cv2.convertScaleAbs(glow, alpha=1.6))

        # distant mountain ranges
        sky8 = self._add_far_mountains(sky8, rng)

        # Earth
        sky8 = self._add_earth(sky8, rng, cx=int(0.80 * W + m), cy=int(0.19 * H + m),
                               radius=int(0.062 * W))

        # sun glare (sun is off-screen to the upper left)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - (m - 0.04 * W)) ** 2 + (yy - (m + 0.12 * H)) ** 2) / (0.85 * W)
        g = (0.30 * np.exp(-(d * 2.6) ** 2) + 0.10 * np.exp(-d * 2.2))[..., None]
        sky8 = np.clip(sky8.astype(np.float32) + g * np.array([205, 232, 255], np.float32),
                       0, 255).astype(np.uint8)
        self.sky = np.ascontiguousarray(sky8)

    def _add_far_mountains(self, img, rng):
        h, w = img.shape[:2]
        m = self.margin
        rows = np.arange(h, dtype=np.float32)[:, None]
        tex = _fbm(h, w, rng, 6, 6)
        for layer, (base_y, amp, col_hi) in enumerate([
                (0.585, 0.060, (112, 114, 118)),
                (0.640, 0.040, (92, 95, 99))]):
            prof = _noise1d(w, rng, octaves=5, base=2 + 2 * layer, gain=0.42)
            ridge = (base_y - amp * prof) * h + m * 0.2
            slope = cv2.GaussianBlur(np.gradient(ridge).astype(np.float32).reshape(1, -1), (0, 0), 18).reshape(-1)
            lit = np.clip(0.88 + 4.0 * slope, 0.55, 1.12)[None, :]
            depth = np.clip((rows - ridge[None, :]) / (0.30 * h), 0, 1)
            shade = (lit * (1 - 0.38 * depth) * (0.90 + 0.22 * (tex - 0.5)))[..., None]
            col = np.array(col_hi, np.float32)[None, None, :] * shade
            alpha = np.clip(rows - ridge[None, :] + 0.5, 0, 1)[..., None]
            img = (img.astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)
        return img

    def _add_earth(self, img, rng, cx, cy, radius):
        R = radius
        n = 2 * R + 6
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        xn, yn = (xx - n / 2) / R, (yy - n / 2) / R
        r2 = xn ** 2 + yn ** 2
        z = np.sqrt(np.clip(1 - r2, 0, 1))
        L = np.array([-0.72, -0.35, 0.60], np.float32)
        L /= np.linalg.norm(L)
        diff = np.clip(xn * L[0] + yn * L[1] + z * L[2], 0, 1)

        k = 1.0 / (0.55 + 0.45 * z)
        tex_h = tex_w = 256
        land_n = _fbm(tex_h, tex_w, rng, 6, 3)
        cloud_n = _fbm(tex_h, tex_w, rng, 6, 4)
        u = np.clip(((xn * k) * 0.5 + 0.5) * (tex_w - 1), 0, tex_w - 1).astype(np.int32)
        v = np.clip(((yn * k) * 0.5 + 0.5) * (tex_h - 1), 0, tex_h - 1).astype(np.int32)
        land = land_n[v, u]
        clouds = cloud_n[v, u]

        ocean = np.array([150, 82, 28], np.float32)
        green = np.array([70, 125, 85], np.float32)
        sand = np.array([95, 150, 180], np.float32)
        is_land = _smoothstep(0.50, 0.54, land)[..., None]
        landc = green * (1 - _smoothstep(0.55, 0.72, land)[..., None]) + sand * _smoothstep(0.55, 0.72, land)[..., None]
        col = ocean * (1 - is_land) + landc * is_land
        cl = (_smoothstep(0.52, 0.70, clouds) * 0.85)[..., None]
        col = col * (1 - cl) + np.array([245, 245, 245], np.float32) * cl
        lit = (0.04 + 0.96 * diff ** 0.85)[..., None]
        col = col * lit
        rim = ((1 - z) ** 2.5 * (0.15 + diff))[..., None] * np.array([255, 175, 95], np.float32) * 0.9
        col = col + rim

        edge = np.clip((1 - np.sqrt(r2)) * R + 0.5, 0, 1)[..., None]
        halo_d = np.sqrt(r2)
        halo = (np.exp(-((halo_d - 1.0) * 9) ** 2) * 0.35 * (halo_d > 0.99))[..., None]
        halo_c = halo * np.array([255, 190, 120], np.float32) * (0.25 + diff.mean())

        x0, y0 = cx - n // 2, cy - n // 2
        roi = img[y0:y0 + n, x0:x0 + n].astype(np.float32)
        out = roi * (1 - edge) + col * edge + halo_c
        img[y0:y0 + n, x0:x0 + n] = np.clip(out, 0, 255).astype(np.uint8)
        return img

    def _build_vignette(self):
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        r2 = ((xx / self.W - 0.5) ** 2 + ((yy / self.H - 0.5) * 1.1) ** 2) * 2.0
        v = np.clip(1.0 - 0.55 * r2 ** 1.4, 0.35, 1.0)
        v8 = (v * 255).astype(np.uint8)
        self.vig = np.ascontiguousarray(cv2.merge([v8, v8, v8]))

    # --------------------------------------------------------- lander sprite
    def _build_sprites(self):
        hw, ymin, ymax = self.hull
        hh = ymax - ymin
        SS = 4
        s0 = self.BS
        cw = SS * int(round(2.0 * s0))
        ch = SS * int(round(1.6 * s0))
        s = cw / 2.0
        rgb = np.zeros((ch, cw, 3), np.uint8)
        al = np.zeros((ch, cw), np.uint8)
        noise = _fbm(ch, cw, np.random.default_rng(5), 5, 10)

        def P(x, y):
            return (int(round((x + 1.0) * s)), int(round((0.9 - y) * s)))

        def PUV(u, v):
            return P(u * hw, ymin + v * hh)

        def th(px):
            return max(1, int(round(px * SS)))

        def fill(pts, light, dark, axis=0, tex=0.0):
            pts = np.array(pts, np.int32)
            mask = np.zeros((ch, cw), np.uint8)
            cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
            x, y, w, h = cv2.boundingRect(pts)
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(cw, x + w + 2), min(ch, y + h + 2)
            m = mask[y0:y1, x0:x1].astype(np.float32)[..., None] / 255.0
            hh_, ww_ = m.shape[:2]
            if axis == 0:
                g = np.linspace(0, 1, ww_, dtype=np.float32)[None, :, None]
            else:
                g = np.linspace(0, 1, hh_, dtype=np.float32)[:, None, None]
            light = np.asarray(light, np.float32)
            dark = np.asarray(dark, np.float32)
            col = light[None, None, :] * (1 - g) + dark[None, None, :] * g
            if tex > 0:
                col = col * (1 + tex * (noise[y0:y1, x0:x1, None] - 0.5) * 2)
            roi = rgb[y0:y1, x0:x1].astype(np.float32)
            rgb[y0:y1, x0:x1] = np.clip(roi * (1 - m) + col * m, 0, 255).astype(np.uint8)
            al[y0:y1, x0:x1] = np.maximum(al[y0:y1, x0:x1], mask[y0:y1, x0:x1])

        def seg(p, q, col, px):
            cv2.line(rgb, p, q, col, th(px), cv2.LINE_AA)
            cv2.line(al, p, q, 255, th(px), cv2.LINE_AA)

        def outline(pts, col, px):
            pts = np.array(pts, np.int32)
            cv2.polylines(rgb, [pts], True, col, th(px), cv2.LINE_AA)
            cv2.polylines(al, [pts], True, 255, th(px), cv2.LINE_AA)

        def disc(c, r, col):
            cv2.circle(rgb, c, int(r * s), col, -1, cv2.LINE_AA)
            cv2.circle(al, c, int(r * s), 255, -1, cv2.LINE_AA)

        # -- engine bell
        bell = [P(-0.15, ymin + 0.03), P(0.15, ymin + 0.03), P(0.25, ymin - 0.17), P(-0.25, ymin - 0.17)]
        fill(bell, (70, 118, 168), (22, 36, 54), 0, 0.10)
        outline(bell, (14, 18, 24), 1.1)
        cv2.ellipse(rgb, P(0, ymin - 0.17), (int(0.25 * s), int(0.03 * s)), 0, 0, 360, (6, 6, 9), -1, cv2.LINE_AA)
        seg(P(-0.10, ymin + 0.0), P(-0.17, ymin - 0.15), (120, 170, 215), 1.2)

        # -- descent stage (gold foil)
        desc = [PUV(-1, 0.10), PUV(-0.90, 0.0), PUV(0.90, 0.0), PUV(1, 0.10),
                PUV(1, 0.40), PUV(0.92, 0.48), PUV(-0.92, 0.48), PUV(-1, 0.40)]
        fill(desc, (92, 186, 238), (26, 82, 146), 0, 0.22)
        # thermal blanket panels (darker, crinkled)
        for (a, b) in [(-0.98, -0.52), (-0.46, -0.06), (0.0, 0.40), (0.46, 0.98)]:
            fill([PUV(a, 0.04), PUV(b, 0.04), PUV(b, 0.44), PUV(a, 0.44)],
                 (84, 168, 222), (30, 90, 150), 0, 0.28)
        # re-clip panel overspill to the stage silhouette by redrawing chamfers
        for u_ in (-0.52, -0.06, 0.40):
            seg(PUV(u_ - 0.01, 0.02), PUV(u_ - 0.01, 0.46), (18, 52, 92), 1.1)
        seg(PUV(-0.9, 0.455), PUV(0.9, 0.455), (170, 232, 255), 1.0)
        seg(PUV(-0.9, 0.025), PUV(0.9, 0.025), (14, 40, 74), 1.3)
        for (a, b, c_, d_) in [(-0.85, 0.35, -0.72, 0.16), (-0.30, 0.38, -0.20, 0.20),
                               (0.20, 0.36, 0.30, 0.18), (0.62, 0.34, 0.74, 0.14)]:
            seg(PUV(a, b), PUV(c_, d_), (150, 222, 252), 1.3)
        outline(desc, (12, 28, 48), 1.4)

        # -- ascent stage
        asc = [PUV(-0.80, 0.48), PUV(0.80, 0.48), PUV(0.72, 0.78), PUV(0.46, 1.0),
               PUV(-0.46, 1.0), PUV(-0.72, 0.78)]
        fill(asc, (214, 210, 208), (118, 112, 108), 0, 0.07)
        seg(PUV(-0.78, 0.60), PUV(0.78, 0.60), (96, 92, 90), 1.0)
        seg(PUV(-0.70, 0.485), PUV(0.70, 0.485), (80, 78, 78), 2.0)
        # windows
        for sgn in (-1, 1):
            tri = [PUV(sgn * 0.12, 0.90), PUV(sgn * 0.52, 0.90), PUV(sgn * 0.42, 0.64)]
            fill(tri, (70, 56, 34), (22, 16, 10), 1, 0.0)
            outline(tri, (30, 30, 34), 1.4)
            seg(PUV(sgn * 0.20, 0.87), PUV(sgn * 0.30, 0.74), (150, 128, 96), 1.2)
        # hatch + panel details
        hatch = [PUV(-0.07, 0.74), PUV(0.07, 0.74), PUV(0.07, 0.54), PUV(-0.07, 0.54)]
        outline(hatch, (92, 88, 86), 1.0)
        for ux in (-0.62, 0.62):
            disc(PUV(ux, 0.54), 0.012, (70, 70, 74))
        outline(asc, (24, 24, 28), 1.4)
        seg(PUV(-0.44, 0.995), PUV(0.44, 0.995), (245, 244, 244), 1.2)

        # -- RCS quad clusters
        for sgn in (-1, 1):
            blk = [PUV(sgn * 0.80, 0.56), PUV(sgn * 0.95, 0.60), PUV(sgn * 0.95, 0.84), PUV(sgn * 0.80, 0.86)]
            fill(blk, (86, 84, 88), (36, 36, 40), 0, 0.0)
            outline(blk, (16, 16, 18), 1.1)
            nozz = [PUV(sgn * 0.95, 0.66), PUV(sgn * 1.07, 0.62), PUV(sgn * 1.07, 0.82), PUV(sgn * 0.95, 0.78)]
            fill(nozz, (60, 60, 66), (18, 18, 20), 0, 0.0)
            outline(nozz, (10, 10, 12), 1.0)

        # -- antennas
        seg(P(-0.12, ymax - 0.005), P(-0.15, ymax + 0.10), (170, 170, 175), 1.6)
        cv2.ellipse(rgb, P(-0.15, ymax + 0.11), (int(0.11 * s), int(0.035 * s)), -22, 0, 360, (200, 198, 196), -1, cv2.LINE_AA)
        cv2.ellipse(al, P(-0.15, ymax + 0.11), (int(0.11 * s), int(0.035 * s)), -22, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(rgb, P(-0.15, ymax + 0.11), (int(0.11 * s), int(0.035 * s)), -22, 0, 360, (60, 60, 64), th(1.0), cv2.LINE_AA)
        seg(P(0.28, ymax - 0.01), P(0.38, ymax + 0.24), (190, 190, 195), 1.3)
        disc(P(0.38, ymax + 0.25), 0.02, (230, 230, 235))
        seg(P(0.20, ymax - 0.01), P(0.14, ymax + 0.16), (170, 170, 175), 1.0)

        # -- soft contact shading between the two stages
        for i in range(10):
            a_ = 0.10 * (1 - i / 10.0)
            y_ = PUV(0, 0.48)[1] + i * SS
            band = rgb[y_:y_ + SS, :].astype(np.float32)
            msk = (al[y_:y_ + SS, :] > 0)[..., None]
            rgb[y_:y_ + SS, :] = np.where(msk, band * (1 - a_), band).astype(np.uint8)

        # premultiply + downsample to final resolution
        pm = rgb.astype(np.float32) * (al.astype(np.float32)[..., None] / 255.0)
        fw, fh = cw // SS, ch // SS
        self.spr_rgb = np.clip(cv2.resize(pm, (fw, fh), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
        self.spr_a = cv2.resize(al, (fw, fh), interpolation=cv2.INTER_AREA)
        self.spr_s = fw / 2.0
        # scorched wreck variant
        wr = pm * np.array([0.34, 0.36, 0.40], np.float32)
        wr += (al.astype(np.float32)[..., None] / 255.0) * (noise[..., None] * 16)
        self.wreck_rgb = np.clip(cv2.resize(wr, (fw, fh), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)

    # ------------------------------------------------------------- episode
    def begin_episode(self, env, episode=1, episodes=1):
        self.u = env.unwrapped
        self.episode, self.episodes = episode, episodes
        self._read_geometry()
        self._build_near()
        self.fire_pool.clear()
        self.dust_pool.clear()
        self.debris_pool.clear()
        self.zoom = 1.0
        self.cam_x, self.cam_y = WORLD_W / 2.0, WORLD_H / 2.0
        self.S = self.S0
        self.shake = 0.0
        self.flash = 0.0
        self.step_no = 0
        self.outcome = None
        self.outcome_age = 0
        self.exploded = False
        self.ember_frames = 0
        self.main_lvl = 0.0
        self.rcs_lvl = {-1: 0.0, 1: 0.0}
        self.prev_contact = [False, False]
        self.prev_vy = 0.0
        self.final_reward = 0.0
        self.rng = np.random.default_rng(self.seed + episode)
        self._read_state()

    def _read_geometry(self):
        u = self.u
        # hull bounding box
        try:
            v = np.array(u.lander.fixtures[0].shape.vertices, np.float32)
            self.hull = (float(np.abs(v[:, 0]).max()), float(v[:, 1].min()), float(v[:, 1].max()))
        except Exception:
            self.hull = DEFAULT_HULL
        # leg ends (local)
        ends = []
        for leg in getattr(u, "legs", []):
            try:
                v = np.array(leg.fixtures[0].shape.vertices, np.float32)
                ax = int(np.argmax(v.max(0) - v.min(0)))
                lo = v[v[:, ax] <= v[:, ax].min() + 1e-6].mean(0)
                hi = v[v[:, ax] >= v[:, ax].max() - 1e-6].mean(0)
                ends.append(((float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1]))))
            except Exception:
                ends.append(DEFAULT_LEG_END)
        while len(ends) < 2:
            ends.append(DEFAULT_LEG_END)
        self.leg_ends = ends[:2]
        # terrain
        try:
            polys = u.sky_polys
            xs = [float(p[0][0]) for p in polys] + [float(polys[-1][1][0])]
            ys = [float(p[0][1]) for p in polys] + [float(polys[-1][1][1])]
            order = np.argsort(xs)
            self.tx, self.ty = np.array(xs)[order], np.array(ys)[order]
        except Exception:
            hy = float(getattr(u, "helipad_y", WORLD_H / 4.0))
            self.tx, self.ty = np.array([0.0, WORLD_W]), np.array([hy, hy])
        try:
            self.pad = (float(u.helipad_x1), float(u.helipad_x2), float(u.helipad_y))
        except Exception:
            self.pad = (8.0, 12.0, float(np.interp(10.0, self.tx, self.ty)))

    # --------------------------------------------------------------- terrain
    def _build_near(self):
        BS = self.BS
        NW, NH = int(round(WORLD_W * BS)), int(round(WORLD_H * BS))
        rng = np.random.default_rng(int(abs(float(self.ty.sum())) * 1000) % (2 ** 31) + 17)
        xs = (np.arange(NW, dtype=np.float32) + 0.5) / BS
        gy = np.interp(xs, self.tx, self.ty).astype(np.float32)
        top = (WORLD_H - gy) * BS
        rows = np.arange(NH, dtype=np.float32)[:, None]
        depth = rows - top[None, :]

        slope_w = np.gradient(gy, xs)
        slope_px = np.gradient(top)
        ndl = (slope_w * math.cos(SUN_ELEV) + math.sin(SUN_ELEV)) / np.sqrt(1 + slope_w ** 2)
        ndl = cv2.GaussianBlur(ndl.reshape(1, -1), (0, 0), sigmaX=5).reshape(-1)
        col_b = 0.42 + 0.68 * np.clip(ndl, 0, 1)

        mott = _fbm(NH, NW, rng, 6, 5)
        grain = rng.normal(0, 1, (NH, NW)).astype(np.float32)
        depth_u = np.maximum(depth, 0) / BS
        surfw = np.exp(-depth_u / 0.55)
        bright = 0.30 + (col_b[None, :] - 0.30) * surfw
        rim = 1 + 0.38 * np.exp(-np.maximum(depth, 0) / (0.035 * BS))
        tone = bright * (1 + 0.42 * (mott - 0.5)) * (1 + 0.07 * grain) * rim
        base = np.array([126, 134, 140], np.float32)
        img = base[None, None, :] * tone[..., None]

        # flattened craters seen obliquely on the ground plane
        pad_lo, pad_hi = self.pad[0] - 0.5, self.pad[1] + 0.5
        for _ in range(16):
            cx = rng.uniform(0.3, WORLD_W - 0.3)
            if pad_lo < cx < pad_hi:
                continue
            rx = rng.uniform(0.25, 0.85) * BS
            ry = rx * rng.uniform(0.16, 0.26)
            col = int(np.clip(cx * BS, 0, NW - 1))
            cy = top[col] + rng.uniform(0.35, 1.7) * BS
            x0, x1 = int(cx * BS - rx - 6), int(cx * BS + rx + 6)
            y0, y1 = int(cy - ry - 6), int(cy + ry + 6)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, NW), min(y1, NH)
            if x1 <= x0 or y1 <= y0:
                continue
            msk = np.zeros((y1 - y0, x1 - x0), np.float32)
            cv2.ellipse(msk, (int(cx * BS - x0), int(cy - y0)), (int(rx), max(1, int(ry))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            msk = cv2.GaussianBlur(msk, (0, 0), 1.6)
            inside = (depth[y0:y1, x0:x1] > 2)[..., None]
            lit = np.zeros_like(msk)
            cv2.ellipse(lit, (int(cx * BS - x0 + rx * 0.10), int(cy - y0 + ry * 0.35)),
                        (int(rx * 0.85), max(1, int(ry * 0.65))), 0, 20, 160, 1.0, max(2, int(ry * 0.5)), cv2.LINE_AA)
            lit = cv2.GaussianBlur(lit, (0, 0), 1.2)
            f = (1 - 0.22 * msk + 0.22 * lit)[..., None]
            img[y0:y1, x0:x1] = np.where(inside, img[y0:y1, x0:x1] * f, img[y0:y1, x0:x1])

        a = np.clip(depth / np.sqrt(1 + slope_px[None, :] ** 2) + 0.5, 0, 1)
        rgb8 = np.clip(img, 0, 255).astype(np.uint8)
        al8 = (a * 255).astype(np.uint8)

        def d_poly(pts, col, aa=True):
            pts = np.array(pts, np.int32)
            cv2.fillPoly(rgb8, [pts], col, cv2.LINE_AA)
            cv2.fillPoly(al8, [pts], 255, cv2.LINE_AA)

        def d_line(p, q, col, th=1):
            cv2.line(rgb8, p, q, col, th, cv2.LINE_AA)
            cv2.line(al8, p, q, 255, th, cv2.LINE_AA)

        def X(x):
            return x * BS

        def Y(y):
            return (WORLD_H - y) * BS

        # pebbles
        for _ in range(260):
            x = rng.uniform(0, WORLD_W)
            col = int(np.clip(x * BS, 0, NW - 1))
            yy = top[col] + rng.uniform(0.05, 2.4) * BS
            if yy >= NH - 2:
                continue
            r = rng.choice([1, 1, 1, 1, 2])
            k = rng.uniform(0.80, 1.18) * (0.55 + 0.45 * np.exp(-(yy - top[col]) / (1.2 * BS)))
            c = tuple(int(v * k) for v in (132, 140, 146))
            cv2.circle(rgb8, (int(x * BS), int(yy)), r, c, -1, cv2.LINE_AA)
            cv2.line(rgb8, (int(x * BS) + 1, int(yy) + r), (int(x * BS) + 2 + r, int(yy) + r),
                     tuple(int(v * 0.6) for v in c), 1, cv2.LINE_AA)

        # boulders on the surface (not on the pad)
        for _ in range(34):
            x = rng.uniform(0.2, WORLD_W - 0.2)
            if self.pad[0] - 0.35 < x < self.pad[1] + 0.35:
                continue
            size = rng.choice([0.035, 0.05, 0.07, 0.10, 0.14]) * BS
            col = int(np.clip(x * BS, 0, NW - 1))
            cy = top[col] + 0.15 * size
            n = 8
            angs = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = size * rng.uniform(0.7, 1.15, n)
            pts = np.stack([x * BS + rad * np.cos(angs) * 1.15, cy - rad * np.sin(angs) * 0.85], 1)
            k = rng.uniform(0.85, 1.15)
            # long cast shadow on the ground
            sh = np.array([[x * BS + size * 0.8, cy + 1], [x * BS + size * 3.0, cy + 2.5],
                           [x * BS + size * 3.0, cy + 6], [x * BS + size * 0.8, cy + 8]], np.int32)
            roi_sh = rgb8[int(cy):int(cy) + 10, int(x * BS):int(x * BS + size * 3) + 2]
            if roi_sh.size:
                roi_sh[:] = (roi_sh * 0.7).astype(np.uint8)
            d_poly(pts, tuple(int(v * 0.62 * k) for v in (136, 144, 150)))
            lit_idx = [i for i in range(n) if np.cos(angs[i]) < 0.1 and np.sin(angs[i]) > -0.2]
            if len(lit_idx) >= 3:
                d_poly(pts[lit_idx], tuple(int(v * 1.12 * k) for v in (136, 144, 150)))
            cv2.polylines(rgb8, [pts.astype(np.int32)], True, (28, 30, 32), 1, cv2.LINE_AA)

        # landing pad
        x1, x2, py = self.pad
        top_v = int(round(Y(py)))
        px1, px2 = int(round(X(x1))), int(round(X(x2)))
        slab_h = max(6, int(0.17 * BS))
        deck_h = max(3, int(0.045 * BS))
        vv, uu = np.mgrid[top_v:top_v + slab_h, px1:px2]
        stripe = (((uu + vv) // max(4, int(0.07 * BS))) % 2).astype(bool)
        slab = np.where(stripe[..., None], np.array([32, 196, 236], np.uint8), np.array([34, 34, 40], np.uint8))
        fall = np.linspace(1.0, 0.62, slab_h)[:, None, None]
        slab = (slab * fall).astype(np.uint8)
        rgb8[top_v:top_v + slab_h, px1:px2] = slab
        al8[top_v:top_v + slab_h, px1:px2] = 255
        rgb8[top_v + slab_h - 1:top_v + slab_h + 1, px1:px2] = (14, 14, 16)
        deck = np.linspace([178, 180, 186], [128, 130, 136], deck_h)[:, None, :].astype(np.uint8)
        rgb8[top_v - deck_h:top_v, px1:px2] = deck
        al8[top_v - deck_h:top_v, px1:px2] = 255
        d_line((px1, top_v - deck_h), (px2, top_v - deck_h), (225, 226, 230), 1)
        dash, gap = int(0.32 * BS), int(0.20 * BS)
        xcur = px1 + int(0.25 * BS)
        while xcur + dash < px2 - int(0.2 * BS):
            cv2.line(rgb8, (xcur, top_v - deck_h // 2), (xcur + dash, top_v - deck_h // 2), (250, 250, 250), 1, cv2.LINE_AA)
            xcur += dash + gap
        for xx_ in (px1, px2):
            d_line((xx_, top_v - deck_h), (xx_, top_v + slab_h), (20, 20, 24), 2)
        self.pad_lights = [(x1 + (x2 - x1) * (i + 0.5) / 9.0, py + 0.02) for i in range(9)]
        for lx_, ly_ in self.pad_lights:
            cv2.circle(rgb8, (int(X(lx_)), int(Y(ly_ - 0.0) - 1)), 2, (210, 220, 225), -1, cv2.LINE_AA)

        # flag poles with beacons
        self.beacons = []
        for xp, flag_col, beacon_col in ((x1, (40, 44, 214), (60, 60, 255)), (x2, (66, 184, 52), (110, 255, 120))):
            pole_h = 1.15 * BS
            bx, by_top, by_bot = int(X(xp)), int(Y(py) - deck_h - pole_h), int(Y(py) - deck_h)
            d_line((bx, by_bot), (bx, by_top), (206, 206, 212), max(2, int(0.022 * BS)))
            d_line((bx + 1, by_bot), (bx + 1, by_top), (120, 120, 128), 1)
            fw_, fh_ = int(0.40 * BS), int(0.24 * BS)
            fx0 = bx if xp < 10 else bx - fw_
            flag = np.linspace(np.array(flag_col) * 1.25, np.array(flag_col) * 0.65, fw_)[None, :, :]
            flag = np.repeat(flag, fh_, axis=0)
            flag = np.clip(flag, 0, 255).astype(np.uint8)
            fy0 = by_top + int(0.06 * BS)
            rgb8[fy0:fy0 + fh_, fx0:fx0 + fw_] = flag
            al8[fy0:fy0 + fh_, fx0:fx0 + fw_] = 255
            cv2.rectangle(rgb8, (fx0, fy0), (fx0 + fw_, fy0 + fh_), tuple(int(v * 0.4) for v in flag_col), 1, cv2.LINE_AA)
            d_line((fx0, fy0), (fx0 + fw_, fy0), (190, 190, 196), 1)
            cv2.circle(rgb8, (bx, by_top - 2), max(2, int(0.03 * BS)), tuple(int(v * 0.55) for v in beacon_col), -1, cv2.LINE_AA)
            cv2.circle(al8, (bx, by_top - 2), max(2, int(0.03 * BS)), 255, -1, cv2.LINE_AA)
            self.beacons.append((xp, py + 1.15 + 0.045 + 0.03, beacon_col))

        pm = rgb8.astype(np.float32) * (al8.astype(np.float32)[..., None] / 255.0)
        self.near_rgb = np.clip(pm, 0, 255).astype(np.uint8)
        self.near_a = al8

    # --------------------------------------------------------------- state
    def _read_state(self):
        u = self.u
        L = u.lander
        self.lx, self.ly = float(L.position[0]), float(L.position[1])
        self.la = float(L.angle)
        self.lvx, self.lvy = float(L.linearVelocity[0]), float(L.linearVelocity[1])
        self.lw = float(L.angularVelocity)
        self.lc, self.ls = math.cos(self.la), math.sin(self.la)
        self.legs = []
        for leg, ends in zip(u.legs, self.leg_ends):
            c, s = math.cos(float(leg.angle)), math.sin(float(leg.angle))
            px, py = float(leg.position[0]), float(leg.position[1])
            pts = [(px + c * ex - s * ey, py + s * ex + c * ey) for ex, ey in ends]
            d = [(p[0] - self.lx) ** 2 + (p[1] - self.ly) ** 2 for p in pts]
            foot, top = (pts[0], pts[1]) if d[0] > d[1] else (pts[1], pts[0])
            self.legs.append({"foot": foot, "top": top,
                              "contact": bool(getattr(leg, "ground_contact", False))})

    def _altitude(self):
        if self.legs:
            return max(0.0, min(l["foot"][1] - float(self._ground(l["foot"][0])) for l in self.legs))
        return max(0.0, self.ly - float(self._ground(self.lx)) - 0.6)

    # ----------------------------------------------------------- main API
    def draw(self, action, total_reward=0.0, terminated=False, truncated=False, info=None):
        """Render one environment step. Returns False if the user closed the window."""
        self._read_state()
        a = int(action)
        self.step_no += 1
        self.final_reward = total_reward
        if self.outcome is None:
            self._update_engines(a)
            self._emit(a)
            self._contacts()
            if terminated or truncated:
                self._set_outcome(terminated, truncated, info)
        self._simulate()
        self.prev_vy = self.lvy
        self._update_camera()
        frame = self._compose()
        return self._present(frame)

    def outro(self, seconds=2.2):
        """Keep animating (dust settling, explosion) after the episode ended."""
        for _ in range(int(seconds * (self.fps if self.fps > 0 else PHYS_FPS))):
            self._read_state()
            self.main_lvl *= 0.6
            for k in self.rcs_lvl:
                self.rcs_lvl[k] *= 0.6
            self._simulate()
            self._update_camera()
            if not self._present(self._compose()):
                return False
        return True

    # ----------------------------------------------------------- dynamics
    def _set_outcome(self, terminated, truncated, info):
        safe = bool(info and info.get("safe_landing", False))
        crashed = bool(getattr(self.u, "game_over", False))
        out_of_bounds = not (0.0 <= self.lx <= WORLD_W)
        if truncated and not terminated:
            self.outcome = "timeout"
        elif out_of_bounds:
            self.outcome = "oob"
        elif safe and not crashed:
            self.outcome = "landed"
        elif crashed:
            self.outcome = "crashed"
            self._explode()
        else:
            self.outcome = "unstable"
        self.outcome_age = 0
        self.main_lvl = 0.0

    def _update_engines(self, a):
        tgt = 1.0 if a == 2 else 0.0
        self.main_lvl += (tgt - self.main_lvl) * (0.6 if tgt > self.main_lvl else 0.35)
        side = 0
        if a in (1, 3):
            side = 1 if a == 1 else -1  # derived from the env's thruster code
            try:
                p = self.u.particles[-1]
                lxl = self.lc * (float(p.position[0]) - self.lx) + self.ls * (float(p.position[1]) - self.ly)
                if abs(lxl) > 0.05:
                    side = 1 if lxl > 0 else -1
            except Exception:
                pass
        self.side_now = side
        for k in (-1, 1):
            tgt = 1.0 if side == k else 0.0
            self.rcs_lvl[k] += (tgt - self.rcs_lvl[k]) * 0.7

    def _emit(self, a):
        hw, ymin, ymax = self.hull
        hh = ymax - ymin
        rng = self.rng
        up = (-self.ls, self.lc)
        exh = (self.ls, -self.lc)
        # ---- main engine
        if self.main_lvl > 0.08:
            nz = self._l2w(0.0, ymin - 0.17)
            k = int(4 + 4 * self.main_lvl + rng.random())
            spd = rng.uniform(6.0, 10.0, k) * (0.6 + 0.4 * self.main_lvl)
            t = rng.random(k) * DT
            sp = rng.normal(0, 0.10, k)
            vx = self.lvx * 0.45 + exh[0] * spd + (-exh[1]) * sp * spd
            vy = self.lvy * 0.45 + exh[1] * spd + (exh[0]) * sp * spd
            self.fire_pool.add(nz[0] + vx * t, nz[1] + vy * t, vx, vy,
                               rng.uniform(0.24, 0.36, k), 0.045, 0.24, 1.0)
            self._ground_interaction(nz, exh)
        # ---- RCS thrusters
        for sgn in (-1, 1):
            if self.rcs_lvl[sgn] > 0.25:
                nz = self._l2w(sgn * hw * 1.09, ymin + 0.72 * hh)
                d = (sgn * self.lc - 0.06 * self.ls, sgn * self.ls + 0.06 * self.lc)
                k = 3
                spd = rng.uniform(5.0, 9.0, k)
                t = rng.random(k) * DT
                sp = rng.normal(0, 0.10, k)
                vx = self.lvx * 0.5 + d[0] * spd + (-d[1]) * sp * spd
                vy = self.lvy * 0.5 + d[1] * spd + d[0] * sp * spd
                self.fire_pool.add(nz[0] + vx * t, nz[1] + vy * t, vx, vy,
                                   rng.uniform(0.10, 0.18, k), 0.022, 0.07, 0.42)

    def _ground_interaction(self, nz, exh):
        """Plume hitting the regolith -> dust spray + ground glow."""
        self.glow_hit = None
        if exh[1] > -0.25:
            return
        x, y = nz
        hit = None
        t = 0.0
        while t < 5.0:
            px, py = x + exh[0] * t, y + exh[1] * t
            if py <= float(self._ground(px)):
                hit = (px, float(self._ground(px)), t)
                break
            t += 0.1
        if hit is None:
            return
        inten = float(np.clip(1.0 - hit[2] / 5.0, 0, 1)) * self.main_lvl
        self.glow_hit = (hit[0], hit[1], inten, hit[2])
        k = int(round(inten * 10 + self.rng.random()))
        if k > 0:
            sgn = self.rng.choice([-1.0, 1.0], k)
            spd = self.rng.uniform(1.5, 9.0, k) * (0.5 + inten)
            self.dust_pool.add(hit[0] + self.rng.normal(0, 0.12, k), hit[1] + 0.02,
                               sgn * spd, self.rng.uniform(0.2, 2.8, k) * (0.5 + inten),
                               self.rng.uniform(0.9, 2.0, k), 0.05, 0.18)

    def _contacts(self):
        for i, leg in enumerate(self.legs):
            c = leg["contact"]
            if c and not self.prev_contact[i]:
                strength = float(np.clip(abs(self.prev_vy) / 3.5, 0.25, 1.6))
                fx, fy = leg["foot"]
                k = int(10 + 16 * strength)
                sgn = self.rng.choice([-1.0, 1.0], k)
                self.dust_pool.add(fx + self.rng.normal(0, 0.08, k), fy + 0.02,
                                   sgn * self.rng.uniform(0.8, 4.5, k) * strength,
                                   self.rng.uniform(0.2, 2.0, k) * strength,
                                   self.rng.uniform(0.8, 1.8, k), 0.04, 0.13)
                self.shake = max(self.shake, min(0.11, 0.025 + 0.025 * abs(self.prev_vy)))
            self.prev_contact[i] = c

    def _explode(self):
        rng = self.rng
        self.exploded = True
        self.ember_frames = 70
        self.flash = 1.0
        self.shake = 0.30
        n = 80
        ang = rng.uniform(0, 2 * math.pi, n)
        spd = rng.uniform(0.8, 9.0, n) * rng.uniform(0.4, 1.0, n)
        self.fire_pool.add(self.lx + rng.normal(0, 0.12, n), self.ly + rng.normal(0, 0.12, n),
                           np.cos(ang) * spd + self.lvx * 0.3, np.sin(ang) * spd * 0.9 + 1.5 + self.lvy * 0.3,
                           rng.uniform(0.45, 1.25, n), 0.10, 0.42, 1.0, 0.0, 0.34)
        m = 46
        ang = rng.uniform(0.15, math.pi - 0.15, m)
        spd = rng.uniform(1.5, 8.5, m)
        self.debris_pool.add(self.lx + rng.normal(0, 0.15, m), self.ly + rng.normal(0, 0.15, m),
                             np.cos(ang) * spd + self.lvx * 0.4, np.sin(ang) * spd + self.lvy * 0.2,
                             rng.uniform(3.5, 6.0, m), rng.uniform(0.025, 0.075, m), 0,
                             rng.uniform(0.3, 1.0, m), rng.uniform(0, 6.28, m), rng.uniform(-14, 14, m))
        k = 50
        gy = float(self._ground(self.lx))
        sgn = rng.choice([-1.0, 1.0], k)
        self.dust_pool.add(self.lx + rng.normal(0, 0.3, k), gy + 0.03, sgn * rng.uniform(1.0, 7.0, k),
                           rng.uniform(0.3, 3.0, k), rng.uniform(1.0, 2.4, k), 0.06, 0.2)

    def _simulate(self):
        self.glow_hit = getattr(self, "glow_hit", None) if self.main_lvl > 0.08 else None
        self.fire_pool.step(DT, ground=self._ground, spread=True)
        self.dust_pool.step(DT, gravity=-5.0, ground=self._ground, bounce=0.0, friction=0.88)
        self.debris_pool.step(DT, gravity=-7.0, ground=self._ground, bounce=0.28, friction=0.55)
        if self.exploded and self.ember_frames > 0:
            self.ember_frames -= 1
            if self.ember_frames % 2 == 0:
                r = self.rng
                self.fire_pool.add(self.lx + r.normal(0, 0.12, 2), self.ly + r.normal(0, 0.08, 2),
                                   r.normal(0, 0.8, 2), r.uniform(0.5, 2.0, 2), r.uniform(0.35, 0.8, 2),
                                   0.06, 0.2, 1.0, 0.0, 0.40)
        self.shake *= 0.86
        self.flash *= 0.78
        if self.outcome is not None:
            self.outcome_age += 1

    def _update_camera(self):
        alt = self._altitude()
        z_t = 1.0 + (ZOOM_MAX - 1.0) * float(_smoothstep(7.0, 2.2, alt))
        if self.outcome in ("oob", "timeout"):
            z_t = 1.0
        self.zoom += (z_t - self.zoom) * 0.05
        z = self.zoom
        self.S = self.S0 * z
        half_w, half_h = WORLD_W / (2 * z), WORLD_H / (2 * z)
        gy = float(self._ground(self.lx))
        tx = float(np.clip(self.lx, half_w, WORLD_W - half_w))
        ty = float(np.clip((self.ly + gy) * 0.5 + 0.25, half_h, WORLD_H - half_h))
        self.cam_x += (tx - self.cam_x) * 0.08
        self.cam_y += (ty - self.cam_y) * 0.08
        self.cam_x = float(np.clip(self.cam_x, half_w, WORLD_W - half_w))
        self.cam_y = float(np.clip(self.cam_y, half_h, WORLD_H - half_h))
        if self.shake > 0.002:
            self.cam_x += self.rng.uniform(-1, 1) * self.shake
            self.cam_y += self.rng.uniform(-1, 1) * self.shake

    # ------------------------------------------------------------ compose
    def _compose(self):
        W, H, S = self.W, self.H, self.S
        cx, cy = self.cam_x, self.cam_y
        m = self.margin
        ox = int(np.clip(m + (cx - WORLD_W / 2) * S * 0.10, 0, 2 * m))
        oy = int(np.clip(m - (cy - WORLD_H / 2) * S * 0.10, 0, 2 * m))
        frame = self.sky[oy:oy + H, ox:ox + W].copy()

        k = S / self.BS
        M = np.array([[k, 0, -cx * S + W / 2.0],
                      [0, k, H / 2.0 - (WORLD_H - cy) * S]], np.float32)
        near = cv2.warpAffine(self.near_rgb, M, (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        na = cv2.warpAffine(self.near_a, M, (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        inv = cv2.bitwise_not(na)
        frame = cv2.add(cv2.multiply(frame, cv2.merge([inv, inv, inv]), scale=1 / 255.0), near)

        self._draw_shadow(frame)
        self._draw_dust(frame)
        self._draw_legs(frame)
        self._draw_hull(frame)
        self._draw_debris(frame)
        frame = self._draw_fire(frame)

        frame = cv2.multiply(frame, self.vig, scale=1 / 255.0)
        if self.flash > 0.02:
            frame = cv2.addWeighted(frame, 1.0, np.full_like(frame, 255), float(min(0.45, self.flash * 0.45)), 0)
        self._hud(frame)
        return frame

    # ---- shadow
    def _draw_shadow(self, frame):
        if self.exploded and self.outcome_age > 5:
            return
        sin_e, cos_e = math.sin(SUN_ELEV), math.cos(SUN_ELEV)
        t = max(0.0, (self.ly - float(self._ground(self.lx))) / sin_e)
        for _ in range(6):
            t = max(0.0, (self.ly - float(self._ground(self.lx + cos_e * t))) / sin_e)
        xs = self.lx + cos_e * t
        if not (0.0 <= xs <= WORLD_W):
            return
        ys = float(self._ground(xs))
        fade = 1.0 - float(_smoothstep(7.0, 15.0, t))
        if fade <= 0.02:
            return
        hw = (0.58 + 0.035 * min(t, 12.0)) * self.S
        hh = max(2.0, 0.07 * self.S)
        sx, sy = self._w2s(xs, ys)
        sy += hh * 0.9
        x0, x1 = int(sx - hw - 8), int(sx + hw + 8)
        y0, y1 = int(sy - hh - 8), int(sy + hh + 8)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if x1 <= x0 or y1 <= y0:
            return
        msk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(msk, self._p(sx - x0, sy - y0), (int(hw * 16), int(hh * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4)
        msk = cv2.GaussianBlur(msk, (0, 0), 1.5).astype(np.float32) / 255.0
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = (roi * (1 - 0.55 * fade * msk[..., None])).astype(np.uint8)

    # ---- legs
    def _draw_legs(self, frame):
        hw, ymin, ymax = self.hull
        hh = ymax - ymin
        S = self.S
        wreck = self.exploded
        light = (120, 124, 130) if wreck else (205, 205, 210)
        edge = (22, 22, 26)
        for leg in self.legs:
            fx, fy = leg["foot"]
            dx, dy = fx - self.lx, fy - self.ly
            lxl = self.lc * dx + self.ls * dy
            sgn = 1.0 if lxl >= 0 else -1.0
            A = self._l2w(sgn * 0.82 * hw, ymin + 0.34 * hh)
            B = self._l2w(sgn * 0.30 * hw, ymin + 0.05 * hh)
            Fp = (fx, fy)
            Mx, My = A[0] + (Fp[0] - A[0]) * 0.58, A[1] + (Fp[1] - A[1]) * 0.58
            sA, sB, sF, sM = self._w2s(*A), self._w2s(*B), self._w2s(*Fp), self._w2s(Mx, My)
            # brace
            cv2.line(frame, self._p(*sB), self._p(*sM), edge, max(2, int(0.040 * S)), cv2.LINE_AA, 4)
            cv2.line(frame, self._p(*sB), self._p(*sM), tuple(int(c * 0.80) for c in light), max(1, int(0.024 * S)), cv2.LINE_AA, 4)
            # main strut
            cv2.line(frame, self._p(*sA), self._p(*sF), edge, max(3, int(0.072 * S)), cv2.LINE_AA, 4)
            cv2.line(frame, self._p(*sA), self._p(*sF), light, max(2, int(0.050 * S)), cv2.LINE_AA, 4)
            hl = (min(255, light[0] + 40), min(255, light[1] + 40), min(255, light[2] + 40))
            cv2.line(frame, self._p(sA[0] - 1, sA[1]), self._p(sF[0] - 1, sF[1]), hl, 1, cv2.LINE_AA, 4)
            # foot pad (flat disc, oriented with the lander)
            up = (-self.ls, self.lc)
            pc = self._w2s(fx + up[0] * 0.035, fy + up[1] * 0.035)
            ang = -math.degrees(self.la)
            axes = (int(0.175 * S * 16), max(16, int(0.040 * S * 16)))
            cv2.ellipse(frame, self._p(*pc), axes, ang, 0, 360, edge, -1, cv2.LINE_AA, 4)
            axes2 = (int(0.160 * S * 16), max(12, int(0.030 * S * 16)))
            cv2.ellipse(frame, self._p(*pc), axes2, ang, 0, 360, (150, 158, 170) if not wreck else (70, 72, 78), -1, cv2.LINE_AA, 4)
            cv2.ellipse(frame, self._p(pc[0] - 0.03 * S, pc[1] - 0.01 * S), (int(0.09 * S * 16), max(6, int(0.012 * S * 16))),
                        ang, 190, 350, (205, 212, 222) if not wreck else (100, 102, 108), 1, cv2.LINE_AA, 4)
            # mount bracket
            cv2.circle(frame, self._p(*sA), max(2, int(0.035 * S)) * 16, edge, -1, cv2.LINE_AA, 4)
            cv2.circle(frame, self._p(*sA), max(1, int(0.018 * S)) * 16, (110, 112, 118), -1, cv2.LINE_AA, 4)

    # ---- hull sprite
    def _blit_sprite(self, frame, rgb_pm, alpha):
        S = self.S
        lxs, lys = self._w2s(self.lx, self.ly)
        c, s_ = math.cos(self.la), math.sin(self.la)
        k = S / self.spr_s
        M = np.array([[k * c, k * s_, lxs - S * c - 0.9 * S * s_],
                      [-k * s_, k * c, lys + S * s_ - 0.9 * S * c]], np.float32)
        sh, sw = alpha.shape
        corners = np.array([[0, 0, 1], [sw, 0, 1], [sw, sh, 1], [0, sh, 1]], np.float32) @ M.T
        x0, y0 = int(np.floor(corners[:, 0].min())) - 1, int(np.floor(corners[:, 1].min())) - 1
        x1, y1 = int(np.ceil(corners[:, 0].max())) + 1, int(np.ceil(corners[:, 1].max())) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if x1 <= x0 or y1 <= y0:
            return
        M2 = M.copy()
        M2[0, 2] -= x0
        M2[1, 2] -= y0
        dst_rgb = cv2.warpAffine(rgb_pm, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        dst_a = cv2.warpAffine(alpha, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        inv = cv2.bitwise_not(dst_a)
        roi = frame[y0:y1, x0:x1]
        roi[:] = cv2.add(cv2.multiply(roi, cv2.merge([inv, inv, inv]), scale=1 / 255.0), dst_rgb)

    def _draw_hull(self, frame):
        self._blit_sprite(frame, self.wreck_rgb if self.exploded else self.spr_rgb, self.spr_a)

    # ---- dust (alpha blended, half resolution)
    def _draw_dust(self, frame):
        p = self.dust_pool
        idx = p.alive()
        if idx.size == 0:
            return
        S = self.S
        f = p.age[idx] / p.life[idx]
        sx = (p.x[idx] - self.cam_x) * S + self.W / 2.0
        sy = self.H / 2.0 - (p.y[idx] - self.cam_y) * S
        r = (p.s0[idx] + (p.s1[idx] - p.s0[idx]) * f) * S * 0.5
        ok = (sx > -20) & (sx < self.W + 20) & (sy > -20) & (sy < self.H + 20)
        if not ok.any():
            return
        self.dcol.fill(0)
        self.dalpha.fill(0)
        al = (120 * (1 - f) ** 1.5).astype(np.int32)
        tone = (0.78 + 0.22 * (1 - f))
        for i in np.nonzero(ok)[0]:
            c = (int(150 * tone[i]), int(156 * tone[i]), int(160 * tone[i]))
            ctr = (int(sx[i] * 8), int(sy[i] * 8))
            rr = max(22, int(r[i] * 16 * 1.25))
            cv2.circle(self.dcol, ctr, rr, c, -1, cv2.LINE_AA, 4)
            cv2.circle(self.dalpha, ctr, rr, int(al[i]), -1, cv2.LINE_AA, 4)
        x0 = max(0, int(sx[ok].min() - r[ok].max() * 2 - 6)) // 2 * 2
        x1 = min(self.W, int(sx[ok].max() + r[ok].max() * 2 + 6)) // 2 * 2
        y0 = max(0, int(sy[ok].min() - r[ok].max() * 2 - 6)) // 2 * 2
        y1 = min(self.H, int(sy[ok].max() + r[ok].max() * 2 + 6)) // 2 * 2
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        hc = cv2.GaussianBlur(self.dcol[y0 // 2:y1 // 2, x0 // 2:x1 // 2], (0, 0), 1.8)
        ha = cv2.GaussianBlur(self.dalpha[y0 // 2:y1 // 2, x0 // 2:x1 // 2], (0, 0), 1.8)
        fc = cv2.resize(hc, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        fa = cv2.resize(ha, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        inv = cv2.bitwise_not(fa)
        roi = frame[y0:y1, x0:x1]
        roi[:] = cv2.add(cv2.multiply(roi, cv2.merge([inv, inv, inv]), scale=1 / 255.0),
                         cv2.multiply(fc, cv2.merge([fa, fa, fa]), scale=1 / 255.0))

    # ---- debris
    def _draw_debris(self, frame):
        p = self.debris_pool
        idx = p.alive()
        S = self.S
        for i in idx:
            sx, sy = self._w2s(float(p.x[i]), float(p.y[i]))
            if not (-10 < sx < self.W + 10 and -10 < sy < self.H + 10):
                continue
            r = float(p.s0[i]) * S
            a = float(p.rot[i])
            pts = []
            for j, (ax, ay) in enumerate(((-1, -0.6), (1, -0.4), (0.7, 0.8), (-0.8, 0.7))):
                ca, sa = math.cos(a), math.sin(a)
                pts.append(self._p(sx + r * (ca * ax - sa * ay), sy + r * (sa * ax + ca * ay)))
            tone = int(40 + 90 * float(p.tmax[i]))
            cv2.fillPoly(frame, [np.array(pts, np.int32)], (tone, tone, tone + 6), cv2.LINE_AA, 4)
            cv2.polylines(frame, [np.array(pts, np.int32)], True, (14, 14, 16), 1, cv2.LINE_AA, 4)

    # ---- fire / glow (additive, half resolution)
    def _draw_fire(self, frame):
        fb = self.fire
        fb.fill(0)
        used = False
        S = self.S
        W, H = self.W, self.H
        hw, ymin, ymax = self.hull
        hh = ymax - ymin

        def hp(sx, sy):
            return (int(round(sx * 8)), int(round(sy * 8)))

        # particles
        p = self.fire_pool
        idx = p.alive()
        if idx.size:
            f = p.age[idx] / p.life[idx]
            sx = (p.x[idx] - self.cam_x) * S + W / 2.0
            sy = H / 2.0 - (p.y[idx] - self.cam_y) * S
            r = (p.s0[idx] + (p.s1[idx] - p.s0[idx]) * f) * S * 0.5
            ok = (sx > -30) & (sx < W + 30) & (sy > -30) & (sy < H + 30)
            t0 = p.vrot[idx]
            lut_i = np.clip((t0 + f * (p.tmax[idx] - t0)) * 255, 0, 255).astype(np.int32)
            fade = np.clip(1 - f, 0, 1) ** 0.75
            cols = np.clip(FIRE_LUT[lut_i] * fade[:, None], 0, 255).astype(np.int32)
            order = np.argsort(-f)  # oldest (dim, big) first, young on top
            for j in order:
                if not ok[j]:
                    continue
                cv2.circle(fb, hp(sx[j], sy[j]), max(14, int(r[j] * 16)),
                           (int(cols[j, 0]), int(cols[j, 1]), int(cols[j, 2])), -1, cv2.LINE_AA, 4)
                used = True

        # engine flame core + glow
        if self.main_lvl > 0.08 and self.outcome != "crashed":
            lvl = self.main_lvl
            nz = self._l2w(0.0, ymin - 0.17)
            ex = (self.ls, -self.lc)
            L = (0.85 + 0.30 * self.rng.random()) * (0.4 + 0.6 * lvl)
            gh0 = getattr(self, "glow_hit", None)
            if gh0 is not None:
                L = min(L, max(0.05, gh0[3] * 0.97))
            wdt = 0.115 * (0.6 + 0.4 * lvl)
            nx, ny = -ex[1], ex[0]
            tip = (nz[0] + ex[0] * L, nz[1] + ex[1] * L)
            mid = (nz[0] + ex[0] * L * 0.45, nz[1] + ex[1] * L * 0.45)
            outer = np.array([self._w2s(nz[0] + nx * wdt, nz[1] + ny * wdt),
                              self._w2s(mid[0] + nx * wdt * 1.35, mid[1] + ny * wdt * 1.35),
                              self._w2s(*tip),
                              self._w2s(mid[0] - nx * wdt * 1.35, mid[1] - ny * wdt * 1.35),
                              self._w2s(nz[0] - nx * wdt, nz[1] - ny * wdt)])
            cv2.fillPoly(fb, [(outer * 8).astype(np.int32)], (int(150 * lvl), int(105 * lvl), int(40 * lvl)), cv2.LINE_AA, 4)
            inner = np.array([self._w2s(nz[0] + nx * wdt * 0.55, nz[1] + ny * wdt * 0.55),
                              self._w2s(nz[0] + ex[0] * L * 0.62, nz[1] + ex[1] * L * 0.62),
                              self._w2s(nz[0] - nx * wdt * 0.55, nz[1] - ny * wdt * 0.55)])
            cv2.fillPoly(fb, [(inner * 8).astype(np.int32)], (int(255 * lvl), int(236 * lvl), int(200 * lvl)), cv2.LINE_AA, 4)
            for tpos, rr in ((0.40, 0.045), (0.70, 0.032)):  # shock diamonds
                dp = self._w2s(nz[0] + ex[0] * L * tpos, nz[1] + ex[1] * L * tpos)
                cv2.ellipse(fb, hp(*dp), (int(rr * S * 0.5 * 16 * 1.6), int(rr * S * 0.5 * 16)),
                            -math.degrees(math.atan2(ex[1], ex[0])) * -1 + 0, 0, 360,
                            (int(255 * lvl), int(245 * lvl), int(230 * lvl)), -1, cv2.LINE_AA, 4)
            g = self._w2s(*nz)
            cv2.circle(fb, hp(*g), int(0.30 * S * 0.5 * 16), (int(40 * lvl), int(110 * lvl), int(230 * lvl)), -1, cv2.LINE_AA, 4)
            cv2.circle(fb, hp(*g), int(0.14 * S * 0.5 * 16), (int(220 * lvl), int(240 * lvl), int(255 * lvl)), -1, cv2.LINE_AA, 4)
            used = True

        # ground glow under the plume
        gh = getattr(self, "glow_hit", None)
        if gh is not None and self.main_lvl > 0.08:
            gx, gy_, inten, dist = gh
            if inten > 0.03:
                c = self._w2s(gx, gy_)
                rx = (0.55 + 0.30 * dist) * S * 0.5
                ry = max(2.0, 0.12 * S * 0.5)
                col = (int(24 * inten), int(78 * inten), int(170 * inten))
                cv2.ellipse(fb, hp(*c), (int(rx * 16), int(ry * 16)), 0, 0, 360, col, -1, cv2.LINE_AA, 4)
                cv2.ellipse(fb, hp(*c), (int(rx * 0.5 * 16), int(ry * 0.6 * 16)), 0, 0, 360,
                            (int(80 * inten), int(150 * inten), int(230 * inten)), -1, cv2.LINE_AA, 4)
                used = True

        # RCS nozzle flicker
        for sgn in (-1, 1):
            lv = self.rcs_lvl[sgn]
            if lv > 0.25 and self.outcome != "crashed":
                nz = self._l2w(sgn * hw * 1.09, ymin + 0.72 * hh)
                d = (sgn * self.lc, sgn * self.ls)
                nxp, nyp = -d[1], d[0]
                L = 0.34 * (0.8 + 0.4 * self.rng.random()) * lv
                w_ = 0.045
                poly = np.array([self._w2s(nz[0] + nxp * w_, nz[1] + nyp * w_),
                                 self._w2s(nz[0] + d[0] * L, nz[1] + d[1] * L),
                                 self._w2s(nz[0] - nxp * w_, nz[1] - nyp * w_)])
                cv2.fillPoly(fb, [(poly * 8).astype(np.int32)], (int(255 * lv), int(240 * lv), int(215 * lv)), cv2.LINE_AA, 4)
                cv2.circle(fb, hp(*self._w2s(*nz)), int(0.10 * S * 0.5 * 16), (int(255 * lv), int(190 * lv), int(120 * lv)), -1, cv2.LINE_AA, 4)
                used = True

        # beacons + runway lights
        t = self.step_no / PHYS_FPS
        for (bx, by, col) in getattr(self, "beacons", []):
            ph = 0.5 + 0.5 * math.sin(t * 2 * math.pi * 0.9 + (0 if col[2] > 200 else math.pi))
            ph = ph ** 3
            c = self._w2s(bx, by)
            cv2.circle(fb, hp(*c), int(0.07 * S * 0.5 * 16), tuple(int(v * ph) for v in col), -1, cv2.LINE_AA, 4)
            cv2.circle(fb, hp(*c), int(0.03 * S * 0.5 * 16), tuple(int(min(255, v * 0.4 + 200) * ph) for v in col), -1, cv2.LINE_AA, 4)
            used = True
        n_l = len(getattr(self, "pad_lights", []))
        for i, (lx_, ly_) in enumerate(getattr(self, "pad_lights", [])):
            ph = max(0.0, math.sin(t * 2 * math.pi * 1.4 - i * 0.7))
            ph = ph ** 4
            if ph < 0.05:
                continue
            c = self._w2s(lx_, ly_)
            cv2.circle(fb, hp(*c), int(0.05 * S * 0.5 * 16), (int(190 * ph), int(235 * ph), int(255 * ph)), -1, cv2.LINE_AA, 4)
            used = True

        if not used:
            return frame
        fb = cv2.GaussianBlur(fb, (0, 0), 1.1)
        core = cv2.resize(fb, (W, H), interpolation=cv2.INTER_LINEAR)
        small = cv2.resize(fb, (W // 6, H // 6), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.6)
        bloom = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        frame = cv2.add(frame, core)
        frame = cv2.add(frame, cv2.convertScaleAbs(bloom, alpha=1.5))
        return frame

    # --------------------------------------------------------------- HUD
    def _txt(self, img, s, x, y, scale=0.5, col=(235, 235, 235), th=1, align="l", font=cv2.FONT_HERSHEY_SIMPLEX):
        sc = scale * self.sc
        thick = max(1, int(round(th * self.sc)))
        (tw, _), _ = cv2.getTextSize(s, font, sc, thick)
        if align == "r":
            x -= tw
        elif align == "c":
            x -= tw // 2
        cv2.putText(img, s, (int(x) + 1, int(y) + 1), font, sc, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(img, s, (int(x), int(y)), font, sc, col, thick, cv2.LINE_AA)

    def _panel(self, img, x0, y0, x1, y1, alpha=0.40):
        roi = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (roi * (1 - alpha) + np.array([20, 14, 10], np.float32) * alpha).astype(np.uint8)
        cv2.rectangle(img, (x0, y0), (x1, y1), (110, 92, 70), 1, cv2.LINE_AA)
        cv2.line(img, (x0, y0), (x0, y1), (255, 220, 120), 2, cv2.LINE_AA)

    def _hud(self, img):
        sc = self.sc
        W, H = self.W, self.H
        GREEN, YEL, RED = (120, 230, 120), (70, 215, 245), (90, 90, 245)
        CYAN, GREY, WHITE = (255, 225, 120), (170, 165, 160), (240, 240, 240)
        x0, y0 = int(14 * sc), int(14 * sc)
        pw, ph = int(262 * sc), int(228 * sc)
        self._panel(img, x0, y0, x0 + pw, y0 + ph)
        self._txt(img, "LUNAR LANDER", x0 + 12 * sc, y0 + 22 * sc, 0.55, CYAN, 1, font=cv2.FONT_HERSHEY_DUPLEX)
        self._txt(img, f"EP {self.episode}/{self.episodes}", x0 + pw - 10 * sc, y0 + 22 * sc, 0.45, GREY, 1, "r")
        cv2.line(img, (int(x0 + 10 * sc), int(y0 + 32 * sc)), (int(x0 + pw - 10 * sc), int(y0 + 32 * sc)), (90, 80, 70), 1, cv2.LINE_AA)

        alt = self._altitude() * UNIT_M
        vs, hs = self.lvy * UNIT_M, self.lvx * UNIT_M
        tilt = math.degrees(self.la)
        pad_c = 0.5 * (self.pad[0] + self.pad[1])
        off = (self.lx - pad_c) * UNIT_M
        spd = abs(self.lvy)
        vcol = GREEN if spd < 2.5 else (YEL if spd < 5.0 else RED)
        tcol = GREEN if abs(tilt) < 12 else (YEL if abs(tilt) < 28 else RED)
        rows = [("ALTITUDE", f"{alt:6.1f} m", WHITE),
                ("VERT SPEED", f"{vs:+6.1f} m/s", vcol),
                ("HORIZ SPEED", f"{hs:+6.1f} m/s", WHITE),
                ("ATTITUDE", f"{tilt:+6.1f} deg", tcol),
                ("PAD OFFSET", f"{abs(off):5.1f} m {'L' if off < 0 else 'R'}", WHITE)]
        yy = y0 + 56 * sc
        for lab, val, col in rows:
            self._txt(img, lab, x0 + 14 * sc, yy, 0.42, GREY)
            self._txt(img, val, x0 + pw - 12 * sc, yy, 0.50, col, 1, "r")
            yy += 22 * sc
        # engine status lamps
        yy += 4 * sc
        lamps = [("RCS-L", self.rcs_lvl[-1], CYAN), ("MAIN", self.main_lvl, (60, 150, 255)), ("RCS-R", self.rcs_lvl[1], CYAN)]
        bw = int((pw - 44 * sc) / 3)
        for i, (lab, lv, col) in enumerate(lamps):
            bx = int(x0 + 14 * sc + i * (bw + 8 * sc))
            by = int(yy)
            cv2.rectangle(img, (bx, by), (bx + bw, by + int(10 * sc)), (60, 55, 50), -1)
            cv2.rectangle(img, (bx, by), (bx + int(bw * min(1.0, lv)), by + int(10 * sc)), col, -1)
            cv2.rectangle(img, (bx, by), (bx + bw, by + int(10 * sc)), (120, 110, 100), 1)
            self._txt(img, lab, bx + bw / 2, by + 24 * sc, 0.34, GREY, 1, "c")
        yy += 44 * sc
        self._txt(img, "SCORE", x0 + 14 * sc, yy, 0.42, GREY)
        self._txt(img, f"{self.final_reward:+.1f}", x0 + pw - 12 * sc, yy, 0.55, WHITE, 1, "r")

        # attitude gauge (top right)
        r = int(38 * sc)
        gcx, gcy = int(W - 62 * sc), int(62 * sc)
        self._panel(img, gcx - r - int(14 * sc), gcy - r - int(14 * sc), gcx + r + int(14 * sc), gcy + r + int(34 * sc))
        cv2.circle(img, (gcx, gcy), r, (26, 22, 18), -1, cv2.LINE_AA)
        cv2.circle(img, (gcx, gcy), r, (140, 125, 105), 1, cv2.LINE_AA)
        for k in range(12):
            a = math.radians(k * 30)
            r0 = r - (6 if k % 3 == 0 else 3) * sc
            cv2.line(img, (int(gcx + r0 * math.sin(a)), int(gcy - r0 * math.cos(a))),
                     (int(gcx + r * math.sin(a)), int(gcy - r * math.cos(a))), (150, 140, 125), 1, cv2.LINE_AA)
        cv2.line(img, (gcx - r + 4, gcy), (gcx + r - 4, gcy), (70, 66, 60), 1, cv2.LINE_AA)
        ux, uy = -self.ls, -self.lc  # screen-space 'up' of the lander
        tipx, tipy = gcx + ux * (r - 6 * sc), gcy + uy * (r - 6 * sc)
        cv2.line(img, (gcx, gcy), (int(tipx), int(tipy)), tcol, max(2, int(2 * sc)), cv2.LINE_AA)
        cv2.line(img, (gcx, gcy), (int(gcx - ux * r * 0.5), int(gcy - uy * r * 0.5)), (110, 105, 100), 1, cv2.LINE_AA)
        cv2.circle(img, (gcx, gcy), max(2, int(3 * sc)), WHITE, -1, cv2.LINE_AA)
        self._txt(img, f"T+ {self.step_no / PHYS_FPS:05.1f}s", gcx, gcy + r + 24 * sc, 0.40, GREY, 1, "c")

        # off-screen indicator when above the view
        sx, sy = self._w2s(self.lx, self.ly)
        if sy < -6:
            xx = int(np.clip(sx, 24, W - 24))
            cv2.fillPoly(img, [np.array([[xx, int(8 * sc)], [xx - int(9 * sc), int(24 * sc)], [xx + int(9 * sc), int(24 * sc)]], np.int32)],
                         (80, 210, 255), cv2.LINE_AA)
            self._txt(img, f"{self.ly * UNIT_M:.0f} m", xx, int(40 * sc), 0.4, (80, 210, 255), 1, "c")

        # outcome banner
        if self.outcome is not None:
            msgs = {"landed": ("SAFE LANDING", (120, 235, 130)),
                    "crashed": ("CRASH", (80, 80, 250)),
                    "oob": ("LEFT THE LANDING ZONE", (70, 200, 245)),
                    "timeout": ("TIME LIMIT REACHED", (70, 200, 245)),
                    "unstable": ("LANDED - NOT STABLE", (70, 200, 245))}
            txt, col = msgs[self.outcome]
            a = float(np.clip(self.outcome_age / 18.0, 0, 1))
            bh = int(64 * sc)
            by0 = int(H - 110 * sc)
            roi = img[by0:by0 + bh, :].astype(np.float32)
            img[by0:by0 + bh, :] = (roi * (1 - 0.55 * a) + np.array([14, 10, 8], np.float32) * 0.55 * a).astype(np.uint8)
            if a > 0.2:
                self._txt(img, txt, W / 2, by0 + 30 * sc, 1.05, tuple(int(c * a) for c in col), 2, "c", cv2.FONT_HERSHEY_DUPLEX)
                self._txt(img, f"EPISODE SCORE  {self.final_reward:+.1f}", W / 2, by0 + 54 * sc, 0.5,
                          tuple(int(200 * a) for _ in range(3)), 1, "c")
