# -*- coding: utf-8 -*-
"""
Generate a standalone MP4 video showing how halfmoon earthworks work.
Ground-perspective view: 6 scenes, 30 seconds at 30 fps (900 frames).
Output: figures/halfmoon_how_it_works.mp4
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as manimate
import os

os.makedirs("figures", exist_ok=True)

# ---------------------------------------------------------------------------
# Scene timing  (first_frame, last_frame_exclusive)
# 900 frames at 30 fps = 30 seconds
# ---------------------------------------------------------------------------
_SCENES = [(0, 150), (150, 300), (300, 450), (450, 630), (630, 780), (780, 900)]
N_FRAMES = 900
FPS = 30

# ---------------------------------------------------------------------------
# Deterministic seeds
# ---------------------------------------------------------------------------
_rng = np.random.default_rng(77)

_GC_X  = _rng.uniform(-9.0,  9.0, 60)
_GC_Y  = _rng.uniform( 0.0,  3.0, 60)
_GC_DX = _rng.uniform(-0.8,  0.8, 60)
_GC_DY = _rng.uniform(-0.5,  0.5, 60)

_DS_X = _rng.uniform(-9.5, 9.5, 18)
_DS_Y = _rng.uniform( 0.1, 3.2, 18)
_DS_S = _rng.uniform( 0.08, 0.22, 18)

_RX = _rng.uniform(-10, 10, 80)
_RL = _rng.uniform( 0.18, 0.45, 80)

_VI_BND = _rng.integers(0, 3, 55)
_VI_ANG = _rng.uniform(0, np.pi, 55)
_VI_R   = _rng.uniform(0.1, 0.9, 55)
_VI_H   = _rng.uniform(0.04, 0.16, 55)

_VO_X = _rng.uniform(-10, 10, 45)
_VO_Y = _rng.uniform(3.4, 4.6, 45)
_VO_H = _rng.uniform(0.08, 0.25, 45)

_PP_X   = np.array([-6.5, -3.8, -1.2, 1.6, 4.0, 6.8, -5.0, 3.2])
_PP_COL = ["#C07050", "#A05030", "#C07050", "#906040",
           "#C07050", "#A05030", "#B06040", "#C08060"]

_BRD_X0 = _rng.uniform(-11, 11, 14)
_BRD_VX = _rng.uniform(0.05, 0.14, 14) * _rng.choice([-1, 1], 14)
_BRD_SY = _rng.uniform(4.8, 5.8, 14)

_LK_X = _rng.uniform(-8.5, 8.5, 20)
_LK_Y = _rng.uniform( 0.3, 2.8, 20)

# Halfmoon bund definitions (perspective-projected)
# cx=centre_x, gy=ground_y, rx=half-width, ry=vertical foreshorten scale
_BUNDS = [
    dict(cx= 0.0, gy=1.2, rx=4.0, ry=0.55, row='fg'),
    dict(cx=-5.5, gy=2.4, rx=2.5, ry=0.32, row='mg'),
    dict(cx= 5.5, gy=2.6, rx=2.3, ry=0.28, row='mg'),
]

_HORIZON = 4.5
_SKY_TOP = 6.0


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _st(fr, s):
    a, b = _SCENES[s]
    return float(np.clip((fr - a) / max(b - a - 1, 1), 0.0, 1.0))


def _sm(v, lo, hi):
    return float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_sky(ax, sky_top_col, sky_bot_col, sun_alpha=0.0, cloud_alpha=0.0, frame=0):
    n = 32
    grad = np.zeros((n, 1, 3), dtype=np.float32)
    for i in range(n):
        frac = i / (n - 1)
        for c in range(3):
            grad[i, 0, c] = float(sky_top_col[c] + (sky_bot_col[c] - sky_top_col[c]) * frac)
    grad = np.clip(grad, 0, 1)
    ax.imshow(grad, aspect='auto', origin='lower',
              extent=[-10, 10, _HORIZON, _SKY_TOP],
              zorder=0, interpolation='bilinear')
    if sun_alpha > 0.02:
        ax.add_patch(mpatches.Circle((5.5, 5.6), 0.45,
                     color="#FFF176", alpha=float(sun_alpha), zorder=1))
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            dx, dy = 0.72 * np.cos(ang), 0.72 * np.sin(ang)
            ax.plot([5.5, 5.5 + dx], [5.6, 5.6 + dy],
                    color="#FFEE58", lw=1.8, alpha=float(sun_alpha * 0.55), zorder=1)
    if cloud_alpha > 0.02:
        for cxc, cyc, crc in [(-4.5, 5.4, 1.5), (0.5, 5.6, 1.8), (5.0, 5.2, 1.2)]:
            ax.add_patch(mpatches.Ellipse(
                (cxc, cyc), crc * 2.2, crc * 0.9,
                color=(0.38, 0.38, 0.40), alpha=float(cloud_alpha * 0.82), zorder=2))


def _draw_ground(ax, soil_col, crack_alpha=0.0, water_pools=None, green_frac=0.0):
    ax.fill_between([-10, 10], 0, _HORIZON, color=soil_col, zorder=1)
    shadow_col = tuple(np.clip(np.array(soil_col) * 0.72, 0, 1))
    ax.fill_between([-10, 10], _HORIZON - 0.18, _HORIZON,
                    color=shadow_col, alpha=0.6, zorder=2)
    if crack_alpha > 0.02:
        for cx, cy, dx, dy in zip(_GC_X, _GC_Y, _GC_DX, _GC_DY):
            ax.plot([cx, cx + dx], [cy, cy + dy],
                    color="#3D2008", lw=0.7, alpha=float(crack_alpha * 0.7), zorder=3)
    if water_pools is not None:
        ta = np.linspace(0, np.pi, 80)
        for bidx, wp in enumerate(water_pools):
            if wp < 0.02:
                continue
            b = _BUNDS[bidx]
            xp = b['cx'] + b['rx'] * np.cos(ta)
            yp = b['gy'] + b['ry'] * np.sin(ta)
            xfill = np.concatenate([xp, [b['cx'] + b['rx'], b['cx'] - b['rx']]])
            yfill = np.concatenate([yp, [b['gy'], b['gy']]])
            ax.fill(xfill, yfill,
                    color=(0.25, 0.55, 0.90),
                    alpha=float(np.clip(wp * 0.55, 0, 0.55)), zorder=4)
    if green_frac > 0.02:
        for vx, vy, vh in zip(_VO_X, _VO_Y, _VO_H):
            vc = (0.15 + 0.05 * (1 - green_frac), 0.5 + 0.22 * green_frac, 0.14)
            ax.add_patch(mpatches.Ellipse(
                (vx, vy), vh * 1.6, vh * 0.7,
                color=vc, alpha=float(green_frac * 0.6), zorder=3))


def _draw_bunds(ax, n_complete=3, build_progress=None, earth_alpha=1.0):
    ta = np.linspace(0, np.pi, 100)
    for bi, b in enumerate(_BUNDS):
        if bi > n_complete:
            break
        if bi == n_complete and build_progress is not None:
            n_pts = max(2, int(build_progress * 100))
            show_full = False
        else:
            n_pts = 100
            show_full = True
        xarc = b['cx'] + b['rx'] * np.cos(ta[:n_pts])
        yarc = b['gy'] + b['ry'] * np.sin(ta[:n_pts])
        lw = 5.0 if b['row'] == 'fg' else 3.2
        ax.plot(xarc, yarc, color="#7B4B1A",
                lw=lw + 1.5, solid_capstyle="round",
                alpha=float(earth_alpha * 0.40), zorder=10)
        ax.plot(xarc, yarc, color="#A0673A",
                lw=lw, solid_capstyle="round",
                alpha=float(earth_alpha * 0.90), zorder=11)
        if show_full or (build_progress is not None and build_progress > 0.85):
            ax.plot([b['cx'] - b['rx'], b['cx'] + b['rx']],
                    [b['gy'], b['gy']],
                    color="#996633", lw=lw * 0.55, alpha=float(earth_alpha * 0.72), zorder=11)
        if show_full:
            xinner = np.concatenate([b['cx'] + b['rx'] * np.cos(ta),
                                     [b['cx'] + b['rx'], b['cx'] - b['rx']]])
            yinner = np.concatenate([b['gy'] + b['ry'] * np.sin(ta),
                                     [b['gy'], b['gy']]])
            ax.fill(xinner, yinner, color="#3D2008", alpha=0.12, zorder=9)


def _draw_veg_inside(ax, growth_frac):
    if growth_frac < 0.01:
        return
    for bi, b in enumerate(_BUNDS):
        mask = (_VI_BND == bi)
        ang = _VI_ANG[mask]
        rf  = _VI_R[mask]
        hh  = _VI_H[mask]
        col = (max(0.1, 0.35 - 0.25 * growth_frac),
               min(1.0, 0.55 + 0.30 * growth_frac),
               0.12)
        for a, r, h in zip(ang, rf, hh):
            px = b['cx'] + b['rx'] * r * np.cos(a)
            py = b['gy'] + b['ry'] * r * np.sin(a) * 0.6
            if py < b['gy'] or py > b['gy'] + b['ry'] * 1.1:
                continue
            stem_h = h * growth_frac * (b['ry'] / 0.55) * 2.0
            ax.plot([px, px], [py, py + stem_h],
                    color=col, lw=1.0, alpha=float(0.55 + 0.35 * growth_frac), zorder=12)
            ax.add_patch(mpatches.Circle(
                (px, py + stem_h), stem_h * 0.55,
                color=col, alpha=float(0.5 + 0.4 * growth_frac), zorder=13))


def _draw_people(ax, n_people, walk_offset=0.0, alpha=1.0):
    for i in range(min(n_people, len(_PP_X))):
        px = float(_PP_X[i] + walk_offset * (0.8 + i * 0.05))
        py = float(0.5 + (i % 3) * 0.3)
        col = _PP_COL[i]
        ax.add_patch(mpatches.Circle(
            (px, py + 0.28), 0.13, color=col, alpha=alpha, zorder=20))
        ax.plot([px, px], [py, py + 0.26],
                color=col, lw=1.5, alpha=alpha, zorder=20)
        leg_phase = walk_offset * 4.0 + i * 1.1
        ax.plot([px, px - 0.11 * np.cos(leg_phase)], [py, py - 0.18],
                color=col, lw=1.2, alpha=alpha, zorder=20)
        ax.plot([px, px + 0.11 * np.cos(leg_phase + np.pi)], [py, py - 0.18],
                color=col, lw=1.2, alpha=alpha, zorder=20)


def _draw_birds(ax, alpha, frame):
    if alpha < 0.01:
        return
    for bi in range(14):
        bx = float((_BRD_X0[bi] + _BRD_VX[bi] * frame * 0.27) % 22 - 11)
        by = float(_BRD_SY[bi])
        wng = float(0.32 * (0.65 + 0.35 * np.sin(frame * 0.22 + bi * 1.3)))
        ax.plot([bx - wng, bx, bx + wng],
                [by + wng * 0.5, by, by + wng * 0.5],
                color="#222222", lw=0.9,
                alpha=float(np.clip(alpha, 0, 1)), zorder=25)


def _draw_livestock(ax, alpha):
    if alpha < 0.01:
        return
    for lx, ly in zip(_LK_X, _LK_Y):
        ax.add_patch(mpatches.Ellipse(
            (lx, ly), 0.38, 0.18,
            color="#8D6E63", alpha=float(alpha), zorder=18))
        ax.add_patch(mpatches.Circle(
            (lx + 0.22, ly + 0.05), 0.09,
            color="#795548", alpha=float(alpha), zorder=19))


def _add_caption(ax, text, alpha, size=12):
    if alpha < 0.05 or not text:
        return
    ax.text(0.50, 0.04, text, transform=ax.transAxes,
            ha='center', va='bottom',
            fontsize=size, fontweight='bold',
            color='white', alpha=float(alpha),
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#00000099',
                      edgecolor='none'), zorder=40)


def _add_scene_title(ax, title, subtitle, alpha):
    if alpha < 0.05:
        return
    ax.text(0.50, 0.93, title, transform=ax.transAxes,
            ha='center', va='top',
            fontsize=15, fontweight='bold',
            color='white', alpha=float(alpha),
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#00000099',
                      edgecolor='none'), zorder=40)
    if subtitle:
        ax.text(0.50, 0.84, subtitle, transform=ax.transAxes,
                ha='center', va='top',
                fontsize=10, color='#EEEEEE',
                alpha=float(alpha * 0.90), zorder=40)


# ---------------------------------------------------------------------------
# Main draw function  (called once per frame)
# ---------------------------------------------------------------------------

def draw_frame(ax, frame):
    ax.clear()
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, _SKY_TOP)
    ax.axis("off")

    scene = 5
    for _si, (_sa, _sb) in enumerate(_SCENES):
        if _sa <= frame < _sb:
            scene = _si
            break

    # ------------------------------------------------------------------
    # Scene 1  (0 - 149): Bare degraded dryland
    # ------------------------------------------------------------------
    if scene == 0:
        ts = _st(frame, 0)
        shimmer = 0.015 * np.sin(frame * 0.2)
        soil = (float(0.76 + shimmer), 0.60, 0.36)
        _draw_sky(ax,
                  sky_top_col=(0.93, 0.82, 0.55),
                  sky_bot_col=(0.99, 0.91, 0.70),
                  sun_alpha=float(0.85 + 0.12 * np.sin(frame * 0.1)),
                  cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=1.0)
        for sx, sy, ss in zip(_DS_X, _DS_Y, _DS_S):
            ax.add_patch(mpatches.Ellipse(
                (sx, sy), ss * 2.8, ss * 1.1,
                color="#7A6018", alpha=0.55, zorder=6))
            ax.plot([sx, sx + ss * 0.9], [sy + ss * 0.4, sy + ss * 1.6],
                    color="#5C441A", lw=0.8, alpha=0.5, zorder=6)
        lstk_alpha = float(_sm(ts, 0.2, 0.7))
        if lstk_alpha > 0.02:
            _draw_livestock(ax, alpha=float(0.55 * lstk_alpha))
        title_a = float(_sm(ts, 0.12, 0.30) * (1 - _sm(ts, 0.80, 0.96)))
        _add_scene_title(ax, "Degraded Dryland",
                         "Cracked soil, overgrazing, declining rainfall", title_a)
        _add_caption(ax, "Somalia's rangelands: over 60% severely degraded",
                     alpha=float(_sm(ts, 0.55, 0.72) * (1 - _sm(ts, 0.88, 0.98))))

    # ------------------------------------------------------------------
    # Scene 2  (150-299): Pastoralists dig halfmoon bunds
    # ------------------------------------------------------------------
    elif scene == 1:
        ts = _st(frame, 1)
        soil = (0.70, 0.58, 0.34)
        _draw_sky(ax,
                  sky_top_col=(0.88, 0.78, 0.52),
                  sky_bot_col=(0.96, 0.87, 0.66),
                  sun_alpha=0.65, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.4))
        p_arrive = _sm(ts, 0.00, 0.22)
        n_ppl = int(round(p_arrive * 6)) + 1
        _draw_people(ax, n_people=n_ppl,
                     walk_offset=float(ts * 2.5),
                     alpha=float(min(p_arrive * 3.5, 1.0)))
        dig_p = _sm(ts, 0.12, 0.92)
        n_full = min(int(dig_p * (len(_BUNDS) + 0.01)), len(_BUNDS))
        partial_p = float(np.clip((dig_p * len(_BUNDS)) - max(n_full - 1, 0), 0, 1))
        if n_full > 0:
            _draw_bunds(ax, n_complete=n_full - 1, build_progress=None)
        if n_full < len(_BUNDS):
            _draw_bunds(ax, n_complete=n_full, build_progress=partial_p)
        title_a = float(_sm(ts, 0.10, 0.28) * (1 - _sm(ts, 0.82, 0.96)))
        _add_scene_title(ax, "Building Halfmoon Bunds",
                         "Communities dig semicircular earthen ridges on sloped land",
                         title_a)
        _add_caption(ax, "Bund height: ~25 cm  |  Radius: 2-5 m  |  Cost: ~$15 per halfmoon",
                     alpha=float(_sm(ts, 0.55, 0.72) * (1 - _sm(ts, 0.88, 0.98))))

    # ------------------------------------------------------------------
    # Scene 3  (300-449): Rainfall - water funnels into bunds
    # ------------------------------------------------------------------
    elif scene == 2:
        ts = _st(frame, 2)
        storm = float(_sm(ts, 0.0, 0.4) * (1.0 - _sm(ts, 0.6, 1.0)))
        soil = (float(np.clip(0.70 - 0.20 * storm, 0, 1)),
                float(np.clip(0.58 - 0.10 * storm, 0, 1)),
                float(np.clip(0.34 + 0.15 * storm, 0, 1)))
        sky_top = (float(0.40 - 0.25 * storm), float(0.45 - 0.18 * storm), float(0.52 + 0.22 * storm))
        sky_bot = (float(0.60 - 0.22 * storm), float(0.62 - 0.14 * storm), float(0.72 + 0.18 * storm))
        _draw_sky(ax, sky_top_col=sky_top, sky_bot_col=sky_bot,
                  sun_alpha=float(max(0, 0.65 - storm * 1.2)),
                  cloud_alpha=float(storm), frame=frame)
        rain_a = float(_sm(ts, 0.12, 0.30) * (1.0 - _sm(ts, 0.72, 0.94)))
        water_p = [float(_sm(ts, 0.28, 0.80))] * 3
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.5),
                     water_pools=water_p)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        if rain_a > 0.02:
            off = (frame * 1.5) % (_SKY_TOP - _HORIZON)
            ry_top = _HORIZON + ((_rng.uniform(0, 1, 80) * (_SKY_TOP - _HORIZON) - off) % (_SKY_TOP - _HORIZON))
            ry_bot = ry_top - _RL * 1.2
            ax.vlines(_RX, ry_bot, ry_top,
                      color="#A8D8F0", lw=0.8, alpha=float(rain_a * 0.82), zorder=30)
            grnd_ry = _rng.uniform(0.0, 1.5, 60)
            grnd_rx = _rng.uniform(-10, 10, 60)
            ax.vlines(grnd_rx, grnd_ry, grnd_ry + 0.14,
                      color="#A8D8F0", lw=0.7, alpha=float(rain_a * 0.50), zorder=15)
        flow_a = float(_sm(ts, 0.20, 0.55))
        if flow_a > 0.02:
            for b in _BUNDS:
                for side in [-0.55, 0.55]:
                    ax.annotate("",
                                xy=(b['cx'] + side * b['rx'] * 0.5, b['gy'] + b['ry'] * 0.3),
                                xytext=(b['cx'] + side * b['rx'] * 1.5, b['gy'] + b['ry'] * 1.8),
                                arrowprops=dict(arrowstyle="-|>", color="#5B9BD5",
                                                lw=1.4, alpha=float(flow_a * 0.75)))
        title_a = float(_sm(ts, 0.10, 0.28) * (1 - _sm(ts, 0.82, 0.96)))
        _add_scene_title(ax, "Rainfall Captured",
                         "Water flows downslope and collects inside the halfmoon bunds",
                         title_a)
        _add_caption(ax, "Each halfmoon captures ~3 m3 of runoff per year",
                     alpha=float(_sm(ts, 0.55, 0.72) * (1 - _sm(ts, 0.88, 0.98))))

    # ------------------------------------------------------------------
    # Scene 4  (450-629): Soil moisture rises, vegetation regenerates
    # ------------------------------------------------------------------
    elif scene == 3:
        ts = _st(frame, 3)
        bg_gr  = float(_sm(ts, 0.05, 0.90))
        veg_in = float(_sm(ts, 0.08, 0.88))
        water_fade = float(max(0.0, 1.0 - ts / 0.30))
        soil = (float(np.clip(0.60 - 0.28 * bg_gr, 0, 1)),
                float(np.clip(0.54 + 0.28 * bg_gr, 0, 1)),
                float(np.clip(0.30 - 0.05 * bg_gr, 0, 1)))
        sky_top = (float(0.35 + 0.30 * bg_gr), float(0.58 + 0.18 * bg_gr), float(0.72 + 0.20 * bg_gr))
        sky_bot = (float(0.55 + 0.22 * bg_gr), float(0.70 + 0.12 * bg_gr), float(0.80 + 0.14 * bg_gr))
        _draw_sky(ax, sky_top_col=sky_top, sky_bot_col=sky_bot,
                  sun_alpha=float(bg_gr * 0.55), cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.85),
                     water_pools=[float(water_fade * 0.45)] * 3,
                     green_frac=float(bg_gr * 0.60))
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=veg_in)
        title_a = float(_sm(ts, 0.10, 0.28) * (1 - _sm(ts, 0.82, 0.96)))
        _add_scene_title(ax, "Vegetation Regenerates",
                         "Soil moisture rises inside bunds -- grasses and shrubs regrow",
                         title_a)
        _add_caption(ax, "Vegetation cover increases 3-5x inside halfmoons within 2 years",
                     alpha=float(_sm(ts, 0.55, 0.72) * (1 - _sm(ts, 0.88, 0.98))))

    # ------------------------------------------------------------------
    # Scene 5  (630-779): Ecosystem returns
    # ------------------------------------------------------------------
    elif scene == 4:
        ts = _st(frame, 4)
        bird_a = float(_sm(ts, 0.00, 0.36))
        lstk_a = float(_sm(ts, 0.12, 0.56))
        psn_a  = float(_sm(ts, 0.22, 0.70))
        _draw_sky(ax, sky_top_col=(0.28, 0.60, 0.86), sky_bot_col=(0.55, 0.78, 0.94),
                  sun_alpha=0.65, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=(0.28, 0.56, 0.24), crack_alpha=0.0, green_frac=0.90)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=1.0)
        _draw_birds(ax, alpha=bird_a, frame=frame)
        _draw_livestock(ax, alpha=float(lstk_a * 0.88))
        _draw_people(ax, n_people=5, walk_offset=float(ts * 1.8), alpha=float(psn_a))
        title_a = float(_sm(ts, 0.10, 0.28) * (1 - _sm(ts, 0.82, 0.96)))
        _add_scene_title(ax, "Ecosystem Recovers",
                         "Birds, livestock and pastoralists return to restored land",
                         title_a)
        _add_caption(ax, "Restored halfmoon sites support 40-55% more vegetation cover",
                     alpha=float(_sm(ts, 0.55, 0.72) * (1 - _sm(ts, 0.88, 0.98))))

    # ------------------------------------------------------------------
    # Scene 6  (780-899): Restored landscape -- title card
    # ------------------------------------------------------------------
    elif scene == 5:
        ts = _st(frame, 5)
        soil = (float(0.25 + 0.03 * ts), float(0.58 + 0.05 * ts), 0.22)
        _draw_sky(ax, sky_top_col=(0.22, 0.55, 0.88), sky_bot_col=(0.50, 0.76, 0.96),
                  sun_alpha=0.70, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=0.0, green_frac=1.0)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=1.0)
        _draw_birds(ax, alpha=0.85, frame=frame)
        _draw_livestock(ax, alpha=0.90)
        fade_in  = float(_sm(ts, 0.08, 0.45))
        fade_out = float(1 - _sm(ts, 0.82, 0.98))
        card_a   = float(fade_in * fade_out)
        if card_a > 0.05:
            ax.text(0.50, 0.90, "Halfmoon Restoration",
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=17, fontweight='bold',
                    color='white', alpha=float(card_a),
                    bbox=dict(boxstyle='round,pad=0.45', facecolor='#00000099',
                              edgecolor='none'), zorder=40)
            ax.text(0.50, 0.80,
                    "Earthen bunds  ->  Water capture  ->  Vegetation recovery",
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=11, color='#DDFFDD',
                    alpha=float(card_a * 0.90), zorder=40)
            ax.text(0.50, 0.72,
                    "Somalia  |  Rangeland Restoration Programme",
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=9, color='#AAFFAA',
                    alpha=float(card_a * 0.80), zorder=40)


# ---------------------------------------------------------------------------
# Build and save animation as MP4
# ---------------------------------------------------------------------------
print("Rendering halfmoon video ...")
fig, ax = plt.subplots(figsize=(16, 8))
fig.patch.set_facecolor("#111111")
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)


def _animate(frame):
    if frame % 50 == 0:
        print(f"  frame {frame}/{N_FRAMES}")
    draw_frame(ax, frame)


anim = manimate.FuncAnimation(fig, _animate, frames=N_FRAMES, interval=1000 // FPS)

writer = manimate.FFMpegWriter(
    fps=FPS,
    codec="libx264",
    bitrate=2500,
    extra_args=["-pix_fmt", "yuv420p"],   # broad player compatibility
)
out_path = "figures/halfmoon_how_it_works.mp4"
anim.save(out_path, writer=writer, dpi=110)
plt.close(fig)

import os
size_mb = os.path.getsize(out_path) / 1e6
print(f"\nSaved  {out_path}  ({size_mb:.1f} MB)")
