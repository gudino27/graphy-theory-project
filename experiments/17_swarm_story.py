import sys
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba, to_rgba_array
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, Polygon, Rectangle, RegularPolygon
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import farthest_points
from swarm.repair import repair
from swarm.sim import Swarm, SwarmConfig, build_memory_code

OUT = ROOT / "results"
SEED, N, BANKS, FPS = 453, 220, 10, 15
W, H = 1.6, 0.9
PHASES = [("formation", 3), ("command", 5), ("power", 4), ("blast", 3), ("peel", 5), ("repair", 6), ("tree", 4)]

SCENES = {
    "space": dict(title="Open space: repairing a damaged satellite panel", bg="#0b1020", fg="#e8ecf5", muted="#8a93a8",
                  link="#3a4766", power="solar power", blast="Micrometeoroid strike", convert="captured debris (at most 2 bots' worth per spot)", cap=2,
                  task=(1.42, 0.62)),
    "medical": dict(title="Medical: sealing a tear in a blood-vessel wall", bg="#0d0406", fg="#f5e9ea", muted="#b39599",
                    link="#7fd0ff", power="body heat, blood flow and glucose", blast="Immune attack", convert="blood-plasma nutrients, never the vessel wall (at most 2 per spot)", cap=2,
                    task=(1.30, None)),
    "tool": dict(title="Small tool: fixing a cracked gear inside the housing", bg="#060809", fg="#e9eef0", muted="#9aa5ab",
                 link="#7fd0ff", power="induction coil", blast="Heat and metal shavings", convert="the housing, at most 1 bot's worth per spot so the tool isn't weakened", cap=1,
                 task=(None, None)),
}
C_BANK, C_REBUILT, C_RECOVER, C_LOST, C_CMD = "#eb6834", "#1baf7a", "#eda100", "#e34948", ["#4fa3ff", "#eb6834", "#1baf7a"]

# Centre line of the blood vessel at x
def vessel_mid(x):
    return 0.45 + 0.12 * np.sin(2 * np.pi * x / W)

def inside(scene, p):
    x, y = p[:, 0], p[:, 1]
    if scene == "space":
        return np.ones(len(p), bool)
    if scene == "medical":
        return np.abs(y - vessel_mid(x)) < 0.2
    r = np.hypot(x - 0.8, y - 0.45)
    return (r > 0.2) & (r < 0.43)

def place(scene, rng):
    pts = []
    while len(pts) < N:
        p = rng.random((400, 2)) * [W, H]
        pts.extend(p[inside(scene, p)])
    pos = np.array(pts[:N])
    area = inside(scene, rng.random((20000, 2)) * [W, H]).mean() * W * H
    r = np.sqrt(12.0 * area / (N * np.pi))
    return pos, r

# The scene's task point and the index of the bot nearest it
def task_bot(scene, pos):
    if scene == "space":
        t = np.array(SCENES[scene]["task"])
    elif scene == "medical":
        t = np.array([1.30, vessel_mid(1.30) + 0.19])
    else:
        t = np.array([0.8 + 0.22 * np.cos(0.6), 0.45 + 0.22 * np.sin(0.6)])
    return int(np.argmin(np.linalg.norm(pos - t, axis=1))), t

# Power each bot harvests from blood flow, body heat and glucose
def medical_sources(pos):
    d = np.abs(pos[:, 1] - vessel_mid(pos[:, 0]))
    return dict(heat=np.full(len(pos), 0.0015), flow=0.006 * np.clip(1 - (d / 0.2) ** 2, 0, 1), glucose=np.full(len(pos), 0.0015))

def recharge(scene, pos):
    if scene == "space":
        return 0.004 + 0.004 * (pos[:, 0] < 1.0)
    if scene == "medical":
        return sum(medical_sources(pos).values())
    return 0.002 + 0.012 * np.exp(-((pos[:, 1] - 0.0) / 0.25) ** 2)

def draw_backdrop(ax, scene, s, rng):
    if scene == "space":
        st = rng.random((260, 2)) * [W, H]
        ax.scatter(st[:, 0], st[:, 1], s=rng.random(260) * 2.5, c="#ffffff", alpha=0.35, lw=0, zorder=0)
        ax.add_patch(Circle((-0.05, 0.95), 0.18, color="#ffd27a", alpha=0.25, lw=0, zorder=0))
        panel = Rectangle((1.47, 0.48), 0.11, 0.28, color="#2f4f8a", alpha=0.9, zorder=1)
        ax.add_patch(panel)
        ax.plot([1.47, 1.58], [0.6, 0.66], color="#e34948", lw=2, zorder=2)
        ax.text(1.525, 0.45, "damaged\npanel", color=s["muted"], fontsize=8, ha="center", va="top")
    elif scene == "medical":
        draw_microscope(ax, s, rng)
    else:
        draw_inspection(ax, s, rng)

TEAR = (1.27, 1.33)
EXT = (-0.02, W + 0.02, -0.02, H + 0.02)

# Slope of the vessel wall at x, in degrees
def wall_angle(x):
    return np.degrees(np.arctan(0.12 * 2 * np.pi / W * np.cos(2 * np.pi * x / W)))

def draw_microscope(ax, s, rng):
    X, Y = np.meshgrid(np.linspace(EXT[0], EXT[1], 480), np.linspace(EXT[2], EXT[3], 270))
    norm = lambda a: (a - a.min()) / np.ptp(a)
    noise, grain = norm(gaussian_filter(rng.random(X.shape), 7)), norm(gaussian_filter(rng.random(X.shape), 1.5))
    d = np.abs(Y - vessel_mid(X))
    tissue, plasma = np.array([0.34, 0.09, 0.13]), np.array([0.17, 0.04, 0.06])
    img = np.where((d < 0.2)[..., None], plasma * (0.75 + 0.5 * noise[..., None]), tissue * (0.65 + 0.45 * noise[..., None] + 0.25 * grain[..., None]))
    img = img + np.exp(-((d - 0.205) / 0.014) ** 2)[..., None] * np.array([0.30, 0.09, 0.12])
    ax.imshow(np.clip(img, 0, 1), extent=EXT, origin="lower", zorder=0, interpolation="bilinear")
    for _ in range(70):
        x, y = rng.random() * W, rng.random() * H
        if abs(y - vessel_mid(x)) < 0.24:
            continue
        r = 0.025 + 0.02 * rng.random()
        ax.add_patch(Ellipse((x, y), r * 1.6, r, angle=rng.random() * 180, fc="#c46a78", alpha=0.18, lw=0, zorder=0.5))
        ax.add_patch(Circle((x, y), r * 0.22, fc="#5a1422", alpha=0.45, lw=0, zorder=0.6))
    for sgn in (1, -1):
        for x in np.arange(0.0, W + 0.04, 0.036):
            if sgn == 1 and TEAR[0] - 0.01 < x < TEAR[1] + 0.01:
                continue
            y = vessel_mid(x) + sgn * 0.205
            ax.add_patch(Ellipse((x, y), 0.042, 0.016, angle=wall_angle(x), fc="#d06a78", ec="#f0a0aa", lw=0.4, alpha=0.85, zorder=1))
            ax.add_patch(Ellipse((x, y), 0.012, 0.007, angle=wall_angle(x), fc="#6a1a2a", lw=0, zorder=1.1))
    tx = sum(TEAR) / 2; ty = vessel_mid(tx) + 0.205
    ax.add_patch(Circle((tx, ty), 0.05, fc="#ffd27a", alpha=0.12, lw=0, zorder=1, gid="tearglow"))
    for x0 in TEAR:
        ys = vessel_mid(x0) + 0.205 + np.array([-0.012, 0.0, 0.012])
        ax.plot(x0 + np.array([0.0, 0.006, -0.004]) * (1 if x0 == TEAR[0] else -1), ys, color="#ffd27a", lw=1.5, zorder=1.2, gid="tearedge")
    ax.text(tx, ty + 0.035, "tear", color=s["fg"], fontsize=9, ha="center", zorder=12)
    ax.text(0.10, vessel_mid(0.10) - 0.01, "blood flow  →", color=s["muted"], fontsize=9, ha="left", va="center", zorder=3)

TOOL_C, CRACK_ANG = np.array([0.8, 0.45]), 0.6
_norm = lambda a: (a - a.min()) / np.ptp(a)

def crack_points():
    r = np.linspace(0.193, 0.125, 9)
    jit = np.array([0, 0.006, -0.005, 0.007, -0.004, 0.005, -0.006, 0.003, 0])
    rad = np.array([np.cos(CRACK_ANG), np.sin(CRACK_ANG)]); perp = np.array([-rad[1], rad[0]])
    return TOOL_C + r[:, None] * rad + jit[:, None] * perp

def draw_inspection(ax, s, rng):
    X, Y = np.meshgrid(np.linspace(EXT[0], EXT[1], 560), np.linspace(EXT[2], EXT[3], 320))
    R = np.hypot(X - TOOL_C[0], Y - TOOL_C[1]); ang = np.arctan2(Y - TOOL_C[1], X - TOOL_C[0])
    lathe = _norm(gaussian_filter(rng.random(900), 1.2))[np.clip((R / 1.2 * 900).astype(int), 0, 899)]
    grain = _norm(gaussian_filter(rng.random(X.shape), 0.8))
    light = _norm(-(X - 0.3) - (Y - 0.9))
    housing = np.array([0.42, 0.45, 0.48]) * (0.5 + 0.25 * lathe + 0.1 * grain)[..., None] * (0.65 + 0.45 * light)[..., None]
    cavity = (np.array([0.09, 0.09, 0.085]) * (0.8 + 0.4 * grain)[..., None] + np.array([0.07, 0.045, 0.0]) * _norm(gaussian_filter(rng.random(X.shape), 14))[..., None])
    img = np.where((R < 0.44)[..., None], cavity, housing)
    img = img + (np.exp(-((R - 0.44) / 0.006) ** 2) * (0.2 + 0.35 * np.cos(ang - 2.4)))[..., None]
    ax.imshow(np.clip(img, 0, 1), extent=EXT, origin="lower", zorder=0, interpolation="bilinear")
    for a in (0.0, 0.5, -0.5, np.pi, np.pi - 0.5, np.pi + 0.5):
        b = TOOL_C + 0.52 * np.array([np.cos(a), np.sin(a)])
        ax.add_patch(Circle(b, 0.026, fc="#8d969c", ec="#30363a", lw=1.2, zorder=0.5))
        ax.add_patch(RegularPolygon(b, 6, radius=0.015, orientation=a, fc="#5b6368", ec="#30363a", lw=0.8, zorder=0.6))
    th = np.linspace(0, 2 * np.pi, 720)
    gr = 0.17 + 0.022 * np.clip(2 * np.sin(12 * th), 0, 1)
    gear = Polygon(np.c_[TOOL_C[0] + gr * np.cos(th), TOOL_C[1] + gr * np.sin(th)], fc="none", ec="#23282b", lw=1.5, zorder=1.3)
    ax.add_patch(gear)
    gx, gy = np.meshgrid(np.linspace(-0.2, 0.2, 240), np.linspace(-0.2, 0.2, 240))
    gb = 0.55 + 0.35 * _norm(-gx - gy) + 0.08 * _norm(gaussian_filter(rng.random(400), 1))[np.clip((np.hypot(gx, gy) / 0.2 * 399).astype(int), 0, 399)]
    gim = ax.imshow(np.clip(np.array([0.62, 0.66, 0.70]) * gb[..., None], 0, 1), origin="lower", zorder=1.2,
                    extent=(TOOL_C[0] - 0.2, TOOL_C[0] + 0.2, TOOL_C[1] - 0.2, TOOL_C[1] + 0.2), interpolation="bilinear")
    gim.set_clip_path(gear)
    for k in range(5):
        h = TOOL_C + 0.11 * np.array([np.cos(k * 2 * np.pi / 5 + 0.3), np.sin(k * 2 * np.pi / 5 + 0.3)])
        ax.add_patch(Circle(h, 0.026, fc="#141513", ec="#2b3134", lw=1.2, zorder=1.4))
    ax.add_patch(Circle(TOOL_C, 0.055, fc="#7d868c", ec="#3a4145", lw=1.2, zorder=1.4))
    ax.add_patch(Circle(TOOL_C, 0.024, fc="#0d0e0d", lw=0, zorder=1.5))
    cp = crack_points()
    ax.plot(cp[:, 0], cp[:, 1], color="#ff8a3d", lw=8, alpha=0.35, solid_capstyle="round", zorder=1.55, gid="crackglow")
    ax.plot(cp[:, 0], cp[:, 1], color="#0b0b0b", lw=2.2, zorder=1.6, gid="crackline")
    ax.text(*(TOOL_C + 0.26 * np.array([np.cos(CRACK_ANG + 0.25), np.sin(CRACK_ANG + 0.25)])), "crack", color=s["fg"], fontsize=9, ha="center", zorder=12)
    for x in np.arange(0.57, 1.04, 0.017):
        ax.add_patch(Ellipse((x, 0.0), 0.014, 0.034, fc="#b8692e", ec="#f0a565", lw=0.6, zorder=1.1))
    ax.text(0.8, 0.03, "induction coil", color=s["muted"], fontsize=8, ha="center", zorder=3)

def closeup_medical(zx, clip, rr):
    parts = [zx.imshow(np.clip(np.where(np.linspace(0, 1, 100)[:, None] > 0.58, 0.85, 0.45)[..., None] * np.array([0.34, 0.09, 0.13]) * (0.8 + 0.4 * rr.random((100, 100, 1))), 0, 1),
                       extent=(0, 1, 0, 1), origin="lower", interpolation="bicubic", zorder=0)]
    for x in (-0.02, 0.11, 0.24, 0.76, 0.89, 1.02):
        parts += [zx.add_patch(Ellipse((x, 0.56), 0.15, 0.11, fc="#d06a78", ec="#f0a0aa", lw=1.0, zorder=1)), zx.add_patch(Ellipse((x, 0.56), 0.045, 0.03, fc="#6a1a2a", lw=0, zorder=1.1))]
    new = []
    for x in (0.37, 0.50, 0.63):
        new += [zx.add_patch(Ellipse((x, 0.56), 0.14, 0.11, fc="#d06a78", ec="#f0a0aa", lw=1.0, zorder=2.5)), zx.add_patch(Ellipse((x, 0.56), 0.045, 0.03, fc="#6a1a2a", lw=0, zorder=2.6))]
    fill = [zx.add_patch(Rectangle((0.31, 0.505), 0, 0.11, zorder=2)) for _ in range(2)]
    th = [(rr.uniform(0.51, 0.61), rr.uniform(0.51, 0.61)) for _ in range(18)]
    threads = LineCollection([], colors="#bff4ff", linewidths=1.0, zorder=3); zx.add_collection(threads)
    start = np.c_[rr.uniform(0.15, 0.85, 26), rr.uniform(0.08, 0.35, 26)]
    end = np.c_[rr.uniform(0.33, 0.67, 26), rr.uniform(0.52, 0.6, 26)]
    glow = zx.scatter([], [], s=160, c="#7fe8ff", alpha=0.25, lw=0, zorder=4)
    dots = zx.scatter([], [], s=28, c="#e8fbff", lw=0, zorder=5)
    parts += new + fill + [threads, glow, dots]

    def update(k):
        g, st = min(1, k / 0.65), np.clip((k - 0.65) / 0.3, 0, 1)
        col = np.array(to_rgba("#7fe8ff")) * (1 - st) + np.array(to_rgba("#d06a78")) * st
        fill[0].set_width(0.19 * g); fill[1].set_x(0.69 - 0.19 * g); fill[1].set_width(0.19 * g)
        for r_ in fill:
            r_.set_facecolor(col); r_.set_alpha(0.85 * (1 - 0.6 * st))
        for e in new:
            e.set_alpha(st)
        threads.set_segments([[(0.31, a_), (0.31 + 0.38 * min(1, g * 1.2), b_)] for a_, b_ in th[:int(len(th) * min(1, g * 1.3))]])
        threads.set_alpha(0.8 * (1 - st))
        mv = np.clip(k / 0.55, 0, 1) ** 0.7
        bp = start + (end - start) * mv + rr.normal(0, 0.006 * (1 - mv), start.shape)
        dots.set_offsets(bp); glow.set_offsets(bp); dots.set_alpha(1 - 0.85 * st); glow.set_alpha(0.25 * (1 - st))
    return parts, update, "close-up: the tear"

def closeup_tool(zx, clip, rr):
    gx, gy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
    brush = _norm(gaussian_filter(rr.random((200, 200)), (0.6, 18)))
    img = np.array([0.60, 0.64, 0.68]) * (0.55 + 0.3 * _norm(-gx - gy) + 0.15 * brush)[..., None]
    parts = [zx.imshow(np.clip(img, 0, 1), extent=(0, 1, 0, 1), origin="lower", interpolation="bilinear", zorder=0)]
    xs = np.linspace(0.08, 0.92, 15)
    ys = 0.5 + np.array([0, 0.03, -0.02, 0.035, -0.015, 0.025, -0.03, 0.02, -0.01, 0.03, -0.025, 0.015, -0.02, 0.01, 0])
    cglow, = zx.plot(xs, ys, color="#ff8a3d", lw=14, alpha=0.35, solid_capstyle="round", zorder=1)
    crack, = zx.plot(xs, ys, color="#0a0a0a", lw=5, zorder=1.1)
    bead = [zx.plot([], [], lw=w, solid_capstyle="round", zorder=2 + i * 0.1)[0] for i, w in enumerate((18, 10, 4))]
    sparks = zx.scatter([], [], s=12, c="#fff2c8", lw=0, zorder=4)
    start = np.c_[rr.uniform(0.1, 0.9, 24), rr.uniform(0.05, 0.3, 24)]
    tgt = rr.integers(0, len(xs), 24); end = np.c_[xs[tgt], ys[tgt] - 0.06]
    glow = zx.scatter([], [], s=160, c="#7fe8ff", alpha=0.25, lw=0, zorder=4)
    dots = zx.scatter([], [], s=28, c="#e8fbff", lw=0, zorder=5)
    parts += [cglow, crack, sparks, glow, dots] + bead

    def update(k):
        g, st = min(1, k / 0.6), np.clip((k - 0.6) / 0.35, 0, 1)
        n = len(xs); m_ = max(1, int(np.ceil(g * n / 2)))
        segs = [(np.r_[xs[:m_]], np.r_[ys[:m_]]), (xs[n - m_:], ys[n - m_:])]
        X_ = np.r_[segs[0][0], np.nan, segs[1][0]]; Y_ = np.r_[segs[0][1], np.nan, segs[1][1]]
        hot = [np.array(to_rgba(c)) for c in ("#ff8a3d", "#ffb36b", "#fff2c8")]
        cool = [np.array(to_rgba(c)) for c in ("#3a4044", "#7f888e", "#b4bcc1")]
        for i, b in enumerate(bead):
            b.set_data(X_, Y_); b.set_color(hot[i] * (1 - st) + cool[i] * st)
            b.set_alpha([0.45 * (1 - st) + 0.9 * st, 0.95, 1.0][i])
        cglow.set_alpha(0.35 * (1 - g))
        if st < 1 and g > 0:
            fx = np.r_[xs[m_ - 1], xs[n - m_]][rr.integers(0, 2, 14)]
            sparks.set_offsets(np.c_[fx + rr.normal(0, 0.03, 14), 0.5 + rr.normal(0.04, 0.05, 14)]); sparks.set_alpha(1 - st)
        else:
            sparks.set_offsets(np.empty((0, 2)))
        mv = np.clip(k / 0.5, 0, 1) ** 0.7
        bp = start + (end - start) * mv + rr.normal(0, 0.006 * (1 - mv), start.shape)
        dots.set_offsets(bp); glow.set_offsets(bp); dots.set_alpha(1 - st); glow.set_alpha(0.25 * (1 - st))
    return parts, update, "close-up: the crack"

# Runs the model once for a scene: losses, peeling, repair and the new tree, for the video to draw
def run_model(scene, rng):
    pos, r = place(scene, rng)
    light = nx.Graph(); light.add_nodes_from(range(N))
    light.add_edges_from(cKDTree(pos).query_pairs(r))
    banks = farthest_points(pos, BANKS, rng)
    full = light.copy(); backbone = [(a, b) for i, a in enumerate(banks) for b in banks[i + 1:]]
    full.add_edges_from(backbone)
    cfg = SwarmConfig(n_bots=N)
    checks = build_memory_code(Swarm(cfg, pos, light, []), rng)
    checks += [(b, rng.choice(N, 6, replace=False)) for b in banks for _ in range(12)]
    truth = rng.integers(0, 2, N)

    tb, _ = task_bot(scene, pos)
    g_op = full.copy(); g_op.add_edges_from(("OP", b) for b in banks)
    paths = sorted(nx.node_disjoint_paths(g_op, "OP", tb), key=len)[:3]

    rate = recharge(scene, pos) * (0.6 + 0.8 * rng.random(N))
    power_dead = set(np.argsort(rate)[: int(0.08 * N)].tolist()) - set(banks[:2]) - {tb}
    centre = np.array([0.55, 0.5]) if scene != "tool" else np.array([0.8 - 0.3, 0.45])
    order = np.argsort(np.linalg.norm(pos - centre, axis=1))
    blast_dead = set(order[: int(0.25 * N)].tolist())
    dead = power_dead | blast_dead
    alive = set(range(N)) - dead

    surv = full.subgraph(alive); main = max(nx.connected_components(surv), key=len)
    known = np.array([v in main for v in range(N)])
    usable = [(cov, int(truth[cov].sum() & 1)) for h, cov in checks if h in main]
    value = np.where(known, truth, -1); passes = []
    while True:
        new = []
        for cov, bit in usable:
            miss = cov[~known[cov]]
            if len(miss) == 1:
                v = miss[0]; value[v] = (bit + value[cov[cov != v]].sum()) & 1; known[v] = True; new.append(int(v))
        if not new:
            break
        passes.append(new)
    assert (value[known] == truth[known]).all()

    cap, taken = SCENES[scene]["cap"], {}

    def source_cell(site):
        p = pos[site]
        if scene == "tool":
            d = p - [0.8, 0.45]; p = np.array([0.8, 0.45]) + 0.44 * d / np.linalg.norm(d)
        return (int(p[0] / 0.1), int(p[1] / 0.1))

    def convert_ok(site):
        c = source_cell(site)
        if taken.get(c, 0) >= cap:
            return False
        taken[c] = taken.get(c, 0) + 1
        return True

    present, salvage, rounds = set(alive), {d for d in dead if rng.random() < 0.5}, []
    for _ in range(12):
        built, n_rounds, _, used = repair(full, light, present, sorted(set(range(N)) - present), rng, set(), salvage, 0.35, 1, convert_ok)
        if n_rounds == 0:
            break
        rounds.append(built); present |= set(built); salvage -= set(built)

    gp = light.subgraph(present).copy()
    for u, v in gp.edges:
        gp[u][v]["w"] = float(np.sum((pos[u] - pos[v]) ** 2))
    mst = nx.minimum_spanning_tree(gp.subgraph(max(nx.connected_components(gp), key=len)), weight="w", algorithm="kruskal")
    gateway = min(mst, key=lambda v: np.linalg.norm(pos[v] - [0, H]))
    tree_order = nx.single_source_shortest_path_length(mst, gateway)

    return dict(pos=pos, r=r, light=light, banks=banks, backbone=backbone, paths=paths, tb=tb, rate=rate,
                power_dead=power_dead, blast_dead=blast_dead, centre=centre, blast_r=np.linalg.norm(pos[order[int(0.25 * N)]] - centre),
                known0=np.array([v in main for v in range(N)]), passes=passes, rounds=rounds, known_final=known,
                mst=mst, tree_order=tree_order, gateway=gateway, cap=cap, max_taken=max(taken.values(), default=0),
                converted=sum(taken.values()),
                sources={k: float(v.mean()) for k, v in medical_sources(pos).items()} if scene == "medical" else None)

def render(scene):
    s = SCENES[scene]
    rng = np.random.default_rng(SEED)
    m = run_model(scene, rng)
    pos, light = m["pos"], m["light"]
    phases = PHASES + ([("heal", 4)] if scene in ("medical", "tool") else [])
    frames, starts, t = sum(d for _, d in phases) * FPS, {}, 0
    for name, d in phases:
        starts[name] = (t, t + d * FPS); t += d * FPS

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=s["bg"])
    med, tool = scene == "medical", scene == "tool"
    styled = med or tool
    ax = fig.add_axes([0.0, 0.015, 0.845, 0.87] if styled else [0.01, 0.12, 0.74, 0.76])
    ax.set_xlim(-0.02, W + 0.02); ax.set_ylim(-0.02, H + 0.02)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor(s["bg"])
    draw_backdrop(ax, scene, s, np.random.default_rng(1))
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal")
    fig.text(0.015, 0.95, s["title"], color=s["fg"], fontsize=19, weight="bold", va="center")
    fig.text(0.015, 0.905, "The swarm as a graph: every frame comes from the project's model code", color=s["muted"], fontsize=11, va="center")
    caption = fig.text(0.015, 0.065, "", color=s["fg"], fontsize=13.5, va="center")
    hud = fig.add_axes([0.85, 0.05, 0.145, 0.83] if styled else [0.77, 0.12, 0.215, 0.76])
    hud.axis("off"); hud.set_xlim(0, 1); hud.set_ylim(0, 1)
    hfs, lfs = (10.5, 8.5) if styled else (12, 9.5)
    hud_txt = {k: hud.text(0.02, y, "", color=s["fg"], fontsize=hfs, va="top", family="monospace")
               for k, y in [("phase", 0.98), ("bots", 0.82), ("know", 0.71), ("power", 0.60), ("paths", 0.5 if styled else 0.49), ("harvest", 0.405 if styled else 0.42)]}
    if med:
        src = m["sources"]; tot = sum(src.values())
        sh = {k: f"{v / tot * 100:.0f}%" for k, v in src.items()}
        hud.text(0.02, 0.355, f"power from the body:\nflow {sh['flow']}  heat {sh['heat']}\nglucose {sh['glucose']}", color=s["muted"], fontsize=lfs, va="top", family="monospace")
    elif tool:
        hud.text(0.02, 0.355, "power: induction coil\nunder the housing", color=s["muted"], fontsize=lfs, va="top", family="monospace")
    legend = [("●", "#6fe0ff" if styled else "#4fa3ff", "bot (bright = powered)" if styled else "bot (brighter = more power)"), ("◆", C_BANK, "memory bank"), ("○", s["muted"], "destroyed"),
              ("●", C_RECOVER, "bit rebuilt by peeling"), ("●", C_REBUILT, "bot rebuilt"), ("×", C_LOST, "bit lost for good")]
    for i, (mk, c, lab) in enumerate(legend):
        ly = (0.245 - i * 0.045) if styled else (0.27 - i * 0.05)
        hud.text(0.02, ly, mk, color=c, fontsize=lfs + 3.5, va="center")
        hud.text(0.12, ly, lab, color=s["muted"], fontsize=lfs, va="center")
    op_xy = np.array([0.05, H - 0.02])
    ax.text(*op_xy, "MAIN\nBRAIN", color=s["fg"], fontsize=9, ha="center", va="center", weight="bold", bbox=dict(boxstyle="round,pad=0.35", fc="#2a3550", ec="#4fa3ff", lw=1.5), zorder=13)

    seg = lambda edges: [pos[[u, v]] for u, v in edges]
    links = LineCollection(seg(light.edges), colors=s["link"], linewidths=0.7 if styled else 0.8, alpha=0.3 if styled else 1, zorder=2); ax.add_collection(links)
    bb = LineCollection(seg(m["backbone"]), colors=C_BANK, linewidths=0.6, alpha=0.25, linestyles="dashed", zorder=2)
    ax.add_collection(bb)
    treec = LineCollection([], colors="#4fa3ff", linewidths=1.8, alpha=0.9, zorder=3); ax.add_collection(treec)
    path_lines = [ax.plot([], [], color=C_CMD[i], lw=2.4, alpha=0.9, zorder=4)[0] for i in range(3)]
    pulses = ax.scatter([], [], s=70, c=[], zorder=8, edgecolors="white", linewidths=0.8)
    is_bank = np.zeros(N, bool); is_bank[m["banks"]] = True
    bots = ax.scatter(pos[~is_bank, 0], pos[~is_bank, 1], s=26, zorder=5, linewidths=1.2)
    halo = ax.scatter(pos[~is_bank, 0], pos[~is_bank, 1], s=170, zorder=4.5, lw=0) if styled else None
    rr = np.random.default_rng(7)
    rbc, shav = [], None
    if med:
        for _ in range(34):
            off = (rr.random() - 0.5) * 0.32; sz = 0.032 + 0.01 * rr.random()
            outer = Ellipse((0, 0), sz, sz * 0.62, fc="#a51f33", alpha=0.75, lw=0, zorder=1.6)
            inner = Ellipse((0, 0), sz * 0.5, sz * 0.3, fc="#cf5563", alpha=0.75, lw=0, zorder=1.7)
            ax.add_patch(outer); ax.add_patch(inner)
            rbc.append((outer, inner, rr.random() * (W + 0.1), off, 0.0008 + 0.007 * (1 - (off / 0.2) ** 2), rr.random() * 6))
    if tool:
        sh_r, sh_a, sh_o = rr.uniform(0.23, 0.42, 40), rr.uniform(0, 2 * np.pi, 40), rr.uniform(0, np.pi, 40)
        shav = LineCollection([], colors="#d8dde2", linewidths=1.4, alpha=0.7, zorder=1.8); ax.add_collection(shav)
    seal = [ax.plot([], [], color=c, lw=w, alpha=al, solid_capstyle="round", zorder=4.2)[0]
            for c, w, al in [("#7fe8ff", 16, 0.18), ("#7fe8ff", 9, 0.35), ("#e8fbff", 4, 1.0)] for _ in range(2)] if styled else []
    sparks = ax.scatter([], [], s=18, c="#e8fbff", lw=0, zorder=4.3)
    byg = lambda g: [l_ for l_ in list(ax.lines) + list(ax.patches) if l_.get_gid() == g]
    glow_mark = byg("tearglow" if med else "crackglow")
    edge_mark = byg("tearedge" if med else "crackline")
    if styled:
        zx = ax.inset_axes([1.08, -0.005, 0.5, 0.5] if med else [1.2, 0.06, 0.42, 0.42], transform=ax.transData)
        zx.set_xlim(0, 1); zx.set_ylim(0, 1); zx.set_aspect("equal"); zx.axis("off")
        clip = Circle((0.5, 0.5), 0.48, transform=zx.transData)
        zparts, zupdate, zlabel = (closeup_medical if med else closeup_tool)(zx, clip, rr)
        for z_ in zparts:
            z_.set_clip_path(clip)
        ring = Circle((0.5, 0.5), 0.48, fill=False, ec="#7fe8ff", lw=2, zorder=6); zx.add_patch(ring)
        zparts += [ring, zx.text(0.5, 0.8, zlabel, color=s["fg"], fontsize=10, ha="center", zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc=(0, 0, 0, 0.35), lw=0))]
        site = (sum(TEAR) / 2, vessel_mid(sum(TEAR) / 2) + 0.2) if med else tuple(crack_points()[4])
        link = ConnectionPatch(site, (0.5, 0.98), "data", "data", axesA=ax, axesB=zx, color="#7fe8ff", lw=1.2, ls="--", alpha=0.8, zorder=11)
        fig.add_artist(link); zparts.append(link)
        for z_ in zparts:
            z_.set_visible(False)
        X, Y = np.meshgrid(np.linspace(EXT[0], EXT[1], 320), np.linspace(EXT[2], EXT[3], 180))
        rn = np.hypot((X - W / 2) / (W / 2 + 0.03), (Y - H / 2) / (H / 2 + 0.03))
        vig = np.zeros(X.shape + (4,)); vig[..., :3] = to_rgba(s["bg"])[:3]
        vig[..., 3] = 0.88 * np.clip((rn - 0.82) / 0.22, 0, 1) ** 1.5
        ax.imshow(vig, extent=EXT, origin="lower", zorder=10, interpolation="bilinear")
        ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal")
    seal_from = None
    bank_sc = ax.scatter(pos[is_bank, 0], pos[is_bank, 1], s=90, marker="D", c=C_BANK, edgecolors="white", lw=0.8, zorder=6)
    lost_sc = ax.scatter([], [], s=60, marker="x", c=C_LOST, lw=2, zorder=7)
    blast = Circle(m["centre"], 0.0, color="#ffd27a", alpha=0.0, zorder=7); ax.add_patch(blast)
    idx = np.flatnonzero(~is_bank)

    energy = np.full(N, 0.9); alive = np.ones(N, bool); rebuilt = np.zeros(N, bool)
    recovered = np.zeros(N, bool); known = np.ones(N, bool)
    peel_frames = np.linspace(*starts["peel"], len(m["passes"]) + 1).astype(int)
    rep_frames = np.linspace(starts["repair"][0], starts["repair"][1] - FPS, len(m["rounds"]) + 1).astype(int)
    cmd_paths = [np.array([op_xy] + [pos[v] for v in p[1:]]) for p in m["paths"]]
    out = OUT / f"17_story_{scene}.mp4"
    writer = FFMpegWriter(fps=FPS, bitrate=2400, metadata={"title": s["title"]})
    poster_frame = starts["peel"][1] - 2
    with writer.saving(fig, str(out), dpi=100):
        for f in range(frames):
            phase = next(n for n, (a, b) in starts.items() if a <= f < b)
            a, b = starts[phase]; u = (f - a) / max(b - a - 1, 1)
            if phase in ("command", "power"):
                energy = np.clip(energy - 0.006 + m["rate"], 0, 1)
            if phase == "power":
                for v in m["power_dead"]:
                    energy[v] = max(0.0, energy[v] - 0.03)
                    if energy[v] == 0 and alive[v]:
                        alive[v] = False; known[v] = False
            if phase == "blast":
                blast.set_radius(m["blast_r"] * min(1, 2 * u)); blast.set_alpha(0.45 * (1 - u))
                if u > 0.25:
                    for v in m["blast_dead"]:
                        alive[v] = False; known[v] = False
                    for v in m["power_dead"]:
                        alive[v] = False; known[v] = False
                    known &= m["known0"] | recovered
                    links.set_segments(seg([(p_, q) for p_, q in light.edges if alive[p_] and alive[q]]))
            if phase == "peel":
                known[:] = m["known0"]
                for i, fr in enumerate(peel_frames[1:]):
                    if f >= fr - 1:
                        known[m["passes"][i]] = True; recovered[m["passes"][i]] = True
            if phase == "repair":
                for i, fr in enumerate(rep_frames[1:]):
                    if f >= fr:
                        for v in m["rounds"][i]:
                            if not alive[v]:
                                alive[v] = True; rebuilt[v] = True; energy[v] = 0.6
                links.set_segments(seg([(p_, q) for p_, q in light.edges if alive[p_] and alive[q]]))
            if phase == "tree":
                reach = int(u * 1.1 * max(m["tree_order"].values()))
                treec.set_segments(seg([(p_, q) for p_, q in m["mst"].edges if m["tree_order"][p_] <= reach and m["tree_order"][q] <= reach]))
                if styled and seal_from is None and m["tree_order"].get(m["tb"], 1e9) <= reach:
                    seal_from = f
            for outer, inner, x0, off, v, ph in rbc:
                x = (x0 + v * f) % (W + 0.1) - 0.05; y = vessel_mid(x) + off; a = wall_angle(x) + 12 * np.sin(ph + f / 9)
                outer.set_center((x, y)); inner.set_center((x, y)); outer.set_angle(a); inner.set_angle(a)
            if shav is not None:
                aa = sh_a + 0.004 * f; cc = TOOL_C + sh_r[:, None] * np.c_[np.cos(aa), np.sin(aa)]
                dd = 0.009 * np.c_[np.cos(sh_o + aa), np.sin(sh_o + aa)]
                shav.set_segments(np.stack([cc - dd, cc + dd], axis=1))
            if seal_from is not None:
                k = (f - seal_from) / (frames - FPS - seal_from)
                grow, settle = min(1, k / 0.7), np.clip((k - 0.7) / 0.3, 0, 1)
                if med:
                    path = np.c_[np.linspace(TEAR[0] - 0.01, TEAR[1] + 0.01, 41), np.zeros(41)]
                    path[:, 1] = vessel_mid(path[:, 0]) + 0.205
                    hot, cool = ("#7fe8ff", "#7fe8ff", "#e8fbff"), ("#d06a78",) * 3
                else:
                    cp = crack_points(); tt = np.linspace(0, len(cp) - 1, 41)
                    path = np.c_[np.interp(tt, np.arange(len(cp)), cp[:, 0]), np.interp(tt, np.arange(len(cp)), cp[:, 1])]
                    hot, cool = ("#ff8a3d", "#ffb36b", "#fff2c8"), ("#3a4044", "#7f888e", "#b4bcc1")
                mk = max(1, int(np.ceil(grow * len(path) / 2)))
                halves = [path[:mk], path[len(path) - mk:]]
                for j, hp in enumerate(halves):
                    for layer in range(3):
                        ln = seal[layer * 2 + j]; ln.set_data(hp[:, 0], hp[:, 1])
                        ln.set_color(np.array(to_rgba(hot[layer])) * (1 - settle) + np.array(to_rgba(cool[layer])) * settle)
                        ln.set_alpha([0.18, 0.35, 1.0][layer] * (1 - 0.8 * settle) if (layer < 2 and med) else ([0.3, 0.6, 1.0][layer] if tool else 1.0))
                if settle < 1:
                    fr_ = np.array([halves[0][-1], halves[1][0]])[rr.integers(0, 2, 10)]
                    sparks.set_offsets(fr_ + rr.normal(0, 0.01, (10, 2))); sparks.set_alpha(0.9 * (1 - settle))
                    sparks.set_color("#e8fbff" if med else "#fff2c8")
                else:
                    sparks.set_offsets(np.empty((0, 2)))
                for g_ in glow_mark:
                    g_.set_alpha((0.12 if med else 0.35) * (1 - grow))
                if phase == "heal":
                    for l_ in edge_mark:
                        l_.set_alpha(1 - np.clip((u - 0.65) / 0.3, 0, 1))
            if phase == "heal":
                for z_ in zparts:
                    z_.set_visible(True)
                zupdate(u)
            pts, cols = [], []
            if phase == "command":
                for i, P in enumerate(cmd_paths):
                    k = min(int(u * 1.25 * len(P)), len(P) - 1)
                    path_lines[i].set_data(P[: k + 1, 0], P[: k + 1, 1])
                    pts.append(P[k]); cols.append(C_CMD[i])
            elif phase == "power" and u < 0.1:
                for ln in path_lines:
                    ln.set_data([], [])
            pulses.set_offsets(np.array(pts) if pts else np.empty((0, 2))); pulses.set_color(cols if cols else [])
            fc, ec = [], []
            for v in idx:
                if not alive[v] and recovered[v]:
                    fc.append(C_RECOVER); ec.append(C_RECOVER)
                elif not alive[v]:
                    fc.append((0, 0, 0, 0)); ec.append(s["muted"])
                elif rebuilt[v]:
                    fc.append(C_REBUILT); ec.append(C_REBUILT)
                else:
                    e = energy[v]
                    fc.append((0.42 * e + 0.15, 0.88 * e + 0.12, 1.0 * e + 0.2 * (1 - e), 1) if styled else (0.31 * e + 0.15, 0.64 * e + 0.15, 1.0 * e + 0.2 * (1 - e), 1))
                    ec.append("white" if v == m["tb"] else (0, 0, 0, 0))
            bots.set_facecolors(fc); bots.set_edgecolors(ec)
            if styled:
                hc = to_rgba_array(fc); hc[:, 3] *= 0.22; halo.set_facecolors(hc)
            bank_sc.set_alpha([1.0 if alive[v] else 0.15 for v in m["banks"]])
            lostpts = [pos[v] for v in range(N) if phase in ("peel", "repair", "tree", "heal") and not known[v] and f >= peel_frames[-1] - 1]
            lost_sc.set_offsets(np.array(lostpts) if lostpts else np.empty((0, 2)))
            cap = {"formation": "Bots are vertices; light links (range r) are edges, a random geometric graph. "
                                "◆ Memory banks also share long-range links.",
                   "command": "The main brain splits each command into 3 XOR pieces on 3 paths that share no bot "
                              "(Menger): a spy must sit on all 3 to read it.",
                   "power": f"Working drains power ({s['power']}). Bots with the weakest supply run out and die: "
                            "scattered losses.",
                   "blast": f"{s['blast']}: a whole region destroyed at once, the worst case for local checks.",
                   "peel": "Peeling: any check with exactly ONE missing bit rebuilds it. Banks far away hold checks "
                           "over the lost region.",
                   "repair": f"Self-repair ring by ring from the edge (BFS layers): salvaged parts, then "
                             f"{s['convert']}.",
                   "heal": "The bots at the tear knit a patch in from both edges until the wall is closed: the vessel is sealed.",
                   "tree": "Kruskal rebuilds the least-energy broadcast tree; the next command reaches every bot"
                           + (", and the bots at the tear seal it." if med else ".")}[phase]
            if med and phase == "power":
                cap = ("Power comes from the body: blood flow (fastest mid-vessel, zero at the wall), body heat and "
                       "glucose. Bots hugging the wall get the least and run out first: scattered losses.")
            caption.set_text("" if styled else textwrap.fill(cap, 115))
            n_alive = alive.sum()
            hud_txt["phase"].set_text(f"{['Formation', 'Command', 'Power', 'Regional loss', 'Peeling', 'Self-repair', 'New tree', 'Healing' if med else 'Welding'][list(starts).index(phase)]}")
            hud_txt["bots"].set_text(f"bots working\n  {n_alive:3d} / {N}")
            hud_txt["know"].set_text(f"knowledge kept\n  {known.mean() * 100:5.1f}%")
            hud_txt["power"].set_text(f"average power\n  {energy[alive].mean() * 100:5.1f}%")
            hud_txt["paths"].set_text("3 disjoint paths\n  to the task" if styled else "paths to task: 3 (disjoint)")
            hud_txt["harvest"].set_text((f"material/spot ≤ {m['cap']}" if styled else f"material per spot ≤ {m['cap']}") if phase in ("repair", "tree", "heal") else "")
            writer.grab_frame(facecolor=s["bg"])
            if f == poster_frame:
                fig.savefig(OUT / f"17_story_{scene}.png", dpi=150, facecolor=s["bg"])
    plt.close(fig)
    print(f"{scene}: {len(m['passes'])} peeling passes, {len(m['rounds'])} repair rounds, knowledge after peeling "
          f"{m['known_final'].mean() * 100:.1f}% (start of peeling {m['known0'].mean() * 100:.1f}%), "
          f"rebuilt {sum(len(r_) for r_ in m['rounds'])} of {len(m['power_dead'] | m['blast_dead'])} bots "
          f"({m['converted']} by conversion, most taken from one spot {m['max_taken']} <= cap {m['cap']}) -> {out}"
          + (f"; power-dead {len(m['power_dead'])}, mean d from axis of power-dead "
             f"{np.abs(m['pos'][list(m['power_dead']), 1] - vessel_mid(m['pos'][list(m['power_dead']), 0])).mean():.3f}"
             f" vs all {np.abs(m['pos'][:, 1] - vessel_mid(m['pos'][:, 0])).mean():.3f}" if scene == "medical" else ""))

if __name__ == "__main__":
    for sc in (sys.argv[1:] or list(SCENES)):
        render(sc)