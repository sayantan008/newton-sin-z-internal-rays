import os
import sys
from fractions import Fraction as Fr

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsin
from nsin import f, h, h_inv, G, ray, leaves, in_cantor, cantor_fn, in_U0, XS, T1, X1, PI

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)

BASIN = r"\mathcal{U}"
CM = dict(math_fontfamily="cm")

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
HAIR, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
U0_FILL, OTHER_FILL = "#b7d3f6", "#efeeea"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.labelcolor": INK2, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 2400,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name, dpi=2400):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=min(dpi, 2400))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=dpi)
    plt.close(fig)
    print("wrote", name)


def frac(q):
    q = Fr(q)
    return "0" if q == 0 else ("%d/%d" % (q.numerator, q.denominator))


def basin_image(ax, xlim, ylim, nx, maxit=400):
    ny = int(round(nx * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
    x = np.linspace(xlim[0], xlim[1], nx)
    y = np.linspace(ylim[0], ylim[1], ny)
    X, Y = np.meshgrid(x, y)
    M = in_U0(X + 1j * Y, maxit=maxit)
    ax.imshow(M, extent=[xlim[0], xlim[1], ylim[0], ylim[1]], origin="lower", aspect="equal",
              cmap=ListedColormap([OTHER_FILL, U0_FILL]), vmin=0, vmax=1, interpolation="nearest",
              rasterized=True, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    return M


def leaf_class(a, b):
    if (a, b) == (Fr(0), Fr(1, 2)):
        return "inf"
    if b <= Fr(1, 2) and in_cantor(2 * a) and in_cantor(2 * b):
        return "R0"
    if a >= Fr(1, 2) and in_cantor(2 * a - 1) and in_cantor(2 * b - 1):
        return "Rm"
    return "in"


CLASS_COL = {"inf": INK, "R0": ORANGE, "Rm": AQUA, "in": BLUE}


def P(theta):
    return -1j * np.exp(2j * PI * float(theta))


def geodesic(a, b, n=80):
    pa, pb = P(a), P(b)
    d = PI * float(b - a)
    if abs(d - PI / 2) < 1e-12:
        return np.array([pa, pb])
    mid = np.exp(1j * (2 * PI * float(a + b) / 2 - PI / 2))
    c = mid / np.cos(d)
    p, q = pa - c, pb - c
    dl = np.angle(q / p)
    return c + p * np.exp(1j * np.linspace(0, 1, n) * dl)


def figure_lamination():
    fig = plt.figure(figsize=(7.2, 4.15))
    axa = fig.add_axes([0.015, 0.125, 0.50, 0.79])
    axb = fig.add_axes([0.588, 0.172, 0.40, 0.742])

    t = np.linspace(0, 2 * PI, 600)
    axa.plot(np.cos(t), np.sin(t), color=MUTED, lw=0.7, zorder=1)
    lw = {0: 1.3, 1: 1.3, 2: 1.05, 3: 0.8, 4: 0.6, 5: 0.45, 6: 0.35}
    for n in range(6, -1, -1):
        for (a, b) in leaves(n):
            g = geodesic(a, b)
            axa.plot(g.real, g.imag, color=CLASS_COL[leaf_class(a, b)], lw=lw[n],
                     solid_capstyle="round", zorder=3 + (6 - n))
    for k in range(18):
        th = Fr(k, 18)
        p = P(th)
        axa.plot([p.real, 1.035 * p.real], [p.imag, 1.035 * p.imag], color=INK2, lw=0.6, zorder=2)
        axa.text(1.125 * p.real, 1.11 * p.imag, frac(th), ha="center", va="center", fontsize=7)
    for th, lab in ((Fr(1, 4), "1/4"), (Fr(3, 4), "3/4")):
        p = P(th)
        axa.plot([p.real], [p.imag], "o", ms=3.2, mfc="white", mec=INK2, mew=0.7, zorder=20)
        axa.text(1.125 * p.real, 0.0, lab, ha="center", va="center", fontsize=7, color=MUTED)
    axa.set_aspect("equal")
    axa.set_xlim(-1.24, 1.24)
    axa.set_ylim(-1.2, 1.2)
    axa.axis("off")
    axa.set_title("(a) leaves of levels 0 to 6", pad=2)
    handles = [Line2D([], [], color=INK, lw=1.4, label=r"$\{0,\,1/2\}$: both rays land at $\infty$"),
               Line2D([], [], color=ORANGE, lw=1.4, label=r"both rays land on the line Re $z=\pi/2$"),
               Line2D([], [], color=AQUA, lw=1.4, label=r"both rays land on the line Re $z=-\pi/2$"),
               Line2D([], [], color=BLUE, lw=1.4, label=r"both rays land in the strip $|$Re $z|<\pi/2$")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=2,
               handlelength=1.8, columnspacing=1.6, labelspacing=0.35)

    xlim, ylim = (-2.45, 2.45), (-2.62, 2.62)
    basin_image(axb, xlim, ylim, 6600)
    for n in range(3, -1, -1):
        for (a, b) in leaves(n):
            col = CLASS_COL[leaf_class(a, b)]
            for th in (a, b):
                r = ray(th)
                axb.plot(r.real, r.imag, color=col, lw=0.75 if n else 1.0, zorder=3 + (3 - n))
            if n:
                e = ray(a)[-1]
                axb.plot([e.real], [e.imag], "o", ms=2.6, mfc="white", mec=INK, mew=0.6, zorder=12)
    lab = dict(fontsize=7, zorder=15, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axb.text(PI / 2 + 0.07, 0.0, r"$\pi/2$", ha="left", va="center", **lab)
    axb.text(PI / 2 + 0.07, T1, r"$\pi/2+it_1$", ha="left", va="center", **lab)
    axb.text(-PI / 2 - 0.07, 0.0, r"$-\pi/2$", ha="right", va="center", **lab)
    axb.text(0.06, 2.36, r"$R(1/2)$", ha="left", va="center", **lab)
    axb.text(0.06, -2.36, r"$R(0)$", ha="left", va="center", **lab)
    axb.set_xticks([-PI / 2, 0, PI / 2])
    axb.set_xticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
    axb.set_xlabel(r"Re $z$", labelpad=1)
    axb.set_ylabel(r"Im $z$", labelpad=1)
    axb.set_title("(b) the rays of the leaves of levels 0 to 3", pad=4)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    save(fig, "fig_lamination")


def figure_boundary_dynamics():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.75))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.17, top=0.9, wspace=0.36)
    L = 4.2

    for sgn in (1, -1):
        t = sgn * np.concatenate([np.logspace(-2.2, 0, 300), np.linspace(1, 6, 300)[1:]])
        a1.plot(t, h(t), color=BLUE, lw=1.5, zorder=4)
    a1.plot([-L, L], [-L, L], color=AXIS, lw=0.7, zorder=1)
    a1.axhline(0, color=AXIS, lw=0.7, zorder=1)
    a1.axvline(0, color=AXIS, lw=0.7, zorder=1)
    gen = [np.array([0.0])]
    for n in range(1, 5):
        gen.append(np.concatenate([h_inv(gen[-1], 1), h_inv(gen[-1], -1)]))
    ms = {0: 5.0, 1: 4.2, 2: 3.4, 3: 2.7, 4: 2.1}
    for n in range(4, -1, -1):
        g = gen[n][np.abs(gen[n]) < L]
        a1.plot(g, 0 * g, "o", ms=ms[n], mfc=ORANGE if n else "white", mec=INK if n == 0 else "white",
                mew=0.8 if n == 0 else 0.4, zorder=6 + (4 - n), clip_on=False)
    a1.annotate(r"$t_1$", (T1, 0), (T1 + 0.1, -0.85), fontsize=7.5, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    a1.annotate(r"$-t_1$", (-T1, 0), (-T1 - 0.1, 0.75), fontsize=7.5, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    a1.text(4.0, -3.5, r"$h(t)=t-\coth t$", fontsize=7.5, ha="right")
    a1.text(2.7, 3.35, r"$y=t$", fontsize=7, color=MUTED, rotation=45, ha="center", va="center")
    a1.set_xlim(-L, L)
    a1.set_ylim(-L, L)
    a1.set_xticks([-4, -2, 0, 2, 4])
    a1.set_yticks([-4, -2, 0, 2, 4])
    a1.set_xlabel(r"$t$   (the point $\pi/2+it$)", labelpad=1)
    a1.set_ylabel(r"$h(t)$", labelpad=0)
    a1.set_title(r"(a) $f$ on the line Re $z=\pi/2$", pad=4)

    x = np.linspace(0.0015, 0.9985, 3000)
    a2.plot(x, nsin.H_conj(x), color=BLUE, lw=1.5, zorder=4)
    a2.axhline(0, color=AXIS, lw=0.7, zorder=1)
    for n in range(1, 5):
        xs = [Fr(k, 2 ** n) for k in range(1, 2 ** n, 2)]
        ys = [nsin.H_conj_exact(q) for q in xs]
        a2.plot([float(q) for q in xs], ys, "o", ms=ms[n - 1], mfc=ORANGE if n > 1 else "white",
                mec=INK if n == 1 else "white", mew=0.8 if n == 1 else 0.4, zorder=10 - n)
    a2.set_xlim(0, 1)
    a2.set_ylim(-L, L)
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a2.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
    a2.set_yticks([-4, -2, 0, 2, 4])
    a2.text(0.27, -T1 - 0.1, r"$-t_1$", fontsize=7.5, ha="left", va="top")
    a2.text(0.73, T1 + 0.1, r"$t_1$", fontsize=7.5, ha="right", va="bottom")
    a2.set_xlabel(r"$x\in\mathbb{T}$   (doubling map $x\mapsto 2x$)", labelpad=1)
    a2.set_ylabel(r"Im $H(x)$", labelpad=0)
    a2.set_title(r"(b) the conjugacy $H$ of Corollary 2.4", pad=4)

    a3.axhline(0, color=AXIS, lw=0.7, zorder=1)
    lwl = {1: 2.2, 2: 1.8, 3: 1.4, 4: 1.1, 5: 0.9, 6: 0.7, 7: 0.6, 8: 0.5, 9: 0.5}
    pts_x, pts_y = [], []
    for n in range(1, 10):
        for (a, b) in leaves(n):
            if leaf_class(a, b) != "R0":
                continue
            kap = Fr(cantor_fn(np.array([float(2 * a)]))[0]).limit_denominator(2 ** n)
            y = nsin.H_conj_exact(kap)
            if abs(y) < L:
                a3.plot([float(a), float(b)], [y, y], color=ORANGE, lw=lwl[n], solid_capstyle="butt",
                        zorder=4)
                pts_x += [float(a), float(b)]
                pts_y += [y, y]
    a3.plot(pts_x, pts_y, ".", ms=1.3, color=INK, zorder=6)
    a3.set_xlim(0, 0.5)
    a3.set_ylim(-L, L)
    tk = [Fr(0), Fr(1, 18), Fr(1, 9), Fr(1, 6), Fr(1, 3), Fr(7, 18), Fr(4, 9), Fr(1, 2)]
    a3.set_xticks([float(q) for q in tk])
    a3.set_xticklabels([frac(q) for q in tk], fontsize=6.3)
    a3.set_yticks([-4, -2, 0, 2, 4])
    a3.text(0.25, 0.2, r"pole $\pi/2$", fontsize=7, ha="center", va="bottom")
    a3.text(0.25, -0.22, "length 1/6", fontsize=6.5, ha="center", va="top", color=INK2)
    a3.text(float(Fr(5, 12)), T1 - 0.2, r"$t_1$", fontsize=7.5, ha="center", va="top")
    a3.text(float(Fr(1, 12)), -T1 + 0.17, r"$-t_1$", fontsize=7.5, ha="center", va="bottom")
    a3.set_xlabel(r"angle $\theta\in\frac{1}{2}C$", labelpad=1)
    a3.set_ylabel(r"Im $\varphi(\theta)$", labelpad=0)
    a3.set_title(r"(c) landing points on Re $z=\pi/2$", pad=4)
    for ax in (a1, a2, a3):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    save(fig, "fig_boundary_dynamics")


def figure_largest_disc():
    fig = plt.figure(figsize=(7.2, 3.05))
    axa = fig.add_axes([0.06, 0.13, 0.43, 0.78])
    axb = fig.add_axes([0.575, 0.13, 0.41, 0.78])
    lab = dict(fontsize=7.5, zorder=15, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    xlim, ylim = (-1.78, 1.78), (-1.5, 1.5)
    basin_image(axa, xlim, ylim, 6600)
    t = np.linspace(0, 2 * PI, 800)
    axa.plot(XS * np.cos(t), XS * np.sin(t), color=INK, lw=1.0, zorder=5)
    axa.plot([0], [0], "o", ms=3, color=INK, zorder=6)
    axa.plot([XS, -XS], [0, 0], "o", ms=4, mfc="white", mec=INK, mew=0.8, zorder=7)
    axa.plot([PI / 2, -PI / 2], [0, 0], "x", ms=4.5, color=INK, mew=1.0, zorder=7)
    axa.text(0.06, 0.1, "0", **lab)
    axa.text(XS - 0.08, 0.14, r"$x^{*}$", ha="right", **lab)
    axa.text(-XS + 0.08, 0.14, r"$-x^{*}$", ha="left", **lab)
    axa.text(0, -0.75, r"$D(0,x^{*})$", ha="center", **lab)
    axa.text(0, 1.3, r"$%s_0$" % BASIN, ha="center", **dict(lab, **CM))
    axa.text(PI / 2, -0.17, r"$\pi/2$", ha="center", va="top", **lab)
    axa.text(-PI / 2, -0.17, r"$-\pi/2$", ha="center", va="top", **lab)
    axa.set_xlabel(r"Re $z$", labelpad=1)
    axa.set_ylabel(r"Im $z$", labelpad=1)
    axa.set_title(r"(a) the disc $D(0,x^{*})$", pad=4)

    xlim, ylim = (1.095, 1.265), (-0.068, 0.068)
    basin_image(axb, xlim, ylim, 7800, maxit=1500)
    th = np.linspace(-0.07, 0.07, 400)
    axb.plot(XS * np.cos(th), XS * np.sin(th), color=INK, lw=1.0, zorder=5)
    axb.plot([XS, X1], [0, 0], "o", ms=4, mfc="white", mec=INK, mew=0.8, zorder=7)
    axb.text(XS - 0.004, 0.008, r"$x^{*}$", ha="right", **lab)
    axb.text(X1 + 0.001, 0.011, r"$x_1$", ha="left", **lab)
    axb.text(1.118, -0.05, r"$D(0,x^{*})$", ha="center", **lab)
    axb.text(1.215, 0.05, r"$%s_0$" % BASIN, ha="center", **dict(lab, **CM))
    axb.set_xticks([1.10, 1.15, 1.20, 1.25])
    axb.set_yticks([-0.05, 0, 0.05])
    axb.set_xlabel(r"Re $z$", labelpad=1)
    axb.set_ylabel(r"Im $z$", labelpad=1)
    axb.set_title(r"(b) zoom at $x^{*}$", pad=4)
    save(fig, "fig_largest_disc")


def figure_quarter_strip():
    fig = plt.figure(figsize=(7.2, 3.55))
    axa = fig.add_axes([0.07, 0.12, 0.27, 0.8])
    axb = fig.add_axes([0.46, 0.12, 0.52, 0.8])
    Y = 3.3
    hor = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    ver = [PI / 8, PI / 4, 3 * PI / 8]
    xs = np.linspace(0, PI / 2, 400)[1:-1]
    ys = np.concatenate([np.logspace(-4, 0, 200), np.linspace(1, 60, 1500)[1:]])
    GH, GV = "#a7a6a2", "#a7a6a2"

    TINT = "#f1f0ec"
    axa.add_patch(Polygon([[0, 0], [PI / 2, 0], [PI / 2, Y], [0, Y]], closed=True, fc=TINT, ec="none",
                          zorder=0))
    for c in hor:
        axa.plot(xs, c + 0 * xs, color=GH, lw=0.6, zorder=2)
    for c in ver:
        axa.plot(c + 0 * ys, ys, color=GV, lw=0.6, ls=(0, (4, 2)), zorder=2)
    axa.plot([0, PI / 2], [0, 0], color=INK, lw=1.8, zorder=5, solid_capstyle="butt")
    axa.plot([0, 0], [0, Y], color=BLUE, lw=1.8, zorder=5, solid_capstyle="butt")
    axa.plot([PI / 2, PI / 2], [0, Y], color=ORANGE, lw=1.8, zorder=5, solid_capstyle="butt")
    axa.plot([PI / 2], [0], "x", ms=6, color=INK, mew=1.3, zorder=8, clip_on=False)
    axa.plot([0], [0], "o", ms=4, color=INK, zorder=8, clip_on=False)
    axa.plot([PI / 2], [T1], "o", ms=4.2, mfc="white", mec=INK, mew=0.9, zorder=8, clip_on=False)
    axa.text(PI / 2 + 0.07, T1, r"$\pi/2+it_1$", fontsize=7.5, ha="left", va="center")
    axa.text(PI / 2 + 0.07, 0.0, r"pole $\pi/2$", fontsize=7.5, ha="left", va="center")
    axa.text(PI / 4, 2.25, r"$Q$", fontsize=11, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.2", fc=TINT, ec="none"))
    axa.set_xlim(-0.12, PI / 2 + 0.12)
    axa.set_ylim(-0.12, Y)
    axa.set_aspect("equal")
    axa.set_xticks([0, PI / 4, PI / 2])
    axa.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$"])
    axa.set_yticks([0, 1, 2, 3])
    axa.set_xlabel(r"Re $z$", labelpad=1)
    axa.set_ylabel(r"Im $z$", labelpad=1)
    axa.set_title(r"(a) the quarter-strip $Q$", pad=4)
    for s in ("top", "right", "left", "bottom"):
        axa.spines[s].set_visible(False)

    xl, yl = (-4.3, PI / 2 + 0.55), (-3.6, 3.3)
    axb.add_patch(Polygon([[xl[0], yl[0]], [PI / 2, yl[0]], [PI / 2, yl[1]], [0, yl[1]], [0, 0], [xl[0], 0]],
                          closed=True, fc=TINT, ec="none", zorder=0))
    for c in hor:
        w = f(xs + 1j * c)
        axb.plot(w.real, w.imag, color=GH, lw=0.6, zorder=2)
    for c in ver:
        w = f(c + 1j * ys)
        axb.plot(w.real, w.imag, color=GV, lw=0.6, ls=(0, (4, 2)), zorder=2)
    axb.plot([xl[0], 0], [0, 0], color=INK, lw=1.8, zorder=5, solid_capstyle="butt")
    axb.plot([0, 0], [0, yl[1]], color=BLUE, lw=1.8, zorder=5, solid_capstyle="butt")
    axb.plot([PI / 2, PI / 2], [yl[0], yl[1]], color=ORANGE, lw=1.8, zorder=5, solid_capstyle="butt")
    axb.plot([0], [0], "o", ms=4, color=INK, zorder=8)
    axb.plot([PI / 2], [0], "o", ms=4.2, mfc="white", mec=INK, mew=0.9, zorder=8)
    axb.text(PI / 2 + 0.08, 0.0, r"$\pi/2$", fontsize=7.5, ha="left", va="center")
    axb.text(-2.6, -2.55, r"$\Omega=f(Q)$", fontsize=11, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.2", fc=TINT, ec="none"))
    axb.text(-0.15, 0.16, "not in the image", fontsize=7, ha="right", va="bottom", color=INK2)
    axb.set_xlim(*xl)
    axb.set_ylim(*yl)
    axb.set_aspect("equal")
    axb.set_xticks([-4, -3, -2, -1, 0, PI / 2])
    axb.set_xticklabels([r"$-4$", r"$-3$", r"$-2$", r"$-1$", "0", r"$\pi/2$"])
    axb.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    axb.set_xlabel(r"Re $w$", labelpad=1)
    axb.set_ylabel(r"Im $w$", labelpad=1)
    axb.set_title(r"(b) its image $\Omega$ under $f(z)=z-\tan z$", pad=4)
    for s in ("top", "right", "left", "bottom"):
        axb.spines[s].set_visible(False)
    handles = [Line2D([], [], color=INK, lw=1.8, label=r"bottom side $\mapsto\ (-\infty,0]$"),
               Line2D([], [], color=BLUE, lw=1.8, label=r"left side $\mapsto\ \{iy:y\geq 0\}$"),
               Line2D([], [], color=ORANGE, lw=1.8, label=r"right side $\mapsto$ line Re $w=\pi/2$"),
               Line2D([], [], color=GH, lw=0.8, label=r"Im $z$ = const"),
               Line2D([], [], color=GV, lw=0.8, ls=(0, (4, 2)), label=r"Re $z$ = const")]
    axb.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.7,
               labelspacing=0.3, borderpad=0.3, fontsize=7)
    for (x0, x1, y, txt) in ((0.365, 0.435, 0.56, r"$f$"), (0.435, 0.365, 0.44, r"$G$")):
        fig.patches.append(matplotlib.patches.FancyArrowPatch(
            (x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
            lw=0.9, color=INK2))
        fig.text(0.4, y + 0.02, txt, ha="center", va="bottom", fontsize=9)
    save(fig, "fig_quarter_strip")

LEVEL_FILL = ["#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb", "#e4eefc"]


def limb_image(ax, xlim, ylim, nx, maxit=500):
    ny = int(round(nx * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
    X, Y = np.meshgrid(np.linspace(xlim[0], xlim[1], nx), np.linspace(ylim[0], ylim[1], ny))
    Z = X + 1j * Y
    M = in_U0(Z, maxit=maxit)
    img = np.zeros(Z.shape, dtype=np.int8)
    th = nsin.boettcher_angle(Z[M], maxit=maxit)
    lev = np.where(np.isnan(th), 99, nsin.gap_level(np.nan_to_num(th)))
    img[M] = np.minimum(lev, 5)
    ax.imshow(img, extent=[xlim[0], xlim[1], ylim[0], ylim[1]], origin="lower", aspect="equal",
              cmap=ListedColormap([OTHER_FILL] + LEVEL_FILL), vmin=0, vmax=5, interpolation="nearest",
              rasterized=True, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def mid_point(a, b, where=0.6):
    r = ray((a + b) / 2)
    target = where * abs(r[-1])
    return r[np.argmin(np.abs(np.abs(r) - target))]


def figure_limbs():
    fig = plt.figure(figsize=(7.2, 4.2))
    axa = fig.add_axes([0.065, 0.105, 0.40, 0.835])
    axb = fig.add_axes([0.55, 0.405, 0.435, 0.535])
    pill = dict(fontsize=7, ha="center", va="center", zorder=15,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

    def decorate(ax, maxlevel, lw):
        for n in range(maxlevel, 0, -1):
            for (a, b) in leaves(n):
                if leaf_class(a, b) in ("R0", "Rm"):
                    for th in (a, b):
                        r = ray(th)
                        ax.plot(r.real, r.imag, color=INK2, lw=lw, zorder=4)
        ax.plot([PI / 2, PI / 2], [-9, 9], color=ORANGE, lw=1.3, zorder=5)
        ax.plot([-PI / 2, -PI / 2], [-9, 9], color=AQUA, lw=1.3, zorder=5)

    xlim, ylim = (-2.0, 2.0), (-2.62, 2.62)
    limb_image(axa, xlim, ylim, 6000)
    decorate(axa, 3, 0.45)
    for n in (1, 2, 3):
        for (a, b) in leaves(n):
            if leaf_class(a, b) in ("R0", "Rm"):
                p = mid_point(a, b, 0.62 if n == 1 else 0.68)
                axa.text(p.real, p.imag, "1/%d" % (2 * 3 ** n), **dict(pill, fontsize=7.5 if n == 1 else 6.3))
    axa.plot([0], [0], "o", ms=3, color=INK, zorder=8)
    axa.set_xticks([-PI / 2, 0, PI / 2])
    axa.set_xticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
    axa.set_xlabel(r"Re $z$", labelpad=1)
    axa.set_ylabel(r"Im $z$", labelpad=1)
    axa.set_title(r"(a) harmonic measure of the limbs, seen from 0", pad=4)

    xlim, ylim = (0.86, 1.80), (-0.52, 0.52)
    limb_image(axb, xlim, ylim, 7800, maxit=900)
    decorate(axb, 4, 0.5)
    axb.plot([PI / 2], [0], "o", ms=4, mfc="white", mec=INK, mew=0.8, zorder=9)
    axb.text(PI / 2 + 0.022, 0.0, r"$\pi/2$", **dict(pill, ha="left", fontsize=7.5))
    axb.text(1.02, 0.0, "1/6", **dict(pill, fontsize=7.5))
    axb.annotate("limb at the pole", (1.335, 0.105), (1.13, 0.40), fontsize=7.5, ha="center", zorder=16,
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=INK),
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
    axb.set_xticks([1.0, 1.2, 1.4, PI / 2])
    axb.set_xticklabels(["1.0", "1.2", "1.4", r"$\pi/2$"])
    axb.set_yticks([-0.4, 0, 0.4])
    axb.set_xlabel(r"Re $z$", labelpad=1)
    axb.set_ylabel(r"Im $z$", labelpad=1)
    axb.set_title(r"(b) zoom at the pole $\pi/2$", pad=4)

    from matplotlib.patches import Patch
    names = ["at a pole: 1/6", "at a prepole of generation 1: 1/18", "generation 2: 1/54",
             "generation 3: 1/162", r"generation $n\geq 4$: $1/(2\cdot 3^{n+1})$"]
    handles = [Patch(fc=c, ec=MUTED, lw=0.4, label=t) for c, t in zip(LEVEL_FILL, names)]
    handles += [Line2D([], [], color=ORANGE, lw=1.4, label=r"line Re $z=\pi/2$: measure 0"),
                Line2D([], [], color=AQUA, lw=1.4, label=r"line Re $z=-\pi/2$: measure 0")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.545, 0.02), ncol=1,
               title="sector shading: harmonic measure of its limb", title_fontsize=7.5,
               handlelength=1.6, labelspacing=0.32, alignment="left")
    save(fig, "fig_limbs")


GREY = "#dcdbd6"


def basins_image(ax, xlim, ylim, nx, maxit=1500):
    ny = int(round(nx * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
    X, Y = np.meshgrid(np.linspace(xlim[0], xlim[1], nx), np.linspace(ylim[0], ylim[1], ny))
    Z = X + 1j * Y
    img = np.zeros(Z.shape, dtype=np.int8)
    for code, k in ((1, 0), (2, 1), (3, -1)):
        img[in_U0(Z - k * PI, maxit=maxit)] = code
    ax.imshow(img, extent=[xlim[0], xlim[1], ylim[0], ylim[1]], origin="lower", aspect="equal",
              cmap=ListedColormap([GREY, BLUE, ORANGE, AQUA]), vmin=0, vmax=3, interpolation="nearest",
              rasterized=True, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def figure_basins():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.95))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.115, top=0.965, wspace=0.28, hspace=0.3)
    (a1, a2), (a3, a4) = axs
    box = lambda c: dict(fontsize=11, ha="center", va="center", zorder=15, **CM,
                         bbox=dict(boxstyle="round,pad=0.25", fc=c, ec="none", alpha=0.85))
    tint = {0: "#deeaf8", 1: "#fbe4da", -1: "#dcf2ea"}

    basins_image(a1, (-3.6, 3.6), (-3.0, 3.0), 4950, maxit=800)
    a1.text(-2.6, 2.45, r"$%s_{-1}$" % BASIN, **box(tint[-1]))
    a1.text(0.0, 2.45, r"$%s_0$" % BASIN, **box(tint[0]))
    a1.text(2.6, 2.45, r"$%s_1$" % BASIN, **box(tint[1]))
    a1.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    a1.set_xlabel(r"Re $z$", labelpad=1)
    a1.set_ylabel(r"Im $z$", labelpad=1)
    a1.set_title(r"(a) $|$Re$\,z| \leq 3.6$, $|$Im$\,z| \leq 3$", pad=4)

    zooms = ((a2, 0.0, 0.3, r"(b) zoom at the pole $\pi/2$", 0.11),
             (a3, 0.45, 0.05, r"(c) zoom at $\pi/2+0.45i$, width 0.1", 0.45 + 0.012),
             (a4, 0.45, 0.005, r"(d) zoom at $\pi/2+0.45i$, width 0.01", 0.45 + 0.0012))
    for ax, yc, r, title, ylab in zooms:
        basins_image(ax, (PI / 2 - r, PI / 2 + r), (yc - r, yc + r), 4950)
        step, digits = {0.3: (0.1, 1), 0.05: (0.02, 2), 0.005: (0.002, 3)}[r]
        ticks = np.arange(-round(r / step), round(r / step) + 1) * step
        ticks = ticks[np.abs(ticks) <= r + 1e-12]
        ax.set_xticks(PI / 2 + ticks)
        ax.set_xticklabels([("%.*f" % (digits, t + 0.0)).replace("-", "\u2212") for t in ticks])
        ax.text(PI / 2 - 0.66 * r, ylab, r"$%s_0$" % BASIN, **box(tint[0]))
        ax.text(PI / 2 + 0.66 * r, ylab, r"$%s_1$" % BASIN, **box(tint[1]))
        ax.set_xlabel(r"Re $z-\pi/2$", labelpad=1)
        ax.set_ylabel(r"Im $z$", labelpad=1)
        ax.set_title(title, pad=4)
    from matplotlib.patches import Patch
    handles = [Patch(fc=BLUE, label=r"$%s_0$ (basin of 0)" % BASIN),
               Patch(fc=ORANGE, label=r"$%s_1$ (basin of $\pi$)" % BASIN),
               Patch(fc=AQUA, label=r"$%s_{-1}$ (basin of $-\pi$)" % BASIN),
               Patch(fc=GREY, label="other Fatou components")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4,
                     handlelength=1.8, columnspacing=1.6)
    for t in leg.get_texts()[:3]:
        t.set_math_fontfamily("cm")
    save(fig, "fig_basins", dpi=1800)


def ray_label(ax, theta, target, **kw):
    r = ray(theta)
    r = r[(np.abs(r.real) < 2) & (np.abs(r.imag) < 2)]
    p = r[np.argmin(np.abs(r - target))]
    ax.text(p.real, p.imag, frac(theta), ha="center", va="center", zorder=15,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), **kw)


def figure_internal_rays():
    fig = plt.figure(figsize=(7.2, 3.72))
    axa = fig.add_axes([0.075, 0.13, 0.44, 0.78])
    axb = fig.add_axes([0.6, 0.13, 0.39, 0.78])
    angles = [Fr(k, 18) for k in range(18)] + [Fr(1, 4), Fr(3, 4)]
    dot = dict(ms=4, mfc="white", mec=INK, mew=0.8, zorder=12, ls="none")

    xlim, ylim = (-1.75, 1.75), (-1.55, 1.55)
    basin_image(axa, xlim, ylim, 6600, maxit=600)
    for th in angles:
        r = ray(th)
        axa.plot(r.real, r.imag, color=INK, lw=0.8, zorder=4)
    ends = [ray(th)[-1] for th in angles if th not in (0, Fr(1, 2))]
    axa.plot([e.real for e in ends], [e.imag for e in ends], "o", **dot)
    lab = {}
    right = {Fr(4, 9): 0.48 + 1.0j, Fr(7, 18): 0.75 + 0.7j, Fr(1, 3): 0.95 + 0.4j, Fr(5, 18): 1.0 + 0.12j,
             Fr(1, 4): 0.6 + 0j, Fr(2, 9): 1.0 - 0.1j, Fr(1, 6): 0.95 - 0.38j, Fr(1, 9): 0.75 - 0.68j,
             Fr(1, 18): 0.48 - 1.0j}
    for th, p in right.items():
        lab[th] = p
        lab[1 - th] = -np.conj(p)
    lab[Fr(1, 2)] = 0.1 + 1.35j
    lab[Fr(0)] = 0.1 - 1.35j
    for th in angles:
        if th in (0, Fr(1, 2)):
            axa.text(lab[th].real, lab[th].imag, frac(th), ha="center", va="center", zorder=15, fontsize=7.5,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        else:
            ray_label(axa, th, lab[th], fontsize=7.5)
    axa.set_xticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
    axa.set_xlabel(r"Re $z$", labelpad=1)
    axa.set_ylabel(r"Im $z$", labelpad=1)
    axa.set_title(r"(a) internal rays of $%s_0$" % BASIN, pad=4, **CM)

    xlim, ylim = (1.0, 1.61), (-0.31, 0.31)
    basin_image(axb, xlim, ylim, 6600, maxit=1500)
    for th in (Fr(1, 3), Fr(1, 6), Fr(5, 18), Fr(2, 9), Fr(1, 4)):
        r = ray(th)
        axb.plot(r.real, r.imag, color=INK, lw=0.8, zorder=4)
    axb.plot([XS, X1, PI / 2], [0, 0, 0], "o", **dot)
    for th, p in ((Fr(1, 3), 1.52 + 0.18j), (Fr(1, 6), 1.52 - 0.18j), (Fr(5, 18), 1.04 + 0.11j),
                  (Fr(2, 9), 1.04 - 0.11j), (Fr(1, 4), 1.06 + 0j)):
        ray_label(axb, th, p, fontsize=7.5)
    pill = dict(fontsize=7.5, zorder=15, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    axb.text(XS, 0.035, r"$x^{*}$", ha="center", va="bottom", **pill)
    axb.text(X1 + 0.02, 0.035, r"$x_1$", ha="left", va="bottom", **pill)
    axb.text(PI / 2 - 0.015, 0.035, r"$\pi/2$", ha="center", va="bottom", **pill)
    axb.set_xticks([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    axb.set_xlabel(r"Re $z$", labelpad=1)
    axb.set_ylabel(r"Im $z$", labelpad=1)
    axb.set_title(r"(b) the region between $x^{*}$ and $\pi/2$", pad=4)
    save(fig, "fig_internal_rays")


if __name__ == "__main__":
    which = sys.argv[2:] or ["1", "2", "3", "4", "5", "6", "7"]
    if "1" in which:
        figure_basins()
    if "2" in which:
        figure_largest_disc()
    if "3" in which:
        figure_internal_rays()
    if "4" in which:
        figure_lamination()
    if "5" in which:
        figure_boundary_dynamics()
    if "6" in which:
        figure_limbs()
    if "7" in which:
        figure_quarter_strip()
