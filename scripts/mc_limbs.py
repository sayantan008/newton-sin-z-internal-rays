import os
import sys
import time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsin
from nsin import PI

hgrid = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0125
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
YMAX = 9.0
rng = np.random.default_rng(2026)

nx = int(round(PI / 2 / hgrid)) + 3
ny = int(round(YMAX / hgrid))
xs = np.arange(-nx, nx + 1) * hgrid
ys = np.arange(-ny, ny + 1) * hgrid
X, Y = np.meshgrid(xs, ys, indexing="ij")
Z = X + 1j * Y
t0 = time.time()
M = nsin.in_U0(Z, maxit=400)
th = np.full(Z.shape, np.nan)
th[M] = nsin.boettcher_angle(Z[M], maxit=600)
und = M & np.isnan(th)
lev = np.zeros(Z.shape, dtype=np.int16)
lev[M] = nsin.gap_level(np.nan_to_num(th[M]))
lev[und] = 15
side = np.where(np.nan_to_num(th) < 0.5, 0, 1)
print("grid %dx%d, h = %g, U_0 cells: %d, angle undecided: %d  (%.0f s)"
      % (Z.shape[0], Z.shape[1], hgrid, M.sum(), und.sum(), time.time() - t0))

i = np.full(N, nx, dtype=np.int64)
j = np.full(N, ny, dtype=np.int64)
alive = np.arange(N)
exit_lev = np.zeros(N, dtype=np.int16)
exit_side = np.zeros(N, dtype=np.int8)
exit_theta = np.full(N, np.nan)
DI = np.array([1, -1, 0, 0])
DJ = np.array([0, 0, 1, -1])
steps = 0
t0 = time.time()
while alive.size:
    d = rng.integers(0, 4, alive.size)
    ni = i[alive] + DI[d]
    nj = j[alive] + DJ[d]
    top = (nj <= 0) | (nj >= 2 * ny)
    inside = np.zeros(alive.size, dtype=bool)
    ok = ~top
    inside[ok] = M[ni[ok], nj[ok]]
    out = ~inside
    if np.any(out):
        who = alive[out]
        exit_lev[who] = np.where(top[out], -1, lev[i[who], j[who]])
        exit_side[who] = side[i[who], j[who]]
        exit_theta[who] = th[i[who], j[who]]
    i[alive[inside]] = ni[inside]
    j[alive[inside]] = nj[inside]
    alive = alive[inside]
    steps += 1
print("%d walkers, %d steps for the last one, %.0f s" % (N, steps, time.time() - t0))
print("left the window through |Im z| = %.0f: %d walkers" % (YMAX, (exit_lev == -1).sum()))
print()
print("level n   observed   predicted 2^n/(2*3^n)   (standard error)")
for n in range(1, 7):
    p = 2.0 ** n / (2 * 3.0 ** n)
    o = np.mean(exit_lev == n)
    print("  %d       %.4f     %.4f                (%.4f)" % (n, o, p, np.sqrt(p * (1 - p) / N)))
p = 1 - sum(2.0 ** n / (2 * 3.0 ** n) for n in range(1, 7))
print("  >=7     %.4f     %.4f                (%.4f)" % (np.mean(exit_lev >= 7), p, np.sqrt(p * (1 - p) / N)))
print()
print("single sectors (right half):")
for (a, b, name) in ((1 / 6, 1 / 3, "pole pi/2          "), (7 / 18, 4 / 9, "pi/2 + i t_1       "),
                     (1 / 18, 1 / 9, "pi/2 - i t_1       "), (19 / 54, 10 / 27, "pi/2 + i h_+^-1(-t_1)")):
    o = np.mean((exit_theta > a) & (exit_theta < b))
    p = b - a
    print("  limb at %s observed %.4f   predicted %.4f   (s.e. %.4f)" % (name, o, p, np.sqrt(p * (1 - p) / N)))
