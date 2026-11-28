import sys, os
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsin
from nsin import f, h, h_inv, G, ray, leaves, in_cantor, cantor_fn, in_U0, XS, T1, X1, PI

rng = np.random.default_rng(20261123)
ok_all = True


def report(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + ("   [" + extra + "]" if extra else ""))


print("x*  = %.12f   (paper: 1.16556...)" % XS)
print("t_1 = %.12f   (paper: 1.19967...)" % T1)
print("x_1 = %.12f   (paper: 1.22758...)" % X1)
report("x* : tan x = 2x, pi/4 < x* < pi/2", abs(np.tan(XS) - 2 * XS) < 1e-10 and PI / 4 < XS < PI / 2)
report("x* truncates to 1.16556, rounds to 1.166", str(XS)[:7] == "1.16556" and round(XS, 3) == 1.166)
report("t_1: t tanh t = 1 and h(t_1) = 0", abs(T1 * np.tanh(T1) - 1) < 1e-12 and abs(h(T1)) < 1e-12)
report("t_1 truncates to 1.19967", str(T1)[:7] == "1.19967")
report("x_1 in (x*, pi/2), f(x_1) = -pi/2", XS < X1 < PI / 2 and abs(f(X1) + PI / 2) < 1e-10)
report("x_1 truncates to 1.22758", str(X1)[:7] == "1.22758")
report("f(x*) = -x*, f(-x*) = x*", abs(f(XS) + XS) < 1e-12 and abs(f(-XS) - XS) < 1e-12)
mult = np.tan(XS) ** 4
report("multiplier tan^4 x* = 16 x*^4 > 1", abs(mult - 16 * XS ** 4) < 1e-9 and mult > 1, "%.4f" % mult)

t = rng.uniform(-6, 6, 2000)
t = t[np.abs(t) > 1e-3]
for k in (-2, 0, 3):
    pk = PI / 2 + k * PI
    lhs = np.tan(pk + 1j * t)
    report("tan(p_k + it) = i coth t   (k=%d)" % k, np.max(np.abs(lhs - 1j / np.tanh(t)) / np.abs(lhs)) < 1e-9)
    report("(2.1) f(p_k+it) = p_k + i h(t) (k=%d)" % k,
           np.max(np.abs(f(pk + 1j * t) - (pk + 1j * h(t))) / (1 + np.abs(h(t)))) < 1e-9)
z = rng.uniform(-3, 3, 4000) + 1j * rng.uniform(-3, 3, 4000)
eps = 1e-6
fd = (f(z + eps) - f(z - eps)) / (2 * eps)
good = np.abs(np.cos(z)) > 0.2
report("f'(z) = -tan^2 z", np.max(np.abs(fd[good] + np.tan(z[good]) ** 2) / (1 + np.abs(np.tan(z[good])) ** 2)) < 1e-6)
report("f(z+pi) = f(z)+pi, f(-z) = -f(z), f(conj z) = conj f(z)",
       np.max(np.abs(f(z[good] + PI) - f(z[good]) - PI)) < 1e-8
       and np.max(np.abs(f(-z[good]) + f(z[good]))) < 1e-9
       and np.max(np.abs(f(np.conj(z[good])) - np.conj(f(z[good])))) < 1e-9)
zz = rng.uniform(-50, 50, 4000) + 1j * rng.uniform(1.0, 12, 4000)
bound = 2 * np.exp(-2 * zz.imag) / (1 - np.exp(-2 * zz.imag))
report("Lemma 3.1(c): |f(z)-(z-i)| <= 2e^{-2y}/(1-e^{-2y}) uniformly in Re z",
       np.all(np.abs(f(zz) - (zz - 1j)) <= bound * (1 + 1e-9) + 1e-12))
report("Lemma 3.1(c), lower half-plane: f(z) = z + i + O(e^{2 Im z})",
       np.all(np.abs(f(np.conj(zz)) - (np.conj(zz) + 1j)) <= bound * (1 + 1e-9) + 1e-12))
tt = 10.0 ** rng.uniform(-3, -1, 20)
val = f(tt * np.exp(1j * PI / 4))
report("f(t e^{i pi/4}) = (t^3/3) e^{-i pi/4} + O(t^5)",
       np.max(np.abs(val - tt ** 3 / 3 * np.exp(-1j * PI / 4)) / tt ** 5) < 0.2)
report("f(z) = -z^3/3 + O(z^5): coefficient equation -B'(0)/3 = B'(0)^3 for B'(0) = i/sqrt(3)",
       abs(-(1j / np.sqrt(3)) / 3 - (1j / np.sqrt(3)) ** 3) < 1e-15)

a = [Fr(0), Fr(1)]
for j in range(1, 60):
    a.append(sum(a[l] * a[j - l] for l in range(j + 1)) / (j + 1))
report("Lemma 3.4(a): Taylor coefficients of tan are >= 0 (first 60), a3 = 1/3, a5 = 2/15",
       all(c >= 0 for c in a) and a[3] == Fr(1, 3) and a[5] == Fr(2, 15))
r = PI / 2 * np.sqrt(rng.uniform(0, 1, 200000)) * 0.999
z = r * np.exp(2j * PI * rng.uniform(0, 1, r.size))
report("Lemma 3.4(a): |f(z)| <= tan|z| - |z| on D(0,pi/2)",
       np.all(np.abs(f(z)) <= (np.tan(np.abs(z)) - np.abs(z)) * (1 + 1e-9) + 1e-15))
zin = z[np.abs(z) < XS]
report("Prop. 2.2: tan|z| - |z| < |z| on 0<|z|<x*", np.all(np.tan(np.abs(zin)) - np.abs(zin) < np.abs(zin)))
ang = np.linspace(0, 2 * PI, 200001)[:-1]
zc = XS * np.exp(1j * ang)
mod = np.abs(f(zc))
nonreal = np.abs(np.sin(ang)) > 1e-3
report("on |z| = x*: |f(z)| <= x*, with equality only at +-x*  (closed disc meets dU_0 only there)",
       np.all(mod <= XS * (1 + 1e-12)) and np.all(mod[nonreal] < XS * (1 - 1e-9)),
       "max over non-real part = %.9f x*" % (mod[nonreal].max() / XS))

x = rng.uniform(1e-3, PI / 2 - 1e-3, 100000)
y = 10.0 ** rng.uniform(-3, 0.85, 100000)
z = x + 1j * y
w = f(z)
tz = np.tan(z)
report("(3.1): tan z in the open first quadrant on Q", np.all(tz.real > 0) and np.all(tz.imag > 0))
report("(3.1): Re f(z) < Re z < pi/2 and Im f'(z) < 0 on Q",
       np.all(w.real < x) and np.all((-(tz ** 2)).imag < 0))
inOmega = (w.real < PI / 2) & ~((w.real <= 0) & (w.imag >= 0))
report("Lemma 3.7(b): f(Q) inside Omega (100000 random points)", np.all(inOmega))
zz = G(w[:3000])
report("Lemma 3.7(c): G(f(z)) = z on Q (continuation solver)", np.max(np.abs(zz - z[:3000])) < 1e-6,
       "max err %.1e" % np.max(np.abs(zz - z[:3000])))
tline = np.concatenate([-10.0 ** rng.uniform(-2, 2, 300), 10.0 ** rng.uniform(-2, 2, 300), [0.0]])
gl = G(PI / 2 + 1j * tline)
report("G(pi/2 + it) = pi/2 + i h_+^{-1}(t) on the whole line, G(pi/2) = pi/2 + i t_1",
       np.max(np.abs(gl - (PI / 2 + 1j * h_inv(tline, +1)))) < 1e-6 and abs(gl[-1] - (PI / 2 + 1j * T1)) < 1e-7)

t = 10.0 ** rng.uniform(-2, 1.1, 5000)
hd = (h(t * (1 + 1e-6)) - h(t * (1 - 1e-6))) / (2e-6 * t)
report("Lemma 3.6(a): h' = 1 + 1/sinh^2 > 1, h(t) < t-1 (t>0)",
       np.max(np.abs(hd - (1 + 1 / np.sinh(t) ** 2)) / hd) < 1e-5 and np.all(h(t) < t - 1))
s = rng.uniform(-30, 30, 4000)
report("inverse branches: h(h_+^{-1}(s)) = s, h(h_-^{-1}(s)) = s, signs",
       np.max(np.abs(h(h_inv(s, 1)) - s)) < 1e-8 and np.max(np.abs(h(h_inv(s, -1)) - s)) < 1e-8
       and np.all(h_inv(s, 1) > 0) and np.all(h_inv(s, -1) < 0))
gen = [np.array([0.0])]
for n in range(1, 19):
    gen.append(np.concatenate([h_inv(gen[-1], 1), h_inv(gen[-1], -1)]))
gapN = {}
for N in (6, 10, 14, 18):
    allp = np.sort(np.concatenate(gen[:N + 1]))
    win = allp[(allp > -3) & (allp < 3)]
    gapN[N] = np.max(np.diff(win))
report("Lemma 3.6(b) (illustration): largest gap between prepoles of generation <= N in [-3,3] decreases",
       gapN[6] > gapN[10] > gapN[14] > gapN[18],
       ", ".join("N=%d: %.4f" % (N, gapN[N]) for N in gapN))
report("generation n has 2^n prepoles; generation 1 = +-t_1",
       all(g.size == 2 ** n for n, g in enumerate(gen)) and np.allclose(np.sort(gen[1]), [-T1, T1]))

lv = {n: leaves(n) for n in range(0, 9)}
report("leaves: 2*3^(n-1) at level n; n=1 and n=2 lists as printed",
       all(len(lv[n]) == 2 * 3 ** (n - 1) for n in range(1, 9))
       and set(lv[1]) == {(Fr(1, 6), Fr(1, 3)), (Fr(2, 3), Fr(5, 6))}
       and set(lv[2]) == {(Fr(1, 18), Fr(1, 9)), (Fr(2, 9), Fr(5, 18)), (Fr(7, 18), Fr(4, 9)),
                          (Fr(5, 9), Fr(11, 18)), (Fr(13, 18), Fr(7, 9)), (Fr(8, 9), Fr(17, 18))})
okL1 = all(set(lv[n + 1]) == {((a + j) / 3, (b + j) / 3) for (a, b) in lv[n] for j in range(3)}
           for n in range(1, 8))
report("(L1): level n+1 = tripling pull-backs of level n (n = 1..7)", okL1)
ends = [e for n in range(0, 9) for l in lv[n] for e in l]
report("(L2): no angle belongs to two leaves (levels 0..8)", len(ends) == len(set(ends)))
okL2 = True
for n in range(1, 9):
    d = 2 * 3 ** n
    E = {e for l in lv[n] for e in l}
    okL2 &= E == {Fr(l, d) for l in range(d) if l % 3 != 0}
report("(L2): level-n endpoints = { l/(2*3^n) : 3 does not divide l }", okL2)
allv = [l for n in range(0, 8) for l in lv[n]]
allset = set(allv)
sym = all(tuple(sorted(((a + Fr(1, 2)) % 1, (b + Fr(1, 2)) % 1))) in allset
          and tuple(sorted(((-a) % 1, (-b) % 1))) in allset
          and tuple(sorted(((Fr(1, 2) - a) % 1, (Fr(1, 2) - b) % 1))) in allset for (a, b) in allv)
report("leaves invariant under theta -> theta+1/2, -theta, 1/2-theta", sym)
arr = sorted(allv)
cross = 0
stack = []
for (a, b) in arr:
    while stack and stack[-1] <= a:
        stack.pop()
    if stack and b > stack[-1]:
        cross += 1
    stack.append(b)
report("leaves of levels 0..7 are pairwise unlinked (no crossings)", cross == 0, "%d leaves" % len(arr))
okV = True
gaps = 0
for n in range(1, 9):
    for (a, b) in lv[n]:
        if b <= Fr(1, 2):
            both = in_cantor(2 * a) and in_cantor(2 * b)
            one = in_cantor(2 * a) or in_cantor(2 * b)
            okV &= (both == one)
            if both:
                gaps += 1
                okV &= (2 * b - 2 * a == Fr(1, 3 ** n))
report("Step V: a leaf in [0,1/2] has both ends in (1/2)C or none; those are the stage-n gaps",
       okV and gaps == sum(2 ** (n - 1) for n in range(1, 9)), "%d gap leaves" % gaps)

def end(theta):
    return ray(Fr(theta))[-1]

chk = [(Fr(1, 3), PI / 2), (Fr(1, 6), PI / 2), (Fr(2, 3), -PI / 2), (Fr(5, 6), -PI / 2),
       (Fr(7, 18), PI / 2 + 1j * T1), (Fr(4, 9), PI / 2 + 1j * T1),
       (Fr(1, 18), PI / 2 - 1j * T1), (Fr(1, 9), PI / 2 - 1j * T1),
       (Fr(2, 9), X1), (Fr(5, 18), X1), (Fr(13, 18), -X1), (Fr(7, 9), -X1),
       (Fr(5, 9), -PI / 2 + 1j * T1), (Fr(11, 18), -PI / 2 + 1j * T1),
       (Fr(8, 9), -PI / 2 - 1j * T1), (Fr(17, 18), -PI / 2 - 1j * T1)]
worst = max(abs(end(th) - v) for th, v in chk)
report("Thm 2.3(b), Remark 2.3(ii): landing points of the 16 rays of levels 1, 2", worst < 1e-5,
       "largest distance of the traced end from the stated point: %.1e" % worst)
okq = True
okU = True
for n in range(1, 5):
    for (a, b) in lv[n]:
        for th in (a, b):
            r = ray(th)
            thf = float(th)
            quad = (r.real > 0, r.imag > 0)
            if 0 < thf < .25:
                okq &= np.all(quad[0]) and np.all(~quad[1])
            elif .25 < thf < .5:
                okq &= np.all(quad[0]) and np.all(quad[1])
            elif .5 < thf < .75:
                okq &= np.all(~quad[0]) and np.all(quad[1])
            else:
                okq &= np.all(~quad[0]) and np.all(~quad[1])
            okU &= np.all(in_U0(r[nsin._S <= 30][::5], maxit=600))
        okq &= abs(ray(a)[-1] - ray(b)[-1]) < 1e-4
report("levels 1..4 (160 rays): quadrant of each ray as in Lemma 3.8(b); the two rays of a leaf end together",
       okq)
report("levels 1..4: traced ray points (base parameter <= 30) pass the membership test of Remark 3.1", okU)
okn = True
for n in range(1, 5):
    for (a, b) in lv[n]:
        v = ray(a)[-1]
        for _ in range(n - 1):
            v = f(v)
        okn &= min(abs(v - PI / 2), abs(v + PI / 2)) < 1e-2
report("a level-n leaf lands at a point reaching +-pi/2 after n-1 steps (n = 1..4)", okn)

tq = rng.uniform(-3, 3, 400)
found0 = 0
found1 = 0
for tv in tq:
    d = 10.0 ** -np.arange(1, 10.01, 0.25)
    p0 = PI / 2 - d + 1j * tv
    if np.any(in_U0(p0)):
        found0 += 1
    p1 = PI / 2 + d + 1j * tv - PI
    if np.any(in_U0(p1)):
        found1 += 1
report("Thm 2.1 (illustration): points of U_0 and of U_1 on the horizontal through 400 random points of R_0",
       found0 > 380 and found1 > 380, "U_0: %d/400, U_1: %d/400 within 0.1" % (found0, found1))

u = np.array([float(Fr(k, 3 ** 6)) for k in range(3 ** 6 + 1) if in_cantor(Fr(k, 3 ** 6))])
k1 = cantor_fn(u)
lo = u[u <= 1 / 3 + 1e-12]
hi = u[u >= 2 / 3 - 1e-12]
report("kappa(3u) = 2 kappa(u) on C cap [0,1/3];  kappa(3u-2) = 2 kappa(u) - 1 on C cap [2/3,1]",
       np.max(np.abs(cantor_fn(3 * lo) - 2 * cantor_fn(lo))) < 1e-9
       and np.max(np.abs(cantor_fn(3 * hi - 2) - (2 * cantor_fn(hi) - 1))) < 1e-9)
report("kappa(1/3) = kappa(2/3) = 1/2, kappa(7/9) = kappa(8/9) = 3/4",
       np.allclose(cantor_fn(np.array([1 / 3, 2 / 3, 7 / 9, 8 / 9])), [.5, .5, .75, .75]))
Hx = nsin.H_conj_exact
report("H(1/2) = pole (t=0), H(1/4) = -t_1, H(3/4) = +t_1",
       abs(Hx(Fr(1, 2))) < 1e-12 and abs(Hx(Fr(1, 4)) + T1) < 1e-10 and abs(Hx(Fr(3, 4)) - T1) < 1e-10)
t2 = nsin.bisect(lambda t: t * np.tanh(t) - 0.5, 0.3, 1.5)
report("H(1/3), H(2/3) = the 2-cycle of h (t tanh t = 1/2, t = %.6f)" % t2,
       abs(Hx(Fr(2, 3)) - t2) < 1e-9 and abs(Hx(Fr(1, 3)) + t2) < 1e-9)
xs = rng.uniform(0.001, 0.999, 3000)
Hv = nsin.H_conj(xs)
H2 = nsin.H_conj((2 * xs) % 1)
report("H(2x) = h(H(x)) on 3000 random x; H increasing", np.max(np.abs(H2 - h(Hv)) / (1 + np.abs(H2))) < 1e-6
       and np.all(np.diff(Hv[np.argsort(xs)]) > 0))
worst = 0.0
cnt = 0
for n in range(1, 5):
    for (a, b) in lv[n]:
        if b <= Fr(1, 2) and in_cantor(2 * a):
            for th in (a, b):
                tH = Hx(Fr(cantor_fn(np.array([float(2 * th)]))[0]).limit_denominator(2 ** 20))
                worst = max(worst, abs(ray(th)[-1] - (PI / 2 + 1j * tH)))
                cnt += 1
report("Cor. 2.4: H(kappa(2 theta)) = phi(theta) for the %d gap end points of levels 1..4 (traced rays)" % cnt,
       worst < 1e-4, "largest deviation %.1e" % worst)

gapsum = sum(Fr(2 ** (n - 1), 2 * 3 ** n) for n in range(1, 200))
report("gaps of (1/2)C in [0,1/2] have total length 1/2 (so Leb((1/2)C) = 0)", abs(float(gapsum) - 0.5) < 1e-12)

print()
print("ALL CHECKS PASS" if ok_all else "SOME CHECKS FAILED")
