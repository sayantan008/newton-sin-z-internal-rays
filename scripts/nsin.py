from fractions import Fraction as Fr
import numpy as np

PI = np.pi


def bisect(fun, a, b, it=200):
    fa = fun(a)
    for _ in range(it):
        m = 0.5 * (a + b)
        fm = fun(m)
        if (fa < 0) == (fm < 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


XS = bisect(lambda x: np.tan(x) - 2 * x, 1.0, 1.5)
T1 = bisect(lambda t: t * np.tanh(t) - 1, 1.0, 1.5)
X1 = bisect(lambda x: x - np.tan(x) + PI / 2, XS, 1.5)


def f(z):
    return z - np.tan(z)


def f_acc(z):
    z = np.asarray(z, dtype=complex)
    z2 = z * z
    ser = -z * z2 * (1 / 3 + z2 * (2 / 15 + z2 * (17 / 315 + z2 * (62 / 2835 + z2 * (1382 / 155925)))))
    with np.errstate(all="ignore"):
        return np.where(np.abs(z) < 0.05, ser, z - np.tan(z))


def h(t):
    return t - 1.0 / np.tanh(t)


def h_inv(s, branch):
    s = np.asarray(s, dtype=float)
    if branch < 0:
        return -h_inv(-s, +1)
    t = np.where(s > 1, s + 1.0, 1.0 / (1.0 + np.abs(s)))
    t = np.minimum(t, np.where(s > 1, s + 1.0, 1.0))
    for _ in range(60):
        bad = h(t) > s
        if not np.any(bad):
            break
        t = np.where(bad, t / 2, t)
    for _ in range(80):
        ht = h(t)
        d = 1.0 + 1.0 / np.sinh(t) ** 2
        t = t - (ht - s) / d
    return t


def in_U0(z, maxit=300):
    z = np.array(z, dtype=complex)
    shape = z.shape
    z = z.ravel()
    res = np.zeros(z.shape, dtype=bool)
    idx = np.arange(z.size)
    with np.errstate(all="ignore"):
        for _ in range(maxit):
            if idx.size == 0:
                break
            w = z[idx]
            w = np.where(w.real < 0, -np.conj(w), w)
            bad = ~np.isfinite(w.real) | ~np.isfinite(w.imag)
            out = bad | (w.real >= PI / 2) | ((w.imag == 0) & (np.abs(w) >= XS))
            inn = (~out) & ((np.abs(w) < XS) | (w.real == 0))
            res[idx[inn]] = True
            keep = ~(out | inn)
            idx = idx[keep]
            z[idx] = f(w[keep])
    return res.reshape(shape)


def G(w, nsteps=900, newton=3, r0=1e-4, check=True):
    w = np.asarray(w, dtype=complex)
    shape = w.shape
    w = w.ravel()
    r = np.abs(w)
    zero = r == 0
    rr = np.where(zero, 1.0, r)
    u = np.where(zero, 1.0, w / rr)
    arg = np.angle(u)
    arg = np.where(arg > PI / 2 + 1e-9, arg - 2 * PI, arg)
    rs = np.minimum(rr, r0)
    z = (3 * rs) ** (1.0 / 3.0) * np.exp(1j * (arg + PI) / 3)
    with np.errstate(all="ignore"):
        for _ in range(8):
            t = np.tan(z)
            z = z + (f_acc(z) - rs * u) / (t * t)
        lr = np.log(rr / rs)
        for j in range(1, nsteps + 1):
            ws = rs * np.exp(lr * j / nsteps) * u
            for _ in range(newton):
                t = np.tan(z)
                z = z + (f_acc(z) - ws) / (t * t)
        for _ in range(6):
            t = np.tan(z)
            zn = z + (f_acc(z) - w) / (t * t)
            z = np.where(np.isfinite(zn.real) & np.isfinite(zn.imag), zn, z)
    z = np.where(zero, 0.0, z)
    if check:
        err = np.abs(f_acc(z) - w) / (np.abs(w) + (np.abs(w) > 1))
        ok = (err < 1e-7) & (z.real > -1e-9) & (z.real < PI / 2 + 1e-9) & (z.imag > -1e-9)
        ok |= zero
        if not np.all(ok):
            raise RuntimeError("G: continuation failed at %d of %d points (max err %.2e)"
                               % ((~ok).sum(), ok.size, np.nanmax(err)))
    return z.reshape(shape)


_S = np.concatenate([np.logspace(-280, -3, 3300, endpoint=False), np.logspace(-3, 0, 300, endpoint=False),
                     np.logspace(0, 6, 500)])
_RAYCACHE = {}


def ray(theta):
    theta = Fr(theta) % 1
    if theta in _RAYCACHE:
        return _RAYCACHE[theta]
    q, hlf, tq = Fr(1, 4), Fr(1, 2), Fr(3, 4)
    if theta == 0:
        r = -1j * _S
    elif theta == hlf:
        r = 1j * _S
    elif theta == q:
        r = XS * (1 - np.logspace(0, -9, 500))[1:] + 0j
    elif theta == tq:
        r = -ray(q)
    elif q < theta < hlf:
        r = G(ray(3 * theta % 1))
    elif 0 < theta < q:
        r = np.conj(ray(hlf - theta))
    elif hlf < theta < tq:
        r = -np.conj(ray(1 - theta))
    else:
        r = -ray(theta - hlf)
    _RAYCACHE[theta] = r
    return r


def leaves(n):
    if n == 0:
        return [(Fr(0), Fr(1, 2))]
    d = 2 * 3 ** n
    return [(Fr(m, d), Fr(m + 1, d)) for m in range(d) if m % 3 == 1]


def in_cantor(u):
    u = Fr(u)
    if u < 0 or u > 1:
        return False
    if u == 1:
        return True
    digs = []
    x = u
    for _ in range(80):
        if x == 0:
            break
        x *= 3
        d = int(x)
        digs.append(d)
        x -= d
    else:
        raise ValueError("not a triadic rational")
    if 1 not in digs:
        return True
    return digs[-1] == 1 and 1 not in digs[:-1]


def cantor_fn(u, depth=48):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    res = np.zeros_like(u)
    scale = 0.5
    x = u.copy()
    done = np.zeros(u.shape, dtype=bool)
    for _ in range(depth):
        x3 = 3 * x
        d = np.minimum(np.floor(x3), 2)
        one = (d == 1) & ~done
        res = np.where(one, res + scale, res)
        done |= one
        two = (d == 2) & ~done
        res = np.where(two, res + scale, res)
        x = x3 - d
        scale *= 0.5
    return res


def H_conj_exact(x, nbits=400):
    y = Fr(x) % 1
    bits = []
    dyadic = False
    for _ in range(nbits):
        y *= 2
        b = int(y)
        bits.append(b)
        y -= b
        if y == 0:
            dyadic = True
            break
    if dyadic:
        t = 0.0
        bits = bits[:-1]
    else:
        t = 0.5
    for b in reversed(bits):
        t = float(h_inv(t, +1 if b else -1))
    return t


def H_conj(x, nbits=60):
    x = np.asarray(x, dtype=float)
    y = x.copy()
    B = np.zeros(x.shape + (nbits,), dtype=bool)
    for k in range(nbits):
        y = 2 * y
        b = y >= 1
        B[..., k] = b
        y = y - b
    t = np.zeros(x.shape)
    started = np.zeros(x.shape, dtype=bool)
    for k in range(nbits - 1, -1, -1):
        b = B[..., k]
        tp = h_inv(t, +1)
        tm = h_inv(t, -1)
        tn = np.where(b, tp, tm)
        t = np.where(started, tn, 0.0)
        started = started | b
    return t

def boettcher_angle(z, maxit=500, delta=0.05, chunk=150000):
    z = np.asarray(z, dtype=complex)
    shape = z.shape
    z = z.ravel()
    out = np.full(z.shape, np.nan)
    for c0 in range(0, z.size, chunk):
        w = z[c0:c0 + chunk].copy()
        n = w.size
        quad = np.zeros((maxit, n), dtype=np.int8)
        steps = np.full(n, -1, dtype=np.int32)
        thN = np.full(n, np.nan)
        idx = np.arange(n)
        with np.errstate(all="ignore"):
            for k in range(maxit):
                if idx.size == 0:
                    break
                zz = w[idx]
                fin = np.isfinite(zz.real) & np.isfinite(zz.imag) & (np.abs(zz.real) < PI / 2)
                small = fin & (np.abs(zz) < delta)
                if np.any(small):
                    zs = zz[small]
                    b = 1j * zs * (1 + 2 * zs * zs / 15)
                    thN[idx[small]] = (np.angle(b) / (2 * PI)) % 1.0
                    steps[idx[small]] = k
                keep = fin & ~small
                idx = idx[keep]
                zz = zz[keep]
                j = np.where(zz.real > 0, np.where(zz.imag > 0, 1, 0), np.where(zz.imag > 0, 2, 3))
                quad[k, idx] = j
                w[idx] = f(zz)
        th = thN.copy()
        for k in range(maxit - 1, -1, -1):
            sel = steps > k
            if not np.any(sel):
                continue
            centre = (quad[k, sel] + 0.5) / 4.0
            cand = (th[sel][None, :] + np.arange(3)[:, None]) / 3.0
            d = np.abs(cand - centre[None, :])
            d = np.minimum(d, 1 - d)
            th[sel] = cand[np.argmin(d, axis=0), np.arange(cand.shape[1])]
        out[c0:c0 + chunk] = np.where(steps >= 0, th, np.nan)
    return out.reshape(shape)


def gap_level(theta, depth=14):
    u = (2 * np.asarray(theta, dtype=float)) % 1.0
    lev = np.full(u.shape, depth + 1, dtype=np.int32)
    done = np.zeros(u.shape, dtype=bool)
    for dgt in range(1, depth + 1):
        u = 3 * u
        d = np.minimum(np.floor(u), 2)
        hit = (d == 1) & ~done
        lev[hit] = dgt
        done |= hit
        u = u - d
    return lev
