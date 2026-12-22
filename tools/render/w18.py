"""18 — Buco nero di Schwarzschild: geodetiche nulle integrate davvero (RK4), disco di accrescimento sottile e soffice,
effetto Doppler, redshift gravitazionale, corpo nero, stelle deviate dalla lente. Numpy puro, luce lineare."""
import numpy as np, math
import zl
from zl import smooth
import w1 as sp
from w1 import F, bbcol, film, field, splat, glow, _GX, _GY

R0 = 60.                                   # distanza dell'osservatore (in masse M)
INC, ROLL = math.radians(79), math.radians(-13)      # inclinazione e rollio del disco
CX, CY = 500., 527.                        # centro dell'ombra
SHADOW = 128.                              # raggio dell'ombra in unità di scena
RIN, ROUT = 5.8, 14.8                      # bordi del disco (M)
BC = math.sqrt(27.)
FOC = SHADOW / math.tan(math.asin(BC * math.sqrt(1 - 2 / R0) / R0))
NPH, DPH = 1500, 3.35 * math.pi / 1500


def geodesics():
    """Tabella u(b, φ) = M/r lungo ogni raggio, infittita attorno al parametro d'impatto critico."""
    if 'u' in sp._cache: return sp._cache['u'], sp._cache['end']
    t = np.linspace(0, 1, 1600); lo = BC * (1 - 10 ** (-6.5 * t)); hi = BC * (1 + 10 ** (-6.5 * t + .95))[::-1]; b = np.r_[lo, hi]
    u = np.full_like(b, 1 / R0); v = np.sqrt(1 / np.maximum(b, 1e-3) ** 2 - u * u * (1 - 2 * u)); tab = np.zeros((len(b), NPH), F); end = np.full(len(b), np.nan)
    f = lambda q: -q + 3 * q * q
    for i in range(NPH):
        tab[:, i] = u; k1, l1 = v, f(u); k2, l2 = v + DPH / 2 * l1, f(u + DPH / 2 * k1); k3, l3 = v + DPH / 2 * l2, f(u + DPH / 2 * k2); k4, l4 = v + DPH * l3, f(u + DPH * k3)
        un = u + DPH / 6 * (k1 + 2 * k2 + 2 * k3 + k4); v = v + DPH / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        esc = (un < 0) & (u >= 0) & np.isnan(end); end[esc] = (i + u[esc] / (u[esc] - un[esc])) * DPH; out = (un < 0) | (u < 0); cap = (un > .6)
        u = np.where(out, -.05, np.where(cap, .6, un)); v = np.where(out | cap, 0, v)
    sp._cache['u'], sp._cache['end'], sp._cache['b'] = tab, end, b; return tab, end


def bindex(b):
    d = b / BC - 1; n = 1600
    lo = np.clip(-np.log10(np.maximum(-d, 1e-7)) / 6.5, 0, 1) * (n - 1); hi = n + (1 - np.clip((.95 - np.log10(np.maximum(d, 1e-7))) / 6.5, 0, 1)) * (n - 1)
    return np.where(d < 0, lo, hi)


def lookup(tab, bi, ph):
    i = np.clip(bi, 0, tab.shape[0] - 1.001); j = np.clip(ph / DPH, 0, NPH - 1.001); i0, j0 = i.astype(np.int32), j.astype(np.int32); a, c = (i - i0).astype(F), (j - j0).astype(F); k = i0 * NPH + j0
    return (tab.take(k) * (1 - c) + tab.take(k + 1) * c) * (1 - a) + (tab.take(k + NPH) * (1 - c) + tab.take(k + NPH + 1) * c) * a


def pnoise(x, t, n, seed):
    """Rumore di gradiente periodico in t (n celle sul giro)."""
    y = t * n; fx, fy = np.floor(x), np.floor(y); ix, iy = fx.astype(np.int32) + seed * 57, fy.astype(np.int32); fx, fy = (x - fx).astype(F), (y - fy).astype(F)
    u, v = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy); x0, x1 = (ix & 255) << 8, ((ix + 1) & 255) << 8; y0, y1 = ((iy % n) + seed * 31) & 255, (((iy + 1) % n) + seed * 31) & 255
    def g(a, b, dx, dy): i = a | b; return _GX.take(i) * dx + _GY.take(i) * dy
    a = g(x0, y0, fx, fy); b = g(x1, y0, fx - 1, fy); c = g(x0, y1, fx, fy - 1); d = g(x1, y1, fx - 1, fy - 1); a += u * (b - a); c += u * (d - c); return (a + v * (c - a)) * F(1.5)


def pfbm(x, t, fr, n, octs, seed, gain, pix):
    s = 0; a = 1.; tot = 0.
    for o in range(octs):
        k = float(np.clip(1.6 - 2.2 * fr * pix, 0, 1))
        if k > 0: s = s + a * k * pnoise(x * fr + o * 7.3, t, n, seed + o)
        tot += a; a *= gain; fr *= 2.0; n *= 2
    return s / tot


LAYERS = np.linspace(2.1, -2.1, 13); H = .019


def gas(r, az, s, pix):
    """Densità ed eccesso di temperatura del gas: strie stirate dalla rotazione differenziale."""
    t = az / (2 * math.pi); lr = np.log(r)
    big = pfbm(lr * 3.2, t - .35 * lr, 1., 3, 3, 3, .5, 0)                                       # onde a grande scala
    wv = pfbm(lr * 6 + s * 3, t - .5 * lr, 1.3, 11, 5, 51, .62, pix * 1.2)                        # vortici: spezzano le strie
    x = r + s * 9 + .42 * wv + .3 * big; tw = t - .62 * lr
    st = pfbm(x, tw, .95, 4, 8, 11, .70, pix); st2 = pfbm(x + s * 9, t - 1.0 * lr + .01 * wv, 3.4, 13, 7, 29, .72, pix); st3 = pfbm(lr * 9, t - .8 * lr, 1.6, 22, 7, 71, .68, pix * 1.5)
    d = np.clip(.42 + .8 * big + 1.75 * st + 1.25 * st2 + .75 * st3, 0, None) ** 2.0
    edge = smooth(RIN - .1, RIN + 1.0, r + .7 * st + .4 * wv) * (1 - smooth(ROUT - 5.4, ROUT, r + 2.6 * st + 1.8 * big + 1.2 * wv))
    return d * edge, st + .8 * st2 + .5 * st3


def disk(X, Y, pix):
    tab, _ = geodesics(); dx, dy = X - CX, CY - Y; c, s = math.cos(ROLL), math.sin(ROLL); a, e = dx * c + dy * s, -dx * s + dy * c
    rho = np.hypot(a, e) + 1e-6; ca, sa = a / rho, e / rho; psi = np.arctan(rho / FOC); b = R0 * np.sin(psi) / math.sqrt(1 - 2 / R0); bi = bindex(b)
    ci, si = math.cos(INC), math.sin(INC); A = np.sqrt(ci * ci + sa * sa * si * si); p0 = np.arctan2(sa * si, ci); lam = b * ca * si
    col = np.zeros(X.shape + (3,), F); tr = np.ones(X.shape, F); pm = pix * BC / SHADOW                    # pixel in M
    for n in range(3):
        for i, k in enumerate(LAYERS if n == 0 else LAYERS[::-1] if n == 1 else np.zeros(6)):
            if n == 2: bo = b + (i - 2.5) / 6 * pm * 2; bi = bindex(bo)                       # anello fotonico: più sottile del pixel, va mediato in b
            z = k * H; q = z / A; ok = np.abs(q) < .97; ac = np.arccos(np.clip(q, -.97, .97)); ph = p0 + (ac if n == 0 else 2 * math.pi - ac if n == 1 else 2 * math.pi + ac)
            u = lookup(tab, bi, ph); m = ok & ((n < 2) or (bo > 5.213)) & (u > 1 / (ROUT + 1.5)) & (u < 1 / (RIN - 1.)) & (tr > .004)
            if not m.any(): continue
            r = 1 / u[m]; cp, spn = np.cos(ph[m]), np.sin(ph[m]); az = np.arctan2(cp * si - spn * sa[m] * ci, spn * ca[m])
            dens, dt = gas(r, az, z, pm * (1 + 3 * n)) if n < 2 else (.8 * smooth(RIN, RIN + 1, r) * (1 - smooth(9, 13, r)), 0.); w = math.exp(-k * k / 2) * .54 * (1 if n < 2 else 1.4)
            g = np.sqrt(1 - 3 / r) / (1 + r ** -1.5 * lam[m]) / math.sqrt(1 - 2 / R0)
            path = np.minimum(1 / np.sqrt(A[m] ** 2 - z * z), 5.5); tau = dens * w * path * .34 * (1 if n < 2 else smooth(5.212, 5.252, bo[m]))
            T = 5000 * (RIN / r) ** .85 * (1 + .30 * dt) * g ** .8; j = (RIN / r) ** 1.75 * g ** 1.4 * np.clip(1 + 1.5 * dt, .12, 2.6) * 1.22
            al = 1 - np.exp(-tau); col[m] += (tr[m] * al * j)[..., None] * bbcol(T).astype(F) * np.array([1, .86, .72], F); tr[m] *= np.exp(-tau * .85)
    return col, tr


def scene(X, Y, pix): return disk(X, Y, pix)[0]


def lensed_stars():
    """Ogni stella lontana produce due immagini: equazione della lente risolta sulla tabella delle geodetiche."""
    if 'ls' in sp._cache: return sp._cache['ls']
    _, end = geodesics(); b = sp._cache['b']; ok = ~np.isnan(end) & (b > BC); bb, ee = b[ok], end[ok]; o = np.argsort(ee); bb, ee = bb[o], ee[o]
    rng = np.random.default_rng(1810); n = 1500; q = rng.uniform(-.62, .62, (2, n)); d = np.hypot(*q); an = np.arctan2(q[1], q[0]); f = np.minimum(.08 * (rng.random(n) + .003) ** -.72, 2.4); T = rng.choice([3400, 4500, 5800, 7600, 11000], n)
    X, Y, L, C = [], [], [], []
    for sg, gm in ((1, math.pi - d), (-1, math.pi + d)):
        bi = np.interp(gm, ee, bb, left=np.nan, right=np.nan); ps = np.arcsin(np.clip(bi * math.sqrt(1 - 2 / R0) / R0, 0, 1)); rh = FOC * np.tan(ps); db = (np.interp(gm + 1e-3, ee, bb) - np.interp(gm - 1e-3, ee, bb)) / 2e-3 / R0
        mu = np.clip(np.abs(ps / np.maximum(d, 2e-3) * db), 0, 6); k = np.isfinite(rh) & (mu * f > .004)
        X.append(CX + sg * (rh * np.cos(an))[k]); Y.append(CY + sg * (rh * np.sin(an))[k]); L.append((mu * f)[k]); C.append(T[k])
    c = bbcol(np.concatenate(C)); sp._cache['ls'] = np.concatenate(X), np.concatenate(Y), np.concatenate(L).astype(F), c / c.max(-1, keepdims=True); return sp._cache['ls']


def image(x, y, w, px):
    a = field(scene, x, y, w, px, 2); X, Y, L, C = lensed_stars(); k = disk(X, Y, .5)[1]; splat(a, X, Y, L * k, C, x, y, w, .22)
    a += glow('g18', lambda *q: field(scene, *q, 1), x, y, w, px, (4, 16, 55), (.09, .05, .03))
    return film(a + np.array([.0050, .0050, .0076], F), 1.0, 12.)


if __name__ == '__main__':
    zl.main(18, None, image=image, details=[(500, 500, 240)])
