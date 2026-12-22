"""0 — Universo: campo profondo in stile Hubble/JWST. Centinaia di galassie procedurali (spirali vere, ellittiche, di taglio,
ad anello, irregolari), un ammasso con lente gravitazionale calcolata, stelle con punte di diffrazione. Numpy puro."""
import numpy as np, math
import zl
from zl import smooth
import w1 as sp
from w1 import F, noise, fbm, bbcol, film, spikes, glow

PORTAL = (620, 420)
CL = (372, 428)                                      # ammasso-lente


def stamp(buf, cx, cy, q, fn, x, y, w, ss=2):
    """Somma fn(dx, dy, pixel) → RGB su una finestra di semilato q attorno a (cx, cy), con ss×ss campioni."""
    px = buf.shape[0]; u = px / w; x0, x1 = [int(np.clip(round((cx + d - x + w / 2) * u), 0, px)) for d in (-q - 1 / u, q + 1 / u)]; y0, y1 = [int(np.clip(round((cy + d - y + w / 2) * u), 0, px)) for d in (-q - 1 / u, q + 1 / u)]
    if x1 <= x0 or y1 <= y0: return
    gx = (np.arange(x0 * ss, x1 * ss) + .5) / ss / u + x - w / 2 - cx; gy = (np.arange(y0 * ss, y1 * ss) + .5) / ss / u + y - w / 2 - cy
    X, Y = np.meshgrid(gx.astype(F), gy.astype(F)); a = fn(X, Y, 1 / u / ss); buf[y0:y1, x0:x1] += a.reshape(y1 - y0, ss, x1 - x0, ss, 3).mean((1, 3)).astype(F)


def rot(X, Y, pa): c, s = math.cos(pa), math.sin(pa); return X * c + Y * s, -X * s + Y * c


def A(*v): return np.array(v, F)


# ---------------------------------------------------------------- tipi di galassia
def spiral(X, Y, pix, R, pa, inc, m=2, K=3., bar=0., hand=1, seed=1, blue=1., dust=1., lum=1., clump=1., ring=0., old=A(1, .7, .42), yc=A(.42, .66, 1.2), bul=1., oct=6):
    """Spirale a m bracci logaritmici; R = raggio visibile; inc = inclinazione (rad)."""
    a, b = rot(X, Y, pa); sx, sy = a / R, b / R; ci = max(math.cos(inc), .2); x, y = sx, sy / ci * hand; p = pix / R / ci ** .5; k = seed * 13 % 400
    wx, wy = fbm(x, y, 2.1, 3, k + 1), fbm(x, y, 2.1, 3, k + 9); r0 = np.hypot(x, y) + 1e-4; x1, y1 = x + .075 * wx, y + .075 * wy; r = np.hypot(x1, y1) + 1e-4; th = np.arctan2(y1, x1)
    rb = max(bar, .1); lg = np.log(r / rb + .04)
    def un(q): t = -q * lg; c, s = np.cos(t), np.sin(t); return x1 * c - y1 * s, x1 * s + y1 * c
    tx, ty = .011 * fbm(x, y, 21., 4, k + 91, .6, p), .011 * fbm(x, y, 21., 4, k + 97, .6, p); x1 = x1 + tx; y1 = y1 + ty; ux, uy = un(K * .55); vx, vy = un(K * .22); per = 2 * math.pi / m; d = (np.mod(th - K * lg + per / 2, per) - per / 2) * r / math.hypot(1, K)
    wd = (.05 + .085 * r) * 2 / (m ** .6) ; arm = np.exp(-(d / wd) ** 2) * smooth(rb * .7, rb * 1.25, r); out = 1 - smooth(.68, 1.02, r0 + .12 * wx + .09 * wy)
    cl = fbm(ux, uy, 6., min(oct, 4), k + 21, .55, p); c2 = fbm(vx, vy, 12., oct, k + 33, .62, p); c3 = fbm(x, y, 30., max(oct - 1, 2), k + 39, .66, p); cc = np.clip(.40 + clump * (.75 * cl + .85 * c2 + .6 * c3), 0, None) ** 1.7
    br = np.clip(.75 + 1.2 * fbm(vx, vy, 3., 2, k + 45), .15, 1.6)
    yo = (arm ** 1.2 * br * (.2 + 2.2 * cc) + .11 * (.2 + 1.5 * cc) * smooth(rb * .6, rb * 1.3, r)) * np.exp(-r0 * 2.0) * out * 1.35 * blue
    if ring: yo = yo * .35 + np.exp(-((r - ring) / .075) ** 2) * (.3 + 2.6 * cc) * .75 * blue
    fd = np.clip(fbm(ux + .02 * c2, uy + .02 * cl, 6.5, oct, k + 57, .62, p, True) * 1.9 - .6, 0, None) ** 1.2 + .8 * np.clip(fbm(vx, vy, 11., oct, k + 69, .64, p, True) * 1.9 - .64, 0, None) ** 1.2
    lane = np.exp(-((d - wd * .95 + .02 * cl) / (wd * .42)) ** 2) * smooth(rb * .6, rb * 1.1, r); near = 1 + .55 * math.sin(inc) * np.clip(sy / (np.hypot(sx, sy) + .05) , -1, 1)       # il lato vicino mostra più polvere
    tau = dust * (lane * (.35 + 2.4 * fd) * 1.5 + (.25 + .7 * arm) * fd * 1.2) * np.exp(-r0 * .9) * out * near * smooth(.05, .22, r0); T = np.exp(-tau[..., None] * A(.6, 1., 1.45))
    rs = np.hypot(sx, sy * (1 + .5 * math.sin(inc))) + 1e-4; di = .62 * np.exp(-r0 * 3.5) * (1 + .5 * arm) * out
    ba = .6 * np.exp(-((np.abs(x) / (rb * .92)) ** 2.8 + (np.abs(y) / (rb * .27)) ** 1.8)) if bar else 0.
    bu = bul * (1.3 / (1 + (rs / .05) ** 2) ** 1.05 * np.exp(-rs * 2.2) + 3.5 * np.exp(-(rs / .018) ** 1.2) * min(1, .02 / max(p, 1e-6)))
    l = ((di + ba)[..., None] * old + yo[..., None] * yc) * (.1 + .9 * T) + bu[..., None] * (old * A(1, 1, .92)) * (.3 + .7 * T)
    hii = np.clip(noise(x * 30, y * 30, k + 81) * 1.7 - .72, 0, None) ** 1.3 * np.clip(cc * 1.5, 0, 1.4) * arm * out * np.exp(-r0) * blue * 2.4 * float(np.clip(1.5 - 40 * p, .1, 1)); return lum * (l + hii[..., None] * A(1.3, .22, .42))


def elliptical(X, Y, pix, R, pa, q=.75, col=A(1, .74, .46), lum=1.):
    a, b = rot(X, Y, pa); r = np.hypot(a, b / q); rc = .045 * R; rr = np.hypot(r, .35 * pix)
    i = 1.6 / (1 + (rr / rc) ** 2) ** .92 * np.exp(-r / R * 2.4); return lum * i[..., None] * (col ** np.clip(1.15 - .25 * r[..., None] / R, .7, 1.2))


def edgeon(X, Y, pix, R, pa, seed=1, col=A(1, .72, .46), blue=.5, dust=1., lum=1., bul=1.):
    """Galassia vista di taglio: disco sottile, nucleo a lente, corsia di polvere sfrangiata."""
    a, b = rot(X, Y, pa); x, y = a / R, b / R; p = pix / R; k = seed * 17 % 400; y = y + .012 * np.sin(x * 2.6 + seed); n = fbm(x * .5, y * 1.6, 9., 5, k, .62, p); n2 = fbm(x, y, 16., 5, k + 9, .62, p, True)
    h = .036 + .02 * np.abs(x); d = np.exp(-np.abs(x) * 2.9) * (1 - smooth(.72, 1.02, np.abs(x) + .1 * n)); th = np.hypot(.6 * pix / R, h); s = d / np.cosh(np.clip(y / th, -30, 30)) ** 1.4 * h / th
    hz = .35 * d / np.cosh(np.clip(y / .1, -30, 30)); r = np.hypot(x, y * 1.45); bu = bul * (1.7 / (1 + (r / .055) ** 2) ** 1.1) * np.exp(-r * 4.5)
    l = s[..., None] * (col * .85 + A(.4, .62, 1.2) * blue * smooth(.15, .7, np.abs(x))[..., None] * (1 + 1.6 * n[..., None])) + hz[..., None] * col * .3 + bu[..., None] * col
    ht = .017 + .012 * n2; tau = dust * 2.6 * np.exp(-((y + .006 * np.sin(x * 5 + seed) + .012 * n) / np.hypot(ht, .5 * p)) ** 2) * (.45 + 1.2 * n2) * np.exp(-np.abs(x) * 1.6) * (1 - smooth(.6, .95, np.abs(x)))
    return lum * l * np.exp(-tau[..., None] * A(.6, 1., 1.5))


def tail(X, Y, pix, rho, w, seed=1, lum=1.):
    """Coda mareale: arco di stelle strappate da un incontro fra galassie (centro dell'arco nell'origine)."""
    r = np.hypot(X, Y); t = np.mod(np.arctan2(Y, X), 2 * math.pi) / math.pi; n = fbm(X / rho, Y / rho, 6., 5, seed, .6, pix / rho); wd = w * (.35 + 1.1 * t)
    i = np.exp(-((r - rho * (.86 + .5 * t * t) + .5 * w * n) / wd) ** 2) * smooth(0, .12, t) * np.exp(-2.6 * t) * (1 - smooth(.7, 1.1, t)) * np.clip(.7 + 1.3 * n, .1, None); return lum * i[..., None] * A(.72, .76, .95)


def irregular(X, Y, pix, R, pa, q=.6, seed=1, lum=1., col=A(.5, .72, 1.15)):
    a, b = rot(X, Y, pa); x, y = a / R, b / R / q; p = pix / R; k = seed % 390; n = fbm(x, y, 2.4, 6, k, .55, p); n2 = fbm(x, y, 9., 5, k + 5, .62, p); x1, y1 = x + .30 * n, y + .30 * fbm(x, y, 1.6, 3, k + 11)
    r = np.hypot(x1 - .08, y1); fade = 1 - smooth(.7, 1.1, np.hypot(a, b) / R); body = np.exp(-r * 4.2) * fade * (1 + .5 * n); br = np.exp(-(np.abs(x1 + .05) / .34) ** 2 - (np.abs(y1) / .11) ** 2) * fade
    kn = np.clip(n2 * 2.4 - .5, 0, None) ** 1.5 * np.exp(-(r * 1.9) ** 2) * fade; tau = np.clip(fbm(x1, y1, 4., 5, k + 21, .6, p, True) * 1.8 - .75, 0, None) * np.exp(-(r * 1.8) ** 2) * 1.6
    return lum * ((body * .75 + br * .38)[..., None] * (.55 * col + .45 * A(1, .82, .62)) * np.exp(-tau[..., None] * A(.6, 1., 1.4)) + (kn * 1.5)[..., None] * A(.6, .8, 1.2))


# ---------------------------------------------------------------- catalogo
D = math.radians
HERO = [  # x, y, R, angolo, inclinazione, opzioni
    (292, 636, 52, D(28), D(50), dict(m=2, K=3.3, bar=0., seed=3, clump=1.1, lum=1.05)),
    (226, 296, 41, D(-62), D(34), dict(m=2, K=2.9, bar=.24, seed=14, hand=-1, lum=.95)),
    (772, 702, 44, D(112), D(60), dict(m=2, K=3.6, seed=22, old=A(1, .74, .5), yc=A(.6, .76, 1.1), lum=.95, dust=1.3)),
    (452, 764, 35, D(8), D(42), dict(m=3, K=2.5, seed=31, hand=-1, blue=1.15, lum=.9)),
    (704, 226, 33, D(-32), D(63), dict(m=2, K=3.1, seed=40, blue=1.2, lum=1.)),
    (156, 476, 27, D(82), D(66), dict(m=2, K=3.2, seed=57, lum=.85)),
    (500, 292, 23, D(40), D(22), dict(m=4, K=2.3, seed=66, blue=1.15, clump=1.3, lum=.8)),
    (838, 452, 24, D(15), D(28), dict(m=2, K=2.6, bar=.3, seed=71, lum=.8, hand=-1)),
    (610, 610, 21, D(140), D(45), dict(m=2, K=2.8, seed=85, old=A(1, .58, .28), yc=A(.95, .72, .7), lum=.75)),
    (372, 176, 18, D(20), D(36), dict(m=2, K=3., seed=93, old=A(1, .55, .25), yc=A(1, .68, .55), hand=-1, lum=.7)),
    (578, 846, 22, D(-50), D(30), dict(m=5, K=2.2, seed=102, blue=1.2, clump=1.4, lum=.7)),
    (806, 318, 18, D(70), D(15), dict(m=2, K=2., seed=117, ring=.62, blue=1.3, bul=1.6, dust=.3, lum=.75)),
    (688, 520, 16, D(-15), D(50), dict(m=2, K=3., seed=125, hand=-1, lum=.8)),
    (384, 868, 17, D(60), D(55), dict(m=2, K=2.7, seed=131, old=A(1, .62, .33), yc=A(.8, .75, .9), lum=.6)),
    (556, 118, 16, D(-10), D(40), dict(m=3, K=2.6, seed=144, hand=-1, lum=.6)),
    (262, 804, 16, D(100), D(20), dict(m=2, K=2.5, bar=.28, seed=151, old=A(1, .6, .3), yc=A(1, .7, .6), lum=.6)),
    (868, 588, 16, D(35), D(48), dict(m=2, K=3.2, seed=163, lum=.55)),
    (118, 616, 15, D(-40), D(52), dict(m=2, K=2.8, seed=178, hand=-1, lum=.5))]
HERO += [(552, 580, 15, D(35), D(48), dict(m=2, K=2.2, seed=191, blue=1.3, clump=1.4, lum=.9)), (556, 598, 9, D(-30), D(35), dict(m=2, K=2.4, seed=203, hand=-1, old=A(1, .66, .36), yc=A(.8, .78, .95), lum=.95))]
EDGE = [(430, 566, 28, D(-38), dict(seed=2, lum=.9)), (634, 742, 34, D(17), dict(seed=5, blue=.8, bul=.7, lum=.85)), (424, 232, 20, D(-55), dict(seed=8, lum=.8, col=A(1, .6, .32))), (800, 578, 18, D(74), dict(seed=11, lum=.7)),
        (196, 384, 15, D(20), dict(seed=13, blue=1.1, bul=.4, lum=.7)), (736, 380, 14, D(-20), dict(seed=17, lum=.65)), (520, 660, 12, D(62), dict(seed=19, bul=.4, blue=1.2, lum=.65)), (328, 500, 11, D(88), dict(seed=23, lum=.6, col=A(1, .5, .22))), (640, 300, 12, D(8), dict(seed=29, lum=.6))]
ELL = [(262, 712, 21, .8, .5), (214, 700, 13, .7, .3), (756, 640, 13, .85, .35), (176, 668, 16, .9, .32), (566, 396, 9, .75, .35), (470, 408, 10, .8, .3), (700, 598, 9, .6, .3), (330, 330, 11, .8, .3), (850, 236, 12, .85, .25), (482, 690, 9, .7, .3), (300, 232, 9, .75, .3)]
STARS = [(512, 188, 2.6, 9800, 58), (826, 386, 1.5, 4600, 40), (196, 762, 2.0, 7600, 50), (690, 822, 1.4, 11000, 38), (338, 118, .5, 5200, 19), (906, 640, .3, 6500, 15), (92, 318, .28, 8800, 14), (548, 540, .22, 6000, 11), (744, 142, .25, 4000, 12)]


def edge_fade(x, y): return 1 - .82 * smooth(270, 490, np.hypot(np.asarray(x) - 500, np.asarray(y) - 500))


def web():
    """Densità della ragnatela cosmica: le galassie si addensano lungo i filamenti."""
    g = (np.arange(400) + .5) * 2.5; X, Y = np.meshgrid(g, g); return X, Y, dens(X, Y)


def dens(X, Y):
    a, b = X / 1000 + .12 * fbm(X / 1000, Y / 1000, 2.6, 3, 5), Y / 1000 + .12 * fbm(X / 1000, Y / 1000, 2.6, 3, 9); return np.clip(fbm(a, b, 3.1, 3, 77, .5, 0, True) * 1.7 - .35, 0, None) ** 1.6


def catalog():
    """Migliaia di galassie lontane: (x, y, raggio, tipo, colore, luce, angolo, assi, seme)."""
    if 'cat' in sp._cache: return sp._cache['cat']
    rng = np.random.default_rng(2024); X, Y, d = web(); c = np.cumsum((d + .24).ravel() * edge_fade(X, Y).ravel() ** 1.8); n = 10500; nm = 760
    i = np.searchsorted(c, rng.uniform(0, c[-1], n)).clip(0, c.size - 1); i[-nm:] = rng.permutation(np.searchsorted(c, rng.uniform(0, c[-1], nm))).clip(0, c.size - 1); x, y = (i % 400 + rng.random(n)) * 2.5, (i // 400 + rng.random(n)) * 2.5
    big = np.array([(h[0], h[1], h[2]) for h in HERO] + [(h[0], h[1], h[2]) for h in EDGE] + [(h[0], h[1], h[2] * .5) for h in ELL]); s = .42 * (rng.random(n) + .0012) ** -.42; s = np.minimum(s, 2.4); s[-nm:] = np.minimum(1.9 * (rng.random(nm) + .01) ** -.42, 8.5)
    ok = np.hypot(x - PORTAL[0], y - PORTAL[1]) > 50 + s * 2
    for bx, by, br in big: ok &= np.hypot(x - bx, y - by) > br * .9 + s
    z = np.clip(rng.beta(1.6, 1.8, n) - (s - 1) * .05, .02, 1); cat = [v[ok] for v in (x, y, s, rng.random(n), z, rng.uniform(.35, 1, n), rng.uniform(0, math.pi, n), rng.uniform(.28, 1, n), rng.integers(1, 390, n))]
    o = np.argsort(cat[2]); sp._cache['cat'] = [v[o] for v in cat]; return sp._cache['cat']


def zcol(z, t):
    """Colore apparente: azzurre e bianche vicine, dorate a metà, arancio-rosse le più lontane."""
    k = np.array([0, .3, .55, .8, 1.]); c = np.array([[.62, .78, 1.15], [1., .92, .85], [1., .72, .42], [1., .46, .2], [1., .26, .1]]) if t > .35 else np.array([[.42, .66, 1.2], [.55, .76, 1.15], [.95, .85, .8], [1., .6, .36], [1., .34, .16]])
    return np.array([np.interp(z, k, c[:, j]) for j in range(3)], F)


def far(buf, x, y, w):
    X, Y, S, Tp, Z, L, PA, Q, SD = catalog(); fd = edge_fade(X, Y); vis = (np.abs(X - x) < w / 2 + 3 * S + 2) & (np.abs(Y - y) < w / 2 + 3 * S + 2)
    for i in np.flatnonzero(vis):
        s, t, col, lum, pa, q, sd = float(S[i]), Tp[i], zcol(Z[i], Tp[i]), float(L[i] * fd[i]), float(PA[i]), float(Q[i]), int(SD[i])
        if s < 2.4 or (t > .8 and s < 4):                                            # macchie minuscole
            def f(a, b, p, s=s, q=q, pa=pa, col=col, lum=lum):
                a, b = rot(a, b, pa); e = .30 * p; r2 = (a * a) / (s * s * .16 + e) + (b * b) / (s * s * q * q * .16 + e); k = 1 / math.sqrt((1 + e / (.16 * s * s)) * (1 + e / (.16 * s * s * q * q)))
                return (lum * .62 * k / (1 + r2) ** 1.7)[..., None] * col
            stamp(buf, X[i], Y[i], s * 2.6, f, x, y, w, 2)
        elif t < .5: stamp(buf, X[i], Y[i], s * 1.6, lambda a, b, p: spiral(a, b, p, s * 1.5, pa, math.acos(max(q, .3)), m=2 + sd % 2, K=2.2 + (sd % 7) * .2, bar=.3 * (sd % 3 == 0), hand=1 - 2 * (sd % 2), seed=sd, old=zcol(min(Z[i] + .3, 1), 1), yc=col, lum=lum * .85, oct=4, clump=1.2), x, y, w)
        elif t < .66: stamp(buf, X[i], Y[i], s * 1.7, lambda a, b, p: edgeon(a, b, p, s * 1.6, pa, sd, zcol(min(Z[i] + .15, 1), 1), .6, .9, lum * .8, .3 + q), x, y, w)
        elif t < .74: stamp(buf, X[i], Y[i], s * 1.6, lambda a, b, p: irregular(a, b, p, s * 1.4, pa, .4 + .6 * q, sd, lum * .9, col), x, y, w)
        else: stamp(buf, X[i], Y[i], s * 2.2, lambda a, b, p: elliptical(a, b, p, s * 2, pa, .5 + .5 * q, zcol(min(Z[i] * .6 + .35, 1), 1), lum * .55), x, y, w)


# ---------------------------------------------------------------- ammasso e lente gravitazionale
def members():
    rng = np.random.default_rng(88); n = 84; r = 82 * rng.random(n) ** 1.25 + 5; a = rng.uniform(0, 2 * math.pi, n); ex = D(-28); u, v = r * np.cos(a) * 1.25, r * np.sin(a) * .72
    return CL[0] + u * math.cos(ex) - v * math.sin(ex), CL[1] + u * math.sin(ex) + v * math.cos(ex), np.clip(rng.lognormal(1.5, .45, n), 1.9, 11), rng.uniform(0, math.pi, n), rng.uniform(.6, 1, n), rng.uniform(.4, .8, n)


def lensed(X, Y, pix):
    """Galassie di sfondo viste attraverso la massa dell'ammasso: gli archi escono dall'equazione della lente."""
    ex = D(-28); mx, my, ms, *_ = members(); a, b = rot(X, Y, ex); q = .66; e = np.sqrt(36 + q * a * a + b * b / q); ax, ay = 33 * q * a / e, 33 * b / q / e; bx, by = a * .93 - ax, b * 1.07 - ay
    bx, by = bx * math.cos(ex) - by * math.sin(ex), bx * math.sin(ex) + by * math.cos(ex)
    for x0, y0, s in zip(mx, my, ms):
        if s < 3.2: continue
        u, v = X - (x0 - CL[0]), Y - (y0 - CL[1]); d = np.sqrt(u * u + v * v + 1.5); g = s * .42 * np.exp(-d / 7) / d; bx = bx - g * u; by = by - g * v          # aloni troncati
    rng = np.random.default_rng(404); out = np.zeros(X.shape + (3,), F); r = np.hypot(X, Y); mask = (1 - smooth(70, 96, r)) * smooth(20, 30, r)
    for j in range(58):
        near = j < 16; rr = (rng.uniform(2, 13) if near else 8 + 34 * rng.random() ** .7); t = rng.uniform(0, 2 * math.pi); s = rng.uniform(.55, 1.15) if near else rng.uniform(.3, .85)      # vicine alla caustica = archi giganti
        pa = rng.uniform(0, math.pi); qq = rng.uniform(.4, 1); c = zcol(rng.uniform(.0, 1), rng.random()); L = rng.uniform(.4, .8); k = int(rng.integers(1, 380))
        u, v = rot(bx - rr * math.cos(t), by - rr * math.sin(t), pa); v = v / qq; d2 = (u * u + v * v) / (s * s); m = d2 < 14
        if not m.any(): continue
        g = np.exp(-1.7 * np.sqrt(d2[m] + .02)) * np.clip(.75 + 1.1 * noise(u[m] * 1.7 / s, v[m] * 1.7 / s, k), .1, None); out[m] += (g * L * 1.0)[:, None] * c
    return out * (mask * (.62 + .38 * (.8 * X + .6 * Y) / (r + 1)))[..., None]


def cluster(buf, x, y, w):
    stamp(buf, *CL, 100, lensed, x, y, w, 2)
    def halo(X, Y, p):
        a, b = rot(X, Y, D(-28)); r = np.hypot(a, b / .68); return (.15 / (1 + (r / 17) ** 2) ** 1.1 * (1 - smooth(60, 150, r)))[..., None] * A(1, .74, .5)
    stamp(buf, *CL, 150, halo, x, y, w, 1); stamp(buf, *CL, 60, lambda X, Y, p: elliptical(X, Y, p, 46, D(-28), .72, A(1, .8, .56), 1.5), x, y, w)
    for a, b, s, pa, q, l in zip(*members()): stamp(buf, a, b, s * 3, lambda X, Y, p: elliptical(X, Y, p, s * 2.6, pa, q, A(1, .76, .48), l), x, y, w)


# ---------------------------------------------------------------- immagine
def linear(x, y, w, px):
    a = np.zeros((px, px, 3), F); g = ((np.arange(px) + .5) / px - .5) * w; X, Y = np.meshgrid(x + g, y + g); fd = edge_fade(X, Y); d = dens(X, Y); p = np.hypot(X - PORTAL[0], Y - PORTAL[1]); veil = fd * smooth(35, 120, p)
    n = fbm(X / 1000, Y / 1000, 5., 5, 300, .55); a += ((.0055 * d * np.clip(.7 + n, 0, None)) * veil)[..., None] * A(.62, .55, 1.25) + (.0022 * np.clip(fbm(X / 1000, Y / 1000, 2.2, 3, 310) + .2, 0, None) * veil)[..., None] * A(1.1, .5, .6)
    far(a, x, y, w); cluster(a, x, y, w)
    for ex, ey, R, q, l in ELL: stamp(a, ex, ey, R * 1.9, lambda X, Y, p: elliptical(X, Y, p, R * 1.6, ex * 1.7 % 3.1, q, A(1, .72, .44), l * 1.35), x, y, w)
    for px_, py_, rho, wd, ang, l in ((569, 574, 16, 1.9, 2.95, .20), (543, 592, 12, 1.5, 6.1, .19)):          # coppia in collisione
        stamp(a, px_, py_, rho * 1.6, lambda X, Y, p: tail(*rot(X, Y, ang), p, rho, wd, int(rho), l), x, y, w)
    for ex, ey, R, pa, o in EDGE: f = float(edge_fade(ex, ey)); stamp(a, ex, ey, R * 1.1, lambda X, Y, p: edgeon(X, Y, p, R, pa, **o) * f, x, y, w, 3)
    for hx, hy, R, pa, inc, o in HERO: f = float(edge_fade(hx, hy)); stamp(a, hx, hy, R * 1.12, lambda X, Y, p: spiral(X, Y, p, R, pa, inc, **o) * f, x, y, w, 2)
    for sx, sy, m, T, L in STARS: c = bbcol(T); spikes(a, sx, sy, m * float(edge_fade(sx, sy)), c / c.max(), x, y, w, L, ((30, 1), (90, 1), (150, 1), (0, .42)))
    return a


def image(x, y, w, px):
    a = linear(x, y, w, px) + glow('g0', linear, x, y, w, px, (3, 12, 40), (.07, .035, .015), 400)
    return film(a + A(.0045, .0045, .0070), 1.25, 10.)


if __name__ == '__main__':
    zl.main(0, None, image=image, details=[(620, 420, 240)])
