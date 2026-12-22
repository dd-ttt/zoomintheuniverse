"""1 — Galassia: spirale barrata in numpy puro (luce lineare), valutata analiticamente per qualsiasi ritaglio.
Contiene anche gli attrezzi "spaziali" (rumore, stelle, curva filmica) usati da w0 e w18."""
import numpy as np, math
from concurrent.futures import ThreadPoolExecutor
import zl
from zl import smooth
F = np.float32

# ---------------------------------------------------------------- rumore di gradiente, vettoriale
_rng = np.random.default_rng(7)
_an = _rng.uniform(0, 2 * np.pi, 65536)
_GX, _GY = np.cos(_an).astype(F), np.sin(_an).astype(F)


def noise(x, y, seed=0):
    """Gradiente 2D, circa -1..1."""
    x = x + seed * 17.137; y = y + seed * 9.731
    fx, fy = np.floor(x), np.floor(y); ix, iy = fx.astype(np.int32) + seed * 57, fy.astype(np.int32) + seed * 131; fx = (x - fx).astype(F); fy = (y - fy).astype(F)
    u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    x0, x1, y0, y1 = (ix & 255) << 8, ((ix + 1) & 255) << 8, iy & 255, (iy + 1) & 255
    def g(a, b, dx, dy): i = a | b; return _GX.take(i) * dx + _GY.take(i) * dy
    a = g(x0, y0, fx, fy); b = g(x1, y0, fx - 1, fy); c = g(x0, y1, fx, fy - 1); d = g(x1, y1, fx - 1, fy - 1)
    a += u * (b - a); c += u * (d - c); return (a + v * (c - a)) * F(1.5)


def fbm(x, y, f, octaves, seed=0, gain=.5, pix=0., ridged=False, lac=2.03):
    """Frattale; pix = dimensione del pixel (stesse unità di x): le ottave sotto il pixel spariscono da sole."""
    s = np.zeros(np.shape(x), F); a = 1.; n = 0.
    for o in range(octaves):
        k = 1. if not pix else float(np.clip(1.6 - 2.2 * f * pix, 0, 1))
        if k > 0:
            v = noise(x * f, y * f, seed + o * 3)
            if ridged: v = 1 - np.minimum(np.abs(v) * 1.9, 1); v = v * v; v = v * k + .33 * (1 - k)
            else: v = v * k
            s = s + a * v
        elif ridged: s = s + a * .33
        n += a; a *= gain; f *= lac
    return s / n


# ---------------------------------------------------------------- immagine
def field(f, x, y, w, px, ss=2, rows=48):
    """Valuta f(X, Y, pixel) → RGB lineare a strisce, su più thread, con ss×ss campioni per pixel."""
    n = px * ss; g = ((np.arange(n) + .5) / n - .5) * w; out = np.zeros((px, px, 3), F)
    def strip(r0):
        r1 = min(r0 + rows, px); X, Y = np.meshgrid(x + g, y + g[r0 * ss:r1 * ss]); a = f(X, Y, w / n)
        out[r0:r1] = a.reshape(r1 - r0, ss, px, ss, 3).mean((1, 3))
    with ThreadPoolExecutor(4) as ex: list(ex.map(strip, range(0, px, rows)))
    return out


def splat(buf, X, Y, flux, col, x, y, w, sig=.12, psf=.62):
    """Stelle puntiformi: flux = luminosità × area (unità di scena²); PSF gaussiana con flusso conservato."""
    px = buf.shape[0]; u = px / w; cx, cy = (X - x + w / 2) * u, (Y - y + w / 2) * u
    s = np.broadcast_to(np.hypot(psf, np.asarray(sig) * u), X.shape); q = 4; ok = (cx > -q) & (cy > -q) & (cx < px + q) & (cy < px + q) & (s < 2.2)
    big = (cx > -60) & (cy > -60) & (cx < px + 60) & (cy < px + 60) & (s >= 2.2)
    if ok.any():
        cx_, cy_, s_, fl, c = cx[ok], cy[ok], s[ok], (flux[ok] * u * u), col[ok]; ix, iy = np.floor(cx_).astype(int), np.floor(cy_).astype(int)
        k = fl / (2 * np.pi * s_ * s_); R = int(np.ceil(s_.max() * 3)); P = 8; tmp = np.zeros((3, (px + 2 * P + 2 * R + 4) ** 2)); W = px + 2 * P + 2 * R + 4; o = P + R + 1
        for j in range(-R, R + 1):
            ey = np.exp(-(iy + j + .5 - cy_) ** 2 / (2 * s_ * s_))
            for i in range(-R, R + 1):
                v = k * ey * np.exp(-(ix + i + .5 - cx_) ** 2 / (2 * s_ * s_)); idx = (iy + j + o) * W + ix + i + o
                for h in range(3): tmp[h] += np.bincount(idx, v * c[:, h], W * W)
        buf += tmp.reshape(3, W, W)[:, o:o + px, o:o + px].transpose(1, 2, 0).astype(F)
    for a, b, t, fl, c in zip(cx[big], cy[big], s[big], flux[big], col[big]):
        q = int(4 * t + 2); x0, x1, y0, y1 = int(max(a - q, 0)), int(min(a + q, px)), int(max(b - q, 0)), int(min(b + q, px))
        if x1 > x0 and y1 > y0:
            gy = np.exp(-(np.arange(y0, y1) + .5 - b) ** 2 / (2 * t * t)); gx = np.exp(-(np.arange(x0, x1) + .5 - a) ** 2 / (2 * t * t))
            buf[y0:y1, x0:x1] += (fl * u * u / (2 * np.pi * t * t) * gy[:, None, None] * gx[None, :, None] * c).astype(F)


def bbcol(T):
    """Colore di corpo nero (sRGB lineare, luminanza ~1), T in kelvin."""
    T = np.clip(np.asarray(T, float), 900, 40000); t = 1000 / T
    x = np.where(T < 4000, -.2661239 * t**3 - .2343589 * t**2 + .8776956 * t + .17991, -3.0258469 * t**3 + 2.1070379 * t**2 + .2226347 * t + .24039)
    y = np.where(T < 2222, -1.1063814 * x**3 - 1.3481102 * x**2 + 2.18555832 * x - .20219683,
                 np.where(T < 4000, -.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - .16748867, 3.081758 * x**3 - 5.8733867 * x**2 + 3.75112997 * x - .37001483))
    X, Z = x / y, (1 - x - y) / y
    return np.clip(np.stack([3.2406 * X - 1.5372 - .4986 * Z, -.9689 * X + 1.8758 + .0415 * Z, .0557 * X - .204 + 1.057 * Z], -1), 0, None)


def spikes(buf, sx, sy, m, col, x, y, w, L=26., arms=((0, 1), (90, 1)), core=1.):
    """Stella in primo piano: nucleo, alone e punte di diffrazione sottili. m = intensità, L = lunghezza in unità."""
    px = buf.shape[0]; u = px / w; q = L * 1.6; x0, x1 = [int(np.clip((sx + d - x + w / 2) * u, 0, px)) for d in (-q, q)]; y0, y1 = [int(np.clip((sy + d - y + w / 2) * u, 0, px)) for d in (-q, q)]
    if x1 - x0 < 2 or y1 - y0 < 2: return
    X, Y = np.meshgrid((np.arange(x0, x1) + .5) / u + x - w / 2 - sx, (np.arange(y0, y1) + .5) / u + y - w / 2 - sy); r = np.hypot(X, Y)
    p = .5 / u; s = math.hypot(.62 * core, 1.1 * p); fade = 1 - smooth(.7 * q, q, r)
    a = 7 * np.exp(-r * r / (2 * s * s)) * (.62 * core / s) ** 1.0 + .5 / (1 + (r / (.9 * core)) ** 2) ** 1.35 + .012 * np.exp(-r / (L * .32))
    c = a[..., None] * np.ones(3)
    for ang, k in arms:
        t = math.radians(ang); al = np.abs(X * math.cos(t) + Y * math.sin(t)); ac = X * -math.sin(t) + Y * math.cos(t); wd = np.hypot(.13 * core, .9 * p) + al * .004
        lam = 1 + .28 * np.stack([np.cos(al * 1.5), np.cos(al * 1.72), np.cos(al * 2.0)], -1) * smooth(1, 6, al)[..., None]          # frange cromatiche
        c = c + (k * 1.5 * np.exp(-ac * ac / (2 * wd * wd)) * (.13 * core / np.hypot(.13 * core, .9 * p)) * np.exp(-al / (L * k * .27)) / (1 + (al / (2.5 * core)) ** 1.1))[..., None] * lam
    buf[y0:y1, x0:x1] += (m * c * fade[..., None] * np.asarray(col)).astype(F)


def film(l, exposure=1., sat=6.):
    """Curva filmica (ACES approssimata) con leggera desaturazione delle alte luci, poi sRGB."""
    l = np.maximum(l * exposure, 0); m = l.max(-1, keepdims=True); k = m / (m + sat); l = l * (1 - k) + (l.mean(-1, keepdims=True) * .55 + m * .45) * k
    v = np.clip(l * (2.51 * l + .03) / (l * (2.43 * l + .59) + .14), 0, 1)
    return np.where(v < .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)


_cache = {}


def glow(key, f, x, y, w, px, radii, strength, n=300):
    """Alone ottico coerente a ogni zoom: scena intera a bassa risoluzione, sfocata, poi ricampionata sul ritaglio."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    if key not in _cache:
        a = f(500, 500, 1000, n); _cache[key] = sum(np.stack([gaussian_filter(a[..., c], r * n / 1000, truncate=4) for c in range(3)], -1) * s for r, s in zip(radii, strength))
    g = (((np.arange(px) + .5) / px - .5) * w); ii, jj = np.meshgrid((y + g) * n / 1000 - .5, (x + g) * n / 1000 - .5, indexing='ij')
    return np.stack([map_coordinates(_cache[key][..., c], [ii, jj], order=3, mode='nearest') for c in range(3)], -1).astype(F)


# ================================================================ la galassia
TILT, PA = math.radians(38), math.radians(-24)       # inclinazione e angolo di posizione
K = 3.35                                             # avvolgimento: pendenza bracci ≈ 16°
RB = .92                                             # semilunghezza della barra (unità = SC)
CT = math.cos(TILT); SC = 106.


def plane(X, Y):
    """Scena → piano della galassia (unità = SC)."""
    dx, dy = ((X - 500) / SC).astype(F), ((Y - 500) / SC).astype(F); c, s = math.cos(PA), math.sin(PA)
    return dx * c + dy * s, (-dx * s + dy * c) / F(CT), dx, dy


def unwind(x, y, r, k):
    """Srotola la spirale: rumore isotropo qui = filamenti stirati lungo i bracci là."""
    a = -k * np.log(r / RB + .06); c, s = np.cos(a), np.sin(a); return x * c - y * s, x * s + y * c


def model(X, Y, pix):
    """→ (disco, barra, nucleo, giovani, polvere, bracci, r, blu): tutte le mappe fisiche in un punto."""
    x, y, sx, sy = plane(X, Y); p = pix / SC
    # turbolenza a grande scala: i bracci non sono mai perfetti
    wx, wy = fbm(x, y, .75, 3, 11), fbm(x, y, .75, 3, 23); x1, y1 = x + .19 * wx, y + .19 * wy
    r = np.hypot(x1, y1) + 1e-4; th = np.arctan2(y1, x1); r0 = np.hypot(x, y) + 1e-4
    psi = th - K * np.log(r / RB); sp = 1 / math.hypot(1, K)
    def arm(ph, wd):
        d = np.mod(psi - ph + math.pi, 2 * math.pi) - math.pi; d = d * r * sp; return d, np.exp(-(d / (wd * (.45 + .33 * r))) ** 2)
    # tre livelli di "srotolamento": grandi strutture stirate dalla rotazione, piccole nubi quasi isotrope
    tx, ty = fbm(x, y, 7., 6, 13, .6, p), fbm(x, y, 7., 6, 29, .6, p)
    ux, uy = unwind(x1 + .03 * tx, y1 + .03 * ty, r, 2.3); vx, vy = unwind(x1 + .02 * ty, y1 + .02 * tx, r, 1.15)
    start = smooth(.62, 1.05, r); out = 1 - smooth(2.45, 3.7, r0 + .45 * wx + .2 * wy)
    d1, a1 = arm(0, .24); d2, a2 = arm(math.pi, .24); d3, a3 = arm(1.75, .18); d4, a4 = arm(1.75 + math.pi + .25, .18)
    br = np.clip(.62 + .95 * fbm(vx, vy, 1.5, 3, 31), .1, 1.6)                                       # tratti accesi e tratti spenti
    arms = (a1 + a2 * .92 + (a3 * .55 + a4 * .45) * smooth(1.1, 1.8, r)) * start
    # giovani stelle blu: nubi a grumi
    cl = fbm(ux, uy, 2.4, 3, 41, .55, p); cl2 = fbm(vx, vy, 4.6, 7, 47, .62, p); cl3 = fbm(x, y, 11., 6, 53, .66, p)
    clump = np.clip(.36 + .8 * cl + .95 * cl2 + .55 * cl3, 0, None) ** 1.75
    young = (arms ** 1.3 * br * (.16 + 2.3 * clump) + .12 * start * (.15 + 1.5 * clump)) * np.exp(-r0 / 1.9) * out
    # vecchie stelle: disco, barra, nucleo
    rs = np.hypot(sx * math.cos(PA) + sy * math.sin(PA), (-sx * math.sin(PA) + sy * math.cos(PA)) * 1.12) + 1e-4
    disk = .56 * np.exp(-r0 / 1.02) * (1 + .5 * arms) * out
    ba = np.exp(-((np.abs(x) / .84) ** 2.8 + (np.abs(y) / .23) ** 1.8)) * .62 + .12 * np.exp(-((np.abs(x) / .66) ** 3 + (np.abs(y) / .46) ** 2))
    bulge = 1.15 / (1 + (rs / .13) ** 2) ** 1.05 + 5 * np.exp(-(rs / .03) ** 1.1)
    # polvere: corsie sul bordo interno dei bracci, lungo la barra, più una rete di filamenti e speroni
    dwx, dwy = fbm(ux, uy, 3.1, 5, 61, .58, p), fbm(vx, vy, 3.6, 5, 67, .58, p)
    f1 = fbm(ux + .12 * dwx, uy + .12 * dwy, 2.2, 7, 71, .6, p, True); f2 = fbm(vx + .09 * dwx, vy + .09 * dwy, 3.8, 7, 83, .64, p, True); f3 = fbm(x + .05 * dwx, y + .05 * dwy, 9., 6, 97, .66, p, True)
    def lane(d, n): return np.exp(-((d - .13 - .06 * r + .08 * n + .03 * tx) / (.045 + .036 * r)) ** 2)
    ln = (lane(d1, dwx) + lane(d2, dwy) + .5 * (lane(d3, dwy) + lane(d4, dwx)) * smooth(1.2, 1.8, r)) * smooth(.6, .95, r)
    fil = np.clip(f1 * 1.9 - .6, 0, None) ** 1.3 + .95 * np.clip(f2 * 1.9 - .64, 0, None) ** 1.3 + .55 * np.clip(f3 * 1.9 - .66, 0, None) ** 1.3
    # corsie della barra: due archi sfalsati che dal nucleo raggiungono l'inizio dei bracci
    t = np.abs(x) / .95; bx, by = x + .05 * dwx + .02 * tx, y + .05 * dwy + .02 * ty; yb = by * np.sign(x) + .055 + .10 * np.sin(np.clip(t, 0, 1) * 2.6)
    b2 = fbm(bx * .45, by * 1.2, 6., 7, 103, .62, p, True); b1 = np.clip(b2 * 2.1 - .55, 0, None) ** 1.2 * np.clip(.75 + 1.1 * dwx + .5 * tx, .1, 1.5)
    barl = (np.exp(-(yb / .045) ** 2) * (.12 + 1.5 * b1) + .55 * np.exp(-((yb - .06) / .10) ** 2) * b1) * smooth(.1, .62, np.abs(x) + .12 * tx) * (1 - smooth(.7, 1.15, np.abs(x)))
    nx, ny = unwind(x + .03 * tx, y + .03 * ty, r0, 1.1); n1 = fbm(nx, ny, 3.4, 9, 91, .7, p, True); pat = np.clip(.5 + 1.5 * fbm(nx, ny, 2.2, 3, 95), 0, 1.3)
    nuc = np.clip(n1 * 2 - .58, 0, None) ** 1.3 * pat * np.exp(-(r0 / .6) ** 2) * smooth(.015, .1, r0)
    tau = (ln * (.45 + 2.6 * fil) * 1.7 + (.3 + 1.0 * np.clip(arms, 0, 1.2)) * fil * 1.55 * smooth(.35, .95, r0) + barl * 1.35 + nuc * 1.15) * np.exp(-r0 / 3.6) * out
    return disk, ba, bulge, young, tau, arms, r0, clump


EXT = np.array([.62, 1.0, 1.42], F); OLD = np.array([1., .63, .34], F); GOLD = np.array([1., .55, .22], F); BLUE = np.array([.36, .62, 1.22], F)


def shade(X, Y, pix):
    disk, ba, bulge, young, tau, arms, r0, clump = model(X, Y, pix)
    T = np.exp(-tau[..., None] * EXT); Tb = .22 + .78 * T
    l = (disk[..., None] * OLD * .55 + ba[..., None] * GOLD * .55) * (.1 + .9 * T) + bulge[..., None] * np.array([1., .63, .32], F) * Tb + young[..., None] * BLUE * 1.3 * (.08 + .92 * T)
    l += (.05 * np.exp(-r0 / 1.5) * (1 - T.mean(-1)))[..., None] * np.array([1., .45, .22], F)          # la polvere stessa diffonde un po' di rosso
    return l


def stars(n=520000):
    """Stelle risolte: posizioni estratte dalla luce della galassia stessa."""
    if 'st' in _cache: return _cache['st']
    rng = np.random.default_rng(101); m = 500; g = (np.arange(m) + .5) * 1000 / m; X, Y = np.meshgrid(g, g)
    disk, ba, bulge, young, tau, arms, r0, clump = model(X, Y, 2.)
    dens = (young * 1.5 + disk * .22 + ba * .16 + np.minimum(bulge, 1.5) * .3) * np.exp(-tau * .8); c = np.cumsum(dens.ravel()); i = np.searchsorted(c, rng.uniform(0, c[-1], n)).clip(0, m * m - 1)
    sx = (i % m + rng.random(n)) * 1000 / m; sy = (i // m + rng.random(n)) * 1000 / m
    q = [np.concatenate(v) for v in zip(*[model(sx[k:k + 65536], sy[k:k + 65536], .3) for k in range(0, n, 65536)])]
    yf = q[3] * 1.5 / (q[3] * 1.5 + q[0] * .3 + q[1] * .4 + q[2] * .5 + 1e-6); blue = rng.random(n) < yf * .85
    T = np.where(blue, rng.uniform(8000, 24000, n), rng.choice([3300, 4200, 5200, 6200], n) * rng.uniform(.9, 1.1, n))
    fl = .0035 * (rng.random(n) + 1e-5) ** -.62; fl = np.minimum(fl, 1.1) * np.where(blue, 1.25, .8) * np.exp(-q[4] * .9) * np.clip(1.25 - r_fade(sx, sy), 0, 1)
    col = bbcol(T); col = col / col.max(-1, keepdims=True); _cache['st'] = sx, sy, fl.astype(F), col; return _cache['st']


def r_fade(X, Y): return smooth(330, 400, np.hypot(X - 500, Y - 500))


def nebulae():
    """Regioni HII rosa e associazioni di stelle blu, sulla cresta dei bracci."""
    if 'hii' in _cache: return _cache['hii']
    rng = np.random.default_rng(55); X = rng.uniform(130, 870, 30000); Y = rng.uniform(130, 870, 30000); q = model(X, Y, 1.)
    w = np.clip(q[5], 0, 1.3) ** 2 * np.clip(q[7], 0, 2) ** 1.3 * np.exp(-q[4] * .5) * smooth(.75, 1.1, q[6]) * (1 - smooth(2.7, 3.3, q[6])); k = rng.random(len(X)) < w / w.max() * .5
    X, Y = X[k], Y[k]; m = rng.integers(1, 6, len(X)); X, Y = np.repeat(X, m), np.repeat(Y, m); n = len(X); first = np.r_[True, X[1:] != X[:-1]]
    X, Y = X + ~first * rng.normal(0, 5, n), Y + ~first * rng.normal(0, 5, n)                                    # grappoli lungo la cresta
    s = np.clip(rng.lognormal(-.1, .55, n), .35, 5) * np.where(first, 1.5, .85); _cache['hii'] = X, Y, s, rng.uniform(.35, 1, n), rng.integers(0, 900, n); return _cache['hii']


def add_nebulae(buf, x, y, w):
    px = buf.shape[0]; u = px / w
    for a, b, s, m, sd in zip(*nebulae()):
        q = 4.2 * s; x0, x1 = [int(np.clip((a + d - x + w / 2) * u, 0, px)) for d in (-q, q + 1 / u)]; y0, y1 = [int(np.clip((b + d - y + w / 2) * u, 0, px)) for d in (-q, q + 1 / u)]
        if x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid((np.arange(x0, x1) + .5) / u + x - w / 2 - a, (np.arange(y0, y1) + .5) / u + y - w / 2 - b); p = 1 / u / s; X, Y = X / s, Y / s; sd = int(sd)
        n1, n3 = fbm(X, Y, .55, 6, sd, .58, p), fbm(X, Y, .55, 6, sd + 9, .58, p); U, V = X + 1.5 * n1, (Y + 1.5 * n3) / (.6 + .4 * m); r = np.hypot(U, V); fil = fbm(X + .7 * n3, Y + .7 * n1, .9, 7, sd + 5, .64, p, True)
        cav = 1 - .75 * np.exp(-(np.hypot(U + .35, V - .2) / .5) ** 2); dark = np.exp(-2.6 * np.clip(fbm(X - .5 * n1, Y + .4 * n3, .8, 6, sd + 15, .62, p, True) * 2 - .75, 0, None))        # cavità scavata dalle stelle, veli di polvere
        g = (.9 * np.exp(-r * r * 1.5) + .30 * np.exp(-r * 1.6)) * cav * np.clip(2.6 * fil - .45, .12, None) ** 1.25 * dark * m * (1 - smooth(2.6, 4.1, np.hypot(X, Y)))
        buf[y0:y1, x0:x1] += (g[..., None] * np.array([1.35, .20, .36]) + (g ** 2)[..., None] * np.array([.35, .42, .55]) + (np.exp(-(r * 1.3) ** 2) * m * .10 * dark)[..., None] * np.array([.5, .7, 1.2])).astype(F) * F(2.1)
    X, Y, S, M, _ = nebulae(); rng = np.random.default_rng(56); k = np.repeat(np.arange(len(X)), 9); n = len(k); r = np.abs(rng.normal(0, .55, n)) * S[k]; t = rng.uniform(0, 2 * math.pi, n)          # ammasso di stelle calde al centro
    splat(buf, X[k] + r * np.cos(t), Y[k] + r * np.sin(t), (.028 * (rng.random(n) + .03) ** -.7 * S[k] ** .7 * M[k]).astype(F), np.tile(np.array([.72, .85, 1.]), (n, 1)), x, y, w, .1)


def field_stars():
    rng = np.random.default_rng(33); n = 900; X, Y = rng.uniform(0, 1000, (2, n)); f = .02 * (rng.random(n) + .002) ** -.75
    return X, Y, np.minimum(f, 1.2).astype(F), (lambda c: c / c.max(-1, keepdims=True))(bbcol(rng.choice([3600, 4800, 5800, 7500, 11000], n)))


def linear(x, y, w, px, ss=2):
    a = field(shade, x, y, w, px, ss); sx, sy, fl, col = stars(); splat(a, sx, sy, fl, col, x, y, w, .1); add_nebulae(a, x, y, w)
    fx, fy, ff, fc = field_stars(); splat(a, fx, fy, ff, fc, x, y, w, .22); return a


FG = [(214, 236, .5, 6200, 20), (612, 150, .32, 9500, 15), (838, 300, .42, 5000, 17), (268, 806, .4, 12000, 17), (118, 602, .22, 4300, 11), (862, 792, .2, 7000, 11), (420, 868, .14, 5600, 9)]


def image(x, y, w, px):
    a = linear(x, y, w, px) + glow('g1', lambda *q: linear(*q, 1), x, y, w, px, (5, 20, 60), (.10, .05, .022))
    for sx, sy, m, T, L in FG:
        c = bbcol(T); spikes(a, sx, sy, m, c / c.max(), x, y, w, L)
    return film(a + np.array([.0048, .0048, .0075], F), 1.15, 14.)


if __name__ == '__main__':
    zl.main(1, None, image=image, details=[(680, 600, 240), (500, 500, 240)])
