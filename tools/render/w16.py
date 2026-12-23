"""16 — Luna: campo di altezze procedurale su una sfera, calcolato alla risoluzione del pixel (numpy).

Niente texture: ogni inquadratura ricalcola rilievo, albedo e ombre, quindi il dettaglio resta vero anche nei primi piani.
Il "motore" (vista, rumore, crateri, ombre portate, cielo) è usato anche da w17.py (Marte) e w2.py (Sistema solare).
Unità: raggio del pianeta = 1; x a destra, y in alto, z verso la camera.
"""
import math, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter
import zl
F = np.float32
_pool = ThreadPoolExecutor(max(2, min(4, os.cpu_count() or 2)))


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


# ---------------------------------------------------------------- vista: ogni pixel → punto della sfera
class View:
    """Finestra di calcolo (con margine per le ombre) attorno al disco del pianeta, sovracampionata ss volte."""
    def __init__(s, x, y, w, px, ss=2, R=300., c=(500., 500.), pad=.1, limb=1.03):
        n = px * ss; st = w / n; s.n, s.ss, s.px = n, ss, px
        s.ppr = R / st                                              # pixel per raggio
        x0, y0 = x - w / 2, y - w / 2; m = pad * w if w < 2.2 * R else 0
        a, b = max(x0 - m, c[0] - R * limb), min(x0 + w + m, c[0] + R * limb)
        e, f = max(y0 - m, c[1] - R * limb), min(y0 + w + m, c[1] + R * limb)
        s.c0, s.c1 = math.floor((a - x0) / st), math.ceil((b - x0) / st); s.r0, s.r1 = math.floor((e - y0) / st), math.ceil((f - y0) / st)
        s.ok = s.c1 > s.c0 + 4 and s.r1 > s.r0 + 4
        if not s.ok: return
        X = ((x0 + (np.arange(s.c0, s.c1) + .5) * st - c[0]) / R).astype(F); Y = ((c[1] - y0 - (np.arange(s.r0, s.r1) + .5) * st) / R).astype(F)
        s.sx, s.sy = X, Y                                           # assi schermo (1D)
        s.X, s.Y = np.meshgrid(X, Y); s.r2 = s.X ** 2 + s.Y ** 2; r = np.sqrt(s.r2)
        k = np.where(r > 1, 1 / np.maximum(r, 1e-6), 1).astype(F)
        s.px_, s.py_ = s.X * k, s.Y * k; s.pz = np.sqrt(np.maximum(1 - s.r2, 0))
        q = np.sqrt(1 - s.pz ** 2); th = np.arctan2(q, s.pz); kk = np.where(q > 1e-4, th / np.maximum(q, 1e-4), 1).astype(F)
        s.U, s.V = s.px_ * kk, s.py_ * kk                           # azimutale equidistante: rumore 2D senza distorsioni forti
        s.shape = s.X.shape

    def compose(s, col, cov, sky):
        """Riduce ss× (media in lineare) e posa il disco sul cielo (px×px×3 lineare)."""
        H = s.n; full = np.zeros((H, H, 4), F)
        a0, a1, b0, b1 = max(s.r0, 0), min(s.r1, H), max(s.c0, 0), min(s.c1, H)
        if a1 <= a0 or b1 <= b0: return sky
        q = (slice(a0 - s.r0, a1 - s.r0), slice(b0 - s.c0, b1 - s.c0))
        full[a0:a1, b0:b1, :3] = np.minimum(col[q], 1.6) * cov[q][..., None]; full[a0:a1, b0:b1, 3] = cov[q]
        full = full.reshape(s.px, s.ss, s.px, s.ss, 4).mean((1, 3))
        return sky * (1 - full[..., 3:]) + full[..., :3]


# ---------------------------------------------------------------- rumore di Perlin 2D (a blocchi di righe, in parallelo)
_a = np.random.default_rng(1234).uniform(0, 2 * np.pi, 65536); _GX, _GY = np.cos(_a).astype(F), np.sin(_a).astype(F)


def par(fn, n, chunk=48):
    list(_pool.map(lambda i: fn(slice(i, min(i + chunk, n))), range(0, n, chunk)))


def perlin(u, v):
    iu, iv = np.floor(u), np.floor(v); fu, fv = u - iu, v - iv; iu = iu.astype(np.int32); iv = iv.astype(np.int32)
    x0, x1, y0, y1 = iu & 255, (iu + 1) & 255, (iv & 255) << 8, ((iv + 1) & 255) << 8
    def g(i, a, b): return _GX.take(i) * a + _GY.take(i) * b
    su, sv = fu * fu * fu * (fu * (fu * 6 - 15) + 10), fv * fv * fv * (fv * (fv * 6 - 15) + 10)
    a = g(y0 | x0, fu, fv); b = g(y0 | x1, fu - 1, fv); c = g(y1 | x0, fu, fv - 1); d = g(y1 | x1, fu - 1, fv - 1)
    a += su * (b - a); c += su * (d - c); a += sv * (c - a); return a * 1.5


def fbm(u, v, f, octs, seed=0, H=1.0, lac=2.03, mode='', ppr=1e9, limit=2.6):
    """Somma di ottave (ampiezza lac^-H). mode: '' | 'ridge' creste | 'billow'. Le ottave sotto il pixel svaniscono."""
    sh = u.shape; u, v = np.atleast_2d(u), np.atleast_2d(v); out = np.zeros(u.shape, F); rs = np.random.default_rng(seed); layers = []
    for k in range(octs):
        fr = f * lac ** k; vis = np.clip(ppr / fr / limit - 1, 0, 1); ang = rs.uniform(0, 6.28); ox, oy = rs.uniform(0, 256, 2)
        if vis > 0: layers.append((fr * math.cos(ang), fr * math.sin(ang), ox, oy, lac ** (-H * k) * vis))
    def job(q):
        a, b = u[q], v[q]; o = np.zeros(a.shape, F); w = 1.
        for cu, cv, ox, oy, am in layers:
            n = perlin((a * F(cu) - b * F(cv) + F(ox)).astype(F), (a * F(cv) + b * F(cu) + F(oy)).astype(F))
            if mode == 'ridge': n = 1 - np.abs(n) * 2.2; n = n * n * w; w = np.clip(n * 1.6, 0, 1)
            elif mode == 'billow': n = np.abs(n) * 2 - .5
            o += n * F(am)
        out[q] = o
    par(job, u.shape[0]); return out.reshape(sh)


def polar(ang, r, ka, kr, octs, seed, H, mode=''):
    """Rumore in coordinate polari senza cucitura a ±180°."""
    ang, r = np.asarray(ang, F), np.asarray(r, F); a = fbm(ang * F(ka), r * F(kr), 1, octs, seed, H, mode=mode); b = fbm((ang % F(2 * np.pi)) * F(ka) + 60, r * F(kr) + 9, 1, octs, seed, H, mode=mode)
    w = sstep(2.0, 2.8, np.abs(ang)); return a * (1 - w) + b * w


def upsample(a, k, shape):
    """Ingrandisce una mappa calcolata un pixel ogni k (interpolazione bilineare)."""
    i, j = np.arange(shape[0], dtype=F) / k, np.arange(shape[1], dtype=F) / k; i0, j0 = np.minimum(i.astype(int), a.shape[0] - 1), np.minimum(j.astype(int), a.shape[1] - 1)
    i1, j1 = np.minimum(i0 + 1, a.shape[0] - 1), np.minimum(j0 + 1, a.shape[1] - 1); u, v = (i - i0)[:, None], (j - j0)[None]
    b = a[i0] * (1 - u) + a[i1] * u; return (b[:, j0] * (1 - v) + b[:, j1] * v).astype(F)


# ---------------------------------------------------------------- crateri
KM = 1737.4


def profile_big(x, depth, rim, floor, peak, terr):
    """Cratere complesso: fondo piatto, pareti a terrazze, orlo, coltre di eiezione. x = distanza / raggio."""
    t = np.clip((x - floor) / (1 - floor), 0, 1); wall = t * t * (1.9 - .9 * t)
    if terr: wall = wall + terr * np.sin(t * 6.283 * 2.5) * t * (1 - t) * 1.1
    ins = -depth + (depth + rim) * wall
    if peak: ins = ins + peak * np.exp(-(x / .14) ** 2) * depth
    out = rim * np.maximum(x, 1) ** -3.2 * (1 - sstep(1.7, 2.5, x))
    return np.where(x < 1, ins, out)


def depth_rim(a, km=KM):
    """Profondità e orlo (in raggi) di un cratere fresco di raggio angolare a: relazioni di Pike per la Luna."""
    D = 2 * a * km
    d = np.where(D < 15, .196 * D ** 1.01, 1.044 * D ** .301); r = np.where(D < 17, .036 * D ** 1.014, .236 * D ** .399)
    return d / km, r / km


def stamp(vw, h, c, a, age=0., fresh_alb=None, warp=None, k_flat=.85, ve=1.5, depth=None, floor=None, peak=None, ext=2.5, rough=None, terr=.12, wa=.07):
    """Scava un cratere (centro c = vettore unitario, raggio a) sopra il rilievo già presente. Ritorna (finestra, x) o None."""
    e = a * ext; j0, j1 = np.searchsorted(vw.sx, (c[0] - e, c[0] + e)); i0, i1 = np.searchsorted(-vw.sy, (-c[1] - e, -c[1] + e))
    if j1 - j0 < 2 or i1 - i0 < 2: return None
    q = (slice(i0, i1), slice(j0, j1))
    x = np.sqrt((vw.px_[q] - F(c[0])) ** 2 + (vw.py_[q] - F(c[1])) ** 2 + (vw.pz[q] - F(c[2])) ** 2) / F(a)
    if warp is not None: x = x * (1 + F(wa) * warp[q])
    d, r = depth_rim(a); d, r = float(d) * ve, float(r) * ve
    if depth is not None: d = depth
    D = 2 * a * KM; cx = D > 18
    d *= 1 - .62 * age; r *= 1 - .72 * age
    fl = floor if floor is not None else (float(np.clip(.187 * D ** .249, .3, .72)) * (1 - .25 * age) if cx else .08)
    pk = peak if peak is not None else ((.32 if 40 < D < 170 else 0) * (1 - age))
    b = h[q]; ins = 1 - sstep(.8, 1.12, x); wsum = float(ins.sum())
    if wsum > 0:
        lev = float((b * ins).sum()) / wsum; kk = ins * F(k_flat); b = b * (1 - kk) + F(lev) * kk
    h[q] = b + profile_big(x, d, r, fl, pk, terr * (1 - age) if cx else 0).astype(F)
    return q, x


def small_craters(vw, h, alb, C, a_hi, seed, keep=None, a_px=1.3, big_px=7., ve=1.3, warp=None, age=(.0, 1.), bright=.0, stop=22, km=KM):
    """Popolazione a legge di potenza N(>a) = C a^-2 sull'emisfero, dal raggio a_hi fino al pixel. Deterministica per fasce di raggio."""
    amin = a_px / vw.ppr; hi = a_hi
    for band in range(stop):
        lo = hi / 1.5
        if hi < amin: break
        rs = np.random.default_rng(seed * 1000 + band); n = rs.poisson(C * (lo ** -2 - hi ** -2)) if band < 3 else int(C * (lo ** -2 - hi ** -2))
        a = lo / np.sqrt(1 - rs.uniform(0, 1, n) * (1 - (lo / hi) ** 2)); z = rs.uniform(-.02, 1, n); ph = rs.uniform(0, 2 * np.pi, n)
        ag = rs.uniform(0, 1, n) ** .6 * (age[1] - age[0]) + age[0]; br = rs.uniform(0, 1, n); u = rs.uniform(0, 1, n)
        q = np.sqrt(1 - z * z); c = np.stack([q * np.cos(ph), q * np.sin(ph), z], 1); e = 2.4 * a
        s = (c[:, 0] > vw.sx[0] - e) & (c[:, 0] < vw.sx[-1] + e) & (c[:, 1] < vw.sy[0] + e) & (c[:, 1] > vw.sy[-1] - e) & (a > amin)
        a, c, ag, br, u = a[s], c[s], ag[s], br[s], u[s]
        if keep is not None and len(a): s = u < keep(c); a, c, ag, br = a[s], c[s], ag[s], br[s]
        hi = lo
        if not len(a): continue
        big = a * vw.ppr > big_px
        for i in np.nonzero(big)[0]:
            r = stamp(vw, h, c[i], a[i], ag[i], warp=warp, k_flat=.8 if ag[i] < .5 else .6, ve=ve, wa=.10)
            if r is not None and alb is not None:
                f = max(0., 1 - ag[i] * 1.6)
                if f > 0: alb[r[0]] += F(f * (.10 + bright * (br[i] > .8))) * np.exp(-(r[1] / 1.15) ** 4).astype(F) + F(f * bright * .5 * (br[i] > .8)) * np.exp(-r[1] * 1.6).astype(F)
        a, c, ag, br = a[~big], c[~big], ag[~big], br[~big]
        if len(a): _patches(vw, h, alb, a, c, ag, br, ve, bright, km)


def _patches(vw, h, alb, a, c, ag, br, ve, bright, km):
    H, W = vw.shape; m = int(math.ceil(a.max() * vw.ppr * 2.2)) + 1; off = np.arange(-m, m + 1); oi, oj = [t.ravel() for t in np.meshgrid(off, off, indexing='ij')]
    step = vw.sx[1] - vw.sx[0]; cj = np.round((c[:, 0] - vw.sx[0]) / step).astype(int); ci = np.round((vw.sy[0] - c[:, 1]) / step).astype(int)
    d, r = depth_rim(a, km); d = (d * ve * (1 - .6 * ag)).astype(F); r = (r * ve * (1 - .7 * ag)).astype(F); a, ag, br = a.astype(F), ag.astype(F), br.astype(F)
    for k in range(0, len(a), max(1, 700000 // len(oi))):
        k = slice(k, k + max(1, 700000 // len(oi))); I = ci[k, None] + oi; J = cj[k, None] + oj; good = (I >= 0) & (I < H) & (J >= 0) & (J < W)
        idx = (np.clip(I, 0, H - 1) * W + np.clip(J, 0, W - 1))
        x = np.sqrt((vw.px_.ravel()[idx] - c[k, 0:1].astype(F)) ** 2 + (vw.py_.ravel()[idx] - c[k, 1:2].astype(F)) ** 2 + (vw.pz.ravel()[idx] - c[k, 2:3].astype(F)) ** 2) / a[k, None]
        p = np.where(x < 1, -d[k, None] + (d[k, None] + r[k, None]) * x * x * (1.5 - .5 * x), r[k, None] * np.maximum(x, 1) ** -3.5 * (1 - sstep(1.4, 2.1, x))) * good
        h += np.bincount(idx.ravel(), p.ravel(), H * W).reshape(H, W).astype(F)
        if alb is not None:
            f = np.clip(1 - ag[k, None] * 1.6, 0, 1) * (.09 + bright * (br[k, None] > .8)); al = f * np.exp(-(x / 1.2) ** 2) * good
            alb += np.bincount(idx.ravel(), al.ravel(), H * W).reshape(H, W).astype(F)


# ---------------------------------------------------------------- normali, ombre portate, cielo
def surface(vw, h, L):
    """Ritorna mu0 (coseno col Sole), mu (coseno con la camera), lit (ombre portate, 0..1), copertura del disco."""
    g = F(vw.ppr); hy, hx = np.gradient(h); hx *= g; hy *= -g
    dot = hx * vw.px_ + hy * vw.py_
    nx, ny, nz = vw.px_ - (hx - dot * vw.px_), vw.py_ - (hy - dot * vw.py_), vw.pz + dot * vw.pz
    k = 1 / np.sqrt(nx * nx + ny * ny + nz * nz); nx *= k; ny *= k; nz *= k
    mu0 = nx * F(L[0]) + ny * F(L[1]) + nz * F(L[2]); mu = np.clip(nz, .02, 1)
    zz = (1 + h) ** 2 - vw.r2; cov = np.clip(zz * g * .5 + .5, 0, 1); Z = np.sqrt(np.maximum(zz, 0))
    return mu0, mu, shadows(vw, np.where(zz > 0, Z, -1).astype(F), L), cov


def shadows(vw, Z, L, reach=.34, pen=.010):
    """Marcia verso il Sole nel buffer di profondità: ombre vere di orli, picchi e del globo stesso."""
    H, W = Z.shape; sx, sy = L[0], -L[1]; mj = max(abs(sx), abs(sy)); M = int(reach * vw.ppr) + 3; Zp = np.pad(Z, M, constant_values=-9)
    steps, i = [], 1.
    while i < M - 3: steps.append(int(i)); i = max(i + 1, i * 1.045)
    lit = np.ones(Z.shape, F)
    def job(q):
        z0 = Z[q]; clear = np.full(z0.shape, 9, F); r0, r1 = q.start + M, q.stop + M
        for i in steps:
            t = i / (mj * vw.ppr); fx, fy = i * sx / mj, i * sy / mj; ix, iy = math.floor(fx + 1e-6), math.floor(fy + 1e-6); ax, ay = fx - ix, fy - iy
            A = Zp[r0 + iy:r1 + iy, M + ix:M + ix + W]
            if ax > 1e-3: A = A * F(1 - ax) + Zp[r0 + iy:r1 + iy, M + ix + 1:M + ix + 1 + W] * F(ax)
            elif ay > 1e-3: A = A * F(1 - ay) + Zp[r0 + iy + 1:r1 + iy + 1, M + ix:M + ix + W] * F(ay)
            np.minimum(clear, (z0 + F(t * L[2]) - A) * F(1 / t), out=clear)
        lit[q] = sstep(-pen, pen, clear)
    par(job, H, 64); return lit


def stars(x, y, w, px, seed=33, n=520, gain=1., base=(.0006, .0007, .0016)):
    """Cielo quasi nero con stelle deboli (lineare)."""
    rng = np.random.default_rng(seed); u = px / w; sky = np.zeros((px, px, 3), F) + np.array(base, F)
    for sx, sy, m, t in zip(rng.uniform(0, 1000, n), rng.uniform(0, 1000, n), rng.power(.10, n), rng.normal(0, .5, n)):
        m = (.03 + m * .8) * gain; cx, cy = (sx - x + w / 2) * u, (sy - y + w / 2) * u; s = max(.55, .30 * u * (.6 + m)); q = int(4 * s + 2)
        a, b, c, d = int(max(cx - q, 0)), int(min(cx + q, px)), int(max(cy - q, 0)), int(min(cy + q, px))
        if b <= a or d <= c: continue
        yy, xx = np.mgrid[c:d, a:b] + .5; g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
        sky[c:d, a:b] += (m * g)[..., None] * np.array([1 + .3 * t, 1, 1 - .3 * t])
    return sky


def tone(l, e=1.0, white=1.15):
    """Curva morbida sulle alte luci, poi sRGB."""
    l = np.maximum(l * e, 0); l = l * (1 + l / white ** 2) / (1 + l * .55); return np.clip(l, 0, 1) ** (1 / 2.2)


# ================================================================ LUNA
ROLL = math.radians(-16)                      # la Luna è un po' ruotata, come si vede in cielo
L = unit((-.755, .475, .435))                   # Sole radente da in alto a sinistra: terminatore in basso a destra
PORT = unit((.2, .2, math.sqrt(1 - .08)))     # cratere del portale: scena (560, 440)
PA = .168                                     # raggio del cratere del portale (≈ 50 unità di scena)


def sel(lat, lon):
    """Coordinate selenografiche → vettore nella vista."""
    a, o = math.radians(lat), math.radians(lon); x, y, z = math.cos(a) * math.sin(o), math.sin(a), math.cos(a) * math.cos(o)
    return np.array([x * math.cos(ROLL) - y * math.sin(ROLL), x * math.sin(ROLL) + y * math.cos(ROLL), z])


# mari: lat, lon, semiasse N-S, semiasse E-O (gradi), rotazione, profondità relativa, tinta (<0 bruna, >0 azzurra)
MARIA = [(34, -17, 17, 18.5, 0, 1.2, -.2), (27, 18, 10, 11, 0, 1.1, -.5), (8, 30, 10, 13, 20, 1, .9), (3, 36, 7, 8, 0, .8, .8), (17, 59, 7, 9.5, 0, 1.2, 0), (-5, 51, 11, 9, 10, .9, .2), (-15, 34.5, 5.5, 5.5, 0, .9, .1),
         (20, -56, 23, 15, 8, .95, .4), (0, -47, 14, 15, 0, .8, .3), (41, -56, 14, 14, -20, .8, .1), (18, -40, 13, 12, 0, .8, .2), (-14, -30, 9, 13, 0, .7, 0), (19, -31, 7, 8, 0, .7, 0), (-24, -39, 6.8, 6.6, 0, 1.1, .1), (-20, -16, 9.5, 10, 0, .85, .1), (-10, -23, 6, 7, 0, .8, 0), (6, -30, 8, 9, 0, .75, .1),
         (13, 3.5, 3.6, 4.6, 0, .8, .1), (1.5, 0, 3, 5, 0, .7, 0), (57, -8, 4, 22, 0, .75, -.1), (54, 24, 3.4, 15, -12, .7, -.1), (52, -48, 6, 14, 25, .7, 0), (39, 30, 4, 7, 0, .65, 0), (-5.3, -68.5, 2.6, 2.2, 0, .9, 0),
         (45, -31.5, 4, 4.6, 0, .9, -.1), (57, 81, 5, 5, 0, .8, 0), (0, 87, 6, 6, 0, .8, 0)]
# crateri antichi (allagabili) e giovani: lat, lon, diametro km, età 0..1
OLD = [(-9.3, -1.9, 154, .75), (-13.7, -3.2, 111, .6), (-18.2, -1.9, 97, .4), (-5.1, 5.2, 138, .85), (-11.7, 4.3, 114, .7), (-25.5, -2.3, 115, .75), (-28.3, -1, 110, .8), (-33.1, -4.8, 227, .9), (-32.6, .8, 128, .75), (-41.1, 6, 126, .7),
       (-42, 14, 115, .55), (-45.4, 40.3, 190, .85), (-50, -6.3, 160, .75), (-49.6, -21.8, 155, .6), (-58.8, -14.1, 225, .6), (-44.3, -55.3, 206, .7), (-17.6, -40.1, 108, .6), (31.8, 29.9, 95, .6), (51.6, -9.4, 101, .3), (29.7, -4, 82, .4),
       (53.9, 57, 123, .5), (27.7, 55.5, 131, .6), (-13.3, 24, 98, .6), (-18.1, 23.4, 104, .7), (-55, 25, 110, .7), (-63, 8, 120, .7), (-36, 60.6, 135, .7), (63.5, -63, 142, .4), (62, 20, 110, .8), (70, -30, 120, .8), (-21.5, -33, 60, .8), (46.7, 39.1, 69, .4),
       (-67, -30, 130, .7), (-37, -28, 110, .8), (-30, -53, 100, .7), (-20, -60, 100, .8), (-34, 22, 90, .8), (-26, 14, 90, .85), (-47, 27, 110, .8), (66, 45, 110, .7), (-3, 14, 60, .8), (-72, 40, 120, .7), (-33, -18, 95, .85), (-39, 28, 100, .8)]
YOUNG = [(-43.3, -11.2, 85, 0), (9.6, -20.1, 95, 0), (8.1, -38, 60, 0), (23.7, -47.5, 70, 0), (-11.4, 26.4, 100, .12), (-8.9, 61.1, 131, .1), (-25.1, 60.4, 180, .2), (33.9, 1.2, 55, .05), (30.7, 1.5, 39, .1), (50.2, 17.4, 87, .1), (44.3, 16.3, 68, .05), (46.7, 44.4, 87, .2),
         (16.1, 46.8, 28, 0), (-20.7, -22.2, 61, .08), (14.5, -11.3, 59, .1), (-29.7, 32.2, 88, .15), (-32.5, 54.2, 75, .05), (14.5, 9.1, 39, .1), (73.4, -10.1, 52, 0), (-70.6, -5.5, 114, .1), (4.5, -52, 26, .1), (-51, -40, 80, .3), (57, -40, 60, .3), (62.5, 30, 60, .3),
         (-37, -8, 50, .2), (-24, -52, 50, .2), (-7, -48, 45, .2), (1, -58, 35, .1), (35, -50, 28, 0), (-55, -40, 65, .1), (40, -66, 45, .2)]
# raggi: lat, lon, diametro km, lunghezza (raggi lunari), intensità, quanti
RAYS = [(-43.3, -11.2, 85, 1.25, 1.0, 44), (9.6, -20.1, 95, .50, .80, 60), (8.1, -38, 60, .42, .85, 46), (23.7, -47.5, 70, .40, .95, 40), (16.1, 46.8, 28, .24, .8, 18), (-32.5, 54.2, 75, .35, .6, 22), (73.4, -10.1, 52, .55, .5, 22), (35, -50, 28, .20, .6, 22), (-24.5, -63, 40, .32, .6, 20), (-55, -40, 65, .26, .4, 18), (-8.9, 61.1, 131, .3, .3, 20)]
# catene montuose attorno ai bacini: lat, lon, raggio dell'anello (gradi), azimut da-a (gradi, 0 = nord, senso orario), altezza
RINGS = [(34, -17, 19.8, 95, 168, 1.5), (34, -17, 20, 20, 62, .9), (34, -17, 20.5, 185, 240, .8), (34, -17, 19.5, 300, 350, .7), (27, 18, 12.2, 190, 330, .8), (17, 59, 11.5, 0, 360, .8), (-15, 34.5, 15.5, 190, 290, .7), (-24, -39, 8.6, 0, 360, .5), (45, -31.5, 5.8, 230, 60 + 360, .8)]


def tangent(c):
    e = unit(np.cross((-math.sin(ROLL), math.cos(ROLL), 0), c)); return e, np.cross(c, e)


def ring(ang, seed, k, octs=4, H=.8, mode=''):
    """Rumore 1D lungo la circonferenza (senza cucitura), da una tabella."""
    t = np.linspace(-np.pi, np.pi, 8192, dtype=F); v = fbm(np.cos(t) * F(k), np.sin(t) * F(k), 1, octs, seed, H, mode=mode); return np.interp(ang, t, v).astype(F)


def soft_blur(vw, a, sig):
    """Sfocatura gaussiana larga sig (raggi), calcolata su una griglia ridotta."""
    k = max(1, int(sig * vw.ppr / 3)); s = sig * vw.ppr / k; H, W = a.shape; h, w = -(-H // k), -(-W // k)
    b = np.pad(a, ((0, h * k - H), (0, w * k - W)), mode='edge').reshape(h, k, w, k).mean((1, 3)) if k > 1 else a
    b = gaussian_filter(b.astype(F), s, mode='nearest', truncate=3)
    if k == 1: return b
    i, j = np.clip((np.arange(H, dtype=F) + .5) / k - .5, 0, h - 1), np.clip((np.arange(W, dtype=F) + .5) / k - .5, 0, w - 1); i0, j0 = i.astype(int), j.astype(int); i1, j1 = np.minimum(i0 + 1, h - 1), np.minimum(j0 + 1, w - 1)
    u, v = (i - i0)[:, None], (j - j0)[None]; b = b[i0] * (1 - u) + b[i1] * u; return (b[:, j0] * (1 - v) + b[:, j1] * v).astype(F)


# ---------------------------------------------------------------- crateri semplici della Luna: ognuno con la sua forma e la sua età
def pit(x, age, d, r):
    """Da conca fresca con orlo netto (age 0) a depressione morbida quasi cancellata (age 1)."""
    fr = np.where(x < 1, -d + (d + r) * x * x * (1.55 - .55 * x), r * np.maximum(x, 1) ** -3.6 * (1 - sstep(1.5, 2.3, x)))
    y = x * x; od = -d * 1.05 * np.exp(-1.9 * y) * (1 - .1 * y) + r * .9 * np.exp(-((x - 1.12) / .36) ** 2)
    k = np.clip(age * 1.25, 0, 1); return (fr * (1 - k) + od * k) * (1 - sstep(1.8, 2.35, x))


def pits(vw, h, alb, c, a, age, rs, ve=1.3, el=.10, halo=.0, halo_p=.04, big_px=9., flat=.5):
    """Scava i crateri c (n×3), raggi a, età age: ellittici e un po' poligonali. I piccoli a gruppi, i grandi uno per uno."""
    n = len(a); e2, f2, e3, f3, br = rs.normal(0, el, n), rs.uniform(0, 6.283, n), rs.normal(0, el * .55, n), rs.uniform(0, 6.283, n), rs.uniform(0, 1, n)
    q = 2.95 * a; s = (c[:, 0] > vw.sx[0] - q) & (c[:, 0] < vw.sx[-1] + q) & (c[:, 1] < vw.sy[0] + q) & (c[:, 1] > vw.sy[-1] - q) & (a * vw.ppr > 1.2) & (c[:, 2] > -.03)
    if not s.any(): return
    c, a, age, e2, f2, e3, f3, br = [t[s] for t in (c, a, age, e2, f2, e3, f3, br)]
    d, r = depth_rim(a); d = d * ve * (1 - .80 * age); r = r * ve * (1 - .80 * age); lum = np.clip(1 - age * 2.2, 0, 1) * (.05 + halo * (br < halo_p)); hl = (br < halo_p) * np.clip(1 - age * 2.2, 0, 1) * halo
    T = [t.astype(F) for t in (c[:, 0], c[:, 1], c[:, 2], a, age, d, r, e2 * np.cos(f2), e2 * np.sin(f2), e3 * np.cos(f3), e3 * np.sin(f3), lum, hl)]
    def shape(X, Y, Z, t):
        x, y, z, a, ag, d, r, c2, s2, c3, s3, lu, hl = t; u, v, w = X - x, Y - y, Z - z; q2 = u * u + v * v; q = np.sqrt(q2) + F(1e-9); cs, sn = u / q, v / q
        k = 1 + c2 * (cs * cs - sn * sn) + s2 * 2 * cs * sn + (c3 * cs * (4 * cs * cs - 3) + s3 * sn * (3 - 4 * sn * sn))
        k = np.clip(k, .80, 1.30); R = np.sqrt(q2 + w * w) / a; R = R * k; al = None
        if alb is not None: al = lu * np.exp(-(R / 1.15) ** 4) + hl * .55 * np.exp(-np.maximum(R - 1, 0) * 1.1) * np.clip(1 + 6 * (k - 1), .3, 2) * (1 - sstep(1.5, 2.35, R))
        return R, pit(R, ag, d, r), al
    big = a * vw.ppr > big_px
    for i in np.nonzero(big)[0]:
        e = 2.95 * a[i]; j0, j1 = np.searchsorted(vw.sx, (c[i, 0] - e, c[i, 0] + e)); i0, i1 = np.searchsorted(-vw.sy, (-c[i, 1] - e, -c[i, 1] + e))
        if j1 - j0 < 2 or i1 - i0 < 2: continue
        w = (slice(i0, i1), slice(j0, j1)); R, p, al = shape(vw.px_[w], vw.py_[w], vw.pz[w], [t[i] for t in T]); b = h[w]
        ins = 1 - sstep(.75, 1.15, R); k = float(ins.sum())
        if k > 0: ins *= F(flat * (1 - age[i])); b = b * (1 - ins) + F(float((b * ins).sum()) / max(float(ins.sum()), 1e-6)) * ins
        h[w] = b + p.astype(F)
        if al is not None: alb[w] += al.astype(F)
    idx = np.nonzero(~big)[0]
    if not len(idx): return
    idx = idx[np.argsort(a[idx])]; H, W = vw.shape; step = vw.sx[1] - vw.sx[0]; PX, PY, PZ = vw.px_.ravel(), vw.py_.ravel(), vw.pz.ravel(); hh = h.ravel(); aa = alb.ravel() if alb is not None else None
    s0 = 0
    while s0 < len(idx):
        s1 = int(np.searchsorted(a[idx], a[idx[s0]] * 1.35)); s1 = max(s1, s0 + 1); m = int(math.ceil(a[idx[s1 - 1]] * vw.ppr * 2.95)) + 1; off = np.arange(-m, m + 1); oi, oj = [t.ravel() for t in np.meshgrid(off, off, indexing='ij')]; st = max(1, 600000 // len(oi))
        for k0 in range(s0, s1, st):
            g = idx[k0:min(k0 + st, s1)]; I = np.round((vw.sy[0] - c[g, 1]) / step).astype(int)[:, None] + oi; J = np.round((c[g, 0] - vw.sx[0]) / step).astype(int)[:, None] + oj
            ok = (I >= 0) & (I < H) & (J >= 0) & (J < W); ix = np.clip(I, 0, H - 1) * W + np.clip(J, 0, W - 1); R, p, al = shape(PX[ix], PY[ix], PZ[ix], [t[g][:, None] for t in T])
            np.add.at(hh, ix.ravel(), (p * ok).ravel().astype(F))
            if al is not None: np.add.at(aa, ix.ravel(), (al * ok).ravel().astype(F))
        s0 = s1


def craters(vw, h, alb, C, a_hi, seed, fresh=.12, clus=.0, keep=None, slope=2., stop=24, **kw):
    """Popolazione N(>a) = C a^-slope, dal raggio a_hi fino al pixel; pochi freschi, molti consumati; clus = quanto si addensano a gruppi."""
    hi = a_hi; k0 = C * a_hi ** (slope - 2)
    for band in range(stop):
        lo = hi / 1.5
        if hi * vw.ppr < 1.3: break
        rs = np.random.default_rng(seed * 1000 + band); n = int(round(k0 * (lo ** -slope - hi ** -slope))) if band > 2 else rs.poisson(k0 * (lo ** -slope - hi ** -slope))
        a = lo * (1 - rs.uniform(0, 1, n) * (1 - (lo / hi) ** slope)) ** (-1 / slope); z = rs.uniform(-.02, 1, n); ph = rs.uniform(0, 2 * np.pi, n); q = np.sqrt(1 - z * z); c = np.stack([q * np.cos(ph), q * np.sin(ph), z], 1)
        age = np.where(rs.uniform(0, 1, n) < fresh, rs.uniform(0, .3, n), .25 + .75 * rs.uniform(0, 1, n)); u = rs.uniform(0, 1, n); hi = lo; e = 2.95 * a
        s = (c[:, 0] > vw.sx[0] - e) & (c[:, 0] < vw.sx[-1] + e) & (c[:, 1] < vw.sy[0] + e) & (c[:, 1] > vw.sy[-1] - e)
        if clus and s.any(): dens = 1 + clus * 2.2 * fbm(c[s, 0].astype(F) * 1.3, c[s, 1].astype(F) * 1.3, 4.3, 4, seed + 70, .6); s[s] = u[s] * (1 + clus) < np.clip(dens, .05, 9)
        if keep is not None and s.any(): s[s] = rs.uniform(0, 1, n)[s] < keep(c[s])
        # sequenza di forme legata alla fascia intera: uguale in ogni inquadratura
        pits_sel(vw, h, alb, c, a, age, s, np.random.default_rng(seed * 1000 + 500 + band), **kw)


def pits_sel(vw, h, alb, c, a, age, s, rs, **kw):
    class _R:                                                       # estrae i numeri per tutti e ne tiene solo la parte visibile
        def normal(_, m, d, n): return rs.normal(m, d, len(a))[s]
        def uniform(_, l, u, n): return rs.uniform(l, u, len(a))[s]
    if s.any(): pits(vw, h, alb, c[s], a[s], age[s], _R(), **kw)


# ---------------------------------------------------------------- il cratere del portale (complesso: terrazze, fondo di roccia fusa, picchi centrali)
def portal_crater(vw, h, alb, dP, ang, warp):
    e = PA * 3.3; j0, j1 = np.searchsorted(vw.sx, (PORT[0] - e, PORT[0] + e)); i0, i1 = np.searchsorted(-vw.sy, (-PORT[1] - e, -PORT[1] + e))
    X, Rd = np.full(vw.shape, 9, F), np.zeros(vw.shape, F)
    if j1 - j0 < 2 or i1 - i0 < 2: return X, Rd
    w = (slice(i0, i1), slice(j0, j1)); i_ = 1 - sstep(.90, 1.25, dP[w]); lev = float((h[w] * i_).sum()) / max(float(i_.sum()), 1e-6); del i_
    for i in range(i0, i1, 400):                                    # a strisce, per non riempire la memoria
        q = (slice(i, min(i + 400, i1)), slice(j0, j1)); X[q], Rd[q] = _portal(vw, h, alb, dP, ang, warp, q, lev)
    return X, Rd


def _portal(vw, h, alb, dP, ang, warp, q, lev):
    ppr = vw.ppr; U, V = vw.U[q], vw.V[q]; th = ang[q]; wp = warp[q]; o = dict(ppr=ppr)
    med = fbm(U, V, 21, 5, 503, .8, **o); fin = fbm(U, V, 62, 8, 504, .82, **o)
    x = dP[q] / (1 + .060 * (ring(th, 501, 1.5, 3, 1.1, 'billow') + .05) + .012 * ring(th, 502, 5, 4, .9) + .016 * wp + .006 * med)      # orlo a smerli: nicchie di frana
    fl = .55 + .045 * ring(th, 505, 1.3, 3, .8); t = np.clip((x - fl) / (1 - fl), 0, 1)
    # pareti: gradoni che si fondono e si interrompono, scarpate ripide e ripiani quasi piani
    bow = 4 * t * (1 - t); jog = polar(th, x * 0, 1.9, 1, 3, 516, .8); lob = polar(th + .10 * med, x, 1.45, 1.5, 3, 506, .8)
    s = t ** 1.15 * 3.7 + bow * (1.10 * lob + .40 * sstep(-.16, .16, jog) + .25 * med + .07 * fin); k = np.floor(s); u = s - k
    mix = np.clip(.72 + 1.2 * polar(th + 7, x, 1.7, 2.6, 3, 517, .8), .30, .95); st = (k + sstep(.36, .95, u) * .94 + .06 * u) / 3.7; w = np.clip((1 - mix) * t + mix * st, 0, 1.05); w = w * (.46 + .54 * w)
    scarp = sstep(.34, .55, u) * (1 - sstep(.82, 1, u)) * bow * mix
    flute = polar(th + .05 * med, x, 9, 1.2, 5, 507, .7)
    D, rim = F(.0350), F(.0058); ins = -D + (D + rim) * w
    ins += scarp * .0013 * flute + bow * (.0010 * flute + (.0010 * med + .0011 * fin)) + sstep(0, .10, t) * (1 - sstep(.88, 1, t)) * F(.0005) * fbm(U, V, 190, 5, 508, .7, mode='billow', **o)
    # fondo: colata liscia a nord-ovest, collinette a sud-est, fratture sottili
    a = th - .4; hum = sstep(-.35, .55, np.cos(a + 1.05) + .9 * med + .2 * wp); flo = 1 - sstep(.0, .12, t)
    ins += flo * (hum * (.0013 * np.maximum(fbm(U, V, 44, 5, 509, .75, mode='billow', **o), -.25) + .0009 * fin) + .0006 * med + (1 - hum) * .00016 * fin)
    crk = fbm(U + .010 * med, V, 30, 2, 510, 1.1, mode='ridge', **o); ins -= flo * (1 - .75 * hum) * sstep(.94, .995, crk) * F(.00022) * sstep(-.1, .5, ring(th, 515, 1.2, 2))
    # picchi centrali: massicci a creste
    dx, dy = (vw.px_[q] - F(PORT[0])) / F(PA), (vw.py_[q] - F(PORT[1])) / F(PA); wx, wy = dx + .040 * med + .012 * fin, dy + .040 * fbm(U, V, 21, 5, 511, .8, **o)
    pk = np.zeros(x.shape, F); rg = fbm(U, V, 36, 6, 512, .85, mode='ridge', **o)
    for ox, oy, rx, ry, ro, H in ((-.055, .055, .150, .085, .7, 1.), (.075, -.015, .125, .080, -.5, .80), (-.015, -.105, .100, .055, .25, .55), (.150, .095, .065, .045, .9, .36), (-.160, -.050, .060, .040, -.2, .28), (.055, .150, .045, .035, .4, .22)):
        cr, sr = math.cos(ro), math.sin(ro); g = np.sqrt((((wx - ox) * cr + (wy - oy) * sr) / rx) ** 2 + (((wy - oy) * cr - (wx - ox) * sr) / ry) ** 2); np.maximum(pk, H * np.where(g < 1.3, np.maximum(1 - g / 1.3, 0) ** 1.25, 0), out=pk)
    pk = pk * (.78 + .36 * rg + .12 * fin); ins += pk.astype(F) * F(.0140)
    # fuori: orlo, collinette, poi solchi radiali che svaniscono
    y = np.maximum(x, 1); z = np.exp(-(y - 1) / .42); rad = polar(th + .06 * med + .05 * wp, np.log(y) * 2.2, 8.5, 1.7, 6, 513, .95)
    out = F(rim * 1.15) * np.maximum(x, .8) ** -3.4 + z * (.0009 * med + .0007 * fin) + sstep(1.02, 1.35, y) * np.exp(-(y - 1) / .62) * F(.00120) * rad + sstep(1.0, 1.05, y) * np.exp(-((y - 1.16) / .12) ** 2) * F(.0012) * polar(th + .05 * med, y, 2.6, 7.5, 4, 514, .95)
    out *= 1 - sstep(2.5, 3.2, y)
    b = h[q]; i_ = 1 - sstep(.90, 1.25, x); ii = i_ * F(.96); b = b * (1 - ii) + F(lev) * ii
    ins = ins + np.maximum(x - 1, 0) * F(.10); kk = F(.0007); lo = np.minimum(ins, out); e_ = (lo - kk * np.log1p(np.exp(-np.minimum(np.abs(ins - out) / kk, 30)))).astype(F)      # orlo arrotondato (minimo morbido)
    e_ = np.where(x > 1.25, out, e_); h[q] = b * (1 - .45 * np.exp(-np.maximum(x - 1, 0) / .30) * (x > 1)) + F(lev * .45) * np.exp(-np.maximum(x - 1, 0) / .30) * (x > 1) + e_
    # albedo: pareti fresche chiare con colature, fondo più scuro, picchi chiari, coltre chiara a ventaglio
    wall = sstep(.02, .25, t) * (x < 1.03)
    al = wall * (.075 + .12 * flute + .05 * fin + .07 * scarp) - flo * (1 - sstep(.02, .10, pk)) * (.050 * (1 - hum) + .02 - .05 * med) + sstep(.05, .30, pk) * (.12 + .10 * fin)
    al += (x >= 1) * (np.exp(-(y - 1) / .30) * (.10 + .12 * rad) + np.exp(-(y - 1) / .9) * .10 * np.clip(rad, -.3, 1)) * (1 - sstep(2.4, 3.2, y))
    alb[q] += al.astype(F); return x, rad


def secondaries(vw, h, alb):
    """Crateri secondari del portale: catene radiali, grappoli e una nube di fori minuti."""
    rs = np.random.default_rng(77); e, no = tangent(PORT); C, A, G = [], [], []
    def put(ds, th, a, ag): v = PORT + (e * np.cos(th)[:, None] + no * np.sin(th)[:, None]) * (ds * PA)[:, None]; C.append(v / np.linalg.norm(v, axis=1)[:, None]); A.append(a); G.append(ag)
    for _ in range(95):                                             # catene
        n = rs.integers(4, 17); t0 = rs.uniform(-np.pi, np.pi); d0 = 1.55 + rs.exponential(.75); a = .0011 * (1 - rs.uniform(0, 1, n)) ** -.38 * rs.uniform(.8, 1.9); a = np.minimum(a, .0062)
        d = d0 + np.cumsum(a * rs.uniform(1.1, 2.6, n)) / PA; put(d, t0 + rs.normal(0, .0045, n) + rs.normal(0, .10) * (d - d0) / d0, a, rs.uniform(.30, .75, n))
    for _ in range(46):                                             # grappoli
        n = rs.integers(6, 30); t0 = rs.uniform(-np.pi, np.pi); d0 = 1.5 + rs.exponential(.8); put(d0 + rs.normal(0, .10, n), t0 + rs.normal(0, .045, n), np.minimum(.0010 * (1 - rs.uniform(0, 1, n)) ** -.5, .0055), rs.uniform(.35, .85, n))
    n = 6500; put(1.25 + rs.exponential(.75, n), rs.uniform(-np.pi, np.pi, n), np.minimum(.00042 * (1 - rs.uniform(0, 1, n)) ** -.48, .003), rs.uniform(.3, .9, n))
    pits(vw, h, alb, np.concatenate(C), np.concatenate(A), np.concatenate(G), rs, ve=1.25, el=.16, flat=.4)


# ---------------------------------------------------------------- raggi: filamenti lunghi, sottili e deboli attorno ai crateri giovani
def rays(vw, wu, warp):
    k = max(1, int(round(.0011 * vw.ppr))); sub = (slice(None, None, k),) * 2; p = [t[sub] for t in (vw.px_, vw.py_, vw.pz)]; wl, wp = wu[sub], warp[sub]; ray = np.zeros(wl.shape, F); pp = vw.ppr / k
    brk = np.clip(.62 + 1.1 * fbm(vw.U[sub], vw.V[sub], 27, 5, 63, .55, ppr=pp), .12, 1.5)                      # interruzioni lungo i raggi
    for i, (la, lo, D, ln, st, n) in enumerate(RAYS):
        c = sel(la, lo); a0 = D / 2 / KM; e, no = tangent(c); a = p[0] * F(e[0]) + p[1] * F(e[1]) + p[2] * F(e[2]); b = p[0] * F(no[0]) + p[1] * F(no[1]) + p[2] * F(no[2]); cd = p[0] * F(c[0]) + p[1] * F(c[1]) + p[2] * F(c[2])
        sd = np.sqrt(a * a + b * b); d = np.arctan2(sd, cd).astype(F); th = np.arctan2(b, a).astype(F)
        if d.min() > ln * 1.35: continue
        rr = np.random.default_rng(900 + i); y = np.maximum(d / F(a0), .2); acc = np.zeros(wl.shape, F)
        fil = polar(th + .05 * wp, np.log(y) * .55, 15, 1.1, 5, 920 + i, .55); fan = polar(th, np.log(y) * .4, 2.3, .6, 3, 940 + i, .7)
        for j in range(n):                                          # ogni raggio parte tangente all'orlo, si assottiglia e svanisce
            t = rr.uniform(-np.pi, np.pi); l = ln * (.22 + 1.0 * rr.uniform() ** 1.9); off = rr.normal(0, .75) * a0; wd = (.0011 + .0021 * rr.uniform() ** 2) * (1 + .7 * l); am = .30 + .70 * rr.uniform() ** 1.5
            u, v = a * F(math.cos(t)) + b * F(math.sin(t)), b * F(math.cos(t)) - a * F(math.sin(t)); q = np.clip(u / F(l), 0, 1); pr = (v - F(off) - F(rr.normal(0, .035)) * u * u / F(l) + F(.0045) * wl * q + F(.0009) * wp) / (F(wd) * (.75 + 1.1 * q))
            acc += (np.exp(-pr * pr) + .30 * np.exp(-np.abs(pr) * .55)) * (u > 0) * (1 - q) ** 1.35 * sstep(.7 * a0, 2.2 * a0, u) * F(am)
        halo = np.exp(-np.maximum(y - 1, 0) / 1.5) * (.42 + .55 * fil + .75 * fan + .3 * wp) + .55 * np.exp(-np.maximum(y - 1, 0) / 4.2) * np.clip(.10 + 1.0 * fil + 1.5 * fan, 0, 1.3)
        ray += F(st) * (np.minimum(acc, 1.25) * brk * (.62 + .5 * np.exp(-d / F(ln * .3))) + np.maximum(halo, 0) * sstep(.75, 1.02, y))
    return upsample(ray, k, vw.shape)


def fresh_albedo(alb, q, x, st, vw, warp, seed):
    """Cratere giovane visto col Sole alto: pareti chiare con bande radiali scure, fondo grigio, colletto scuro di roccia fusa."""
    f = fbm(vw.U[q], vw.V[q], 150, 4, seed, .6, ppr=vw.ppr); alb[q] += F(st) * (sstep(.42, .72, x) * (1 - sstep(.98, 1.10, x)) * (.15 + .22 * f + .20 * warp[q]) - (1 - sstep(.38, .52, x)) * .05 - .035 * np.exp(-((x - 1.22) / .13) ** 2) + .03 * np.exp(-((x - 1.02) / .06) ** 2)).astype(F)


def light(vw, h):
    """Sole + luce rimbalzata: (mu0, mu, ombra, copertura, coseno verso le pareti illuminate di fronte)."""
    g = F(vw.ppr); hy, hx = np.gradient(h); hx *= g; hy *= -g; dot = hx * vw.px_ + hy * vw.py_; hx -= dot * vw.px_; hy -= dot * vw.py_
    nx, ny, nz = vw.px_ - hx, vw.py_ - hy, vw.pz + dot * vw.pz; del hx, hy, dot; k = 1 / np.sqrt(nx * nx + ny * ny + nz * nz); nx *= k; ny *= k; nz *= k; del k
    mu0 = nx * F(L[0]) + ny * F(L[1]) + nz * F(L[2]); mb = np.clip(.45 - .60 * (nx * F(L[0]) + ny * F(L[1])) + .25 * nz, 0, None); mu = np.clip(nz, .02, 1); del nx, ny, nz
    zz = (1 + h) ** 2 - vw.r2; cov = np.clip(zz * g * .5 + .5, 0, 1); Z = np.where(zz > 0, np.sqrt(np.maximum(zz, 0)), -1).astype(F); del zz
    return mu0, mu, shadows(vw, Z, L), cov, mb


def moon(vw):
    U, V, ppr = vw.U, vw.V, vw.ppr; p = (vw.px_, vw.py_, vw.pz); km = 1 / KM; o = dict(ppr=ppr)
    def dots(c): return p[0] * F(c[0]) + p[1] * F(c[1]) + p[2] * F(c[2])
    wu = fbm(U, V, 3.1, 7, 11, .9, **o); wv = fbm(U, V, 3.1, 7, 12, .9, **o)
    warp = fbm(U, V, 14, 5, 13, .75, **o)
    # --- bacini dei mari
    m = np.full(vw.shape, -1, F); tint = np.zeros(vw.shape, F)
    for la, lo, rn, re, rot, dp, tn in MARIA:
        c = sel(la, lo); e, n = tangent(c); a, b = dots(e) + .075 * wu, dots(n) + .075 * wv; r = math.radians(rot); a, b = a * F(math.cos(r)) - b * F(math.sin(r)), a * F(math.sin(r)) + b * F(math.cos(r))
        d = np.sqrt((a / F(math.sin(math.radians(re)))) ** 2 + (b / F(math.sin(math.radians(rn)))) ** 2); q = np.where(dots(c) > .2, (1 - d) * F(dp), -1); q = np.clip(q, -1, .5)
        m = np.where(q > m, q, m); tint += F(tn) * sstep(-.1, .4, q)
    del a, b, d, q
    near = sstep(-.45, -.02, m)
    # --- altipiani: rilievo di base + crateri antichi
    h = fbm(U, V, 2.2, 5, 21, .8, **o) * F(1.7 * km) * (1 - .5 * near)
    alb = np.zeros(vw.shape, F)
    for la, lo, D, ag in sorted(OLD, key=lambda t: -t[3]): stamp(vw, h, sel(la, lo), D / 2 / KM, ag, warp=warp, k_flat=.7)
    craters(vw, h, alb, .20, .045, 5, fresh=.16, clus=.25, ve=1.6, el=.075)
    # catene montuose
    ridg = fbm(U, V, 26, 6, 31, .85, mode='ridge', **o)
    for la, lo, rr, a0, a1, H in RINGS:
        c = sel(la, lo); e, n = tangent(c); a, b = dots(e) + .02 * wu, dots(n) + .02 * wv; d = np.degrees(np.arctan2(np.sqrt(a * a + b * b), dots(c))) / rr; az = np.degrees(np.arctan2(a, b)) % 360
        win = 1. if a1 - a0 >= 360 else np.clip(np.minimum((az - a0) % 360, (a1 - az) % 360) / 12, 0, 1) * (((az - a0) % 360) < (a1 - a0))
        prof = np.where(d < 1, np.exp(-((d - 1) / .035) ** 2), np.exp(-(d - 1) / .11)); h += (prof * win * H * (.35 + 1.3 * ridg)).astype(F) * F(2.4 * km)
    del ridg, d, az, win, prof, a, b, wv
    # --- colata di lava: allaga tutto ciò che sta sotto il livello, solo dentro i bacini (niente laghetti isolati)
    h -= F(5.2 * km) * sstep(-.10, .22, m); lev = F(-2.1 * km); soft = F(.55 * km); rag = fbm(U, V, 19, 7, 43, .62, **o)
    mare = sstep(-soft, soft, lev - h + rag * F(.7 * km)) * sstep(-.17, -.02, m + .10 * rag); top = sstep(.15 * km, 1.3 * km, h - lev)
    wr = fbm(U + .02 * wu, V, 5.2, 3, 42, 1, mode='ridge', **o); wr = np.maximum(wr - .62, 0); wr = wr * (1 + .9 * fbm(U, V, 60, 4, 44, .8, **o))                    # creste di compressione, corrugate
    lava = lev + fbm(U, V, 6, 4, 41, .9, **o) * F(.16 * km) + wr * F(1.15 * km); flow = fbm(U + .05 * wu, V - .03 * wu, 4.2, 6, 45, .72, **o); lava += (sstep(-.012, .012, flow) + sstep(-.010, .010, flow - .22) + sstep(-.010, .010, flow + .25)) * F(.025 * km)      # fronti delle colate
    h = h * (1 - mare) + (lava + (h - lev) * F(.05)) * mare; del lava, wr
    # bordo dei mari: polvere chiara e scura mescolate su 2-4 unità, con sfrangiature
    shore = 1 - soft_blur(vw, mare, .026); md = soft_blur(vw, mare, .0062); md = md + 4 * md * (1 - md) * (.34 * rag + .22 * fbm(U, V, 75, 6, 46, .55, **o)); md = sstep(.08, .92, md) * (1 - .55 * top); del rag, top
    # --- rugosità fine
    hi = 1 - mare; del mare
    h += fbm(U, V, 38, 9, 22, .92, **o) * F(.75 * km) * (hi * .93 + .07)
    # --- crateri giovani, il portale e la loro coltre
    for i, (la, lo, D, ag) in enumerate(YOUNG):
        r = stamp(vw, h, sel(la, lo), D / 2 / KM, ag, warp=warp, ext=2.6, ve=1.6 if ag or D > 80 else 2.3, wa=.10, terr=.055)
        if r is not None and ag <= .05: fresh_albedo(alb, r[0], r[1], 1. if ag == 0 and D < 80 else .35, vw, warp, 950 + i)
    dP = np.sqrt((p[0] - F(PORT[0])) ** 2 + (p[1] - F(PORT[1])) ** 2 + (p[2] - F(PORT[2])) ** 2) / F(PA); ang = np.arctan2(p[1] - F(PORT[1]), p[0] - F(PORT[0])).astype(F)
    xP, rad = portal_crater(vw, h, alb, dP, ang, warp); del dP, ang
    secondaries(vw, h, alb)
    craters(vw, h, alb, .034, .010, 6, fresh=.28, clus=.8, halo=.24, halo_p=.09, ve=1.3, slope=2.15, keep=lambda c: np.where(np.linalg.norm(c - PORT, axis=1) < PA * 1.15, .45, 1.))
    # --- albedo
    A = .47 * (1 + .30 * fbm(U, V, 3.6, 8, 61, .5, **o) + .12 * fbm(U, V, 40, 6, 64, .45, **o)); nu = fbm(U + .04 * wu, V, 2.6, 8, 62, .75, **o)
    unit_ = sstep(-.05, .05, nu) * .50 + sstep(.20, .30, nu) * .40 - sstep(-.05, .05, -.26 - nu) * .50 + .30 * sstep(-.02, .02, flow) - .22 * sstep(-.02, .02, flow - .22); del nu, flow       # colate di età diverse
    Am = .162 * (1 + .27 * unit_ + .42 * shore + .15 * fbm(U, V, 9, 8, 65, .5, **o) + .13 * fbm(U, V, 70, 6, 66, .4, **o) - .19 * np.clip(tint, -1, 1.2)); del unit_, shore
    dark = np.maximum(md, .45 * sstep(-.14, .1, m)); del md
    dark = dark * sstep(1.0, 1.55, xP + .35 * rad); A = A * (1 - dark) + Am * dark; del Am
    A = np.where(m < -.3, A, A * (1 - .10 * hi * near)); del near, m, xP, rad
    ray = rays(vw, wu, warp); del warp, wu
    A = A + (F(.70) - A) * np.clip(ray * .40, 0, .62) + alb * (.55 + .45 * hi); del ray, alb, hi
    # --- luce
    mu0, mu, lit, cov, mb = light(vw, h); del h
    m0 = np.clip(mu0, 0, 1); A = np.clip(A, .05, 1.1)
    E = (.62 * 2 * m0 / (m0 + mu) + .55 * m0) * lit; del m0, mu0
    I = E * A; bnc = soft_blur(vw, I * cov, .030); I += mb * bnc * A * F(.22); del E, bnc, mb                                      # le pareti al sole rischiarano le ombre
    warm = np.stack([1 + .035 * (1 - dark) - .035 * dark * tint, np.ones(vw.shape, F), .93 - .02 * (1 - dark) + .06 * dark * (1 + tint)], -1).astype(F); del dark, tint
    warm *= (I * F(1.18))[..., None]; del I; amb = (F(.0035) + F(.0075) * mu) * np.clip(A, 0, 1)                                     # luce cinerea della Terra
    for k, (t, f) in enumerate(((.72, .0008), (.85, .0011), (1.12, .0032))): warm[..., k] += amb * F(t) + F(f)
    return warm, cov


def image(x, y, w, px):
    vw = View(x, y, w, px, 2, pad=.12); sky = stars(x, y, w, px, 16, base=(.00089, .00089, .00195))
    vw.X = vw.Y = None                                              # non servono più: a 5200 px pesano 330 MB
    if vw.ok: sky = vw.compose(*moon(vw), sky)
    return np.clip(tone(sky, 1.06), 0, 1) ** 1.06


if __name__ == '__main__':
    zl.main(16, image=image, details=[(560, 440, 240)])
