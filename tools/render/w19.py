"""19 — Vulcano in eruzione visto a picco. Solo numpy: campo di altezze eroso (stream power), colate a particelle, lago di lava con zolle
di crosta che si aprono lungo spaccature continue, bocca laterale con cono di scorie, massi. Ombre e cavità del rilievo fine calcolate dentro ogni
tassello, luce delle spaccature sugli spigoli, pennacchio volumetrico marciato raggio per raggio. I tasselli girano in parallelo su 4 thread."""
import math, os, time, hashlib, glob
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
import zl

S0, SPAN, G = -60.0, 1120.0, 1120          # dominio in unità di scena e celle della griglia (1 unità per cella)
SUN = np.array([-1.0, 0.95, 0.92])         # luce radente dall'alto a sinistra (x a destra, y in alto, z verso la camera)
MAPS, TREES = {}, {}
POOL, MARG = ThreadPoolExecutor(4), [8]      # tasselli in parallelo; margine dei tasselli in campioni
PLK = ('pl_f', 'pl_ts', 'pl_tu', 'pl_top', 'pl_sh')
PN, PZ, PBOX = 560, 144, (392., -84., 720.) # griglia del pennacchio: lato, strati, riquadro in unità di scena


# ------------------------------------------------------------------ rumore
LAT, RES = {}, [2.]                        # reticoli già pronti; unità di scena per campione (per saltare il dettaglio invisibile)


def lattice(seed, n=64, o=3):
    if (seed, n, o) not in LAT: LAT[seed, n, o] = nd.spline_filter(np.random.default_rng(seed).uniform(-1, 1, (n, n)).astype(np.float32), o, mode='grid-wrap')
    return LAT[seed, n, o]


def noise(X, Y, size, seed, n=0, o=0):
    """rumore liscio -1..1; size = dimensione delle macchie in unità di scena; o = grado delle spline (2 per il dettaglio fine: costa il 40% in meno)"""
    n = n or (64 if size >= 5 else 256); o = o or (3 if size >= 5 else 2); return nd.map_coordinates(lattice(seed, n, o), [Y / size, X / size], order=o, mode='grid-wrap', prefilter=False, output=np.float32) * 1.4


def fbm(X, Y, size, seed, octv=5, gain=.5, ridged=False):
    s = 0; a = 1; t = 0
    for i in range(octv):
        n = noise(X + 13.7 * i, Y - 7.3 * i, size / 2 ** i, seed + i, 64)
        s = s + a * ((1 - 2 * np.abs(n)) if ridged else n); t += a; a *= gain
    return s / t


def fb(X, Y, size, seed, octv=5, gain=.5, kind=0):
    """fbm con ottave ruotate; kind 1 = creste, 2 = bolle; le ottave più fini di un campione svaniscono"""
    s = np.zeros_like(X); a = 1; t = 0
    for i in range(octv):
        z = size / 2.03 ** i; f = float(zl.smooth(1.5, 3.6, z / RES[0])); t += a
        if f > 0:
            c, k = math.cos(1.1 * i + seed), math.sin(1.1 * i + seed); n = noise(c * X + k * Y + 13.7 * i, c * Y - k * X - 7.3 * i, z, seed + i, 128, 2); s += a * f * (n if kind == 0 else (.62 - 1.7 * np.abs(n)) if kind == 1 else (1.7 * np.abs(n) - .62))
        a *= gain
    return s / t


def grid(n=G, s0=S0, span=SPAN):
    g = s0 + (np.arange(n) + .5) / n * span
    return np.meshgrid(g.astype(np.float32), g.astype(np.float32))


def samp(A, X, Y, order=1):
    """campiona una mappa definita sulla griglia del dominio alle coordinate di scena"""
    k = A.shape[0] / SPAN
    return nd.map_coordinates(A, [(Y - S0) * k - .5, (X - S0) * k - .5], order=order, mode='nearest')


smooth = zl.smooth


# ------------------------------------------------------------------ erosione fluviale (stream power implicito, alberi risolti per raddoppio)
def erode(H, dx, K, it, rng, m=.5, diff=.35, mask=1.):
    n = H.shape[0]; N = n * n; idx = np.arange(N).reshape(n, n); H = H.astype(np.float64); A = None
    for q in range(it):
        best = np.full((n, n), 1e-6); rc = idx.copy(); jit = np.exp(.4 * rng.normal(size=(n, n)))
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if ox or oy:
                    s = (H - np.roll(H, (-oy, -ox), (0, 1))) / math.hypot(ox, oy) * np.roll(jit, (-oy, -ox), (0, 1)); k = s > best; best[k] = s[k]; rc[k] = np.roll(idx, (-oy, -ox), (0, 1))[k]
        for e in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]): rc[e] = idx[e]
        r = rc.ravel(); root = r == idx.ravel(); a = np.ones(N); p = np.where(root, N, r)
        for k in range(12):                                        # area drenata = somma del sottoalbero
            a = a + np.bincount(p, a, N + 1)[:N]; p = np.append(p, N)[p]
        A = a * dx * dx; c = np.where(root, 0, K * A ** m / dx) * np.broadcast_to(mask, (n, n)).ravel()
        u = H.ravel() / (1 + c); b = c / (1 + c); p = r.copy()
        for k in range(12): u = u + b * u[p]; b = b * b[p]; p = p[p]
        H = u.reshape(n, n) + b.reshape(n, n) * H.ravel()[p].reshape(n, n); g = nd.gaussian_filter(H, .8); H = H + (g - H) * diff * mask
    return H.astype(np.float32), A.reshape(n, n).astype(np.float32)


# ------------------------------------------------------------------ colate: particelle che scendono e riempiono i solchi
def flow(H, starts, rng, n=1500, rounds=14, life=330, width=5., thick=.006):
    """ritorna spessore, età media, direzione, densità di passaggio (0..1)"""
    m = H.shape[0]; T = np.zeros_like(H); A, VX, VY, W = (np.zeros(m * m) for _ in range(4)); k = m / SPAN; o = (500 - S0) * k
    for r in range(rounds):
        gy, gx = np.gradient(nd.gaussian_filter(H + T, 4.5)); st = np.array(starts, np.float32)[rng.integers(0, len(starts), n)]; dx, dy = st[:, 2].copy(), st[:, 3].copy()
        a = rng.normal(0, width, n); x = (st[:, 0] - S0) * k - dy * a; y = (st[:, 1] - S0) * k + dx * a; L = life * st[:, 4] * (.25 + .75 * rng.power(1.7, n)); I, V = [], []; nx, ny = rng.normal(0, 1, (2, n))
        for t in range(int(L.max())):
            on = t < L; ix = np.clip(x, 1, m - 2).astype(int); iy = np.clip(y, 1, m - 2).astype(int); nx = nx * .95 + rng.normal(0, .31, n); ny = ny * .95 + rng.normal(0, .31, n)
            q = np.hypot(x - o, y - o) + 1; ax = -gx[iy, ix] * 100 + .22 * (x - o) / q + .14 * nx; ay = -gy[iy, ix] * 100 + .22 * (y - o) / q + .14 * ny; g = np.hypot(ax, ay) + 1e-6
            dx = dx * .9 + .1 * ax / g; dy = dy * .9 + .1 * ay / g; l = np.hypot(dx, dy) + 1e-6; x = x + np.where(on, dx / l, 0); y = y + np.where(on, dy / l, 0)
            i = np.clip(y, 0, m - 1).astype(int) * m + np.clip(x, 0, m - 1).astype(int); I.append(i[on]); V.append(np.stack([np.full(on.sum(), t), (dx / l)[on], (dy / l)[on]]))
        I = np.concatenate(I); V = np.concatenate(V, 1); D = np.bincount(I, minlength=m * m).astype(float); W += D
        for a, v in zip((A, VX, VY), V): a += np.bincount(I, v, m * m)
        T += thick * (1 - np.exp(-nd.gaussian_filter(D.reshape(m, m), 2.2) * 40 / n))
    f = lambda q, s: nd.gaussian_filter(q.reshape(m, m), s).astype(np.float32); w = f(W, 3) + 1e-6; vx, vy = f(VX, 5), f(VY, 5); l = np.hypot(vx, vy) + 1e-9; d = f(W, 1.6)
    return T.astype(np.float32), f(A, 3) / w, vx / l, vy / l, np.clip(np.log1p(d * 1500 / n) / np.log1p(np.percentile(d[d > 1], 97) * 1500 / n), 0, 1.2)


def frac(h):
    h = np.sin(h) * 43758.5453; return (h - np.floor(h)).astype(np.float32)


def cracks(X, Y, size, seed, warp=.3, kink=.5):
    """rete di fratture spigolose: distanza vera dal bordo della zolla (unità), id della zolla, casuale per bordo (sfumato agli incroci), centro della zolla"""
    k1, k2 = fb(X, Y, size * .16, seed + 5, 5, .55, 1), fb(X, Y, size * .16, seed + 15, 5, .55, 1); w = size * warp
    x = X + w * (noise(X, Y, size * .9, seed + 1) + .3 * noise(X, Y, size * .3, seed + 2)) + kink * k1; y = Y + w * (noise(X, Y, size * .9, seed + 3) + .3 * noise(X, Y, size * .3, seed + 4)) + kink * k2
    if (size, seed) not in TREES:                                    # un punto casuale per casella: uguale per ogni tassello
        n = int((SPAN + 80) / size); g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2); p = (g + np.random.default_rng(seed).uniform(0, 1, g.shape)) * size + S0 - 40; TREES[size, seed] = p.astype(np.float32), cKDTree(p)
    p, tree = TREES[size, seed]; d, i = tree.query(np.c_[x.ravel(), y.ravel()], k=5); d = d.astype(np.float32); a = p[i[:, 0]]; e = np.full(len(d), 99., np.float32)
    for j in range(1, 5): b = p[i[:, j]] - a; e = np.minimum(e, (d[:, j] ** 2 - d[:, 0] ** 2) / (2 * np.sqrt(b[:, 0] ** 2 + b[:, 1] ** 2)))
    q = d - d[:, :1]; g = np.clip(1 - q / (q[:, 4:] + 1e-5), 0, 1) ** 2 * np.exp(-q / (.09 * size)); s, t = 0, 1e-9
    for u in range(4):
        for v in range(u + 1, 4): w = g[:, u] * g[:, v]; s = s + w * frac((i[:, u] + i[:, v]) * 12.9898 + (i[:, u] * i[:, v] % 9973) * 78.233); t = t + w
    f = lambda q: q.reshape(X.shape); return f(e), f(i[:, 0]), f(s / t), a.reshape(X.shape + (2,))


def rocks(X, Y, size, seed, R0, R1, dens):
    """sassi sparsi, uno al massimo per casella: altezza (unità di scena), tono casuale"""
    if ('r', seed) not in TREES: TREES['r', seed] = np.random.default_rng(seed).random((128, 128, 6)).astype(np.float32)
    if R1 < RES[0] * .7: return np.zeros_like(X), np.zeros_like(X)
    c, k = math.cos(seed), math.sin(seed); X, Y = c * X + k * Y, c * Y - k * X; i, j = np.floor(X / size).astype(np.int32), np.floor(Y / size).astype(np.int32); q = TREES['r', seed][j % 128, i % 128]
    R = R0 + (R1 - R0) * q[..., 0] ** 3; m = R * 1.4 / size; x, y = X - (i + m + (1 - 2 * m) * q[..., 1]) * size, Y - (j + m + (1 - 2 * m) * q[..., 2]) * size; a = q[..., 3] * 6.28; c, k = np.cos(a), np.sin(a); x, y = c * x + k * y, (c * y - k * x) * (1.1 + .5 * q[..., 4])
    d = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(x + y * .6) * .82) * .55 + .5 * np.hypot(x, y); h = np.sqrt(np.clip(1 - (d / R) ** 2, 0, 1)) * R * (.7 + .5 * q[..., 5]) * (1 + .22 * (x + y) / R)      # blocchi sfaccettati
    return h * (q[..., 4] * 7.3 % 1 < dens), q[..., 5]


def rgb(h):
    return np.array(zl.lin(h)[:3], np.float32)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


# ------------------------------------------------------------------ terreno
BREACH = [(1.22, .13), (.10, .07)]      # angolo (y in giù), semilarghezza
VENT = (373., 605.)                      # bocca laterale


def terrain():
    rng = np.random.default_rng(19); X, Y = grid()
    wx = X + 26 * fbm(X, Y, 260, 1, 3); wy = Y + 26 * fbm(X, Y, 260, 5, 3); dx, dy = (wx - 500) / 100, (wy - 500) / 100
    r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    lobes = noise(np.cos(th) * 60 + 200, np.sin(th) * 60 + 200, 34, 9)
    H = 2.05 * np.exp(-(r / 3.2)) + 2.0 * np.exp(-r / .95) + .10 * fbm(X, Y, 260, 11, 3) * smooth(1.2, 3, r) + .05 * fbm(X, Y, 80, 17, 4, ridged=True) * smooth(1.6, 2.4, r)
    H = H + .07 * smooth(1.55, 2.3, r) * noise(np.cos(th) * 90 + 300, np.sin(th) * 90 + 300, 9, 21) * np.exp(-((r - 2.6) / 1.4) ** 2)
    m0 = smooth(1.5, 1.95, r); H = nd.zoom(H, 280 / G, order=1)
    for n, K, it, am in ((280, .034, 30, .05), (560, .026, 16, .016), (1120, .016, 9, .005)):
        if n > 280: H = nd.zoom(H, 2, order=3)
        x_, y_ = grid(n); H = H + am * fbm(x_, y_, 50 * 280 / n, 41 + n, 4); H, FL = erode(H, SPAN / n / 100, K, it, rng, mask=nd.zoom(m0, n / G, order=1))
    q = [samp(H, X + 6 * noise(X, Y, 46, 25) + 2.5 * noise(X, Y, 13, 26), Y + 6 * noise(X, Y, 46, 27) + 2.5 * noise(X, Y, 13, 28), 3), samp(FL, X + 6 * noise(X, Y, 46, 25) + 2.5 * noise(X, Y, 13, 26), Y + 6 * noise(X, Y, 46, 27) + 2.5 * noise(X, Y, 13, 28))]; H, FL = q   # niente canali dritti
    # coni parassiti spenti
    for cx, cy, R, h, seed in ((240, 306, 74, .46, 31), (806, 706, 58, .36, 33)):
        q = np.hypot(X - cx + 5 * noise(X, Y, 40, seed), Y - cy + 5 * noise(X, Y, 40, seed + 5)) / R
        q = q * (1 + .05 * noise(X, Y, 9, seed + 9)); base = float(nd.gaussian_filter(H, 20)[int(cy - S0), int(cx - S0)]); t = smooth(1.3, .9, q); H = H + (base + (H - base) * .5 - H) * t * .6 + h * np.where(q < .28, 1 - np.clip(.28 - q, 0, .2) * 1.1, np.clip((1.3 - q) / 1.02, 0, 1) ** 1.5)
    # cratere: orlo frastagliato, pareti a terrazze, lago
    r0 = np.hypot(X - 500, Y - 500) / 100; th0 = np.arctan2(Y - 500, X - 500)
    rim = 1.62 + .13 * lobes + .05 * noise(np.cos(th0) * 90 + 100, np.sin(th0) * 90 + 100, 12, 51) + .03 * noise(X, Y, 14, 52)
    lake = .98 + .05 * noise(np.cos(th0) * 60 + 100, np.sin(th0) * 60 + 100, 22, 53) + .02 * noise(X, Y, 12, 54); Z0 = 1.0
    t = np.clip((r0 - lake) / (rim - lake), 0, 1); wall = np.where(t < .34, t / .34 * .42, np.where(t < .5, .42 + (t - .34) * .35, .476 + (t - .5) / .5 * .524))
    scal = .05 * fbm(np.cos(th0) * 100 + 400, np.sin(th0) * 100 + 400, 16, 57, 3, ridged=True) * np.sin(np.pi * t)
    outer = H; H = np.where(t < 1, Z0 + (np.maximum(outer, 1.42) - Z0) * np.clip(wall + scal, 0, 1.05), outer)
    H = nd.gaussian_filter(H, .8)
    for a, w in BREACH:                                                          # brecce: canyon da cui trabocca il lago
        d = np.abs(np.angle(np.exp(1j * (th0 - a - .10 * noise(X, Y, 70, 58) * smooth(1, 2, r0))))) * r0; top = Z0 + .006 - (r0 - 1.0) * .075; c = top + np.clip(d - w * (1 + .3 * noise(X, Y, 18, 59)), 0, 9) * 1.15 + 9 * (d > 1.2)
        H = np.where(r0 > lake, np.minimum(H, np.maximum(c, top)), H)
    return X, Y, H.astype(np.float32), FL, r0.astype(np.float32), th0, lake, rim


def cone(X, Y):
    """bocca laterale, cono di scorie a ferro di cavallo aperto a valle: distanza lungo la discesa, distanza dal centro, altezza dell'argine 0..1"""
    u, v = (X - VENT[0]) * -.45 + (Y - VENT[1]) * .89, (X - VENT[0]) * .89 + (Y - VENT[1]) * .45; q = np.hypot(np.where(u < 0, u / 1.2, u / 1.15), v) + 1.5 * noise(X, Y, 9, 71) + .7 * noise(X, Y, 3, 72)
    return u, q, np.where(q < 11, smooth(5., 11, q), np.exp(-(np.maximum(q - 11, 0) / 7.) ** 1.5)) * (1 - smooth(2, 8, u) * smooth(8, 4.5, np.abs(v + 1.2 * noise(X, Y, 8, 73))))


def side_vent(X, Y, H):
    u, q, w = cone(X, Y); b = float(nd.gaussian_filter(H, 6)[int(VENT[1] - S0), int(VENT[0] - S0)]); H = H + (b - .10 * smooth(-12, 16, u) - H) * smooth(22, 9, q) * smooth(14, 4, u) * .8
    return H + .19 * w - .035 * smooth(6, 3.5, q)


# ------------------------------------------------------------------ luce sul rilievo: ombra del sole (con penombra) e occlusione del cielo
def shadow(H, d):
    L = SUN / np.hypot(*SUN[:2]); s = np.full_like(H, 9.); st = d / 100
    for k in range(1, 260): q = nd.shift(H, (k * L[1], -k * L[0]), order=1, mode='nearest'); s = np.minimum(s, (H + k * st * L[2] - q + .004) / (k * st * .055 + .004))
    return smooth(-.6, 1, s)


def occlusion(H, d, na=12):
    o = 0
    for a in range(na):
        c, s = math.cos(2 * math.pi * a / na), math.sin(2 * math.pi * a / na); t = np.zeros_like(H)
        for k in (1, 2, 3, 5, 7, 10, 14, 20, 28, 40): t = np.maximum(t, (nd.shift(H, (k * s, k * c), order=1, mode='nearest') - H) / (k * d / 100))
        o = o + 1 / (1 + t * t)
    return o / na


# ------------------------------------------------------------------ pennacchio
def noise3(z, y, x, size, seed):
    r = np.random.default_rng(seed); a = nd.spline_filter(r.uniform(-1, 1, (40,) * 3).astype(np.float32), 3, mode='grid-wrap'); q = np.linalg.qr(r.normal(size=(3, 3)))[0] / size       # reticolo ruotato: nessun allineamento visibile
    return nd.map_coordinates(a, [q[i, 0] * z + q[i, 1] * y + q[i, 2] * x + 7.3 * i for i in range(3)], order=3, mode='grid-wrap', prefilter=False).astype(np.float32) * 1.5


VOL = {}


def vn(z, y, x, size, k):
    """rumore 3D veloce (lineare su un reticolo fitto) in forma di bolle: serve per il dettaglio fine del fumo"""
    if 'n' not in VOL: VOL['n'] = (nd.zoom(np.pad(np.random.default_rng(3).uniform(-1, 1, (40,) * 3).astype(np.float32), 4, mode='wrap'), 4, order=3)[16:-16, 16:-16, 16:-16] * 1.5).astype(np.float32)
    q = np.linalg.qr(np.random.default_rng(900 + k).normal(size=(3, 3)))[0] * 4 / size
    return 2.1 * np.abs(nd.map_coordinates(VOL['n'], [q[i, 0] * z + q[i, 1] * y + q[i, 2] * x + 29.3 * i + 11 * k for i in range(3)], order=1, mode='grid-wrap', output=np.float32)) - .62


def along(x, y): return np.clip((x - 572) * .80 - (y - 446) * .60, 0, 700)


def dens(f, s):
    """campo di forma → densità: bordo netto vicino alla bocca, sempre più sfilacciato lontano"""
    return smooth(0, .32 + .65 * smooth(60, 420, s), f) * (.30 * np.exp(-s / 150) * smooth(-10, 60, s) + .085) + .011 * smooth(-.38, .1, f) * smooth(0, 120, s)


def plume():
    """volume del pennacchio: campo di forma, spessore ottico verso il sole e verso il cielo, ombra a terra"""
    n, nz = PN, PZ; x0, y0, w = PBOX; z0, dz = 60., 345. / nz; h = w / n; g = (np.arange(n) + .5) * h; rng = np.random.default_rng(77); F = np.full((nz, n, n), -2., np.float32); zz = z0 + (np.arange(nz) + .5) * dz
    ax = lambda s: (572 + .84 * s + .00030 * s * s, 446 - .60 * s - .00015 * s * s, 100 + .50 * s - .0003 * s * s, 13 + .20 * s)
    for i in range(190):                                                      # sbuffi sferici lungo l'asse
        s = 520 * rng.random() ** .85; x, y, z, R = ax(s); d = rng.normal(size=3) * R * .55; x, y, z = x + d[0], y + d[1], z + d[2] * .8; R *= rng.uniform(.28, .8); k = [np.clip(int((c - o) / q), 0, m) for c, o, q, m in ((x - R * 1.9, x0, h, n), (x + R * 1.9, x0, h, n), (y - R * 1.9, y0, h, n), (y + R * 1.9, y0, h, n), (z - R * 1.9, z0, dz, nz), (z + R * 1.9, z0, dz, nz))]
        q = np.s_[k[4]:k[5], k[2]:k[3], k[0]:k[1]]; Z, Y, X = np.meshgrid(zz[q[0]] - z, y0 + g[q[1]] - y, x0 + g[q[2]] - x, indexing='ij', sparse=True); f = 1 - np.sqrt(Z * Z + Y * Y + X * X) / R; f = np.where(f < 0, 1.8 * f, f * min(1, .45 + R / 60)).astype(np.float32); F[q] = np.maximum(F[q], f)
    DN = np.zeros_like(F)
    for a in range(0, nz, 10):                                                # a fette, per non occupare memoria
        k = np.nonzero(F[a:a + 10] > -1.4)
        if not len(k[0]): continue
        Z, Y, X = zz[a + k[0]].astype(np.float32), (y0 + g[k[1]]).astype(np.float32), (x0 + g[k[2]]).astype(np.float32); s = along(X, Y); b = 0; wx, wy = 11 * noise3(Z, Y, X, 44, 5), 11 * noise3(Z, Y, X, 44, 6)
        for o, (sz, am) in enumerate(((42, .80), (20, .62), (9.5, .46))): b = b + am * (2.1 * np.abs(noise3(Z, Y + wy, X + wx, sz, 11 + o)) - .62)
        f = F[a:a + 10][k] + .85 * np.tanh(b * (.98 + .7 * np.exp(-s / 70)) / .85) - .04 - .12 * np.exp(-s / 70) - .50 * smooth(.0, .8, noise3(Z, Y, X, 64, 31)) * smooth(60, 260, s) - .9 * smooth(260, 500, s + 60 * noise3(Z, Y, X, 60, 32)); F[a:a + 10][k] = f; DN[a:a + 10][k] = dens(f + .05, s)
    F = F[::-1]; D = nd.gaussian_filter(DN, .5)[::-1]; ts, tu = np.zeros((2,) + D.shape, np.float32); L = SUN / SUN[2]; sh = (-L[1] * dz / h, L[0] * dz / h); ln = float(np.linalg.norm(L)) * dz; cur, up = (np.zeros((n, n), np.float32) for _ in range(2))
    for i in range(nz):                                                       # dall'alto in basso: strato per strato
        cur = nd.shift(cur + (D[i - 1] * ln if i else 0), (-sh[0], -sh[1]), order=1, mode='constant'); ts[i] = cur + D[i] * ln * .5; tu[i] = nd.gaussian_filter(up, 5); up = up + D[i] * dz
    for a in (ts, tu): nd.gaussian_filter(a, 1.1, output=a)
    gx, gy = np.meshgrid(x0 + g, y0 + g); Hg = samp(MAPS['H'], gx, gy) * 100; e = np.maximum(z0 + dz - Hg, 0); iz = (zz[-1] - np.maximum(Hg, z0 + dz)) / dz; k = nd.maximum_filter(F > -.5, (1, 3, 3)); top = np.where(k.any(0), k.argmax(0), nz)
    MAPS.update(pl_f=np.clip(F * 8000, -32000, 32000).astype(np.int16), pl_ts=np.clip(ts * 1500, 0, 32000).astype(np.int16), pl_tu=np.clip(tu * 1500, 0, 32000).astype(np.int16), pl_top=top.astype(np.int16),
                pl_sh=np.exp(-.7 * nd.map_coordinates(ts, [iz, (gy - e * L[1] - y0) / h - .5, (gx + e * L[0] - x0) / h - .5], order=1, mode='constant')).astype(np.float32))


def smoke(X, Y, gl):
    """marcia dei raggi attraverso il pennacchio con turbolenza fine calcolata al volo: trasparenza e luce diffusa"""
    n, nz = PN, PZ; x0, y0, w = PBOX; h = w / n; dz = 345. / nz; T = np.ones(X.shape, np.float32); S = np.zeros(X.shape + (3,), np.float32); top = nd.map_coordinates(nd.minimum_filter(MAPS['pl_top'], 3), [(Y - y0) / h - .5, (X - x0) / h - .5], order=0, mode='constant', cval=nz)
    i, j = np.nonzero(top < nz)
    if not len(i): return T, S
    x, y, t, gg = X[i, j], Y[i, j], np.ones(len(i), np.float32), gl[i, j]; rg = np.random.default_rng(int(abs(X[0, 0] * 977 + Y[0, 0] * 131)) + 1); hold = np.zeros(len(i), np.int16); z = 405 - top[i, j] * dz + dz - 1.2 * rg.random(len(i)).astype(np.float32); u0 = rg.random(len(i)).astype(np.float32); out = np.zeros((len(i), 3), np.float32); tt = np.ones(len(i), np.float32); ix = np.arange(len(i)); s = along(x, y); L = (SUN / np.linalg.norm(SUN)).astype(np.float32)
    V = lambda k, z, y, x, c: nd.map_coordinates(MAPS[k], [(405 - z) / dz - .5, (y - y0) / h - .5, (x - x0) / h - .5], order=1, mode='constant', cval=c, output=np.float32)
    det = [(q, a * lo(q), k) for k, (q, a) in enumerate(((5.2, .30), (2.5, .20), (1.25, .13), (.62, .08))) if lo(q) > 0]
    for it in range(700):
        f = V('pl_f', z, y, x, -16000) / 8000; new = (f > -.47) & (hold <= 0); hold = np.where(new, 5, np.where(f > -.6, np.maximum(hold, 2), hold) - 1); z = z + new * (1.5 - .75 * u0[ix]); st = np.where(hold > 0, .5 + .4 * smooth(60, 300, s), 1.5); k = np.nonzero((f > -.47) & ~new)[0]      # appena entra nel fumo torna indietro e procede a passi fitti
        if len(k):
            a, b, c, sk = z[k], y[k], x[k], s[k]; am = .85 + .8 * np.exp(-sk / 60) + .5 * smooth(120, 400, sk); fi = sum(q[1] * vn(a, b, c, q[0], q[2]) for q in det) if det else 0 * a; g = f[k] + .44 * np.tanh(am * fi / .44); D = dens(g, sk); q = np.nonzero(D > .0008)[0]
            if len(q):
                a, b, c, sk, D, g = a[q], b[q], c[q], sk[q], D[q], g[q]; k = k[q]; o = 2.6; f2 = V('pl_f', a + o * L[2], b - o * L[1], c + o * L[0], -16000) / 8000
                if det: f2 = f2 + .44 * np.tanh(am[q] * sum(r[1] * vn(a + o * L[2], b - o * L[1], c + o * L[0], r[0], r[2]) for r in det[:3]) / .44)
                tau = V('pl_ts', a, b, c, 0) / 1500 * .8 + 2.4 * np.maximum(f2, 0) * smooth(420, 60, sk) + 1.6 * np.maximum(f2, 0); tu = V('pl_tu', a, b, c, 0) / 1500; oc = np.clip(1 - 1.1 * np.maximum(f2, 0) , .25, 1)
                far = smooth(0, 260, sk)[:, None]; alb = np.array([.135, .112, .097], np.float32) * (1 - far) + np.array([.38, .342, .308], np.float32) * far; al = 1 - np.exp(-D * st[k])
                li = (1.02 * np.exp(-tau) + .15 * np.exp(-.25 * tau) + .05 * np.exp(-.05 * tau))[:, None] * np.array([1.75, 1.56, 1.33], np.float32) + ((.07 + .40 * np.exp(-.55 * tu)) * oc)[:, None] * np.array([.42, .50, .62], np.float32)
                out[ix[k]] += (t[k] * al)[:, None] * (alb * li + gg[k] * (np.exp(-(a - 70) / 38) * (.35 + 1.1 * np.maximum(f2, 0)))[:, None] * np.array([1.3, .9, .7], np.float32)); t[k] = t[k] * (1 - al)
        z = z - np.where(new, 0, st); keep = (t > .012) & (z > 62)
        if it % 4 == 3 or not keep.any():
            hold = hold[keep]; tt[ix[~keep]] = t[~keep] * (t[~keep] > .012); x, y, z, t, gg, ix, s = x[keep], y[keep], z[keep], t[keep], gg[keep], ix[keep], s[keep]
            if not len(ix): break
    T[i, j] = tt; S[i, j] = out; return T, S


# ------------------------------------------------------------------ calcolo pesante, con cache su disco legata al codice sorgente
def stage(name, keys, code, fn):
    """esegue fn e conserva i risultati su disco; il nome del file dipende dal codice che li produce"""
    f = os.path.join(zl.OUT, f'.w19_{name}_{hashlib.md5(code.encode()).hexdigest()[:10]}.npz')
    if os.path.exists(f):
        with np.load(f) as z: MAPS.update({k: z[k] for k in z.files})
        return
    for g in glob.glob(os.path.join(zl.OUT, f'.w19_{name}_*.npz')): os.remove(g)
    t = time.time(); fn(); print(f'[zl] {name} in {time.time() - t:.0f}s', flush=True); np.savez(f, **{k: MAPS[k] for k in keys})


def relief():
    rng = np.random.default_rng(7); X, Y, H, FL, r, th, lake, rim = terrain()
    P = lambda a, d, life, sp=0.: (500 + 100 * d * math.cos(a), 500 + 100 * d * math.sin(a), math.cos(a + sp), math.sin(a + sp), life)
    old = [P(2.05, 1.75, .9), P(5.75, 1.7, .8), P(.62, 1.7, 1.), P(2.75, 1.75, .8), P(4.3, 1.7, .6)]; To = flow(H, old, rng, 1500, 10, 330, 13, .007)[0]; H = H + To * .8
    hot = [P(1.22, 1.0, 1.0)] * 6 + [P(.10, 1.02, .62)] * 2 + [(372, 610, -.8, .6, .72)] * 3
    T, age, vx, vy, W = flow(H, hot, rng, 1700, 14, 430, 5.0, .007); k = smooth(.985, 1.01, r / lake); T, W = T * k, W * k; H = side_vent(X, Y, H) + T * .8
    gy, gx = np.gradient(H); MAPS.update(H=H, FL=FL, T=T, To=To, age=age, vx=vx, vy=vy, W=W, lake=lake.astype(np.float32), rim=rim.astype(np.float32), slope=np.hypot(gx, gy) * 100, curv=nd.gaussian_filter(H, 1.2) - nd.gaussian_filter(H, 5))
    MAPS['sun'] = shadow(H, SPAN / G); h = nd.zoom(H, .5, order=1); MAPS['ao'] = occlusion(h, SPAN / h.shape[0])


def glow():
    """bagliore della lava sul paesaggio, a tre raggi, e direzione da cui arriva"""
    RES[0] = SPAN / 2240; gx, gy = grid(2240); q = np.concatenate(list(POOL.map(lambda i: ramp(paint(gx[i:i + 80], gy[i:i + 80])[1]).reshape(20, 4, 560, 4, 3).mean((1, 3)), range(0, 2240, 80)))); bl = [np.stack([nd.gaussian_filter(q[..., k], s) for k in range(3)], -1) for s in (1.6, 6, 20)]; MAPS['glow'] = np.concatenate(bl, -1)
    v = np.gradient(np.log(bl[2].sum(-1) + bl[1].sum(-1) + 1e-3)); MAPS['gdir'] = np.stack([v[1], v[0]], -1) / (np.hypot(*v) + .02)[..., None]


def compute():
    if MAPS: return
    src = open(os.path.abspath(__file__)).read(); part = lambda a, b: src[src.index(a):src.index(b)]; base = part('S0, SPAN', 'def frac(')       # ogni stadio si rifà solo se cambia il codice da cui dipende
    c1 = base + part('BREACH = ', '# ------------------------------------------------------------------ pennacchio') + part('def relief(', 'def glow('); c2 = c1 + part('def noise3(', '# ------------------------------------------------------------------ calcolo pesante'); c3 = c1 + part('def frac(', 'BREACH = ') + part('def glow(', '# ---- ' + 'IMMAGINE')
    stage('rilievo', ('H', 'FL', 'T', 'To', 'age', 'vx', 'vy', 'W', 'lake', 'rim', 'slope', 'curv', 'sun', 'ao'), c1, relief); stage('fumo', PLK, c2, plume); stage('luce', ('glow', 'gdir'), c3, glow)


def ramp(h):
    """calore 0..1 → luce della lava (lineare)"""
    x = [0, .12, .3, .5, .7, .86, 1]; return np.stack([np.interp(h, x, c) for c in ([0, .035, .30, .95, 1.7, 2.4, 3.0], [0, .001, .016, .11, .40, .92, 1.6], [0, 0, .001, .004, .022, .075, .25])], -1).astype(np.float32)


def molten(x, y, q, seed):
    """lava scoperta: q = profondità dentro l'apertura (unità). Pelle scura a brandelli vicino ai bordi, strappi più chiari al centro"""
    a, b, c = fb(x, y, 3.4, seed, 5, .55, 1), fb(x, y, 1.7, seed + 9, 5, .6), noise(x, y, 6., seed + 20)
    t = .56 + .20 * smooth(0, 1.6, q) + .20 * a + .07 * c + .05 * b; sk = smooth(.02, .30, b + .55 * np.exp(-q / .5) - .42 + .25 * c)
    return np.clip(t * (1 - .62 * sk), .1, .97)


FOUNT = [(413., 473., 5.5), (561., 571., 5.), (533., 411., 4.2), (420., 541., 3.4)]      # punti dove il lago ribolle, vicino a riva
MOUTH = [(533., 591., 9.), (595., 510., 6.)]                                               # imbocchi delle due colate


def lava_lake(x, y, rr, ln):
    """lago di lava: zolle di crosta che si allontanano dalle spaccature. Ritorna colore, calore, rilievo (unità di scena), lucentezza"""
    wob = fb(x, y, 34, 181, 2); act = np.clip(.62 + .8 * wob + .45 * smooth(.6, .97, rr / ln), 0, 1.2) * smooth(.09, .38, rr + .06 * wob); fo, fm = (sum(np.exp(-((x - a) ** 2 + (y - b) ** 2) / (c * c)) for a, b, c in q) for q in (FOUNT, MOUTH)); fine = noise(x, y, 5, 185)
    (e, i1, h1, c1), (e2, i2, h2, _), (e3, i3, h3, _) = cracks(x, y, 25., 151, .30, 1.1), cracks(x, y, 9., 161, .32, .55), cracks(x, y, 3.0, 171, .34, .28); r1, r2, r3 = frac(i1 * 7.13 + 1), frac(i2 * 3.71 + 2), frac(i3 * 5.37 + 3)
    ow = smooth(.32, .92, h1); W = act * (.36 + 2.1 * ow ** 1.7 * (.75 + .5 * noise(x, y, 10, 186)) + .12 * fine) - .07 + 2.6 * np.clip(fo - .35 + .25 * fine, 0, 1) + 7 * np.clip(fm - .3 + .3 * fine, 0, 1); e = e + .10 * fb(x, y, .8, 187, 3, .6, 1)                     # larghezza della spaccatura: varia in modo continuo
    es = np.clip(ln - rr, 0, 1) * 100 + .55 * fb(x, y, 5, 188, 6, .62, 1) + .25; Ws = 1.7 * smooth(.0, .95, noise(x, y, 15, 191) + .55 * noise(x, y, 4, 192)) - .05; k = es - Ws < e - W; e, W = np.where(k, es, e), np.where(k, Ws, W)                 # anche la riva è una spaccatura
    aa = max(.035, .6 * RES[0]); q = W - e; op = smooth(-aa, aa, q); a2 = act * smooth(-.25, .45, noise(x, y, 21, 193)); W2 = a2 * (.50 * smooth(.45, 1, h2) + .05 * fine) - .07; e2 = e2 + .06 * fb(x, y, .7, 194, 3, .6, 1); q2 = np.where(e < 12, W2 - e2, -9.); op2 = smooth(-aa, aa, q2) * smooth(0, .5, -q)
    thin = np.exp(-np.maximum(-q, 0) / 1.3) * smooth(.05, .5, W); mo = molten(x, y, np.maximum(q, 0), 401)
    # --- superficie della crosta: striature nel verso in cui la zolla è stata tirata, pieghe in poche zone, bolle, grana
    th = r1 * 37.7; c, s = np.cos(th), np.sin(th); u, v = x - c1[..., 0], y - c1[..., 1]; u, v = c * u + s * v + 60 * r1 + 1.6 * noise(x, y, 11, 202), c * v - s * u + 90 * r1 + 1.6 * noise(x, y, 11, 203) + .5 * noise(x, y, 3.5, 200); sa = .25 + .75 * smooth(-.3, .6, noise(x, y, 14, 201))
    st = sum(a * lo(z) * noise(u * k, v, z, 204 + j) for j, (z, k, a) in enumerate(((2.6, .16, .45), (1.1, .14, .32), (.5, .16, .24), (.24, .22, .14))))
    fold = smooth(.15, .65, noise(x, y, 17, 211) + .3 * noise(x, y, 5, 212)); ro = fb(u * 1.0 + 2 * noise(x, y, 7, 213), v * .22 + 2 * noise(x, y, 7, 214), 1.9, 215, 3, .45, 1)
    g0, g1 = fb(x, y, 4.2, 221, 7, .58), fb(x, y, 1.5, 231, 5, .6, 2); bl = np.clip(noise(x, y, .9, 241) - .55, 0, 1) * 2.2 * lo(.9) - np.clip(noise(x, y, .42, 242) - .5, 0, 1) * 1.6 * lo(.42); gr = fb(x, y, .62, 246, 4, .66, 1); rough = smooth(-.3, .5, noise(x, y, 13, 243) + .5 * (r1 - .5))
    k3 = np.exp(-(e3 / .085) ** 2) * smooth(.35, .8, h3) * smooth(-.2, .4, noise(x, y, 12, 244)) * lo(.35); k2 = np.exp(-(np.maximum(e2 - np.maximum(W2, 0), 0) / .16) ** 1.5) * smooth(.12, .5, h2); suture = np.exp(-(np.abs(e) / .22) ** 1.5) * smooth(.05, -.05, W)
    lip = np.exp(-((np.maximum(-q, 0) - .45) / .45) ** 2) * (.35 + .65 * smooth(-.4, .5, noise(x, y, 2.4, 245)))
    z = .50 * smooth(0, .30, -q) + .30 * (r1 - .5) + .12 * (r2 - .5) * smooth(0, .3, e2) + .05 * (r3 - .5) * smooth(0, .12, e3) * lo(.5) + .24 * lip + .30 * np.exp(-((e - .7) / .5) ** 2) * smooth(.02, -.06, W) * r1 - .35 * suture - .26 * k2 - .13 * k3
    z = z + .042 * st * sa * (1 - .5 * fold) + .10 * fold * ro + (.11 + .13 * rough) * g0 + .06 * (rough + .3) * g1 + .022 * bl + .045 * (.4 + .6 * rough) * gr; hs, hl = rocks(x, y, 5.5, 251, .10, .42, .5 * smooth(.62, .95, rr / ln)); z = z + hs * .8
    # --- colore: ogni zolla ha il suo tono (giovane = nera e lucida, vecchia = grigia e opaca); al centro le zolle sono quasi nere
    dc = np.hypot(c1[..., 0] - 500, c1[..., 1] - 500) + 5 * (r1 - .5); dark = .05 + .95 * smooth(8, 62, .7 * dc + .3 * rr * 100 + 3 * noise(x, y, 8, 252)); tone = np.clip(.06 + .78 * r1 ** 1.6 + .20 * (r2 - .5) + .30 * st * sa + .42 * g0 + .16 * g1 + .34 * gr - .55 * thin, 0, 1)
    C = mix(rgb('#0a090b'), rgb('#3f3c3c'), tone); C = mix(C, rgb('#2f231d'), smooth(.1, .8, noise(x, y, 16, 253) + .4 * g0) * .45); C = C * (dark * (1 - .55 * np.maximum(suture, .8 * k2)) * (1 - .4 * k3))[..., None]
    red = thin * smooth(.35, -.5, g0 + .8 * st + .5 * g1) * .30 + .24 * np.exp(-np.maximum(-q, 0) / .22) * smooth(0, .3, W); heat = np.maximum.reduce([op * mo * (.72 + .28 * smooth(0, .55, q + .15)), op2 * (.36 + .30 * smooth(0, .35, q2) + .22 * mo - .10 + .10 * fine), k3 * h3 * a2 * (.12 + .6 * thin) * .6, red * act.clip(0, 1), .2 * np.exp(-np.maximum(-q2, 0) / .15) * smooth(0, .2, W2)])
    return C, np.clip(heat, 0, 1), z * (1 - op), (.25 + .75 * (1 - rough)) * dark * (1 - op)


def lo(size): return float(zl.smooth(1.5, 3.6, size / RES[0]))


def paint(X, Y):
    """alle coordinate date: colore, calore, rilievo fine (in unità Blender), lucentezza"""
    M = MAPS; s = lambda k: samp(M[k], X, Y); H, r = s('H'), np.hypot(X - 500, Y - 500) / 100; slope, curv, T, To = s('slope'), s('curv'), s('T'), s('To'); th = np.arctan2(Y - 500, X - 500); vd = np.hypot(X - VENT[0], Y - VENT[1])
    n1, n2, n3, n4 = fb(X, Y, 160, 61, 5), fb(X, Y, 40, 71, 5), fb(X, Y, 7, 81, 6, .55), fb(X, Y, 1.1, 87, 3)
    rim, lake = s('rim'), s('lake') - .013 * smooth(-.5, .6, fb(X, Y, 5, 189, 6, .62, 1)); ins = smooth(rim + .03, rim - .05, r); off = smooth(lake, lake + .012, r)
    # --- rilievo: roccia viva sulle creste e nel cratere, cenere liscia nelle conche, solchi di erosione che scendono, massi
    wx, wy = X + 3 * noise(X, Y, 12, 91), Y + 3 * noise(X, Y, 12, 92); rk, rf = fb(wx, wy, 11, 301, 8, .54, 1), fb(X, Y, 3.1, 321, 6, .58, 2); k = 128 * 9 / (2 * math.pi); m = 5 * noise(X, Y, 26, 331) + 1.6 * noise(X, Y, 7, 332)
    rill = noise(th * k + m, r * 14, 9, 333) + .55 * noise(th * k * 2 + 1.7 * m, r * 22, 9, 334) + .3 * lo(3) * noise(th * k * 4 + 2 * m, r * 40, 9, 335); bare = np.clip(smooth(.18, .75, slope + .25 * n3) + smooth(.0, .5, n2 + .3 * n1) * .6 + ins, 0, 1); ash = smooth(.45, .0, bare) * smooth(-.4, .3, n1 - .2 * n2 + .5)
    rough = np.maximum(ins, .22 + .78 * bare); D = rough * (.0125 * rk * (.45 + np.minimum(slope, 1.4)) + .0032 * rf) + .0024 * (1 - ins) * rill * (.35 + np.minimum(slope, 1.)) + .0014 * n4 * (.5 + rough)
    dn = smooth(-.15, .6, n2 + .5 * noise(X, Y, 15, 341)); h1, t1 = rocks(X, Y, 13, 342, .5, 3.0, .10 + .5 * dn * (1 - .5 * ins)); h2, t2 = rocks(X, Y, 4.6, 343, .25, 1.15, .10 + .55 * dn); h3, t3 = rocks(X, Y, 1.7, 344, .10, .42, .25 + .5 * dn); bo = np.maximum(np.maximum(h1, h2), h3); D = D + .01 * bo * .9
    # --- colore
    C = mix(rgb('#4d3c2e'), rgb('#32271f'), smooth(-.5, .5, n1 + .3 * n3)); C = mix(C, rgb('#5d5046'), smooth(.1, .8, n2 + n3 * .4) * .45); C = mix(C, rgb('#3a3431'), smooth(.15, .7, fb(X, Y, 95, 351, 4) + .25 * n3) * .6); C = mix(C, rgb('#523425'), smooth(.25, .8, fb(X, Y, 60, 361, 5)) * .25)      # tufo, lapilli scuri, scorie rosse
    fl = np.log1p(s('FL') * 300); C = mix(C, rgb('#6a5847'), smooth(.8, 4., fl + .8 * n3) * smooth(.006, -.012, curv) * .45); C = mix(C, rgb('#6b6057'), ash * .35)                       # sedimento chiaro e cenere nei solchi
    C = mix(C, rgb('#231b15'), smooth(.004, .02, curv) * .5); C = mix(C, rgb('#302620'), smooth(.42, .8, slope + .1 * n3) * .55)                      # creste e scarpate
    fa = np.exp(-np.clip(r - 1.55, 0, 9) / .7) * smooth(-.7, .3, n1 + .5 * n2); C = mix(C, rgb('#2b2725'), fa * .8)                                  # cenere fresca
    red = smooth(.0, .7, fb(X, Y, 70, 91, 6) + .5 * np.exp(-((r - 1.72) / .25) ** 2)) * smooth(2.5, 1.6, r); C = mix(C, rgb('#552b1d'), red * .6)
    sul = smooth(.34, .85, fb(X, Y, 38, 101, 7, .55) * .95 + .32 * np.exp(-((r - 1.64) / .13) ** 2)) * smooth(2.0, 1.7, r) * smooth(1.15, 1.4, r); C = mix(C, rgb('#8a7c58'), sul * .42)
    Hz = H + D * 1.6; b = np.sin(Hz * 62 + 1.6 * n2) * .5 + .5; b2 = np.sin(Hz * 21 + 2 * n1) * .5 + .5   # pareti stratificate
    W = mix(mix(rgb('#352c29'), rgb('#66503f'), b * smooth(-.2, .7, n2) * .7), rgb('#59331f'), b2 * .45); W = mix(W, rgb('#201c1c'), smooth(-.1, .6, n2 + .4 * n3) * .65); C = mix(C, W, ins)
    be = ins * smooth(.20, .02, r - lake + .05 * n2 + .04 * n3); C = mix(C, rgb('#1b1818'), be * .85)                                                 # banco di lava nera lungo la riva
    C = C * (1 + .30 * n3 + .10 * n2 + .20 * n4 + .30 * rough * rk + .16 * rf)[..., None]; k = smooth(0, .12, bo); C = mix(C, mix(rgb('#2a2320'), rgb('#6a5a4d'), np.where(h1 >= bo, t1, np.where(h2 >= bo, t2, t3)) ** 1.5), k * .75)
    C = C * np.array([.76, .70, .66], np.float32)
    o = smooth(.0010, .0042, To + .0016 * n3); C = mix(C, mix(rgb('#141110'), rgb('#2b2522'), smooth(-.4, .6, n2 + n3 * .6 + .4 * rf)), o * .9); D = D + o * (.010 * fb(X, Y, 4.5, 111, 6, .56, 1) + .003 * rf); gls = o * .12; D = D * off
    sp = smooth(34, 12, vd + 8 * n3) * off; C = mix(C, rgb('#241e1c'), sp * .85); D = D + sp * .007 * fb(X, Y, 3.2, 371, 6, .58, 2); heat = np.zeros_like(X)                              # scorie nere attorno alla bocca laterale
    # --- colate attive
    lv = smooth(.0014, .0028, T + .0011 * n3 + .0005 * rf); u, q, w = cone(X, Y); lv = lv * smooth(.42, .22, w + .08 * n3 - .02 * rf) * (1 - smooth(-4, -9, u) * smooth(34, 26, q)); q = lv > .01
    if q.any():
        x, y = X[q], Y[q]; u = np.zeros_like(x); u2 = np.zeros_like(x); f3, f1 = lo(1.6), lo(.7)
        for sg in (1, -1):                                                           # LIC: pelle e zattere di crosta stirate lungo la corrente
            px, py = x + .6 * noise(x, y, 3, 125), y + .6 * noise(x, y, 3, 126)
            for i in range(11):
                w = 1 - i / 11; u += noise(px, py, 4.6, 121) + .7 * noise(px, py, 2.2, 122); u2 += w * (noise(px, py, 1.5, 123) * f3 + .8 * noise(px, py, .7, 124) * f1); a, c = samp(M['vx'], px, py), samp(M['vy'], px, py); px += sg * a * .9; py += sg * c * .9
        u /= 9; u2 /= 4; ag, den = samp(M['age'], x, y), samp(M['W'], x, y); cool = np.exp(-ag / 190); (e, i1, h, _), (e2, i2, h2, _) = cracks(x, y, 7., 131, .34, .5), cracks(x, y, 2.6, 141, .34, .25); g, g2 = fb(x, y, 2.6, 127, 6, .58, 2), fb(x, y, 1.2, 128, 4, .6)
        aa = max(.03, .05 * RES[0] / .1); f = den * (.60 + .52 * cool) + .24 * u + .16 * u2 + .07 * g2 - .86; ch = smooth(-aa, aa, f); wd = .55 * smooth(.35, .95, h) * smooth(.08, .6, cool) * smooth(.2, .7, den + .2 * u); e, e2 = e + .1 * g2, e2 + .08 * g2; ck = smooth(-.08, .08, wd - e) * (.36 + .32 * cool + .1 * u2); ck = np.maximum(ck, .8 * np.exp(-(np.abs(e2) / .10) ** 1.5) * h2 ** 2 * smooth(.25, .75, cool) * .55)
        hot = np.clip(.31 + .22 * cool + .45 * np.minimum(np.maximum(f, 0), .3) + .26 * u2 + .08 * u + .24 * fb(x, y, 1.5, 130, 6, .6, 1), .14, .90); raft = smooth(.10, .34, fb(x, y, 2.4, 129, 5, .55) - .30 * u2 + .40 * np.exp(-np.maximum(f, 0) / .07) - .17); hot = hot * (1 - .72 * raft); near = np.exp(-np.maximum(-f, 0) / .05) * (1 - ch) * .26 * cool
        heat[q] = np.clip(np.maximum.reduce([ch * hot, ck * (1 - ch), near * smooth(.4, -.4, g)]), 0, 1) * lv[q]; C[q] = mix(C[q], mix(rgb('#0d0b0b'), rgb('#2c2725'), smooth(-.8, .9, u + .8 * g + .4 * (frac(i2 * 3.3) - .5))), lv[q])
        D[q] = D[q] * (1 - .8 * lv[q]) + lv[q] * (1 - ch) * (.0065 + .006 * u + .0075 * g + .004 * (frac(i2 * 7.7) - .5) - .005 * np.exp(-(np.abs(e2) / .16) ** 1.5) * h2 - .006 * smooth(.1, -.1, e - wd)) + lv[q] * ch * .004 * raft; gls[q] = np.maximum(gls[q], .20 * lv[q] * (1 - ch))
    # --- bocca laterale: pozza che ribolle
    q = vd < 16
    if q.any(): p = 5.6 - vd[q] + 1.1 * noise(X[q], Y[q], 4, 381) + .5 * noise(X[q], Y[q], 1.4, 382); k = smooth(-.12, .12, p); heat[q] = np.maximum(heat[q], np.maximum(k * molten(X[q], Y[q], np.maximum(p, 0), 391), .22 * np.exp(-np.maximum(-p, 0) / .6))); D[q] *= 1 - k
    # --- lago
    q = r < lake + .004
    if q.any(): c, h, z, g = lava_lake(X[q], Y[q], r[q], lake[q]); k = 1 - off[q]; C[q] = mix(C[q], c, k); heat[q] = np.maximum(heat[q], h * k); D[q] = D[q] + .01 * z * k; gls[q] = gls[q] * (1 - k) + g * k
    k = np.hypot(X[:1] - X[:1].mean(), 0).max() + 3, np.abs(Y[:, :1] - Y[:, :1].mean()).max() + 3                            # brandelli di lava lanciati dalle bocche: ancora accesi o già neri
    for x, y, z, a, t in SPAT[(np.abs(SPAT[:, 0] - X[0].mean()) < k[0]) & (np.abs(SPAT[:, 1] - Y[:, 0].mean()) < k[1])]:
        i = np.abs(Y[:, 0] - y) < 2.6 * z + RES[0]; j = np.abs(X[0] - x) < 2.6 * z + RES[0]
        if not (i.any() and j.any()): continue
        k = np.ix_(i, j); u, v = X[k] - x, Y[k] - y; c, s_ = math.cos(a), math.sin(a); d = np.hypot((c * u + s_ * v) / 1.7, c * v - s_ * u) / z * (1 + .32 * noise(X[k], Y[k], z * 1.6, 395)); f = max(.12, RES[0] * .5 / z); d = smooth(1 + f, 1 - f, d); heat[k] = heat[k] * (1 - d) + d * t * min(1, z / RES[0]) * (.85 + .3 * noise(X[k], Y[k], z * .8, 396)); D[k] += d * z * .006; C[k] *= (1 - .7 * d)[..., None]
    return np.clip(C, 0, 1), np.clip(heat, 0, 1), D, gls


def _spat():
    rg = np.random.default_rng(5); q = []
    for cx, cy, R, n in [(a, b, c, 150) for a, b, c in FOUNT] + [(VENT[0], VENT[1], 6., 170)]:
        a = rg.uniform(0, 2 * np.pi, n); d = R * (.5 + rg.exponential(.75, n)); q.append(np.c_[cx + d * np.cos(a), cy + d * np.sin(a), .10 + .5 * rg.random(n) ** 3, a + rg.normal(0, .3, n), np.where(rg.random(n) < .5 * np.exp(-d / (3 * R)) + .1, rg.uniform(.35, .85, n), rg.uniform(0, .22, n))])
    return np.concatenate(q)


SPAT = _spat()
# ---- IMMAGINE ------------------------------------------------------


def micro(Z, d):
    """ombra portata del rilievo fine, marciata verso il sole dentro il tassello (d = passo in unità Blender)"""
    L = SUN / np.hypot(*SUN[:2]); m = MARG[0]; h, w = Z.shape; q = np.pad(Z, m, mode='edge'); s = np.full_like(Z, 9.); seen = set()
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 29, 35, 42, 50, 60, 72, 86):
        i, j = round(-k * L[1]), round(k * L[0]); l = math.hypot(i, j) * d
        if k > m or (i, j) in seen: continue
        seen.add((i, j)); s = np.minimum(s, (Z + l * L[2] - q[m + i:m + i + h, m + j:m + j + w] + .15 * d) / (l * .09 + .35 * d))
    return smooth(-.5, 1, s)


def shade(X, Y):
    """radianza lineare alle coordinate date (griglia regolare)"""
    M = MAPS; s = lambda k: samp(M[k], X, Y); v = lambda A, o=1: np.stack([samp(A[..., k], X, Y, o) for k in range(A.shape[-1])], -1); d = float(X[0, 1] - X[0, 0]) / 100; gf = lambda A, q: nd.gaussian_filter(A, q, mode='nearest', truncate=3)
    C, heat, D, gls = paint(X, Y); Z = samp(M['H'], X, Y, 3) + D; gy, gx = np.gradient(Z, d); N = np.stack([-gx, gy, np.ones_like(gx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); L = SUN / np.linalg.norm(SUN)
    bx, by, bw = PBOX; pl = np.clip(nd.map_coordinates(M['pl_sh'], [(Y - by) / bw * PN - .5, (X - bx) / bw * PN - .5], order=3, mode='constant', cval=1.), 0, 1)[..., None]
    sun = (s('sun') * micro(Z, d))[..., None] * pl; ao = s('ao')[..., None] ** 1.3; cav = 0
    for q in (.12, .45, 1.4):                                                        # cavità a tre scale: buio nelle fessure, chiaro sugli spigoli
        k = q / (100 * d)
        if .7 < k < MARG[0] / 2.2: cav = cav + np.clip((gf(Z, k) - Z) / (q * .01), -.5, 1.2)
    ao = ao * np.exp(-.75 * np.asarray(cav)[..., None] if np.ndim(cav) else 1.); sky = .55 + .3 * N[..., 2:] + .35 * (N * np.array([-.45, .5, .74])).sum(-1, keepdims=True)
    dif = np.clip((N * L).sum(-1), 0, 1)[..., None] * sun; hv = L + [0, 0, 1]; hv = hv / np.linalg.norm(hv); nh = np.clip((N * hv).sum(-1), 0, 1)[..., None]; spec = (nh ** 30 * .30 + nh ** 8 * .12) * gls[..., None] * sun
    lava = ramp(heat); gl = v(M['glow']); gd = v(M['gdir']); face = np.clip(.45 + .9 * (N[..., 0] * gd[..., 0] - N[..., 1] * gd[..., 1]), .1, 2)[..., None]; irr = (.15 * gl[..., 0:3] + .6 * gl[..., 3:6] + 2.1 * gl[..., 6:9]) * face; vel = 0
    for q, a in ((.35, 2.2), (1.1, 1.6)):                                            # luce radente delle spaccature vicine sugli spigoli della crosta
        k = q / (100 * d)
        if .7 < k < MARG[0] / 2.2:
            g = np.stack([gf(lava[..., c], k) for c in range(3)], -1); ly, lx = np.gradient(np.log(g[..., 0] + .004)); n = np.hypot(lx, ly) + 1e-3; irr = irr + a * g * np.clip(.25 + 1.3 * (N[..., 0] * lx - N[..., 1] * ly) / n, 0, 1.6)[..., None]; vel = vel + .09 * g
    l = C * (dif * np.array([3.7, 3.25, 2.70]) + ao * sky * np.array([.42, .50, .64]) + ao ** .5 * irr * np.array([1.6, 1.3, 1.3])) + spec * np.array([1, .95, .9]) + gls[..., None] * .020 * np.array([.8, .9, 1.05]) * ao * np.clip(2.2 - 1.6 * N[..., 2:], 0, 1.5)
    k = np.clip(1.3 * lava.max(-1, keepdims=True), 0, 1); l = l * (1 - k) + lava + (1 - .85 * k) * (vel + .05 * gl[..., 0:3] + .06 * gl[..., 3:6] + .065 * gl[..., 6:9] * np.array([1, .8, .7])); r = np.hypot(X - 500, Y - 500) / 100
    # veli di gas: sottili sul lago, più fitti sopra la bocca laterale, trascinati dal vento verso l'alto a destra
    u, w = X * .8 - Y * .6, X * .6 + Y * .8; f = fb(u * .45 + 7 * noise(X, Y, 45, 421), w + 7 * noise(X, Y, 45, 422), 34, 423, 6, .56); a = .10 * smooth(-.1, .75, f) * smooth(1.7, 1.1, r) * smooth(.4, 1., r); p, q = (X - VENT[0]) * .8 - (Y - VENT[1]) * .6, (X - VENT[0]) * .6 + (Y - VENT[1]) * .8; k = 5 + .28 * np.maximum(p, 0)
    a = np.clip(a + .5 * np.exp(-((q + 4 * f) / k) ** 2) * smooth(-7, 12, p) * smooth(70, 8, p) * smooth(-.55, .55, f + .15), 0, .8)[..., None]; l = l * (1 - a) + a * (np.array([.34, .33, .33]) * (.35 + .65 * s('sun')[..., None]) + .22 * gl[..., 3:6] + .3 * gl[..., 6:9])
    T, S = smoke(.5 * (X[::2, ::2] + X[1::2, 1::2]), .5 * (Y[::2, ::2] + Y[1::2, 1::2]), gl[::2, ::2, 6:9]); f = lambda q: q.repeat(2, 0).repeat(2, 1); return l * f(T)[..., None] + f(S)      # il fumo è liscio: un raggio ogni 2×2 campioni


def image(x, y, w, px):
    compute(); ss = 2; n = px * ss; b = 640; d = w / n; RES[0] = d; m = MARG[0] = 2 * int(np.clip(math.ceil(1.7 / d), 4, 45)); out = np.zeros((px, px, 3), np.float32)

    def tile(ij):
        i, j = ij; i1, j1 = min(i + b, n), min(j + b, n); X, Y = np.meshgrid((x - w / 2 + (np.arange(j - m, j1 + m) + .5) * d).astype(np.float32), (y - w / 2 + (np.arange(i - m, i1 + m) + .5) * d).astype(np.float32))
        q = shade(X, Y)[m:-m, m:-m]; q = 1 - np.exp(-1.25 * np.maximum(q, 0)); h, k = q.shape[:2]; out[i // ss:i1 // ss, j // ss:j1 // ss] = q.reshape(h // ss, ss, k // ss, ss, 3).mean((1, 3))
    list(POOL.map(tile, [(i, j) for i in range(0, n, b) for j in range(0, n, b)]))
    a = np.clip(out, 0, 1) ** (1 / 2.2); return a + .10 * (a - .45) * (1 - (2 * a - 1) ** 2)              # lieve contrasto a S


if __name__ == '__main__':
    zl.main(19, image=image, details=[(500, 500, 240)])
