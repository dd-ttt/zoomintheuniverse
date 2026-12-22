"""19 — Vulcano in eruzione visto a picco. Solo numpy: campo di altezze eroso (stream power), colate a particelle,
lago di lava con zolle di crosta, ombre e occlusione marciate sul rilievo, pennacchio volumetrico, illuminazione della lava."""
import math, os, time, hashlib, glob
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import zl

S0, SPAN, G = -60.0, 1120.0, 1120          # dominio in unità di scena e celle della griglia (1 unità per cella)
SUN = np.array([-1.0, 0.95, 0.92])         # luce radente dall'alto a sinistra (x a destra, y in alto, z verso la camera)
MAPS, TREES = {}, {}
PN = 440                                   # lato della griglia del pennacchio


# ------------------------------------------------------------------ rumore
def lattice(seed, n=64):
    return nd.spline_filter(np.random.default_rng(seed).uniform(-1, 1, (n, n)).astype(np.float32), 3, mode='grid-wrap')


def noise(X, Y, size, seed):
    """rumore liscio -1..1; size = dimensione delle macchie in unità di scena"""
    return nd.map_coordinates(lattice(seed), [Y / size, X / size], order=3, mode='grid-wrap', prefilter=False).astype(np.float32) * 1.4


def fbm(X, Y, size, seed, octv=5, gain=.5, ridged=False):
    s = 0; a = 1; t = 0
    for i in range(octv):
        n = noise(X + 13.7 * i, Y - 7.3 * i, size / 2 ** i, seed + i)
        s = s + a * ((1 - 2 * np.abs(n)) if ridged else n); t += a; a *= gain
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


def cracks(X, Y, size, seed, warp=.35):
    """rete di fratture: (distanza dal bordo cella in unità, id cella, casuale per bordo)"""
    x0, y0 = X, Y
    X = X + noise(x0, y0, size * .9, seed + 1) * size * warp + noise(x0, y0, size * .22, seed + 2) * size * warp * .2
    Y = Y + noise(x0, y0, size * .9, seed + 3) * size * warp + noise(x0, y0, size * .22, seed + 4) * size * warp * .2
    if (size, seed) not in TREES:                                    # un punto casuale per casella: uguale per ogni tassello
        n = int((SPAN + 80) / size); g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2); p = (g + np.random.default_rng(seed).uniform(0, 1, g.shape)) * size + S0 - 40; TREES[size, seed] = p, cKDTree(p)
    p, tree = TREES[size, seed]
    d, i = tree.query(np.c_[X.ravel(), Y.ravel()], k=2, workers=2); a, b = p[i[:, 0]], p[i[:, 1]]
    e = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.hypot(*(a - b).T) + 1e-9)
    h = np.sin((i[:, 0] + i[:, 1]) * 12.9898 + (i[:, 0] * i[:, 1] % 9973) * 78.233) * 43758.5453
    return e.reshape(X.shape).astype(np.float32), i[:, 0].reshape(X.shape), (h - np.floor(h)).reshape(X.shape).astype(np.float32)


def rgb(h):
    return np.array(zl.lin(h)[:3], np.float32)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


# ------------------------------------------------------------------ terreno
BREACH = [(1.22, .13), (.10, .07)]      # angolo (y in giù), semilarghezza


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


def plume():
    """densità 3D, ombra propria verso il sole, scattering singolo + multiplo approssimato, ombra a terra"""
    n, nz = PN, 128; x0, y0, w = 392., -84., 720.; z0, dz = 60., 2.7; h = w / n; g = (np.arange(n) + .5) * h; rng = np.random.default_rng(77); F = np.full((nz, n, n), -9., np.float32); DN = np.zeros((nz, n, n), np.float32); zz = z0 + (np.arange(nz) + .5) * dz
    ax = lambda s: (572 + .84 * s + .00030 * s * s, 446 - .60 * s - .00015 * s * s, 100 + .50 * s - .0003 * s * s, 13 + .20 * s)
    for i in range(190):                                                      # sbuffi sferici lungo l'asse
        s = 520 * rng.random() ** .85; x, y, z, R = ax(s); d = rng.normal(size=3) * R * .55; x, y, z = x + d[0], y + d[1], z + d[2] * .8; R *= rng.uniform(.28, .8); k = [np.clip(int((c - o) / q), 0, m) for c, o, q, m in ((x - R * 1.7, x0, h, n), (x + R * 1.7, x0, h, n), (y - R * 1.7, y0, h, n), (y + R * 1.7, y0, h, n), (z - R * 1.7, z0, dz, nz), (z + R * 1.7, z0, dz, nz))]
        q = np.s_[k[4]:k[5], k[2]:k[3], k[0]:k[1]]; Z, Y, X = np.meshgrid(zz[q[0]] - z, y0 + g[q[1]] - y, x0 + g[q[2]] - x, indexing='ij', sparse=True); f = ((1 - np.sqrt(Z * Z + Y * Y + X * X) / R) * min(1, .45 + R / 60)).astype(np.float32); F[q] = np.maximum(F[q], f)
    k = np.nonzero(F > -.6); Z, Y, X = zz[k[0]].astype(np.float32), (y0 + g[k[1]]).astype(np.float32), (x0 + g[k[2]]).astype(np.float32); s = np.clip((X - 572) * .80 - (Y - 446) * .60, 0, 700); b = 0; wx, wy = 10 * noise3(Z, Y, X, 44, 5), 10 * noise3(Z, Y, X, 44, 6)
    for o, (sz, a) in enumerate(((42, .78), (20, .60), (9.5, .44), (4.6, .30))): b = b + a * (2.1 * np.abs(noise3(Z, Y + wy, X + wx, sz, 11 + o)) - .62)
    f = F[k] + b * (.98 + .7 * np.exp(-s / 70)) - .04 - .12 * np.exp(-s / 70); DN[k] = smooth(0, .25 + .5 * np.exp(-s / 45), f) * (.17 * np.exp(-s / 190) * smooth(-10, 90, s) + .027) * smooth(500, 260, s + 60 * noise3(Z, Y, X, 60, 32)) * (.35 + .65 * smooth(-.5, .5, noise3(Z, Y, X, 64, 31)))
    del F; D = nd.gaussian_filter(DN, (1.7, .5, .5))[::-1]; ts = np.zeros(D.shape, np.float16); L = SUN / SUN[2]; sh = (-L[1] * dz / h, L[0] * dz / h); ln = float(np.linalg.norm(L)) * dz; cur, up, ss, sk, sg = (np.zeros((n, n), np.float32) for _ in range(5))
    for i in range(nz):                                                       # dall'alto in basso: strato per strato
        cur = nd.shift(cur + (D[i - 1] * ln if i else 0), (-sh[0], -sh[1]), order=1, mode='constant'); t = cur + D[i] * ln * .5; ts[i] = t; a = np.exp(-up) * (1 - np.exp(-D[i] * dz)); up = up + D[i] * dz
        ss += a * (1.2 * np.exp(-t) + .24 * np.exp(-t * .22) + .05 * np.exp(-t * .05)); sk += a * (.06 + .55 * np.exp(-nd.gaussian_filter(up, 8) * .8)); sg += a * math.exp(-(zz[nz - 1 - i] - 60) / 45)
    gx, gy = np.meshgrid(x0 + g, y0 + g); Hg = samp(MAPS['H'], gx, gy) * 100; e = np.maximum(z0 + dz - Hg, 0); iz = (zz[-1] - np.maximum(Hg, z0 + dz)) / dz
    ss, sk = nd.gaussian_filter(ss, .8), nd.gaussian_filter(sk, .8); MAPS.update(pl_s=ss, pl_k=sk, pl_t=np.exp(-up), pl_g=sg, pl_box=np.array([x0, y0, w]),
                pl_sh=np.exp(-.8 * nd.map_coordinates(ts.astype(np.float32), [iz, (gy - e * L[1] - y0) / h - .5, (gx + e * L[0] - x0) / h - .5], order=1, mode='constant')))


# ------------------------------------------------------------------ calcolo pesante, con cache su disco legata al codice sorgente
KEEP = ('H', 'FL', 'T', 'To', 'age', 'vx', 'vy', 'W', 'lake', 'rim', 'slope', 'curv', 'sun', 'ao', 'glow', 'gdir', 'pl_s', 'pl_k', 'pl_t', 'pl_g', 'pl_sh', 'pl_box')


def compute():
    if MAPS: return
    f = os.path.join(zl.OUT, f'.w19_{hashlib.md5(open(__file__).read().split("# ---- IMMAGINE")[0].encode()).hexdigest()[:10]}.npz')
    if os.path.exists(f):
        with np.load(f) as z: MAPS.update({k: z[k] for k in z.files})
        return
    for g in glob.glob(os.path.join(zl.OUT, '.w19_*.npz')): os.remove(g)
    t0 = time.time(); rng = np.random.default_rng(7); X, Y, H, FL, r, th, lake, rim = terrain()
    P = lambda a, d, life, sp=0.: (500 + 100 * d * math.cos(a), 500 + 100 * d * math.sin(a), math.cos(a + sp), math.sin(a + sp), life)
    old = [P(2.05, 1.75, .9), P(5.75, 1.7, .8), P(.62, 1.7, 1.), P(2.75, 1.75, .8), P(4.3, 1.7, .6)]; To = flow(H, old, rng, 1500, 10, 330, 13, .007)[0]; H = H + To * .8
    hot = [P(1.22, 1.0, 1.0)] * 6 + [P(.10, 1.02, .62)] * 2 + [(372, 610, -.8, .6, .72)] * 3
    T, age, vx, vy, W = flow(H, hot, rng, 1700, 14, 430, 5.0, .007); k = smooth(1.0, 1.05, r / lake); T, W = T * k, W * k; H = H + T * .8
    gy, gx = np.gradient(H); MAPS.update(H=H, FL=FL, T=T, To=To, age=age, vx=vx, vy=vy, W=W, lake=lake.astype(np.float32), rim=rim.astype(np.float32), slope=np.hypot(gx, gy) * 100, curv=nd.gaussian_filter(H, 1.2) - nd.gaussian_filter(H, 5))
    MAPS['sun'] = shadow(H, SPAN / G); h = nd.zoom(H, .5, order=1); MAPS['ao'] = occlusion(h, SPAN / h.shape[0])
    gx, gy = grid(560); q = np.concatenate([ramp(paint(gx[i:i + 140], gy[i:i + 140])[1]) for i in range(0, 560, 140)]); bl = [np.stack([nd.gaussian_filter(q[..., k], s) for k in range(3)], -1) for s in (1.6, 6, 20)]; MAPS['glow'] = np.concatenate(bl, -1)      # bagliore a tre raggi
    v = np.gradient(np.log(bl[2].sum(-1) + bl[1].sum(-1) + 1e-3)); MAPS['gdir'] = np.stack([v[1], v[0]], -1) / (np.hypot(*v) + .02)[..., None]
    plume(); print(f'[zl] calcolo in {time.time() - t0:.0f}s'); np.savez(f, **{k: MAPS[k].astype(np.float32) for k in KEEP})


def ramp(h):
    """calore 0..1 → luce della lava (lineare)"""
    x = [0, .12, .3, .5, .7, .86, 1]; return np.stack([np.interp(h, x, c) for c in ([0, .035, .30, .95, 1.7, 2.4, 3.0], [0, .001, .018, .13, .48, 1.05, 1.9], [0, 0, .001, .006, .035, .12, .42])], -1).astype(np.float32)


def paint(X, Y):
    """alle coordinate date: colore, calore, rilievo fine (in unità Blender), lucentezza"""
    M = MAPS; s = lambda k: samp(M[k], X, Y); H, r = s('H'), np.hypot(X - 500, Y - 500) / 100; slope, curv, T, To = s('slope'), s('curv'), s('T'), s('To')
    n1, n2, n3, n4 = fbm(X, Y, 160, 61, 5), fbm(X, Y, 40, 71, 4), fbm(X, Y, 7, 81, 4), noise(X, Y, 1.1, 87)
    C = mix(rgb('#49382b'), rgb('#30251d'), smooth(-.5, .5, n1 + .3 * n3)); C = mix(C, rgb('#54463a'), smooth(.15, .8, n2 + n3 * .4) * .3)
    fl = np.log1p(s('FL') * 300); C = mix(C, rgb('#5c4c3d'), smooth(.8, 4., fl + .8 * n3) * smooth(.006, -.012, curv) * .4)                                 # sedimento chiaro nei solchi
    C = mix(C, rgb('#231b15'), smooth(.004, .02, curv) * .5); C = mix(C, rgb('#302620'), smooth(.42, .8, slope + .1 * n3) * .55)                      # creste e scarpate
    ash = np.exp(-np.clip(r - 1.55, 0, 9) / .7) * smooth(-.7, .3, n1 + .5 * n2); C = mix(C, rgb('#2b2725'), ash * .8)                                  # cenere fresca
    red = smooth(.0, .7, fbm(X, Y, 70, 91, 5) + .5 * np.exp(-((r - 1.72) / .25) ** 2)) * smooth(2.5, 1.6, r); C = mix(C, rgb('#582a1b'), red * .62)
    sul = smooth(.30, .8, fbm(X, Y, 38, 101, 5) * .9 + .32 * np.exp(-((r - 1.64) / .13) ** 2)) * smooth(2.0, 1.7, r) * smooth(1.15, 1.4, r); C = mix(C, rgb('#8f7d4c'), sul * .5)
    rim, lake = s('rim'), s('lake'); ins = smooth(rim + .03, rim - .05, r); b = np.sin(H * 62 + 1.6 * n2 + .5 * n3) * .5 + .5; b2 = np.sin(H * 21 + 2 * n1) * .5 + .5   # pareti stratificate
    W = mix(mix(rgb('#3d312c'), rgb('#6d5344'), b * smooth(-.2, .7, n2) * .7), rgb('#63351f'), b2 * .5); W = mix(W, rgb('#242020'), smooth(-.1, .6, n2 + .4 * n3) * .6); C = mix(C, W, ins)
    C = C * (1 + .26 * n3 + .10 * n2 + .12 * n4)[..., None]; o = smooth(.0012, .004, To + .001 * n3); C = mix(C, mix(rgb('#191615'), rgb('#312b28'), smooth(-.4, .6, n2 + n3 * .6)), o * .92)
    rk = fbm(X, Y, 9, 301, 4, ridged=True); off = smooth(lake + .01, lake + .12, r); sp = smooth(.42, .75, noise(X, Y, 5.5, 305) + .35 * n4) * smooth(-.2, .5, n2)              # roccia e massi
    D = off * (1 + 1.1 * ins) * (.0085 * rk * (.5 + slope) + .0045 * fbm(X, Y, 2.6, 311, 2) + .007 * sp) + o * .006 * fbm(X, Y, 4, 111, 3, ridged=True); gls = o * .3; heat = np.zeros_like(X)
    # --- colate attive
    lv = smooth(.0014, .0032, T + .0007 * n3); q = lv > .01
    if q.any():
        x, y = X[q], Y[q]; u = np.zeros_like(x)
        for sg in (1, -1):                                                           # LIC: zattere di crosta stirate lungo la corrente
            px, py = x.copy(), y.copy()
            for i in range(11): u += noise(px, py, 5.0, 121) + .8 * noise(px, py, 2.2, 122); a, c = samp(M['vx'], px, py), samp(M['vy'], px, py); px += sg * a * 1.2; py += sg * c * 1.2
        u /= 10; ag, den = samp(M['age'], x, y), samp(M['W'], x, y); cool = np.exp(-ag / 190); (e, _, h), (e2, _, h2) = cracks(x, y, 8.5, 131, .4), cracks(x, y, 3.4, 141, .4)
        ch = smooth(.70, 1.02, den * (.62 + .50 * cool) + .20 * u); ck = np.maximum(np.exp(-(e / (.25 + .8 * h * h)) ** 1.4) * (.3 + .7 * h), .6 * np.exp(-(e2 / .3) ** 1.4) * h2 ** 2 * smooth(.25, .7, cool))
        heat[q] = np.clip(np.maximum(ch * (.50 + .52 * cool) * (.82 + .3 * u), ck * (.12 + .86 * cool) * smooth(.2, .7, den + .2 * u)), 0, 1) * lv[q]; C[q] = mix(C[q], mix(rgb('#100e0e'), rgb('#2e2826'), smooth(-.8, .8, u)), lv[q])
        D[q] += lv[q] * (.007 * u - .006 * ck - .005 * ch); gls[q] = np.maximum(gls[q], .35 * lv[q])
    # --- lago: zolle di crosta con fratture vive
    lk = smooth(lake + .012, lake - .012, r); q = lk > .003
    if q.any():
        x, y = X[q], Y[q]; rr, ln = r[q], lake[q]; (big, idb, hb), (m, _, hm), (f, _, hf) = cracks(x, y, 27., 151, .26), cracks(x, y, 9.5, 161, .35), cracks(x, y, 3.2, 171, .4)
        wob = fbm(x, y, 30, 181, 3); act = np.clip(.55 + .9 * wob + .55 * smooth(.55, .97, rr / ln), 0, 1.25) * (.06 + .94 * smooth(.16, .60, rr + .06 * wob)); wd = (.35 + 2.4 * hb ** 2.2) * act; c1 = np.exp(-(big / (wd + .12)) ** 1.35) * np.clip(.35 + .9 * hb, 0, 1)
        c2 = np.exp(-(m / (.16 + .55 * hm ** 3 * act)) ** 1.3) * hm * act * .75; c3 = np.exp(-(f / .16) ** 1.3) * hf ** 2 * act * .42; shore = np.exp(-np.clip(ln - rr, 0, 1) / .014) * np.clip(.35 + 1.2 * noise(x, y, 13, 191), 0, 1); glow = np.exp(-big / 4.5) * hb * act * .15
        heat[q] = np.maximum(heat[q], np.clip(np.maximum.reduce([c1 * (.55 + .5 * act), c2, c3, shore * .9]) + glow, 0, 1) * lk[q]); vent = .02 + .98 * smooth(.10, .62, rr + .10 * wob); rop = smooth(-.3, .5, noise(x, y, 19, 206)) * np.sin(big * (2.0 + .5 * noise(x, y, 40, 207)) + 2.5 * noise(x, y, 7, 201)) * np.exp(-big / 5); sk = smooth(-.6, .7, noise(x, y, 11, 211) + .6 * fbm(x, y, 4, 221, 3) + .5 * rop)
        cc = mix(rgb('#131112'), rgb('#4a4543'), sk * (.55 + .45 * np.sin(idb * 7.7))) * vent[..., None]; C[q] = mix(C[q], cc, lk[q]); D[q] += lk[q] * (.0045 * rop + .005 * sk + .004 * np.sin(idb * 5.1) * smooth(0, 2, big) - .010 * c1 - .004 * c2); gls[q] = np.maximum(gls[q], lk[q] * vent * (.5 + .5 * sk))
    for x, y, z in SPAT:                                                              # lapilli incandescenti
        k = (np.abs(X[0] - x) < 4 * z, np.abs(Y[:, 0] - y) < 4 * z)
        if k[0].any() and k[1].any(): k = np.ix_(k[1], k[0]); heat[k] = np.maximum(heat[k], np.exp(-((X[k] - x) ** 2 + (Y[k] - y) ** 2) / (z * z)) * min(1, .5 + .5 * z))
    return np.clip(C, 0, 1), np.clip(heat, 0, 1), D, gls


def _spat():
    rg = np.random.default_rng(5); n = 420; a = rg.uniform(0, 2 * np.pi, n); d = .86 + rg.exponential(.26, n); return np.c_[500 + 100 * d * np.cos(a), 500 + 100 * d * np.sin(a), .25 + .9 * rg.power(.35, n)]


SPAT = _spat()
# ---- IMMAGINE ------------------------------------------------------


def shade(X, Y):
    """radianza lineare alle coordinate date (griglia regolare)"""
    M = MAPS; s = lambda k: samp(M[k], X, Y); v = lambda A, o=1: np.stack([samp(A[..., k], X, Y, o) for k in range(A.shape[-1])], -1); d = float(X[0, 1] - X[0, 0]) / 100
    C, heat, D, gls = paint(X, Y); gy, gx = np.gradient(samp(M['H'], X, Y, 3) + D, d); N = np.stack([-gx, gy, np.ones_like(gx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); L = SUN / np.linalg.norm(SUN)
    bx, by, bw = M['pl_box']; pl = lambda k, cv=0.: np.maximum(nd.map_coordinates(M[k], [(Y - by) / bw * PN - .5, (X - bx) / bw * PN - .5], order=3, mode='constant', cval=cv), 0)[..., None]
    sh = np.minimum(pl('pl_sh', 1.), 1); ao = s('ao')[..., None] ** 1.3; dif = np.clip((N * L).sum(-1), 0, 1)[..., None] * s('sun')[..., None] * sh
    hv = L + [0, 0, 1]; hv = hv / np.linalg.norm(hv); spec = np.clip((N * hv).sum(-1), 0, 1)[..., None] ** 26 * gls[..., None] * s('sun')[..., None] * sh
    gl = v(M['glow']); gd = v(M['gdir']); face = np.clip(.45 + .9 * (N[..., 0] * gd[..., 0] - N[..., 1] * gd[..., 1]), .1, 2)[..., None]; irr = (.35 * gl[..., 0:3] + .7 * gl[..., 3:6] + 1.6 * gl[..., 6:9]) * face
    l = C * (dif * np.array([3.5, 3.12, 2.62]) + ao * (.6 + .4 * N[..., 2:]) * np.array([.36, .45, .62]) + irr * np.array([1.6, 1.3, 1.3])) + spec * .10 * np.array([1, .95, .9]) + gls[..., None] * .012 * np.array([.7, .85, 1.1]) * ao
    lava = ramp(heat); l = l * (1 - .85 * np.clip(lava.max(-1, keepdims=True), 0, 1)) + lava + .06 * gl[..., 0:3] + .07 * gl[..., 3:6] + .11 * gl[..., 6:9] * np.array([1, .8, .7])
    far = smooth(10, 300, (X - 572) * .8 - (Y - 446) * .6)[..., None]; alb = np.array([.15, .125, .108]) * (1 - far) + np.array([.41, .362, .322]) * far
    T = np.clip(pl('pl_t', 1.), 1e-4, 1); u, v_ = (X - 560) * .8 - (Y - 455) * .6, (X - 560) * .6 + (Y - 455) * .8; wx, wy = 9 * fbm(X, Y, 30, 401, 3), 9 * fbm(X, Y, 30, 405, 3)      # sfilacciature fini sul pennacchio
    f = fbm(u * .55 + wx, v_ + wy, 17, 411, 5, ridged=True); nb = smooth(120, 0, u); k = np.clip(1 + .30 * f * (1 - nb) + nb * (1.3 * f - .55 + .8 * smooth(-10, 60, u)), .04, 3) * smooth(-14, 34, u + 8 * f); T2 = T ** k[..., None]; g = (1 - T2) / (1 - T + 1e-3)
    return l * T2 + g * (alb * (pl('pl_s') * np.array([1.55, 1.42, 1.25]) + pl('pl_k') * np.array([.40, .47, .58])) * (1 + .10 * f[..., None]) + pl('pl_g') * gl[..., 6:9] * np.array([1.0, .75, .6]) * 1.3)


def image(x, y, w, px):
    compute(); ss = 2; n = px * ss; b = 384; m = 4; g = (np.arange(n) + .5) / n * w; d = w / n; out = np.zeros((px, px, 3), np.float32)
    for i in range(0, n, b):
        for j in range(0, n, b):
            i1, j1 = min(i + b, n), min(j + b, n); X, Y = np.meshgrid((x - w / 2 + (np.arange(j - m, j1 + m) + .5) * d).astype(np.float32), (y - w / 2 + (np.arange(i - m, i1 + m) + .5) * d).astype(np.float32))
            q = shade(X, Y)[m:-m, m:-m]; q = 1 - np.exp(-1.25 * np.maximum(q, 0)); h, k = q.shape[:2]; out[i // ss:i1 // ss, j // ss:j1 // ss] = q.reshape(h // ss, ss, k // ss, ss, 3).mean((1, 3))
    a = np.clip(out, 0, 1) ** (1 / 2.2); return a + .10 * (a - .45) * (1 - (2 * a - 1) ** 2)              # lieve contrasto a S


if __name__ == '__main__':
    zl.main(19, image=image, details=[(500, 500, 240)])
