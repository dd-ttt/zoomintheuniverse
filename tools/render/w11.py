"""11 — Dentro il protone: tre quark (carica di colore rossa, verde, blu) legati da tubi di flusso di gluoni a forma di Y,
nel vuoto quantistico in fermento. Volume 3D calcolato con marcia dei raggi in numpy: la nebbia è illuminata davvero dai tre quark."""
import math
import numpy as np
from scipy.ndimage import map_coordinates, zoom
import zl

Q = np.array([[-1.45, 1.75, .45], [1.78, 1.22, .15], [-.25, -1.95, .30]])           # unità da 100, y in alto, z verso chi guarda
J = np.array([.07, .30, .0]); RQ = .62
C = np.array([[1.8, .085, .05], [.035, 1.25, .16], [.035, .23, 1.9]])
GOLD = np.array([1.35, .50, .12]); AMB = np.array([.0145, .0003, .0003])

_v = None
def tex3(p, scale, off=0.0):
    """Rumore 3D periodico a legge di potenza (media 0, dev. std 1); p = (X, Y, Z)."""
    global _v
    n = 96
    if _v is None:
        f = np.fft.fftfreq(n); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2); k[0, 0, 0] = 1
        s = np.fft.rfftn(np.random.default_rng(111).normal(size=(n, n, n))) * k ** -2.5 * (k > 1.5 / n); a = np.fft.irfftn(s, (n, n, n), axes=(0, 1, 2)); _v = (a / a.std()).astype(np.float32)
    return map_coordinates(_v, [np.mod((np.asarray(c, np.float32) * scale + off * (i + 1.7)) * n, n).ravel() for i, c in enumerate(p)], order=1, mode='grid-wrap').reshape(np.shape(p[0]))


def ridge(v, k): return np.exp(-np.abs(v) * k)


def seg(p, a, b):
    """Distanza da un segmento e ascissa 0..1 (0 = quark, 1 = giunzione)."""
    d = b - a; t = np.clip(sum((p[i] - a[i]) * d[i] for i in range(3)) / (d @ d), 0, 1); return np.sqrt(sum((p[i] - a[i] - t * d[i]) ** 2 for i in range(3))), t


def volume(x, y, w, n, nz=110):
    g = (np.arange(n) + .5) / n - .5; X, Y = np.meshgrid((x - 500 + g * w) / 100, -(y - 500 + g * w) / 100); X, Y = X.astype(np.float32), Y.astype(np.float32)
    zs = np.linspace(2.4, -3.0, nz); dz = zs[0] - zs[1]; acc = np.zeros((n, n, 3), np.float32); T = np.ones((n, n), np.float32)
    win = [(slice(*np.searchsorted(-Y[:, 0], [-q[1] - 1.7, -q[1] + 1.7])), slice(*np.searchsorted(X[0], [q[0] - 1.7, q[0] + 1.7]))) for q in Q]
    for z in zs:
        Z = np.full_like(X, z); p = (X, Y, Z)
        a = tex3(p, .13, .1); b = tex3(p, .13, .47); pw = (X + .55 * a, Y + .55 * b, Z + .4 * (a - b))
        big = tex3(pw, .20, .23); mid = tex3((pw[0] + .12 * big, pw[1] - .12 * big, pw[2]), .55, .61); fin = tex3((pw[0] + .05 * mid, pw[1] + .05 * mid, pw[2]), 1.5, .9)
        d = .60 * big + .34 * mid + .16 * fin
        rho = (zl.smooth(.10, 1.7, d) ** 1.4 * 4.2 + .30 * ridge(mid + .5 * big, 7) * np.clip(d + .9, 0, 1.5)) * (.10 + .90 * zl.smooth(1.1, -.5, z)) + .05
        em = np.zeros((n, n, 3), np.float32); hot = np.clip(d - .55, 0, 2)[..., None]; lt = (AMB * (1 + 1.2 * hot) + np.array([.040, .0034, .0014]) * hot ** 2).astype(np.float32); sup = 1.0
        for i in range(3):
            td, t = seg(p, Q[i], J); sup = sup * (1 - .72 * np.exp(-(td / .34) ** 2))                   # il tubo di flusso scaccia le fluttuazioni del vuoto
            r = np.sqrt((X - Q[i, 0]) ** 2 + (Y - Q[i, 1]) ** 2 + (z - Q[i, 2]) ** 2); lt += (.55 / (1 + (r / .66) ** 2) ** 1.9)[..., None] * C[i].astype(np.float32)
            fade = 1 - zl.smooth(.62, .92, t); wv = .5 + .5 * ridge(mid + .6 * fin, 2.2)
            em += ((7.5 * np.exp(-(td / .095) ** 2) + 2.6 * np.exp(-(td / .23) ** 2)) * fade * wv)[..., None] * (C[i] * (1 - t[..., None]) * .75 + GOLD * (.25 + .75 * t[..., None]))
        em += (rho * sup)[..., None] * lt * 3.2; k = rho * sup * 1.05
        for i in range(3):
            s = win[i]; x0, y0, z0 = X[s] - Q[i, 0], Y[s] - Q[i, 1], z - Q[i, 2]; r = np.sqrt(x0 * x0 + y0 * y0 + z0 * z0) + 1e-4
            if r.size == 0 or r.min() > 1.7: continue
            u = r / RQ; th = 3.0 * np.exp(-u * .9) * (1 if i != 1 else -1); c_, s_ = np.cos(th), np.sin(th); xr, yr = c_ * x0 - s_ * y0, s_ * x0 + c_ * y0       # vortice
            pr = (xr, yr, np.full_like(xr, z0)); w1 = tex3(pr, .42, .3 + i); tb = tex3((xr + .12 * w1, yr - .12 * w1, pr[2] + .1 * w1), .78, .7 + i); tf = tex3((xr + .06 * tb, yr + .06 * tb, pr[2]), 2.6, .2 + i)
            dr = tex3((xr / r * .55, yr / r * .55, pr[2] / r * .55 + .10 * r), 1.0, .5 + i)
            fil = .75 * ridge(tb + .10 * tf, 9.0) + .30 * ridge(tf + .4 * tb, 6.0); body = np.exp(-u ** 6)
            shell = np.exp(-((u - .92 - .05 * w1) / .10) ** 2)
            core = np.exp(-(u / .27) ** 2); cor = ridge(dr + .25 * tb, 3.6) * np.exp(-np.clip(u - .9, 0, None) * 2.1) * zl.smooth(.8, 1.05, u) * (1 - zl.smooth(1.5, 2.6, u))
            e = (fil * body * 9.0 + shell * (.10 + 2.2 * fil) * 1.3 + .42 * body * (.5 + .5 * np.exp(-u ** 2)) + cor * .9)[..., None] * C[i] + (np.exp(-(u / .20) ** 2) * 9.0)[..., None] * (C[i] * .7 + .5) + ((fil * body * np.exp(-(u / .42) ** 2)) * 1.7)[..., None]
            em[s] += e.astype(np.float32); k[s] = k[s] * (1 - body) + body * (.7 + 4.5 * fil) + shell * .5
        acc += (T * dz)[..., None] * em; T *= np.exp(-k * dz)
    return acc, T


def splat(img, cx, cy, sg, amp, col):
    """Somma macchie gaussiane (posizioni e raggi in pixel), vettorizzata per classi di raggio."""
    px = img.shape[0]; q = np.maximum(np.ceil(sg * 3), 1).astype(int)
    for r in np.unique(q):
        o = np.arange(-r, r + 1); ox, oy = np.meshgrid(o, o); ox, oy = ox.ravel(), oy.ravel(); idx = np.flatnonzero(q == r)
        for part in np.array_split(idx, max(1, len(idx) * len(ox) // 4000000 + 1)):
            xx, yy = np.floor(cx[part]).astype(int)[:, None] + ox, np.floor(cy[part]).astype(int)[:, None] + oy; d = (xx + .5 - cx[part, None]) ** 2 + (yy + .5 - cy[part, None]) ** 2
            v = amp[part, None] * np.exp(-d / (2 * sg[part, None] ** 2)); ok = (xx >= 0) & (yy >= 0) & (xx < px) & (yy < px); f = (yy * px + xx)[ok]
            for c in range(3): img[..., c] += np.bincount(f, (v * col[part, None, c])[ok], px * px).reshape(px, px)


_s = None
def strands():
    """Filamenti di gluoni elicoidali nei tubi + polvere di particelle virtuali. → posizione, raggio, ampiezza, colore (unità di scena)."""
    global _s
    if _s: return _s
    rng = np.random.default_rng(11); P, S, A, K = [], [], [], []
    for i in range(3):
        d = J - Q[i]; Ln = np.linalg.norm(d); d = d / Ln; e1 = np.cross(d, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        for k in range(46):
            m = 3000; t = np.linspace(.05, .93, m); ph = rng.uniform(0, 6.28); tw = rng.choice([-1, 1]) * rng.uniform(3, 9); f = [rng.uniform(1.5, 8) for _ in range(5)]; o = rng.uniform(0, 6.28, 5)
            wob = sum(np.sin(f[j] * t * 1.6 + o[j]) / (1 + j * .5) for j in range(5)) * .22; rr = (.02 + .13 * rng.uniform(.05, 1)) * (.55 + .8 * np.sin(np.pi * t) ** .7) * (1 + .35 * wob)
            an = ph + tw * t + .8 * wob; p = Q[i] + d * (t * Ln)[:, None] + e1 * (rr * np.cos(an))[:, None] + e2 * (rr * np.sin(an))[:, None]
            fl = np.clip(.55 + .6 * np.sin(rng.uniform(3, 9) * t + rng.uniform(0, 6)) , .06, 1.4)
            P.append(p); S.append(np.full(m, rng.uniform(.22, .55))); A.append(fl * (.017 + .012 * np.sin(an)) * (1 - zl.smooth(.60, .90, t)) * zl.smooth(.05, .30, t) * rng.uniform(.4, 1.5)); K.append(C[i] * (1 - t[:, None]) + GOLD * t[:, None] + .03)
    # polvere e coppie virtuali
    m = 26000; p = np.column_stack([rng.uniform(-5, 5, m), rng.uniform(-5, 5, m), rng.uniform(-2.5, 2.3, m)]); dd = np.linalg.norm(p[:, None] - Q[None], axis=2)
    li = (.9 / (1 + (dd / .8) ** 2) ** 1.2) @ C + np.array([.30, .035, .025]); b = rng.power(.25, m); P.append(p); S.append((.28 + .55 * b ** 4) * (1 + .5 * np.abs(p[:, 2] - .4))); A.append(.03 + .75 * b ** 6); K.append(li)
    for _ in range(30):                     # coppie quark-antiquark che nascono e si annichilano: due archetti che si richiudono
        c = np.array([rng.uniform(-3.9, 3.9), rng.uniform(-3.9, 3.9), rng.uniform(-1, 2)])
        if np.hypot(c[0] - J[0], c[1] - J[1]) < .75 or np.linalg.norm(c - Q, axis=1).min() < .8: continue
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax); bx = np.cross(ax, rng.normal(size=3)); bx /= np.linalg.norm(bx); L_ = rng.uniform(.03, .09); t = np.linspace(0, 1, 240); ec = rng.uniform(.25, .6)
        for sg, co in ((1, C[rng.integers(3)] * .8 + .35), (-1, GOLD + .1)):
            t1 = t * rng.uniform(.6, 1); q = c + ax * (L_ * (1 - np.cos(np.pi * t1)))[:, None] + sg * bx * (L_ * ec * np.sin(np.pi * t1))[:, None]; P.append(q); S.append(np.full(240, .32)); A.append(.02 * t ** 2); K.append(np.tile(co, (240, 1)))
            P.append(q[-1:]); S.append(np.array([.75])); A.append(np.array([1.0])); K.append(co[None]); P.append(q[-1:]); S.append(np.array([3.2])); A.append(np.array([.10])); K.append(co[None])
    _s = np.vstack(P), np.concatenate(S), np.concatenate(A), np.vstack(K); return _s


def image(x, y, w, px):
    n = min(px, 1000) if px > 1000 else min(px, 600); acc, T = volume(x, y, w, n)
    if n < px: acc, T = np.stack([zoom(acc[..., c], px / n, order=3) for c in range(3)], -1), zoom(T, px / n, order=1)
    l = np.clip(acc, 0, None); g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(x + g * w - 500, y + g * w - 500); u = px / w
    P, S, A, K = strands(); cx, cy = (P[:, 0] * 100 + 500 - x + w / 2) * u, (-P[:, 1] * 100 + 500 - y + w / 2) * u; k = (cx > -30) & (cy > -30) & (cx < px + 30) & (cy < px + 30)
    sg = np.maximum(S[k] * u, .42); lay = np.zeros((px, px, 3)); splat(lay, cx[k], cy[k], sg, A[k] * np.minimum(1, (S[k] * u / .42) ** 2) ** .6, K[k]); l = l + lay
    for i in range(3):                      # alone dei quark
        r = np.hypot(X - Q[i, 0] * 100, Y + Q[i, 1] * 100); l = l + (.13 / (1 + (r / 46) ** 2) ** 1.5)[..., None] * C[i]
    rj = np.hypot(X - J[0] * 100, Y + J[1] * 100); l *= (1 - .955 * np.exp(-(rj / 62) ** 4))[..., None]                  # la giunzione resta buia
    m = l.max(2, keepdims=True); l = l + .07 * np.clip(m - .9, 0, None)
    return np.clip(1 - np.exp(-1.15 * l), 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(11, image=image, details=[(507, 470, 240)])
