"""21 — Fiocco di neve: dendrite stellare in ghiaccio vero (numpy puro).
Il cristallo è una mappa di altezza (facce, nervature, gradini di crescita, bolle); ogni raggio della camera
viene rifratto dal ghiaccio (n = 1.31, con dispersione) e guarda lo sfondo sfocato + una luce morbida."""
import math
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import zl

C30, S30 = math.cos(math.pi / 6), .5
ROT = math.radians(90 - 7)                    # primo braccio quasi verticale
_rng = np.random.default_rng(2121)
_G = _rng.random((128, 128)).astype(np.float32)


def noise(x, y, f, seed=0):
    """Rumore morbido -1..1 (reticolo casuale periodico, interpolazione cubica)."""
    return 2 * map_coordinates(_G, [(y * f + seed * 17.31) % 128, (x * f + seed * 9.77) % 128], order=3, mode='grid-wrap', prefilter=False) - 1


def fbm(x, y, f, n=4, seed=0):
    return sum(noise(x, y, f * 2 ** k, seed + k) * .5 ** k for k in range(n))


def bump(x):                                  # profilo arrotondato 0..1
    x = np.clip(x, 0, 1); return x * (2 - x)


# ---------------------------------------------------------------- geometria: ramo = esagono allungato
def make_arm(rng):
    """Elenco di rami (u, v, angolo, lunghezza, larghezza0, larghezza1, spessore, nervatura) nel sistema del braccio."""
    J = lambda s: 1 + rng.normal(0, s)
    A = [(40, 0, 0, 318 * J(.008), 11, 8.0, 4.2, 2.6)]
    tip = A[0][3] + 40
    # (posizione, lunghezza, largh. base, largh. punta): piastrine vicino al centro, poi felci
    main = [(107, 30, 8, 15), (134, 58, 6.5, 13), (166, 96, 7, 12), (204, 122, 7.5, 12.5), (236, 58, 5.5, 10), (262, 86, 6.5, 11),
            (294, 46, 5, 8.5), (314, 42, 5, 8), (335, 22, 4, 6.5)]
    for side in (1, -1):
        for u, l, w0, w1 in main:
            wob = np.random.default_rng(int(u)).uniform(.6, 1.35, 7)          # stesso disegno su tutti i bracci, come in natura
            u2 = u + rng.normal(0, 1.2); l2 = l * J(.05)
            A.append((u2, 0, side * 60, l2, w0, w1, 3.6, 1.9))
            if l > 45:                        # rametti secondari, paralleli alle altre direzioni del cristallo
                n = int(l // 13.5); e = math.radians(side * 60)
                for k in range(1, n):
                    t = .12 + .80 * k / n; s = l2 * t + rng.normal(0, .7)
                    env = math.sin(math.pi * (.12 + .74 * t)) ** .8
                    for d in (0, 120):
                        ll = w0 + (25 if d == 0 else 17) * env * J(.16) * (1 if k % 2 else .62) * (l / 100) ** .7 * wob[k % 7]
                        if rng.random() < .05: continue
                        A.append((u2 + s * math.cos(e), s * math.sin(e), side * d, ll, 3.6, 5.6, 2.8, 1.1))
            if l > 58:                        # piastrina esagonale in punta ai rami lunghi
                A.append((u2 + (l2 - 20) * .5, side * (l2 - 20) * math.sin(math.radians(60)), side * 60, 23, 5, 14, 3.4, 1.5))
    A.append((tip - 40, 0, 0, 45, 6, 17, 4.0, 2.0))
    return A


ARMS = [make_arm(np.random.default_rng(50 + k)) for k in range(6)]


def roof(t, w):                               # nervatura a tetto, con lo spigolo appena smussato
    return np.clip(1 - np.sqrt((t / w) ** 2 + .05), 0, 1)


def crystal(X, Y):
    """Altezza della faccia superiore, rilievo interno (bolle, faccia sotto), distanza dal bordo (<0 dentro), distanza esagonale."""
    H = np.zeros_like(X); D = np.full_like(X, 1e3); B = np.zeros_like(X)
    # contorno leggermente ondulato: il ghiaccio sublima e si arrotonda
    wx = X + 1.0 * noise(X, Y, .06, 1) + .50 * noise(X, Y, .21, 2) + .16 * noise(X, Y, .6, 5); wy = Y + 1.0 * noise(X, Y, .06, 3) + .50 * noise(X, Y, .21, 4) + .16 * noise(X, Y, .6, 6)
    for k, arm in enumerate(ARMS):
        a = ROT + k * math.pi / 3; ca, sa = math.cos(a), math.sin(a)
        U = wx * ca + wy * sa; V = -wx * sa + wy * ca
        sect = (U > 30) & (np.abs(V) < U * .60 + 3) & (U < 385)
        if not sect.any(): continue
        iy, ix = np.nonzero(sect); u, v = U[iy, ix], V[iy, ix]
        h = np.zeros_like(u); d = np.full_like(u, 1e3); bb = np.zeros_like(u)
        xx, yy = X[iy, ix], Y[iy, ix]                                                     # nervature e spessore irregolari
        nR = np.clip(.72 + .75 * noise(xx, yy, .045, 101) + .35 * noise(xx, yy, .17, 102), .12, 1.5); nW = 1 + .30 * noise(xx, yy, .06, 103); nL = np.clip(.4 + 1.3 * noise(xx, yy, .05, 104), 0, 1.3)
        for (pu, pv, ang, L, w0, w1, T, R) in arm:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang)); m = max(w0, w1) + 4
            ex, ey = pu + L * c, pv + L * s
            q = np.nonzero((u > min(pu, ex) - m) & (u < max(pu, ex) + m) & (v > min(pv, ey) - m) & (v < max(pv, ey) + m))[0]
            if not len(q): continue
            du, dv = u[q] - pu, v[q] - pv; al = du * c + dv * s; tr = np.abs(-du * s + dv * c)
            f = np.clip(al / L, 0, 1); w = w0 + (w1 - w0) * f * f
            dd = np.maximum(np.maximum(tr - w, (al - L) * C30 + tr * S30), -al - 1); x = -dd
            hh = T * (.84 * bump(x / (.14 * w + .9)) + .16 * bump(x / w))                                # smusso ripido + dorso convesso
            hh += R * nR[q] * roof(tr, (.25 * w + .35) * nW[q]) * np.clip((L - al) / (w * 1.1), 0, 1) ** .6                # nervatura centrale
            hh -= .13 * T * nL[q] * np.exp(-((x - .52 * w * nW[q]) / (.06 * w + .12)) ** 2)                   # solchi e gradini paralleli al bordo
            if w1 > 7: hh += .20 * (1.2 - nL[q]) * np.exp(-((x - .36 * w) / .38) ** 2) - .16 * nR[q] * np.exp(-((x - .70 * w) / .34) ** 2)
            if pu == 40: hh *= zl.smooth(58, 98, al + pu)                                                # il braccio nasce dalla piastra
            hh = np.where(dd < 0, np.maximum(hh, .05), 0)
            h[q] = np.maximum(h[q], hh); d[q] = np.minimum(d[q], dd)
            if L > 30 and w1 > 8:             # cavità d'aria allungate ai lati della nervatura
                for t0 in np.arange(.42, .97, 12 / L):
                    e = ((al - t0 * L) / 4.2) ** 2 + ((tr - .40 * w) / (.09 * w)) ** 2
                    bb[q] = np.maximum(bb[q], np.where(e < 1, np.sqrt(np.clip(1 - e, 0, 1)) * .9, 0))
        H[iy, ix] = np.maximum(H[iy, ix], h); D[iy, ix] = np.minimum(D[iy, ix], d); B[iy, ix] = np.maximum(B[iy, ix], bb)
    # --- piastra centrale: terrazze esagonali incurvate vicino ai raggi, petali incavati, cuore cavo
    r = np.hypot(wx, wy); th = np.arctan2(wy, wx) - ROT; ts = (th + math.pi / 6) % (math.pi / 3) - math.pi / 6    # 0 = verso il braccio
    hx = r * np.cos(np.abs(ts) - math.pi / 6); off = r * np.abs(np.sin(ts)); rs = r * np.cos(ts); ap = 94.0; dc = hx - ap
    if (dc < 5).any():
        L_ = lambda d, w: np.exp(-(d / w) ** 2)
        fade = lambda k: np.clip(.62 + 1.1 * noise(X, Y, .035, 80 + k), .05, 1.25)          # le linee svaniscono e riappaiono
        mid = r * np.abs(np.sin(np.abs(ts) - math.pi / 6)); mr = r * np.cos(np.abs(ts) - math.pi / 6)       # bisettrice fra due raggi
        g = hx - 7 * np.exp(-(off / 10) ** 2) + 2.2 * np.cos(mid * .16) + 1.6 * noise(X, Y, .03, 90)         # terrazze mai perfettamente dritte
        h = 4.6 * (.80 * bump(-dc / 2.2) + .20 * bump(-dc / 34))
        h += 1.5 * roof(hx - 86.5, 2.8) - .7 * L_(hx - 80.5, .8)
        for j, (rr, wd, am) in enumerate(((76, 2.8, .55), (71.5, .55, .30), (66, 1.3, -.55), (61.5, .5, .28), (57.5, .5, .22), (53, 2.2, .75), (48.5, .45, -.25), (36, .5, .16), (30, .45, .14))):
            h += am * fade(j) * L_(g - rr, wd)
        h -= 1.5 * zl.smooth(47, 40, g)
        h += .45 * L_(hx - 20 - .8 * noise(X, Y, .05, 95), .75) * fade(20)
        h += 2.5 * roof(off, 1.3 + .042 * np.clip(rs, 0, 200)) * zl.smooth(28, 66, rs) + .5 * L_(off, .7) * zl.smooth(19, 27, rs)            # raggi
        h -= .8 * L_(off - (2.2 + .05 * rs), .8) * zl.smooth(50, 62, rs) * fade(21)
        for j, (o0, m0, m1) in enumerate(((3, 56, 84), (8, 60, 82), (13.5, 66, 81), (19, 71, 82))):              # strie a ventaglio
            h += .38 * fade(30 + j) * L_(mid - o0 * (.55 + .45 * mr / 80), .55) * zl.smooth(m0, m0 + 9, mr) * zl.smooth(m1, m1 - 4, mr)
        h += .9 * np.cos(mid * .13) * np.sin((mr - 40) * .085) * zl.smooth(44, 54, mr)                          # ondulazione larga, come una lente
        dd2 = np.minimum((mr - 58) % 7.3, 7.3 - (mr - 58) % 7.3); B = np.maximum(B, np.where((mr > 55) & (mr < 80), .5 * bump(1 - (dd2 / .8) ** 2 - ((mid - 5.6 * mr / 70) / .8) ** 2), 0))
        h = np.where(dc < 0, np.maximum(h, .05), 0); H = np.maximum(H, h); D = np.minimum(D, dc)
    # gradini di crescita e rugosità finissima di tutta la superficie
    dn = -D + 1.2 * noise(X, Y, .05, 7); amp = .5 + .5 * noise(X, Y, .03, 8)
    H += np.where(D < 0, .045 * amp * zl.smooth(42, 60, hx) * np.sin(dn * 2.2) * np.clip(dn / 3, 0, 1) + .26 * fbm(X, Y, .085, 4, 11) + .012 * fbm(X, Y, 1.1, 3, 21), 0)
    return np.maximum(H, 0), B, D, hx


# ---------------------------------------------------------------- luce
def srgb(h): return np.array(zl.lin(h)[:3], np.float32)


BOKEH = []
_r = np.random.default_rng(78)
for _ in range(26):
    a, q = _r.uniform(0, 2 * math.pi), _r.uniform(200, 660)
    BOKEH.append((q * math.cos(a), q * math.sin(a), _r.uniform(40, 120), _r.uniform(.010, .045), _r.uniform(0, 1)))


def backdrop(X, Y):
    """Sfondo fuori fuoco: neve azzurra in ombra, dischi di sfocatura appena percettibili. Lineare."""
    r = np.hypot(X, Y); k = zl.smooth(120, 520, r + 40 * noise(X, Y, .0036, 31) + (X - Y) * .12)
    a, b = srgb('#1c4275'), srgb('#7fa6cc')
    col = a + (b - a) * k[..., None]
    col = col * (1 + .22 * fbm(X, Y, .0060, 3, 41) + .00034 * (Y - X))[..., None]
    for bx, by, br, am, t in BOKEH:
        d = np.hypot(X - bx, Y - by); m = (1 - zl.smooth(br * .70, br * 1.15, d)) * am * zl.smooth(150, 380, math.hypot(bx, by))
        col = col + m[..., None] * np.array([.8 + .15 * t, .95, 1.05], np.float32)
    return col


def env(tx, ty, base, c, gain=1):
    """Ciò che si vede attraverso il ghiaccio nella direzione (tx, ty): sfondo, luce morbida da un lato, buio dall'altro."""
    a = (tx - ty) * .7071; b = (tx + ty) * .7071; q = np.hypot(tx, ty)          # a > 0 = facce rivolte in alto a sinistra
    box = lambda x, c0, w, e: zl.smooth(c0 - w - e, c0 - w + e, x) * zl.smooth(c0 + w + e, c0 + w - e, x)
    dark = (.008, .042, .150)[c]
    e = base + (dark - base) * np.clip(zl.smooth(.02, .20, q) * .55 + zl.smooth(.0, .22, -a) * .40, 0, .93)
    hi = 1.0 * box(a, .18, .09, .085) * zl.smooth(.40, .16, np.abs(b)) + .55 * box(a, -.27, .035, .03) * box(b, .05, .22, .1) \
        + .50 * box(b, .24, .05, .05) * box(a, -.02, .12, .08) + .28 * box(b, -.22, .06, .06) * box(a, .02, .12, .08)
    return e + np.clip(hi * gain, 0, 1) * ((1.12, 1.20, 1.26)[c] - e)


def shade(X, Y, s):
    H, B, D, hx = crystal(X, Y)
    gy, gx = np.gradient(H, s); gy = -gy; by, bx = np.gradient(B, s); by = -by         # righe verso il basso → y verso l'alto
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy); nx, ny = -gx * nz, -gy * nz
    bg = backdrop(X, Y); cov = zl.smooth(.5 * s + .12, -.5 * s - .12, D); out = np.empty_like(bg)
    core = zl.smooth(58, 20, hx + 1.5 * noise(X, Y, .05, 74)) * .93                       # cuore cavo: blu notte
    frost = np.clip(.5 + .9 * fbm(X, Y, .045, 4, 71), 0, 1) * zl.smooth(60, 130, np.hypot(X, Y))
    arms = zl.smooth(80, 125, np.hypot(X, Y)); gain = np.clip(.80 + .75 * arms + .55 * noise(X, Y, .02, 72) + .25 * noise(X, Y, .09, 73), .3, 1.9)              # la luce non è uniforme
    for c, n in enumerate((1.296, 1.311, 1.330)):                                       # rosso, verde, blu
        eta = 1 / n; k = eta * nz - np.sqrt(1 - eta * eta * (1 - nz * nz))               # rifrazione di (0,0,-1)
        tx, ty = k * nx * n + .31 * bx, k * ny * n + .31 * by
        base = bg[..., c] * 1.10 + (.018, .030, .042)[c] * (.5 + 2.4 * frost + .5 * arms)          # ghiaccio: un velo di luce diffusa
        base = base * (1 - core) + (.0010, .0022, .0100)[c] * core
        e = env(tx, ty, base, c, gain)
        out[..., c] = (base + (e - base) * (1 - .45 * core)) * np.exp(-H * (.030, .012, .004)[c])
    # riflessi sulla faccia superiore: cielo (Fresnel) + finestra in alto a sinistra
    F = .018 + .982 * (1 - nz) ** 5; rx, ry = 2 * nz * nx, 2 * nz * ny
    g = np.exp(-(((rx + .50) / .16) ** 2 + ((ry - .52) / .16) ** 2)) + .5 * np.exp(-(((rx + .08) / .05) ** 2 + ((ry - .30) / .09) ** 2))
    out += (F * (1 - .85 * core))[..., None] * np.array([.55, .70, .90], np.float32) + ((.40 + .45 * arms) * g)[..., None]
    # iridescenza da lamina sottile nelle zone piatte della piastra
    r = np.hypot(X, Y); flat = np.exp(-(1 - nz) / .004) * zl.smooth(110, 70, r) * zl.smooth(30, 55, r)
    t = 1.5 + .5 * noise(X, Y, .012, 61) + .004 * hx
    for c, lam in enumerate((.64, .54, .45)): out[..., c] += .012 * flat * (1 - core) * (1 + np.cos(2 * math.pi * 2 * 1.31 * t * .30 / lam))
    rim = np.exp(-((D + .55) / .50) ** 2) * (D < .2)                                      # bordo scuro sottile (riflessione totale)
    out *= (1 - .42 * rim * zl.smooth(.8, -.2, (ny - nx) * .7071))[..., None]
    return bg * (1 - cov[..., None]) + out * cov[..., None]


def image(x, y, w, px):
    ss = 3 if px <= 700 else 2; n = px * ss; s = w / n; pad = 3; rows = 96 * ss; res = np.empty((px, px, 3), np.float32)
    gx = (x - 500 - w / 2 + (np.arange(-pad, n + pad) + .5) * s).astype(np.float32)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        gy = (500 - y + w / 2 - (np.arange(r0 - pad, r1 + pad) + .5) * s).astype(np.float32)
        X, Y = np.meshgrid(gx, gy); c = shade(X, Y, s)[pad:-pad, pad:-pad]
        res[r0 // ss:r1 // ss] = np.clip(c, 0, 1.6).reshape((r1 - r0) // ss, ss, px, ss, 3).mean((1, 3))
    # profondità di campo: il cristallo è appena inclinato, un lato esce di fuoco
    g = x - 500 + ((np.arange(px) + .5) / px - .5) * w; q = y - 500 + ((np.arange(px) + .5) / px - .5) * w
    GX, GY = np.meshgrid(g, q); z = np.clip(np.abs(GX * .55 + GY * .84 + 40) / 330, 0, 1)
    b0, b1, b2 = (np.stack([gaussian_filter(res[..., c], k * px / w, mode='nearest') for c in range(3)], -1) for k in (.16, .75, 1.7))
    t = np.clip(z * 2 - .35, 0, 2)[..., None]
    return tone(np.where(t < 1, b0 + (b1 - b0) * np.clip(t, 0, 1), b1 + (b2 - b1) * np.clip(t - 1, 0, 1)))


def tone(l):
    l = np.clip(l, 0, None); l = np.where(l < .7, l, .7 + .3 * np.tanh((l - .7) / .3))
    return np.where(l < .0031308, 12.92 * l, 1.055 * np.clip(l, 1e-6, 1) ** (1 / 2.4) - .055)


def post(a, x, y, w):
    return zl.bloom(a + .045 * np.sin(2 * math.pi * (np.clip(a, 0, 1) - .5)) * np.clip(1.1 - a, 0, 1), w, .16, .78, (2, 7, 24))


if __name__ == '__main__':
    zl.main(21, None, image=image, post=post, details=[(500, 500, 240)])
