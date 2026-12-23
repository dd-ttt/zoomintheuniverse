"""17 — Marte: stesso motore della Luna (w16.py): rilievo vero, ombre portate, albedo di polvere, nubi e atmosfera sottile."""
import math
import numpy as np
import zl
from w16 import F, View, fbm, polar, small_craters, shadows, stars, tone, sstep, unit, upsample
L = unit((-.69, .47, .55))                                       # Sole da in alto a sinistra
RM = 300.


def at(x, y):
    """Punto di scena → vettore sulla sfera (vista ortografica)."""
    a, b = (x - 500) / RM, (500 - y) / RM; return np.array([a, b, math.sqrt(max(1 - a * a - b * b, 0))])


def frame(c):
    e = unit(np.cross((0, 1, 0), c)); return e, np.cross(c, e)


OLY = at(450, 520); CA = .148; SH = .40                           # vulcano gigante: caldera (portale) e scudo, in raggi
POLE = unit((-.13, .915, .38))
MONTES = [(604, 497, .100, .026), (584, 566, .095, .024), (553, 634, .110, .038), (372, 352, .085, .018), (560, 330, .055, .012)]      # altri vulcani: x, y, raggio scudo, raggio caldera
# caldere: crolli annidati (dx, dy, raggio, schiacciamento, rotazione°, quota dell'orlo, quota del fondo): posizioni in raggi della caldera, quote in raggi del pianeta
PITS_O = [(.00, .00, .94, .98, 20, 0, -.0215), (.63, .04, .40, .94, 80, 0, -.0120), (-.27, -.10, .56, .90, 28, -.0215, -.0330), (.33, -.17, .35, .92, 60, -.0215, -.0265), (.04, .49, .33, .88, -10, -.0215, -.0255), (.14, -.62, .35, .86, 5, 0, -.0165), (-.24, -.36, .25, .90, 10, -.0330, -.0390)]
PITS = [[(0, 0, .80, .86, 35, 0, -.0042), (.46, .34, .50, .90, 0, 0, -.0028), (-.30, -.30, .46, .88, 20, -.0042, -.0062), (.22, -.12, .34, .90, 0, -.0042, -.0056)],
        [(-.25, .28, 1.15, .90, 10, 0, -.0011), (.12, -.18, .62, .92, -40, -.0011, -.0038), (-.16, .06, .30, .90, 0, -.0011, -.0030)],
        [(.05, 0, .92, .84, -28, 0, -.0030), (-.42, .26, .56, .92, 10, 0, -.0022), (.38, -.20, .42, .85, 50, -.0030, -.0042)],
        [(0, 0, .85, .85, -20, 0, -.0044), (.36, -.28, .46, .90, 30, -.0044, -.0066), (-.45, .20, .44, .90, 0, 0, -.0032)],
        [(0, 0, .90, .88, 30, 0, -.0034), (-.30, -.26, .48, .90, 0, -.0034, -.0050)]]
# canyon: segmenti (x0, y0, x1, y1, semilarghezza in unità, profondità relativa)
CANYON = [(534, 412, 616, 397, 7.5, .9), (545, 398, 614, 384, 5.5, .85), (602, 394, 644, 381, 15, 1.1), (608, 376, 642, 366, 11.5, 1.), (618, 360, 648, 350, 8.5, .95), (630, 354, 632, 388, 7, .95), (634, 386, 708, 362, 9, 1.1), (640, 396, 690, 381, 3.4, .55), (696, 364, 740, 342, 15, .8),
          (592, 364, 610, 358, 6.5, .8), (674, 340, 682, 328, 6, .7), (560, 420, 606, 412, 2.4, .4)]
DARK = [(300, 585, .26, .11, -30, 1.), (365, 655, .30, .12, -16, 1.1), (470, 710, .40, .12, 3, 1.1), (590, 690, .28, .12, 22, .9), (262, 500, .12, .09, 40, .6), (640, 268, .30, .13, -26, 1.25), (545, 262, .24, .06, -8, .7), (385, 272, .22, .05, 14, .7), (695, 450, .18, .09, 50, .8), (655, 640, .20, .11, 30, .8), (238, 420, .10, .17, 8, .6), (330, 318, .16, .045, 24, .4)]


# ---------------------------------------------------------------- finestre, pareti, caldere, fosse
class Win:
    """Ritaglio rettangolare della vista (fette di righe e colonne), per lavorare solo dove serve."""
    def __init__(s, vw, i0, i1, j0, j1):
        H, W = vw.shape; i0, i1, j0, j1 = max(i0, 0), min(i1, H), max(j0, 0), min(j1, W); s.ok = i1 - i0 > 3 and j1 - j0 > 3; s.q = (slice(i0, i1), slice(j0, j1)); s.ppr = vw.ppr
        if s.ok: s.px_, s.py_, s.pz, s.U, s.V, s.shape = vw.px_[s.q], vw.py_[s.q], vw.pz[s.q], vw.U[s.q], vw.V[s.q], (i1 - i0, j1 - j0)

    @staticmethod
    def around(vw, cx, cy, ex, ey):
        return Win(vw, *np.searchsorted(-vw.sy, (-cy - ey, -cy + ey)), *np.searchsorted(vw.sx, (cx - ex, cx + ex)))

    def dot(s, c): return s.px_ * F(c[0]) + s.py_ * F(c[1]) + s.pz * F(c[2])

    def put(s, a, rows, W):
        """Riporta il ritaglio a in una striscia di righe larga W (zero fuori)."""
        o = np.zeros((rows.stop - rows.start, W), F); i0, i1 = max(rows.start, s.q[0].start), min(rows.stop, s.q[0].stop)
        if i1 > i0: o[i0 - rows.start:i1 - rows.start, s.q[1]] = a[i0 - s.q[0].start:i1 - s.q[0].start]
        return o


def drop(s, D, sc=1.5, st=.78, hc=.36, ex=1.6):
    """Profilo di una parete: rupe ripida in alto, poi falda di detrito concava fino al fondo. s = distanza dall'orlo verso l'interno, D = profondità. Ritorna (discesa, larghezza della parete)."""
    c = hc * D; s1 = c / sc; w = ex * (D - c) / st; u = np.clip((s - s1) / w, 0, 1); return np.where(s < s1, sc * s, c + (D - c) * (1 - (1 - u) ** ex)).astype(F), s1 + w


def caldera(vw, h, c, R, pits, seed, lev=None, rough=1.):
    """Caldera a crolli annidati: ogni pozzo ha il suo fondo piano e taglia quelli più alti. Ritorna (finestra, parete, fondo, tinta) o None."""
    k = R * 1.75; w = Win.around(vw, c[0], c[1], k, k)
    if not w.ok: return None
    e, n = frame(c); a, b = w.dot(e) / F(R), w.dot(n) / F(R); pr = vw.ppr * R; b0 = h[w.q]
    if lev is None:
        r = np.hypot(a, b); m = (r > .8) & (r < 1.2); lev = float(b0[m].mean()) if m.any() else 0.
    big = fbm(a, b, 1.5, 3, seed, .8, ppr=pr); sc = fbm(a, b, 4.6, 6, seed + 1, .9, ppr=pr); alc = np.abs(fbm(a, b, 3.6, 3, seed + 2, .7, ppr=pr))
    fine = fbm(a, b, 26, 8, seed + 3, .85, ppr=pr); surf = np.full(w.shape, 9, F); wall = np.zeros(w.shape, F); tint = np.zeros(w.shape, F); depth = np.zeros(w.shape, F); rim = np.full(w.shape, -9, F); chute = np.zeros(w.shape, F)
    for i, (dx, dy, r, el, rot, T_, L_) in enumerate(pits):
        t = math.radians(rot); x, y = a - F(dx), b - F(dy); x, y = x * F(math.cos(t)) + y * F(math.sin(t)), y * F(math.cos(t)) - x * F(math.sin(t)); y = y / F(el); an = np.arctan2(y, x).astype(F); rho = np.sqrt(x * x + y * y)
        D = T_ - L_; W = drop(np.zeros(1), D)[1]; s = (r - rho + F(r) * ((.02 if i == 0 else .10) * big + (.040 if i == 0 else .055) * sc + .10 * (alc - .12))) * F(R)      # orlo a festoni; s in raggi del pianeta
        g = polar(an + .06 * sc, rho, 9 * r, .8, 4, seed + 10 + i, 1.0, 'ridge') - .5; g = g - np.maximum(g - .15, 0) * F(.75)                             # speroni e canaloni, lungo la massima pendenza
        u = np.clip(1 - s / F(W * .8), 0, 1); s = s + F(W) * (.20 * g * u * sstep(-.12, .06, s / F(W)) + .05 * fine * u)
        sl = polar(an + .35 * big, s / F(W), 2.6 * r, 2.2, 3, seed + 30 + i, 1.1)                                 # blocchi franati a gradoni, concentrici
        z = np.clip(s / F(W), 0, 1); d = drop(s, D)[0] + F(D * .07) * sl * 4 * z * (1 - z); sf = F(T_) - d
        q = sf < surf; surf = np.where(q, sf, surf); z = np.clip(d / F(D), 0, 1); wall = np.where(q, sstep(0, .12, z) * (1 - sstep(.7, .98, z)), wall); depth = np.where(q, z, depth); tint = np.where(q, F(i), tint); chute = np.where(q, g, chute)
        if T_ == 0: rim = np.maximum(rim, s)
        else: rim = np.maximum(rim, s + F(T_ / 1.5))
    fl = sstep(.80, .99, depth)                                                                                 # fondo: lava solidificata, corrugamenti, fratture ad anello, frane
    lava = fbm(a, b, 3.0, 9, seed + 4, .95, ppr=pr) * F(.0009) + np.maximum(fbm(a + .12 * sc, b * .55 + .3 * a + .12 * big, 5.0, 3, seed + 5, .8, mode='ridge', ppr=pr) - .80, 0) * sstep(-.1, .45, fbm(a, b, 2.6, 2, seed + 9, ppr=pr)) * F(.0022) + fine * F(.00035)
    hum = np.clip(fbm(a, b, 2.2, 3, seed + 6, .8, ppr=pr) * 3 - .1, 0, 1) * sstep(.45, .85, depth) * (1 - sstep(.97, 1., depth)); lava = lava + hum * np.abs(fbm(a, b, 17, 5, seed + 7, .8, ppr=pr)) * F(.0042)
    surf = surf + (lava * fl + hum * F(.0006)) * F(rough * R / .148)
    s = np.hypot(a - F(pits[0][0]), b - F(pits[0][1])) / F(pits[0][2]) + .10 * big + .02 * sc; brk = fbm(a, b, 2.4, 3, seed + 8, .8, ppr=pr)
    for rr, bb in ((.40, .05), (.47, -.08), (.535, .0), (.60, -.12), (.66, .06)): surf = surf - np.exp(-((s - rr) / F(.0085)) ** 2) * sstep(-.02, .12, brk * (1 if bb > 0 else -1) + bb) * fl * (tint == 0) * F(.0009 * rough * R / .148)
    new = F(lev) + surf; edge = rim / F(R); h[w.q] = np.minimum(b0 + np.exp(-(np.minimum(edge, 0) / .10) ** 2) * F(.022 * R) * (.6 + 1.4 * np.clip(big + .3, 0, 1)), new)
    cut = sstep(-.004, .02, edge)
    return (w,) + tuple(t.astype(np.float16) for t in (wall * cut, fl * cut, tint, chute * cut, cut))


def troughs(vw, segs, box, wob, seed, spur=1., curve=1., gul=.72, sc_=1.1, st=.55):
    """Fosse a pareti inclinate lungo segmenti (x0, y0, x1, y1, semilarghezza, profondità in unità): ritorna finestra, scavo (raggi), quota relativa 0..1, speroni."""
    x0, y0, x1, y1 = box; w = Win.around(vw, ((x0 + x1) / 2 - 500) / RM, (500 - (y0 + y1) / 2) / RM, (x1 - x0) / 2 / RM, (y1 - y0) / 2 / RM)
    if not w.ok: return None
    X, Y = 500 + w.px_ * F(RM) + wob[0][w.q] * F(wob[2]) + wob[3][w.q] * F(wob[4]), 500 - w.py_ * F(RM) + wob[1][w.q] * F(wob[2]) - wob[3][w.q] * F(wob[4]); pu = vw.ppr / RM
    sc = fbm(X, Y, .42 * spur, 6, seed, .85, ppr=pu); cut = np.zeros(w.shape, F); rel = np.zeros(w.shape, F); sp = np.zeros(w.shape, F)
    ys, xs = -w.py_[:, w.shape[1] // 2] * RM + 500, w.px_[w.shape[0] // 2] * RM + 500
    for k, (ax, ay, bx, by, hw, D) in enumerate(segs):
        m = hw * 1.5 + 2 + (7 if hw > 1.8 else 1.5) * curve; i0, i1 = np.searchsorted(ys, (min(ay, by) - m, max(ay, by) + m)); j0, j1 = np.searchsorted(xs, (min(ax, bx) - m, max(ax, bx) + m))
        if i1 - i0 < 2 or j1 - j0 < 2: continue
        q = (slice(i0, i1), slice(j0, j1)); ux, uy = bx - ax, by - ay; ln = math.hypot(ux, uy); x, y = X[q] - F(ax), Y[q] - F(ay)
        al = (x * F(ux) + y * F(uy)) / F(ln); pe = (y * F(ux) - x * F(uy)) / F(ln); t = np.clip(al / F(ln), 0, 1); d = np.hypot(al - t * F(ln), pe)
        W = min(drop(np.zeros(1), D, sc_, st)[1], hw); wid = hw * (.60 + .40 * np.sin(np.pi * np.clip(t * .86 + .07, 0, 1)) ** .6) * (1 + .22 * np.sin(al * F(2.1 / hw) + k)) if hw > 1.8 else hw * (.35 + .65 * np.sin(np.pi * np.clip(t * .9 + .05, 0, 1)) ** .5)
        f = .42 / max(W, .5) * spur; g = fbm(al, np.abs(pe) * F(.22) + F(40. * (k % 7)), f, 4, seed + 5, 1.0, mode='ridge', ppr=pu) - .5
        s = wid - d; u = np.clip(1 - s / F(W * .8), 0, 1); s = s + F(W) * (gul * g * u + .20 * sc[q] * (.3 + .7 * u)); c, _ = drop(s, D, sc_, st); c = np.maximum(c, 0)
        n = c > cut[q]; cut[q] = np.where(n, c, cut[q]); rel[q] = np.where(n, np.clip(c / F(D), 0, 1), rel[q]); sp[q] = np.where(n, g, sp[q])
    return w, cut / F(RM), rel, sp


def maze(seed=41):
    """Labirinto di fosse all'estremità ovest del canyon: lati di celle allungate in due direzioni, larghi vicino al canyon e sempre più sottili verso la pianura."""
    from scipy.spatial import Voronoi
    r = np.random.default_rng(seed); th = math.radians(24); ca, sa = math.cos(th), math.sin(th); g = [(i * 9.5 + (j % 2) * 3.8 + r.uniform(-3.3, 3.3), j * 6.6 + r.uniform(-2.2, 2.2)) for i in range(-7, 7) for j in range(-7, 8) if r.uniform() > .24]
    v = Voronoi(np.array(g)); out = []
    for i, j in v.ridge_vertices:
        if i < 0 or j < 0: continue
        (a, b), (c, d) = v.vertices[i], v.vertices[j]; ln = math.hypot(c - a, d - b)
        if ln > 26: continue
        p = [530 + a * ca + b * sa, 402 - a * sa + b * ca, 530 + c * ca + d * sa, 402 - c * sa + d * ca]; mx, my = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        near = math.exp(-(((mx - 541) / (30 if mx < 541 else 14)) ** 2 + ((my - 404) / 17) ** 2)); rnd = r.uniform(); keep = near * 2.2 + .08
        if rnd > keep or near < .06 or math.hypot(mx - 450, my - 520) < 124: continue
        hw = (.26 + 2.5 * near ** 1.7) * r.uniform(.50, 1.45); ex = min(.12, 1.2 / max(ln, .1)); dx, dy = (p[2] - p[0]) * ex, (p[3] - p[1]) * ex
        out.append((p[0] - dx, p[1] - dy, p[2] + dx, p[3] + dy, hw, min(hw * r.uniform(.50, .72), 1.25)))
    return out


def fossae(seed=43):
    """Fosse tettoniche: fasci di graben quasi paralleli, sottili e interrotti."""
    r = np.random.default_rng(seed); out = []
    for cx, cy, az, sl, sw, n, lm in ((452, 372, 32, 46, 19, 15, 34), (684, 436, 52, 30, 26, 13, 30), (640, 452, 66, 20, 14, 6, 22), (360, 604, 48, 34, 18, 8, 30), (560, 300, -12, 40, 14, 7, 30)):
        t = math.radians(az); u = (math.cos(t), -math.sin(t)); v = (math.sin(t), math.cos(t))
        for _ in range(n):
            a, b, l, da = r.normal(0, sl * .5), r.normal(0, sw * .55), lm * r.uniform(.4, 1.5), math.radians(r.normal(0, 5)); uu = (math.cos(t + da), -math.sin(t + da)); x, y = cx + a * u[0] + b * v[0], cy + a * u[1] + b * v[1]; hw = r.uniform(.28, .62)
            out.append((x - uu[0] * l / 2, y - uu[1] * l / 2, x + uu[0] * l / 2, y + uu[1] * l / 2, hw, hw * r.uniform(.35, .55)))
    return out


def soft(a, sig):
    """Sfocatura larga (sig in pixel) calcolata su una copia ridotta."""
    from scipy.ndimage import gaussian_filter
    k = max(1, int(sig / 2.5)); H, W = a.shape; h2, w2 = -(-H // k), -(-W // k); b = np.pad(a, ((0, h2 * k - H), (0, w2 * k - W)), mode='edge').reshape(h2, k, w2, k).mean((1, 3)); b = gaussian_filter(b, sig / k, mode='nearest', truncate=3)
    return b if k == 1 else upsample(np.pad(b, 1, mode='edge'), k, (H + 2 * k, W + 2 * k))[k - k // 2:H + k - k // 2, k - k // 2:W + k - k // 2]


def relief(vw):
    """Fase 1: altezze (raggi) e maschere geologiche."""
    U, V, ppr = vw.U, vw.V, vw.ppr; p = (vw.px_, vw.py_, vw.pz); G = {}
    def dots(c): return p[0] * F(c[0]) + p[1] * F(c[1]) + p[2] * F(c[2])
    def dist(c): return np.sqrt((p[0] - F(c[0])) ** 2 + (p[1] - F(c[1])) ** 2 + (p[2] - F(c[2])) ** 2)
    wu = fbm(U, V, 2.8, 8, 111, .85, ppr=ppr); wv = fbm(U, V, 2.8, 8, 112, .85, ppr=ppr); warp = fbm(U, V, 15, 5, 113, .75, ppr=ppr); wob = (wu, wv, 9, warp, 1.6)
    dO = dist(OLY)
    # --- altipiani craterizzati a sud, pianure lisce a nord e attorno ai vulcani
    south = sstep(-.02, .30, -V - .10 + .22 * wu - .12 * U)
    h = fbm(U, V, 2.0, 5, 121, .85, ppr=ppr) * F(.0016) + south * F(.0012); alb = np.zeros(vw.shape, F)
    def low(c):
        i = np.clip(np.searchsorted(-vw.sy, -c[:, 1]), 0, vw.shape[0] - 1); j = np.clip(np.searchsorted(vw.sx, c[:, 0]), 0, vw.shape[1] - 1); return .05 + .95 * south[i, j] * (1 - .9 * (dO[i, j] < SH))
    small_craters(vw, h, None, .105, .060, 15, keep=low, warp=warp, age=(.25, 1), ve=1.25, km=3390)
    h += fbm(U, V, 20, 9, 122, .95, ppr=ppr) * F(.0010) * (.25 + .75 * south); h += fbm(U, V, 9, 7, 123, .9, mode='ridge', ppr=ppr) * F(.0007) * (1 - south)
    h += np.maximum(fbm(U + .05 * wu, V * 1.7, 4.2, 3, 124, .9, mode='ridge', ppr=ppr) - .78, 0) * F(.0016) * (1 - south)          # creste di compressione delle pianure
    # --- vulcani minori
    for i, (vx, vy, r, rc) in enumerate(MONTES):
        c = at(vx, vy); w = Win.around(vw, c[0], c[1], r * 2.2, r * 2.2)
        if not w.ok: continue
        d = np.sqrt((w.px_ - F(c[0])) ** 2 + (w.py_ - F(c[1])) ** 2 + (w.pz - F(c[2])) ** 2); ee, nn = frame(c); an = np.arctan2(w.dot(nn), w.dot(ee)).astype(F); x = d / F(r) * (1 + .22 * wu[w.q] + .05 * warp[w.q])
        fl = polar(an + .35 * wu[w.q] + .10 * warp[w.q], d / F(r), 4, 3.6, 6, 130 + i, .95)
        up = np.clip(1 - x, 0, 1); h[w.q] += (up ** 1.15 * .017 * (r / .1) + (1 - sstep(.6, 1.5, x)) * .0006 * fl).astype(F)
        del d, an, x, fl, up; G['m%d' % i] = caldera(vw, h, c, rc, PITS[i], 300 + 50 * i, rough=.55)
    # --- il vulcano gigante: scudo con colate radiali e scarpata alla base
    e, n = frame(OLY); ang = np.arctan2(dots(n), dots(e)).astype(F); xo = dO / F(SH) * (1 + .13 * wu + .035 * warp); up = np.clip(1 - xo, 0, 1)
    ab = ang + .10 * wu + .02 * warp; flows = polar(ab, dO, 5, 13, 7, 141, .85); shield = 1 - sstep(.96, 1.05, xo)
    h = h * (1 - .8 * shield) + (up * .046 + .0062 * (1 - sstep(.955, 1.02, xo + .03 * flows))).astype(F); h += shield * F(.0019) * flows
    h += polar(ab, dO, 19, 16, 4, 142, .7, 'ridge') * sstep(-.1, .5, fbm(U, V, 9, 3, 145, ppr=ppr)) * shield * F(.00045)
    h += fbm(U, V, 30, 7, 146, 1.0, ppr=ppr) * shield * F(.0008)
    for j in range(2): h += sstep(-.12, .30, polar(ab + .02 * warp, dO, 7 + 4 * j, 3.2 + j, 4, 147 + j, 1.1)) * shield * F(.0007)           # fronti di colata sovrapposti
    aure = sstep(.1, .75, -np.cos(ang + F(.5)) + .3 * wu) * sstep(1.0, 1.06, xo) * np.exp(-np.maximum(xo - 1.02, 0) / .22) * sstep(-.35, .25, polar(ang, dO * 0 + 1, 1.2, 1, 3, 143, .7) + .15)
    h += aure * (polar(ang + .3 * wu, dO, 9, 30, 6, 144, .85, 'ridge') - .35).astype(F) * F(.0034)
    G['shield'], G['aure'], G['flows'], G['up'] = [t.astype(np.float16) for t in (shield, aure, flows, up)]; del aure, flows, up, xo, ang, ab
    G['oly'] = caldera(vw, h, OLY, CA, PITS_O, 8151, lev=.0385)
    # --- canyon: pareti a speroni e canaloni, frane; labirinto di fosse; graben tettonici
    segs = [(a, b, c, d, hw, min(dp * 2.75, hw * .33)) for a, b, c, d, hw, dp in CANYON]
    t = troughs(vw, segs, (505, 305, 770, 445), wob, 161)
    if t:
        w, cut, rel, sp = t; fl = sstep(.8, 1, rel); fu = fbm(w.U, w.V, 24, 7, 163, .8, ppr=ppr); hum = np.abs(fbm(w.U, w.V, 34, 6, 164, .8, ppr=ppr)); mes = sstep(.06, .40, fbm(w.U * 1.0, w.V * 2.2, 11, 5, 166, .8, ppr=ppr))
        h[w.q] -= cut - fl * (F(.0010) * fu + F(.0008) * hum + F(.0016) * mes); G['can'] = (w,) + tuple(t.astype(np.float16) for t in (rel, fl, sp, mes * fl)); del fu, hum, mes, fl, cut, rel, sp
    t = None; t = troughs(vw, maze(), (478, 352, 580, 450), (wu, wv, 5, warp, 1.0), 171, spur=1.3, curve=.6, gul=.16, sc_=1.3, st=.7)
    if t:
        w, cut, rel, sp = t; big = np.zeros(vw.shape, F)[w.q] if 'can' not in G else G['can'][0].put(G['can'][1], w.q[0], vw.shape[1])[:, w.q[1]]
        cut = cut * (1 - sstep(.1, .6, big)); h[w.q] -= cut - sstep(.85, 1, rel) * fbm(w.U, w.V, 40, 6, 172, .9, ppr=ppr) * F(.0006); G['lab'] = (w, (rel * (1 - sstep(.1, .6, big))).astype(np.float16)); del cut, rel, sp, big
    t = None; t = troughs(vw, fossae(), (230, 240, 770, 700), (wu, wv, 4, warp, .5), 181, spur=1.2, curve=1., gul=.08)
    if t: w, cut, rel, sp = t; h[w.q] -= cut * (1 - G['shield'][w.q]); del cut, rel, sp
    del t
    def kp(c):
        d = np.linalg.norm(c - OLY, axis=1); return np.where(d < CA * 1.05, .22, np.where(d < SH, .25, 1.))
    small_craters(vw, h, alb, .0065, .013, 16, warp=warp, age=(0, .8), bright=.0, ve=1.3, keep=kp, km=3390)
    # --- calotta polare con solchi a spirale
    w = Win.around(vw, POLE[0], POLE[1], .40, .40)
    if w.ok: rr, tro = polar_cap((w.px_, w.py_, w.pz), w.U, w.V, wu[w.q], warp[w.q], ppr); h[w.q] += (1 - sstep(.12, .27, rr)) * F(.006) - tro * (rr < .24) * F(.0013); del rr, tro
    for k, t in (('fine', fbm(U, V, 6, 9, 171, .55, ppr=ppr)), ('alb', alb), ('wu', wu), ('wv', wv), ('warp', warp)): G[k] = t.astype(np.float16)
    return h, G


def polar_cap(p, U, V, wu, warp, ppr):
    e2, n2 = frame(POLE); a, b, c = [p[0] * F(k[0]) + p[1] * F(k[1]) + p[2] * F(k[2]) for k in (e2, n2, POLE)]; rp = np.arctan2(np.sqrt(a * a + b * b), c); th = np.arctan2(b, a)
    rr = rp + .034 * wu + .008 * warp; spiral = np.sin(th * 2 + rp * 88 + 3.0 * wu + .8 * warp); return rr, sstep(.45, 1., spiral) * sstep(.03, .08, rp) * np.clip(.6 + 1.2 * fbm(U, V, 7, 3, 191, ppr=ppr), 0, 1)


def ground(vw, G, sl):
    """Fase 2, a strisce di righe: albedo del suolo (H×W×3) e nubi."""
    U, V, ppr = vw.U[sl], vw.V[sl], vw.ppr; p = (vw.px_[sl], vw.py_[sl], vw.pz[sl]); W = vw.shape[1]; shp = U.shape
    def dots(c): return p[0] * F(c[0]) + p[1] * F(c[1]) + p[2] * F(c[2])
    wu, wv, warp, fine, alb, shield, aure, flows, up = [G[k][sl].astype(F) for k in ('wu', 'wv', 'warp', 'fine', 'alb', 'shield', 'aure', 'flows', 'up')]
    # --- polvere chiara, regioni scure di basalto, strie del vento
    dk = np.zeros(shp, F)
    for dx, dy, ra, rb, rot, st in DARK:
        c = at(dx, dy); ee, nn = frame(c); a, b = dots(ee) + .09 * wu, dots(nn) + .07 * wv; r = math.radians(rot); a, b = a * F(math.cos(r)) + b * F(math.sin(r)), b * F(math.cos(r)) - a * F(math.sin(r)); q = np.exp(-.75 * ((a / F(ra)) ** 2 + (b / F(rb)) ** 2)); dk = dk + np.where(dots(c) > .05, q, 0) * F(st)
    wind = fbm(U * 1.2 + V * .55 + .16 * wu, V * 5 - U * 2.2 + .16 * wv, 3.4, 7, 172, .55, ppr=ppr / 5)
    dk = np.minimum(dk, 1.2); dk = sstep(.22, 1.12, dk + (.34 * fine + .55 * wind) * (.35 + .65 * sstep(.05, .5, dk)) + .30 * fbm(U, V, 2.2, 5, 176, .7, ppr=ppr)); dk *= 1 - .8 * shield
    mott = fbm(U, V, 2.4, 9, 173, .55, ppr=ppr)
    bright = np.array([.43, .222, .115], F); dusty = np.array([.52, .335, .205], F); basalt = np.array([.105, .066, .048], F); red = np.array([.33, .130, .058], F)
    t1 = np.clip(.42 + .75 * mott + .30 * wind, 0, 1)[..., None]; C = red * (1 - t1) + bright * t1; t2 = np.clip(.9 * fbm(U, V, 1.7, 8, 174, .6, ppr=ppr) + .18, 0, 1)[..., None]; C = C + (dusty - C) * t2 * .8
    C = C + (basalt * (1 + .5 * fine[..., None]) - C) * (dk * .9)[..., None]
    grain = fbm(U, V, 27, 7, 175, .35, ppr=ppr)
    C *= (1 + .10 * grain + .16 * shield * flows + .13 * shield * sstep(.0, .5, up) - .10 * aure)[..., None]
    rock, floor_, dust = np.array([.150, .078, .050], F), np.array([.235, .108, .060], F), np.array([.47, .270, .150], F)
    # --- canyon e labirinto: fondo scuro, roccia a strati nella rupe, detrito polveroso piu' chiaro
    if 'can' in G:
        w, rel, fl, sp, mes = G['can']; rel, fl, sp, mes = [w.put(t, sl, W) for t in (rel, fl, sp, mes)]; cliff = sstep(.03, .10, rel) * (1 - sstep(.34, .50, rel)); st = .5 + .5 * np.sin(rel * 46 + 5 * warp + 3 * wu)
        C = C + (floor_ * (.70 + .55 * fine + .35 * grain)[..., None] - C) * (fl * .80)[..., None]; C = C + (dust - C) * (mes * .30)[..., None]; C = C + (rock - C) * (cliff * (.30 + .38 * st))[..., None]; C *= (1 + .30 * sp * sstep(.1, .3, rel) * (1 - fl))[..., None]
    if 'lab' in G:
        w, rel = G['lab']; rel = w.put(rel, sl, W); C = C + (floor_ * 1.15 - C) * (sstep(.75, 1, rel) * .45)[..., None]; C = C + (rock - C) * (sstep(.03, .12, rel) * (1 - sstep(.35, .55, rel)) * .40)[..., None]
    C += alb[..., None] * np.array([.5, .28, .15], F)
    # --- caldere: fondi bruno-rossi di eta' diverse, rupe scura, lingue di polvere lungo i canaloni
    for k, g in [(k, G.get(k)) for k in ('oly', 'm0', 'm1', 'm2', 'm3', 'm4')]:
        if g is None: continue
        w, wall, fl, tint, sp, cut = g; i0, i1 = max(sl.start, w.q[0].start), min(sl.stop, w.q[0].stop)
        if i1 <= i0: continue
        qs = (slice(i0 - sl.start, i1 - sl.start), w.q[1]); ql = slice(i0 - w.q[0].start, i1 - w.q[0].start); wall, fl, tint, sp, cut = [t[ql] for t in (wall, fl, tint, sp, cut)]; c = C[qs]; f, gr, wp = fine[qs], grain[qs], warp[qs]
        tone_ = np.array([.84, 1.10, .62, .74, .92, .70, .46], F)[tint.astype(int)] * (1 + .55 * f + .22 * gr + .35 * mott[qs]); c = c + (np.array([.215, .090, .049], F) * tone_[..., None] - c) * (fl * (.86 if k == 'oly' else .60))[..., None]
        c = c + (rock * (1.0 + .5 * np.sin(sp * 9 + wp * 6))[..., None] - c) * (wall * (1 - fl) * .52)[..., None]; c = c * (1 + .42 * sp * (1 - fl) * cut)[..., None]; C[qs] = c
    # --- calotta polare e anello di dune scure
    rr, tro = polar_cap(p, U, V, wu, warp, ppr); ice = (1 - sstep(.225, .262, rr + .012 * fine)) * (1 - .62 * tro); ice = np.maximum(ice, .85 * (1 - sstep(.005, .035, np.abs(rr - .300) + .04 * fine)) * sstep(.05, .3, fine))
    dunes = np.exp(-((rr - .315) / .05) ** 2) * .55 * (1 - ice); C = C * (1 - dunes[..., None]) + basalt * dunes[..., None]; C = C + (np.array([.50, .475, .455], F) - C) * ice[..., None]
    # --- nubi di ghiaccio d'acqua: sui fianchi dei vulcani, verso il polo e al lembo
    X, Y = 500 + p[0] * F(RM), 500 - p[1] * F(RM); xc = np.sqrt((p[0] - F(OLY[0])) ** 2 + (p[1] - F(OLY[1])) ** 2 + (p[2] - F(OLY[2])) ** 2) / F(CA)
    cl = fbm(U * 1.2 + .22 * wu, V * 2.0 + .22 * wv, 3.2, 8, 181, .62, ppr=ppr); oro = np.zeros(shp, F)
    for vx, vy, r in [(604, 497, .10), (584, 566, .10), (553, 634, .11), (372, 352, .09)]:
        d = np.sqrt((X - vx + 10) ** 2 / 1.5 + (Y - vy + 3) ** 2) / (RM * r); oro = np.maximum(oro, np.exp(-(d / .95) ** 2) * .9 * (1 - np.exp(-(((X - vx) ** 2 + (Y - vy) ** 2) / (RM * r * .42) ** 2) ** 2)))
    far = np.sqrt((X - 372) ** 2 / 2.2 + (Y - 470) ** 2) / 26; oro = np.maximum(oro, np.exp(-far ** 2) * .4)
    belt = sstep(.50, .86, V + .10 * wu) * .55 + sstep(.85, 1.35, np.sqrt(U * U + V * V)) * .6
    fil = np.clip(.5 + 1.5 * cl, 0, 1.3) * (.65 + .5 * fbm(U + V * .4, V * 3.2, 16, 5, 182, .5, ppr=ppr / 3))
    return C.astype(F), (np.clip(oro * .55 * fil + belt * np.clip(cl * 1.6 - .12, 0, 1) * fil, 0, .75) * sstep(1.0, 1.6, xc)).astype(F)


def normals(vw, h):
    """mu0 (coseno col Sole) e mu (coseno con la camera), a strisce per non riempire la memoria."""
    H = h.shape[0]; g = F(vw.ppr); mu0, mu = np.empty(h.shape, F), np.empty(h.shape, F)
    for i in range(0, H, 512):
        a, b = max(i - 1, 0), min(i + 513, H); q = slice(i - a, min(i + 512, H) - a); sl = slice(i, min(i + 512, H)); hy, hx = [t[q] * g for t in np.gradient(h[a:b])]; hy = -hy; X, Y, Z = vw.px_[sl], vw.py_[sl], vw.pz[sl]
        dot = hx * X + hy * Y; nx, ny, nz = X - (hx - dot * X), Y - (hy - dot * Y), Z + dot * Z; k = 1 / np.sqrt(nx * nx + ny * ny + nz * nz)
        mu0[sl] = (nx * F(L[0]) + ny * F(L[1]) + nz * F(L[2])) * k; mu[sl] = np.clip(nz * k, .02, 1)
    return mu0, mu


def mars(vw):
    vw.X = vw.Y = None; h, G = relief(vw); ppr = vw.ppr; H, W = vw.shape
    # --- luce: Minnaert, ombre ammorbidite dal pulviscolo; il cielo polveroso rischiara le ombre meno dove il terreno è incassato
    occ = np.ones(vw.shape, F)
    for sg, k in ((.034, .85), (.007, .60)):
        d = soft(h, sg * ppr); d -= h; np.maximum(d, 0, out=d); d *= F(k / sg); occ *= 1 / (1 + d * (1 + d)); del d
    mu0, mu = normals(vw, h); I = np.clip(mu0, 0, 1) ** F(.86) * mu ** F(-.10); del mu0
    h += 1; h *= h; h -= vw.r2; cov = np.clip(h * F(ppr * .5) + F(.5), 0, 1); h = np.where(h > 0, np.sqrt(np.maximum(h, 0)), F(-1)); I *= shadows(vw, h, L); del h
    col = np.empty(vw.shape + (3,), F); cloud = np.empty(vw.shape, F);
    strips = [slice(i, min(i + 512, H)) for i in range(0, H, 512)]
    for sl in strips: col[sl], cloud[sl] = ground(vw, G, sl)
    G.clear(); vw.U = vw.V = None; low = [soft(col[..., k] * I, .022 * ppr) for k in range(3)]                                    # luce rimbalzata dalle pareti illuminate
    for sl in strips:
        C = col[sl]; pz = vw.pz[sl]; sd = vw.px_[sl] * F(L[0]) + vw.py_[sl] * F(L[1]) + pz * F(L[2]); day = np.clip(sd * .85 + .15, 0, 1) * sstep(-.20, .24, sd); oc = occ[sl]
        sky = .085 * day ** .6 * oc * (.45 + .55 * np.clip(mu[sl] / np.maximum(pz, .15), 0, 1.15)); bou = (1 - oc) * F(1.35)
        c = C * (I[sl][..., None] * np.array([1.62, 1.56, 1.50], F) + sky[..., None] * np.array([1.0, .80, .66], F) + np.stack([t[sl] for t in low], -1) * bou[..., None]) + np.array([.0006, .0008, .0022], F) + C * (F(.004) + F(.010) * pz)[..., None] * np.array([.85, .92, 1.1], F)      # la notte resta appena leggibile
        cd = cloud[sl]; lum = np.clip(sd, 0, 1) ** .8; c = c * (1 - .55 * cd[..., None]) + (cd * lum * .62)[..., None] * np.array([.90, .93, 1.0], F)
        # --- foschia al lembo
        lz = np.sqrt(np.clip(1 - vw.r2[sl], 0, 1)); hz = np.clip(.62 * (1 - lz) ** 3.4, 0, .6) * day ** .7
        col[sl] = c * (1 - .75 * hz[..., None]) + hz[..., None] * np.array([.62, .55, .52], F)
    vw.px_ = vw.py_ = vw.pz = vw.r2 = None; return col, cov


def image(x, y, w, px):
    sky = stars(x, y, w, px, 17, base=(.00082, .00082, .00181)); g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid((x + g * w - 500) / RM, (500 - y - g * w) / RM); r = np.hypot(X, Y)
    day = np.clip((X * L[0] + Y * L[1]) / np.maximum(r, 1e-3) + .12, 0, 1); out = np.exp(-np.maximum(r - 1, 0) / .0065) * .20 + np.exp(-np.maximum(r - 1, 0) / .022) * .022
    sky = sky + (out * day * (r > .96))[..., None] * np.array([.60, .62, .74])
    sky = sky.astype(F); del X, Y, r, day, out; vw = View(x, y, w, px, 2, pad=.12)
    if vw.ok: sky = vw.compose(*mars(vw), sky)
    return tone(sky, 1.08) ** 1.05


if __name__ == '__main__':
    zl.main(17, image=image, details=[(450, 520, 240)])
