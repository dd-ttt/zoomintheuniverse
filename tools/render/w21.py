"""21 — Fiocco di neve: dendrite stellare in ghiaccio vero (numpy puro), come nelle macrofotografie di K. Libbrecht.
1) cristallo(): il disegno del cristallo. Tutto cresce con le regole vere: solo facce a 60°, rami laterali che partono dalle
   sei punte e si fermano quando ne incontrano un altro, dentini sui rami, larghezze che cambiano insieme su tutti i bracci
   (stessa storia di temperatura e umidità). Ogni pezzo è un esagono allungato, quindi è nitido a qualunque ingrandimento.
2) rilievo(): lo spessore del ghiaccio: spigolo sottile, nervature, costole di crescita, orlo, brina.
3) piastra(): la piastra centrale a settori: gradini di crescita interrotti e sfalsati fra un settore e l'altro, conche irregolari
   a terrazze, strie a ventaglio, brina; oggetti(): file di cavità lungo le nervature, fossette esagonali, bollicine, goccioline.
4) ghiaccio(): il ghiaccio è trasparente; ogni pendenza devia la luce verso un punto diverso di un'illuminazione da studio
   (luci()): dove è piatto si vede lo sfondo, sui bordi ripidi restano una linea scura e una chiara."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.sparse import csr_matrix
import zl

ROT = math.radians(90 - 7)                    # primo braccio quasi verticale
C30 = math.cos(math.pi / 6)
_G = np.random.default_rng(2121).random((256, 256)).astype(np.float32) * 2 - 1
smooth = zl.smooth


# ---------------------------------------------------------------- strumenti: tutto è separabile (righe × colonne), quindi veloce
def _pesi(u, n):
    """Matrice sparsa dei pesi B-spline cubici per le posizioni u (in celle) su n nodi periodici."""
    i = np.floor(u).astype(np.int64); f = u - i; g = 1 - f
    w = np.stack([g ** 3 / 6, (4 - 6 * f * f + 3 * f ** 3) / 6, (4 - 6 * g * g + 3 * g ** 3) / 6, f ** 3 / 6], 1)
    j = (i[:, None] + np.arange(-1, 3)) % n
    return csr_matrix((w.ravel().astype(np.float32), j.ravel(), np.arange(0, 4 * len(u) + 1, 4)), (len(u), n))


class Griglia:
    """Un pezzo di immagine: ascisse gx e ordinate gy (y verso l'alto, origine al centro del fiocco)."""
    def __init__(s, gx, gy): s.gx, s.gy = np.asarray(gx, np.float64), np.asarray(gy, np.float64)

    def xy(s): return np.meshgrid(s.gx.astype(np.float32), s.gy.astype(np.float32))

    def noise(s, f, seed=0):                  # rumore morbido -1..1
        A = _pesi(s.gy * f + seed * 17.31, 256) @ _G
        return (_pesi(s.gx * f + seed * 9.77, 256) @ A.T).T

    def fbm(s, f, n=4, seed=0): return sum(s.noise(f * 2.03 ** k, seed + k) * .5 ** k for k in range(n))


def smax(a, b, k):                            # massimo con lo spigolo arrotondato (raggio circa k)
    h = np.maximum(k - np.abs(a - b), 0); return np.maximum(a, b) + h * h / (4 * k)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0); return np.minimum(a, b) - h * h / (4 * k)


# ---------------------------------------------------------------- 1. il disegno del cristallo
R_ARM, R_SET, W_SET = 357.0, 117.0, 53.0      # punta dei bracci; punta e mezza larghezza dei sei settori della piastra
LARGHI = ((150, 172, 1.20), (204, 232, 1.40), (262, 286, 1.25), (322, 400, 1.55))      # tempi in cui il cristallo cresceva in larghezza
_C = None


class Ramo:
    """Asse da (ox, oy) nella direzione (ux, uy); pezzi = [(inizio, fine, mezza larghezza)] esagoni allungati."""
    def __init__(s, o, a, pezzi, tipo, cresta, T0=0., v=0., stacco=0., costole=0.):
        s.ox, s.oy = o; s.a = a; s.ux, s.uy = math.cos(a), math.sin(a); s.pezzi = pezzi; s.tipo = tipo; s.cresta = cresta; s.T0, s.v = T0, v
        s.stacco, s.costole = stacco, costole; s.misura()

    def misura(s):
        s.l = max(p[1] for p in s.pezzi); s.w = max(p[2] for p in s.pezzi); a = min(p[0] for p in s.pezzi); m = (a + s.l) / 2
        s.cx, s.cy, s.r = s.ox + s.ux * m, s.oy + s.uy * m, math.hypot((s.l - a) / 2, s.w)


class Folla:
    """Tutti i pezzi già posati, per sapere quanto posto resta."""
    def __init__(s): s.A = np.zeros((20000, 8)); s.n = 0

    def posa(s, r, i):
        for a, b, w in r.pezzi: s.A[s.n] = r.ox, r.oy, r.ux, r.uy, a, b, w, i; s.n += 1

    def distanza(s, px, py, escludi):
        A = s.A[:s.n]; m = (A[:, 4] + A[:, 5]) / 2; cx, cy = A[:, 0] + A[:, 2] * m, A[:, 1] + A[:, 3] * m
        k = np.hypot(cx - px.mean(), cy - py.mean()) < (A[:, 5] - A[:, 4]) / 2 + A[:, 6] + np.ptp(px) + np.ptp(py) + 20
        for e in escludi: k &= A[:, 7] != e
        A = A[k]
        if not len(A): return np.full(len(px), 99.)
        x, y = px[:, None] - A[:, 0], py[:, None] - A[:, 1]; u = x * A[:, 2] + y * A[:, 3]; t = np.abs(y * A[:, 2] - x * A[:, 3])
        return np.maximum(t - A[:, 6], np.maximum(u - A[:, 5], A[:, 4] - u) * C30 + t * .5).min(1)


def cristallo():
    """Elenco dei rami di tutto il fiocco."""
    global _C
    if _C is not None: return _C
    R, F = [], Folla(); rng = np.random.default_rng(2112)

    def metti(r): R.append(r); F.posa(r, len(R) - 1); return len(R) - 1

    def arriva(o, a, l0, l, w, vuoto, escludi):      # fin dove può crescere prima di incontrare un altro ramo
        q = np.arange(l0, l + .5, .5)
        if len(q) < 2: return 0
        d = F.distanza(o[0] + q * math.cos(a), o[1] + q * math.sin(a), escludi); k = np.flatnonzero(d < w + vuoto); return l if not len(k) else q[k[0]] - .5

    bracci = [(ROT + j * math.pi / 3 + math.radians(rng.normal(0, .25)), R_ARM * (1 + rng.normal(0, .010))) for j in range(6)]
    for a, L in bracci: metti(Ramo((0, 0), a, [(-20, R_SET * (1 + rng.normal(0, .009)), W_SET + rng.uniform(-1, 4))], 0, None))
    idb = []
    for a, L in bracci:
        q = lambda: rng.normal(0, 1.2)
        p = [(-5, L - 2, 3.3), (60, 176 + q(), 5.0), (204 + q(), 236 + q(), 4.6), (258 + q(), 292 + q(), 4.4), (L - 47 + q(), L - 5, 5.4), (L - 35 + q(), L, 6.9 + .2 * q()), (L - 22 + q(), L - .7, 8.0 + .3 * q())]
        idb.append(metti(Ramo((0, 0), a, p, 1, (.23, 1.0, 14, L - 1), 0, 1., 0, 1.)))
    # storia comune: dove e con quanto vigore nascono i rami laterali
    s, sto = 124.0, []; vig = (.97, 1, .52, .95, .88, 1, .45, .93, 1, .84, .55, 1, .92, 1, .7, 1, .9, 1)
    while s < R_ARM - 11: sto.append((s, vig[len(sto) % len(vig)])); s += rng.uniform(12.0, 16.0) * (1 - .42 * smooth(230, 335, s))
    lati = []
    for k, (s0, vg) in enumerate(sto):
        for j, (a, L) in enumerate(bracci):
            for lato in (1, -1):
                if rng.random() < .05: continue
                sk = s0 + rng.normal(0, .7) + (1.2 if lato > 0 else -1.2) * math.sin(k * 2.3); an = a + lato * (math.pi / 3 + math.radians(rng.normal(0, .3)))
                o = (sk * math.cos(a), sk * math.sin(a)); l0 = min(.90 * (sk - 8), .56 * (L - sk) + 8) * vg; l = l0 * rng.uniform(.88, 1.08); w = rng.uniform(2.0, 2.6)
                l = arriva(o, an, 9, l, w + 1.2, 1.6, (idb[j], j))
                if l < 8: continue
                v = max(1.1, (L - sk) / l0); pz = [(0, l, w)]
                for ta, tb, f in LARGHI:              # si allarga negli stessi momenti di tutti gli altri
                    qa, qb = max(7, (ta - sk) / v), min(l, (tb - sk) / v)
                    if tb > 390 or qb > l - 5: qa, qb = min(qa, l - 9), l
                    if qb - qa < 5 or qa < 5: continue
                    f = w * f * rng.uniform(.92, 1.15); g = np.linspace(qa + 1, qb - 1, 9); d = F.distanza(o[0] + g * math.cos(an), o[1] + g * math.sin(an), (idb[j], j)).min(); f = min(f, d - 1.3)
                    if f > w * 1.06:
                        pz.append((qa, qb, f))
                        if tb > 390: pz += [(qa - 5, qb, w + .55 * (f - w)), (qa + .45 * (qb - qa), qb - .6, f * 1.13)]      # la punta si apre a foglia
                r = Ramo(o, an, pz, 2, (.19 * rng.uniform(.35, 1.2), rng.uniform(.5, .95), 1, l - rng.uniform(1.5, 6)), sk, v, 5.5, .8); lati.append((metti(r), j, k, lato, l, w))
    for i, j, k, lato, l, w in lati:                 # dentini sui rami laterali: sempre paralleli agli altri assi
        g = np.random.default_rng(900 + k); r = R[i]; gg = [np.random.default_rng((900 + k, z)) for z in (1, 2)]
        for sd in (1, -1):
            fuori = sd == -lato; g = gg[fuori]; q = 5.0 + g.uniform(0, 2); mx = g.uniform(8.5, 14.5); fr, fa = g.uniform(.10, .22), g.uniform(0, 6)
            while q < l - 3.2:
                wt = g.uniform(1.2, 2.2); e = min(2.5 + .6 * q, 3.6 + .58 * (l - q), mx * (.8 + .35 * math.sin(fr * q + fa)) * g.uniform(.85, 1.1)) * (1 if fuori else .85) * rng.uniform(.92, 1.06); salta = g.random() < .04
                qq = q + rng.normal(0, .15); o = (r.ox + r.ux * qq, r.oy + r.uy * qq); an = r.a + sd * (math.pi / 3 + math.radians(rng.normal(0, .3)))
                q += (2 * wt + g.uniform(.25, .9)) / C30
                if salta: continue
                e = arriva(o, an, w + 1.6, e, wt, .7, (i, len(R) - 1))
                if e * C30 < max(p[2] for p in r.pezzi if p[0] - 1 < qq + e * .5 < p[1] + 2) + g.uniform(.7, 1.5): continue      # troppo corto: resta una faccia dritta
                metti(Ramo(o, an, [(0, e, wt)], 3, (.05, .30, .5, e - .6), 0, 0))
    for j, (a, L) in enumerate(bracci):              # dentini sul braccio, fra un ramo e l'altro
        for lato in (1, -1):
            g = np.random.default_rng(50); q = 116.0
            while q < L - 8:
                e = g.uniform(8.0, 13.5) * min(1, .6 + (L - q) / 80); wt = g.uniform(1.0, 1.6); qq = q + rng.normal(0, .2); o = (qq * math.cos(a), qq * math.sin(a)); an = a + lato * math.pi / 3
                q += (2 * wt + g.uniform(.3, 1.1)) / C30; e = arriva(o, an, 6.2, e, wt, .6, (idb[j], j, len(R) - 1))
                if e > 6.6: metti(Ramo(o, an, [(0, e, wt)], 3, (.05, .30, 2, e - .6), 0, 0))
    g = np.random.default_rng(6)
    for r in R: r.inc = g.normal(0, .055, 2); r.pen = g.uniform(-.012, .045) if r.tipo < 3 else 0
    _C = R, np.array([(r.cx, r.cy, r.r) for r in R]); return _C


# ---------------------------------------------------------------- 2. rilievo dei bracci
def _storia():
    """Costole di crescita: spessore in funzione del tempo T (uguale per tutti i rami, come nei cristalli veri)."""
    g = np.random.default_rng(31); t = np.arange(0, 420, 1 / 32); h = np.zeros_like(t)
    for c in np.cumsum(g.uniform(4, 13, 60)) + 6: w = g.uniform(.9, 3.2); h += g.uniform(-.6, 1) * .11 * w ** .6 * np.exp(-((t - c) / w) ** 2)
    return h.astype(np.float32)


COSTOLE = _storia()


def rilievo(X, Y):
    """Spessore del ghiaccio dei rami, distanza dal bordo (negativa dentro), inclinazione della faccia più vicina."""
    R, B = cristallo(); D_, dm_, H_, K_, ix_, iy_ = np.zeros((6,) + X.shape, np.float32); D_ += 9; dm_ += 9; vx, vy = X[0], -Y[:, 0]
    q = B[:, 2] + 2; I = np.stack([np.searchsorted(vx, B[:, 0] - q), np.searchsorted(vx, B[:, 0] + q), np.searchsorted(vy, -B[:, 1] - q), np.searchsorted(vy, q - B[:, 1])], 1)
    for i in np.flatnonzero((I[:, 1] - I[:, 0] > 1) & (I[:, 3] - I[:, 2] > 1)):
        w = np.s_[I[i, 2]:I[i, 3], I[i, 0]:I[i, 1]]; D, dm, H, K, ix, iy = (v[w] for v in (D_, dm_, H_, K_, ix_, iy_))
        r = R[i]; x, y = X[w] - r.ox, Y[w] - r.oy; u = x * r.ux + y * r.uy; t = np.abs(y * r.ux - x * r.uy); d = None; k = .5; t2 = t * .5
        if r.tipo == 0: t2 = np.sqrt(t * t + 9) * .5
        if r.tipo == 0: k = 3.
        for a, b, w in r.pezzi:
            e = smax(t - w, np.maximum(u - b, a - u) * C30 + t2, k); d = e if d is None else smin(d, e, .5)
        if d.min() > 3: continue
        D[...] = smin(D, d, .65)
        if r.tipo < 3: m = d < dm; dm[m] = d[m]; ix[m] = r.inc[0]; iy[m] = r.inc[1]
        if r.tipo == 0: continue
        dentro = np.clip(-d, 0, None); h = r.pen * np.maximum(5 - t, 0) * smooth(0, 1.2, dentro) * (smooth(4, 10, u) if r.tipo == 2 else smooth(98, 118, u) if r.tipo == 1 else 1)
        am, wr, sa, sb = r.cresta; ww = wr * (.62 + .38 * np.clip((sb - u) / 30, 0, 1)); f = smooth(sa, sa + 5, u) * smooth(sb, sb - 4, u)
        if r.tipo == 1: f = f * (.45 * smooth(38, 84, u) + .55 * smooth(84, 106, u)); ww = ww * (.45 + .55 * smooth(20, 110, u))
        z = t / ww; z6 = z * z * z; h = h + am * f * np.exp(-z6 * z6 * .7)
        if r.tipo == 1: h = h - .22 * am * f * np.exp(-((z - 2.0) / .5) ** 2) * smooth(100, 125, u)
        if r.costole:
            T = r.T0 + r.v * (u + .577 * t); q = np.clip(T * 32, 0, len(COSTOLE) - 2); j = q.astype(np.int32); q = q - j; c = COSTOLE[j] * (1 - q) + COSTOLE[j + 1] * q
            K += r.costole * c * smooth(.2, 1.3, dentro) * smooth(r.stacco, r.stacco + 2, u) * (smooth(100, 116, u) if r.tipo == 1 else 1)
        H[...] = np.maximum(H, h)
    return H_ + K_, D_, ix_, iy_


# ---------------------------------------------------------------- 3. piastra centrale
def _caso(seme, n, *lim):
    r = np.random.default_rng(seme); return [tuple(r.uniform(a, b) for a, b in lim) for _ in range(n)]


T30 = math.tan(math.pi / 6); _D = None


def disegno():
    """La storia della piastra: gradini di crescita e conche. Stessi tempi nei sei settori, ma ogni settore ha i suoi incidenti."""
    global _D
    if _D is not None: return _D
    g = np.random.default_rng(2024); U = g.uniform; a, L = 17.5, []
    while a < 97.5:
        w = U(.10, .34); forte = g.random() < .36; molle = g.random() < .22 and a > 27                 # molle: è sulla faccia di sotto, un po' fuori fuoco
        am = (U(.065, .125) if forte else U(.020, .060)) * (1.5 if molle else 1); w = w + (U(.4, 1.0) if molle else 0)
        k = .22 + .78 * smooth(15, 34, a); am *= k; w *= .5 + .5 * k                          # vicino al cuore tutto è più fine e più calmo
        n = lambda lo, hi: U(lo, hi, 6).astype(np.float32); c = g.random(6) < (.92 if forte else .66); s1 = np.where(g.random(6) < (.80 if forte else .35), -1.4, n(-1, .35)); s2 = np.where(g.random(6) < (.80 if forte else .35), 1.4, np.maximum(s1 + .3, n(-.2, 1)))
        L.append(dict(a=a + n(-.45, .45) + (g.random(6) < .2) * n(-1.4, 1.4), am=am * n(.45, 1.25) * c, w=w * n(.8, 1.3), su=1 if g.random() < .62 else -1, dec=U(1.6, 7), s1=s1.astype(np.float32), s2=s2.astype(np.float32), f1=n(.12, .6), f2=n(.12, .6),
                      qj=n(-.8, .8) * a * T30, gj=n(-1, 1) * np.where(g.random(6) < .4, .9, .12).astype(np.float32), ti=(n(-.7, .7) + g.uniform(-1, 1)) * (.11 if forte else .05) * c, vuoto=(U(.6, .9) if forte else U(.3, .75))))
        a += U(.4, 1.4) if g.random() < .64 else U(2.2, 5.6)
    C = []                                    # conche: ogni epoca ha la sua forma, ripetuta nei sei settori e a specchio sull'asse, mai identica
    for a0, b0, f, am, pres in ((46.5, 29.5, 0, .10, .92), (69.5, 54.5, 1, .055, .84), (80, 75.5, 2, .055, .5), (92, 83.5, 1, .042, .62)):
        base = dict(z0=U(.02, .10), z1=U(.80, .93), e0=U(.45, .9), e1=U(.9, 1.5), cu=U(.7, 1), m=U(2.5, 4), dt=np.cumsum(U(.8, 2.6, 5)) + .3)
        for k in range(6):
            a = a0 + U(-1, 1)
            for lato in ((0,) if f == 0 else (-1, 1)):
                if g.random() > pres: continue
                lat = a * T30; C.append(dict(k=k, f=f, a=a + U(-.4, .4), b=b0 + U(-1.6, 1.6), lato=lato, q0=U(-.08, .08) * lat if f == 0 else U(-.5, .5) * lat, m=base['m'] + U(-.6, 1.2), z0=(base['z0'] + U(-.03, .05)) * lat, z1=(base['z1'] + U(-.08, .04)) * lat,
                              e0=base['e0'] * U(.8, 1.25), e1=base['e1'] * U(.8, 1.25), cu=base['cu'] * U(.8, 1.2), inc=U(-.2, .2), lar=U(.25, .6) * lat, am=am * U(.5, 1.35), w=U(.13, .34), ti=U(-.13, .10), seme=len(C),
                              terr=[(x + U(-.25, .25), U(.010, .045), U(.10, .28)) for x in base['dt'][:int(g.integers(2, 6))]], R=(a + b0) / 2 + 14))
    for c in C: c['no'] = (c['e0'] + c['e1']) ** (c['e0'] + c['e1']) / c['e0'] ** c['e0'] / c['e1'] ** c['e1']
    _D = L, C; return _D


def trama(F, s, ket, ff, fs, seme):
    """Rumore stirato lungo le facce: le fasce di crescita, mai larghe uguali."""
    return map_coordinates(_G, [F * ff + seme * 7.3 + ket * 41.7, s * fs + seme * 13.1 + ket * 29.3], order=3, prefilter=False, mode='grid-wrap')


def piastra(G, X, Y):
    """Rilievo della piastra (r < 130), distanza esagonale dal centro e trasparenza relativa. Le facce sono dritte, gli angoli vivi."""
    L, C = disegno(); wx = X + .28 * G.noise(.021, 60) + .05 * G.noise(.10, 61); wy = Y + .28 * G.noise(.021, 62) + .05 * G.noise(.10, 63)
    r = np.sqrt(wx * wx + wy * wy) + 1e-4; th = np.arctan2(wy, wx) - ROT; ket = np.floor(th / (math.pi / 3)).astype(np.int32) % 6; fi = th - (np.floor(th / (math.pi / 3)) + .5) * (math.pi / 3)
    p, q = r * np.cos(fi), r * np.sin(fi); aq = np.abs(q); m = np.maximum((p * T30 - aq) * C30, 0); s = q / (p * T30 + .3); u = p * C30 + aq * .5        # p: verso la faccia; m: distanza dal raggio; u: lungo il raggio
    ks = np.unique(ket); di = (lambda v: v[ks[0]]) if len(ks) == 1 else (lambda v: v[ket])
    # il fronte di crescita non è sempre dritto: a volte gli angoli corrono avanti, a volte restano indietro
    s2 = s * s; s4 = s2 * s2; al = .050 * np.exp(-((p - 40) / 9) ** 2) - .022 * np.exp(-((p - 60) / 6) ** 2) + .045 * np.exp(-((p - 76) / 7) ** 2) - .012 * np.exp(-((p - 27) / 5) ** 2)
    F = p * (1 + al * s4 * di(np.array([1.2, .7, 1.0, .5, 1.35, .85], np.float32))) + .16 * G.noise(.045, 64); lo, hi = float(F.min()), float(F.max())
    h = np.zeros_like(r); ti = np.zeros_like(r)
    if hi > 16:                               # fasce di crescita sfumate e gradini fittissimi, a chiazze
        x = smooth(.5, 5, m) * smooth(17, 30, p); b1, b2, b3 = trama(F, s, ket, .30, 1.3, 1), trama(F, s, ket, .95, 2.1, 2), trama(F, s, ket, 3.1, 1.6, 3); y = np.clip(.35 + 1.5 * G.noise(.035, 65), 0, 1.2)
        h += x * ((.09 + .12 * np.clip(2 * G.noise(.024, 66), 0, 1)) * b1 + .034 * y * b2 + .0085 * np.clip(1.1 - y, 0, 1) * b3); ti += x * (.20 * b1 + .11 * b2 * y + .045 * b3 + di(np.array([.03, -.12, .10, -.05, .13, -.09], np.float32)))
    for j, l in enumerate(L):
        if l['a'].min() - 3 > hi or l['a'].max() + 5 * l['dec'] + 3 < lo and l['su'] > 0 or l['a'].max() + 3 < lo and l['su'] < 0 or l['a'].min() - 5 * l['dec'] - 3 > hi: continue
        gj = di(l['gj']); g = F - di(l['a']) - gj * np.clip((q - di(l['qj'])) / (.6 * np.abs(gj) + .1) + .5, 0, 1); g = g * l['su']; w = di(l['w'])
        f = smooth(0, 1, (s - di(l['s1'])) / di(l['f1'])) * smooth(0, 1, (di(l['s2']) - s) / di(l['f2'])) * np.clip(l['vuoto'] + 1.5 * G.noise(.040, 80 + j) + .5 * G.noise(.17, 81 + j), 0, 1.2) * smooth(0, .4, m)
        pr = .5 * (1 + np.tanh(g / w)) * np.exp(-np.maximum(g, 0) / l['dec']); h += di(l['am']) * f * pr; ti += di(l['ti']) * f * pr
    for c in C:
        if c['k'] not in ks: continue
        o = c['seme']; e = F - c['a'] - .5 * G.noise(.05, 300 + o); n1, n2 = 1.9 * G.noise(.055, 330 + o) + .6 * G.noise(.19, 331 + o) + .14 * G.noise(.7, 332 + o), 1.5 * G.noise(.07, 360 + o)
        lat = c['a'] * T30; z = q * (c['lato'] or 1)
        if c['f'] == 0: d = smax(smax(e, c['b'] + c['cu'] * 13 * np.abs((q - c['q0']) / lat) ** 1.7 + c['inc'] * (q - c['q0']) * .4 - p + n1, .5), (c['m'] - m) + n2, .8)                  # lingua: fuori dritta, dentro curva
        elif c['f'] == 1:                                                                                # lobo storto, a destra o a sinistra dell'asse: un capo a punta, l'altro tondo
            x = np.clip((z - c['z0']) / (c['z1'] - c['z0']), 1e-4, 1 - 1e-4); d = smax(e, c['a'] - (c['a'] - c['b']) * c['no'] * x ** c['e0'] * (1 - x) ** c['e1'] * (1 + .30 * n1) + .5 * n2 * x * (1 - x) - p, .4); d = smax(d, np.maximum(c['z0'] - z, z - c['z1']) + .2, .5)
        else: d = smax(e, c['a'] - (c['a'] - c['b']) * .62 * np.clip(1 - ((q - c['q0']) / c['lar']) ** 2, -3, 1) * (1 + .5 * n1) - p, .25); d = smax(d, 1.5 - m, .4)                          # scheggia sottile lungo la faccia
        if len(ks) > 1: d = np.where(ket == c['k'], d, 9)
        if d.min() > 1.5: continue
        v = np.clip(.50 + 1.7 * G.noise(.040, 390 + o), .04, 1.2); w = c['w'] * np.clip(1 + 1.6 * G.noise(.06, 420 + o), .55, 3); de = np.exp(np.minimum(d, 0) / 7)
        x = .5 * (1 - np.tanh(d / w)); h -= c['am'] * v * x * (.35 + .65 * de); ti += c['ti'] * x * (.45 + .55 * de)
        for i, (dd, am, w) in enumerate(c['terr']):                                              # terrazze dentro la conca, interrotte
            vv = np.clip(.15 + 1.8 * G.noise(.050, 450 + 5 * o + i), 0, 1.1); g = -d - dd; x = .5 * (1 + np.tanh(g / w)) * np.exp(-np.maximum(g, 0) / 2.5); h -= am * vv * x; ti += .3 * c['ti'] * vv * x
    # le sei nervature: un filo dritto e tagliente, mai uguale; ai lati un pendio basso che finisce in modo irregolare
    kr = np.round(th / (math.pi / 3)).astype(np.int32) % 6; j = kr if len(np.unique(kr)) > 1 else int(kr.flat[0]); n = lambda f, z: G.noise(f, z)
    la = np.array([1, .75, 1.15, .85, 1.05, .7], np.float32)[j]; v = np.clip(.80 + .9 * n(.045, 70), .25, 1.3); l = (.13 + .0016 * np.clip(u, 0, 110)) * (1 + .5 * n(.12, 71)); f = (.16 + .84 * smooth(13.5, 25, u)) * smooth(3, 9, u) * (1 - smooth(92, 110, u))
    z = (m / l) ** 2; h += f * la * v * (.10 + .14 * smooth(25, 90, u)) * np.exp(-z * z)
    fl = (.7 + .022 * u) * (1 + 1.1 * n(.07, 72)) + .35 * n(.33, 73); h += smooth(17, 34, u) * (1 - smooth(95, 112, u)) * .055 * np.clip(.6 + 1.3 * n(.05, 74), 0, 1.3) * .5 * (1 - np.tanh((m - fl) / (.16 + .1 * n(.1, 75))))
    ti += .10 * f * np.exp(-(m / 5) ** 2) * n(.06, 76)
    # il cuore: un piccolo esagono vero, con gli angoli vivi, e dentro un secondo appena accennato
    for a, am, w, z in ((12.9, .042, .13, 1), (12.1, -.014, .09, 2), (7.4, .022, .10, 3), (4.1, -.007, .09, 4)):
        if lo > a + 14: continue
        g = p - a - .05 * n(.3, 500 + z); x = np.clip(.72 + .8 * n(.075, 510 + z), .1, 1.1) if z < 3 else np.clip(.25 + 1.6 * n(.09, 510 + z), 0, 1); h += am * x * .5 * (1 - np.tanh(g / w)) * np.exp(np.minimum(g, 0) / 4)
    # strie a ventaglio, dal cuore verso le facce
    j = s * 640 + 4096 + 900 * ket; i = np.floor(j).astype(np.int32); j = j - i; b = _S[0][i & 8191] * (1 - j) + _S[0][(i + 1) & 8191] * j
    x = np.clip(2.4 * n(.030, 77) - .25, 0, 1) * smooth(30, 55, p) * smooth(98, 90, p) * smooth(1, 5, m); h += .0065 * x * b; ti += .030 * x * b
    f = smooth(112, 98, p); return h * f, p, ti * f


_S = [gaussian_filter(np.random.default_rng(600 + k).normal(0, 1, 8192), 5, mode='wrap').astype(np.float32) * 4.2 for k in range(3)]


def strie(G, X, Y):
    """Righe finissime parallele alle facce, a chiazze: i gradini molecolari che si vedono solo da vicino."""
    h = 0; M = [G.noise(.030, 210 + k) for k in range(3)]
    for k in range(3):
        a = ROT + math.pi / 6 + k * math.pi / 3; m = np.clip(2 * (M[k] - np.maximum(M[k - 1], M[k - 2])) - .1, 0, 1)      # una sola direzione per volta
        q = (X * math.cos(a) + Y * math.sin(a) + .5 * G.noise(.05, 214)) * 22 + 4096; j = np.floor(q).astype(np.int32); q = q - j; h = h + m * (_S[k][j & 8191] * (1 - q) + _S[k][(j + 1) & 8191] * q)
    return h


_Q = np.random.default_rng(61).random((4, 65536)).astype(np.float32)


def brina(G, X, Y, f, quanta, seme):
    """Granelli gelati e forellini sparsi: uno per cella al massimo, di misura diversa, più fitti a chiazze."""
    i, j = np.floor(X * f).astype(np.int32), np.floor(Y * f).astype(np.int32); k = (i * 7919 + j * 104729 + seme * 3571) & 65535
    r = .09 + .24 * _Q[3][k] ** 3; c = _Q[2][k] < quanta * np.clip(.4 + 3.5 * G.noise(.045, 230 + seme), 0, 3)
    dx, dy = X * f - i - (.33 + .34 * _Q[0][k]), Y * f - j - (.33 + .34 * _Q[1][k]); q = np.clip(1 - (dx * dx + dy * dy) / (r * r), 0, 1)
    return np.where(c, q * np.sqrt(q) * r / f, 0) * np.where(_Q[0][k ^ 21845] < .6, 1, -1)


def _oggetti():
    """Le piccole cose dentro e sopra il ghiaccio: (tipo, x, y, raggio, schiacciamento, angolo, altezza)."""
    g = np.random.default_rng(404); U = g.uniform; O = []; pos = lambda a, q, off: (q * math.cos(a) - off * math.sin(a), q * math.sin(a) + off * math.cos(a))
    for k in range(6):                        # file di cavità allungate ai due lati di ogni nervatura
        a = ROT + k * math.pi / 3
        for lato in (1, -1):
            for _ in range(int(g.integers(3, 7))):
                q, off, fine, sm = U(24, 90), lato * U(.8, 4.2), int(g.integers(3, 12)), U(.35, 1.15); ap = U(-.03, .16)
                for i in range(fine):
                    l = sm * (.12 + .75 * g.random() ** 2); O.append((0, *pos(a, q, off + lato * g.normal(0, .22)), l, U(.18, .6), a + lato * g.normal(.05, .10), U(.25, .5) + .6 * g.random() ** 3)); p = 2 * l + .10 + 2.2 * g.random() ** 2.5; q += p; off += lato * ap * p
                    if q > 97: break
        for _ in range(int(g.integers(2, 5))):     # e qualche fila parallela alle facce
            b = a + math.pi / 6; q, off = U(34, 92), U(-.45, .35); off *= q
            for i in range(int(g.integers(3, 11))):
                l = U(.12, .5); O.append((0, *pos(b, q + g.normal(0, .16), off), l, U(.3, .8), b + math.pi / 2, U(.3, .9))); off += 2 * l + .15 + 2.6 * g.random() ** 2
                if abs(off) > .5 * q: break
    for _ in range(95): q, t = 98 * math.sqrt(U(.02, 1)), U(0, 6.283); O.append((0, q * math.cos(t), q * math.sin(t), .07 + .36 * g.random() ** 4, U(.7, 1), U(0, 3), U(.6, 1.1)))      # bollicine sparse
    for _ in range(22): q, t = 96 * math.sqrt(U(.09, 1)), U(0, 6.283); O.append((1, q * math.cos(t), q * math.sin(t), .3 + .9 * g.random() ** 2.5, 1, ROT + math.pi / 6, U(.10, .26)))       # fossette esagonali
    for _ in range(8): q, t = 96 * math.sqrt(U(.16, 1)), U(0, 6.283); O.append((2, q * math.cos(t), q * math.sin(t), U(.28, .75), U(.8, 1), U(0, 3), U(.3, .6)))                   # goccioline gelate
    for q, t, l in ((9.6, 1.1, .16), (10.8, 3.9, .11), (6.2, 5.2, .09), (14.6, 2.3, .20), (15.8, 5.6, .15), (3.1, 2.7, .07)): O.append((0, q * math.cos(t), q * math.sin(t), l, .9, 0, .7))
    return O


OGGETTI = _oggetti()
# granelli di polvere: (x, y, raggio, allungamento, angolo)
POLVERE = ((-7.9, 5.6, .20, .55, .7), (5.2, -9.3, .11, .8, 2.0), (34, 21, .30, .5, 1.9), (-46, -13, .26, .7, .3), (22, -61, .34, .45, 2.6), (-30, 66, .24, .6, 1.2), (71, -8, .28, .6, .9), (-68, 30, .20, .8, 0), (12, 47, .17, .7, 2.2))


def _riquadro(X, Y, x, y, r):
    vx, vy = X[0], -Y[:, 0]; i = np.searchsorted(vx, (x - r, x + r)); j = np.searchsorted(vy, (-y - r, r - y)); return np.s_[j[0]:j[1], i[0]:i[1]] if i[1] - i[0] > 1 and j[1] - j[0] > 1 else None


def oggetti(X, Y, H):
    """Aggiunge al rilievo cavità, fossette, bolle e goccioline; ritorna quanto oscurano i granelli di polvere."""
    for tp, x, y, r, e, w, am in OGGETTI:
        k = _riquadro(X, Y, x, y, r * 1.25)
        if k is None: continue
        c, s = math.cos(w), math.sin(w); dx, dy = X[k] - x, Y[k] - y; a, b = (dx * c + dy * s) / r, (dy * c - dx * s) / (r * e)
        if tp == 0: q = a * a + b * b * (1 + .5 * a); H[k] -= am * r * e * np.clip(1 - q * q, 0, 1) ** 1.5                                # goccia allungata
        elif tp == 1: d = np.maximum(np.abs(a), np.maximum(np.abs(.5 * a + C30 * b), np.abs(.5 * a - C30 * b))); H[k] -= am * r * (smin(np.clip(1 - d, 0, 1), np.float32(.30), .06) - smin(np.float32(0), np.float32(.30), .06))
        else: q = a * a + b * b; H[k] += am * r * np.sqrt(np.clip(1 - q, 0, 1)) * smooth(1, .86, q)
    P = None
    for x, y, r, e, w in POLVERE:
        k = _riquadro(X, Y, x, y, r * 2)
        if k is None: continue
        P = np.zeros_like(X) if P is None else P; c, s = math.cos(w), math.sin(w); dx, dy = X[k] - x, Y[k] - y; t = np.arctan2(dy, dx); q = np.hypot(dx * c + dy * s, (dy * c - dx * s) / e) / r * (1 + .18 * np.sin(3 * t + x) + .10 * np.sin(5 * t + y) + .06 * np.sin(11 * t))
        P[k] = np.maximum(P[k], smooth(1.12, .80, q))
    return P


# ---------------------------------------------------------------- 4. luce e ghiaccio
def srgb(h): return np.array(zl.lin(h)[:3], np.float32)


BOKEH = [(q * math.cos(a), q * math.sin(a), r, m, t) for a, q, r, m, t in _caso(78, 26, (0, 2 * math.pi), (200, 660), (40, 120), (.010, .045), (0, 1))]


def sfondo(G):
    """Sfondo fuori fuoco: neve azzurra in ombra, dischi di sfocatura appena percettibili. Lineare."""
    X, Y = G.xy(); k = smooth(150, 560, np.hypot(X, Y) + 40 * G.noise(.0036, 31) + (X - Y) * .12)
    a, b = srgb('#1c457d'), srgb('#7fa6cc'); col = a + (b - a) * k[..., None]
    col = col * (1 + .20 * G.fbm(.0055, 2, 41) + .00034 * (Y - X))[..., None]
    for bx, by, br, am, t in BOKEH:
        d = np.hypot(X - bx, Y - by); m = (1 - smooth(br * .70, br * 1.15, d)) * am * smooth(150, 380, math.hypot(bx, by))
        col = col + m[..., None] * np.array([.8 + .15 * t, .95, 1.05], np.float32)
    return col.astype(np.float32)


NL = 768; _L = None


def luci():
    """L'illuminazione da studio vista attraverso il ghiaccio, in funzione della normale (nx, ny) in -1..1:
    quanto resta dello sfondo (1 canale) e che luce si aggiunge (3 canali)."""
    global _L
    if _L is not None: return _L
    g = (np.arange(NL) + .5) / NL * 2 - 1; x, y = np.meshgrid(g, g); a, b = (y - x) * .7071, (x + y) * .7071; r = np.hypot(x, y)      # a: verso la luce (alto a sinistra)
    sg = lambda ca, cb, la, lb, e=2.: np.exp(-(((a - ca) / la) ** 2 + ((b - cb) / lb) ** 2) ** e)
    fondo = np.exp(-(r / .27) ** 2.4) * (1 - .40 * smooth(.02, .20, -a)) + .04
    luce = np.zeros((NL, NL, 3)); q = lambda m, c, k=1.: np.multiply.outer(m * k, np.array(c))
    # tutto intorno c'è luce, ma di colore diverso secondo la direzione: bianca, lilla, blu, verdeacqua
    f = np.arctan2(b, a); P = [np.exp(2.6 * (np.cos(f - m) - 1)) for m in (0, 1.75, 3.14, -1.75)]; tot = sum(P); anello = smooth(.045, .18, r) * (1 - smooth(.36, .50, r)) * (1 - .22 * np.exp(-((r - .27) / .025) ** 2))
    for p, c, k in zip(P, ((.62, .80, 1.02), (.32, .40, .70), (.040, .14, .40), (.10, .36, .58)), (.80, .68, .80, .68)): luce += q(anello * p / tot, c, k)
    luce += q(sg(.25, .02, .12, .24, 1.6), (.50, .52, .50), .75)                           # finestra bianca
    filo = np.exp(-((r - .64) / .045) ** 2)
    luce += q(filo * (.35 + .65 * smooth(-.7, .7, np.cos(f - .2))), (.55, .76, 1.0), .62)    # secondo filo di luce sui bordi ripidi
    luce += np.array([.006, .020, .070]) * (1 + .6 * a)[..., None]
    _L = np.concatenate([fondo[..., None], luce], 2).astype(np.float32).transpose(2, 0, 1).copy(); return _L


_LP = None


def luci_piastra():
    """Come luci(), ma per la piastra vista quasi in controluce: un versante prende luce, quello opposto resta scuro, le facce di lato sono appena tinte."""
    global _LP
    if _LP is not None: return _LP
    g = (np.arange(NL) + .5) / NL * 2 - 1; x, y = np.meshgrid(g, g); a, b = (y - x) * .7071, (x + y) * .7071; r = np.hypot(x, y); f = np.arctan2(b, a)
    fondo = np.exp(-(r / .24) ** 2) * (1 - .62 * smooth(.012, .13, -a)) + .05; P = [np.exp(2.2 * (np.cos(f - m) - 1)) for m in (0, 1.75, 3.14, -1.75)]; tot = sum(P); an = smooth(.030, .22, r) * (1 - .55 * smooth(.34, .60, r))
    luce = sum(np.multiply.outer(an * p / tot * k, np.array(c)) for p, c, k in zip(P, ((.66, .82, 1.0), (.27, .35, .60), (.012, .045, .15), (.11, .31, .49)), (.78, .55, .8, .60)))
    luce += np.multiply.outer(np.exp(-(((a - .27) / .10) ** 2 + (b / .16) ** 2) ** 1.5) * .55, np.array((.60, .60, .56))) + np.array([.004, .014, .046])
    _LP = np.concatenate([fondo[..., None], luce], 2).astype(np.float32).transpose(2, 0, 1).copy(); return _LP


def ghiaccio(G, bg):
    """Colore lineare e copertura del cristallo sui campioni della griglia."""
    X, Y = G.xy(); s = abs(G.gx[1] - G.gx[0]); L, M = luci(), luci_piastra(); H, D, ix, iy = rilievo(X, Y)
    if D.min() > 1: return None, None
    r = np.hypot(X, Y); D = D + .10 * G.noise(.30, 5) + .035 * G.noise(1.3, 6); x = np.maximum(-D, 0)
    lb = np.maximum(.43 + .22 * G.noise(.06, 12) + .16 * G.noise(.19, 13), .16); t = np.clip(x / lb, 0, 1); H += .40 * np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1))               # spigolo stretto e arrotondato
    o1, o2 = np.clip(.45 + 1.1 * G.noise(.045, 14), 0, 1), np.clip(.2 + 1.2 * G.noise(.05, 15), 0, 1)
    H += .065 * o1 * np.exp(-((x - 1.6) / .28) ** 2) - .05 * o2 * np.exp(-((x - 2.9) / .24) ** 2)                                  # orlo parallelo al bordo
    hx = np.full_like(r, 200); pia = r.min() < 131; velo = np.clip(.5 + .9 * G.fbm(.030, 3, 71), 0, 1.2)
    if pia: p, hx, ti = piastra(G, X, Y); H += p; dp = smooth(108, 92, hx) * smooth(3, 5, x); dl = dp * (1 - .60 * smooth(48, 98, hx))
    H += (.0032 - .0016 * smooth(85, 130, r)) * smooth(16, 40, r) * strie(G, X, Y) + (.42 * brina(G, X, Y, .9, .014, 1) + (.36 if not pia else .36 - .22 * dp) * brina(G, X, Y, 2.7, .012, 2)) * smooth(.3, .8, x) * smooth(16, 34, r)
    H += .22 * G.fbm(.035, 3, 21) + .035 * G.noise(.17, 23) + .010 * G.noise(.45, 24) + .0016 * G.fbm(1.6, 3, 25)
    polv = None
    if pia:
        gelo = dp * np.clip(1.6 * G.fbm(.034, 3, 260) - .10, 0, 1) * smooth(18, 42, hx); H += gelo * (.0110 * G.noise(2.9, 261) + .0060 * G.noise(5.3, 262))      # chiazze di brina finissima
        polv = oggetti(X, Y, H)
    gy, gx = np.gradient(H, s); gy *= np.sign(G.gy[1] - G.gy[0]); del H
    k = 1 / np.sqrt(1 + gx * gx + gy * gy); nx, ny = -gx * k, -gy * k
    br = smooth(85, 130, r); nx += (ix * .45) * br + .02 * G.noise(.03, 41); ny += (iy * .45) * br + .02 * G.noise(.03, 43)          # le facce non sono mai del tutto parallele
    base = bg * (1.12 + .10 * G.noise(.012, 74))[..., None] + np.array([.010, .020, .030], np.float32) * (.5 + velo)[..., None]
    if pia:
        lume = smooth(108, 88, hx) * smooth(.3, 3, x) * smooth(12, 34, hx); base *= 1 + ti[..., None] * np.array([1.25, 1.05, .85], np.float32) + (lume * (.16 + .55 * G.fbm(.017, 3, 270)))[..., None] + (lume * .24 * G.noise(.021, 273))[..., None] * np.array([1.6, .2, -.4], np.float32)      # spessori diversi, luce mai uniforme
        base += (lume * (.25 + 1.5 * np.clip(G.noise(.016, 275) + .35 * G.noise(.05, 278), 0, 1) + .9 * gelo * (1 + .9 * G.noise(3.7, 276) + .6 * G.noise(1.3, 277))))[..., None] * np.array([.030, .042, .052], np.float32)
    cuore = smooth(50, 5, hx) * .70; base = base * (1 - cuore[..., None]) + np.array([.0045, .0150, .0560], np.float32) * cuore[..., None]
    col = np.empty_like(base); spento = 1 - .80 * cuore
    for c, disp in enumerate((.965, 1., 1.035)):                                                     # il blu si piega un po' più del rosso
        q = [(ny * disp + 1) * .5 * NL - .5, (nx * disp + 1) * .5 * NL - .5]
        f = map_coordinates(L[0], q, order=1, mode='nearest'); a = map_coordinates(L[c + 1], q, order=1, mode='nearest')
        if pia: f += (map_coordinates(M[0], q, order=1, mode='nearest') - f) * dl; a += (map_coordinates(M[c + 1], q, order=1, mode='nearest') - a) * dl
        col[..., c] = base[..., c] * f + a * spento
    # riflesso della luce sulla faccia superiore: qualche faccia si accende
    rx, ry = nx * .35 + ix + .02 * G.noise(.05, 51), ny * .35 + iy + .02 * G.noise(.05, 53); e = ((rx + .075) ** 2 + (ry - .085) ** 2)
    col += ((.20 * np.exp(-e / (2 * .030 ** 2)) + .55 * np.exp(-e / (2 * .010 ** 2))) * br)[..., None] * np.array([.86, .97, 1.08], np.float32)
    if polv is not None: col = col * (1 - .86 * polv[..., None]) + polv[..., None] * np.array([.006, .008, .014], np.float32)
    return col, smooth(.6 * s + .03, -.6 * s - .03, D)


def image(x, y, w, px):
    ss = 4; s = w / px; T = 80; res = np.empty((px, px, 3), np.float32); _, B = cristallo()
    ax = lambda i0, i1, n, pad: (np.arange(i0 * n - pad, i1 * n + pad) + .5) * s / n - w / 2
    for r0 in range(0, px, T):
        r1 = min(px, r0 + T)
        for c0 in range(0, px, T):
            c1 = min(px, c0 + T); G = Griglia(x - 500 + ax(c0, c1, 1, 0), 500 - y - ax(r0, r1, 1, 0)); bg = sfondo(G)
            if (np.hypot(B[:, 0] - G.gx.mean(), B[:, 1] - G.gy.mean()) < B[:, 2] + T * s * .72 + 1).any():
                F = Griglia(x - 500 + ax(c0, c1, ss, 1), 500 - y - ax(r0, r1, ss, 1))
                bb = np.pad(bg.repeat(ss, 0).repeat(ss, 1), ((1, 1), (1, 1), (0, 0)), mode='edge'); col, cov = ghiaccio(F, bb)
                if col is not None:
                    cov = cov[..., None]; col = np.clip(bb * (1 - cov) + col * cov, 0, 1.6)[1:-1, 1:-1]
                    bg = col.reshape(r1 - r0, ss, c1 - c0, ss, 3).mean((1, 3))
            res[r0:r1, c0:c1] = bg
    # profondità di campo: il cristallo è appena inclinato, un lato esce di fuoco di pochissimo
    g, v = ((o - 500 + (np.arange(px) + .5) * s - w / 2).astype(np.float32) for o in (x, y))
    t = np.clip(np.abs(g[None] * .55 + v[:, None] * .84 + 40) / 330 - .35, 0, 1).astype(np.float32)
    for c in range(3):
        b0, b1 = (gaussian_filter(res[..., c], k / s, mode='nearest', truncate=3) for k in (.04, .17))
        res[..., c] = tone(b0 + (b1 - b0) * t)
    return res


def tone(l):
    l = np.clip(l, 0, None); l = np.where(l < .7, l, .7 + .3 * np.tanh((l - .7) / .3))
    return np.where(l < .0031308, 12.92 * l, 1.055 * np.clip(l, 1e-6, 1) ** (1 / 2.4) - .055)


def post(a, x, y, w):
    """Alone tenue attorno alle luci (calcolato in piccolo: poca memoria) e contrasto dolce."""
    px = a.shape[0]; k = max(1, px // 650); n = px // k * k; l = np.clip(a[:n, :n], 0, 1).reshape(n // k, k, n // k, k, 3).mean((1, 3)) ** 2.2
    hi = l * np.clip((l.max(2, keepdims=True) - .45) / .55, 0, 1); u = l.shape[0] / w
    for c in range(3):
        al = sum(gaussian_filter(hi[..., c], q * u, truncate=3) for q in (1.5, 6, 22)) / 3 * .5
        ch = np.clip(a[..., c], 0, 1); ch = ch + .040 * np.sin(2 * math.pi * (ch - .5)) * np.clip(1.1 - ch, 0, 1)
        al = zoom(al, px / al.shape[0], order=1, grid_mode=True, mode='nearest')[:px, :px]
        a[..., c] = np.clip(np.clip(ch, 0, 1) ** 2.2 + al, 0, 1) ** (1 / 2.2)
    return a


if __name__ == '__main__':
    zl.main(21, None, image=image, post=post, details=[(500, 500, 240)])
