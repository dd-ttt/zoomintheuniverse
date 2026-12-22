"""2 — Sistema solare: Sole con fibrille magnetiche, macchie, protuberanze e corona; pianeti illuminati davvero dal Sole (numpy puro).

Usa il motore di w16.py (vista sferica, rumore, crateri, ombre). La Terra e Marte non ci sono: sono i mondi figli.
Tutti e due hanno la luce fissa dall'alto a sinistra, quindi stanno nel quadrante in basso a destra: così il lato illuminato guarda il Sole.
Giove è trasportato da un vero campo di vento (correnti a getto, vortici, turbolenza): ogni pixel risale la corrente fino al colore di partenza.
Ogni corpo è calcolato solo nella sua finestra: a 5200 px bastano circa 1,5 GB.
"""
import math
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, map_coordinates
import zl
from w16 import F, View, fbm, par, perlin, polar, small_craters, surface, stars, sstep, unit
RS = 65.                                              # raggio del Sole
K = 1.25                                              # esposizione finale
EARTH, MARS = (706.9, 574.9), (668.3, 701.4)          # portali (stesse coordinate in js/scenes.js e js/photos.js)
VENUS, MERCURY, JUPITER, SATURN, COMET = (410, 620), (415, 449), (153, 612), (279.5, 175.5), (651, 316)
ORBITS = [(99.1, *MERCURY), (150, *VENUS), (220, *EARTH), (262.5, *MARS), (364.7, *JUPITER), (392.4, *SATURN)]
SKY = (np.array([8.9, 8.9, 13.0]) / 255) ** 2.2 / K   # cielo: dopo la compressione WebP resta identico nell'intero, nei tasselli e nei primi piani


def srgb(*c): return (np.array(c, float) / 255) ** 2.2


def tosun(cx, cy, z=.52):
    """Direzione della luce per un corpo in (cx, cy): verso il Sole, con un po' di luce verso la camera (fase quasi piena)."""
    a, b = 500 - cx, cy - 500; n = math.hypot(a, b); q = math.sqrt(1 - z * z); return np.array([a / n * q, b / n * q, z])


class Win:
    """Finestra di pixel (r0:r1, c0:c1) dell'immagine attorno al rettangolo dato in coordinate di scena, sovracampionata ss volte."""
    def __init__(s, x, y, w, px, x0, y0, x1, y1, ss=1):
        u = px / w; s.u, s.ss = u, ss
        s.c0, s.c1 = max(0, math.floor((x0 - x + w / 2) * u)), min(px, math.ceil((x1 - x + w / 2) * u)); s.r0, s.r1 = max(0, math.floor((y0 - y + w / 2) * u)), min(px, math.ceil((y1 - y + w / 2) * u))
        s.ok = s.c1 > s.c0 and s.r1 > s.r0; s.q = (slice(s.r0, s.r1), slice(s.c0, s.c1)); s.x0, s.y0 = x - w / 2 + s.c0 / u, y - w / 2 + s.r0 / u; s.h, s.w = (s.r1 - s.r0) * ss, (s.c1 - s.c0) * ss

    def grid(s):
        return np.meshgrid((s.x0 + (np.arange(s.w) + .5) / (s.u * s.ss)).astype(F), (s.y0 + (np.arange(s.h) + .5) / (s.u * s.ss)).astype(F))

    def down(s, a):
        return a.reshape(s.h // s.ss, s.ss, s.w // s.ss, s.ss, *a.shape[2:]).mean((1, 3)) if s.ss > 1 else a

    def points(s, X, Y, W):
        """Somma di punti luminosi: energia per unità di superficie."""
        j, i = np.floor((X - s.x0) * s.u).astype(np.int32), np.floor((Y - s.y0) * s.u).astype(np.int32); g = (i >= 0) & (i < s.h) & (j >= 0) & (j < s.w)
        return np.bincount(i[g] * s.w + j[g], (np.broadcast_to(W, X.shape)[g] * s.u * s.u), s.h * s.w).reshape(s.h, s.w).astype(F)


def splat(sky, x, y, w, X, Y, W, col, sig):
    """Posa punti luminosi (coordinate di scena) sul cielo; sig = sfocatura in unità di scena."""
    px = sky.shape[0]; v = Win(x, y, w, px, x - w / 2, y - w / 2, x + w / 2, y + w / 2); a = gaussian_filter(v.points(X, Y, W), max(.55, sig * v.u), truncate=4)
    for k in range(3): sky[..., k] += a * F(col[k])


def pose(vw, col, cov, sky, top=1.6):
    """Come View.compose, ma solo nella finestra del pianeta (a 5200 px l'originale chiede diversi GB)."""
    a0, a1, b0, b1 = max(vw.r0, 0), min(vw.r1, vw.n), max(vw.c0, 0), min(vw.c1, vw.n); ss = vw.ss
    if a1 <= a0 or b1 <= b0: return
    i0, i1, j0, j1 = a0 // ss, -(-a1 // ss), b0 // ss, -(-b1 // ss); f = np.zeros(((i1 - i0) * ss, (j1 - j0) * ss, 4), F); q = (slice(a0 - vw.r0, a1 - vw.r0), slice(b0 - vw.c0, b1 - vw.c0)); t = (slice(a0 - i0 * ss, a1 - i0 * ss), slice(b0 - j0 * ss, b1 - j0 * ss))
    f[t + (slice(0, 3),)] = np.minimum(col[q], top) * cov[q][..., None]; f[t + (3,)] = cov[q]; f = f.reshape(i1 - i0, ss, j1 - j0, ss, 4).mean((1, 3)); s = sky[i0:i1, j0:j1]; s *= 1 - f[..., 3:]; s += f[..., :3]


def pick(maps, i, j, wrap=False):
    """Legge più mappe (stessa griglia) nei punti (i, j), in parallelo."""
    i, j = np.asarray(i, F), np.asarray(j, F); out = [np.empty(i.shape, F) for _ in maps]
    def job(q):
        for m, o in zip(maps, out): o[q] = map_coordinates(m, (i[q], j[q]), order=1, mode='nearest', prefilter=False)
    par(job, i.shape[0]); return out


# ---------------------------------------------------------------- Sole
# gruppi di macchie: (x, y, raggio, polarità magnetica)
SPOTS = [(-.34, .22, .050, 1), (-.275, .165, .018, 1), (-.215, .165, .014, -1), (-.165, .150, .028, -1), (-.41, .255, .012, 1), (.40, -.24, .040, 1), (.465, -.285, .013, 1), (.55, -.28, .024, -1), (.505, -.235, .010, -1), (.18, .43, .019, -1), (.25, .455, .012, 1), (-.10, -.50, .015, 1)]
# filamenti scuri: protuberanze viste dall'alto, linee spezzate nel piano (U, V)
FILS = [[(-.62, -.28), (-.50, -.36), (-.36, -.36), (-.22, -.29), (-.12, -.30)], [(.10, .74), (.27, .80), (.44, .76), (.56, .66)], [(.62, .30), (.74, .20), (.80, .06)], [(-.86, .42), (-.74, .56), (-.60, .62)], [(.02, -.80), (.18, -.88), (.36, -.84)]]


def heat(v):
    """Temperatura → colore (lineare, HDR)."""
    v = np.clip(v, 0, 3)[..., None]; return np.concatenate([1.75 * v ** .95, .56 * v ** 2.05, .085 * v ** 3.9], -1)


def sfield(n=840, e=1.62):
    """Campo magnetico in superficie: macchie bipolari + rete della supergranulazione (cariche appena sotto la superficie). Mappe (Bx, By, Bz) su [-e, e]²."""
    rs = np.random.default_rng(201); st = 2 * e / (n - 1); m = 9000; P = rs.uniform(-1.6, 1.6, (m, 2)); big = fbm(P[:, 0].astype(F), P[:, 1].astype(F), 1.3, 2, 219, .8)          # la rete ha chiazze di una sola polarità
    q = np.sign(big + rs.normal(0, .25, m)) * rs.lognormal(-8.0, .75, m); groups = [(P[:, 0], P[:, 1], q, .011)]
    for x, y, r, s in SPOTS: th = math.asin(math.hypot(x, y)); k = th / math.hypot(x, y); groups.append(([x * k], [y * k], [s * r * r * 9], .8 * r + .010))
    g = (np.arange(2 * n) - n) * st; X, Y = np.meshgrid(g, g); B = [np.zeros((n, n), F) for _ in range(3)]
    for x, y, q, h in groups:                                                                      # somma di campi puntiformi = convoluzione
        c = np.zeros((2 * n, 2 * n), F); np.add.at(c, (np.clip(((np.asarray(y) + e) / st).round().astype(int), 0, n - 1), np.clip(((np.asarray(x) + e) / st).round().astype(int), 0, n - 1)), q); c = rfft2(c); k = (X * X + Y * Y + h * h) ** -1.5
        for i, t in enumerate((X, Y, h)): B[i] += irfft2(c * rfft2(np.fft.ifftshift(k * t).astype(F)), (2 * n, 2 * n))[:n, :n]
    return B, e


def lic(vw, B, e, f, seed, step=.0036, m=9):
    """Fibrille: rumore fine mediato lungo le linee del campo magnetico (line integral convolution)."""
    n = B[0].shape[0]; k = (n - 1) / (2 * e); mod = np.sqrt(B[0] ** 2 + B[1] ** 2) + 1e-6; T = [B[0] / mod, B[1] / mod]; rs = np.random.default_rng(seed); ox, oy = rs.uniform(0, 200, 2); out = np.zeros(vw.shape, F); vis = [(fr, a * float(np.clip(vw.ppr / fr / 2.2 - .6, 0, 1))) for fr, a in f]
    def job(q):
        o = 0; ws = 0
        for sg in (1, -1):
            u, v = vw.U[q].copy(), vw.V[q].copy()
            for i in range(m):
                w = math.cos(i / m * math.pi / 2) ** 2 * (1 if i else .5); ws += w
                for fr, a in vis:
                    if a > 0: o = o + perlin(u * F(fr) + F(ox), v * F(fr) + F(oy)) * F(a * w)
                ii, jj = (v + F(e)) * F(k), (u + F(e)) * F(k); a, b = [map_coordinates(t, (ii, jj), order=1, mode='nearest', prefilter=False) for t in T]; u += a * F(sg * step); v += b * F(sg * step)
        out[q] = o / ws
    par(job, vw.shape[0], 40); return out


def sun_disc(vw):
    U, V, ppr, p = vw.U, vw.V, vw.ppr, vw; mu = p.pz; B, e = sfield(); n = B[0].shape[0]; k = (n - 1) / (2 * e); ii, jj = (V + F(e)) * F(k), (U + F(e)) * F(k)
    wu, wv = fbm(U, V, 5, 5, 201, .8, ppr=ppr), fbm(U, V, 5, 5, 202, .8, ppr=ppr)
    bz, net = pick([B[2], gaussian_filter(np.abs(B[2]), 1.4)], ii + 3 * wu, jj + 3 * wv); net = 1 - np.exp(-net / 1.7)                  # rete luminosa: dove il campo esce dalla superficie
    fi = lic(vw, B, e, [(78, .8), (160, 1.)], 203); fi = np.clip(fi * 3.4, -1.6, 1.8); gran = fbm(U + .01 * wu, V + .01 * wv, 74, 3, 204, .35, mode='billow', ppr=ppr); big = fbm(U, V, 2.3, 5, 205, .8, ppr=ppr)
    act = np.zeros(vw.shape, F); spot = np.ones(vw.shape, F); ws = fbm(U, V, 21, 3, 215, .7, ppr=ppr)
    for sx, sy, r, _ in SPOTS:
        d = np.sqrt((p.px_ - F(sx)) ** 2 + (p.py_ - F(sy)) ** 2 + (p.pz - F(math.sqrt(1 - sx * sx - sy * sy))) ** 2) / F(r); act = np.maximum(act, np.exp(-(d / 4.2) ** 1.4) * min(1, r / .026))
        q = d * (1 + .34 * wu + .26 * wv) + .26 * ws * sstep(.1, .6, d) + .16 * fi * sstep(.3, .8, d); spot = np.minimum(spot, .05 + .42 * sstep(.36, .56, q) + .53 * sstep(.92, 1.30, q) + (q > 1.5))
    plage = act * np.clip(.50 + .9 * net + .30 * fi, 0, 1.6)
    # filamenti: nastri scuri e sottili con "barbe" laterali
    fl = np.zeros(vw.shape, F); lw = fbm(U, V, 4, 2, 206, 1); a, b = U + .05 * lw + .012 * wu + .006 * fi, V + .05 * fbm(U, V, 4, 2, 208, 1) + .012 * wv
    for L in FILS:
        m = len(L) - 1
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(L, L[1:])):
            dx, dy = x1 - x0, y1 - y0; t = np.clip(((a - x0) * dx + (b - y0) * dy) / (dx * dx + dy * dy), 0, 1); wd = .006 + .017 * np.sin(np.pi * np.clip((i + t) / m, .04, .96)) * (1 + 1.2 * lw); fl = np.maximum(fl, np.exp(-(np.hypot(a - x0 - t * dx, b - y0 - t * dy) / wd) ** 2))
    fl *= .55 + .45 * sstep(-.35, .05, fbm(U, V, 11, 3, 207, .7, ppr=ppr) + .15 * fi)
    v = .66 + .26 * big + .46 * net * (1 + .30 * fi) + .098 * fi * (1 + 1.1 * act) + .15 * (gran + .1) + .12 * fbm(U + .02 * wu, V, 24, 3, 209, .5, ppr=ppr) + .62 * plage
    v = v * (1 - .50 * np.clip(fl * (1 + .5 * fi), 0, 1)) * spot; v = np.maximum(v, .06)
    v = v * (.15 + .85 * mu ** .76)                                                              # oscuramento e arrossamento al bordo
    soft = max(.9, .0042 * ppr)                                                                  # il bordo sfuma in circa mezza unità: è gas, non un disco ritagliato
    return heat(v * 1.18).astype(F), sstep(-soft, soft, (1 - np.sqrt(vw.r2)) * ppr + .25 * soft).astype(F)


def corona(sky, x, y, w, px):
    v = Win(x, y, w, px, 500 - 2.9 * RS, 500 - 2.9 * RS, 500 + 2.9 * RS, 500 + 2.9 * RS)
    if not v.ok: return
    X, Y = v.grid(); dx, dy = (X - 500) / F(RS), (500 - Y) / F(RS); r = np.sqrt(dx * dx + dy * dy); an = np.arctan2(dy, dx).astype(F); del X, Y, dx, dy; lr = np.log(np.maximum(r, .7)).astype(F); h = np.maximum(r - 1, 0); R1 = np.maximum(r, 1)
    # raggi della corona: pochi pennacchi larghi, riempiti di filamenti di seta un po' curvi
    bend = .07 * polar(an, lr, 1.3, .8, 3, 210, .8); a2 = an + bend * np.minimum(h, 1.6)
    s1 = polar(a2, lr, 1.5, .30, 3, 211, .9); s2 = polar(a2, lr, 6, .34, 4, 212, .8); s3 = polar(a2, lr, 23, .55, 4, 213, .6)
    st = np.clip(.62 + 1.35 * s1, .14, 2.2) * np.clip(1 + (.55 * s2 + .28 * s3) * (1 - .5 * sstep(1.2, 2.4, r)), .25, 2.2)
    k = (.13 * R1 ** -12 + .33 * R1 ** -5.2 * st) * (1 - sstep(1.0, 2.8, r)) ** 1.6
    warm = np.array([1.0, .54, .24], F); pale = np.array([1.0, .75, .48], F); c = warm + (pale - warm) * sstep(1.0, 1.7, r)[..., None]; out = k[..., None] * c * F(1.15)
    out += (.50 * np.exp(-h / .06))[..., None] * np.array([1.2, .40, .08], F)
    # cromosfera: frangia rossa di spicole
    sp = np.exp(-h / np.clip(.0075 + .0075 * polar(an, lr * 0, 58, 1, 3, 217, .5) + .004 * polar(an + .3 * h, lr, 170, 9, 2, 218, .4), .003, .03)); out += sp[..., None] * np.array([1.25, .22, .06], F)
    sky[v.q] += out * (r > .97)[..., None]


def wob(rs, t, amp, n=4, f0=1.):
    """Funzione casuale liscia: somma di poche sinusoidi."""
    return sum(amp / (i + 1) ** .8 * np.sin(t * (f0 * (i + 1) * rs.uniform(.7, 1.3) * 2 * np.pi) + rs.uniform(0, 6.28)) for i in range(n))


def flames():
    """Protuberanze: fili di plasma raccolti in fasci densi, radicati sul bordo. Ritorna punti (angolo in gradi, altezza, peso)."""
    rs = np.random.default_rng(31); A, H, W = [], [], []; n = 700; t = np.linspace(0, 1, n); G = math.degrees(1 / RS)                  # G = gradi per unità lungo il bordo
    def add(a, h, w): A.append(a); H.append(h); W.append(w)
    def arch(c, half, top, bundles, threads, lean=0., thick=.5, pw=.8, gain=1.):
        for _ in range(bundles):
            f = rs.uniform(.35, 1.0) ** .55; c1, hw, tp = c + rs.normal(0, half * .10), half * f * (1 + rs.normal(0, .09)), top * f ** 1.4 * (1 + rs.normal(0, .10)); wa, wh = wob(rs, t, .9 * thick, 4, .8), wob(rs, t, .8 * thick, 4, .8); kn = np.clip(.62 + wob(rs, t, .75, 5, 1.2), .03, 2.4) * rs.uniform(.25, 1.3); td = thick * rs.uniform(.12, .55)
            for _ in range(threads):
                o, d = rs.normal(0, td, 2); s = np.sin(np.pi * t) ** .6; a = c1 + hw * np.cos(np.pi * t) + G * ((wa + o * s + wob(rs, t, .10, 3, 2)) + lean * tp * np.sin(np.pi * t)); h = tp * np.sin(np.pi * t) ** pw + (wh + d) * s * .8 + wob(rs, t, .10, 3, 3)
                foot = 1 + .5 * np.exp(-h / (.22 * top)); add(a, h, gain * kn * foot * rs.uniform(.2, 1) ** 2 * np.clip(1 + wob(rs, t, .6, 4, 5), .05, 3))
    def plume(c, half, top, bundles, threads, lean=0., curl=0., thick=.45, gain=1.):
        for _ in range(bundles):
            o0 = rs.uniform(-1, 1); tp = top * (1 - .75 * abs(o0) ** 1.5) * rs.uniform(.45, 1.05); wa = wob(rs, t, .9 + .5 * abs(curl), 4, .8) * t; kn = np.clip(.8 + wob(rs, t, .55, 5, 1.3), .05, 2)
            for _ in range(threads):
                o = rs.normal(0, thick); e = tp * rs.uniform(.55, 1.05) * t; a = c + half * o0 * (1 - .35 * t) + G * (wa + o * (.5 + .8 * t) + lean * e + curl * np.sin(np.pi * .9 * t) * tp * .2 + wob(rs, t, .12, 3, 2)); add(a, e + .1 * wob(rs, t, 1, 3, 3), gain * .62 * kn * (.45 + .55 * sstep(0, .3, t)) * (1 - t) ** .55 * rs.uniform(.2, 1) ** 2 * np.clip(1 + wob(rs, t, .6, 4, 4), .05, 3))
    arch(150, 9.5, 19, 26, 44, lean=.16, thick=.85); plume(141, 2.6, 7, 9, 40, lean=-.4, gain=.8); plume(159, 2.0, 5, 7, 40, lean=.3, gain=.8)                      # grande arco in alto a sinistra
    plume(-47, 8.5, 12.5, 26, 46, lean=.16, curl=.5, thick=.5); arch(-41, 5.5, 10.0, 11, 30, thick=.6, gain=.8); arch(-54, 4.0, 6.5, 8, 30, thick=.5, gain=.7)            # siepe di fiamme in basso a destra
    plume(38, 2.8, 24, 13, 60, lean=-.55, curl=1.1, thick=.62, gain=1.2); plume(35, 4.2, 7, 9, 40, gain=.8)                                                            # eruzione inclinata in alto a destra
    arch(-112, 4.6, 8.5, 14, 34, lean=-.2, thick=.55); plume(-105, 2.0, 4.5, 6, 36, gain=.7)                                                                              # piccolo arco in basso
    return np.concatenate(A), np.concatenate(H), np.concatenate(W)


def prominences(sky, x, y, w, px):
    m = RS + 34; v = Win(x, y, w, px, 500 - m, 500 - m, 500 + m, 500 + m)
    if not v.ok: return
    A, H, W = flames(); a = np.radians(A); r = RS * .992 + np.maximum(H, -.6); D = v.points(500 + r * np.cos(a), 500 - r * np.sin(a), W * .00150)
    u = v.u; D = gaussian_filter(D, max(.55, .055 * u)) * F(.80) + gaussian_filter(D, max(.7, .34 * u)) * F(.22); glow = gaussian_filter(D, 2.2 * u, truncate=3) * F(.30); X, Y = v.grid(); rr = np.hypot(X - 500, Y - 500); on = sstep(RS * .985, RS * 1.004, rr); D *= on; glow *= on
    # dal rosso cupo dei fili isolati all'arancio-rosa dei nodi densi
    op = 1 - np.exp(-1.3 * D); s = sky[v.q]; s *= (1 - .93 * op)[..., None]
    for k, (c, g, pw) in enumerate([(2.3, .55, .95), (1.05, .085, 1.75), (.55, .055, 1.75)]): s[..., k] += F(c) * (1 - np.exp(-F(g) * D ** F(pw))) + F((.8, .15, .05)[k]) * glow


# ---------------------------------------------------------------- pianeti
def ball(vw, L, soft=.10, limb=.55):
    """Pianeta gassoso o velato: terminatore morbido, bordo scurito."""
    d = vw.px_ * F(L[0]) + vw.py_ * F(L[1]) + vw.pz * F(L[2]); return sstep(-soft, soft * 2.2, d) * np.clip(d * .92 + .08, 0, 1) ** .85 * np.maximum(vw.pz, .02) ** (limb - .25)


def latlon(vw, roll, tilt, lon0=0.):
    r, t = math.radians(roll), math.radians(tilt); x, y = vw.px_ * F(math.cos(r)) + vw.py_ * F(math.sin(r)), vw.py_ * F(math.cos(r)) - vw.px_ * F(math.sin(r)); z = vw.pz
    y, z = y * F(math.cos(t)) - z * F(-math.sin(t)) * -1, z * F(math.cos(t)) + y * F(math.sin(t)); return np.degrees(np.arcsin(np.clip(y, -1, 1))), np.degrees(np.arctan2(x, z)) + lon0


JUP = [(-90, 96, 96, 98), (-66, 122, 116, 111), (-56, 150, 139, 126), (-50, 138, 124, 110), (-45, 176, 162, 142), (-41, 156, 136, 114), (-38, 190, 174, 150), (-34, 206, 190, 164), (-30.5, 178, 152, 124), (-28, 206, 188, 160), (-24, 226, 214, 192), (-20.5, 176, 128, 92), (-17.5, 148, 98, 68), (-14, 182, 138, 102), (-11, 152, 100, 70), (-7.5, 168, 122, 88), (-5, 222, 206, 178),
       (-1, 224, 206, 174), (2, 214, 194, 160), (5, 230, 218, 194), (7.5, 178, 132, 98), (10, 140, 84, 54), (14, 150, 92, 60), (17.5, 170, 118, 82), (20, 214, 192, 162), (23, 228, 216, 192), (25.5, 184, 142, 104), (28, 204, 180, 150), (31, 214, 196, 168), (35, 176, 154, 130), (38, 194, 178, 154), (43, 158, 140, 120), (48, 168, 154, 136), (56, 134, 124, 114), (66, 116, 110, 106), (90, 98, 97, 98)]
SAT = [(-90, 176, 150, 104), (-40, 214, 186, 134), (-14, 230, 206, 156), (0, 240, 222, 178), (7, 238, 216, 166), (13, 212, 178, 122), (18, 200, 164, 108), (23, 226, 196, 142), (27, 232, 204, 150), (32, 206, 172, 118), (37, 192, 158, 106), (42, 212, 180, 126), (47, 188, 156, 108), (53, 204, 174, 122), (58, 178, 150, 106), (64, 188, 162, 116), (70, 160, 138, 104), (76, 150, 132, 104), (82, 124, 114, 98), (90, 100, 98, 94)]


def bands(tab, lat, sig=1.2):
    """Tabella (latitudine, colore) → colore lineare; sig = gradi di sfumatura fra una fascia e l'altra."""
    t = np.array(tab, float); g = np.linspace(-90, 90, 1801); i = ((lat + 90) * 10).clip(0, 1800)
    return np.stack([np.interp(i, np.arange(1801), gaussian_filter(np.interp(g, t[:, 0], (t[:, k] / 255) ** 2.2), sig * 10, mode='nearest')) for k in (1, 2, 3)], -1).astype(F)


# correnti a getto (latitudine, velocità, larghezza); vortici (longitudine, latitudine, semiassi, intensità)
JETS = [(-7, 1.0, 3.2), (6.5, .95, 3.0), (-19.5, -.75, 2.0), (-26.5, .5, 1.8), (-31.5, -.35, 1.7), (-36, .42, 1.7), (-39.8, -.3, 1.5), (-43.5, .36, 1.6), (-48, -.22, 1.6), (-53, .3, 1.8), (-59, -.2, 2), (17, -.32, 2.0), (23.5, 1.05, 1.6), (31, -.4, 1.8), (35, .34, 1.6), (39, -.3, 1.6), (43, .3, 1.6), (48, -.2, 1.7), (53, .25, 1.8), (59, -.2, 2)]
GRS = (15., -22.4, 8.2, 5.5)
OVALS = [(-50, -33.5, 2.6, 1.7), (-37, -33.8, 2.2, 1.5), (-25, -33.2, 2.5, 1.7), (-10, -33.6, 2.0, 1.4), (4, -40.5, 2.6, 1.8), (41, -33.4, 2.6, 1.7), (55, -40, 2.2, 1.6), (-20, 40.5, 2.6, 1.8), (30, 19.2, 2.4, 1.3), (-33, 19.0, 2.0, 1.2)]
BARGES = [(-6, 15.6, 3.6, 1.0), (47, 15.4, 3.2, 1.0), (-52, 15.8, 3.0, .9)]


def wind():
    """Funzione di corrente di Giove in due istanti: getti + vortici + turbolenza → mappe di velocità (gradi per passo), griglia da 0,25°."""
    lo, la = np.arange(-110, 110.1, .25, dtype=F), np.arange(-80, 80.1, .25, dtype=F); X, Y = np.meshgrid(lo, la); out = []; g = np.zeros_like(la, float)
    for l, v, s in JETS: g += v * np.exp(-((la - l) / s) ** 2)
    belt = np.exp(-((la + 14) / 5.5) ** 2) + .85 * np.exp(-((la - 12.5) / 5) ** 2); amp = (.22 + .70 * belt + .34 * sstep(36, 54, np.abs(la)) - .08 * np.exp(-(la / 4) ** 2))[:, None].astype(F)
    wake = np.exp(-((X - GRS[0] + 27) / 19) ** 2 - ((Y + 15.5) / 3.6) ** 2); amp = amp + 1.15 * wake
    vort = np.zeros(X.shape, F)
    for x, y, a, b, s in [(*GRS, 1.7)] + [(*o, .62) for o in OVALS] + [(*o, -.40) for o in BARGES]: q = np.sqrt(((X - x) / a) ** 2 + ((Y - y) / b) ** 2); vort += (-s if y < 0 else s) * np.exp(-(q / 1.05) ** 2.6); amp = amp * (1 - .85 * np.exp(-(q / 1.25) ** 4))
    psi0 = -np.cumsum(g) * .25 * .42
    for sd in (221, 226):
        n = fbm(X * F(.72), Y, 1 / 9., 1, sd, 1) * 1.15 + fbm(X * F(.72), Y, 1 / 4.6, 2, sd + 1, 1.35) * .62 + fbm(X * F(.8), Y, 1 / 2.0, 2, sd + 2, 1.5) * .17
        p = psi0[:, None].astype(F) + n * amp + vort; py, px = np.gradient(p, .25); out.append((-py, px))                    # velocità = rotore della funzione di corrente
    return out


def jupiter(vw, L):
    lat, lon = latlon(vw, -14, 4, 0); wd = wind(); la, lo = lat.astype(F).copy(), lon.astype(F).copy(); N = 46
    # si risale la corrente: da ogni pixel fino al punto da cui il gas è partito
    def job(q):
        a, b = la[q], lo[q]
        for k in range(N):
            f = .5 + .5 * math.cos(k / N * math.pi * 1.6); ii, jj = (a + 80) * 4, (b + 110) * 4; U0, V0, U1, V1 = [map_coordinates(t, (ii, jj), order=1, mode='nearest', prefilter=False) for t in (*wd[0], *wd[1])]; u, v = U0 * F(f) + U1 * F(1 - f), V0 * F(f) + V1 * F(1 - f); b = b - u / np.maximum(np.cos(np.radians(a)), .3); a = a - v
        la[q], lo[q] = a, b
    par(job, la.shape[0], 32)
    n1 = fbm(lo * F(.35), la, 1 / 7., 4, 231, .8); n2 = fbm(lo * F(.45), la, 1 / 2.6, 4, 232, .6); n3 = fbm(lo * F(.16), la, .8, 3, 234, .5)
    gx, gy = (lo * F(.22) + lon * F(.78) - F(GRS[0])) / F(GRS[2]), (la * F(.22) + lat * F(.78) - F(GRS[1])) / F(GRS[3]); g = np.sqrt(gx * gx + gy * gy); push = 4.6 * np.exp(-(g / 1.55) ** 2) * np.sign(gy) * sstep(0, .8, np.abs(gy) + .2)
    C = bands(JUP, la - push + 1.5 * n1 + .5 * n2)
    lum = 1 + .20 * n1 + .22 * n2 + .13 * n3; C *= lum[..., None]; C *= 1 + (.10 * n2 + .06 * n1)[..., None] * np.array([-.6, .2, 1.0], F)
    # festoni grigio-azzurri al bordo della zona equatoriale, pennacchi chiari nella scia della Macchia Rossa e nella fascia nord
    s = np.sin(np.radians(lo) * 12 + 1.2 * n1); fe = np.exp(-((la - 6.4 + 1.2 * n2) / 1.5) ** 2) * sstep(.1, .8, s) * .85 + np.exp(-((la - 2.2) / 1.1) ** 2) * sstep(.2, 1, np.sin(np.radians(lo) * 12 + 2.2)) * .35; C += (srgb(130, 119, 110).astype(F) - C) * np.clip(fe, 0, .8)[..., None]
    wk = np.exp(-((lo - GRS[0] + 26) / 19) ** 2 - ((la + 15.5) / 3.0) ** 2) * sstep(.02, .30, n2 + .3 * n3) + .8 * np.exp(-((la - 11.5) / 2.6) ** 2) * sstep(.28, .5, fbm(lo * F(.3), la, 1 / 3.6, 3, 236, .7)); C += (srgb(232, 222, 200).astype(F) - C) * np.clip(wk * .8, 0, .85)[..., None]
    # Grande Macchia Rossa: bordo irregolare, cuore più scuro, incavo chiaro intorno
    red = srgb(192, 112, 80).astype(F) * (1 + .60 * n2 + .20 * np.sin(g * 11 + 3 * n1) * sstep(.15, .5, g) - .22 * (1 - sstep(.05, .5, g)) - .20 * np.exp(-((g - .86) / .10) ** 2))[..., None]; hol = np.exp(-((g - 1.28) / .22) ** 2) * (.62 + .5 * n2); C += (srgb(232, 218, 194).astype(F) - C) * np.clip(hol, 0, .8)[..., None]; C += (red - C) * F(.92) * (1 - sstep(.66, 1.14, np.sqrt(((lon - F(GRS[0])) / F(GRS[2])) ** 2 + ((lat - F(GRS[1])) / F(GRS[3])) ** 2) * F(.5) + g * F(.5) + .10 * n2))[..., None]
    for x, y, a, b in OVALS: o = np.exp(-(((lo - x) / a) ** 2 + ((la - y) / b) ** 2) ** 1.6); C += (srgb(236, 228, 210).astype(F) - C) * (o * .80)[..., None]
    for x, y, a, b in BARGES: o = np.exp(-(((lo - x) / a) ** 2 + ((la - y) / b) ** 2) ** 1.6); C += (srgb(104, 58, 40).astype(F) - C) * (o * .75)[..., None]
    sh = np.sqrt((lon - 37) ** 2 * .85 + (lat - 12) ** 2); C *= (1 - .94 * (1 - sstep(1.5, 2.4, sh)))[..., None]                      # ombra di un satellite
    return np.maximum(C, 0) * ball(vw, L, limb=.60)[..., None] * F(1.10)


def ring_tau(s):
    """Opacità e chiarore degli anelli di Saturno in funzione del raggio (in raggi del pianeta)."""
    fine = fbm(s * 1.0, s * 0 + .3, 46, 5, 231, .35); mid = fbm(s * 1.0, s * 0 + 4.3, 14, 3, 235, .6)
    C, B, A = sstep(1.235, 1.27, s) * (1 - sstep(1.505, 1.53, s)), sstep(1.515, 1.55, s) * (1 - sstep(1.94, 1.952, s)), sstep(2.022, 2.034, s) * (1 - sstep(2.262, 2.272, s))
    op = (.13 + .10 * sstep(1.25, 1.5, s)) * C * (1 + .9 * fine) + (.90 + .22 * fine + .16 * mid) * B + .06 * sstep(1.95, 1.965, s) * (1 - sstep(2.015, 2.025, s)) + (.64 + .12 * fine + .07 * sstep(2.03, 2.06, s) * (1 - sstep(2.06, 2.10, s))) * A
    op = op * (1 - .85 * np.exp(-((s - 2.214) / .006) ** 2)); br = (.42 + .3 * fine) * C + (.80 + .42 * fine + .30 * mid + .16 * sstep(1.60, 1.78, s)) * B + (.74 + .16 * fine) * A; return np.clip(op, 0, .97).astype(F), np.clip(br, .1, 1.3).astype(F)


def saturn(sky, x, y, w, px, cx, cy, R, roll=-117., tilt=23.):
    """Polo visibile proiettato nella direzione roll; il Sole sta una trentina di gradi sopra gli anelli, dalla parte che vediamo."""
    L = unit(tosun(cx, cy) + np.array([0, 0, .04])); a, t = math.radians(roll), math.radians(tilt); N = np.array([math.cos(t) * math.cos(a), math.cos(t) * math.sin(a), math.sin(t)]); ex = np.array([-math.sin(a), math.cos(a), 0])
    e = R * 2.4; v = Win(x, y, w, px, cx - e, cy - e, cx + e, cy + e, 4 if R * px / w < 115 else 2)
    if not v.ok: return
    X, Y = v.grid(); X, Y = (X - F(cx)) / F(R), (F(cy) - Y) / F(R); ob = F(.10)
    # anelli: punto sul piano, distanza dal centro, ombra del pianeta
    zr = -(X * F(N[0]) + Y * F(N[1])) / F(N[2]); s = np.sqrt(X * X + Y * Y + zr * zr); op, br = ring_tau(s); pl = X * F(L[0]) + Y * F(L[1]) + zr * F(L[2]); dl = np.sqrt(np.maximum(s * s - pl * pl, 0)); shade = 1 - (1 - sstep(.945, .985, dl)) * (pl < 0); el = float(np.dot(N, L))
    rc = br[..., None] * np.array([1.0, .79, .53], F) * (shade * F(.50 + .62 * el))[..., None]
    # globo schiacciato ai poli, con l'ombra degli anelli
    ax = X * F(N[0] / math.cos(t)) + Y * F(N[1] / math.cos(t)); r2 = (X * X + Y * Y) + 2 * ob * ax * ax; z = np.sqrt(np.maximum(1 - r2, 0)); cov = np.clip((1 - np.sqrt(r2)) * F(R * v.u * v.ss) + .5, 0, 1)
    lat = np.degrees(np.arcsin(np.clip(X * F(N[0]) + Y * F(N[1]) + z * F(N[2]), -1, 1))); lon = np.arctan2(X * F(ex[0]) + Y * F(ex[1]), z).astype(F); la = np.radians(lat).astype(F)
    n1 = fbm(lon * .8, la * 7, 2.2, 4, 232, .75); C = bands(SAT, lat + .8 * n1, 1.5) * (1 + .10 * fbm(lon * .12, la * 24, 2.2, 3, 233, .5) + .04 * n1)[..., None]
    d = X * F(L[0]) + Y * F(L[1]) + z * F(L[2]); m = sstep(-.10, .24, d) * np.clip(d * .92 + .08, 0, 1) ** .85 * np.maximum(z, .02) ** .34
    tt = -(X * F(N[0]) + Y * F(N[1]) + z * F(N[2])) / F(el); hs = np.sqrt((X + tt * F(L[0])) ** 2 + (Y + tt * F(L[1])) ** 2 + (z + tt * F(L[2])) ** 2).astype(F); m = m * (1 - .80 * np.where(tt > 0, ring_tau(hs)[0], 0)); G = C * m[..., None] * np.array([1.72, 1.40, 1.0], F)
    q = sky[v.q]; base = np.repeat(np.repeat(q, v.ss, 0), v.ss, 1); o, cv = op[..., None], cov[..., None]; front = (zr > 0)[..., None]
    img = np.where(front, (base * (1 - cv) + G * cv) * (1 - o) + rc * o, (base * (1 - o) + rc * o) * (1 - cv) + G * cv); sky[v.q] = v.down(img)


def venus(vw, L):
    lat, lon = latlon(vw, 8, 0); a, b = np.radians(lon).astype(F), np.radians(lat).astype(F); w1 = fbm(a, b * 2, 1.6, 5, 241, .8); y = b - .55 * np.abs(b) * np.cos(a * .9 + .3); s = fbm(a * .7 + y * 1.0 + .3 * w1, y * 4.2 + .25 * w1, 2.0, 6, 242, .65, ppr=vw.ppr / 2)
    C = srgb(236, 214, 168) * (1 + .30 * s[..., None]) ; C = C + (srgb(200, 158, 106) - C) * np.clip(.5 * fbm(a, y * 3, 2.6, 4, 243, .6) + .12, 0, 1)[..., None]; return C * ball(vw, L, soft=.16, limb=.42)[..., None] * 1.25


def mercury(vw, L):
    U, V, pp = vw.U, vw.V, vw.ppr; h = fbm(U, V, 3, 7, 251, .85, ppr=pp) * F(.004); alb = np.zeros(vw.shape, F); wr = fbm(U, V, 12, 4, 252, .8, ppr=pp); small_craters(vw, h, alb, .14, .16, 25, warp=wr, ve=2.6, bright=.35, km=2440, a_px=1.0)
    mu0, mu, lit, _ = surface(vw, h, L); A = .34 * (1 + .4 * fbm(U, V, 3, 6, 253, .6, ppr=pp)) + alb * .8; m = np.clip(mu0, 0, 1); I = (1.1 * m / (m + mu) + .55 * m) * lit * A; return I[..., None] * np.array([1.06, .97, .86])


def moonlet(C):
    return lambda vw, L: np.array(C) * (1 + .5 * fbm(vw.U, vw.V, 3, 4, 261, .6))[..., None] * np.clip(vw.px_ * L[0] + vw.py_ * L[1] + vw.pz * L[2], 0, 1)[..., None]


BODIES = [(*JUPITER, 28.5, jupiter), (*VENUS, 9.6, venus), (*MERCURY, 5.6, mercury), (111, 598.5, 1.15, moonlet((.80, .66, .30))), (196, 624, 1.0, moonlet((.80, .76, .68))), (216, 628.5, 1.55, moonlet((.50, .44, .36))), (84, 590, 1.45, moonlet((.34, .30, .27)))]


# ---------------------------------------------------------------- asteroidi, orbite, cometa
def clear(X, Y):
    """0 attorno alla Terra e a Marte: lì il cielo lo disegna già il mondo figlio, e niente resta tagliato dal suo bordo."""
    return sstep(41, 76, np.hypot(X - EARTH[0], Y - EARTH[1])) * sstep(41, 76, np.hypot(X - MARS[0], Y - MARS[1]))


def asteroids(sky, x, y, w, px):
    rs = np.random.default_rng(27); n = 5200; r = 322 + rs.normal(0, 9.5, n) + 2.5 * np.sin(rs.uniform(0, 6.28, n)); gap = (np.abs(r - 316.5) < 1.3) | (np.abs(r - 328) < 1.5); r = np.where(gap, r + 3.4, r); th = rs.uniform(0, 2 * np.pi, n); a = .10 * (1 - rs.uniform(0, 1, n)) ** -.42; a = np.minimum(a, 1.9); al = rs.uniform(.35, 1, n); tc = rs.normal(0, 1, n)
    PX, PY = 500 + r * np.cos(th), 500 - r * np.sin(th); u = px / w; cl = clear(PX, PY); s = (np.hypot(PX - JUPITER[0], PY - JUPITER[1]) > 34) & (cl > .3); dust = s & (a * u < 1.3)
    splat(sky, x, y, w, PX[dust], PY[dust], (a ** 2 * al * cl)[dust] * .62, (1.0, .86, .70), .10)
    for i in np.nonzero(s & ~dust & (a > .02))[0]:
        q = a[i] * 1.6; v = Win(x, y, w, px, PX[i] - q, PY[i] - q, PX[i] + q, PY[i] + q, 3); ro = rs.uniform(0, 6.28)
        if not v.ok: continue
        X, Y = v.grid(); X, Y = (X - F(PX[i])) / F(a[i]), (F(PY[i]) - Y) / F(a[i]); k = a[i] * u * 3
        el = .62 + .3 * al[i]; X2 = X * math.cos(ro) + Y * math.sin(ro); Y2 = (Y * math.cos(ro) - X * math.sin(ro)) / el; nz = fbm(X + i * 3.1, Y, .95, 4, 271, 1.15); q2 = X2 ** 2 + Y2 ** 2 + .60 * nz; z = np.sqrt(np.maximum(1 - q2, 0)); cov = np.clip((1 - q2) * k * .5 + .5, 0, 1)
        gy, gx = np.gradient(gaussian_filter(z + .10 * fbm(X - i, Y, 3.2, 3, 272, .9), max(.6, .05 * k)) * k * .75); L = tosun(PX[i], PY[i], .35); d = (-gx * L[0] + gy * L[1] + L[2]) / np.sqrt(1 + gx * gx + gy * gy); col = np.clip(d, 0, 1)[..., None] * (.13 + .15 * al[i]) * np.array([1.08, .95, .80 - .05 * tc[i]]) * (1 + .3 * nz[..., None])
        sky[v.q] = sky[v.q] * (1 - v.down(cov)[..., None]) + v.down(col * cov[..., None]).astype(F)


def orbits(sky, x, y, w, px):
    """Orbite sottilissime, che svaniscono vicino a ogni pianeta (a strisce, per non riempire la memoria)."""
    th = max(.30, .75 * w / px); g = ((np.arange(px) + .5) / px - .5) * w; near = [(*c, r) for c, r in ((JUPITER, 28.5), (SATURN, 40), (VENUS, 9.6), (MERCURY, 5.6))]
    def job(q):
        X, Y = np.meshgrid((x + g).astype(F), (y + g[q]).astype(F)); d = np.hypot(X - 500, Y - 500); an = np.arctan2(500 - Y, X - 500); o = np.zeros(X.shape, F)
        for R, bx, by in ORBITS:
            t = (an - F(math.atan2(500 - by, bx - 500))) % F(2 * np.pi) / F(2 * np.pi); o += np.exp(-((d - F(R)) / F(th)) ** 2) * (.007 + .024 * (1 - t) ** 3) * F((.30 / th) ** .5)
        for cx, cy, r in near: o *= sstep(r * 1.08, r * 1.9, np.hypot(X - F(cx), Y - F(cy)))
        o *= clear(X, Y)
        for k, c in enumerate((.62, .76, 1.0)): sky[q][..., k] += o * F(c)
    par(job, px, 128)


def comet(sky, x, y, w, px):
    """Cometa: chioma verdastra, coda di polvere larga e curva con striature, coda di ioni sottile e azzurra; tutte e due lontano dal Sole."""
    cx, cy = COMET; T = 150; v = Win(x, y, w, px, cx - 30, cy - T, cx + T, cy + 30)
    if not v.ok: return
    X, Y = v.grid(); u = np.array([cx - 500., cy - 500.]); u /= np.linalg.norm(u); a, b = (X - cx) * F(u[0]) + (Y - cy) * F(u[1]), -(X - cx) * F(u[1]) + (Y - cy) * F(u[0]); q = np.maximum(a, 0).astype(F); r = np.hypot(a, b)
    n = fbm(a * F(.014), b / (1.1 + q * .030) * F(.62), 1, 5, 281, .6); ion = np.exp(-(b / (.55 + q * .020)) ** 2) * np.exp(-q / 52) * sstep(-1, 1.5, a) * np.clip(.62 + 1.3 * n, .02, 2)
    # polvere: in ogni punto conta l'angolo rispetto all'asse (particelle più fini = più vicine all'asse) e la distanza
    bb = -(b + q ** 1.55 * F(.0165)); wd = .9 + q * F(.150); f = bb / wd; st = fbm(np.arctan2(bb, q + 2) * 5.0, r * F(.010), 2.2, 5, 283, .7); st2 = fbm((a * .8 + bb * 1.7) * F(.075), (a * .5 - bb * .3) * F(.012), 1, 4, 284, .7)
    dust = np.exp(-np.where(f > 0, f * .85, f * 1.7) ** 2) * np.exp(-q / 46) * sstep(-1.2, 1.5, a) * np.clip(.90 + .42 * st + .24 * st2, .1, 2) / (1 + q * F(.012))
    co = np.exp(-(r / 1.55) ** 1.0) * 1.5 + 1.6 * np.exp(-(r / .50) ** 2) + .05 / (1 + (r / 3.2) ** 2) ** 1.5; s = sky[v.q]; ed = (sstep(0, 25, X - F(cx - 30)) * sstep(0, 40, F(cx + T) - X) * sstep(0, 40, Y - F(cy - T)) * sstep(0, 25, F(cy + 30) - Y))[..., None]
    s += ed * ((ion * .15)[..., None] * np.array([.40, .72, 1.30], F) + (dust * .25)[..., None] * np.array([1.12, .95, .72], F) + co[..., None] * np.array([.80, .96, .86], F))


def image(x, y, w, px):
    sky = stars(x, y, w, px, 2, 560, .62, base=(0, 0, 0)).astype(F)
    for b in (EARTH, MARS):                                                                       # niente stelle dietro ai mondi figli
        v = Win(x, y, w, px, b[0] - 76, b[1] - 76, b[0] + 76, b[1] + 76)
        if v.ok: sky[v.q] *= clear(*v.grid())[..., None]
    rs = np.random.default_rng(29); n = 3600; t, o = rs.uniform(-700, 700, n), rs.normal(0, 1, n) * np.where(rs.uniform(0, 1, n) < .55, 95, 420); SX, SY = 520 + t * .80 - o * .60, 640 - t * .60 - o * .80        # stelline: una traccia di Via Lattea
    splat(sky, x, y, w, SX, SY, (.018 * (1 - rs.uniform(0, 1, n)) ** -.55).clip(0, .22) * clear(SX, SY), (.95, .97, 1.08), .10)
    orbits(sky, x, y, w, px); comet(sky, x, y, w, px); asteroids(sky, x, y, w, px); corona(sky, x, y, w, px)
    vw = View(x, y, w, px, 3 if w > 400 else 2, R=RS, c=(500, 500), pad=0, limb=1.02)
    if vw.ok:
        pose(vw, *sun_disc(vw), sky, 2.4); del vw; m = RS * 1.5; v = Win(x, y, w, px, 500 - m, 500 - m, 500 + m, 500 + m); X, Y = v.grid(); g = np.exp(-np.maximum(np.hypot(X - 500, Y - 500) - RS, 0) / 2.2) * sstep(RS * .80, RS, np.hypot(X - 500, Y - 500)); sky[v.q] += (g * .10)[..., None] * np.array([1.3, .62, .20], F)      # bagliore che lega il disco alla corona
    prominences(sky, x, y, w, px)
    for cx, cy, R, fn in BODIES:
        if abs(cx - x) > w / 2 + R or abs(cy - y) > w / 2 + R: continue
        v = View(x, y, w, px, 4 if R * px / w < 90 else 3 if R * px / w < 200 else 2, R=R, c=(cx, cy), pad=0, limb=1.06)
        if v.ok: pose(v, fn(v, tosun(cx, cy)).astype(F), np.clip((1 - np.sqrt(v.r2)) * v.ppr + .5, 0, 1), sky)
    saturn(sky, x, y, w, px, *SATURN, 19.5)
    # il chiarore del cielo si somma alla fine: il lato in ombra dei pianeti svanisce nel fondo, come in una fotografia
    def job(q): sky[q] = (1 - np.exp(-(np.maximum(sky[q], 0) + SKY.astype(F)) * F(K))) ** F(1 / 2.2)
    par(job, px, 256); return sky


if __name__ == '__main__':
    zl.main(2, image=image, details=[(*EARTH, 240), (*MARS, 240)])
