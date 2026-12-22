"""2 — Sistema solare: Sole con granulazione, macchie, protuberanze e corona; pianeti illuminati davvero dal Sole (numpy puro).

Usa il motore di w16.py (vista sferica, rumore, crateri, ombre). La Terra e Marte non ci sono: sono i mondi figli.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
import zl
from w16 import F, View, fbm, polar, small_craters, surface, stars, sstep, unit
RS = 65.                                              # raggio del Sole
K = 1.25                                              # esposizione finale
ORBITS = [(99.1, 415, 449), (150, 410, 620), (219.8, 680.2, 373.8), (262.5, 300, 330), (364.7, 153, 612), (441.3, 252, 135)]


def srgb(*c): return (np.array(c, float) / 255) ** 2.2


def grid(x, y, w, px):
    g = (np.arange(px) + .5) / px - .5; return np.meshgrid((x + g * w).astype(F), (y + g * w).astype(F))


def tosun(cx, cy, z=.52):
    """Direzione della luce per un corpo in (cx, cy): verso il Sole, con un po' di luce verso la camera (fase quasi piena)."""
    a, b = 500 - cx, cy - 500; n = math.hypot(a, b); q = math.sqrt(1 - z * z); return np.array([a / n * q, b / n * q, z])


def splat(px, x, y, w, X, Y, W, col, sig):
    """Somma punti luminosi (coordinate di scena) sull'immagine; sig = sfocatura in unità di scena."""
    u = px / w; j = np.floor((X - x + w / 2) * u).astype(int); i = np.floor((Y - y + w / 2) * u).astype(int); g = (i >= 0) & (i < px) & (j >= 0) & (j < px)
    a = np.bincount(i[g] * px + j[g], W[g] * u * u, px * px).reshape(px, px).astype(F); return gaussian_filter(a, max(.55, sig * u))[..., None] * np.asarray(col, F)


# ---------------------------------------------------------------- Sole
SPOTS = [(-.34, .22, .060), (-.25, .17, .034), (-.42, .27, .022), (.46, -.26, .050), (.55, -.29, .028), (.38, -.23, .018), (.18, .43, .024), (.24, .45, .014), (-.10, -.50, .022)]
LOOPS = [(152, 10, 21, 34, .10), (146, 5, 8, 26, .3), (31, 7, 11, 26, -.25), (-58, 9, 15, 30, .22), (222, 4.5, 6, 22, -.3), (84, 4, 7, 20, .2)]   # angolo, semiapertura (gradi), altezza (unità), fili, inclinazione


def heat(v):
    """Temperatura → colore (lineare, HDR)."""
    v = np.clip(v, 0, 3)[..., None]; return np.concatenate([1.75 * v ** .95, .56 * v ** 2.05, .085 * v ** 3.9], -1)


def sun_disc(vw):
    U, V, ppr, p = vw.U, vw.V, vw.ppr, vw; mu = p.pz
    wu, wv = fbm(U, V, 5, 5, 201, .8, ppr=ppr), fbm(U, V, 5, 5, 202, .8, ppr=ppr); a, b = U + .035 * wu, V + .035 * wv
    cell = fbm(a, b, 17, 5, 203, .75, mode='ridge', ppr=ppr); bol = fbm(a, b, 34, 4, 209, .45, mode='billow', ppr=ppr); gran = fbm(a, b, 62, 4, 204, .35, ppr=ppr); big = fbm(U, V, 3.4, 6, 205, .7, ppr=ppr)
    act = np.zeros(vw.shape, F); spot = np.ones(vw.shape, F)
    for sx, sy, r in SPOTS:
        d = np.sqrt((p.px_ - sx) ** 2 + (p.py_ - sy) ** 2 + (p.pz - math.sqrt(1 - sx * sx - sy * sy)) ** 2) / r; an = np.arctan2(p.py_ - sy, p.px_ - sx).astype(F); act += np.exp(-(d / 3.6) ** 2) * min(1, r / .03)
        q = d * (1 + .30 * wu + .22 * wv); fil = fbm(an * 7, q * .8, 1, 2, 206, .7); s = .10 + .50 * sstep(.38, .56, q + .05 * fil) + .40 * sstep(.86, 1.12, q + .14 * fil); spot = np.minimum(spot, s + (q > 1.3))
    lat = sstep(.15, .35, np.abs(V + .08 * wu)) * (1 - sstep(.5, .72, np.abs(V)))              # fasce attive
    plage = np.clip(act * (.55 + 1.4 * cell) + lat * np.clip(big * 1.5 - .1, 0, 1) * cell * 1.1, 0, 1.6)
    filam = sstep(.80, .95, fbm(U * .8 + .25 * wu, V * 1.6 + .25 * wv, 2.6, 4, 207, 1.1, mode='ridge', ppr=ppr)) * sstep(-.1, .25, fbm(U, V, 2.2, 2, 208)) * .42
    v = 1.12 + .16 * (.45 - cell) + .42 * (bol + .12) + .14 * gran + .24 * big; v = v * (1 - filam) + .50 * plage * (.7 + .5 * (1 - mu)); v = v * spot
    v = v * (.34 + .66 * mu ** .60)                                                              # oscuramento al bordo
    v = v + .10 * np.clip(1 - mu, 0, 1) ** 6
    return heat(v * 1.10).astype(F), np.clip((1 - np.sqrt(vw.r2)) * ppr + .5, 0, 1)


def corona(X, Y, w, px):
    dx, dy = (X - 500) / RS, (500 - Y) / RS; r = np.sqrt(dx * dx + dy * dy); out = np.zeros(X.shape + (3,), F)
    m = r < 2.85
    if not m.any(): return out
    i, j = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]; q = (slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)); r = r[q]; an = np.arctan2(dy[q], dx[q]).astype(F); lr = np.log(np.maximum(r, .7)).astype(F); h = np.maximum(r - 1, 0)
    # raggi della corona: filamenti radiali su più scale, un po' curvi
    bend = .05 * polar(an, lr, 1.3, .8, 3, 210, .8); a2 = an + bend * np.minimum(h, 1.6)
    s1 = polar(a2, lr, 1.9, .22, 3, 211, .8); s2 = polar(a2, lr, 7, .30, 5, 212, .6); s3 = polar(a2, lr, 26, .45, 4, 213, .4)
    st = np.clip(.60 + 1.25 * s1, .10, 2.2) * np.clip(.85 + .85 * s2 + .50 * s3, .1, 2.4)
    k = (.50 * np.maximum(r, 1) ** -9 + .46 * np.maximum(r, 1) ** -3.6 * st) * (1 - sstep(1.0, 2.75, r)) ** 1.6
    warm = np.array([1.0, .66, .36]); pale = np.array([1.0, .85, .68]); c = warm + (pale - warm) * sstep(1.1, 2.0, r)[..., None]
    g = .55 * np.exp(-h / .10)[..., None] * np.array([1.2, .52, .13])
    # cromosfera e protuberanze "a siepe": rosso H-alfa
    env = np.clip(.020 + .12 * np.clip(polar(an, lr * 0, 2.6, 1, 3, 214, .7) * 1.6 - .12, 0, 1), .012, 1); fl = polar(an + .25 * bend + .05 * polar(an, lr, 9, 14, 3, 215, .7), lr, 24, 26, 5, 216, .6, 'ridge')
    pr = np.exp(-(h / env) ** 1.5) * (.35 + 1.15 * fl); sp = np.exp(-h / (.011 + .008 * np.clip(polar(an, lr, 60, 4, 2, 217, .5), -1, 1)))
    red = (pr * 1.35 + sp * .9)[..., None] * np.array([1.35, .30, .06])
    out[q] = (k[..., None] * c * 1.15 + g + red) * (r > .97)[..., None]; return out


def loops(x, y, w, px):
    """Archi magnetici al bordo e sulle regioni attive: molti fili sottili di plasma."""
    rs = np.random.default_rng(22); PX, PY, W = [], [], []; n = 900
    for an, op, H, k, inc in LOOPS:
        for _ in range(k * 4):
            t = rs.uniform(0, np.pi, n); f = rs.uniform(.12, 1.1) ** .6; o = op * f ** .8 * (1 + rs.normal(0, .10)); hh = H * f ** 1.25 * (1 + rs.normal(0, .12)); c = an + rs.normal(0, op * .16)
            th = np.radians(c + o * np.cos(t) + inc * hh * np.sin(t) * .5); r = RS * .985 + hh * np.sin(t) ** .85 + rs.normal(0, .16, n) + .22 * np.sin(t * rs.uniform(3, 7) + rs.uniform(0, 6)) * np.sin(t)
            PX.append(500 + r * np.cos(th)); PY.append(500 - r * np.sin(th)); W.append(np.full(n, .00036 * rs.uniform(0, 1) ** 2.2) * (.20 + .80 * np.abs(np.cos(t)) ** 1.6) * H * f)
    return splat(px, x, y, w, np.concatenate(PX), np.concatenate(PY), np.concatenate(W) , (1.5, .44, .10), .20)


# ---------------------------------------------------------------- pianeti
def ball(vw, C, L, soft=.10, limb=.55, amb=.004):
    """Pianeta gassoso o velato: terminatore morbido, bordo scurito."""
    d = vw.px_ * F(L[0]) + vw.py_ * F(L[1]) + vw.pz * F(L[2]); m = sstep(-soft, soft * 2.2, d) * np.clip(d * .92 + .08, 0, 1) ** .85; return m * np.maximum(vw.pz, .02) ** (limb - .25), d


def latlon(vw, roll, tilt, lon0=0.):
    r, t = math.radians(roll), math.radians(tilt); x, y = vw.px_ * F(math.cos(r)) + vw.py_ * F(math.sin(r)), vw.py_ * F(math.cos(r)) - vw.px_ * F(math.sin(r)); z = vw.pz
    y, z = y * F(math.cos(t)) - z * F(-math.sin(t)) * -1, z * F(math.cos(t)) + y * F(math.sin(t)); return np.degrees(np.arcsin(np.clip(y, -1, 1))), np.degrees(np.arctan2(x, z)) + lon0


JUP = [(-90, 108, 102, 98), (-66, 132, 122, 112), (-52, 164, 148, 130), (-43, 192, 174, 150), (-38, 150, 128, 106), (-33, 214, 198, 172), (-28.5, 190, 166, 138), (-24, 232, 220, 198), (-20.5, 158, 104, 72), (-16, 190, 146, 108), (-11, 138, 86, 58), (-7, 176, 132, 98), (-4, 232, 219, 192),
       (0, 214, 192, 156), (4, 236, 224, 200), (7, 196, 150, 108), (10, 140, 80, 50), (15, 152, 94, 62), (18.5, 206, 176, 144), (23, 232, 220, 196), (27, 170, 128, 96), (31, 206, 186, 160), (40, 172, 152, 130), (50, 146, 132, 118), (66, 122, 113, 106), (90, 104, 99, 97)]
SAT = [(-90, 150, 132, 100), (-60, 176, 155, 118), (-35, 200, 178, 136), (-20, 214, 192, 148), (-8, 228, 208, 166), (0, 236, 220, 182), (8, 222, 200, 156), (18, 210, 184, 138), (26, 220, 197, 152), (38, 198, 172, 128), (52, 184, 160, 122), (66, 164, 146, 116), (78, 140, 130, 112), (90, 116, 116, 110)]


def bands(tab, lat):
    t = np.array(tab, float); return np.stack([np.interp(lat, t[:, 0], (t[:, k] / 255) ** 2.2) for k in (1, 2, 3)], -1).astype(F)


def jupiter(vw, L):
    lat, lon = latlon(vw, -14, 4, 0); a, b = np.radians(lon).astype(F), np.radians(lat).astype(F); pp = vw.ppr
    belt = np.exp(-((np.abs(lat) - 13) / 8) ** 2); w1 = fbm(a * 1.5, b * 5, 2.2, 5, 221, .75, ppr=pp / 3); w2 = fbm(a * 1.6 + .55 * w1, b * 5.5, 4.2, 6, 222, .62, ppr=pp / 3)
    # Grande Macchia Rossa: le bande le girano attorno
    gx, gy = (lon - 16) / 10.5, (lat + 22) / 6.0; g = np.sqrt(gx * gx + gy * gy); push = 5.0 * np.exp(-(g / 1.45) ** 2) * np.sign(gy) * sstep(0, .8, np.abs(gy) + .2)
    wake = np.exp(-((lon + 14) / 24) ** 2 - ((lat + 15) / 5) ** 2)
    la = lat - push + (1.5 + 2.2 * belt + 3.4 * wake) * w2 + 1.0 * w1
    fest = np.clip(np.sin(a * 13 + 2.5 * w1) - .15, 0, 1) * np.exp(-((lat - 5.5 + 2.5 * np.sin(a * 13 + 1)) / 2.6) ** 2)                       # festoni bluastri
    C = bands(JUP, la); C = C * (1 - .55 * fest[..., None]) + srgb(104, 104, 112) * (.55 * fest)[..., None]
    C *= (1 + .20 * w2 + .12 * fbm(a * 1.4 + .4 * w2, b * 7, 9, 5, 223, .5, ppr=pp / 3))[..., None]
    sw = fbm(gx * 1.2 + .4 * gy, g * 3.0, 1.2, 3, 224); red = srgb(182, 98, 66) * (1 + .5 * sw[..., None]); k = (1 - sstep(.72, .98, g))[..., None]; hol = np.exp(-((g - 1.14) / .20) ** 2)[..., None] * .65
    C = C * (1 - hol) + srgb(236, 224, 204) * hol; C = C * (1 - k) + red * k
    for lo, la0, s in [(-52, -33, 1.7), (-38, -33.5, 1.5), (-24, -33, 1.8), (-9, -33.4, 1.4), (6, -40, 1.6), (38, -33, 1.7), (-20, 39, 1.8)]:
        o = np.exp(-(((lon - lo) / (s * 1.5)) ** 2 + ((lat - la0) / s) ** 2) ** 1.5)[..., None] * .8; C = C * (1 - o) + srgb(240, 232, 218) * o
    sh = (lon - 34) ** 2 * .9 + (lat - 14) ** 2; C *= (1 - .93 * (1 - sstep(5, 13, sh)))[..., None]                                      # ombra di un satellite
    m, d = ball(vw, C, L, limb=.62); return C * m[..., None] * 1.12


def ring_tau(s):
    """Opacità e chiarore degli anelli di Saturno in funzione del raggio (in raggi del pianeta)."""
    fine = fbm(s * 1.0, s * 0 + .3, 46, 5, 231, .35); op = .16 * sstep(1.235, 1.26, s) * (1 - sstep(1.50, 1.53, s)) * (1 + .7 * fine) + (.90 + .30 * fine) * sstep(1.515, 1.55, s) * (1 - sstep(1.945, 1.96, s)) + .07 * sstep(1.95, 1.97, s) * (1 - sstep(2.02, 2.03, s)) + (.66 + .16 * fine) * sstep(2.02, 2.035, s) * (1 - sstep(2.262, 2.275, s))
    op = op * (1 - .8 * np.exp(-((s - 2.214) / .007) ** 2)); return np.clip(op, 0, .97), .80 + .34 * fine + .16 * sstep(1.55, 1.8, s) - .12 * sstep(2.0, 2.05, s)


def saturn(sky, x, y, w, px, cx, cy, R):
    L = tosun(cx, cy); L = unit(L + np.array([0, 0, .12])); roll, tilt = math.radians(24), math.radians(24); ex = np.array([math.cos(roll), math.sin(roll), 0]); ey = np.array([-math.sin(roll) * math.sin(tilt), math.cos(roll) * math.sin(tilt), -math.cos(tilt)]); N = np.cross(ey, ex) * -1; N = N if N[2] > 0 else -N
    ss = 3; st = w / px; e = R * 2.4; j0, j1 = int(max((cx - e - x + w / 2) / st, 0)), int(min((cx + e - x + w / 2) / st + 1, px)); i0, i1 = int(max((cy - e - y + w / 2) / st, 0)), int(min((cy + e - y + w / 2) / st + 1, px))
    if j1 <= j0 or i1 <= i0: return sky
    X, Y = np.meshgrid((x - w / 2 + (j0 + (np.arange((j1 - j0) * ss) + .5) / ss) * st - cx) / R, (cy - (y - w / 2 + (i0 + (np.arange((i1 - i0) * ss) + .5) / ss) * st)) / R); X, Y = X.astype(F), Y.astype(F)
    # anelli: punto sul piano, distanza dal centro, ombra del pianeta
    zr = -(X * N[0] + Y * N[1]) / N[2]; s = np.sqrt(X * X + Y * Y + zr * zr); op, br = ring_tau(s); pl = X * L[0] + Y * L[1] + zr * L[2]; dl = np.sqrt(np.maximum(s * s - pl * pl, 0)); shade = 1 - (1 - sstep(.955, 1.0, dl)) * (pl < 0)
    face = .78 if np.dot(N, L) > 0 else .30; rc = np.stack([br * 1.0, br * .85, br * .66], -1) * (face * shade * .92)[..., None] + .002
    # globo con ombra degli anelli
    r2 = X * X + (Y * 1.0) ** 2 ; ob = 1 + .10 * (X * -math.sin(roll) + Y * math.cos(roll)) ** 2; r2 = r2 * ob; z = np.sqrt(np.maximum(1 - r2, 0)); cov = np.clip((1 - np.sqrt(r2)) * R / st * ss + .5, 0, 1)
    lat = np.degrees(np.arcsin(np.clip(X * N[0] + Y * N[1] + z * N[2], -1, 1))); lon = np.arctan2(X * ex[0] + Y * ex[1], z).astype(F); C = bands(SAT, lat + .9 * fbm(lon * 1.5, np.radians(lat).astype(F) * 8, 3, 4, 232, .7)) * (1 + .05 * fbm(lon, np.radians(lat).astype(F) * 14, 4, 3, 233, .5))[..., None]
    d = X * L[0] + Y * L[1] + z * L[2]; m = sstep(-.08, .2, d) * np.clip(d * .92 + .08, 0, 1) ** .85 * np.maximum(z, .02) ** .3
    t = -(X * N[0] + Y * N[1] + z * N[2]) / np.dot(L, N); hs = np.sqrt((X + t * L[0]) ** 2 + (Y + t * L[1]) ** 2 + (z + t * L[2]) ** 2).astype(F); m = m * (1 - .62 * np.where(t > 0, ring_tau(hs)[0], 0)); G = C * m[..., None] * np.array([1.36, 1.28, 1.14], F)
    front = (zr > z) | (r2 >= 1); base = np.repeat(np.repeat(sky[i0:i1, j0:j1], ss, 0), ss, 1)
    o = op[..., None]; back = base * (1 - o) + rc * o; img = np.where((r2 < 1.05)[..., None], back * (1 - cov[..., None]) + G * cov[..., None], back); fr = (front & (r2 < 1.05))[..., None]; img = np.where(fr & (zr > 0)[..., None], (base * (1 - cov[..., None]) + G * cov[..., None]) * (1 - o) + rc * o, img)
    sky[i0:i1, j0:j1] = img.reshape(i1 - i0, ss, j1 - j0, ss, 3).mean((1, 3)); return sky


def venus(vw, L):
    lat, lon = latlon(vw, 8, 0); a, b = np.radians(lon).astype(F), np.radians(lat).astype(F); w1 = fbm(a, b * 2, 1.6, 5, 241, .8); y = b - .55 * np.abs(b) * np.cos(a * .9 + .3); s = fbm(a * .7 + y * 1.0 + .3 * w1, y * 4.2 + .25 * w1, 2.0, 6, 242, .65, ppr=vw.ppr / 2)
    C = srgb(236, 214, 168) * (1 + .34 * s[..., None]) ; C = C + (srgb(196, 150, 96) - C) * np.clip(.5 * fbm(a, y * 3, 2.6, 4, 243, .6) + .12, 0, 1)[..., None]; m, d = ball(vw, C, L, soft=.16, limb=.42); return C * m[..., None] * 1.25


def mercury(vw, L):
    U, V, pp = vw.U, vw.V, vw.ppr; h = fbm(U, V, 3, 7, 251, .85, ppr=pp) * F(.004); alb = np.zeros(vw.shape, F); wr = fbm(U, V, 12, 4, 252, .8, ppr=pp); small_craters(vw, h, alb, .14, .16, 25, warp=wr, ve=2.6, bright=.35, km=2440, a_px=1.0)
    mu0, mu, lit, _ = surface(vw, h, L); A = .34 * (1 + .4 * fbm(U, V, 3, 6, 253, .6, ppr=pp)) + alb * .8; m = np.clip(mu0, 0, 1); I = (1.1 * m / (m + mu) + .55 * m) * lit * A; return I[..., None] * np.array([1.06, .97, .86])


def moonlet(C):
    return lambda vw, L: np.array(C) * (1 + .5 * fbm(vw.U, vw.V, 3, 4, 261, .6))[..., None] * np.clip(vw.px_ * L[0] + vw.py_ * L[1] + vw.pz * L[2], 0, 1)[..., None]


BODIES = [(153, 612, 28.5, jupiter), (410, 620, 9.6, venus), (415, 449, 5.6, mercury), (111, 598.5, 1.15, moonlet((.80, .66, .30))), (196, 624, 1.0, moonlet((.80, .76, .68))), (216, 628.5, 1.55, moonlet((.50, .44, .36))), (84, 590, 1.45, moonlet((.34, .30, .27)))]


# ---------------------------------------------------------------- asteroidi, orbite, cometa
def asteroids(sky, x, y, w, px):
    rs = np.random.default_rng(27); n = 5200; r = 322 + rs.normal(0, 9.5, n) + 2.5 * np.sin(rs.uniform(0, 6.28, n)); gap = (np.abs(r - 316.5) < 1.3) | (np.abs(r - 328) < 1.5); r = np.where(gap, r + 3.4, r); th = rs.uniform(0, 2 * np.pi, n); a = .10 * (1 - rs.uniform(0, 1, n)) ** -.42; a = np.minimum(a, 1.9); al = rs.uniform(.35, 1, n); tc = rs.normal(0, 1, n)
    PX, PY = 500 + r * np.cos(th), 500 - r * np.sin(th); u = px / w; s = np.minimum(np.hypot(PX - 153, PY - 612) / 34, np.hypot(PX - 300, PY - 330) / 47) > 1; dust = s & (a * u < 1.3)
    sky = sky + splat(px, x, y, w, PX[dust], PY[dust], (a ** 2 * al)[dust] * .62, (1.0, .86, .70), .10)
    for i in np.nonzero(s & ~dust)[0]:
        q = a[i] * 1.6; c0, c1, r0, r1 = [int(v) for v in (max((PX[i] - q - x + w / 2) * u, 0), min((PX[i] + q - x + w / 2) * u + 1, px), max((PY[i] - q - y + w / 2) * u, 0), min((PY[i] + q - y + w / 2) * u + 1, px))]
        if c1 <= c0 or r1 <= r0: continue
        ss = 3; X, Y = np.meshgrid((x - w / 2 + (c0 + (np.arange((c1 - c0) * ss) + .5) / ss) / u - PX[i]) / a[i], (PY[i] - (y - w / 2 + (r0 + (np.arange((r1 - r0) * ss) + .5) / ss) / u)) / a[i]); X, Y = X.astype(F), Y.astype(F)
        ro = rs.uniform(0, 6.28); el = .62 + .3 * al[i]; X2 = X * math.cos(ro) + Y * math.sin(ro); Y2 = (Y * math.cos(ro) - X * math.sin(ro)) / el; nz = fbm(X + i * 3.1, Y, .95, 4, 271, 1.15); q2 = X2 ** 2 + Y2 ** 2 + .60 * nz; z = np.sqrt(np.maximum(1 - q2, 0)); cov = np.clip((1 - q2) * a[i] * u * ss * .5 + .5, 0, 1)
        gy, gx = np.gradient(gaussian_filter(z + .10 * fbm(X - i, Y, 3.2, 3, 272, .9), max(.6, .05 * a[i] * u * ss)) * a[i] * u * ss * .75); L = tosun(PX[i], PY[i], .35); d = (-gx * L[0] + gy * L[1] + L[2]) / np.sqrt(1 + gx * gx + gy * gy); col = np.clip(d, 0, 1)[..., None] * (.13 + .15 * al[i]) * np.array([1.08, .95, .80 - .05 * tc[i]]) * (1 + .3 * nz[..., None]) + .0008
        c = cov.reshape(r1 - r0, ss, c1 - c0, ss, 1).mean((1, 3)); col = (col * cov[..., None]).reshape(r1 - r0, ss, c1 - c0, ss, 3).mean((1, 3)); sky[r0:r1, c0:c1] = sky[r0:r1, c0:c1] * (1 - c) + col
    return sky


def orbits(X, Y, w, px):
    d = np.hypot(X - 500, Y - 500); an = np.arctan2(500 - Y, X - 500); o = 0; th = max(.30, .75 * w / px)
    for R, bx, by in ORBITS:
        t = (an - math.atan2(500 - by, bx - 500)) % (2 * np.pi) / (2 * np.pi); o = o + np.exp(-((d - R) / th) ** 2) * (.007 + .024 * (1 - t) ** 3) * (.30 / th) ** .5
    return o[..., None] * np.array([.62, .76, 1.0])


def comet(X, Y, x, y, w, px, cx=700, cy=716):
    u = np.array([cx - 500., cy - 500.]); u /= np.linalg.norm(u); a, b = (X - cx) * u[0] + (Y - cy) * u[1], -(X - cx) * u[1] + (Y - cy) * u[0]; q = np.maximum(a, 0).astype(F)
    n = fbm((a * .012).astype(F), (b / (1.2 + q * .035) * .55).astype(F), 1, 5, 281, .6); ion = np.exp(-(b / (.7 + q * .022)) ** 2) * np.exp(-q / 46) * (a > -1) * np.clip(.75 + 1.1 * n, .05, 2)
    bb = b - q ** 1.7 * .0085; dust = np.exp(-(bb / (1.0 + q * .115)) ** 2) * np.exp(-q / 30) * (a > -1) * np.clip(.9 + .5 * n, .2, 2); r = np.hypot(a, b); co = np.exp(-(r / 1.5) ** 1.1) * 1.6 + 1.2 * np.exp(-(r / .55) ** 2)
    return (ion * .10)[..., None] * np.array([.42, .72, 1.25]) + (dust * .15)[..., None] * np.array([1.1, .93, .70]) + co[..., None] * np.array([.75, .95, .88])


def image(x, y, w, px):
    X, Y = grid(x, y, w, px); sky = stars(x, y, w, px, 2, 560, .62, base=np.array([.0006, .0007, .0016]) / K).astype(F)
    rs = np.random.default_rng(29); n = 3600; t, o = rs.uniform(-700, 700, n), rs.normal(0, 1, n) * np.where(rs.uniform(0, 1, n) < .55, 95, 420); SX, SY = 520 + t * .80 - o * .60, 640 - t * .60 - o * .80        # stelline: una traccia di Via Lattea
    k = (np.hypot(SX - 680, SY - 374) > 50) & (np.hypot(SX - 300, SY - 330) > 50); sky = sky + splat(px, x, y, w, SX[k], SY[k], (.018 * (1 - rs.uniform(0, 1, n)) ** -.55)[k].clip(0, .22), (.95, .97, 1.08), .10)
    sky = sky + orbits(X, Y, w, px) + comet(X, Y, x, y, w, px); sky = asteroids(sky.astype(F), x, y, w, px); d = np.hypot(X - 500, Y - 500)
    sky = sky + corona(X, Y, w, px)
    vw = View(x, y, w, px, 3 if w > 400 else 2, R=RS, c=(500, 500), pad=0, limb=1.02)
    if vw.ok: sky = vw.compose(*sun_disc(vw), sky)
    sky = sky + loops(x, y, w, px)
    for cx, cy, R, fn in BODIES:
        if abs(cx - x) > w / 2 + R or abs(cy - y) > w / 2 + R: continue
        v = View(x, y, w, px, 4 if R * px / w < 90 else 2, R=R, c=(cx, cy), pad=0, limb=1.06)
        if v.ok: sky = v.compose(fn(v, tosun(cx, cy)).astype(F), np.clip((1 - np.sqrt(v.r2)) * v.ppr + .5, 0, 1), sky)
    sky = saturn(sky.astype(F), x, y, w, px, 252, 135, 19.5)
    return (1 - np.exp(-np.maximum(sky, 0) * K)) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(2, image=image, details=[(680.2, 373.8, 240), (300, 330, 240)])
