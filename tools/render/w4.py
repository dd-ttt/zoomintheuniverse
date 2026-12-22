"""4 — Paese europeo visto dal drone: strade, tetti di tegole, giardini, parco con laghetto, campi attorno.
Tutto procedurale: la pianta (strade → case → particelle) è calcolata in numpy, il suolo è dipinto in numpy, il resto è geometria istanziata;
i prati sono fili d'erba veri (circa 9 milioni, zolle ripetute)."""
import math, os, random, gc, ctypes
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw
import zl
from zl import lin

PERSP = 30
A0, AW = -100, 1200                                    # dominio della pianta a bassa risoluzione: 1 px = 1 unità
smooth = zl.smooth
G = {}                                                 # pianta condivisa


# ------------------------------------------------------------------ geometria piana
def spline(pts, step=2.0):
    p = np.array(pts, float); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(p) - 2):
        n = max(2, int(np.hypot(*(p[i + 1] - p[i])) / step)); t = np.linspace(0, 1, n, endpoint=False)[:, None]; a, b, c, d = p[i - 1:i + 3]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [p[-2:-1]])


def arclen(p):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def at(p, s):
    """punto e tangente alla distanza s lungo la polilinea"""
    L = arclen(p); s = min(max(s, 0), L[-1] - .01); i = min(np.searchsorted(L, s, 'right') - 1, len(p) - 2); t = (p[i + 1] - p[i]); l = np.hypot(*t) + 1e-9
    return p[i] + t * (s - L[i]) / l, t / l


def rect(cx, cy, l, w, a):
    c, s = math.cos(a), math.sin(a); return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))]


def offset(p, d):
    t = np.gradient(p, axis=0); t /= np.hypot(*t.T)[:, None] + 1e-9; return p + np.c_[-t[:, 1], t[:, 0]] * d


def raster(items, x0, y0, w, n):
    """disegna poligoni/linee/dischi → maschera 0..1 (uint8 0..255)"""
    im = Image.new('L', (n, n)); d = ImageDraw.Draw(im); k = n / w; T = lambda p: [((x - x0) * k, (y - y0) * k) for x, y in p]
    for it in items:
        v = it[-1] if isinstance(it[-1], int) and it[0] in 'PLD' and len(it) > {'P': 2, 'L': 3, 'D': 4}[it[0]] else 255
        if it[0] == 'P': d.polygon(T(it[1]), fill=v)
        elif it[0] == 'L': d.line(T(it[1]), fill=v, width=max(1, round(it[2] * k)), joint='curve')
        else: (x, y), = T([(it[1], it[2])]); r = it[3] * k; d.ellipse((x - r, y - r, x + r, y + r), fill=v)
    return np.asarray(im)


def band(p, w, v=255):
    """striscia di larghezza w attorno a una polilinea"""
    p = np.asarray(p, float); return ('P', [tuple(q) for q in np.vstack([offset(p, w / 2), offset(p, -w / 2)[::-1]])], v)


def trim():
    """restituisce al sistema la memoria dei calcoli intermedi"""
    gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass


low = lambda items: raster(items, A0, A0, AW, AW)
LAT = {}


def noise(X, Y, size, seed):
    if seed not in LAT: LAT[seed] = nd.spline_filter(np.random.default_rng(seed).uniform(-1, 1, (256, 256)).astype(np.float32), 3, mode='grid-wrap')
    return nd.map_coordinates(LAT[seed], [Y / size, X / size], order=3, mode='grid-wrap', prefilter=False) * 1.4


def fbm(X, Y, size, seed, o=4):
    return sum(noise(X + 9.1 * i, Y - 5.3 * i, size / 2 ** i, seed + i) * .5 ** i for i in range(o)) / (2 - 2 ** (1 - o))


# ------------------------------------------------------------------ pianta
ROADS = [  # nome, larghezza, marciapiede, punti          (scala: 1 unità ≈ 0.3 m)
    ('A', 24, 6, [(520, -100), (506, 60), (484, 200), (474, 310), (478, 470), (470, 620), (478, 745), (500, 880), (545, 1100)]),
    ('B', 22, 5, [(-100, 372), (60, 330), (230, 300), (380, 296), (474, 300), (580, 288), (710, 262), (870, 262), (1100, 205)]),
    ('C', 22, 5, [(-100, 690), (90, 738), (250, 752), (380, 742), (477, 744), (600, 760), (740, 792), (880, 812), (1100, 880)]),
    ('D', 12, 0, [(126, 318), (130, 400), (140, 480), (134, 600), (146, 744)]),
    ('E', 12, 0, [(292, 298), (296, 220), (326, 150), (400, 112), (497, 108)]),
    ('F', 12, 0, [(706, 263), (702, 190), (660, 122), (590, 96), (502, 96)]),
    ('H', 12, 0, [(306, 750), (312, 820), (360, 868), (430, 884), (500, 880)]),
    ('I', 12, 0, [(668, 774), (672, 830), (630, 884), (560, 902), (506, 896)]),
    ('J', 12, 0, [(344, 747), (350, 660), (346, 560), (354, 440), (350, 296)]),
    ('K', 12, 0, [(800, 262), (808, 420), (800, 560), (812, 700), (818, 803)]),
    ('M', 11, 0, [(296, 225), (380, 214), (440, 206), (484, 203)]),
]
PARK = [(499, 314), (600, 304), (710, 279), (793, 279), (799, 420), (791, 560), (800, 680), (650, 684), (497, 672)]
CHURCH = (592, 188, math.radians(-7))
GARDEN = (250, 520, 108)
LAWN = (600, 395, 62)
COURT = (742, 336, 84, 45, math.radians(-3))
PLAY = (748, 474)
POND = (672, 578, 60, 42)
KIOSK = (546, 622)


def plan():
    rng = np.random.default_rng(44); R = random.Random(44)
    roads = [(n, w, s, spline(p)) for n, w, s, p in ROADS]; G['roads'] = roads
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    rp = 1 + .13 * np.sin(2 * th + 1) + .08 * np.sin(3 * th + 2.2) + .035 * np.sin(5 * th); px, py, pa, pb = POND; pond = np.c_[px + pa * rp * np.cos(th), py + pb * rp * np.sin(th)]; G['pond'] = pond
    ring = np.vstack([np.c_[px + (pa + 17) * rp * np.cos(th), py + (pb + 16) * rp * np.sin(th)]] * 2)[:122]
    G['paths'] = [(spline([(492, 478), (560, 500), (630, 505), (700, 508), (722, 440), (797, 420)]), 6.5), (ring, 6), (spline([(694, 283), (684, 340), (690, 420), (690, 508)]), 6), (spline([(600, 604), (570, 612), (530, 640), (494, 650)]), 6),
                  (spline([(740, 610), (770, 630), (800, 634)]), 5), (spline([(546, 622), (560, 655), (590, 676)]), 5), (spline([(705, 505), (728, 490), (742, 480)]), 5)]
    walk = low([band(p, w + 2 * s) for _, w, s, p in roads]); G['walk'] = walk
    cx, cy, ca = CHURCH; plaza = [(508, 128), (600, 112), (668, 150), (690, 200), (690, 250), (600, 268), (503, 282)]; G['plaza'] = plaza
    occ = (walk > 0) | (low([('P', PARK), ('P', plaza), ('P', rect(GARDEN[0], GARDEN[1], 122, 122, 0))]) > 0)
    yy, xx = np.mgrid[0:AW, 0:AW] + A0 + .5; rad = np.hypot(xx - 500, yy - 500)
    houses, drives, patios = [], [], []

    def cells(x, y, l, w, a, st=1.5):
        u, v = np.meshgrid(np.arange(-l / 2, l / 2 + .1, st), np.arange(-w / 2, w / 2 + .1, st)); c, s = math.cos(a), math.sin(a)
        i = np.clip((y + u * s + v * c - A0).astype(int), 0, AW - 1); j = np.clip((x + u * c - v * s - A0).astype(int), 0, AW - 1); return i, j

    def put(x, y, l, w, a, margin, **k):
        if math.hypot(x - 500, y - 500) > 392 or occ[cells(x, y, l + 2 * margin, w + 2 * margin, a)].any(): return None
        occ[cells(x, y, l, w, a)] = True; h = dict(x=x, y=y, l=l, w=w, a=a, **k); houses.append(h); return h
    # case fissate a mano: quella del giardino privato e una vicina
    put(252, 436, 50, 29, .03, 0, kind='gable', h=20, wing=(-12, 17, 11), col=0, front=None)
    drives.append(('L', [(140, 442), (180, 447), (230, 446)], 8))
    occ[cells(182, 445, 90, 11, .04)] = True
    dense = lambda x, y: math.hypot(x - 474, y - 270) < 125
    for n, w, sw, p in roads:                          # lottizzazione lungo le strade
        T = arclen(p)[-1]
        for side in (1, -1):
            s = R.uniform(5, 20)
            while s < T - 5:
                (x, y), t = at(p, s); de = dense(x, y); nrm = np.array([-t[1], t[0]]) * side
                l, wd = (R.uniform(28, 44), R.uniform(26, 31)) if de else (R.uniform(33, 50), R.uniform(23, 30)); along = de or R.random() < .66
                fr, dp = (l, wd) if along else (wd, l); gap = R.uniform(1, 3) if de else R.uniform(6, 17); m = 0 if de else 3.5
                c = np.array([x, y]) + nrm * (w / 2 + sw + gap + dp / 2) + t * fr / 2; a = math.atan2(t[1], t[0]) + (0 if along else math.pi / 2) + R.gauss(0, .015 if de else .05)
                h = put(c[0], c[1], l, wd, a, m, kind=R.choice(['gable', 'gable', 'hip', 'hip', 'gable']), h=R.uniform(19, 25) if de else R.uniform(13, 21), col=R.randrange(12), wing=None, front=(-nrm, w / 2 + sw + gap))
                if not h: s += 7; continue
                if not de:
                    q = np.array([x, y]) + t * (fr + 7); g0 = q + nrm * (w / 2 + 1); g1 = q + nrm * (w / 2 + sw + gap + dp * R.uniform(.55, .95)); i = cells(*(g0 * .3 + g1 * .7), 7, 9, a)
                    if not occ[i].any() or (occ[i] & (walk[i] > 0)).mean() == occ[i].mean():
                        drives.append(('L', [tuple(g0), tuple(g1)], 8)); h['car'] = (g0 * .35 + g1 * .65, math.atan2(nrm[1], nrm[0])); occ[cells(*((g0 + g1) / 2), np.hypot(*(g1 - g0)), 8, math.atan2(nrm[1], nrm[0]))] = True
                    b = c + nrm * (dp / 2 + 5.5)
                    if R.random() < .8: patios.append((rect(b[0], b[1], R.uniform(15, 24), 12, math.atan2(t[1], t[0])), R.randrange(3))); h['patio'] = (b, nrm)
                    if along and R.random() < .42: h['wing'] = (R.uniform(-l / 5, l / 5), R.uniform(15, 20), R.uniform(6, 13) * (1 if (nrm @ np.array([-math.sin(a), math.cos(a)])) > 0 else -1))
                s += fr + (R.uniform(0, 1.5) if de else R.uniform(13, 24))
    for _ in range(900):                               # case interne agli isolati
        x, y, a = R.uniform(120, 880), R.uniform(100, 890), R.uniform(-.2, .2) + R.choice([0, math.pi / 2])
        put(x, y, R.uniform(32, 46), R.uniform(23, 29), a, 15, kind=R.choice(['gable', 'hip']), h=R.uniform(13, 19), col=R.randrange(12), wing=None, front=None)
    G['houses'], G['drives'], G['patios'] = houses, drives, patios
    # particelle: ogni punto appartiene alla casa più vicina
    lab = np.zeros((AW, AW), np.int32)
    for i, h in enumerate(houses): lab[cells(h['x'], h['y'], h['l'], h['w'], h['a'], .7)] = i + 1
    foot = lab > 0; d, (iy, ix) = nd.distance_transform_edt(~foot, return_indices=True); near = lab[iy, ix]; free = (walk == 0) & (low([('P', PARK), ('P', plaza)]) == 0)
    town = nd.gaussian_filter(((d < 34) & (rad < 396)).astype(float), 5) > .5; lab = np.where(free & town, near, 0); g = GARDEN; r = np.s_[int(g[1] - g[2] / 2 - A0):int(g[1] + g[2] / 2 - A0), int(g[0] - g[2] / 2 - A0):int(g[0] + g[2] / 2 - A0)]; lab[r] = 1
    drv = low(drives) > 0
    G.update(lab=lab, foot=foot, dh=d, drv=drv, free=free, rad=rad, xx=xx, yy=yy); par = low([('P', PARK)]) > 0; G['park'] = par
    # campi: Voronoi a lati dritti
    f = np.random.default_rng(12); n = 30; a = np.arange(n) / n * 2 * np.pi * 2 + f.uniform(-.15, .15, n); q = np.where(np.arange(n) < n // 2, 440, 590) + f.uniform(-45, 45, n); fx, fy = 500 + q * np.cos(a), 500 + q * np.sin(a)
    d1, d2, w1 = np.full_like(xx, 1e9, np.float32), np.full_like(xx, 1e9, np.float32), np.zeros_like(xx, np.int32)
    for i, (u, v) in enumerate(zip(fx, fy)): q = np.hypot(xx - u, yy - v).astype(np.float32); k = q < d1; d2 = np.where(k, d1, np.minimum(d2, q)); w1[k] = i; d1 = np.minimum(d1, q)
    G['field'], G['fedge'], G['nf'] = w1, d2 - d1, n
    G['dA'] = np.minimum.reduce([nd.distance_transform_edt(low([('L', [tuple(v) for v in p], 1)]) == 0) - w / 2 for _, w, _, p in roads]).astype(np.float32)       # <0 dentro la carreggiata
    G['dC'] = np.minimum.reduce([nd.distance_transform_edt(low([('L', [tuple(v) for v in p], 1)]) == 0) for _, w, _, p in roads[:3]]).astype(np.float32)
    # siepi e muretti: confini fra particelle
    segs = []; kinds = {}
    for dy, dx in ((0, 1), (1, 0)):
        a_ = lab; b_ = np.roll(lab, (-dy, -dx), (0, 1)); e = (a_ != b_) & (rad < 440)
        for y, x in zip(*np.nonzero(e)): segs.append((x + A0 + 1, y + A0 + 1, min(a_[y, x], b_[y, x]), max(a_[y, x], b_[y, x])))
    segs = np.array(segs, float); R.shuffle(kk := list(range(len(segs)))); used = np.zeros((AW, AW), bool); keep = []; from scipy.spatial import cKDTree
    tr = cKDTree(segs[:, :2]); sel = np.zeros((AW // 5 + 2, AW // 5 + 2), bool)
    for i in kk:
        x, y, a_, b_ = segs[i]; k = (int(a_), int(b_)); kinds.setdefault(k, R.choice(['hedge', 'hedge', 'hedge', 'wall', 'bush', 'none'] if a_ else ['hedge', 'wall', 'hedge', 'bush'])); gi = int((y - A0) // 5), int((x - A0) // 5)
        if sel[gi] or kinds[k] == 'none' or drv[int(y - A0) - 5:int(y - A0) + 5, int(x - A0) - 5:int(x - A0) + 5].any(): continue
        nb = segs[tr.query_ball_point((x, y), 7)][:, :2]; c = nb - nb.mean(0); u = np.linalg.svd(c, full_matrices=False)[2][0] if len(nb) > 2 else np.array([1, 0.]); mx, my = nb.mean(0)
        sel[gi] = True; keep.append((mx, my, math.atan2(u[1], u[0]), kinds[k], hash(k) % 997))
    G['edges'] = keep


def beds():
    g = GARDEN; h = g[2] / 2; x, y = g[0], g[1]
    b = [('P', [(x - h + 4, y - h + 6), (x - h + 15, y - h + 6), (x - h + 13, y + 10), (x - h + 18, y + h - 16), (x - 10, y + h - 14), (x + 4, y + h - 4), (x - h + 4, y + h - 4)]),
         ('P', [(x + h - 4, y - 20), (x + h - 14, y - 12), (x + h - 12, y + 20), (x + h - 20, y + h - 15), (x + 22, y + h - 4), (x + h - 4, y + h - 4)]), ('D', x + h - 14, y - h + 16, 8)]
    return b


# ------------------------------------------------------------------ suolo dipinto
def rgb(h):
    return np.array(lin(h)[:3], np.float32)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t, np.float32)[..., None]


def ground(x0, y0, w, n, keep=False):
    """albedo (radice quadrata, uint8) e rilievo del suolo per il quadrato dato"""
    ras = lambda it: raster(it, x0, y0, w, n); rd = G['roads']; M = {}
    M['side'] = ras([band(p, w_ + 2 * s) for _, w_, s, p in rd if s]); M['road'] = ras([band(p, w_) for _, w_, s, p in rd if s]); M['lane'] = ras([band(p, w_) for _, w_, s, p in rd if not s])
    M['path'] = ras([band(p, q) for p, q in G['paths']] + [('D', *KIOSK, 18)]); M['drive'] = ras(G['drives']); M['patio'] = ras([('P', p, 80 + 60 * c) for p, c in G['patios']] + [('P', rect(256, 456.5, 36, 9, .03), 140)]); M['plaza'] = ras([('P', G['plaza'])])
    cx, cy, cl, cw, ca = COURT; M['court'] = ras([('P', rect(cx, cy, cl, cw, ca), 120), ('P', rect(cx, cy, cl - 17, cw - 14, ca), 255)]); M['bed'] = ras(beds() + G.get('beds', []))
    M['deck'] = ras(G.get('deck', [])); M['play'] = ras([('D', PLAY[0], PLAY[1], 27, 130), ('D', PLAY[0] + 20, PLAY[1] + 17, 17, 130), ('D', PLAY[0] - 10, PLAY[1] + 11, 11, 250)]); M['shore'] = ras([('P', (G['pond'] - POND[:2]) * 1.07 + POND[:2])])
    mk = []                                                                            # segnaletica
    for nm, w_, s, p in rd[:3]:
        T = arclen(p)[-1]; t = 0; mk += [('L', [tuple(v) for v in offset(p, o)], .55, 120) for o in (w_ / 2 - 1.3, -w_ / 2 + 1.3)]
        while t < T: mk.append(('L', [tuple(at(p, t)[0]), tuple(at(p, t + 6)[0])], .7)); t += 14
    cut = [('D', 474, 300, 22), ('D', 477, 744, 22)]; zb = []
    for (cx_, cy_), rs in (((474, 300), ('A', 'B')), ((477, 744), ('A', 'C'))):          # attraversamenti pedonali e linee di arresto
        for nm, w_, s, p in rd[:3]:
            if nm not in rs: continue
            s0 = arclen(p)[np.argmin(np.hypot(*(p - [cx_, cy_]).T))]
            for sg in (-1, 1):
                q, t = at(p, s0 + sg * 23); nr = np.array([-t[1], t[0]])
                for o in np.arange(-w_ / 2 + 2, w_ / 2 - 1, 3.4): c = q + nr * o; zb.append(('P', rect(c[0], c[1], 8.5, 1.7, math.atan2(t[1], t[0]))))
                c = at(p, s0 + sg * 31)[0] - nr * sg * w_ / 4; zb.append(('P', rect(c[0], c[1], 1.3, w_ / 2 - 2.2, math.atan2(t[1], t[0]))))
    m = np.minimum(ras(mk), 255 - ras(cut)); M['mark'] = np.maximum(m, ras(zb)); st = []
    for i in range(9): c = np.array([520 + i * 8.4, 256 - i * 1.3]); st.append(('L', [tuple(c), tuple(c + [2, 15])], .55))      # posti auto della piazza
    cs, sn = math.cos(ca), math.sin(ca); lc = lambda pts: [(cx + a * cs - b * sn, cy + a * sn + b * cs) for a, b in pts]; q1, q2 = 30, 13.6
    for pl in ([(-q1, -q2), (q1, -q2), (q1, q2), (-q1, q2), (-q1, -q2)], [(-q1, -10.4), (q1, -10.4)], [(-q1, 10.4), (q1, 10.4)], [(-16, -10.4), (-16, 10.4)], [(16, -10.4), (16, 10.4)], [(-16, 0), (16, 0)]): st.append(('L', lc(pl), .55))
    M['mark'] = np.maximum(M['mark'], ras(st))
    rng = np.random.default_rng(8); nl = len(G['houses']) + 2; tint, mang, mper, mstr = rng.uniform(-1, 1, nl), rng.uniform(0, np.pi, nl), rng.uniform(5, 9, nl), rng.random(nl) ** 2; tint[1] = -.15; mstr[1] = .5; mper[:] = ZS
    nf = G['nf']; ftype, fang, ftin = rng.permutation(np.arange(nf) % 5), rng.uniform(0, np.pi, nf), rng.uniform(-1, 1, nf); G['ftype'] = ftype
    C8, B8 = np.empty((n, n, 3), np.uint8), np.zeros((n, n, 3), np.uint8); G['mow'] = (mang, mper); LW = np.empty((n // 2, n // 2, 3), np.uint8); g = (np.arange(n) + .5) / n * w; st = 256
    for r0 in range(0, n, st):
        X, Y = np.meshgrid((x0 + g).astype(np.float32), (y0 + g[r0:r0 + st]).astype(np.float32)); k = {a: b[r0:r0 + st].astype(np.float32) / 255 for a, b in M.items()}
        jx, jy = X + 1.2 * noise(X, Y, 3, 70), Y + 1.2 * noise(X, Y, 3, 71); ij = [np.clip(jy - A0, 0, AW - 1), np.clip(jx - A0, 0, AW - 1)]; I = tuple(a.astype(int) for a in ij); S = lambda A: nd.map_coordinates(A.astype(np.float32), [ij[0] - .5, ij[1] - .5], order=1, mode='nearest')
        lab, fld = G['lab'][I], G['field'][I]; n1, n2, n3, n4 = fbm(X, Y, 120, 1), fbm(X, Y, 28, 11), fbm(X, Y, 6, 21, 3), noise(X, Y, .9, 31); n5 = noise(X * .8 + Y * .6, Y * .8 - X * .6, .37, 32)
        # campi
        t = ftype[fld]; a = fang[fld] + .006 * n1; u = X * np.cos(a) + Y * np.sin(a); fr = np.sin(u * 2 * np.pi / 3.4 + .4 * n3) * .5 + .5; tr = np.exp(-((((u + 400) % 58) - 29) ** 2) / 2.5) + np.exp(-((((u + 407) % 58) - 29) ** 2) / 2.5)
        pal = np.stack([rgb(h) for h in ('#5f723a', '#79774c', '#675843', '#5a6f3a', '#6c7545')]); C = pal[t] * (1 + .12 * ftin[fld])[..., None]
        C = C * (1 - .20 * np.where(t == 0, .1, 1) * (fr - .5) + .16 * n1 + .13 * n2 + .10 * n3)[..., None]; C = mix(C, C * .62 + rgb('#5a4a30') * .25, tr * (t != 0) * .7); C = mix(C, rgb('#75733f'), smooth(.1, .7, n2 + n1) * (t == 0) * .5)
        fe = S(G['fedge']); C = mix(C, rgb('#55613a'), smooth(6, 1.5, fe + 4 * n3 + 2 * n2) * .85); bm = .5 * n3 + .5 * fr * (t != 0)
        # prati privati e parco
        gr = rgb('#587634') * np.stack([1 + .16 * n1 + .15 * n2, 1 + .08 * n1 + .09 * n2, 1 + .10 * n1 + .10 * n2], -1); lw = gr * (1 + .09 * n3 + .13 * n4 + .15 * n5)[..., None]
        ti = tint[lab]; sw_ = np.sign(np.sin((X * np.cos(mang[lab]) + Y * np.sin(mang[lab])) * np.pi / mper[lab])); L_ = lw * (1 + .055 * sw_ * mstr[lab])[..., None] * np.stack([1 + .16 * ti, 1 + .05 * ti, 1 - .1 * ti], -1)
        L_ = mix(L_, rgb('#8c8353') * (1 + .2 * n3)[..., None], smooth(.15, .85, n2 * .9 + .35 * ti + .3 * n1) * np.where(lab == 1, .15, .6)); L_ = mix(L_, rgb('#6c5a3e'), smooth(9, 2, S(G['dh']) + 5 * n3) * .5); C = mix(C, L_, lab > 0)
        pk = S(G['park']); sp = np.sin((X * math.cos(PK_A) + Y * math.sin(PK_A)) * np.pi / (2 * ZS)); K_ = lw * (1 + .035 * np.sign(sp))[..., None]; K_ = mix(K_, rgb('#85834a') * (1 + .15 * n3)[..., None], smooth(.25, .9, n2 + .5 * n1) * .5)
        K_ = mix(K_, rgb('#6f6240'), (nd.gaussian_filter(k['path'], 5 * n / w) * .8 * smooth(-.6, .6, n2 + n3))); C = mix(C, K_, smooth(.3, .7, pk)); lawn = np.maximum(lab > 0, pk)
        dA = S(G['dA']); C = mix(C, rgb('#7b7049') * (1 + .2 * n3)[..., None], smooth(7, 0, dA + 3 * n3) * .55)      # banchina polverosa
        if keep: LW[r0 // 2:(r0 + st) // 2] = (np.sqrt(np.clip(C, 0, 1)) * 255 + .5)[::2, ::2]
        # superfici dure
        gv = lambda h, amt=.12: rgb(h) * (1 + amt * n4 + .06 * n5 + .07 * n3 + .08 * n2)[..., None]
        e = lambda m_, s=.0: smooth(.45, .55, k[m_] + s)
        C = mix(C, gv('#a7977a', .22), smooth(.3, .7, k['path'] + .25 * n3 * (k['path'] > .01))); C = mix(C, gv('#8f8a83'), e('drive')); pa = k['patio']; tl = np.maximum((X * .97 + Y * .2) % 4 < .35, (Y * .97 - X * .2) % 4 < .35)
        C = mix(C, mix(gv('#a08a76') * np.where(tl, .72, 1)[..., None], mix(gv('#94908a') * np.where(tl, .7, 1)[..., None], gv('#7c5f49') * np.where((Y * .97 - X * .2) % 2.4 < .3, .55, 1)[..., None], pa > .7), pa > .45), pa > .2)
        ck = np.maximum(np.abs((X * .7 + Y * .7) % 5 - 2.5) < .22, np.abs((X * .7 - Y * .7) % 5 - 2.5) < .22); C = mix(C, gv('#9a8f80') * np.where(ck, .78, 1)[..., None] * (1 - .1 * smooth(0, .8, n2))[..., None], e('plaza'))
        C = mix(C, gv('#3f2f20', .3) * (1 + .3 * n3)[..., None], e('bed')); C = mix(C, mix(gv('#4d6d5c', .05), gv('#8a4f38', .05), k['court'] > .7), k['court'] > .3); C = mix(C, mix(gv('#7f5a45', .08), gv('#c4ad82', .1), k['play'] > .7), k['play'] > .3)
        sl = np.minimum((X * .99 + Y * .1) % 3.4, (Y * .99 - X * .1) % 3.4) < .28; C = mix(C, gv('#98928a') * np.where(sl, .85, 1)[..., None], e('side'))
        dc = S(G['dC']); asp = gv('#66645f', .09) * (1 + .10 * np.exp(-((dc - 7.8) / 1.7) ** 2) + .10 * np.exp(-((dc - 2.8) / 1.4) ** 2) - .10 * np.exp(-((dc - 5.3) / 1.1) ** 2))[..., None]
        ptc = noise(np.floor(X / 23) * 23.7, np.floor(Y / 17) * 19.3, 5, 81); asp = asp * (1 - .20 * (ptc > .62) * (dc > 1))[..., None]; asp = mix(asp, rgb('#8a7f69'), smooth(-3.2, -.2, dA + .8 * n3) * .6)
        crk = np.abs(fbm(X, Y, 34, 91, 3)); asp = asp * (1 - .32 * smooth(.012, .004, crk))[..., None]
        ln_ = gv('#7d786e', .10) * (1 - .1 * np.exp(-((dA + 6) / 1.7) ** 2))[..., None]; C = mix(C, mix(ln_, rgb('#857a5c'), smooth(-3, 0, dA + 1.5 * n3) * .7), e('lane')); kb = np.exp(-((dA - .4) / .75) ** 2) * e('side'); C = mix(C, asp, e('road')); C = mix(C, rgb('#b3aea4'), kb * .8)
        C = mix(C, rgb('#d9d6cc'), k['mark'] * smooth(-1.1, -.1, n3 + n2 * .6 + .4 * n4) * .85); C = mix(C, gv('#6f6347', .2), e('shore'))
        hard = np.clip(e('road') + e('side') + e('plaza') + e('lane') + (pa > .2) + (k['court'] > .3), 0, 1); bm = bm * (1 - hard) * np.where(lawn > .5, .10, .7) + (1 - hard) * (.24 * n4 + .20 * n5) * (1 + .5 * n2) + .06 * n4 * hard + e('side') * .5
        soft = 1 - np.clip(hard + smooth(.3, .6, k['path'] + .2 * n3 * (k['path'] > .01)) + e('drive') + e('bed') + (k['play'] > .3) + e('shore') + e('deck'), 0, 1); wn = np.minimum.reduce([np.hypot(X - a, Y - b) for a, b in ((250, 520), (600, 395))]) + 5 * n2; er = soft * smooth(.35, .65, np.maximum(lawn, wn < 124).astype(np.float32))     # dove crescono i fili d'erba: prati, parco e, vicino ai portali, anche banchine e margini
        C = mix(C, C * np.array([.50, .43, .36], np.float32) + rgb('#4a3d26') * .10, er)                    # sotto i fili: terra e feltro in ombra
        C8[r0:r0 + st] = np.sqrt(np.clip(C, 0, 1)) * 255 + .5; B8[r0:r0 + st, :, 0] = np.clip(bm * .25 + .4, 0, 1) * 255; B8[r0:r0 + st, :, 1] = er * 255
    if keep: G['turf'] = LW, B8[..., 1].copy()
    return C8, B8


# ------------------------------------------------------------------ costruttore di mesh
class MB:
    def __init__(s): s.v, s.f, s.uv, s.c, s.m = [], [], [], [], []

    def face(s, pts, col, mat=0, uv=None, up=False):
        """pts: vertici (x, y, z) in unità di scena"""
        if up:
            a, b, c = (np.array(pts[i], float) for i in (0, 1, 2)); q = np.cross(b - a, c - a)
            if q[2] > 0: pts = pts[::-1]; uv = uv[::-1] if uv else uv; col = col[::-1] if isinstance(col, list) else col          # la y è ribaltata: normale verso l'alto
        i = len(s.v); s.v += [((x - 500) / 100, (500 - y) / 100, z / 100) for x, y, z in pts]; s.f.append(tuple(range(i, i + len(pts)))); s.uv += uv or [(p[0], p[1]) for p in pts]; s.c += col if isinstance(col, list) else [tuple(col)] * len(pts); s.m.append(mat)

    def box(s, T, x0, x1, y0, y1, z0, z1, col, mat=0, top=True):
        q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for a, b in zip(q, q[1:] + q[:1]): s.face([T(*a, z0), T(*b, z0), T(*b, z1), T(*a, z1)], col, mat)
        if top: s.face([T(*p, z1) for p in q], col, mat, up=True)

    def disc(s, T, x, y, r, z0, z1, col, mat=0, n=12, r1=None):
        r1 = r if r1 is None else r1; a = [2 * math.pi * i / n for i in range(n)]; p = [(x + r * math.cos(t), y + r * math.sin(t)) for t in a]; q = [(x + r1 * math.cos(t), y + r1 * math.sin(t)) for t in a]
        for i in range(n): j = (i + 1) % n; s.face([T(*p[i], z0), T(*p[j], z0), T(*q[j], z1), T(*q[i], z1)], col, mat, up=r1 != r)
        if r1 > .01: s.face([T(*u, z1) for u in q], col, mat, up=True)

    def mesh(s, name, mats, smoothed=False):
        import bpy
        me = bpy.data.meshes.new(name); me.from_pydata(s.v, [], s.f); u = me.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', np.array(s.uv, np.float32).ravel())
        c = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER'); a = np.ones((len(s.c), 4), np.float32); a[:, :3] = np.array(s.c)[:, :3]; c.data.foreach_set('color', a.ravel())
        for m in mats: me.materials.append(m)
        me.polygons.foreach_set('material_index', np.array(s.m, np.int32)); me.polygons.foreach_set('use_smooth', np.full(len(s.f), smoothed)); me.update(); return me

    def obj(s, name, mats, **k):
        import bpy
        o = bpy.data.objects.new(name, s.mesh(name, mats, **k)); bpy.context.collection.objects.link(o); return o


def frame(x, y, a, z=0):
    c, s = math.cos(a), math.sin(a); return lambda u, v, w: (x + u * c - v * s, y + u * s + v * c, w + z)


TILE, SLATE, WALL, GLASS, PAINT = range(5)
ROOFS = [('#96604a', 0), ('#a87a62', 0), ('#7d5242', 0), ('#b08a70', 0), ('#6d4c40', 0), ('#9a6750', 0), ('#8c5a45', 0), ('#5f4a42', 0), ('#54545a', 1), ('#a5735a', 0), ('#6a6664', 1), ('#8a5140', 0)]


def shade(h, k):
    c = lin(h) if isinstance(h, str) else h; return tuple(min(1, v * k) for v in c[:3])


def ridge(mb, T, a, b, r, col, mat, R):
    """fila di coppi sul colmo"""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); n = max(1, int(L / 2.4)); d /= L; s = np.array([-d[1], d[0], 0]); s /= np.linalg.norm(s) + 1e-9; pr = [(-1, -.35), (-.62, .5), (0, .85), (.62, .5), (1, -.35)]
    for i in range(n):
        p, q = a + d * L * i / n, a + d * L * (i + 1.12) / n; c = shade(col, R.uniform(.72, 1.2)); A = [p + s * r * 1.1 * x + np.array([0, 0, r * z]) for x, z in pr]; B = [q + s * r * .9 * x + np.array([0, 0, r * z * .85]) for x, z in pr]
        for j in range(4): mb.face([T(*A[j]), T(*A[j + 1]), T(*B[j + 1]), T(*B[j])], c, WALL, up=True)


def roof(mb, T, l, w, h, tan, kind, col, mat, R, ov=2.6, x0=None):
    """tetto a due o quattro falde, con colmo lungo l'asse x locale; ritorna la quota del colmo"""
    hl, hw = l / 2 + ov, w / 2 + ov; ze = h - ov * tan; zr = h + w / 2 * tan; sl = math.hypot(hw, hw * tan); ou, od = R.uniform(0, 90), R.uniform(0, 90); xs = -hl if x0 is None else x0; i = hw if kind == 'hip' else 0; k = i / math.hypot(1, tan) * 0 + i
    for sg in (1, -1):
        mb.face([T(xs, sg * hw, ze), T(hl, sg * hw, ze), T(hl - i, 0, zr), T(xs + (i if x0 is None else 0), 0, zr)], shade(col, R.uniform(.96, 1.04)), mat, [(ou + xs, od), (ou + hl, od), (ou + hl - i, od + sl), (ou + xs + (i if x0 is None else 0), od + sl)], up=True)
        mb.face([T(xs, sg * hw, ze), T(hl, sg * hw, ze), T(hl, sg * hw, ze - 1.3), T(xs, sg * hw, ze - 1.3)], shade('#6b5a4a', 1), WALL)
        if kind != 'hip': mb.box(lambda u, v, z: T(u, sg * hw + v, z), xs, hl, -.5, .7, ze - 1, ze - .1, shade('#8d8f8f', .9), WALL)                        # grondaia
    ends = [1] if x0 is not None else [1, -1]
    for sg in ends:
        if kind == 'hip':
            mb.face([T(sg * hl, -hw, ze), T(sg * hl, hw, ze), T(sg * (hl - i), 0, zr)], shade(col, R.uniform(.95, 1.05)), mat, [(ou - hw, od), (ou + hw, od), (ou, od + sl)], up=True)
            for v in (hw, -hw): ridge(mb, T, (sg * hl, v, ze + .3), (sg * (hl - i), 0, zr + .3), 1.0, col, mat, R)
        else:
            mb.face([T(sg * l / 2, -w / 2, h), T(sg * l / 2, w / 2, h), T(sg * l / 2, 0, zr - ov * 0)], shade('#d8ccb6', 1), WALL)
            for v in (hw, -hw): mb.face([T(sg * hl, v, ze), T(sg * hl, 0, zr), T(sg * hl, 0, zr - 1.4), T(sg * hl, v, ze - 1.4)], shade('#6b5a4a', 1), WALL)
    ridge(mb, T, (xs + (i if x0 is None else 0), 0, zr + .3), (hl - i, 0, zr + .3), 1.15, col, mat, R); return zr


def house(mb, H, R):
    l, w, h, a = H['l'], H['w'], H['h'], H['a']; T = frame(H['x'], H['y'], a); col, sl = ROOFS[H['col']]; mat = SLATE if sl else TILE; tan = R.uniform(.62, .82) if not sl else R.uniform(.75, .95); wall = shade(R.choice(['#dfd3bd', '#e6e0d2', '#cdb899', '#d9b98f', '#c9c3b8', '#d8a98a']), 1)
    mb.box(T, -l / 2, l / 2, -w / 2, w / 2, 0, h, wall, WALL, top=False); zr = roof(mb, T, l, w, h, tan, H['kind'], col, mat, R); hw = w / 2
    zs = lambda v: h + (hw - abs(v)) * tan                                              # quota della falda
    if H.get('wing'):
        u, ww, ex = H['wing']; sg = 1 if ex > 0 else -1; T2 = lambda p, q, z: T(u - sg * q, sg * p, z); e = abs(ex) + hw; mb.box(T2, 0, e, -ww / 2, ww / 2, 0, h - 1, wall, WALL, top=False)
        roof(mb, T2, 2 * e, ww, h - 1, tan, R.choice(['gable', 'hip']), col, mat, R, x0=2)
    lim = l / 2 - (hw if H['kind'] == 'hip' else 4)
    for _ in range(R.choice([1, 1, 2])):                                                # camini
        u, v = R.uniform(-lim, lim), R.choice([-1, 1]) * R.uniform(1.5, hw * .45); z = zs(v); c = shade(R.choice(['#8a5a45', '#b9ab98', '#94705a']), 1); mb.box(T, u - 2.4, u + 2.4, v - 1.8, v + 1.8, z - 4, zr + 5, c, WALL); mb.box(T, u - 2.9, u + 2.9, v - 2.3, v + 2.3, zr + 5, zr + 6, shade('#a39c92', 1), WALL)
        for q in (-1.1, 1.1): mb.disc(T, u + q, v, .75, zr + 6, zr + 8.2, shade('#9a5a40', 1), WALL, 8); mb.disc(T, u + q, v, .45, zr + 8.2, zr + 8.25, (.01, .01, .01), WALL, 6)

    def on(u, v0, v1, w_, col, mat, lift):                                              # rettangolo appoggiato alla falda
        n = lift; return mb.face([T(u, v0, zs(v0) + n), T(u + w_, v0, zs(v0) + n), T(u + w_, v1, zs(v1) + n), T(u, v1, zs(v1) + n)], col, mat, up=True)
    south = 1 if math.cos(a) * 1 > 0 else -1; rnd = R.random()
    if rnd < .24 and l > 40:                                                             # pannelli solari
        nx, ny = R.randint(3, 5), 2; u0 = -nx * 5.4 / 2 + R.uniform(-3, 3)
        for i in range(nx):
            for j in range(ny): v = south * (3.4 + j * 5.6); on(u0 + i * 5.4, v, v + south * 5.2, 5, shade('#9aa2ad', 1), WALL, .7); on(u0 + i * 5.4 + .25, v + south * .25, v + south * 4.95, 4.5, shade('#101a33', 1), GLASS, .9)
    elif rnd < .75:                                                                      # finestre da tetto
        for i in range(R.randint(1, 3)):
            u, v, sg = R.uniform(-lim, lim - 4), R.uniform(hw * .35, hw * .6), R.choice([-1, 1]); on(u, sg * v, sg * (v + 5), 4, shade('#55585c', 1), WALL, .5); on(u + .5, sg * (v + .6), sg * (v + 4.4), 3, shade('#1c2a38', 1), GLASS, .8)
    if l > 46 and H['kind'] == 'gable' and rnd > .7:                                     # abbaini
        for u in (-l / 5, l / 5):
            T2 = lambda p, q, z, u=u: T(u - south * -q, -south * p, z); mb.box(T2, 0, hw * .72, -4, 4, h, h + hw * .55 * tan, wall, WALL, top=False); mb.box(T2, hw * .7, hw * .73, -2.4, 2.4, h + 2, h + hw * .5 * tan, shade('#1c2a38', 1), GLASS); roof(mb, T2, hw * 1.44, 8, h + hw * .55 * tan, .7, 'gable', col, mat, R, ov=1.2, x0=0)


def church(mb, R):
    x, y, a = CHURCH; T = frame(x, y, a); st = shade('#b8a98f', 1); c = '#6a6460'
    mb.box(T, -52, 44, -17, 17, 0, 42, st, WALL, top=False); roof(mb, T, 96, 34, 42, .95, 'gable', '#99634e', TILE, R)
    T2 = lambda u, v, z: T(16 - v, u, z); mb.box(T2, -32, 32, -13, 13, 0, 38, st, WALL, top=False); roof(mb, T2, 64, 26, 38, .95, 'gable', '#99634e', TILE, R)
    n = 9; p = [(46 + 15 * math.sin(math.pi * i / (n - 1)), -15 * math.cos(math.pi * i / (n - 1))) for i in range(n)]                         # abside
    for i in range(n - 1): mb.face([T(*p[i], 0), T(*p[i + 1], 0), T(*p[i + 1], 34), T(*p[i], 34)], st, WALL); mb.face([T(p[i][0] * 1.02, p[i][1] * 1.08, 33), T(p[i + 1][0] * 1.02, p[i + 1][1] * 1.08, 33), T(44, 0, 46)], shade('#99634e', R.uniform(.9, 1.1)), TILE, [(i * 6, 0), (i * 6 + 6, 0), (i * 6 + 3, 18)], up=True)
    for v in (-19, 19):
        for u in range(-44, 40, 15):
            if not (0 < u < 32): mb.box(T, u - 1.6, u + 1.6, min(v, v * .85), max(v, v * .85), 0, 30, shade('#aa9b82', 1), WALL)
    mb.box(T, -72, -50, -11, 11, 0, 86, shade('#c0b196', 1), WALL); mb.box(T, -73.5, -48.5, -12.5, 12.5, 84, 87, shade('#cdbfa6', 1), WALL); q = [(-72, -11), (-50, -11), (-50, 11), (-72, 11)]
    for i in range(4): a_, b_ = q[i], q[(i + 1) % 4]; mb.face([T(*a_, 87), T(*b_, 87), T(-61, 0, 122)], shade(c, R.uniform(.95, 1.05)), SLATE, [(i * 30, 0), (i * 30 + 22, 0), (i * 30 + 11, 37)], up=True)
    mb.box(T, -61.3, -60.7, -.3, .3, 120, 130, (.5, .4, .15), PAINT); mb.box(T, -61.3, -60.7, -2.2, 2.2, 126, 126.6, (.5, .4, .15), PAINT)


# ------------------------------------------------------------------ vegetazione
def leafmesh(name, pts, nrm, size, cols, mats, mi=None, seed=0, stretch=1.5, extra=None):
    """foglie = losanghe orientate; pts, nrm (N,3)"""
    import bpy
    r = np.random.default_rng(seed); n = len(pts); nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9); t = np.cross(nrm, r.normal(size=(n, 3))); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; b = np.cross(nrm, t); s = (np.asarray(size) * r.uniform(.7, 1.3, n))[:, None]
    v = np.stack([pts - t * s * stretch, pts - b * s * .62 + nrm * s * .15, pts + t * s * stretch, pts + b * s * .62 + nrm * s * .15], 1).reshape(-1, 3); me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], np.arange(4 * n).reshape(-1, 4).tolist())
    c = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); a = np.ones((4 * n, 4), np.float32); a[:, :3] = np.repeat(cols, 4, 0); c.data.foreach_set('color', a.ravel())
    for m in mats: me.materials.append(m)
    if mi is not None: me.polygons.foreach_set('material_index', np.asarray(mi, np.int32))
    me.update(); return me


def cloud(blobs, n, seed, inner=.25, jit=.75):
    """punti-foglia sulla superficie di un grappolo di sfere (x, y, z, r); toglie quelli nascosti dentro altre sfere"""
    r = np.random.default_rng(seed); B = np.array(blobs, float); w = B[:, 3] ** 2; k = r.choice(len(B), int(n * 1.7), p=w / w.sum()); d = r.normal(size=(len(k), 3)); d[:, 2] = np.abs(d[:, 2]) * .9 + d[:, 2] * .25; d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = 1 - inner * r.random(len(k)) ** 2 + .06 * r.normal(size=len(k)); p = B[k, :3] + d * (B[k, 3] * q)[:, None]; D = np.linalg.norm(p[:, None] - B[None, :, :3], axis=2) / B[None, :, 3]; D[np.arange(len(k)), k] = 9; ok = D.min(1) > .8; p, d, q = p[ok][:n], d[ok][:n], q[ok][:n]
    return p, d + jit * r.normal(size=d.shape) * .6 + [0, 0, .25], q


def greens(p, q, base, seed, zr=(0, 1)):
    r = np.random.default_rng(seed); k = .80 + .55 * np.clip((p[:, 2] - zr[0]) / (zr[1] - zr[0]), 0, 1) - 1.0 * (1 - q); k *= r.uniform(.75, 1.25, len(p)); c = np.array(lin(base)[:3])[None] * np.clip(k, .2, 2)[:, None]; c[:, 0] *= r.uniform(.8, 1.3, len(p)); return np.clip(c, 0, 1)


def vegetation(leaf, core, petal):
    V = {'tree': [], 'con': [], 'bush': [], 'hedge': [], 'flower': [], 'reed': []}
    base = ['#4e6b2a', '#58742d', '#47652c', '#61762f', '#4a6a34', '#6a7a35', '#3f5c28', '#6b3f36', '#74835a']
    for i in range(9):
        r = np.random.default_rng(100 + i); n = int(r.integers(16, 26)); B = [(0, 0, .75, .5)]
        for _ in range(n): a, d = r.uniform(0, 2 * np.pi), .72 * math.sqrt(r.random()); B.append((d * math.cos(a) * r.uniform(.9, 1.1), d * math.sin(a), .55 + .75 * (1 - d * d) * r.uniform(.6, 1.1), r.uniform(.2, .34)))
        p, nn, q = cloud(B, 8500, i); V['tree'].append(leafmesh(f'tree{i}', p, nn, .030, greens(p, q, base[i], i, (.3, 1.5)), [leaf], seed=i))
    for i in range(3):
        r = np.random.default_rng(200 + i); P_, N_, Q = [], [], []
        for lv in range(15):
            z = .3 + 2.3 * lv / 15; R_ = (1 - lv / 15.5) * r.uniform(.88, 1.08); nb = 11
            for b in range(nb):
                a = 2 * np.pi * (b + r.uniform(-.25, .25)) / nb + lv * .7; m = int(95 * R_ + 12); t = r.random(m) ** .7; s = r.normal(size=m) * .085 * (1.15 - t) * (.5 + R_); l = t * R_ * r.uniform(.8, 1.1)
                P_.append(np.c_[l * np.cos(a) - s * np.sin(a), l * np.sin(a) + s * np.cos(a), z - .28 * l + r.normal(size=m) * .02]); N_.append(np.c_[np.cos(a) * np.ones(m) * .4 + r.normal(size=m) * .5, np.sin(a) * np.ones(m) * .4 + r.normal(size=m) * .5, np.ones(m)]); Q.append(.75 + .25 * t)
        p, nn, q = np.vstack(P_), np.vstack(N_), np.concatenate(Q); V['con'].append(leafmesh(f'con{i}', p, nn, .030, greens(p, q, ['#34502c', '#3c5a3a', '#4a6340'][i], i, (0, 2.6)), [leaf], seed=i, stretch=1.9))
    for i in range(5):
        r = np.random.default_rng(300 + i); B = [(0, 0, .35, .55)] + [(r.uniform(-.55, .55), r.uniform(-.55, .55), r.uniform(.3, .65), r.uniform(.25, .4)) for _ in range(9)]; p, nn, q = cloud(B, 1800, i); V['bush'].append(leafmesh(f'bush{i}', p, nn, .055, greens(p, q, ['#55702f', '#6b7a3a', '#47602e', '#7a7440', '#5c4a35'][i], i, (.1, 1)), [leaf], seed=i))
    for i in range(4):                                                                      # siepe: tratto di 8 × 5.5 × 8 unità
        r = np.random.default_rng(400 + i); n = 1500; u = r.uniform(-1, 1, (n, 3)); top = r.random(n) < .6; p = np.c_[u[:, 0] * 4.3, u[:, 1] * 2.5, 4.2 + 3.8 * r.random(n)]; s = np.sign(u[:, 1]); p[~top, 1] = (s * 2.6)[~top]; p[top, 2] = 8
        p += r.normal(size=p.shape) * .28 + .45 * np.stack([np.sin(p[:, 0] * 1.7 + i + k) * np.cos(p[:, 1] * 1.9 + k) for k in range(3)], 1); nn = np.where(top[:, None], [0, 0, 1.], np.c_[0 * s, s, .4 + 0 * s]) + r.normal(size=p.shape) * .5
        V['hedge'].append(leafmesh(f'hedge{i}', p / 100, nn, .0072, greens(p / 100, np.ones(n) - .12 * r.random(n), ['#48632c', '#4f6a2f', '#3f5a2b', '#58692f'][i], i, (.03, .085)), [leaf], seed=i))
    for i, c in enumerate(['#b3202a', '#d56a92', '#e9e4da', '#d9a520', '#6f4fa0', '#d4572a', '#a64c8e']):  # cespi fioriti
        r = np.random.default_rng(500 + i); B = [(0, 0, .3, .5)] + [(r.uniform(-.6, .6), r.uniform(-.6, .6), r.uniform(.2, .4), .3) for _ in range(7)]; p, nn, q = cloud(B, 900, i); g = greens(p, q, '#4f6b2d', i, (0, .8)); f = r.random(len(p)) < .42; g[f] = np.array(lin(c)[:3]) * r.uniform(.6, 1.15, (f.sum(), 1)); p[f] += nn[f] / np.linalg.norm(nn[f], axis=1, keepdims=True) * .06
        V['flower'].append(leafmesh(f'fl{i}', p, nn, np.where(f, .062, .075), np.clip(g, 0, 1), [leaf, petal], f, seed=i, stretch=1.15))
    r = np.random.default_rng(600); n = 160; p = np.c_[r.normal(0, .5, (n, 2)), r.uniform(.3, 1.6, n)]; nn = np.c_[r.normal(size=(n, 2)), .25 * np.ones(n)]; V['reed'].append(leafmesh('reed', p, nn, .16, greens(p, np.ones(n), '#7c8048', 1, (.2, 1.5)), [leaf], seed=1, stretch=3.2)); return V


# ------------------------------------------------------------------ automobili, persone
def carmesh(kind, mats):
    """carrozzeria come campo di altezze: L 20 × l 8.6 × h 7 unità"""
    import bpy
    nx, ny = 64, 27; X = np.linspace(-1, 1, nx); Y = np.linspace(-1, 1, ny); L, W = {'city': (8.6, 4.0), 'sedan': (10.4, 4.25), 'wagon': (10.6, 4.3), 'van': (12, 4.7)}[kind]; cab = {'city': (-.93, -.72, .18, .5), 'sedan': (-.66, -.36, .16, .46), 'wagon': (-.95, -.78, .14, .46), 'van': (-.98, -.95, .55, .78)}[kind]; H = {'van': 1.25}.get(kind, .92 if kind == 'city' else .86)
    x, y = np.meshgrid(X, Y, indexing='ij'); ay = np.abs(y); hw = 1 - .16 * np.abs(x) ** 7 - .05 * np.abs(x) ** 2; e = ay / hw; bx = np.where(x > 0, .52 - .13 * np.clip((x - .4) / .6, 0, 1) ** 1.5, .55 - .05 * np.clip((-x - .6) / .4, 0, 1)); body = bx * np.clip(1 - np.clip(e, 0, 1.2) ** 9 * .55, 0, 1) * np.clip((1.004 - np.abs(x)) / .05, 0, 1) ** .35; body = np.where(e > 1, 0, body)
    a, b, c, d = cab; up = np.clip((x - a) / (b - a), 0, 1.2); dn = np.clip((d - x) / (d - c), 0, 1.2); sd = np.clip((.90 - ay) / .19, 0, 1.2); ramp = np.minimum(np.minimum(up, dn), sd); sf = lambda t: np.clip(t, 0, 1); cb = np.where(ramp > 0, .5 + (H - .5) * sf(ramp) - .03 * (ay ** 2) - .015 * x * x, 0); Z = np.maximum(body, cb); glass = (cb > body) & (ramp < .93) & (ramp > .03)
    yy = np.clip(y, -hw, hw); v = np.stack([x * L / 100, yy * W / 100, Z * 7.4 / 100 + .006], -1).reshape(-1, 3); idx = np.arange(nx * ny).reshape(nx, ny); f = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    fc = lambda A: (A[:-1, :-1].astype(float) + A[1:, :-1] + A[1:, 1:] + A[:-1, 1:]) / 4; mi = (fc(glass) > .6).astype(int); fx, fy = fc(x), np.abs(fc(y)); mi[(np.abs(fy - .66) < .17) & (fx > .9) & (mi == 0)] = 2; mi[(fy > .6) & (fy < .92) & (fx < -.92) & (mi == 0)] = 3; mi[(fc(glass) > .6) & (np.abs(fx - (b + c) / 2) < .02) & (fy > .6)] = 0
    me = bpy.data.meshes.new('car' + kind); me.from_pydata(v.tolist(), [], f.tolist()); [me.materials.append(m) for m in mats]; me.polygons.foreach_set('material_index', mi.ravel().astype(np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(f), bool)); me.update(); return me


# ------------------------------------------------------------------ materiali
def materials():
    import bpy
    M = {}

    def attr(nt): n = nt.nodes.new('ShaderNodeAttribute'); n.attribute_name = 'Col'; return n.outputs['Color']

    def math_(nt, op, a, b=None, c=None):
        n = nt.nodes.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if hasattr(v, 'node'): nt.links.new(v, n.inputs[i])
            else: n.inputs[i].default_value = v
        return n.outputs[0]

    def mul(nt, c, k):
        n = nt.nodes.new('ShaderNodeVectorMath'); n.operation = 'SCALE'; nt.links.new(c, n.inputs[0]); nt.links.new(k, n.inputs['Scale']); return n.outputs[0]

    def rnd(nt, u, v):
        n = nt.nodes.new('ShaderNodeCombineXYZ'); nt.links.new(math_(nt, 'FLOOR', u), n.inputs[0]); nt.links.new(math_(nt, 'FLOOR', v), n.inputs[1]); w = nt.nodes.new('ShaderNodeTexWhiteNoise'); w.noise_dimensions = '2D'; nt.links.new(n.outputs[0], w.inputs['Vector']); return w.outputs['Value']

    def nz(nt, scale, det=4, rough=.6, vec=None):
        n = nt.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = det; n.inputs['Roughness'].default_value = rough
        if vec is None: vec = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        nt.links.new(vec, n.inputs['Vector']); return n.outputs[0]

    def blend(nt, f, a, b):
        n = nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; nt.links.new(f, n.inputs['Factor']); A = [q for q in n.inputs if q.type == 'RGBA']
        for s, v in zip(A, (a, b)):
            if hasattr(v, 'node'): nt.links.new(v, s)
            else: s.default_value = v
        return [q for q in n.outputs if q.type == 'RGBA'][0]
    # tegole: coppi in file (onda trasversale + gradino per corso) oppure ardesia/tegola piana sfalsata
    for nm, pu, pv in (('tile', 1.3, 1.7), ('slate', 1.5, 1.25)):
        m, b = zl.material(nm, rough=.85); nt = m.node_tree; L = nt.links; uv = nt.nodes.new('ShaderNodeUVMap'); s = nt.nodes.new('ShaderNodeSeparateXYZ'); L.new(uv.outputs[0], s.inputs[0]); u, v = math_(nt, 'DIVIDE', s.outputs[0], pu), math_(nt, 'DIVIDE', s.outputs[1], pv)
        if nm == 'slate': u = math_(nt, 'ADD', u, math_(nt, 'MULTIPLY', math_(nt, 'MODULO', math_(nt, 'FLOOR', v), 2.), .5))
        fu, fv = math_(nt, 'FRACT', u), math_(nt, 'FRACT', v); r = rnd(nt, u, v); c = attr(nt)
        if nm == 'tile': hu = math_(nt, 'ABSOLUTE', math_(nt, 'SINE', math_(nt, 'MULTIPLY', u, math.pi))); hgt = math_(nt, 'ADD', math_(nt, 'MULTIPLY', hu, 1.0), math_(nt, 'MULTIPLY', math_(nt, 'SUBTRACT', 1., fv), .75))
        else: hu = math_(nt, 'MINIMUM', math_(nt, 'MULTIPLY', math_(nt, 'SUBTRACT', .5, math_(nt, 'ABSOLUTE', math_(nt, 'SUBTRACT', fu, .5))), 12.), 1.); hgt = math_(nt, 'ADD', math_(nt, 'MULTIPLY', hu, .35), math_(nt, 'MULTIPLY', math_(nt, 'SUBTRACT', 1., fv), .7))
        hgt = math_(nt, 'ADD', hgt, math_(nt, 'MULTIPLY', r, .35)); k = math_(nt, 'ADD', .62, math_(nt, 'MULTIPLY', r, .62)); k = math_(nt, 'MULTIPLY', k, math_(nt, 'ADD', .55, math_(nt, 'MULTIPLY', hu, .5)))
        big = nz(nt, 9, 5, .65); k = math_(nt, 'MULTIPLY', k, math_(nt, 'ADD', .45, math_(nt, 'MULTIPLY', big, 1.15))); col = mul(nt, c, k)
        li = nz(nt, 26, 5, .75); f = math_(nt, 'MULTIPLY', math_(nt, 'SMOOTH_MAX', math_(nt, 'MULTIPLY', math_(nt, 'SUBTRACT', li, .56), 6.), 0., .1), .5); f = math_(nt, 'MINIMUM', f, .55); col = blend(nt, f, col, lin('#7d7a5c')); L.new(col, b.inputs['Base Color'])       # licheni
        bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 1; bp.inputs['Distance'].default_value = .0065; L.new(hgt, bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Normal']); b.inputs['Specular IOR Level'].default_value = .3; M[nm] = m
    m, b = zl.material('wall', rough=.9); nt = m.node_tree; nt.links.new(mul(nt, attr(nt), math_(nt, 'ADD', .7, math_(nt, 'MULTIPLY', nz(nt, 40), .6))), b.inputs['Base Color']); M['wall'] = m
    m, b = zl.material('glass', rough=.08); nt = m.node_tree; nt.links.new(attr(nt), b.inputs['Base Color']); M['glass'] = m
    m, b = zl.material('paint', rough=.4); nt = m.node_tree; nt.links.new(attr(nt), b.inputs['Base Color']); M['paint'] = m
    # foglie: riflessione + trasmissione, tinta diversa per ogni pianta
    for nm in ('leaf', 'petal'):
        m, b = zl.material(nm, rough=.55); nt = m.node_tree; L = nt.links; oi = nt.nodes.new('ShaderNodeObjectInfo'); h = nt.nodes.new('ShaderNodeHueSaturation'); L.new(attr(nt), h.inputs['Color'])
        if nm == 'leaf': L.new(math_(nt, 'ADD', .475, math_(nt, 'MULTIPLY', oi.outputs['Random'], .045)), h.inputs['Hue']); L.new(math_(nt, 'ADD', .8, math_(nt, 'MULTIPLY', math_(nt, 'FRACT', math_(nt, 'MULTIPLY', oi.outputs['Random'], 7.3)), .55)), h.inputs['Value']); h.inputs['Saturation'].default_value = .95
        L.new(h.outputs[0], b.inputs['Base Color']); b.inputs['Specular IOR Level'].default_value = .25; t = nt.nodes.new('ShaderNodeBsdfTranslucent'); L.new(h.outputs[0], t.inputs[0]); x = nt.nodes.new('ShaderNodeMixShader'); x.inputs[0].default_value = .35; L.new(b.outputs[0], x.inputs[1]); L.new(t.outputs[0], x.inputs[2]); o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); L.new(x.outputs[0], o.inputs[0]); M[nm] = m
    m, b = zl.material('carpaint', rough=.32, metal=.25, coat=1); nt = m.node_tree; oi = nt.nodes.new('ShaderNodeObjectInfo'); nt.links.new(oi.outputs['Color'], b.inputs['Base Color']); b.inputs['Coat Roughness'].default_value = .05; M['car'] = m
    M['cglass'] = zl.material('cglass', '#0e1418', rough=.05)[0]; M['lamp'] = zl.material('lamp', '#d8dce0', rough=.15)[0]; M['tail'] = zl.material('tail', '#7a0c0c', rough=.2)[0]
    # acqua
    for nm, c, sc, d in (('water', '#1f3a36', 30, .004), ('pool', '#3fa7b8', 55, .004)):
        m, b = zl.material(nm, c, rough=.06, ior=1.33); nt = m.node_tree; bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .35; bp.inputs['Distance'].default_value = d; nt.links.new(nz(nt, sc, 3), bp.inputs['Height']); nt.links.new(bp.outputs[0], b.inputs['Normal'])
        if nm == 'water': nt.links.new(mul(nt, attr(nt), math_(nt, 'ADD', .45, math_(nt, 'MULTIPLY', nz(nt, 3.5, 5), 1.0))), b.inputs['Base Color']); bp.inputs['Strength'].default_value = .5
        M[nm] = m
    return M


def groundplane(name, x0, y0, w, n, z, keep=False):
    """quadrato di suolo con la sua texture dipinta"""
    import bpy
    C, B = ground(x0, y0, w, n, keep); ims = []
    for a in (C, B):
        f = os.path.join(zl.OUT, f'.w4{os.getpid()}.png'); Image.fromarray(a).save(f, compress_level=1); im = bpy.data.images.load(f); im.name = name; im.colorspace_settings.name = 'Non-Color'; im.pack(); os.remove(f); ims.append(im)
    m, b = zl.material(name, rough=.92); nt = m.node_tree; L = nt.links; t = [nt.nodes.new('ShaderNodeTexImage') for _ in ims]; uv = nt.nodes.new('ShaderNodeUVMap')
    for q, im in zip(t, ims): q.image = im; q.extension = 'EXTEND'; L.new(uv.outputs[0], q.inputs[0])
    v = nt.nodes.new('ShaderNodeVectorMath'); v.operation = 'MULTIPLY'; L.new(t[0].outputs[0], v.inputs[0]); L.new(t[0].outputs[0], v.inputs[1]); geo = nt.nodes.new('ShaderNodeNewGeometry')
    ns = nt.nodes.new('ShaderNodeTexNoise'); ns.inputs['Scale'].default_value = 95; ns.inputs['Detail'].default_value = 5; ns.inputs['Roughness'].default_value = .8; L.new(geo.outputs['Position'], ns.inputs['Vector'])
    k = nt.nodes.new('ShaderNodeMapRange'); k.inputs[1].default_value = .3; k.inputs[2].default_value = .7; k.inputs[3].default_value = .82; k.inputs[4].default_value = 1.18; L.new(ns.outputs[0], k.inputs[0]); s = nt.nodes.new('ShaderNodeVectorMath'); s.operation = 'SCALE'; L.new(v.outputs[0], s.inputs[0]); L.new(k.outputs[0], s.inputs['Scale']); L.new(s.outputs[0], b.inputs['Base Color'])
    b.inputs['Specular IOR Level'].default_value = .2; bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Distance'].default_value = .014; bp.inputs['Strength'].default_value = .8; sc_ = nt.nodes.new('ShaderNodeSeparateColor'); L.new(t[1].outputs[0], sc_.inputs[0]); L.new(sc_.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Normal'])
    mb = MB(); q = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + w), (x0, y0 + w)]; mb.face([(x, y, z) for x, y in q], (1, 1, 1), 0, [((x - x0) / w, 1 - (y - y0) / w) for x, y in q], up=True); return mb.obj(name, [m])


# ------------------------------------------------------------------ prato vero: fili, fiori, pietre
def nodes(m):
    """scorciatoie per i nodi: add(tipo, {ingresso: valore o presa}) → nodo"""
    nt = m.node_tree

    def add(kind, inp=None, **k):
        n = nt.nodes.new('ShaderNode' + kind)
        for a, v in k.items(): setattr(n, a, v)
        for a, v in (inp or {}).items():
            q = n.inputs[a]
            if hasattr(v, 'node'): nt.links.new(v, q)
            else: q.default_value = v
        return n

    def mixc(f, a, b, mode='MIX'):
        n = add('Mix', data_type='RGBA', blend_type=mode); A = [q for q in n.inputs if q.type == 'RGBA']
        for q, v in ((n.inputs['Factor'], f), (A[0], a), (A[1], b)):
            if hasattr(v, 'node'): nt.links.new(v, q)
            else: q.default_value = v
        return [q for q in n.outputs if q.type == 'RGBA'][0]
    return add, mixc


def npmesh(name, V, F, C, mat, smoothed=True):
    """mesh da matrici numpy (unità di scena, y verso il basso già ribaltata dal chiamante); C = colore RGBA per vertice"""
    import bpy
    me = bpy.data.meshes.new(name); me.from_pydata((np.asarray(V, float) / 100).tolist(), [], [tuple(f) for f in F]); c = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); c.data.foreach_set('color', np.asarray(C, np.float32).ravel())
    me.materials.append(mat); me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smoothed)); me.update(); return me


def scatter(name, xy, z, rot, sc, idx, meshes):
    """istanzia meshes[idx] nei punti xy (unità di scena) con i nodi geometria: centinaia di migliaia di ciuffi in poca memoria"""
    import bpy
    n = len(xy); P = np.c_[(xy[:, 0] - 500) / 100, (500 - xy[:, 1]) / 100, np.broadcast_to(z, n) / 100].astype(np.float32); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', P.ravel())
    for nm, a in (('gira', rot), ('scala', sc)): me.attributes.new(nm, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.asarray(a, np.float32).ravel())
    me.attributes.new('quale', 'INT', 'POINT').data.foreach_set('value', np.asarray(idx, np.int32)); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); co = bpy.data.collections.new(name)
    for i, q in enumerate(meshes): co.objects.link(bpy.data.objects.new(f'{name}_{i:03d}', q))
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); N, L = g.nodes, g.links
    for d in ('INPUT', 'OUTPUT'): g.interface.new_socket('G', in_out=d, socket_type='NodeSocketGeometry')
    i, u, k, c = N.new('NodeGroupInput'), N.new('NodeGroupOutput'), N.new('GeometryNodeInstanceOnPoints'), N.new('GeometryNodeCollectionInfo'); c.inputs['Collection'].default_value = co; c.inputs['Separate Children'].default_value = True; c.inputs['Reset Children'].default_value = True; k.inputs['Pick Instance'].default_value = True
    for nm, t, to in (('gira', 'FLOAT_VECTOR', 'Rotation'), ('scala', 'FLOAT_VECTOR', 'Scale'), ('quale', 'INT', 'Instance Index')): a = N.new('GeometryNodeInputNamedAttribute'); a.data_type = t; a.inputs[0].default_value = nm; L.new(a.outputs[0], k.inputs[to])
    L.new(i.outputs[0], k.inputs['Points']); L.new(c.outputs[0], k.inputs['Instance']); L.new(k.outputs[0], u.inputs[0]); o.modifiers.new('G', 'NODES').node_group = g; return o


def tuft(rng, name, side, mat, dens=28., long=(.9, 1.7), wide=(.10, .17), up=(.35, 1.25), comb=.6, k=4, n=0):
    """zolla quadrata di lato side, da affiancare come piastrelle: radici uniformi, fili a nastro incurvati; comb = quota di fili pettinati dal tosaerba verso +x"""
    n = n or int(dens * side * side + .5); X0, Y0 = rng.uniform(-side / 2, side / 2, (2, n)); f = np.where(rng.random(n) < comb, rng.normal(0, .7, n), rng.uniform(0, 2 * np.pi, n)); L = rng.uniform(*long, n) * rng.choice([1, 1, 1, .7, 1.2], n); w = rng.uniform(*wide, n)
    t = np.linspace(0, 1, k); th = rng.uniform(*up, n)[:, None] + rng.uniform(.1, 1.0, n)[:, None] * t; bend = rng.normal(0, .35, n)[:, None] * t; dx, dy = np.cos(f[:, None] + bend), np.sin(f[:, None] + bend); st = L[:, None] / (k - 1); cum = lambda q: np.concatenate([np.zeros((n, 1)), np.cumsum(q[:, :-1] * st, 1)], 1)
    X, Y, Z = X0[:, None] + cum(np.sin(th) * dx), Y0[:, None] + cum(np.sin(th) * dy), cum(np.cos(th)); W = w[:, None] * (np.minimum(1, .6 + 2 * t) * (1 - t ** 2.4) + .05) * .5; tw = rng.uniform(-.9, .9, n)[:, None]
    lx, ly, lz = -dy * np.cos(tw) - np.cos(th) * dx * np.sin(tw), dx * np.cos(tw) - np.cos(th) * dy * np.sin(tw), np.sin(th) * np.sin(tw); C = np.stack([X, Y, Z], -1); S = np.stack([lx, ly, lz], -1) * W[..., None]; V = np.stack([C - S, C + S], 2).reshape(-1, 3)
    b = np.arange(n)[:, None] * k * 2 + np.arange(k - 1)[None] * 2; F = np.stack([b, b + 1, b + 3, b + 2], -1).reshape(-1, 4); u0, s0 = rng.uniform(0, 200, 2), int(rng.integers(300, 303))
    v = np.exp(rng.normal(0, .24, n) + .22 * noise(X0 + u0[0], Y0 + u0[1], .8, s0)); h = rng.normal(0, .8, n) + .6 * noise(X0 + u0[1], Y0 + u0[0], 1.3, s0 + 3); dry = np.where(rng.random(n) < .05, rng.uniform(.3, .85, n), 0)
    q = np.stack([v * (1.05 + .15 * h), v * (1 + .02 * h), v * np.maximum(.3, .98 - .16 * h), dry], -1)[:, None] * np.ones((1, k, 1)); q[..., :3] *= (.42 + .58 * np.minimum(1, t * 1.9))[None, :, None]; q[..., 3] = np.maximum(q[..., 3], (t > .99) * .35)
    return npmesh(name, V, F, np.repeat(q.reshape(-1, 4), 2, 0), mat)


ZS = 6.                                                # lato della zolla grande = larghezza di una striscia del tosaerba


def turf(stones):
    """prato: zolle affiancate senza giunte, orientate come le strisce del tosaerba e suddivise (6 → 1,5 → 0,5) verso i bordi; il colore viene dalla mappa dipinta, quindi chiazze secche e strisce restano dov'erano"""
    import bpy
    rng = np.random.default_rng(404); LW, er = G.pop('turf'); f = os.path.join(zl.OUT, f'.w4{os.getpid()}.png'); Image.fromarray(LW).save(f, compress_level=1); im = bpy.data.images.load(f); im.name = 'prato'; im.colorspace_settings.name = 'Non-Color'; im.pack(); os.remove(f)
    m, b = zl.material('erba', rough=.5); add, mixc = nodes(m); pos = add('NewGeometry').outputs['Position']; uv = add('VectorMath', {0: pos, 1: (1 / 12,) * 3, 2: (.5, .5, 0)}, operation='MULTIPLY_ADD'); tx = add('TexImage', {0: uv.outputs[0]}, image=im, extension='EXTEND').outputs[0]
    at_ = add('Attribute', attribute_name='Col'); c = add('VectorMath', {0: tx, 1: tx}, operation='MULTIPLY').outputs[0]; c = add('VectorMath', {0: c, 1: at_.outputs['Color']}, operation='MULTIPLY').outputs[0]; c = add('VectorMath', {0: c, 'Scale': GAIN}, operation='SCALE').outputs[0]; c = mixc(at_.outputs['Alpha'], c, lin('#a89a62'))
    b.inputs['Specular IOR Level'].default_value = .35; m.node_tree.links.new(c, b.inputs['Base Color']); tr = add('BsdfTranslucent', {0: mixc(.35, c, lin('#a9c23c'))}); o = next(n for n in m.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'); m.node_tree.links.new(add('MixShader', {0: .32, 1: b.outputs[0], 2: tr.outputs[0]}).outputs[0], o.inputs[0])
    lib = [tuft(rng, f'zg{i}', ZS, m) for i in range(10)] + [tuft(rng, f'zm{i}', ZS / 4, m) for i in range(10)] + [tuft(rng, f'zp{i}', ZS / 12, m, long=(.7, 1.45)) for i in range(12)] + [tuft(rng, f'za{i}', .5, m, long=(1.5, 2.8), wide=(.12, .19), up=(.15, .9), comb=.2, k=6, n=18) for i in range(6)]
    k = er.shape[0] / AW; msk = er > 128
    for x, y, a, q, _ in stones: i, j = (int((v - A0) * k) for v in (y, x)); w = np.s_[i - 12:i + 13, j - 12:j + 13]; yy, xx = np.mgrid[i - 12:i + 13, j - 12:j + 13]; msk[w] &= np.hypot((xx + .5) / k + A0 - x, (yy + .5) / k + A0 - y) > q * 1.02
    up = (np.arange(er.shape[0]) / k).astype(int); lb = G['lab'][up][:, up]; brd = (lb != np.roll(lb, 1, 0)) | (lb != np.roll(lb, 1, 1)); d1, d2 = ((nd.distance_transform_edt(q) / k).astype(np.float32) for q in (msk, msk & ~brd)); del brd
    S = lambda A, x, y: nd.map_coordinates(A, [(y - A0) * k - .5, (x - A0) * k - .5], order=1, mode='nearest'); lab_ = lambda x, y: lb[np.clip(((y - A0) * k).astype(int), 0, len(lb) - 1), np.clip(((x - A0) * k).astype(int), 0, len(lb) - 1)]; out = []; mang = G['mow'][0]
    for l in np.unique(lb[msk]):
        ys, xs = np.nonzero((lb == l) & msk); xs, ys = xs[::3] / k + A0, ys[::3] / k + A0; th = (PK_A if l == 0 else mang[l]) + math.pi / 2; c, s = math.cos(th), math.sin(th); xy = lambda u, v: (u * c - v * s, u * s + v * c); u, v = xs * c + ys * s, ys * c - xs * s
        gu, gv = (np.arange(math.floor(q.min() / ZS), math.floor(q.max() / ZS) + 1) for q in (u, v)); iu, iv = (q.ravel() for q in np.meshgrid(gu, gv)); u, v = (iu + .5) * ZS, (iv + .5) * ZS; row = iv
        for lev, side in enumerate((ZS, ZS / 4, ZS / 12)):
            x, y = xy(u, v)
            if lev < 2: ok = (S(d2, x, y) > side * .72) & (lab_(x, y) == l)
            else: ok = (S(d1, x, y) > .10) & (lab_(x, y) == l)
            n = ok.sum(); half = np.where((row[ok] // 2 if l == 0 else row[ok]) % 2 == 0, 0, math.pi); out.append(np.c_[x[ok], y[ok], -th + half + (rng.uniform(0, 6.28, n) * (rng.random(n) < .4) if lev == 2 else 0), np.full(n, lev), np.ones(n)])
            if lev == 2: break
            m_ = 4 if lev == 0 else 3; o_ = (np.arange(m_) + .5) / m_ * side - side / 2; ou, ov = (q.ravel() for q in np.meshgrid(o_, o_)); u, v, row = (u[~ok][:, None] + ou).ravel(), (v[~ok][:, None] + ov).ravel(), np.repeat(row[~ok], m_ * m_); x, y = xy(u, v); q = S(d1, x, y) > -side; near = lab_(x, y) == l
            if lev == 0: near |= S(d2, x, y) < 1.5
            u, v, row = u[near & q], v[near & q], row[near & q]
    A = np.concatenate(out); cnt = np.bincount(A[:, 3].astype(int))

    def grid(s):
        n = int(900 / s); u, v = np.meshgrid(np.arange(n), np.arange(int(n / .866))); P = np.stack([50 + (u + .5 * (v % 2)) * s, 50 + v * s * .866], -1).reshape(-1, 2); P += rng.uniform(-.4, .4, P.shape) * s; return P[msk[tuple(((P[:, i] - A0) * k).astype(int) for i in (1, 0))]]
    P = grid(.75); d = S(d1, *P.T); lg = fbm(P[:, 0], P[:, 1], 9, 61, 2); e = [P[(d > .1) & (d < 1.0) & (rng.random(len(P)) < .10 + .5 * (lg > .25))]]; P = grid(2.4); lg = fbm(P[:, 0], P[:, 1], 14, 62, 3); e.append(P[(S(d1, *P.T) > .6) & (rng.random(len(P)) < .02 + .16 * smooth(.2, .7, lg))])      # ciuffi più alti ai bordi e qua e là
    A = np.concatenate([A] + [np.c_[p, rng.uniform(0, 6.28, len(p)), np.full(len(p), 3), np.full(len(p), q)] for p, q in zip(e, (.7, .55))]); n = len(A); lv = A[:, 3].astype(int); hz = np.clip(1 + .2 * fbm(A[:, 0], A[:, 1], 9, 63, 2), .75, 1.25) * np.clip(.62 + .5 * S(d1, A[:, 0], A[:, 1]), .62, 1)
    scatter('Prato', A[:, :2], 0., np.c_[np.zeros((n, 2)), A[:, 2]], np.c_[A[:, 4], A[:, 4] * rng.choice([-1, 1], n), A[:, 4] * hz], np.array([0, 10, 20, 32])[lv] + (rng.random(n) * np.array([10, 10, 12, 6])[lv]).astype(int), lib); print('[zl] zolle', n, cnt)
    # fiori: margherite e trifoglio nelle stesse macchie di prima
    m, b = zl.material('fiore', rough=.6); add, mixc = nodes(m); c = add('Attribute', attribute_name='Col').outputs['Color']; m.node_tree.links.new(c, b.inputs['Base Color']); b.inputs['Specular IOR Level'].default_value = .2; o = next(n for n in m.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'); m.node_tree.links.new(add('MixShader', {0: .25, 1: b.outputs[0], 2: add('BsdfTranslucent', {0: c}).outputs[0]}).outputs[0], o.inputs[0])
    fl = [daisy(rng, f'marg{i}', m) for i in range(6)] + [clover(rng, f'trif{i}', m) for i in range(5)] + [daisy(rng, f'ranu{i}', m, True) for i in range(2)]
    P = grid(.62); pz = fbm(P[:, 0], P[:, 1], 22, 34, 3); d = S(d1, *P.T); kd = noise(P[:, 0], P[:, 1], 17, 64); u = rng.random(len(P)); ok = (d > .35) & (u < .001 + .13 * smooth(.22, .62, pz)); P, kd = P[ok], kd[ok]; n = len(P); q = rng.random(n); idx = np.where(q < .03, 11 + rng.integers(0, 2, n), np.where(q < .5 + .45 * np.sign(kd), 6 + rng.integers(0, 5, n), rng.integers(0, 6, n))); s_ = rng.uniform(.6, 1.1, n)
    scatter('Fiori', P, 0., np.c_[rng.normal(.10, .22, n), rng.normal(-.10, .22, n), rng.uniform(0, 6.28, n)], np.c_[s_, s_, rng.uniform(.8, 1.1, n)], idx, fl); print('[zl] fiori', n)


PK_A = math.atan2(.94, .35)                            # normale alle strisce del parco
GAIN = 2.35                                            # i fili si fanno ombra a vicenda: compensazione, così la luminosità media resta quella della mappa dipinta


def stalk(h, r=.022, c=(.10, .17, .04)):
    a = np.arange(5) / 5 * 2 * np.pi; V = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(5, z)] for z in (0, h)]); F = [(i, (i + 1) % 5, 5 + (i + 1) % 5, 5 + i) for i in range(5)]; return V, F, np.tile([*c, 1], (10, 1))


def dome(R, z0, sq, c0, c1, seed, nu=9, nv=5, bump=.12):
    """capolino: mezza sfera granulosa"""
    q = np.random.default_rng(seed); V, F, C = [], [], []
    for j in range(nv + 1):
        for i in range(nu): p = j / nv * math.pi * .62; a = 2 * math.pi * (i + .5 * (j % 2)) / nu; k = 1 + q.uniform(-bump, bump); V.append((R * k * math.sin(p) * math.cos(a), R * k * math.sin(p) * math.sin(a), z0 + R * sq * k * math.cos(p))); t = q.uniform(0, 1); C.append([*(np.array(c0) * (1 - t) + np.array(c1) * t), 1])
    for j in range(nv):
        for i in range(nu): b = (i + (j % 2)) % nu; F += [(j * nu + i, (j + 1) * nu + (i + (j % 2)) % nu, (j + 1) * nu + (i - 1 + (j % 2)) % nu), (j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + b)]
    return np.array(V), F, np.array(C)


def join(parts, name, m):
    V, F, C, n = [], [], [], 0
    for v, f, c in parts: V.append(v); F += [tuple(i + n for i in q) for q in f]; C.append(c); n += len(v)
    return npmesh(name, np.concatenate(V), F, np.concatenate(C), m, False)


def daisy(rng, name, m, yellow=False):
    """margheritina (o ranuncolo): petali separati, bottone giallo, gambo"""
    h = rng.uniform(.75, 1.0); R = rng.uniform(.36, .46) * (.8 if yellow else 1); n = 5 if yellow else int(rng.integers(13, 18)); V, F, C = [], [], []; w = .95 if yellow else .26; white = np.array(lin('#e9c21c' if yellow else '#f1f0ea')[:3])
    for i in range(n):
        a = 2 * math.pi * (i + rng.uniform(-.2, .2)) / n; L = R * rng.uniform(.86, 1.08); up = rng.uniform(-.05, .28); c, s = math.cos(a), math.sin(a); b = len(V); k = white * rng.uniform(.82, 1.05)
        for u, q in ((.18, .45), (.55, .95), (.88, .9), (1.0, .35)):
            for sg in (-1, 1): x, y = L * u, sg * R * w * q * .5; V.append((x * c - y * s, x * s + y * c, h + R * up * u * u + .01 * (i % 2))); C.append([*(k * (.72 + .28 * min(1, u * 1.6))), 1])
        F += [(b + 2 * j, b + 2 * j + 2, b + 2 * j + 3, b + 2 * j + 1) for j in range(3)]
    return join([(np.array(V), F, np.array(C)), dome(R * .30, h, .7, lin('#c98f10')[:3], lin('#edc12a')[:3], int(rng.integers(1e6))), stalk(h)], name, m)


def clover(rng, name, m):
    """trifoglio bianco: capolino tondo di piccoli fiori, più rosato e spento in basso"""
    h = rng.uniform(.6, .85); R = rng.uniform(.22, .30); q = [stalk(h)]
    for i in range(34):
        z = 1 - 1.45 * (i + .5) / 34; a = i * 2.39996; s = math.sqrt(max(0, 1 - z * z)); d = np.array([s * math.cos(a), s * math.sin(a), z]) + rng.normal(0, .06, 3); d /= np.linalg.norm(d); e = np.cross(d, [0, .3, 1]); e /= np.linalg.norm(e); g_ = np.cross(d, e); c = np.array(lin('#efece0')[:3]) * (.72 + .28 * max(0, z)) * rng.uniform(.8, 1.06) * (np.array([1, .88, .84]) if z < .1 else 1); T = np.array([0, 0, h])
        q.append((np.array([T + d * R * .45 + e * .035 * k_ + g_ * .035 * l_ for k_, l_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [T + d * R * rng.uniform(.92, 1.12) + g_ * .02]), [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], np.c_[np.vstack([np.tile(c * .55, (4, 1)), c * 1.05]), np.ones(5)]))
    return join(q, name, m)


def flags(stones):
    """passi giapponesi: lastre di pietra spaccata, tutte diverse, con bordo smussato, crepe, licheni e terra negli spigoli"""
    import bpy
    m, b = zl.material('lastra', rough=.9); add, mixc = nodes(m); L = m.node_tree.links; pos = add('NewGeometry').outputs['Position']; at_ = add('Attribute', attribute_name='Col'); rn = add('ObjectInfo').outputs['Random']; nz = lambda s, d=5, r=.6: add('TexNoise', {'Vector': pos, 'Scale': s, 'Detail': d, 'Roughness': r}).outputs[0]; rg = lambda v, a, b_, c=0., d=1.: add('MapRange', {0: v, 1: a, 2: b_, 3: c, 4: d}).outputs[0]
    big, fine = nz(62, 6, .62), nz(240, 4, .7); warp = add('VectorMath', {0: pos, 1: add('VectorMath', {0: add('TexNoise', {'Vector': pos, 'Scale': 70.}).outputs['Color'], 'Scale': .02}, operation='SCALE').outputs[0]}).outputs[0]; crack = rg(add('TexVoronoi', {'Vector': warp, 'Scale': 27.}, feature='DISTANCE_TO_EDGE').outputs[0], .0, .022, 1, 0)
    base = mixc(rn, lin('#a39d92'), lin('#b0a088')); c = mixc(rg(big, .40, .60), mixc(.55, base, lin('#5f5a52')), base); c = mixc(rg(fine, .36, .52, .55, 0), c, lin('#4c463e')); c = mixc(rg(fine, .60, .68, 0, .55), c, lin('#ddd6c8')); c = mixc(rg(nz(95, 3, .5), .60, .64, 0, .6), c, lin('#c3c0a2')); c = mixc(add('Math', {0: crack, 1: rg(nz(33, 2), .50, .60, 0, .6)}, operation='MULTIPLY').outputs[0], c, lin('#514a3f'))
    mo = add('Math', {0: at_.outputs['Alpha'], 1: rg(nz(85, 4, .65), .42, .52)}, operation='MULTIPLY').outputs[0]; c = mixc(mo, c, lin('#4a5228')); c = add('VectorMath', {0: c, 1: at_.outputs['Color']}, operation='MULTIPLY').outputs[0]; L.new(c, b.inputs['Base Color']); b.inputs['Specular IOR Level'].default_value = .3
    bp = add('Bump', {'Strength': .8, 'Distance': .005, 'Height': add('Math', {0: rg(big, .35, .65), 1: add('Math', {0: crack, 1: .5}, operation='MULTIPLY').outputs[0]}, operation='SUBTRACT').outputs[0]}); L.new(bp.outputs[0], b.inputs['Normal'])
    rng = np.random.default_rng(78); na, prof = 96, ((0, 1), (.2, 1), (.4, 1), (.6, 1), (.76, 1), (.87, .99), (.93, .95), (.97, .82), (1., .5), (1.015, 0))
    for i, (x, y, a, R, k) in enumerate(stones):
        t = np.arange(na) / na * 2 * np.pi; nc = int(rng.integers(5, 8)); ca = (np.arange(nc) + rng.uniform(-.34, .34, nc)) / nc * 2 * np.pi; cr = rng.uniform(.80, 1.06, nc); ro = np.min([q / np.maximum(np.cos(t - p), .05) for p, q in zip(ca, cr)], 0); ro = nd.gaussian_filter1d(np.minimum(ro, 1.3), 1.3, mode='wrap'); ro *= 1 + .016 * np.sin(6 * t + i) + .012 * np.sin(11 * t + 2 * i) + .012 * nd.gaussian_filter1d(rng.normal(size=na), 1, mode='wrap'); ro *= R * 1.04 / np.sqrt((ro ** 2).mean())
        V, C = [], []; tl = rng.normal(0, .035, 2)
        for s, z in prof:
            u, v = ro * s * np.cos(t), ro * s * np.sin(t); un = .05 * np.sin(2.3 * u + i) * np.cos(1.9 * v - i) + .03 * np.sin(5.1 * u - v + i); V.append(np.c_[u, v, (.74 + un + tl[0] * u + tl[1] * v) * z]); C.append(np.c_[np.full((na, 3), k * (.8 if s > .95 else 1.)), np.full(na, smooth(.72, 1., s))])
        F = [(j * na + e, (j + 1) * na + e, (j + 1) * na + (e + 1) % na, j * na + (e + 1) % na) for j in range(len(prof) - 1) for e in range(na)]; me = npmesh(f'lastra{i}', np.concatenate(V), F, np.concatenate(C), m); o = bpy.data.objects.new(me.name, me); o.location = ((x - 500) / 100, (500 - y) / 100, 0); o.rotation_euler = (0, 0, a); bpy.context.collection.objects.link(o)


# ------------------------------------------------------------------ scena
def build():
    import bpy
    s = zl.reset(4); R = random.Random(4); r = np.random.default_rng(4); plan(); trim(); zl.world_color('#a9c1e2', .74); zl.sun((-1, .92, 1.25), 4.6, .6, (1, .93, .82)); M = materials(); col = bpy.context.collection; s.view_settings.exposure = .08
    s.cycles.debug_use_spatial_splits = True; s.cycles.max_bounces = 6; s.cycles.diffuse_bounces = 2; s.cycles.transmission_bounces = 4; s.cycles.adaptive_threshold = .05; s.cycles.adaptive_min_samples = 14          # erba: rimbalzi corti e BVH adatto ai fili sottili
    H = G['houses']; V = vegetation(M['leaf'], None, M['petal']); V['tree'] = V['tree'][:7] * 3 + V['tree'][7:]

    def inst(me, x, y, z=0., rot=None, sc=1., c=None):
        o = bpy.data.objects.new(me.name, me); o.location = ((x - 500) / 100, (500 - y) / 100, z / 100); o.rotation_euler = (0, 0, R.uniform(0, 6.283) if rot is None else -rot); o.scale = (sc,) * 3 if np.isscalar(sc) else sc
        if c: o.color = lin(c) if isinstance(c, str) else c
        col.objects.link(o); return o
    mb = MB(); w = MB(); pool = MB(); it = MB()
    for h in H: house(mb, h, R)
    church(mb, R)
    for i, (x, y) in enumerate(((548, 142), (570, 138), (592, 135), (614, 138), (556, 160), (578, 156))):
        T = frame(x, y, -.12 + R.gauss(0, .05)); c = ['#b3342c', '#2f6a4a', '#c9a23a', '#355f92', '#b3342c', '#d8d4c8'][i]
        for k in range(8):
            u = -8 + 2 * k; q = shade(c, 1) if k % 2 else shade('#e4e0d4', 1); [it.face([T(u, sg * 5.5, 8), T(u + 2, sg * 5.5, 8), T(u + 2, 0, 10.5), T(u, 0, 10.5)], q, 0, up=True) for sg in (1, -1)]
        it.box(T, -7, 7, 6.2, 8.2, 2.5, 3.2, shade('#8a6b4a', 1), 0); [it.disc(T, -6 + 1.5 * k, 7.2, .6, 3.2, 3.9, shade(R.choice(['#c4512a', '#d8a52c', '#5f8a3a', '#a42a2a']), 1), 0, 7) for k in range(9)]
    # --- laghetto, molo, barche
    p = G['pond']; c0 = np.array(POND[:2]); ks = (1.0, .95, .88, .76, .55, .01); cs = [lin(h)[:3] for h in ('#6b684b', '#58664a', '#3f5b4e', '#304f4c', '#28464a', '#254349')]
    for j in range(5):                                                                      # riva bassa e chiara → centro profondo
        for i in range(len(p)): a, b = p[i] - c0, p[(i + 1) % len(p)] - c0; w.face([(*(c0 + v * k), .35) for v, k in ((a, ks[j]), (b, ks[j]), (b, ks[j + 1]), (a, ks[j + 1]))], [cs[j], cs[j], cs[j + 1], cs[j + 1]], 0, up=True)
    T = frame(616, 582, .12); br = shade('#7d6a52', 1)
    for i in range(12): it.box(T, i * 2.6, i * 2.6 + 2.2, -4, 4, 2.2, 2.8, shade('#83705a', R.uniform(.75, 1.15)), 0)
    for x, y, a, c in ((651, 592, .9, '#9a4334'), (654, 566, -.4, '#d8d2c4'), (700, 590, 2.2, '#3b5f7d')):
        T = frame(x, y, a); n = 10; o = [(8 * math.cos(t), 2.9 * math.sin(t) * (1 if math.cos(t) < .2 else 1 - .6 * math.cos(t) ** 3)) for t in np.linspace(0, 2 * np.pi, n * 2, endpoint=False)]
        for i in range(n * 2): a_, b_ = o[i], o[(i + 1) % (2 * n)]; it.face([T(*a_, 2.4), T(*b_, 2.4), T(b_[0] * .8, b_[1] * .7, 2.4), T(a_[0] * .8, a_[1] * .7, 2.4)], shade(c, 1), 0, up=True); it.face([T(*a_, 0), T(*b_, 0), T(*b_, 2.4), T(*a_, 2.4)], shade(c, .8), 0)
        it.face([T(q[0] * .8, q[1] * .75, 1) for q in o], shade('#a58a68', 1), 0, up=True)
        for u in (-2.5, 1.5): it.box(T, u, u + 1.3, -2, 2, 1.6, 2, shade('#c0a37c', 1), 0)
    # --- chiosco ottagonale, giochi, panchine, lampioni
    T = frame(*KIOSK, .2); a = [2 * math.pi * (i + .5) / 8 for i in range(8)]; it.disc(T, 0, 0, 13, 0, 2, shade('#a39a8c', 1), 0, 8)
    for i in range(8): p0, p1 = (15 * math.cos(a[i]), 15 * math.sin(a[i])), (15 * math.cos(a[(i + 1) % 8]), 15 * math.sin(a[(i + 1) % 8])); mb.face([T(*p0, 17), T(*p1, 17), T(0, 0, 28)], shade('#5f7a70', R.uniform(.9, 1.1)), SLATE, [(i * 13, 0), (i * 13 + 11, 0), (i * 13 + 5.5, 17)], up=True); it.box(T, p0[0] * .86 - .5, p0[0] * .86 + .5, p0[1] * .86 - .5, p0[1] * .86 + .5, 0, 17, shade('#e0dccf', 1), 0)
    x, y = PLAY; T = frame(x, y, .5); it.box(T, -6, 4, -5, 5, 0, 11, shade('#b98a3c', 1), 0); it.face([T(4, -2, 10), T(22, -2, 1), T(22, 2, 1), T(4, 2, 10)], shade('#c43a2c', 1), 0, up=True); it.face([T(-7, -6, 13), T(5, -6, 13), T(5, 0, 18), T(-7, 0, 18)], shade('#2f6fa0', 1), 0, up=True); it.face([T(-7, 6, 13), T(5, 6, 13), T(5, 0, 18), T(-7, 0, 18)], shade('#2f6fa0', 1), 0, up=True)
    T = frame(x + 26, y + 22, -.4); it.box(T, -11, 11, -.5, .5, 14, 15, shade('#b8b2a6', 1), 0)
    for u in (-11, 11): it.box(T, u - .5, u + .5, -5, 5, 0, .8, shade('#b8b2a6', 1), 0); it.box(T, u - .4, u + .4, -.4, .4, 0, 14, shade('#b8b2a6', 1), 0)
    for u in (-5, 4): it.box(T, u - 1.6, u + 1.6, 2, 3.4, 4, 4.6, shade('#22262a', 1), 0)
    for p, q in G['paths'][:3]:
        L_ = arclen(p)[-1]; t = 20
        while t < L_: (x, y), d = at(p, t); n = np.array([-d[1], d[0]]) * R.choice([-1, 1]) * (q / 2 + 3); T = frame(x + n[0], y + n[1], math.atan2(d[1], d[0])); [it.box(T, -4, 4, v, v + .8, 2, 2.4, shade('#8a6a48', 1), 0) for v in (-1.4, -.4, .6)]; t += R.uniform(48, 80)
    for _, w_, sw, p in G['roads'][:3]:
        t = 24; sd = 1
        while t < arclen(p)[-1]:
            (x, y), d = at(p, t); n = np.array([-d[1], d[0]]) * sd; c = np.array([x, y]) + n * (w_ / 2 + 1.2); T = frame(c[0], c[1], math.atan2(-n[1], -n[0]))
            if abs(x - 500) < 420: it.box(T, -.35, .35, -.35, .35, 0, 25, shade('#6f7472', 1), 0); it.box(T, 0, 6, -.25, .25, 24.4, 25, shade('#6f7472', 1), 0); it.box(T, 4.5, 7.5, -.7, .7, 24, 25, shade('#9aa09e', 1), 0)
            t += 62; sd = -sd
    # --- siepi, muretti, cespugli di confine
    g = GARDEN; q = g[2] / 2; hedges = [e for e in G['edges'] if not (abs(e[0] - g[0]) < q + 8 and abs(e[1] - g[1]) < q + 8)]; st = np.arange(-q, q + .1, 6.7)
    hedges += [(g[0] + t, g[1] + q, 0, 'hedge', 1) for t in st] + [(g[0] - q, g[1] + t, math.pi / 2, 'hedge', 1) for t in st] + [(g[0] + q, g[1] + t, math.pi / 2, 'hedge', 1) for t in st] + [(g[0] + t, g[1] - q, 0, 'hedge', 1) for t in st if abs(t) > 14]
    for x, y, a, k, hh in hedges:
        if k == 'hedge': hs = .75 + .45 * (hh * 37 % 100) / 100; inst(R.choice(V['hedge']), x, y, 0, a + R.choice([0, math.pi]), (1.0, .85 + .3 * (hh % 7) / 7, hs * R.uniform(.95, 1.05)))
        elif k == 'wall': mb.box(frame(x, y, a), -4.6, 4.6, -.7, .7, 0, 5.2 + R.uniform(0, .5), shade(['#b5a78f', '#a9a49a', '#8f7a66'][hh % 3], R.uniform(.92, 1.05)), WALL)
        elif R.random() < .6: inst(R.choice(V['bush']), x, y, 0, None, R.uniform(.035, .075))
    # --- alberi e cose nei giardini
    lab, dh, dA, xx, yy, drv, rad = (G[k] for k in ('lab', 'dh', 'dA', 'xx', 'yy', 'drv', 'rad')); taken = nd.binary_dilation(drv, iterations=4) | (low([('P', p) for p, _ in G['patios']]) > 0)

    def spot(i, clr, tries=40):
        ys, xs = cand[i]
        for _ in range(tries):
            k = R.randrange(len(ys)); y, x = ys[k], xs[k]
            if dh[y, x] > clr * .8 + 2 and dA[y, x] > clr * .7 + 6 and not taken[y, x]: yy_, xx_ = np.ogrid[max(0, y - 30):y + 30, max(0, x - 30):x + 30]; k = np.s_[max(0, y - 30):y + 30, max(0, x - 30):x + 30]; taken[k] |= np.hypot(yy_ - y, xx_ - x) < clr * .9; return x + A0 + .5, y + A0 + .5
    cand = {i: np.nonzero((lab == i) & (dh > 5)) for i in range(1, len(H) + 1)}; nb = []; deck = []
    for i, h in enumerate(H, 1):
        if i == 1 or len(cand[i][0]) < 120: continue
        ar = len(cand[i][0]); 
        if R.random() < .30 and ar > 1500 and (c := spot(i, 15)): T = frame(*c, h['a']); deck.append(('P', rect(*c, 27.6, 17.6, h['a']))); it.box(T, -13.5, 13.5, -8.5, 8.5, 0, .6, shade('#c3b8a4', 1), 0); pool.face([T(u, v, .8) for u, v in ((-11, -6), (11, -6), (11, 6), (-11, 6))], (1, 1, 1), 0, up=True); [it.box(T, u, u + 3.4, 9.5, 16.5, 1.4, 2.2, shade('#e4dfd4', 1), 0) for u in (-6, 1)]
        if R.random() < .5 and (c := spot(i, 9)): hs = dict(x=c[0], y=c[1], l=R.uniform(11, 17), w=R.uniform(9, 12), a=h['a'] + R.choice([0, 1.57])); T = frame(hs['x'], hs['y'], hs['a']); mb.box(T, -hs['l'] / 2, hs['l'] / 2, -hs['w'] / 2, hs['w'] / 2, 0, 10, shade('#8f7355', 1), WALL, top=False); roof(mb, T, hs['l'], hs['w'], 10, .5, 'gable', R.choice(['#5b564f', '#7a4b38', '#6d6a60']), SLATE, R, ov=1)
        if R.random() < .22 and (c := spot(i, 9)): T = frame(*c, 0); it.disc(T, 0, 0, 7.5, 3.6, 4, shade('#2f5e9a', 1), 0, 18); it.disc(T, 0, 0, 6.2, 4.05, 4.1, shade('#15171a', 1), 0, 18)
        if 'patio' in h:
            (px, py), n = h['patio']; T = frame(px, py, h['a']); c = R.choice(['#d8cdb6', '#b5493a', '#dcd8cf', '#5d7a5a', '#c98f3c'])
            if R.random() < .6: [it.face([T(6.5 * math.cos(t), 6.5 * math.sin(t), 10), T(6.5 * math.cos(t + .785), 6.5 * math.sin(t + .785), 10), T(0, 0, 12.4)], shade(c, R.uniform(.92, 1.05)), 0, up=True) for t in np.arange(8) * .785]
            else: it.disc(T, 0, 0, 2.8, 3, 3.5, shade('#d9d4c8', 1), 0, 14); [it.box(T, 4.4 * math.cos(t) - 1.1, 4.4 * math.cos(t) + 1.1, 4.4 * math.sin(t) - 1.1, 4.4 * math.sin(t) + 1.1, 1.8, 2.2, shade('#4c5256', 1), 0) for t in (.3, 1.87, 3.44, 5.0)]
        if R.random() < .3 and (c := spot(i, 11)): nb += [('P', rect(c[0], c[1] + v, 19, 3.6, .05)) for v in (-7, -1.6, 3.8)]; [inst(R.choice(V['bush']), c[0] + u + R.uniform(-.6, .6), c[1] + v + .2, 0, None, R.uniform(.012, .022)) for v in (-7, -1.6, 3.8) for u in np.arange(-8, 9, 2.7)]
        for _ in range(min(6, int(ar / 520 + R.random()))):
            t = R.random(); q_ = R.uniform(8, 13) if t < .55 else R.uniform(13, 21)
            if c := spot(i, q_ * .8): inst(R.choice(V['con']), *c, 0, None, q_ * .62 / 100) if t > .88 else inst(R.choice(V['tree']), *c, 0, None, (q_ / 100, q_ / 100 * R.uniform(.85, 1.15), q_ / 100 * R.uniform(.8, 1.15)))
        for _ in range(int(ar / 260)):
            if c := spot(i, 3.5, 12): inst(R.choice(V['bush'] + V['flower']), *c, 0, None, R.uniform(.022, .05))
    G['beds'] = nb; G['deck'] = deck
    # --- giardino privato (portale 0): aiuole fiorite, melo, pietre
    x, y = g[0], g[1]; B = low(beds()) > 0; ys, xs = np.nonzero(B)
    for k in r.choice(len(ys), 230): inst(R.choice(V['flower'] * 2 + V['bush'][:3]), xs[k] + A0 + R.random(), ys[k] + A0 + R.random(), 0, None, R.uniform(.018, .036))
    inst(V['tree'][1], x - 36, y + 34, 0, None, .15); inst(V['tree'][3], x + 43, y + 41, 0, None, .12); inst(V['con'][1], x + 46, y - 44, 0, None, .055)
    stones = [(x - 6 + 10 * math.sin(i / 8 * 3), y - 50 + 38 * i / 8, 6.283 * R.random(), 1.9 * R.uniform(.85, 1.1), R.uniform(.85, 1.1)) for i in range(9)]; flags(stones)
    # --- parco: alberi a gruppi, mai sul prato del portale 1
    pk = G['park']; hard = (low([band(p, q + 9) for p, q in G['paths']] + [('P', (G['pond'] - POND[:2]) * 1.1 + POND[:2]), ('P', rect(*COURT[:2], COURT[2] + 12, COURT[3] + 12, COURT[4])), ('D', PLAY[0] + 6, PLAY[1] + 6, 40), ('D', *KIOSK, 30), ('D', LAWN[0], LAWN[1], 78)]) > 0); ok = pk & ~hard & (dA > 12); dn = fbm(xx, yy, 95, 55, 2); n = 0; pt = []
    ys, xs = np.nonzero(ok)
    for k in r.permutation(len(ys)):
        x, y = xs[k] + A0, ys[k] + A0; q_ = R.choice([R.uniform(12, 18), R.uniform(17, 27)])
        if dn[ys[k], xs[k]] < R.uniform(-.25, .35) or any(math.hypot(x - a, y - b) < (q_ + c) * .78 for a, b, c in pt) or math.hypot(x - LAWN[0], y - LAWN[1]) < 68 + q_: continue
        pt.append((x, y, q_)); inst(R.choice(V['con']) if R.random() < .1 else R.choice(V['tree']), x, y, 0, None, (q_ / 100, q_ / 100 * R.uniform(.88, 1.12), q_ / 100 * R.uniform(.85, 1.15)))
        if len(pt) > 62: break
    for i in range(150): j = R.randrange(120); q_ = (G['pond'][j] - POND[:2]) * R.uniform(.96, 1.08) + POND[:2]; (math.sin(j * .16) > -.1) and inst(V['reed'][0], q_[0], q_[1], 0, None, R.uniform(.022, .04))
    for i in range(70):                                                                      # ninfee
        a_ = R.gauss(.9, .5); d_ = R.uniform(.6, .9); q_ = (POND[0] + POND[2] * d_ * math.cos(a_), POND[1] + POND[3] * d_ * math.sin(a_)); it.disc(frame(*q_, 0), 0, 0, R.uniform(.9, 1.8), .5, .55 + .004 * i, shade('#5c7a38', R.uniform(.7, 1.1)), 0, 9)
    # --- alberi lungo i campi e in piazza
    fe = G['fedge']; ed = np.nonzero((fe < 5) & (lab == 0) & ~pk & (dA > 14) & (rad > 330) & (rad < 520) & (low([('P', G['plaza'])]) == 0)); tn = fbm(xx, yy, 60, 77, 2); pt = []
    for k in r.permutation(len(ed[0]))[:2600]:
        y, x = ed[0][k], ed[1][k]; q_ = R.uniform(8, 20)
        if tn[y, x] < -.12 or any(math.hypot(x - a, y - b) < (q_ + c) * .6 for a, b, c in pt): continue
        pt.append((x, y, q_)); inst(R.choice(V['tree']), x + A0, y + A0, 0, None, (q_ / 100, q_ / 100, q_ / 100 * R.uniform(.8, 1.1)))
    ed = np.nonzero((lab == 0) & ~pk & (dA > 6) & (dA < 22) & (rad > 395) & (rad < 510)); [inst(R.choice(V['bush'] + V['tree']), ed[1][k] + A0, ed[0][k] + A0, 0, None, R.uniform(.05, .12)) for k in r.permutation(len(ed[0]))[:110]]
    for x, y in ((520, 150), (522, 176), (524, 202), (526, 228), (560, 252), (620, 255), (650, 246), (676, 232), (672, 176), (648, 146)): inst(V['tree'][int(x) % 7], x, y, 0, None, R.uniform(.10, .145))
    # --- automobili
    cm = {k: carmesh(k, [M['car'], M['cglass'], M['lamp'], M['tail']]) for k in ('city', 'sedan', 'wagon', 'van')}; paints = ['#d9dbdc', '#d9dbdc', '#1a1c1f', '#7c8287', '#a9afb3', '#23406b', '#8a1a1c', '#3a3f44', '#e8e6e0', '#58656b', '#6e2f22', '#b8a57f']
    car = lambda x, y, a: inst(cm[R.choice(['city', 'city', 'sedan', 'wagon', 'sedan', 'wagon', 'van'])], x, y, 0, a, .76, R.choice(paints))
    for h in H:
        if 'car' in h and R.random() < .75: (x, y), a = h['car']; car(x, y, a + R.choice([0, math.pi]) + R.gauss(0, .03))
    for nm, w_, sw, p in G['roads'][:3]:
        T = arclen(p)[-1]; t = R.uniform(20, 60)
        while t < T:
            (x, y), d = at(p, t); n = np.array([-d[1], d[0]]); sg = R.choice([-1, 1]); a = math.atan2(d[1], d[0]) + (0 if sg > 0 else math.pi)
            if min(math.hypot(x - 474, y - 300), math.hypot(x - 477, y - 743)) > 45: car(*(np.array([x, y]) + n * sg * w_ * .24), a + R.gauss(0, .012))
            t += R.uniform(70, 190)
    for i in range(8):
        if i not in (2, 6): car(525.2 + i * 8.4, 263 - i * 1.3, 1.44 + R.choice([0, math.pi]) + R.gauss(0, .02))
    # --- persone
    pm = []
    for i, (c1, c2) in enumerate((('#b03a2e', '#2a3040'), ('#e8e4da', '#3b4a6b'), ('#2f5d8a', '#1e1e22'), ('#d9a53a', '#5a4a3a'), ('#5d7a4e', '#2b2b30'), ('#c9708a', '#e0d8c8'))):
        q = MB(); T = lambda u, v, z: (500 + u, 500 + v, z); q.disc(T, 0, -.6, .55, 0, 4, shade(c2, 1), 0, 6); q.disc(T, 0, .6, .55, 0, 4, shade(c2, 1), 0, 6); q.disc(T, 0, 0, 1.0, 3.8, 6.6, shade(c1, 1), 0, 8, 1.15); q.disc(T, .1, -1.35, .4, 4, 6.4, shade(c1, .9), 0, 6); q.disc(T, .1, 1.35, .4, 4, 6.4, shade(c1, .9), 0, 6); q.disc(T, 0, 0, .7, 6.7, 7.9, shade('#4a3324', 1), 0, 8, .5); pm.append(q.mesh(f'man{i}', [M['paint']]))
    for p, q in G['paths'][:4]:
        for _ in range(5): (x, y), d = at(p, R.uniform(10, arclen(p)[-1] - 10)); inst(R.choice(pm), x + R.uniform(-3, 3), y + R.uniform(-3, 3))
    for _, w_, sw, p in G['roads'][:3]:
        for _ in range(11):
            (x, y), d = at(p, R.uniform(200, arclen(p)[-1] - 200)); n = np.array([-d[1], d[0]]) * R.choice([-1, 1]) * (w_ / 2 + sw / 2); inst(R.choice(pm), x + n[0], y + n[1])
    for _ in range(12): inst(R.choice(pm), R.uniform(515, 660), R.uniform(235, 262))
    mb.obj('Case', [M[k] for k in ('tile', 'slate', 'wall', 'glass', 'paint')]); it.obj('Oggetti', [M['paint']]); w.obj('Acqua', [M['water']]); pool.obj('Piscine', [M['pool']])
    # --- suolo: mappa generale + due riquadri ad alta risoluzione attorno ai portali
    groundplane('suolo', A0, A0, AW, 3000, 0, True); trim(); turf(stones); trim(); groundplane('p0', 250 - 128, 520 - 128, 256, 1500, .12); groundplane('p1', 600 - 128, 395 - 128, 256, 1500, .12)
    bl = MB(); ys, xs = np.nonzero(np.isin(G['field'], np.nonzero((G['ftype'] == 1) | (G['ftype'] == 4))[0]) & (rad > 398) & (rad < 500) & (dA > 14) & (fe > 16) & (lab == 0) & ~pk)
    for k in r.permutation(len(ys))[:70]:
        T = frame(xs[k] + A0, ys[k] + A0, R.uniform(0, 3.1)); a = [math.pi * i / 6 for i in range(7)]; [bl.face([T(u0, -2.2 * math.cos(p), 1 + 2.2 * math.sin(p)), T(u1, -2.2 * math.cos(p), 1 + 2.2 * math.sin(p)), T(u1, -2.2 * math.cos(q), 1 + 2.2 * math.sin(q)), T(u0, -2.2 * math.cos(q), 1 + 2.2 * math.sin(q))], shade('#a8925a', R.uniform(.8, 1.1)), 0, up=True) for p, q in zip(a, a[1:]) for u0, u1 in ((-2, 2),)]
    if bl.f: bl.obj('Balle', [M['wall']])
    print('[zl] case', len(H), 'oggetti', len(bpy.data.objects), 'facce', len(mb.f)); G.clear(); LAT.clear(); del mb, it, w, pool, bl, cand, taken, ok, hard, dn, tn, fe, xx, yy, rad, dh, dA, lab, drv; trim()


def post(a, x, y, w):
    """velo d'aria: neri appena sollevati e azzurrati, come in una vera foto aerea"""
    l = np.clip(a, 0, 1) ** 2.2; l = l * .985 + np.array([.0045, .006, .0085]); return np.clip(l, 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(4, build, persp=PERSP, post=post, details=[(250, 520, 240), (600, 395, 240)], spp=(28, 32, 36))
