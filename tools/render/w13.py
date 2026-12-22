"""13 — Plancton: micrografia in campo oscuro. Gusci di silice luminosi come vetro, pigmenti dorati, un'alga verde al centro.
Quasi tutto è luce diffusa dai bordi (emissione + trasparenza): è proprio ciò che si vede in campo oscuro."""
import bpy, math
import numpy as np
import zl
from zl import P, lin
from w7 import G, mesh, grid, ico, noise3, fbm, quiet, inst, scatter, tube, join, lathe
D = 20.; LD = tuple(np.array([-.55, .6, .58]) / np.linalg.norm([-.55, .6, .58])); HV = np.array(LD) + np.array([0, 0, 1]); HV = tuple(HV / np.linalg.norm(HV))
C0 = np.array(P(480, 520, 0))                              # alga verde
SIL = '#a9dcf4'; GOLD = '#c98a22'


# ---------------------------------------------------------------- materiali
def lit(g, lo=.45, hi=1.25):
    n = g.n('NewGeometry').outputs['Normal']; return g.rng(g.vec('DOT_PRODUCT', n, LD), -.6, .9, lo, hi)


def far(g):
    return g.rng(g.sep(g.pos())[2], -6., -.8, .16, 1.)


def spec(g, p=60.):
    n = g.n('NewGeometry').outputs['Normal']; return g.math('POWER', g.math('MAXIMUM', g.vec('DOT_PRODUCT', n, HV), 0.), p)


def irid(g, col, k=.35, scale=1.3):
    """Leggera iridescenza strutturale: il colore scivola tra azzurro, verde acqua e oro."""
    n = g.noise(g.pos(), scale, 2); c = g.mix(g.rng(n, .35, .52), '#6fb4ff', '#9ff0e0'); c = g.mix(g.rng(n, .52, .68), c, '#ffd99a'); return g.mix(k, col, c)


def glass(name, col=SIL, core=.012, edge=.8, p=2.6, tint=.985, shine=.7, ir=.3, grain=0., sp=90.):
    """Involucro trasparente: quasi nero di fronte, brillante di taglio."""
    m, _ = zl.material(name); g = G(m); k = g.math('ADD', core, g.math('MULTIPLY', g.math('POWER', g.facing(), p), edge)); k = g.math('MULTIPLY', k, lit(g))
    if grain: k = g.math('MULTIPLY', k, g.rng(g.noise(g.obj(), grain, 5, .65), .3, .7, .45, 1.5))
    k = g.math('ADD', k, g.math('MULTIPLY', spec(g, sp), shine)); g.out(g.adds(g.clear((tint, tint, tint, 1)), g.emit(irid(g, col, ir), g.math('MULTIPLY', k, far(g))))); return m


def line(name, col=SIL, k=.5, ir=.4, a=.8):
    """Dettagli sottili di silice (areole, coste, spine)."""
    m, _ = zl.material(name); g = G(m); e = g.emit(irid(g, col, ir), g.math('MULTIPLY', g.math('ADD', g.math('MULTIPLY', lit(g, .35, 1.2), k), g.math('MULTIPLY', g.facing(), k * .5)), far(g))); g.out(g.mixs(g.math('MULTIPLY', far(g), a), g.clear(), e)); return m


def pigment(name, a, b, k=.55, al=.85, scale=9., soft=.8):
    """Cloroplasti, gocce d'olio, organi: corpi densi ma traslucidi, granulosi."""
    m, _ = zl.material(name); g = G(m); o = g.pos(); n = g.math('ADD', g.math('MULTIPLY', g.noise(o, scale, 5, .65), .7), g.math('MULTIPLY', g.noise(o, scale * 6, 3), .3))
    c = g.mix(g.rng(n, .36, .64), a, b); s = g.math('ADD', g.math('MULTIPLY', lit(g, .4, 1.2), k), g.math('MULTIPLY', spec(g, 30.), .25)); f = g.math('POWER', g.math('SUBTRACT', 1., g.facing()), soft)
    g.out(g.mixs(g.math('MULTIPLY', f, al), g.clear(), g.emit(c, g.math('MULTIPLY', s, far(g))))); return m


def group(objs, loc, rot=(0, 0, 0), sc=1.):
    e = bpy.data.objects.new('grp', None); bpy.context.collection.objects.link(e); e.location = loc; e.rotation_euler = rot; e.scale = (sc,) * 3
    for o in objs:
        if o.parent is None: o.parent = e
    return e


def blobs(rng, pts, size, mat, flat=.55, name='pl', n=4):
    """Piccoli corpi irregolari (4 varianti) su punti dati."""
    out = []; pts = np.asarray(pts, float); size = np.broadcast_to(size, len(pts)); V, F = ico(n)
    for k in range(4):
        s = slice(k, None, 4)
        if len(pts[s]): v = V * np.array([1, rng.uniform(.65, .95), flat]) * (1 + .26 * noise3(V * 1.7 + 11 * k, 5))[:, None]; out.append(scatter(mesh(name, v, F, mat), pts[s], size[s], np.c_[rng.normal(0, .25, (len(pts[s]), 2)), np.ones(len(pts[s]))], rng))
    return out


# ---------------------------------------------------------------- diatomee centriche
def frustule(R, h, mats, n=128):
    """Due valve a scatola di Petri: cupole basse + mantello."""
    pr = [(.001, h * .62), (.4 * R, h * .66), (.75 * R, h * .74), (.92 * R, h * .72), (.985 * R, h * .55), (R, h * .25), (R, -h * .25), (.985 * R, -h * .55), (.92 * R, -h * .72), (.75 * R, -h * .74), (.4 * R, -h * .66), (.001, -h * .62)]
    s = np.linspace(0, len(pr) - 1, 80); pr = np.array(pr); pr = np.stack([np.interp(s, np.arange(len(pr)), pr[:, i]) for i in (0, 1)], 1); return mesh('fru', *lathe(pr, n), mats['glass'])


def ring3(R, r, z, n=128, s=8): a = np.arange(n) * 2 * math.pi / n; return tube(np.c_[R * np.cos(a), R * np.sin(a), a * 0 + z], r, s, True)


def radial(R0, R1, n, r, z0, z1, off=0., bow=0.):
    out = []
    for i in range(n): a = 2 * math.pi * (i + off) / n; s = np.linspace(0, 1, 6); q = R0 + (R1 - R0) * s; out.append(tube(np.c_[q * np.cos(a), q * np.sin(a), z0 + (z1 - z0) * s + bow * s * (1 - s)], r, 5))
    return out


def coscinodiscus(rng, M, R=.84):
    h = .16; o = [frustule(R, h, M)]; pts = []
    for j in range(int((R * .93 - .07) / .030)):
        r = .07 + .030 * j; n = int(round(2 * math.pi * r / .0335)); a = (np.arange(n) + .5 * (j % 2)) * 2 * math.pi / n + .02 * math.sin(j); jit = rng.normal(0, .0016, (2, n)); pts.append(np.c_[r * np.cos(a) + jit[0], r * np.sin(a) + jit[1], h * (.64 + .1 * np.clip(r / R / .75, 0, 1)) + 0 * a])
    pts = np.concatenate(pts); hexa = lathe([(.98, 0), (.86, .22), (.70, .0), (.86, -.22), (.98, 0)], 6); o.append(scatter(mesh('areo', *hexa, M['areo'], smooth=False), pts, .0178, np.repeat([[0, 0, 1.]], len(pts), 0), rng))
    parts = radial(.955 * R, 1.0 * R, 150, .0035, h * .66, h * .2) + [ring3(R * .945, .006, h * .70), ring3(R * 1.0, .008, h * .22), ring3(R * 1.0, .008, -h * .22), ring3(.055, .006, h * .66, 40)]
    parts += [tube(np.array([[R * math.cos(a), R * math.sin(a), h * .3], [R * 1.055 * math.cos(a), R * 1.055 * math.sin(a), h * .34]]), .004, 5) for a in np.arange(40) * math.pi / 20]; o.append(mesh('rib', *join(parts), M['line']))
    p = []
    while len(p) < 38:
        a, r = rng.uniform(0, 6.28), R * .84 * rng.uniform() ** .45; q = np.array([r * math.cos(a), r * math.sin(a), h * rng.uniform(.70, .84)])
        if all(np.linalg.norm((q - w)[:2]) > .118 for w in p): p.append(q)
    return o + blobs(rng, p, rng.uniform(.055, .085, len(p)), M['gold'])


def arachnoidiscus(rng, M, R=.70):
    h = .12; o = [frustule(R, h, M)]; z = h * .72; parts = radial(.16 * R, .96 * R, 26, .0075, z, z, 0, .02) + radial(.52 * R, .96 * R, 26, .005, z, z, .5) + radial(.80 * R, .97 * R, 52, .0035, z, z, .25) + radial(.05 * R, .13 * R, 22, .004, z, z)
    parts += [ring3(R * r, .0032 if i % 3 else .005, z, 128, 6) for i, r in enumerate(np.linspace(.17, .95, 23))] + [ring3(R * .13, .009, z, 48), ring3(R * .97, .011, h * .5), ring3(R, .010, 0)]; o.append(mesh('rib', *join(parts), M['line'])); p = []
    while len(p) < 16:
        a, r = rng.uniform(0, 6.28), R * .8 * rng.uniform() ** .5; q = np.array([r * math.cos(a), r * math.sin(a), h * rng.uniform(.76, .9)])
        if all(np.linalg.norm((q - w)[:2]) > .15 for w in p): p.append(q)
    return o + blobs(rng, p, rng.uniform(.045, .085, len(p)), M['amber'])


def actinoptychus(rng, M, R=.58):
    h = .12; o = [frustule(R, h, M)]; pts, hi, parts = [], [], []; zf = lambda a: h * .7 + .035 * np.tanh(4 * np.sin(3 * a))
    X, Y = np.meshgrid(np.arange(-40, 41), np.arange(-46, 47)); x = (X + .5 * (Y % 2)).ravel() * .0265; y = Y.ravel() * .0265 * .866; r = np.hypot(x, y); a = np.arctan2(y, x); k = (r < R * .93) & (r > .12 * R) & (np.abs(np.sin(3 * a)) > .05 / (r / R + .05) * .35)
    p = np.c_[x, y, zf(a)][k]; up = np.sin(3 * a[k]) > 0; hexa = mesh('areo', *lathe([(.95, 0), (.8, .25), (.62, 0)], 6), M['line'], smooth=False); o.append(scatter(hexa, p[up], .0150, np.repeat([[0, 0, 1.]], up.sum(), 0), rng)); hexb = mesh('areo', *lathe([(.95, 0), (.8, .25), (.62, 0)], 6), M['line2'], smooth=False); o.append(scatter(hexb, p[~up], .0150, np.repeat([[0, 0, 1.]], (~up).sum(), 0), rng))
    parts = radial(.12 * R, .95 * R, 6, .008, h * .7, h * .7) + radial(.94 * R, R, 110, .003, h * .6, h * .1) + [ring3(R * .945, .007, h * .66), ring3(R, .009, 0), ring3(.12 * R, .007, h * .7, 40)]; o.append(mesh('rib', *join(parts), M['line']))
    q = [(rng.uniform(.25, .75) * R * math.cos(b), rng.uniform(.25, .75) * R * math.sin(b), h * .9) for b in np.linspace(0, 6, 11)]; return o + blobs(rng, q, rng.uniform(.05, .085, len(q)), M['gold'])


# ---------------------------------------------------------------- diatomee pennate
def pennate(rng, M, L=.95, W=.2, kind='navicula', sig=0., dist=.026):
    pw = {'navicula': (2., .85), 'pinnularia': (6., .55), 'gyro': (2.2, .9)}[kind]; w = lambda s: W * np.clip(1 - np.abs(s) ** pw[0], 0, 1) ** pw[1] + .004; ax = lambda s: sig * (s - 1.15 * s ** 3) * 2; h = W * .55
    s = np.linspace(-1, 1, 150); v = np.arange(36) * 2 * math.pi / 36; S, T = np.meshgrid(s, v, indexing='ij'); V = np.stack([S * L, ax(S) + w(S) * np.cos(T), h * np.sin(T) * (w(S) / W) ** .5], -1).reshape(-1, 3); o = [mesh('valve', V, grid(150, 36, False, True), M['glass'])]
    dome = lambda s_, q: np.c_[s_ * L, ax(s_) + w(s_) * q, h * np.sqrt(np.clip(1 - q * q, 0, 1)) * (w(s_) / W) ** .5 + .003]; parts = []
    parts += [tube(dome(s[2:-2], np.full(146, e)), .008, 6) for e in (-.985, .985)]
    if kind == 'gyro':                                                                   # areole in reticolo fine
        X, Y = np.meshgrid(np.arange(-70, 71), np.arange(-20, 21)); x = (X + .5 * (Y % 2)).ravel() * dist * .62; q = Y.ravel() * dist * .54 / W; s_ = x / L; k = np.abs(s_) < .97; s_, q = s_[k], q[k]; q = q * W / np.maximum(w(s_), .02); k = (np.abs(q) < .93) & (np.abs(q * w(s_)) > .010); o.append(scatter(mesh('dot', *ico(1), M['line']), dome(s_[k], q[k]), .0055, None, rng))
    else:
        for x in np.arange(-L * .965, L * .965, dist):
            s0 = x / L; tilt = .030 * math.copysign(1, s0) * (1 - abs(s0)) if kind == 'navicula' else .035 * math.copysign(1, s0) * (.5 - abs(s0)); clear = .16 + (.22 * math.exp(-(s0 / .06) ** 2))
            for e in (-1, 1): q = np.linspace(clear, .95, 6); parts.append(tube(dome(np.clip(s0 + tilt * (q - .5) * 2, -.985, .985), e * q), .0042 if kind == 'navicula' else .0070, 5))
    for e in (-1, 1): t = np.linspace(.03, .94, 60); q = .035 * np.sin(np.clip((t - .03) * 9, 0, 1.57)) * np.ones(60) * .8; parts += [tube(dome(e * t, q), .0045, 5), tube(dome(e * t, -q), .0045, 5)]
    V, F = ico(3); parts.append((V * np.array([.028, .022, .012]) + np.array([0, 0, h]), F)); o.append(mesh('stria', *join(parts), M['line']))
    V, F = ico(5)                                                                         # due cloroplasti a lamina
    for e in (-1, 1):
        for c in ((-.45, .45) if kind != 'pinnularia' else (0,)):
            l = .36 if kind != 'pinnularia' else .74; ss = np.clip(c + V[:, 0] * l, -.97, .97); p = np.c_[ss * L, ax(ss) + w(ss) * (e * .50 + .36 * V[:, 1]), h * (.80 + .22 * V[:, 2])]; o.append(mesh('chl', p + .012 * np.stack([noise3(p * 9, 1), noise3(p * 9, 2), noise3(p * 9, 3)], 1), F, M['gold']))
    q = np.array([[rng.uniform(-.7, .7) * L, 0, 0] for _ in range(5)]); q[:, 1] = ax(q[:, 0] / L) + rng.normal(0, .02, 5); return o + blobs(rng, q, rng.uniform(.018, .034, 5), M['oil'], 1., n=3)


# ---------------------------------------------------------------- catena di Chaetoceros
def chaetoceros(rng, M, n=8):
    o, glassp, setae = [], [], []; sp = .235; a = .098; b = .135; bend = lambda x: .10 * np.sin(x * 1.3 + .4)
    for i in range(n):
        x0 = (i - (n - 1) / 2) * sp; u = np.linspace(-1, 1, 26); V = []; ph = np.arange(28) * 2 * math.pi / 28; tw = .5 * math.sin(i * .5)
        for q in u: r = (1 - abs(q) ** 14) ** .5 * .995 + .004; V.append(np.c_[np.full(28, x0 + a * q * (1 + 0 * ph)) + np.sign(q) * .030 * (abs(q) ** 6) * np.cos(ph) ** 2, bend(x0) + b * r * np.cos(ph), .075 * r * np.sin(ph)])
        glassp.append((np.concatenate(V), grid(26, 28, False, True)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                L = rng.uniform(1.0, 1.7); t = np.linspace(0, 1, 60); lean = (i - (n - 1) / 2) * .20 + sx * .16; ca = lean + rng.normal(0, .06)
                p = np.c_[x0 + sx * (a + .02) + L * (ca * t + .55 * ca * t * t), bend(x0) + sy * (b * .93 + L * (t - .16 * t * t)), rng.normal(0, .22) * L * t * t + sy * tw * .2 * t]; setae.append(tube(p, .0085 * (1 - .75 * t) + .0012, 6))
    o.append(mesh('cha', *join(glassp), M['glass'])); o.append(mesh('setae', *join(setae), M['line3']))
    q = []
    for i in range(n): x0 = (i - (n - 1) / 2) * sp; q += [(x0 + rng.normal(0, .035), bend(x0) + rng.uniform(-.075, .075), rng.normal(0, .02)) for _ in range(4)]
    return o + blobs(rng, q, rng.uniform(.026, .044, len(q)), M['gold'])


def asterionella(rng, M, n=9, L=.42):
    parts, q = [], []
    for i in range(n):
        a = 2 * math.pi * i / n + rng.normal(0, .06); t = np.linspace(0, 1, 40); r = .012 + .022 * np.exp(-(t / .10) ** 2) + .012 * np.exp(-((t - 1) / .06) ** 2); r[-1] *= .4; d = np.array([math.cos(a), math.sin(a), rng.normal(0, .15)]); parts.append(tube(np.outer(.03 + t * L, d), r, 10)); q += [d * L * f for f in (.28, .5, .74)]
    return [mesh('ast', *join(parts), M['glass2'])] + blobs(rng, q, .020, M['gold'], .9, n=3)


# ---------------------------------------------------------------- radiolare: gusci a reticolo
def radiolarian(rng, M):
    def lattice(R, sub, r, sq=1.):
        V, F = ico(sub); V = V / np.linalg.norm(V, axis=1, keepdims=True); V += rng.normal(0, .012 * 4 / sub ** 2, V.shape); c = V[F].mean(1); c /= np.linalg.norm(c, axis=1, keepdims=True); e = {}; parts = []
        for i, f in enumerate(F):
            for x, y in ((0, 1), (1, 2), (2, 0)): e.setdefault((min(f[x], f[y]), max(f[x], f[y])), []).append(i)
        for a, b in (v for v in e.values() if len(v) == 2): t = np.linspace(0, 1, 4)[:, None]; p = c[a] * (1 - t) + c[b] * t; p *= R / np.linalg.norm(p, axis=1, keepdims=True); parts.append(tube(p, r * (1 + .45 * (2 * t[:, 0] - 1) ** 2), 6))
        return join(parts)
    o = [mesh('lat', *lattice(.50, 4, .0072), M['line']), mesh('lat2', *lattice(.26, 3, .0065), M['amberline'])]; parts, fine = [], []; V, _ = ico(1); V = V / np.linalg.norm(V, axis=1, keepdims=True)
    for d in V: d = d + rng.normal(0, .05, 3); d /= np.linalg.norm(d); L = rng.uniform(.86, 1.12); t = np.linspace(0, 1, 26); parts.append(tube(np.outer(.24 + t * (L - .24), d), .020 * (1 - t) ** .8 * (1 + .18 * np.cos(t * 40)) + .0015, 8))
    for i in range(150): d = rng.normal(size=3); d /= np.linalg.norm(d); t = np.linspace(0, 1, 14); s = np.cross(d, rng.normal(size=3)); fine.append(tube(np.outer(.5 + t * rng.uniform(.25, .62), d) + np.outer(t * t * .04, s), .0022, 4))
    v, f = ico(6); o += [mesh('spi', *join(parts), M['line']), mesh('axo', *join(fine), M['faint']), mesh('cap', v * .235 * (1 + .10 * fbm(v * 2.2, 4, 7))[:, None], f, M['amber2'])]; q = rng.normal(size=(120, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True); q *= rng.uniform(.30, .46, (120, 1)); return o + blobs(rng, q, rng.uniform(.012, .03, 120), M['gold2'], .9, n=3)


# ---------------------------------------------------------------- dinoflagellato Ceratium
def remeshed(parts, mat, vox=.014, it=8, name='rm'):
    o = mesh(name, *join(parts), mat); md = o.modifiers.new('r', 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = vox; md.use_smooth_shade = True; md = o.modifiers.new('s', 'SMOOTH'); md.iterations = it; md.factor = .6; return o


def bead(c, r):
    V, F = ico(2); return [(V * r_ + c_, F) for c_, r_ in zip(c, r)]


def ceratium(rng, M):
    V, F = ico(5); body = [(V * np.array([.27, .24, .15]), F), (V * np.array([.22, .20, .12]) + np.array([0, .16, 0]), F), (V * np.array([.2, .16, .12]) + np.array([-.05, -.15, 0]), F)]; t = np.linspace(0, 1, 40); t = np.linspace(0, 1, 90)
    horns = [*bead(np.c_[.03 * np.sin(t * 3), .10 + 1.12 * t, 0 * t], (.17 * (1 - t) ** 2.4 + .026 - .008 * t)), *bead(np.c_[.14 + .40 * np.sin(t * 1.75), -.16 - .30 * np.sin(np.clip(t * 2.6, 0, 1.57)) * (1 - t * .3) + .98 * t ** 2.0, .02 * t], (.10 * (1 - t) ** 1.5 + .022 - .006 * t)), *bead(np.c_[-.12 - .47 * np.sin(t * 1.75), -.18 - .36 * np.sin(np.clip(t * 2.6, 0, 1.57)) * (1 - t * .3) + 1.02 * t ** 2.1, -.02 * t], (.115 * (1 - t) ** 1.5 + .022 - .006 * t))]
    a = np.arange(80) * 2 * math.pi / 80; o = [remeshed(body + horns, M['theca'])]; g_ = [tube(np.c_[.325 * np.cos(a), .02 + e + .02 * np.sin(a) + .035 * np.cos(a), .175 * np.sin(a)], .010, 6, True) for e in (-.035, .035)]; o.append(mesh('cing', *join(g_), M['line4']))
    fl = np.linspace(0, 1, 80); o.append(mesh('flag', *tube(np.c_[.05 + .22 * fl + .03 * np.sin(fl * 22) * fl, -.15 - 1.0 * fl + .04 * np.cos(fl * 19) * fl, .12 + 0 * fl], .0032, 5), M['faint2'])); q = []
    while len(q) < 46:
        p = np.array([rng.uniform(-.26, .26), rng.uniform(-.25, .32), rng.uniform(-.06, .06)])
        if (p[0] / .27) ** 2 + ((p[1] - .02) / .30) ** 2 < 1: q.append(p)
    return o + blobs(rng, q, rng.uniform(.028, .05, len(q)), M['gold2'], .6)


# ---------------------------------------------------------------- copepode visto dal dorso
def copepod(rng, M):
    o = []; s = np.linspace(0, 1, 220); prof = .30 * np.sin(math.pi * np.clip(s * .93 + .035, 0, 1) ** .72) ** .72 * (1 - .28 * s ** 3); seg = np.array([.40, .56, .70, .82, .92]); 
    for q in seg: prof = prof * (1 - .10 * np.exp(-((s - q) / .010) ** 2)) + .012 * zl.smooth(q - .05, q - .008, s) * (s < q)
    prof = prof * np.sqrt(np.clip(1.0001 - (1 - np.clip(s / .05, 0, 1)) ** 2, 0, 1)) + .002; v, f = lathe(np.c_[prof, -s * 1.05], 72); v = np.c_[v[:, 2] + .62, v[:, 0], v[:, 1] * .72]; o.append(mesh('prosome', v, f, M['chitin']))
    p = [(0, .001)]; x = 0                                                                 # urosoma: anelli decrescenti
    for w, l in ((.115, .10), (.10, .13), (.085, .10), (.078, .09), (.074, .08)): p += [(x + .008, w * .82), (x + .02, w), (x + l * .8, w * .96), (x + l, w * .80)]; x += l
    p += [(x, .001)]; p = np.array(p); t = np.linspace(0, 1, 120) * (len(p) - 1); pr = np.stack([np.interp(t, np.arange(len(p)), p[:, i]) for i in (1, 0)], 1); v, f = lathe(pr, 40); o.append(mesh('uro', np.c_[-.40 - v[:, 2], v[:, 0], v[:, 1] * .8], f[:, ::-1], M['chitin'])); xe = -.40 - x
    hair, limbs = [], []
    for e in (-1, 1):
        limbs.append(tube(np.c_[np.linspace(xe + .02, xe - .17, 8), e * (.040 + .02 * np.linspace(0, 1, 8)), np.zeros(8)], np.linspace(.026, .017, 8), 10))
        for i, (an, L) in enumerate(((.02, .62), (.10, .50), (.24, .34), (-.10, .30), (.55, .16))):   # setole piumose
            u = np.linspace(0, 1, 40); base = np.array([xe - .165, e * .06, 0]); d = np.array([-math.cos(an), e * math.sin(an), 0]); c = base + np.outer(u * L, d) + np.outer(u ** 2 * .05 * e, [0, 1, 0]); hair.append(tube(c, .0060 * (1 - u) + .0012, 5))
            for j in range(4, 38): n = np.array([-d[1], d[0], 0]); l = .055 * (1 - u[j]) ** .5; hair += [tube(np.array([c[j], c[j] + d * l * .7 + q * n * l]), .0011, 3) for q in (-1, 1)]
        u = np.linspace(0, 1, 90); L = 1.30; A = 1.05 + 1.35 * u ** 1.2; dx, dy = np.cos(A), np.sin(A); c = np.stack([.50 + np.cumsum(dx) * L / 90, e * (.13 + np.cumsum(dy) * L / 90), .02 + .05 * np.sin(u * 3)], 1)      # antenne segmentate
        r = (.034 * (1 - u) ** .8 + .006) * (1 - .22 * np.exp(-((u * 17 % 1 - .5) / .12) ** 2)); limbs.append(tube(c, r, 12))
        for j in range(3, 90, 4):
            for q in (1, -.6): n = np.array([-(-dy[j]) * 1, -dx[j] * e, 0]) * q; d = np.array([dx[j], e * dy[j], 0]); l = rng.uniform(.08, .17) * (1 if q > 0 else .6); w = np.linspace(0, 1, 8)[:, None]; hair.append(tube(c[j] + n * l * w + d * l * .7 * w ** 2 + np.array([0, 0, rng.normal(0, .04)]) * w, .0024 * (1 - w[:, 0]) + .0008, 4))
        for i in range(5):                                                                 # zampe natatorie, sotto il corpo
            x0 = .32 - .14 * i; w = np.linspace(0, 1, 14); c = np.c_[x0 - .26 * w, e * (.12 + .15 * np.sin(w * 1.8)), -.16 - .04 * w]; limbs.append(tube(c, .028 * (1 - w) + .006, 8)); hair += [tube(np.array([c[k], c[k] + np.array([-.13 - .03 * rng.uniform(), e * .05, 0])]), .0016, 3) for k in range(6, 14)]
        c = np.array([.56, 0, .03]) + np.outer(np.linspace(0, 1, 20), [.16, e * .15, 0]) + np.outer(np.sin(np.linspace(0, 3, 20)) * .02, [1, 0, 0]); limbs.append(tube(c, np.linspace(.022, .006, 20), 8))
        V, F = ico(3); q = rng.normal(size=(400, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True); q = q * np.array([.26, .098, .085]) * rng.uniform(.5, 1, (400, 1)); keep = []
        for w in q:
            if all(np.linalg.norm(w - z) > .066 for z in keep): keep.append(w)
        q = np.array(keep); q = np.c_[q[:, 0], q[:, 1], q[:, 2]]; rot = .30 * e; q = np.c_[q[:, 0] * math.cos(rot) + q[:, 1] * math.sin(rot), -q[:, 0] * math.sin(rot) + q[:, 1] * math.cos(rot), q[:, 2]] + np.array([-.68, e * .235, 0]); o.append(scatter(mesh('egg', V, F, M['egg']), q, .040, None, rng))
    V, F = ico(5); gut = V * np.array([.40, .075, .06]); gut[:, 1] *= 1 + .5 * np.exp(-((V[:, 0] - .5) / .3) ** 2); gut += np.array([.02, 0, 0]) + .012 * np.stack([noise3(V * 4, i) for i in (1, 2, 3)], 1); o += [mesh('hair', *join(hair), M['hair']), mesh('limb', *join(limbs), M['chitin2']), mesh('gut', gut, F, M['gut'])]
    for e in (-1, 1): o.append(mesh('oil', V * np.array([.24, .05, .04]) * (1 + .1 * noise3(V * 2, 9))[:, None] + np.array([.0, e * .135, .03]), F, M['oil'])); mus = [tube(np.array([[.45, e * (.05 + .035 * k), .06], [-.30, e * (.03 + .030 * k), .05]]), .0050, 5) for k in range(5)]; o.append(mesh('mus', *join(mus), M['faint']))
    V, F = ico(4); o.append(mesh('eye', V * np.array([.034, .042, .03]) + np.array([.545, 0, .12]), F, M['eye'])); return o


# ---------------------------------------------------------------- alga verde (Eremosphaera): parete, guaina, centinaia di cloroplasti
def alga(rng, M, R=.75):
    m, b = zl.material('alcore', '#1d4214', rough=.8); g = G(m); g.put(b.inputs['Base Color'], g.mix(g.noise(g.pos(), 4, 5), '#235416', '#457f2a')); g.out(b.outputs[0]); V, F = ico(6); o = [mesh('core', V * R * .80 * (1 + .03 * noise3(V * 5, 3))[:, None], F, m)]
    m, b = zl.material('alchl', '#3c7a26', rough=.42, coat=.25); g = G(m); r = g.rand(); c = g.mix(r, '#3a8424', '#74b43c'); c = g.mix(g.rng(g.noise(g.pos(), 40, 3), .45, .7), c, '#a4d860'); g.put(b.inputs['Base Color'], c); g.put(b.inputs['Normal'], g.bump(g.noise(g.obj(), 3.5, 4), .5, .2))
    g.put(b.inputs['Emission Color'], '#a8e858'); g.put(b.inputs['Emission Strength'], g.math('ADD', .015, g.math('MULTIPLY', g.math('POWER', g.facing(), 2.), .22))); g.out(b.outputs[0]); pts, nr = [], []; n = 1500; i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i; u = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); u = u[u[:, 2] > -.25]
    u += rng.normal(0, .028, u.shape); u /= np.linalg.norm(u, axis=1, keepdims=True); p = u * R * rng.uniform(.80, .90, (len(u), 1)); v, f = ico(3); sz = rng.uniform(.022, .040, len(p))
    for k in range(5): s = slice(k, None, 5); w = v * np.array([1, rng.uniform(.6, .9), .55]) * (1 + .2 * noise3(v * 1.6 + 7 * k, 4))[:, None]; o.append(scatter(mesh('ac', w, f, m), p[s], sz[s], u[s] + rng.normal(0, .35, u[s].shape), rng))
    q = rng.normal(size=(60, 3)); q[:, 2] = np.abs(q[:, 2]); q /= np.linalg.norm(q, axis=1, keepdims=True); o.append(scatter(mesh('py', v, f, M['pyr']), q * R * .905, rng.uniform(.010, .02, 60), None, rng))
    v, f = ico(6); o += [mesh('wall', v * R, f, M['gwall']), mesh('wall2', v * R * .965, f, M['gwall']), mesh('sheath', v * R * 1.17 * (1 + .012 * noise3(v * 3, 8))[:, None], f, M['sheath'])]; hair = []
    for k in range(260): d = rng.normal(size=3); d[2] *= .5; d /= np.linalg.norm(d); t = np.linspace(0, 1, 8); s = np.cross(d, rng.normal(size=3)); hair.append(tube(np.outer(R * (1 + t * rng.uniform(.10, .17)), d) + np.outer(t * t * .02, s), .0022, 4))
    o.append(mesh('cil', *join(hair), M['gfaint'])); return o


def build():
    s = zl.reset(13); rng = np.random.default_rng(13); c = s.cycles; c.max_bounces = 2; c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 1; c.transparent_max_bounces = 48; s.view_settings.exposure = .25; s.view_settings.look = 'AgX - Medium High Contrast'
    zl.world_color('#0b4a48', .35); cam = zl.camera(D); d = cam.data; d.dof.use_dof = True; d.dof.focus_distance = D - .1; f = d.dof.driver_add('aperture_fstop').driver; v = f.variables.new(); v.name = 'l'; v.targets[0].id_type = 'CAMERA'; v.targets[0].id = d; v.targets[0].data_path = 'lens'; f.expression = 'l/1000/(2*.30)'
    m, _ = zl.material('bg'); g = G(m); r = g.vec('LENGTH', g.vec('SUBTRACT', g.pos(), (-.8, .8, -9))); r = g.math('ADD', r, g.math('MULTIPLY', g.noise(g.pos(), .28, 3), 2.)); g.out(g.emit(g.mix(g.rng(r, .5, 8.), '#08434f', '#0b2f36'))); mesh('bg', [(-30, -30, -9), (30, -30, -9), (30, 30, -9), (-30, 30, -9)], [(0, 1, 2, 3)], m)
    M = dict(glass=glass('glass', edge=1.15, core=.008), glass2=glass('glass2', edge=.9, core=.10, p=1.5), line=line('line', '#b4e4ff', .72), line2=line('line2', '#e8c890', .28, .3), areo=line('areo', '#9fdcff', .50, .55, .6), line3=line('line3', '#d4f0ff', .60, .25, .85), line4=line('line4', '#ffdca0', .5, .1), hair=line('hair', '#dcf6ee', .60, .1, .8), faint=line('faint', '#a8dce8', .20, .1, .45), faint2=line('faint2', '#ffe8c0', .30, .1, .6), amberline=line('amberline', '#ffc870', .7, .1),
             gold=pigment('gold', '#6a4602', '#f2b01e', .80, .92), gold2=pigment('gold2', '#7a4804', '#f5aa24', .80, .9), amber=pigment('amber', '#5a4a04', '#d8a81c', .7, .92), amber2=pigment('amber2', '#8a2a02', '#ff9a24', .95, .97, 7), oil=pigment('oil', '#ffb84a', '#fff0b8', .55, .7, 3), egg=pigment('egg', '#2a7a80', '#a8f0e0', .75, .92, 5, .6), gut=pigment('gut', '#5a6a10', '#d0a028', .55, .8, 7), eye=pigment('eye', '#c01010', '#ff4a28', 1.1, 1., 8),
             chitin=glass('chitin', '#cfe6dc', .040, .85, 2.0, .975, .8, .12, 7.), chitin2=glass('chitin2', '#d8ece0', .11, .75, 1.6, .97, .6, .1, 12.), pyr=pigment('pyr', '#a8d060', '#eaffb0', .5, .8), gwall=glass('gwall', '#9cec58', .004, .62, 4.6, .99, .5, .0, 9., 700.), sheath=glass('sheath', '#6ad070', .002, .20, 2.6, 1., .0, .0, 3.), gfaint=line('gfaint', '#c8ff98', .5, .0, .7))
    m, _ = zl.material('theca'); g = G(m); o = g.obj(); e = g.rng(g.vor(o, 5.5, 'DISTANCE_TO_EDGE'), .05, .0); e2 = g.rng(g.vor(o, 30, 'DISTANCE_TO_EDGE'), .12, .0); k = g.math('ADD', .05, g.math('MULTIPLY', g.math('POWER', g.facing(), 1.8), .8)); k = g.math('ADD', k, g.math('ADD', g.math('MULTIPLY', e, .22), g.math('MULTIPLY', e2, .10))); k = g.math('ADD', g.math('MULTIPLY', k, lit(g)), g.math('MULTIPLY', spec(g, 60.), .5)); g.out(g.adds(g.clear('#f0ead8'), g.emit('#f2c67c', k))); M['theca'] = m
    A = math.radians
    group(coscinodiscus(rng, M, .97), P(238, 292, -.2), (.16, .20, .3)); group(arachnoidiscus(rng, M), P(764, 640, -.1), (-.20, .16, 1.), 1.08); group(actinoptychus(rng, M), P(372, 800, -.1), (.18, -.12, .2), .85)
    group(copepod(rng, M), P(524, 204, .1), (0, .05, A(20)), 1.10); group(radiolarian(rng, M), P(806, 412, 0), (.3, .5, .2), 1.05); group(ceratium(rng, M), P(188, 512, 0), (.15, .1, A(20)), .95)
    group(pennate(rng, M, .98, .20), P(728, 236, .1), (.25, .05, A(-38)), .92); group(pennate(rng, M, 1.0, .155, 'gyro', .13), P(222, 690, .0), (.2, -.08, A(44)), .9); group(pennate(rng, M, .60, .135, 'pinnularia', 0, .034), P(655, 812, .0), (.3, .05, A(66)))
    group(chaetoceros(rng, M), P(545, 728, .1), (.15, .1, A(10)), .86); group(asterionella(rng, M), P(352, 650, -.2), (.3, -.2, .3), .8); group(asterionella(rng, M, 8, .4), P(690, 338, -1.6), (.5, .3, .1), .8); group(pennate(rng, M, .45, .075), P(345, 395, -2.2), (.1, .3, A(-50)))
    for x, y, z, k, a, sc in ((400, 415, -5.2, 'c', 0, 1.1), (610, 540, -4.4, 'p', 70, 1.2), (330, 560, -3.6, 'p', -20, 1.1), (640, 330, -5.6, 'c', 1, .9), (120, 370, -4.6, 'h', 60, .9), (850, 540, -4.8, 'p', 15, 1.), (470, 860, -5., 'c', 2, .8), (430, 110, -4.4, 'p', -8, 1.), (690, 705, -5.6, 'h', -50, .8)):      # sfondo sfocato
        group({'c': lambda: actinoptychus(rng, M), 'p': lambda: pennate(rng, M, .9, .14), 'h': lambda: chaetoceros(rng, M, 6)}[k](), P(500 + (x - 500) * (D - z) / D, 500 + (y - 500) * (D - z) / D, z), (rng.uniform(-.5, .5), rng.uniform(-.5, .5), A(a)), sc)
    group(alga(rng, M), C0)
    for x, y, z, r in ((622, 432, -.8, .13), (400, 345, -1.4, .10), (642, 640, -.6, .15), (455, 872, -2, .12), (120, 545, -2.5, .13)):       # piccole cellule rotonde
        v, f = ico(5); q = rng.normal(size=(14, 3)); q *= (r * .55 / np.linalg.norm(q, axis=1, keepdims=True)) * rng.uniform(.4, 1, (14, 1)); group([mesh('sph', v * r, f, M['glass'])] + blobs(rng, q, r * .24, pigment('grn', '#3a7a1c', '#a8d848', .5), .8, n=3), P(x, y, z))
    # neve marina: puntini e filamenti, quasi tutti fuori fuoco
    n = 1500; z = np.concatenate([rng.uniform(-7, 1.2, n - 26), rng.uniform(3., 6.5, 26)]); k = (D - z) / D; a, r = rng.uniform(0, 2 * math.pi, n), 5.4 * np.sqrt(rng.uniform(size=n)); q = np.c_[r * np.cos(a) * k, r * np.sin(a) * k, z]; q = q[(np.hypot(q[:, 0] / k - C0[0], q[:, 1] / k - C0[1]) > 1.05) | (z < -2)]
    v, f = ico(2); mp, _ = zl.material('snow'); g = G(mp); g.out(g.adds(g.clear(), g.emit(g.mix(g.rand(), '#4ab0b0', '#e8f0d0'), g.math('ADD', .02, g.math('MULTIPLY', g.math('POWER', g.rand(), 3.), .9))))); scatter(mesh('snow', v, f, mp), q, .005 + .017 * rng.uniform(size=len(q)) ** 3, None, rng); parts = []
    for i in range(26): z = rng.uniform(-5, -.5); a, r = rng.uniform(0, 6.28), 4.6 * math.sqrt(rng.uniform()); t = np.linspace(0, 1, 30); L = rng.uniform(.15, .5); w = np.cumsum(rng.normal(0, .25, 30)) + rng.uniform(0, 6.28); parts.append(tube(np.c_[r * math.cos(a) + np.cumsum(np.cos(w)) * L / 30, r * math.sin(a) + np.cumsum(np.sin(w)) * L / 30, z + 0 * t], .003, 4))
    mesh('fib', *join(parts), M['faint']); quiet(); zl.area((-6, 6.5, 7), tuple(C0), 3, 1000, (.95, 1, .9)); zl.area((5, -5, -3), tuple(C0), 4, 420, (.6, 1, .8))


def post(a, x, y, w): return zl.bloom(a, w, .20, .5, (2, 7, 26))


if __name__ == '__main__':
    zl.main(13, build, post=post, details=[(480, 520, 240)])
