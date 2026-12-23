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


def glass(name, col=SIL, core=.012, edge=.8, p=2.6, tint=.985, shine=.7, ir=.3, grain=0., sp=90., fade=False):
    """Involucro trasparente: quasi nero di fronte, brillante di taglio."""
    m, _ = zl.material(name); g = G(m); k = g.math('ADD', core, g.math('MULTIPLY', g.math('POWER', g.facing(), p), edge)); k = g.math('MULTIPLY', k, lit(g))
    if grain: k = g.math('MULTIPLY', k, g.rng(g.noise(g.obj(), grain, 5, .65), .3, .7, .45, 1.5))
    if shine: k = g.math('ADD', k, g.math('MULTIPLY', spec(g, sp), shine))
    if fade: k = g.math('MULTIPLY', k, g.attr('fade'))
    g.out(g.adds(g.clear((tint, tint, tint, 1)), g.emit(irid(g, col, ir), g.math('MULTIPLY', k, far(g))))); return m


def line(name, col=SIL, k=.5, ir=.4, a=.8, fade=False):
    """Dettagli sottili di silice (areole, coste, spine)."""
    m, _ = zl.material(name); g = G(m); e = g.emit(irid(g, col, ir), g.math('MULTIPLY', g.math('ADD', g.math('MULTIPLY', lit(g, .35, 1.2), k), g.math('MULTIPLY', g.facing(), k * .5)), far(g))); al = g.math('MULTIPLY', far(g), a); al = g.math('MULTIPLY', al, g.attr('fade')) if fade else al
    g.out(g.mixs(al, g.clear(), e)); return m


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
        if len(pts[s]): v = V * np.array([1, rng.uniform(.65, .95), flat]) * (1 + .17 * noise3(V * 1.35 + 11 * k, 5) + .035 * noise3(V * 4.5 + k, 6))[:, None]; out.append(scatter(mesh(name, v, F, mat), pts[s], size[s], np.c_[rng.normal(0, .25, (len(pts[s]), 2)), np.ones(len(pts[s]))], rng))
    return out


def limb(p, r, sides=10, root=.10, tip=.0, inner=0.):
    """Tubo con radice arrotondata (rientra nel corpo e sfuma, niente estremità tagliate) → (V, F, fade)."""
    p = np.asarray(p, float); n = len(p); u = np.linspace(0, 1, n); r = np.broadcast_to(r, n) * np.sqrt(np.clip(1 - (1 - np.clip((u + 1e-3) / root, 0, 1)) ** 2, 0, 1)) if root else np.broadcast_to(r, n)
    if tip: r = r * np.sqrt(np.clip(1 - (1 - np.clip((1.001 - u) / tip, 0, 1)) ** 2, 0, 1))
    v, f = tube(p, r + 1e-4, sides); return v, f, np.repeat(zl.smooth(.02, inner, u) if inner else np.ones(n), sides)


def joinf(parts): V, F = join([q[:2] for q in parts]); return V, F, {'fade': np.concatenate([q[2] for q in parts])}


def evaluated(o):
    """Mesh finale (dopo i modificatori) come array: vertici, triangoli, normali. L'oggetto originale sparisce."""
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh(); me.calc_loop_triangles(); n = len(me.vertices); V, N = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32); F = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.vertices.foreach_get('co', V); me.vertices.foreach_get('normal', N); me.loop_triangles.foreach_get('vertices', F); e.to_mesh_clear(); bpy.data.objects.remove(o); return V.reshape(-1, 3).astype(float), F.reshape(-1, 3), N.reshape(-1, 3).astype(float)


def spread(p, r, R, it=40, k=1.):
    """Allontana i corpi che si compenetrano, restando su un guscio ellissoidale di semiassi R."""
    from scipy.spatial import cKDTree
    d0 = np.linalg.norm(p / R, axis=1)
    for _ in range(it):
        a = cKDTree(p).query_pairs(2 * r.max() * k, output_type='ndarray'); d = p[a[:, 0]] - p[a[:, 1]]; l = np.linalg.norm(d, axis=1) + 1e-9; s = np.clip((r[a[:, 0]] + r[a[:, 1]]) * k - l, 0, None)[:, None] * d / l[:, None] * .4
        np.add.at(p, a[:, 0], s); np.add.at(p, a[:, 1], -s); p = p * (d0 / np.linalg.norm(p / R, axis=1))[:, None]
    return p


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
                L = rng.uniform(1.0, 1.7); t = np.linspace(0, 1, 140); lean = (i - (n - 1) / 2) * .20 + sx * .16; ca = lean + rng.normal(0, .06)
                p = np.c_[x0 + sx * (a + .02) + L * (ca * t + .55 * ca * t * t), bend(x0) + sy * (b * .93 + L * (t - .16 * t * t)), rng.normal(0, .22) * L * t * t + sy * tw * .2 * t]; p += np.outer(np.clip(1 - t * 14, 0, 1) ** 2, np.array([x0 + sx * (a - .006), bend(x0) + sy * b * .80, 0]) - p[0]); setae.append(limb(p, (.0085 * (1 - .75 * t) + .0012) * (1 + .5 * np.exp(-t * 26)), 6, .02)[:2])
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
    """Teca a placche; il cingolo è un solco vero, scavato tutt'intorno al corpo e un po' a spirale, con due creste e coste sottili."""
    r2 = np.random.default_rng(184); V, F = ico(5); body = [(V * np.array([.27, .24, .15]), F), (V * np.array([.22, .20, .12]) + np.array([0, .16, 0]), F), (V * np.array([.2, .16, .12]) + np.array([-.05, -.15, 0]), F)]; t = np.linspace(0, 1, 90)
    horns = [*bead(np.c_[.03 * np.sin(t * 3), .10 + 1.12 * t, 0 * t], (.17 * (1 - t) ** 2.4 + .026 - .008 * t)), *bead(np.c_[.14 + .40 * np.sin(t * 1.75), -.16 - .30 * np.sin(np.clip(t * 2.6, 0, 1.57)) * (1 - t * .3) + .98 * t ** 2.0, .02 * t], (.10 * (1 - t) ** 1.5 + .022 - .006 * t)), *bead(np.c_[-.12 - .47 * np.sin(t * 1.75), -.18 - .36 * np.sin(np.clip(t * 2.6, 0, 1.57)) * (1 - t * .3) + 1.02 * t ** 2.1, -.02 * t], (.115 * (1 - t) ** 1.5 + .022 - .006 * t))]
    v, f, n = evaluated(remeshed(body + horns, None, .0075, 26)); x, y, z = v.T
    ring = lambda x, z: .050 - .44 * z + .10 * x + .024 * np.arctan2(x, z) / math.pi                          # quota del solco: piano inclinato + spirale
    d = y - ring(x, z); w = 1 - zl.smooth(.31, .37, np.abs(x)); q = np.abs(d); dep = -.017 * (1 - zl.smooth(.016, .034, q)) + .0055 * np.exp(-((q - .040) / .008) ** 2)
    sul = np.exp(-((x - .035 - .10 * (y + .1)) / .034) ** 2) * zl.smooth(.0, .06, z) * zl.smooth(-.36, -.26, y) * (1 - zl.smooth(-.05, .0, d)); v = v + n * (w * dep - .026 * sul + .0035 * noise3(v * 9, 3) + .0022 * noise3(v * 22, 5))[:, None]
    o = [mesh('teca', v, f, M['theca'], {'cg': np.where(w > .02, d, .5) + (1 - w) * .2, 'ca': np.arctan2(x, z), 'sul': sul})]
    a = np.linspace(-1.30, 1.22, 420); rx, rz = .262, .146; fx, fz = rx * np.sin(a), rz * np.cos(a); wv = a * 40 + 3 * np.sin(a * 3.1); vv, ff = tube(np.c_[fx, ring(fx, fz) + (.0065 + .003 * np.sin(a * 5)) * np.sin(wv), fz + .004 * np.cos(wv)], .0013, 5); o.append(mesh('tfl', vv, ff, M['flagf'], {'fade': np.repeat(np.cos(a / 1.3 * 1.5) ** .5, 5)}))   # flagello trasversale nel solco
    fl = np.linspace(0, 1, 160); vv, ff = tube(np.c_[.03 + .24 * fl + .03 * np.sin(fl * 22) * fl, -.13 - 1.02 * fl + .04 * np.cos(fl * 19) * fl, .125 - .03 * fl], .0030 * (1 - .65 * fl), 6); o.append(mesh('flag', vv, ff, M['flagl'], {'fade': np.repeat(zl.smooth(.0, .10, fl) * (1 - .6 * fl), 6)})); q = []
    while len(q) < 46:
        p = np.array([rng.uniform(-.26, .26), rng.uniform(-.25, .32), rng.uniform(-.06, .06)])
        if (p[0] / .27) ** 2 + ((p[1] - .02) / .30) ** 2 < 1: q.append(p)
    rng.uniform(size=46); q = []                                                              # cloroplasti: tanti dischetti dorati, più fitti verso la parete
    while len(q) < 420:
        p = r2.uniform(-1, 1, 3); l = np.linalg.norm(p)
        if .35 < l < 1 and r2.uniform() < l ** 2: q.append(p * np.array([.222, .275, .108]) + np.array([-.01, .03, 0]))
    for a_, b_, m_ in ((np.array([0, .32, 0]), np.array([.02, .78, 0]), 34), (np.array([.20, -.27, 0]), np.array([.40, -.235, 0]), 14), (np.array([-.22, -.33, 0]), np.array([-.42, -.30, 0]), 18)): u = r2.uniform(size=(m_, 1)) ** 1.6; q += list(a_ + (b_ - a_) * u + np.clip(r2.normal(0, .024, (m_, 3)), -.036, .036) * (1 - .75 * u) * np.array([1, 1, .6]))
    q = np.array(q); s_ = r2.uniform(.011, .022, len(q)); q = spread(q, s_, np.array([1., 1, 1]), 6, .8); nn = q * np.array([15., 9, 60]) + r2.normal(0, 1.2, q.shape); V, F = ico(3)
    for k in range(6): s = slice(k, None, 6); o.append(scatter(mesh('cp', V * np.array([1, r2.uniform(.6, .95), .42]) * (1 + .13 * noise3(V * 1.5 + 9 * k, 6))[:, None], F, M['disc']), q[s], s_[s], nn[s], r2))
    V, F = ico(5); o.append(mesh('nuc', V * np.array([.085, .062, .05]) * (1 + .05 * noise3(V * 2, 4))[:, None] + np.array([-.07, -.10, .02]), F, M['nuc'])); return o + blobs(r2, r2.normal(0, 1, (22, 3)) * np.array([.09, .11, .03]) + np.array([0, .03, .03]), r2.uniform(.008, .017, 22), M['oil'], 1., n=3)


# ---------------------------------------------------------------- copepode visto dal dorso
def copepod(rng, M):
    r2 = np.random.default_rng(204); o = []; s = np.linspace(0, 1, 220); prof = .30 * np.sin(math.pi * np.clip(s * .93 + .035, 0, 1) ** .72) ** .72 * (1 - .28 * s ** 3); seg = np.array([.40, .56, .70, .82, .92]); body = prof.copy(); half = lambda x: np.interp((.62 - np.asarray(x)) / 1.05, s, body)
    for q in seg: prof = prof * (1 - .10 * np.exp(-((s - q) / .010) ** 2)) + .012 * zl.smooth(q - .05, q - .008, s) * (s < q)
    prof = prof * np.sqrt(np.clip(1.0001 - (1 - np.clip(s / .05, 0, 1)) ** 2, 0, 1)) * np.sqrt(np.clip(1.0001 - (1 - np.clip((1 - s) / .035, 0, 1)) ** 2, 0, 1)) + .002; v, f = lathe(np.c_[prof, -s * 1.05], 72); v = np.c_[v[:, 2] + .62, v[:, 0], v[:, 1] * .72]; o.append(mesh('prosome', v, f, M['chitin']))
    p = [(0, .001)]; x = 0                                                                 # urosoma: anelli decrescenti
    for w, l in ((.115, .10), (.10, .13), (.085, .10), (.078, .09), (.074, .08)): p += [(x + .008, w * .82), (x + .02, w), (x + l * .8, w * .96), (x + l, w * .80)]; x += l
    p += [(x, .001)]; p = np.array(p); t = np.linspace(0, 1, 260) * (len(p) - 1); kr = np.hanning(17)[1:-1]; pr = np.stack([np.convolve(np.pad(np.interp(t, np.arange(len(p)), p[:, i]), 7, 'edge'), kr / kr.sum(), 'valid') for i in (1, 0)], 1); pr[[0, -1], 0] = .001; v, f = lathe(pr, 64); o.append(mesh('uro', np.c_[-.40 - v[:, 2], v[:, 0], v[:, 1] * .8], f[:, ::-1], M['chitin'])); xe = -.40 - x
    hair, limbs, mus = [], [], []; dome = lambda x, y, k=.86: .72 * np.sqrt(np.clip(half(x) ** 2 - np.asarray(y) ** 2, .0004, None)) * k
    for e in (-1, 1):
        limbs.append(limb(np.c_[np.linspace(xe + .02, xe - .17, 24), e * (.040 + .02 * np.linspace(0, 1, 24)), np.zeros(24)], np.linspace(.026, .017, 24), 12, .12, .08))
        for i, (an, L) in enumerate(((.02, .62), (.10, .50), (.24, .34), (-.10, .30), (.55, .16))):   # setole piumose
            u = np.linspace(0, 1, 40); base = np.array([xe - .165, e * .06, 0]); d = np.array([-math.cos(an), e * math.sin(an), 0]); c = base + np.outer(u * L, d) + np.outer(u ** 2 * .05 * e, [0, 1, 0]); hair.append(tube(c, .0060 * (1 - u) + .0012, 5))
            for j in range(4, 38): n = np.array([-d[1], d[0], 0]); l = .055 * (1 - u[j]) ** .5; hair += [tube(np.array([c[j], c[j] + d * l * .7 + q * n * l]), .0011, 3) for q in (-1, 1)]
        m = 720; u = np.linspace(0, 1, m); L = 1.30; A = 1.05 + 1.35 * u ** 1.2; dx, dy = np.cos(A), np.sin(A); c = np.stack([.50 + np.cumsum(dx) * L / m, e * (.13 + np.cumsum(dy) * L / m), .02 + .05 * np.sin(u * 3)], 1)      # antenne: 25 segmenti, radice dentro il capo
        b = np.cumsum(np.r_[0, .55 + .45 * np.sin(np.linspace(.2, 2.6, 25)) + r2.uniform(-.06, .06, 25)]); b = b / b[-1] * .90 + .10; k = np.clip(np.searchsorted(b, u, 'right') - 1, 0, 24); h = np.clip((u - b[k]) / (b[k + 1] - b[k]), 0, 1)
        on = zl.smooth(.085, .13, u); r = (.036 * (1 - u) ** 1.15 + .0062 + .010 * (1 - zl.smooth(0, .12, u))) * (1 - on * .10 * (1 - h) ** 1.5) * (1 - on * .17 * np.exp(-(np.minimum(h, 1 - h) * (b[k + 1] - b[k]) / .0022) ** 2)); limbs.append(limb(c, r, 14, .09, .004, .15))
        for j in range(3, 90, 4):
            for q in (1, -.6):
                i = min(m - 1, int((b[np.argmin(abs(b - j / 89))]) * (m - 1))); n = np.array([dy[i], -dx[i] * e, 0]) * q; d = np.array([dx[i], e * dy[i], 0]); l = rng.uniform(.08, .17) * (1 if q > 0 else .6) * r2.uniform(.55, 1.35); w = np.linspace(0, 1, 14)[:, None]; bw = r2.uniform(.45, 1.1); hair.append(tube(c[i] + n * r[i] * .8 + n * l * (w - .25 * w ** 2) + d * l * bw * w ** 2 + np.array([0, 0, rng.normal(0, .04)]) * w, .0024 * (1 - w[:, 0]) ** .8 + .0006, 4))
        for i in range(5):                                                                 # zampe natatorie, sotto il corpo
            x0 = .32 - .14 * i; w = np.linspace(0, 1, 40); c = np.c_[x0 - .26 * w, e * (.12 + .15 * np.sin(w * 1.8)), -.16 - .04 * w]; limbs.append(limb(c, (.028 * (1 - w) + .006) * (1 - .22 * np.exp(-((w * 3 % 1 - .5) / .06) ** 2)), 10, .22, .05, .55)); c = c[::3]; hair += [tube(np.array([c[k], c[k] + np.array([-.07, e * .015, 0]), c[k] + np.array([-.13 - .03 * rng.uniform(), e * .05, 0])]), np.array([.0018, .0014, .0005]), 4) for k in range(6, 14)]
        w = np.linspace(0, 1, 40); limbs.append(limb(np.c_[.575 + .13 * w + .012 * np.sin(w * 3), e * (.055 + .115 * w + .05 * w ** 2), .0 + .02 * w], .014 * (1 - w) ** .8 + .0035, 10, .2, .03, .35))   # antennule corte accanto al rostro
        V, F = ico(3); q = rng.normal(size=(400, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True); q = q * np.array([.26, .098, .085]) * rng.uniform(.5, 1, (400, 1)); keep = []
        for w in q:
            if all(np.linalg.norm(w - z) > .066 for z in keep): keep.append(w)
        q = np.array(keep); q = np.c_[q[:, 0], q[:, 1], q[:, 2]]; rot = .30 * e; q = np.c_[q[:, 0] * math.cos(rot) + q[:, 1] * math.sin(rot), -q[:, 0] * math.sin(rot) + q[:, 1] * math.cos(rot), q[:, 2]] + np.array([-.68, e * .235, 0]); o.append(scatter(mesh('egg', V, F, M['egg']), q, .040, None, rng))
        # muscoli: fasci curvi da un segmento all'altro, più il ventaglio che muove l'antenna; sfumano alle estremità
        B = np.r_[.43, .62 - 1.05 * seg[:5]]; t = np.linspace(0, 1, 26); fd = np.repeat(np.sin(np.pi * np.clip(t, .0, 1)) ** .8, 5)
        for i in range(5):
            for k in np.linspace(0, 6, 15):
                y0, y1 = (.20 + .052 * k + r2.normal(0, .012) for _ in (0, 1)); xx = B[i] + r2.normal(0, .012) + (B[i + 1] - B[i] - .02 + r2.normal(0, .012)) * t; yy = (y0 + (y1 - y0) * t + .025 * np.sin(np.pi * t) * (k - 3) / 3) * half(xx) * (1.06 if i % 2 else .96); vv, ff = tube(np.c_[xx, e * yy, dome(xx, yy)], .0011 + .0011 * r2.uniform(), 4); mus.append((vv, ff, np.repeat(fd[::5], 4) * r2.uniform(.3, 1)))
        for k in np.linspace(0, 8, 17): a = np.array([.505, e * .155, .035]) + r2.normal(0, .005, 3); z1 = np.array([.24 + .024 * k + r2.normal(0, .006), e * (.030 + .003 * k), 0]); z1[2] = dome(z1[0], z1[1], .80); xx = a + (z1 - a) * t[:, None] + np.outer(np.sin(np.pi * t), [.018 - .003 * k, e * .012, .030]) + e * 0; vv, ff = tube(xx, .0021 * (1 - .4 * t), 5); mus.append((vv, ff, np.repeat(zl.smooth(0, .42, t) * (1 - t) ** .7, 5) * r2.uniform(.6, 1)))
    V, F = ico(6); gut = V * np.array([.40, .075, .06]); gut[:, 1:] *= (1 + .5 * np.exp(-((V[:, 0] - .5) / .3) ** 2) + .06 * np.sin(V[:, 0] * 21 + 1.5 * noise3(V * 2, 5)))[:, None]; gw = gut * np.array([1.05, 1.22, 1.22]) + np.array([.02, 0, 0]); gut += np.array([.02, 0, 0]) + .007 * np.stack([noise3(V * 3, i) for i in (1, 2, 3)], 1)
    v, f, at = joinf(limbs); o += [mesh('hair', *join(hair), M['hair']), mesh('limb', v, f, M['chitin2'], at), mesh('gut', gut, F, M['gut']), mesh('gutw', gw, F, M['thin'])]; v, f, at = joinf(mus); o.append(mesh('mus', v, f, M['muscle'], at))
    for e in (-1, 1): o.append(mesh('oil', V * np.array([.24, .05, .04]) * (1 + .1 * noise3(V * 2, 9 + e))[:, None] + np.array([.0, e * .135, .03]) + np.c_[0 * V[:, 0], -.030 * e * V[:, 0] ** 2, 0 * V[:, 0]], F, M['lipid']))
    # occhio naupliare: tre coppe di pigmento rosso scuro, ognuna con la sua piccola lente
    V, F = ico(4); lob = [(V * np.array(q) * (1 + .10 * noise3(V * 1.9 + 5 * i, 7))[:, None] + np.array(c), F) for i, (c, q) in enumerate((((.549, -.013, .118), (.022, .021, .02)), ((.546, .016, .118), (.024, .020, .02)), ((.533, .003, .114), (.018, .024, .018))))]
    v, f, n = evaluated(remeshed(lob, None, .0028, 8, 'eye')); v = (v - [.545, 0, .118]) * [1.18, 1.18, 1] + [.545, 0, .118]; o.append(mesh('eye', v + n * (.0022 * noise3(v * 120, 2) + .0012 * noise3(v * 260, 3))[:, None], f, M['eye'])); V, F = ico(4); o.append(mesh('lens', *join([(V * r * np.array([1, 1, .7]) + np.array(c), F) for c, r in (((.558, -.017, .1335), .0100), ((.555, .021, .1335), .0092))]), M['lens'])); o.append(mesh('glint', *join([(V * np.array([.0034, .0017, .0006]) @ np.array([[.8, .6, 0], [-.6, .8, 0], [0, 0, 1]]) + np.array(c), F) for c in ((.5555, -.0135, .1415), (.5525, .0240, .1408))]), M['glint'])); return o


# ---------------------------------------------------------------- alga verde (Eremosphaera): parete, guaina, centinaia di cloroplasti
def alga(rng, M, R=.75, zf=.66):
    """Un po' schiacciata come sotto il vetrino (semiasse z = R·zf): così tutta la faccia visibile resta a fuoco."""
    S = np.array([1, 1, zf]); up = lambda u: u / S; m, b = zl.material('alcore', '#1d4214', rough=.8); g = G(m); g.put(b.inputs['Base Color'], g.mix(g.rng(g.noise(g.pos(), 9, 6, .65), .35, .65), '#0f2e0c', '#2f6a1e')); g.put(b.inputs['Normal'], g.bump(g.noise(g.pos(), 16, 5), .6, .02)); g.put(b.inputs['Emission Color'], '#2f6a1e'); g.put(b.inputs['Emission Strength'], .02); g.out(b.outputs[0])
    V, F = ico(6); o = [mesh('core', V * S * R * .80 * (1 + .03 * noise3(V * 5, 3) + .012 * noise3(V * 17, 4))[:, None], F, m)]
    # cloroplasti: lenti irregolari, traslucide ai bordi, con grana finissima e uno o due pirenoidi circondati d'amido
    m, b = zl.material('alchl', '#3c7a26', rough=.5); g = G(m); r = g.rand(); p = g.obj(); wn = g.noise(g.pos(), 3.2, 3); c = g.mix(r, '#24681a', '#5fa22e'); c = g.mix(g.rng(wn, .42, .66, 0, .5), c, '#86b03a'); c = g.mix(g.rng(g.math('FRACT', g.math('MULTIPLY', r, 7.31)), .72, 1., 0, .6), c, '#a4bc4a'); thin = g.attr('thin'); c = g.mix(g.math('MULTIPLY', thin, .55), c, '#9fd252')
    gr = g.rng(g.vor(p, 7.5), .16, .52); fine = g.noise(p, 11, 4, .7); c = g.mix(g.math('MULTIPLY', gr, .9), g.mix(.55, c, '#0f3a0c'), g.mix(.18, c, '#b2dc62')); c = g.mix(g.rng(fine, .54, .74, 0, .45), c, '#c6e87c'); c = g.mix(g.rng(fine, .46, .30, 0, .45), c, '#12380a')
    pd = g.attr('pyr'); pd = g.math('ADD', pd, g.math('MULTIPLY', g.math('SUBTRACT', g.noise(p, 3.4, 4, .7), .5), .34)); core = g.rng(pd, .22, .10); sh = g.math('MULTIPLY', g.math('MULTIPLY', g.rng(pd, .13, .24), g.rng(pd, .42, .25)), g.rng(g.noise(p, 2.1, 2), .36, .62)); c = g.mix(g.math('MULTIPLY', core, .40), c, '#6aa83a'); c = g.mix(g.math('MULTIPLY', sh, .42), c, '#cfe890'); q = g.vec('LENGTH', g.vec('MULTIPLY', g.vec('SUBTRACT', g.pos(), tuple(C0)), (1, 1, 0))); c = g.mix(g.rng(q, .30, .69, 0, .62), c, g.mix(1., c, '#4c7a48', 'MULTIPLY')); g.put(b.inputs['Base Color'], c); g.put(b.inputs['Specular IOR Level'], .28)      # verso il bordo gli strati si sommano: più scuro
    h = g.math('ADD', g.math('MULTIPLY', g.vor(p, 7.5), -.5), g.math('ADD', g.math('MULTIPLY', fine, .6), g.math('MULTIPLY', sh, .35))); g.put(b.inputs['Normal'], g.bump(h, .55, .012)); g.put(b.inputs['Emission Color'], g.mix(.5, c, '#a8e858'))
    g.put(b.inputs['Emission Strength'], g.math('ADD', .035, g.math('ADD', g.math('MULTIPLY', thin, .10), g.math('MULTIPLY', g.math('POWER', g.facing(), 2.5), .13)))); g.out(b.outputs[0])
    def shell(n, lo, hi, s0, s1, ln):                                                         # punti quasi uniformi sulla faccia visibile
        i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i; u = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); u = u[u[:, 2] > -.28]; u += rng.normal(0, .03, u.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
        return u * S * R * rng.uniform(lo, hi, (len(u), 1)), np.clip(rng.lognormal(math.log((s0 * s1) ** .5), ln, len(u)), s0, s1)
    v, f = ico(4); protos = []
    for k in range(16):
        a = rng.uniform(0, 6.28, 4); e = rng.uniform(.62, 1.); th = np.arctan2(v[:, 1], v[:, 0]); rad = np.hypot(v[:, 0], v[:, 1]); out = 1 + .10 * np.cos(2 * th + a[0]) + .08 * np.cos(3 * th + a[1]) + .05 * np.cos(5 * th + a[2]) - (.20 * np.exp(-((np.angle(np.exp(1j * (th - a[3])))) / .45) ** 2) if k % 4 == 0 else 0)
        w = np.c_[v[:, 0] * out, v[:, 1] * out * e, v[:, 2] * rng.uniform(.34, .52)]; w[:, 2] += rng.uniform(-.16, .10) * rad ** 2 + .05 * noise3(w * np.array([2.2, 2.2, 0]) + k * 7, 5) * rad; w *= (1 + .10 * noise3(v * 1.4 + 7 * k, 4) + .028 * noise3(v * 5 + k, 6))[:, None]
        pc = [rng.uniform(-.34, .34, 2) * np.array([1, e]) for _ in range((1, 1, 2, 0)[k % 4])] or [np.array([9., 9.])]; protos.append(mesh('ac', w, f, m, {'thin': zl.smooth(.55, 1., rad), 'pyr': np.min([np.hypot(w[:, 0] - q[0], w[:, 1] - q[1]) for q in pc], 0) * rng.uniform(.85, 1.3)}))
    for n, lo, hi, s0, s1, ln, tilt, k0 in ((2350, .845, .90, .017, .044, .30, .20, 0), (1300, .79, .82, .018, .036, .25, .40, 8)):
        p, sz = shell(n, lo, hi, s0, s1, ln); p = spread(p, sz, S * R, 60, .86); nn = up(p / (S * R)); nn /= np.linalg.norm(nn, axis=1, keepdims=True); nn += rng.normal(0, tilt, p.shape)
        for k in range(8): s = slice(k, None, 8); q = protos[k + k0]; o.append(scatter(q, p[s], sz[s], nn[s], rng))
    q = rng.normal(size=(1100, 3)); q[:, 2] = np.abs(q[:, 2]) - .1; q /= np.linalg.norm(q, axis=1, keepdims=True); v, f = ico(3); o.append(scatter(mesh('py', v, f, M['pyr']), (q * S * R * rng.uniform(.83, .935, (1100, 1))), np.clip(rng.lognormal(math.log(.0036), .40, 1100), .0018, .0095), None, rng))   # goccioline e granuli rifrangenti
    v, f = ico(6); o += [mesh('wall', v * S * R, f, M['gwall']), mesh('wall2', v * S * R * .965, f, M['gwall']), mesh('sheath', v * S * R * 1.17 * (1 + .012 * noise3(v * 3, 8) + .004 * noise3(v * 11, 9))[:, None], f, M['sheath'])]; hair = []
    for k in range(1500):                                                                     # mucillagine: fibrille radiali sottilissime
        d = rng.normal(size=3); d[2] *= .22; d /= np.linalg.norm(d); t = np.linspace(0, 1, 9); s = np.cross(d, rng.normal(size=3)); L = rng.uniform(.05, .165); vv, ff = tube((np.outer(R * (1.004 + t * L), d) + np.outer(t * t * L * .25 + .006 * np.sin(t * 5 + k), s)) * S, .0008 + .0006 * rng.uniform(), 4); hair.append((vv, ff, np.repeat((1 - t) ** .7, 4) * rng.uniform(.25, 1) ** 1.5))
    vv, ff, at = joinf(hair); o.append(mesh('cil', vv, ff, M['gfaint'], at)); return o


def build():
    s = zl.reset(13); rng = np.random.default_rng(13); c = s.cycles; c.max_bounces = 2; c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 1; c.transparent_max_bounces = 48; s.view_settings.exposure = .25; s.view_settings.look = 'AgX - Medium High Contrast'
    zl.world_color('#0b4a48', .35); cam = zl.camera(D); d = cam.data; d.dof.use_dof = True;  
    for a, e in (('aperture_fstop', 'l/1000/(2*(.26 if l < 150 else .11))'), ('focus_distance', '19.92 if l < 150 else 19.79')):      # primo piano: diaframma più chiuso, fuoco sulla faccia dell'alga
        f = d.dof.driver_add(a).driver; v = f.variables.new(); v.name = 'l'; v.targets[0].id_type = 'CAMERA'; v.targets[0].id = d; v.targets[0].data_path = 'lens'; f.expression = e
    m, _ = zl.material('bg'); g = G(m); r = g.vec('LENGTH', g.vec('SUBTRACT', g.pos(), (-.8, .8, -9))); r = g.math('ADD', r, g.math('MULTIPLY', g.noise(g.pos(), .28, 3), 2.)); g.out(g.emit(g.mix(g.rng(r, .5, 8.), '#08434f', '#0b2f36'))); mesh('bg', [(-30, -30, -9), (30, -30, -9), (30, 30, -9), (-30, 30, -9)], [(0, 1, 2, 3)], m)
    M = dict(glass=glass('glass', edge=1.15, core=.008), glass2=glass('glass2', edge=.9, core=.10, p=1.5), line=line('line', '#b4e4ff', .72), line2=line('line2', '#e8c890', .28, .3), areo=line('areo', '#9fdcff', .50, .55, .6), line3=line('line3', '#d4f0ff', .60, .25, .85), hair=line('hair', '#dcf6ee', .60, .1, .8), faint=line('faint', '#a8dce8', .20, .1, .45), amberline=line('amberline', '#ffc870', .7, .1),
             gold=pigment('gold', '#7a4c04', '#f2b01e', .80, .90, 30., 1.1), gold2=pigment('gold2', '#7a4804', '#f5aa24', .80, .9), amber=pigment('amber', '#5a4a04', '#d8a81c', .7, .92), amber2=pigment('amber2', '#8a2a02', '#ff9a24', .95, .97, 7), oil=pigment('oil', '#ffb84a', '#fff0b8', .55, .7, 3), egg=pigment('egg', '#2a7a80', '#a8f0e0', .75, .92, 5, .6), gut=pigment('gut', '#5a6a10', '#d0a028', .55, .8, 7),
             chitin=glass('chitin', '#cfe6dc', .040, .85, 2.0, .975, .20, .12, 7.), chitin2=glass('chitin2', '#d8ece0', .11, .75, 1.6, .97, .6, .1, 12., 90., True), gwall=glass('gwall', '#9cec58', .004, .62, 4.6, .99, .0, .0, 9.), sheath=glass('sheath', '#6ad070', .002, .20, 2.6, 1., .0, .0, 3.), gfaint=line('gfaint', '#c8ff98', .42, .0, .8, True),
             muscle=line('muscle', '#cfe4dc', .34, .1, .75, True), flagf=line('flagf', '#ffe2b0', .30, .0, .42, True), flagl=line('flagl', '#ffe8c0', .42, .1, .9, True), disc=pigment('disc', '#7a4402', '#eaa628', .72, .74, 22., 1.1), nuc=glass('nuc', '#ffe2a8', .05, .10, 1.6, .97, .0, .0, 14.), lipid=glass('lipid', '#ffb266', .10, .95, 1.5, .96, .9, .05, 2.5, 40.), lens=glass('lens', '#ff9a78', .03, .42, 2.2, .97, .0, .0), thin=glass('thin', '#d8e0b0', .006, .34, 3.4, .985, .0, .0))
    m, _ = zl.material('theca'); g = G(m); o = g.vec('MULTIPLY', g.obj(), (1, .62, 1)); e = g.rng(g.vor(o, 5.5, 'DISTANCE_TO_EDGE'), .035, .0); e2 = g.rng(g.vor(o, 38, 'DISTANCE_TO_EDGE'), .14, .0); por = g.rng(g.vor(o, 38), .16, .06); q = g.math('ABSOLUTE', g.attr('cg'))      # placche, reticolo, pori
    ins = g.rng(q, .036, .026); nb = g.noise(g.obj(), 15, 3, .6); lip = g.math('MULTIPLY', g.rng(g.math('ABSOLUTE', g.math('SUBTRACT', q, g.math('ADD', .036, g.math('MULTIPLY', nb, .008)))), .0070, .0005), g.rng(nb, .34, .62, .45, 1.15)); rib = g.math('MULTIPLY', g.rng(g.math('SINE', g.math('ADD', g.math('MULTIPLY', g.attr('ca'), 62.), g.math('MULTIPLY', nb, 7.))), .1, 1.), g.rng(q, .046, .036)); no = g.math('SUBTRACT', 1., ins)
    k = g.math('ADD', .020, g.math('MULTIPLY', g.math('POWER', g.facing(), 2.3), .95)); k = g.math('ADD', k, g.math('MULTIPLY', no, g.math('ADD', g.math('ADD', g.math('MULTIPLY', e, .16), g.math('MULTIPLY', por, .10)), g.math('MULTIPLY', e2, .075)))); k = g.math('ADD', k, g.math('ADD', g.math('MULTIPLY', lip, .44), g.math('MULTIPLY', rib, .17)))
    k = g.math('MULTIPLY', k, g.rng(g.noise(g.obj(), 6, 4), .3, .7, .7, 1.25)); g.out(g.adds(g.clear('#f0ead8'), g.emit('#f2c67c', g.math('ADD', g.math('MULTIPLY', k, lit(g)), g.math('MULTIPLY', spec(g, 60.), .35))))); M['theca'] = m
    m, _ = zl.material('eye'); g = G(m); fa = g.facing(); c = g.mix(g.rng(fa, .02, .80), '#3c0305', '#d42a12'); c = g.mix(g.rng(g.noise(g.obj(), 130, 4, .7), .45, .75, 0, .30), c, '#f0502c'); g.out(g.mixs(g.rng(fa, .98, .50), g.clear(), g.emit(c, g.math('MULTIPLY', lit(g, .6, 1.15), 1.15)))); M['eye'] = m; m, _ = zl.material('glint'); g = G(m); g.out(g.emit('#fff0e4', .7)); M['glint'] = m
    m, _ = zl.material('pyr'); g = G(m); fa = g.facing(); k = g.math('ADD', g.math('MULTIPLY', g.rng(fa, .46, .0), .50), g.math('ADD', .055, g.math('MULTIPLY', g.rng(fa, .70, .98), .14))); g.out(g.mixs(g.math('ADD', .35, g.math('MULTIPLY', g.rng(fa, .5, .1), .5)), g.clear('#c4dca8'), g.emit('#d8f0a0', g.math('MULTIPLY', k, g.rng(g.rand(), 0, 1, .5, 1.2))))); M['pyr'] = m      # goccioline: centro lucente, bordo scuro
    A = math.radians
    group(coscinodiscus(rng, M, .97), P(238, 292, -.2), (.16, .20, .3)); group(arachnoidiscus(rng, M), P(764, 640, -.1), (-.20, .16, 1.), 1.08); group(actinoptychus(rng, M), P(372, 800, -.1), (.18, -.12, .2), .85)
    group(copepod(rng, M), P(524, 204, .1), (0, .05, A(20)), 1.10); group(radiolarian(rng, M), P(806, 412, 0), (.3, .5, .2), 1.05); group(ceratium(rng, M), P(188, 512, 0), (.15, .1, A(20)), .95)
    group(pennate(rng, M, .98, .20), P(728, 236, .1), (.25, .05, A(-38)), .92); group(pennate(rng, M, 1.0, .155, 'gyro', .13), P(222, 690, .0), (.2, -.08, A(44)), .9); group(pennate(rng, M, .60, .135, 'pinnularia', 0, .034), P(655, 812, .0), (.3, .05, A(66)))
    group(chaetoceros(rng, M), P(545, 728, .1), (.15, .1, A(10)), .86); group(asterionella(rng, M), P(352, 650, -.2), (.3, -.2, .3), .8); group(asterionella(rng, M, 8, .4), P(690, 338, -1.6), (.5, .3, .1), .8); group(pennate(rng, M, .45, .075), P(345, 395, -2.2), (.1, .3, A(-50)))
    for x, y, z, k, a, sc in ((400, 415, -5.2, 'c', 0, 1.1), (610, 540, -4.4, 'p', 70, 1.2), (330, 560, -3.6, 'p', -20, 1.1), (640, 330, -5.6, 'c', 1, .9), (120, 370, -4.6, 'h', 60, .9), (850, 540, -4.8, 'p', 15, 1.), (470, 860, -5., 'c', 2, .8), (430, 110, -4.4, 'p', -8, 1.), (690, 705, -5.6, 'h', -50, .8)):      # sfondo sfocato
        group({'c': lambda: actinoptychus(rng, M), 'p': lambda: pennate(rng, M, .9, .14), 'h': lambda: chaetoceros(rng, M, 6)}[k](), P(500 + (x - 500) * (D - z) / D, 500 + (y - 500) * (D - z) / D, z), (rng.uniform(-.5, .5), rng.uniform(-.5, .5), A(a)), sc)
    z = -.12; k = (D - z) / D; group(alga(np.random.default_rng(1307), M), P(500 + (480 - 500) * k, 500 + (520 - 500) * k, z), sc=k)
    for x, y, z, r in ((622, 432, -.8, .13), (400, 345, -1.4, .10), (642, 640, -.6, .15), (455, 872, -2, .12), (120, 545, -2.5, .13)):       # piccole cellule rotonde
        v, f = ico(5); q = rng.normal(size=(14, 3)); q *= (r * .55 / np.linalg.norm(q, axis=1, keepdims=True)) * rng.uniform(.4, 1, (14, 1)); group([mesh('sph', v * r, f, M['glass'])] + blobs(rng, q, r * .24, pigment('grn', '#3a7a1c', '#a8d848', .5), .8, n=3), P(x, y, z))
    # neve marina: puntini e filamenti, quasi tutti fuori fuoco
    n = 1500; z = np.concatenate([rng.uniform(-7, 1.2, n - 26), rng.uniform(1.2, 2.0, 26)]); k = (D - z) / D; a, r = rng.uniform(0, 2 * math.pi, n), 5.4 * np.sqrt(rng.uniform(size=n)); q = np.c_[r * np.cos(a) * k, r * np.sin(a) * k, z]; q = q[(np.hypot(q[:, 0] / k - C0[0], q[:, 1] / k - C0[1]) > 1.05) | (z < -2)]
    v, f = ico(2); mp, _ = zl.material('snow'); g = G(mp); g.out(g.adds(g.clear(), g.emit(g.mix(g.rand(), '#4ab0b0', '#e8f0d0'), g.math('ADD', .02, g.math('MULTIPLY', g.math('POWER', g.rand(), 3.), .9))))); scatter(mesh('snow', v, f, mp), q, .005 + .017 * rng.uniform(size=len(q)) ** 3, None, rng); parts = []
    for i in range(26): z = rng.uniform(-5, -.5); a, r = rng.uniform(0, 6.28), 4.6 * math.sqrt(rng.uniform()); t = np.linspace(0, 1, 30); L = rng.uniform(.15, .5); w = np.cumsum(rng.normal(0, .25, 30)) + rng.uniform(0, 6.28); parts.append(tube(np.c_[r * math.cos(a) + np.cumsum(np.cos(w)) * L / 30, r * math.sin(a) + np.cumsum(np.sin(w)) * L / 30, z + 0 * t], .003, 4))
    mesh('fib', *join(parts), M['faint']); quiet(); zl.area((-6, 6.5, 7), tuple(C0), 3, 1000, (.95, 1, .9)); zl.area((5, -5, -3), tuple(C0), 4, 420, (.6, 1, .8))


def post(a, x, y, w): return zl.bloom(a, w, .20, .5, (2, 7, 26))


if __name__ == '__main__':
    zl.main(13, build, post=post, details=[(480, 520, 240)])
