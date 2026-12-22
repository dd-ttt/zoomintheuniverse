"""7 — Cellula vegetale: spaccato 3D in stile visualizzazione scientifica.
Contiene anche i piccoli strumenti (nodi, mesh da numpy, rumore, istanze) usati da w13 e w15."""
import bpy, math, os, functools
import numpy as np
import zl
from zl import P, lin


# ================================================================ strumenti
class G:
    """Mini-grammatica per scrivere materiali a nodi in poche righe."""
    def __init__(s, mat): s.m, s.nt, s.N, s.L = mat, mat.node_tree, mat.node_tree.nodes, mat.node_tree.links
    def put(s, inp, v):
        if v is None: return
        for l in list(inp.links): s.L.remove(l)
        if isinstance(v, bpy.types.NodeSocket): s.L.new(v, inp); return
        if isinstance(v, str): v = lin(v)
        d = inp.default_value
        if hasattr(d, '__len__') and not hasattr(v, '__len__'): v = [v] * len(d)
        inp.default_value = v
    def n(s, t, **k):
        n = s.N.new('ShaderNode' + t)
        for a, v in k.items(): setattr(n, a, v)
        return n
    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.n('Math', operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)): s.put(n.inputs[i], v)
        return n.outputs[0]
    def vec(s, op, a, b=None, scale=None):
        n = s.n('VectorMath', operation=op); s.put(n.inputs[0], a); s.put(n.inputs[1], b)
        if scale is not None: s.put(n.inputs['Scale'], scale)
        return n.outputs[1] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else n.outputs[0]
    def mix(s, f, a, b, mode='MIX'):
        n = s.n('Mix', data_type='RGBA', blend_type=mode); s.put(n.inputs[0], f); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]
    def rng(s, v, a, b, c=0., d=1., smooth=True):
        n = s.n('MapRange', interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR')
        for i, q in enumerate((v, a, b, c, d)): s.put(n.inputs[i], q)
        return n.outputs[0]
    def noise(s, v, scale, detail=4., rough=.55, dist=0., color=False):
        n = s.n('TexNoise'); s.put(n.inputs['Vector'], v)
        for k, q in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', dist)): s.put(n.inputs[k], q)
        return n.outputs['Color' if color else 'Factor']
    def vor(s, v, scale, feature='F1', out='Distance', rnd=1.):
        n = s.n('TexVoronoi', feature=feature); s.put(n.inputs['Vector'], v); s.put(n.inputs['Scale'], scale); s.put(n.inputs['Randomness'], rnd); return n.outputs[out]
    def pos(s): return s.n('NewGeometry').outputs['Position']
    def obj(s): return s.n('TexCoord').outputs['Object']
    def rand(s): return s.n('ObjectInfo').outputs['Random']
    def attr(s, name, out='Fac'): return s.n('Attribute', attribute_name=name).outputs[{'Fac': 2, 'Color': 0, 'Vector': 1}[out]]
    def facing(s, normal=None):
        n = s.n('LayerWeight'); n.inputs[0].default_value = .5; s.put(n.inputs[1], normal); return n.outputs['Facing']
    def sep(s, v): n = s.n('SeparateXYZ'); s.put(n.inputs[0], v); return n.outputs
    def bump(s, h, strength=.3, dist=.02, normal=None):
        n = s.n('Bump'); s.put(n.inputs['Height'], h); s.put(n.inputs['Strength'], strength); s.put(n.inputs['Distance'], dist); s.put(n.inputs['Normal'], normal); return n.outputs[0]
    def emit(s, c, k=1.): n = s.n('Emission'); s.put(n.inputs[0], c); s.put(n.inputs[1], k); return n.outputs[0]
    def clear(s, c='#ffffff'): n = s.n('BsdfTransparent'); s.put(n.inputs[0], c); return n.outputs[0]
    def mixs(s, f, a, b): n = s.n('MixShader'); s.put(n.inputs[0], f); s.L.new(a, n.inputs[1]); s.L.new(b, n.inputs[2]); return n.outputs[0]
    def adds(s, a, b): n = s.n('AddShader'); s.L.new(a, n.inputs[0]); s.L.new(b, n.inputs[1]); return n.outputs[0]
    def out(s, sh):
        o = next((n for n in s.N if n.type == 'OUTPUT_MATERIAL'), None) or s.n('OutputMaterial'); s.L.new(sh, o.inputs[0])


def quiet():
    """L'emissione serve solo all'occhio (foschia, bordi): non campionarla come luce. Molto più veloce e senza rumore."""
    for m in bpy.data.materials: m.cycles.emission_sampling = 'NONE'


def hdri(*a, **k):
    """zl.world_hdri con il percorso giusto dei dati di bpy (bpy.__file__ qui punta a scripts/modules)."""
    old = bpy.__file__; bpy.__file__ = os.path.join(os.path.dirname(bpy.utils.resource_path('LOCAL')), '__init__.py')
    try: zl.world_hdri(*a, **k)
    finally: bpy.__file__ = old


@functools.lru_cache(None)
def _grad(seed): g = np.random.default_rng(seed).normal(size=(4096, 3)); return g / np.linalg.norm(g, axis=1, keepdims=True)


def noise3(p, seed=0):
    """Rumore a gradiente 3D vettoriale (circa -1..1)."""
    p = np.asarray(p, np.float64); i = np.floor(p).astype(np.int64); f = p - i; u = f * f * f * (f * (f * 6 - 15) + 10); r = 0
    g = _grad(seed)
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); q = i + o
        h = (q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791); h = (h ^ h >> 13) * 1274126177 & 4095
        r = r + (g[h] * (f - o)).sum(1) * np.where(o, u, 1 - u).prod(1)
    return r * 1.6


def fbm(p, oct=4, seed=0, gain=.5): return sum(noise3(np.asarray(p) * 2 ** k, seed + k) * gain ** k for k in range(oct))


def mesh(name, V, F, mat=None, attrs=None, smooth=True, link=True):
    """Mesh da array numpy (facce tutte triangoli o tutte quadrilateri)."""
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int32); me = bpy.data.meshes.new(name); k = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32)); me.update(calc_edges=True)
    for a, v in (attrs or {}).items():
        v = np.asarray(v, np.float32)
        if v.ndim == 1: me.attributes.new(a, 'FLOAT', 'POINT').data.foreach_set('value', v)
        else: me.attributes.new(a, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', v.ravel())
    if smooth: me.shade_smooth()
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    if link: bpy.context.collection.objects.link(o)
    return o


def grid(nu, nv, wrap_u=False, wrap_v=False):
    """Facce di una griglia nu × nv (indice = u*nv + v)."""
    u = np.arange(nu if wrap_u else nu - 1); v = np.arange(nv if wrap_v else nv - 1); u, v = [q.ravel() for q in np.meshgrid(u, v, indexing='ij')]
    a, b = (u + 1) % nu, (v + 1) % nv; return np.stack([u * nv + v, a * nv + v, a * nv + b, u * nv + b], 1)


def ico(n, r=1.):
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=n, radius=r); me = bpy.data.meshes.new('t'); bm.to_mesh(me); bm.free()
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); F = np.empty(len(me.polygons) * 3, np.int32); me.loops.foreach_get('vertex_index', F)
    bpy.data.meshes.remove(me); return V.reshape(-1, 3).astype(np.float64), F.reshape(-1, 3)


def tube(pts, rad, sides=8, closed=False):
    """Tubo lungo una polilinea; rad scalare o per punto. → (V, F)"""
    p = np.asarray(pts, float); n = len(p); t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; up = np.array([.0, 0, 1.]); a = np.empty_like(p); q = np.cross(t[0], up)
    if np.linalg.norm(q) < .1: q = np.cross(t[0], [1., 0, 0])
    for i in range(n): q = q - t[i] * (q @ t[i]); q /= np.linalg.norm(q) + 1e-9; a[i] = q
    b = np.cross(t, a); w = np.arange(sides) * 2 * math.pi / sides; r = np.broadcast_to(rad, n)[:, None, None]
    V = p[:, None] + r * (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None])
    return V.reshape(-1, 3), grid(n, sides, closed, True)


def join(parts):
    """Unisce [(V, F), ...] in un'unica (V, F); se ci sono triangoli, spezza anche i quadrilateri."""
    V, F, k = [], [], 0; tri = any(f.shape[1] == 3 for _, f in parts)
    if tri: parts = [(v, np.concatenate([f[:, :3], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f) for v, f in parts]
    for v, f in parts: V.append(v); F.append(f + k); k += len(v)
    return np.concatenate(V), np.concatenate(F)


def inst(o, loc, rot=(0, 0, 0), scale=1., name=None):
    c = bpy.data.objects.new(name or o.name, o.data); bpy.context.collection.objects.link(c)
    c.location = loc; c.rotation_euler = rot; c.scale = (scale,) * 3 if not hasattr(scale, '__len__') else scale; return c


def scatter(proto, pts, size, normals=None, rng=None):
    """Migliaia di istanze di `proto` (raggio 1) su punti, con dimensione e orientazione: instancing sulle facce."""
    pts = np.asarray(pts, float); n = len(pts); rng = rng or np.random.default_rng(0); size = np.broadcast_to(size, n)
    z = rng.normal(size=(n, 3)) if normals is None else np.asarray(normals, float); z = z / np.linalg.norm(z, axis=1, keepdims=True)
    x = np.cross(z, rng.normal(size=(n, 3))); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(z, x); h = (size / 2)[:, None]
    V = np.stack([pts - h * x - h * y, pts + h * x - h * y, pts + h * x + h * y, pts - h * x + h * y], 1).reshape(-1, 3)
    o = mesh(proto.name + '_s', V, np.arange(4 * n).reshape(-1, 4), smooth=False); o.instance_type = 'FACES'; o.use_instance_faces_scale = True
    o.show_instancer_for_render = False; proto.parent = o; proto.location = (0, 0, 0); return o


# ================================================================ scena
D = 17.; TOP = .38; WALL = .14
NC = np.array([.6, .5, -.12]); NR = .85                  # nucleo
VC = np.array([-1.30, -1.26, -.22]); VR = 1.42           # vacuolo
CELLS = np.array([[0, .08]] + [[math.cos(math.radians(a)) * d, math.sin(math.radians(a)) * d + .08] for a, d in ((14, 7.1), (72, 6.9), (133, 7.2), (187, 7.0), (243, 7.1), (304, 7.3))])


def sdf(p):
    """Distanza (positiva dentro) dalla parete di ogni cellula, con angoli arrotondati. p: Nx2 → N×7"""
    q = np.c_[p, np.zeros(len(p))]
    p = p + .20 * np.stack([noise3(q * .45, 1), noise3(q * .45, 2)], 1) + .05 * np.stack([noise3(q * 1.4, 3), noise3(q * 1.4, 4)], 1)
    d2 = ((p[:, None] - CELLS[None]) ** 2).sum(2); out = []
    for i in range(len(CELLS)):
        s = [(d2[:, j] - d2[:, i]) / (2 * np.linalg.norm(CELLS[j] - CELLS[i])) for j in range(len(CELLS)) if j != i]
        out.append(-.24 * np.log(np.exp(-np.stack(s, 1) / .24).sum(1)))
    return np.stack(out, 1)


def screen(g):
    p = g.sep(g.pos()); k = g.math('DIVIDE', D, g.math('SUBTRACT', D, p[2])); c = g.n('CombineXYZ')
    g.put(c.inputs[0], g.math('MULTIPLY', p[0], k)); g.put(c.inputs[1], g.math('MULTIPLY', p[1], k)); return c.outputs[0], p[2]


def haze(g, sh, deep=.38):
    """Foschia: citoplasma luminoso in profondità, verde scuro verso le cellule vicine."""
    v, z = screen(g); r = g.vec('LENGTH', g.vec('SUBTRACT', v, (0, .1, 0)))
    s1 = g.mixs(g.rng(z, .1, -1.5, 0, deep), sh, g.emit(g.mix(g.rng(r, 1., 3.4), '#9cc85c', '#5a9238'), .8))
    f = g.math('ADD', g.rng(r, 3.3, 3.75, 0, .42), g.rng(r, 3.6, 4.9, 0, .5)); g.out(g.mixs(f, s1, g.emit(g.mix(g.noise(v, .8, 2), '#2e4c27', '#446a38'), 1.)))


def jelly(name, a, b_, scale=6., rough=.35, rim='#ffffff', rimk=.3, coat=.3, bump=.25, bscale=30., glow=0., sss=0.):
    """Materiale organico umido: due tinte mescolate dal rumore, bordo luminoso, velo lucido."""
    m, b = zl.material(name, a, rough=rough, coat=coat, sss=sss, sss_radius=(.8, 1, .4), sss_scale=.12); g = G(m); o = g.obj(); n = g.noise(o, scale, 3, .6)
    b.subsurface_method = 'BURLEY'; b.inputs['Coat Roughness'].default_value = .18
    g.put(b.inputs['Base Color'], g.mix(g.rng(g.math('ADD', n, g.math('MULTIPLY', g.math('SUBTRACT', g.rand(), .5), .3)), .3, .7), a, b_))
    if bump: g.put(b.inputs['Normal'], g.bump(g.noise(o, bscale, 2, .6), bump, .02))
    g.put(b.inputs['Emission Color'], rim); g.put(b.inputs['Emission Strength'], g.math('ADD', glow, g.math('MULTIPLY', g.math('POWER', g.facing(), 2.6), rimk)))
    return m, b, g


def film(m, b, g, lo=.08, hi=.9, p=1.6):
    """Rende il materiale una membrana: trasparente di fronte, densa ai bordi, poca ombra."""
    a = g.math('ADD', lo, g.math('MULTIPLY', g.math('POWER', g.facing(), p), hi - lo)); a = g.math('MULTIPLY', a, g.rng(g.n('LightPath').outputs['Is Shadow Ray'], 0, 1, 1, .35))
    gl = g.n('BsdfPrincipled'); gl.inputs['Base Color'].default_value = (0, 0, 0, 1); gl.inputs['Roughness'].default_value = .12; gl.inputs['Specular IOR Level'].default_value = .6
    return g.mixs(a, g.adds(g.clear(), gl.outputs[0]), b.outputs[0])


def lathe(rz, seg):
    rz = np.asarray(rz, float); a = np.arange(seg) * 2 * math.pi / seg
    V = np.stack([rz[:, :1] * np.cos(a), rz[:, :1] * np.sin(a), np.repeat(rz[:, 1:], seg, 1)], -1).reshape(-1, 3); return V, grid(len(rz), seg, False, True)


def tissue(rng):
    """Pareti e citoplasma di tutto il tessuto: un solo rilievo calcolato con la distanza dalle pareti."""
    n = 760; ax = np.linspace(-5.7, 5.7, n); X, Y = np.meshgrid(ax, ax, indexing='ij'); p = np.c_[X.ravel(), Y.ravel()]; S = sdf(p); e = S.max(1); who = S.argmax(1); q = np.c_[p, np.zeros(len(p))]
    t = np.clip(e - WALL, 0, None); z = TOP - 1.62 * (1 - np.exp(-(t / .17) ** 1.25)) - .1 * zl.smooth(.3, 2., t)
    z += .035 * (1 - ((e - WALL * .5) / (WALL * .75)) ** 2).clip(0, 1) - .05 * np.exp(-(e / .018) ** 2)          # bordo bombato, lamella mediana
    z += .10 * np.exp(-((e - WALL - .055) / .02) ** 2)                                                           # membrana plasmatica
    z -= 1.3 * zl.smooth(.10, .30, -e)                                                                            # spazi intercellulari
    fl = zl.smooth(.15, .6, t); z += fl * (.10 * fbm(q * 1.3, 2, 30) + .05 * fbm(q * 4.2, 3, 40)) + .012 * (1 - fl) * fbm(q * 9, 2, 50)
    m, b = zl.material('tissue', rough=.4, coat=.25); b.inputs['Coat Roughness'].default_value = .3; g = G(m); P3 = g.pos(); E = g.attr('e'); M = g.attr('main')
    fib = g.noise(g.vec('ADD', P3, None), 7, 5, .6); lay = g.math('SINE', g.math('ADD', g.math('MULTIPLY', E, 190), g.math('MULTIPLY', fib, 14)))
    wall = g.mix(g.rng(lay, -1, 1, .15, .75), '#8fae58', '#d6e6a4'); wall = g.mix(g.rng(g.math('ABSOLUTE', E), .03, .004), wall, '#5c7a30'); wall = g.mix(g.rng(E, -.09, -.2), wall, '#16300e')
    cyt = g.mix(g.noise(P3, 2.2, 4, .62), '#74ab40', '#c2e088'); cyt = g.mix(g.rng(g.noise(P3, 11, 4), .5, .72), cyt, '#e4f2b8'); gr = g.noise(P3, 62, 3, .65); cyt = g.mix(g.rng(gr, .47, .33, 0, .45), cyt, '#5c9430'); cyt = g.mix(g.rng(gr, .58, .74, 0, .55), cyt, '#f0f8cc'); cyt = g.mix(M, '#3d7a2a', cyt)
    col = g.mix(g.rng(E, WALL - .01, WALL + .02), wall, '#dff0a8'); col = g.mix(g.rng(E, WALL + .06, WALL + .13), col, cyt); g.put(b.inputs['Base Color'], col); g.put(b.inputs['Emission Color'], '#b8e070'); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', g.math('MULTIPLY', g.rng(E, WALL + .22, WALL), g.rng(E, -.05, .05)), .10))
    h = g.math('ADD', g.math('ADD', g.noise(P3, 24, 3, .6), g.math('MULTIPLY', gr, .45)), g.math('MULTIPLY', lay, g.math('ADD', g.rng(E, WALL + .02, WALL - .02, 0, .12), g.rng(E, WALL + .55, WALL + .1, 0, .05)))); g.put(b.inputs['Normal'], g.bump(h, .5, .03)); haze(g, b.outputs[0], .35)
    mesh('tissue', np.c_[p, z], grid(n, n), m, {'e': e, 'main': (who == 0).astype(float)})


def chloroplast(k, rng, mats):
    """Lente verde traslucida con pile di tilacoidi (grana), lamelle, un granulo d'amido."""
    shell, gr, starch, belly = mats; V, F = ico(5); a = np.array([1, rng.uniform(.56, .66), .42]); bend = rng.uniform(-.16, .16)
    f = lambda v: np.c_[v[:, 0], v[:, 1] + bend * (1 - 2 * v[:, 0] ** 2), v[:, 2]]
    v = f(V * a * (1 + .03 * noise3(V * 2, 60 + k))[:, None]); low = V[:, 2] < -.12; objs = [mesh(f'chl{k}', v, F, shell, link=False), mesh(f'chb{k}', f(V * a * .955), F[low[F].all(1)][:, ::-1], belly, link=False)]
    disc = lathe([(0.001, .5), (.8, .5), (.97, .3), (1, 0), (.97, -.3), (.8, -.5), (.001, -.5)], 22); parts, pts = [], []
    ax0 = np.array([.25, .72, .66]); T = 0
    while len(pts) < 17 and T < 4000:
        T += 1; c = rng.uniform(-1, 1, 3) * a * .78; c[2] *= .5
        if ((c / (a * .80)) ** 2).sum() > 1 or any(np.hypot(*(c - o)[:2]) < .235 for o in pts): continue
        pts.append(c); z = ax0 + rng.normal(0, .16, 3); z /= np.linalg.norm(z); x = np.cross(z, [1, 0, 0]); x /= np.linalg.norm(x); y = np.cross(z, x); R = np.stack([x, y, z]); r = rng.uniform(.105, .135); m = rng.integers(5, 9)
        for i in range(m): parts.append(((disc[0] * np.array([r * rng.uniform(.93, 1.05), r, .023])) @ R + c + z * (i - m / 2) * .034 + rng.normal(0, .004, 3), disc[1]))
    for i, c in enumerate(pts):                                                        # lamelle dello stroma
        for o in pts[i + 1:]:
            if np.linalg.norm(c - o) < .42 and rng.uniform() < .75: s = np.linspace(0, 1, 6)[:, None]; pv, pf = tube(c + (o - c) * s, .055, 8); mid = np.repeat(c + (o - c) * s, 8, 0); d = pv - mid; d -= np.outer(d @ ax0, ax0) * .93; parts.append((mid + d, pf))
    v, F2 = join(parts); objs.append(mesh(f'gran{k}', f(v), F2, gr, link=False)); v, F3 = ico(3); objs.append(mesh(f'star{k}', f(v * np.array([.16, .10, .09]) + np.array([rng.uniform(-.4, .4), rng.uniform(-.2, .2), .14])), F3, starch, link=False)); return objs


def mitochondrion(k, rng, mats):
    """Capsula aperta: doppia membrana e creste ripiegate, scavate come rilievo; sopra, una pellicola trasparente."""
    cut, body, film_ = mats; L, r = .24, .165; nx, ny = 300, 130; x = np.linspace(-L - r, L + r, nx); y = np.linspace(-r, r, ny); X, Y = np.meshgrid(x, y, indexing='ij'); q = np.c_[X.ravel() * 9, Y.ravel() * 9, np.full(X.size, 5. * k)]
    d = r - np.hypot(np.clip(np.abs(X) - L, 0, None), Y) ; ridge = lambda t, w: np.exp(-(t / w) ** 4); wob = noise3(q, 70).reshape(X.shape); wob2 = noise3(q * .6 + 3, 71).reshape(X.shape); z = np.full(X.shape, -.095) + .012 * noise3(q * 3, 72).reshape(X.shape)
    mem = np.maximum(ridge(d - .008, .010), ridge(d - .036, .009)); u = X + .018 * wob + .02 * wob2; s = .062; kk = np.round(u / s); du = np.abs(u - kk * s); side = np.where(kk % 2 == 0, 1, -1); reach = (.55 + .35 * np.sin(kk * 2.3 + k)) * r; lim = zl.smooth(-reach - .012, -reach + .012, side * Y)
    cr = np.exp(-((du - .010) / .0075) ** 2) * lim * (d > .03); mem = np.maximum(mem, .92 * cr); z = z + (.115 + .01 * wob) * mem; z[d < .001] = -.02
    bow = .10 * rng.uniform(-1, 1); B = lambda v: np.c_[v[:, 0], v[:, 1] + bow * (1 - (v[:, 0] / .4) ** 2), v[:, 2]]
    ok = (d > -.004).ravel(); F = grid(nx, ny); F = F[ok[F].all(1)]; objs = [mesh(f'mit{k}', B(np.c_[X.ravel(), Y.ravel(), z.ravel()]), F, cut, {'mem': mem.ravel()}, link=False)]
    V, F = ico(5); v = V * r * 1.02; v[:, 0] += np.sign(V[:, 0]) * L * np.clip(np.abs(V[:, 0]) * 6, 0, 1); low = v[:, 2] < .012
    objs.append(mesh(f'mib{k}', B(v), F[low[F].all(1)], body, link=False)); objs.append(mesh(f'mif{k}', B(v * 1.01), F[~low[F].all(1)], film_, link=False)); return objs


def curva(p, passo, liscio=2.):
    """Spezzata → curva morbida a passo costante (filtro gaussiano + spline cubica)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.interpolate import CubicSpline
    p = gaussian_filter1d(np.asarray(p, float), liscio, axis=0, mode='nearest'); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) + 1e-6)]
    return CubicSpline(L, p)(np.linspace(0, L[-1], max(8, int(L[-1] / passo))))


def telaio(p):
    """Tangente e due normali (trasporto parallelo) lungo una curva."""
    v = tube(p, 1., 4)[0].reshape(-1, 4, 3); a, b = v[:, 0] - p, v[:, 1] - p; return np.cross(a, b), a, b


def sparsi(X, N, dmin):
    """Toglie i punti troppo vicini fra loro (niente palline compenetrate)."""
    from scipy.spatial import cKDTree
    X = np.asarray(X); ok = np.ones(len(X), bool)
    for i, vic in enumerate(cKDTree(X).query_ball_point(X, dmin)):
        if ok[i]:
            for j in vic:
                if j > i: ok[j] = False
    return X[ok], np.asarray(N)[ok]


def nucleus():
    rng = np.random.default_rng(77); ca = math.cos(math.radians(50)); m, b, g = jelly('env', '#5a3aa0', '#8c68cc', 5, .36, '#d8b8ff', .14, .10, 0, 38, sss=.25); P3 = g.pos()
    b.inputs['Subsurface Radius'].default_value = (.7, .45, 1); b.inputs['Subsurface Scale'].default_value = .05
    g.put(b.inputs['Normal'], g.bump(g.math('ADD', g.noise(P3, 26, 4, .62), g.math('MULTIPLY', g.vor(P3, 95), .35)), .30, .02)); b.inputs['Specular IOR Level'].default_value = .3; haze(g, b.outputs[0], .22)
    prof = [];  A = math.radians(50)                                        # doppia membrana, bordo del taglio arrotondato
    for t in np.linspace(math.pi, A, 110): prof.append((NR * math.sin(t), NR * math.cos(t)))
    for t in np.linspace(0, math.pi, 17)[1:-1]: rr = NR - .032 * (1 - math.cos(t)); aa = A - .034 * math.sin(t); prof.append((rr * math.sin(aa), rr * math.cos(aa)))
    v, f = lathe(prof, 320); v *= (1 + .018 * noise3(v * 3, 80) + .006 * noise3(v * 11, 81) + .0016 * noise3(v * 34, 82))[:, None]; o = mesh('env', v, f[:, ::-1], m); o.location = NC
    m2, b, g = jelly('envin', '#2c1c60', '#4a3296', 4, .55, '#5a3aa8', .10, .1, .4, 30, glow=.0); g.put(b.inputs['Emission Color'], g.mix(g.noise(g.pos(), 3, 4), '#1a103c', '#33226c')); g.put(b.inputs['Emission Strength'], .8); g.out(b.outputs[0])
    v, f = lathe([((NR - .064) * math.sin(t), (NR - .064) * math.cos(t)) for t in np.linspace(math.pi, A, 60)], 128); o = mesh('envin', v, f, m2); o.location = NC
    # pori nucleari: anello a 8 subunità su un collare, otto raggi e tappo centrale nel foro scuro
    s3, F3 = ico(3); ti = np.linspace(0, 2 * math.pi, 33)[:-1]; col = tube(np.c_[np.cos(ti) * .60, np.sin(ti) * .60, ti * 0 + .02], .16, 10, True)
    lob = [(s3 * np.array([.24, .235, .21]) @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]) + np.array([.63 * math.cos(a), .63 * math.sin(a), .16]), F3) for a in np.arange(8) * math.pi / 4]
    rag = [tube(np.c_[np.linspace(.50, .16, 5) * math.cos(a), np.linspace(.50, .16, 5) * math.sin(a), np.linspace(.05, -.02, 5)], .035, 6) for a in np.arange(8) * math.pi / 4 + .39]
    m, b, g = jelly('pore', '#8a64c8', '#c4a4f0', 3, .38, '#f0dcff', .22, .3, 0); g.out(b.outputs[0]); pr = mesh('pore', *join([col, *lob, *rag, (s3 * np.array([.15, .15, .12]), F3)]), m)
    mh, b = zl.material('hole', '#080312', rough=.8); hl = mesh('hole', *lathe([(.001, .02), (.6, .02)], 24), mh); i = np.arange(330) + .5; ph = np.arccos(1 - 2 * i / 330); th = math.pi * (1 + 5 ** .5) * i
    u = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); u += np.random.default_rng(7).normal(0, .018, u.shape); u /= np.linalg.norm(u, axis=1, keepdims=True); u = u[(u[:, 2] < ca - .055) & (u[:, 2] > -.2)]
    ru = NR * (1 + .018 * noise3(u * NR * 3, 80) + .006 * noise3(u * NR * 11, 81))[:, None]; scatter(pr, NC + u * (ru + .002), .040, u, rng); scatter(hl, NC + u * (ru + .001), .040, u, rng)
    # ---- cromatina: fibre fatte di nucleosomi (istanze), sempre più immerse nella luce viola verso il fondo
    m, b = zl.material('chrom', rough=.42, coat=.2); g = G(m); P3 = g.pos(); q = g.vec('SUBTRACT', P3, tuple(NC)); z = g.sep(q)[2]; dna = g.attr('dna'); r_ = g.rand()
    c = g.mix(g.rng(g.noise(P3, 2.1, 2), .40, .60), '#4a3cb8', '#a848b4'); c = g.mix(g.rng(g.noise(g.vec('ADD', P3, (7, 3, 1)), 2.4, 2), .54, .66), c, '#6f5ad8'); c = g.mix(g.math('MULTIPLY', r_, .35), c, '#d0a8f0')
    c = g.mix(dna, c, g.mix(.26, c, '#e0ccff')); g.put(b.inputs['Base Color'], c); b.inputs['Coat Roughness'].default_value = .25
    g.put(b.inputs['Emission Color'], g.mix(.5, c, '#6a4ad0')); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', g.math('POWER', g.facing(), 2), .06))
    neb = g.emit(g.mix(g.noise(P3, 3, 3), '#1c1242', '#3a2678'), .85); fumo = lambda g, sh: g.out(g.mixs(g.rng(z, .12, -.72, .0, .93), sh, neb)); fumo(g, b.outputs[0])
    nucl = np.array([.36, .30, -.22])
    def cammino(n, r0, piega, passo=.034, tetto=.22):
        x = rng.normal(size=3); x *= .66 * rng.uniform(.1, 1) ** .4 / np.linalg.norm(x); x[2] = min(x[2], tetto - .05) if x[2] < 0 else -x[2] * .8 + .1; d = rng.normal(size=3); d /= np.linalg.norm(d); p = np.empty((n, 3))
        for i in range(n):
            e = x - nucl; k = np.linalg.norm(e); d += rng.normal(0, piega, 3) - x * .6 * (np.linalg.norm(x) > .56) + e / k * .5 * (k < .27); d[2] -= .5 * (x[2] > tetto); d /= np.linalg.norm(d); x = x + d * passo; p[i] = x
        L = np.linalg.norm(p, axis=1); return p * np.minimum(1, .735 / L)[:, None]
    # nucleosoma: disco di istoni con 1,7 giri di DNA attorno
    s2, F2 = ico(3); t = np.linspace(0, 1.7 * 2 * math.pi, 46); giro = tube(np.c_[.80 * np.cos(t), .80 * np.sin(t), np.linspace(-.27, .27, 46)], .20, 8); ist = s2 * np.array([.70, .70, .50]) * (1 + .07 * noise3(s2 * 3, 5))[:, None]
    v, f = join([(ist, F2), giro]); nuc = mesh('nucleosoma', v, f, m, {'dna': (np.arange(len(v)) >= len(ist)).astype(float)})
    X, N, S, parts = [], [], [], []
    for s in range(48):                                                     # fibra da 30 nm: elica di nucleosomi attorno a un'anima
        p = curva(cammino(84, 0, .36), .0024, 2.2); T, a, b_ = telaio(p); n = len(p); k = np.arange(n); fi = k * 2 * math.pi / 6.3 + s + 2.2 * noise3(np.c_[k * .011, k * 0 + s, k * 0], 93); gr = rng.uniform(.0095, .0125) * (1 + .22 * noise3(np.c_[k * .018, k * 0 + s, k * 0], 91)); rad = np.cos(fi)[:, None] * a + np.sin(fi)[:, None] * b_
        X.append(p + gr[:, None] * rad + rng.normal(0, .0016, p.shape)); N.append(np.cross(T, rad) * .75 + T * .55 + rng.normal(0, .30, p.shape)); S.append(gr * .80); parts.append(tube(p[::4], gr[::4] * .8, 8))
    for s in range(46):                                                     # filo di perle (10 nm): nucleosomi distanziati, DNA nudo fra l'uno e l'altro
        p = curva(cammino(70, 0, .42, .030, .27), .017, 1.6); T, a, b_ = telaio(p); k = np.arange(len(p)); w = np.where(k % 2, 1, -1)[:, None]; fi = (k * .5)[:, None]; e = p + w * .0075 * (np.cos(fi) * a + np.sin(fi) * b_)
        X.append(e); N.append(np.cross(T, a) + rng.normal(0, .5, p.shape)); S.append(np.full(len(p), .0088)); parts.append(tube(curva(e, .0035, .55), .0021, 8))
    scatter(nuc, NC + np.concatenate(X), np.concatenate(S), np.concatenate(N), rng); v, f = join(parts); mesh('chrom', v, f, m, {'dna': np.full(len(v), .6)}).location = NC
    # nucleolo: corpo denso e granuloso, e proteine sospese nel nucleoplasma
    m, b, g = jelly('nucleolus', '#5a2068', '#9a4a9c', 7, .5, '#c070d0', .10, .15, .7, 24); P3 = g.pos(); z = g.sep(g.vec('SUBTRACT', P3, tuple(NC)))[2]; neb = g.emit(g.mix(g.noise(P3, 3, 3), '#1c1242', '#3a2678'), .85); fumo(g, b.outputs[0])
    v, f = ico(6); v = v * .19 * (1 + .12 * fbm(v * 2.4, 3, 90) + .03 * noise3(v * 14, 92))[:, None]; mesh('nucleolus', v, f, m).location = NC + nucl
    v2, f2 = ico(2); pr = mesh('granuli', v2, f2, m); i = rng.integers(0, len(v), 5200); e = v[i] / np.linalg.norm(v[i], axis=1, keepdims=True); scatter(pr, NC + nucl + v[i] + e * .002, rng.uniform(.0035, .0085, len(i)), e, rng)
    e = rng.normal(size=(5200, 3)); e *= .72 * rng.uniform(size=(5200, 1)) ** (1 / 3) / np.linalg.norm(e, axis=1, keepdims=True); e = e[e[:, 2] < .30]; scatter(mesh('proteine', v2, f2, m), NC + e, rng.uniform(.002, .0052, len(e)), None, rng)
    # debole luce viola dentro il nucleo
    for pos, en, col, sz in (((-.10, .16, .40), 1.7, (.58, .46, 1), .16), ((.30, -.34, .05), .8, (1, .42, .85), .12)):
        l = bpy.data.lights.new('viola', 'POINT'); l.energy = en; l.color = col; l.shadow_soft_size = sz; o = bpy.data.objects.new('viola', l); bpy.context.collection.objects.link(o); o.location = NC + np.array(pos); o.visible_camera = o.visible_glossy = False


def lamina(p, hh, th, wav=.028, sides=36):
    """Lamina verticale (cisterna) lungo un percorso 2D, con bordo ed estremità arrotondati. → griglia (n, sides, 3)"""
    n = len(p); t = np.gradient(p[:, :2], axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; nn = np.c_[-t[:, 1], t[:, 0]]; w = np.arange(sides) * 2 * math.pi / sides; c, s = np.cos(w), np.sin(w); cx = np.sign(c) * np.abs(c) ** .42; sx = np.sign(s) * np.abs(s) ** .95
    z = p[:, 2:3] + hh[:, None] * sx; q = np.stack([np.repeat(p[:, :1], sides, 1) * 3, np.repeat(p[:, 1:2], sides, 1) * 3, z * 3], -1).reshape(-1, 3); o = th[:, None] * cx + (wav * noise3(q, 8) + .007 * noise3(q * 3.4, 9)).reshape(n, sides)
    return np.stack([p[:, :1] + nn[:, :1] * o, p[:, 1:2] + nn[:, 1:] * o, z], -1)


def occl(g, b, d, col, k):
    """Ombra di contatto (occlusione ambientale) sul colore di base e un filo di luce propria nelle stesse zone."""
    a = g.n('AmbientOcclusion', samples=4); a.inputs['Distance'].default_value = d; f = g.rng(a.outputs['AO'], .05, .95, .22, 1); l = b.inputs['Base Color'].links; c = l[0].from_socket if l else tuple(b.inputs['Base Color'].default_value)
    g.put(b.inputs['Base Color'], g.mix(f, g.mix(.5, col, '#1c0f38'), c)); g.put(b.inputs['Emission Color'], col); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', f, k))


def riempi(obs, luci, centro=(1, .5, -.4)):
    """Luci deboli e radenti solo per certi oggetti (light linking), senza ombre: danno volume alle pareti verticali che la luce principale non raggiunge."""
    ric = bpy.data.collections.new('riceve'); osta = bpy.data.collections.new('ombra'); osta.objects.link(mesh('nulla', [[0, 0, -90], [.01, 0, -90], [0, .01, -90]], [[0, 1, 2]]))
    for o in obs: ric.objects.link(o)
    for loc, size, power, col in luci: o = zl.area(loc, centro, size, power, col); o.light_linking.receiver_collection = ric; o.light_linking.blocker_collection = osta


def er():
    """Reticolo rugoso: una lamina continua ripiegata attorno al nucleo, coperta di ribosomi."""
    rng = np.random.default_rng(78); m, b, g = jelly('er', '#a688d6', '#d9c6f2', 5, .36, '#c8a4f4', .0, .3, 0, 34, sss=.35); b.inputs['Subsurface Radius'].default_value = (.75, .45, 1); b.inputs['Subsurface Scale'].default_value = .09; P3 = g.pos(); z = g.sep(P3)[2]
    g.put(b.inputs['Normal'], g.bump(g.math('ADD', g.noise(P3, 22, 4, .6), g.math('MULTIPLY', g.vor(P3, 80), .3)), .35, .02)); occl(g, b, .07, '#9a78d0', .05); haze(g, b.outputs[0], .14); beads, nor, obs = [], [], []
    ANG = ((-110, 26, ((5.35, 2.89), (10.16, 7.49), (12.74, 9.33), (9.02, 1.11), (.16, 8.97))), (60, 176, ((3.57, 4.72), (11.25, 3.2), (12.82, 11.18), (13.33, 11.07))))
    for a0, a1, giri in ANG:
        path = []
        for k, (ds, de) in enumerate(giri):
            R = NR + .135 + .122 * k; s, e = a0 + ds + 3 * k, a1 - de - 5 * k; A = np.radians(np.linspace(s, e, 70)); A = A if k % 2 == 0 else A[::-1]
            path += [(NC[0] + (R + .035 * math.sin(a * 5 + k) + .02 * math.sin(a * 13 + 2 * k)) * math.cos(a), NC[1] + (R + .035 * math.sin(a * 5 + k) + .02 * math.sin(a * 13 + 2 * k)) * math.sin(a), 0) for a in A]
        p = np.array(path)
        for _ in range(5): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; fin = .16 * (1 - np.cos(np.linspace(0, math.pi / 2, 16)[:-1])); t = np.r_[fin, np.linspace(.16, L[-1] - .16, int(L[-1] / .013)), (L[-1] - fin)[::-1]]; p = np.stack([np.interp(t, L, p[:, i]) for i in range(3)], 1); p[:, :2] = curva2(p[:, :2])
        n1 = noise3(np.c_[t * 1.6, t * 0, t * 0 + a0], 100); d = np.minimum(t, L[-1] - t); tondo = np.sqrt(np.clip(1 - (1 - np.clip(d / .16, 0, 1)) ** 2, 0, 1)); punta = np.sqrt(np.clip(1 - (1 - np.clip(d / .034, 0, 1)) ** 2, 0, 1))
        p[:, 2] = -.42 + .06 * n1; hh = (.42 + .10 * noise3(np.c_[t * 2.3, t * 0 + 5, t * 0 + a0], 101) + .02 * noise3(np.c_[t * 9, t * 0 + 5, t * 0 + a0], 102)) * (.35 + .65 * tondo); th = (.026 + .006 * n1 + .012 * np.exp(-(d / .05) ** 2)) * punta + .0006
        q = lamina(p, hh, th); n, k = q.shape[:2]; F = grid(n, k, False, True); obs.append(mesh('er', q.reshape(-1, 3), F, m))
        # ribosomi: a gruppi, appoggiati con la normale vera, distanziati fra loro
        nu = np.cross(np.gradient(q, axis=0), np.roll(q, -1, 1) - np.roll(q, 1, 1)); nu /= np.linalg.norm(nu, axis=2, keepdims=True) + 1e-12; nu *= np.sign((nu * (q - q.mean(1, keepdims=True))).sum(2).mean())
        e1, e2 = q[1:] - q[:-1], np.roll(q, -1, 1) - q; ar = np.linalg.norm(np.cross(e1, e2[:-1]), axis=2); C = np.clip(.9 + 1.5 * noise3(q[:-1].reshape(-1, 3) * 6.5, 103), .10, 1.8).reshape(ar.shape) * zl.smooth(-1.02, -.72, q[:-1, :, 2] + .08 * noise3(q[:-1].reshape(-1, 3) * 4, 104).reshape(ar.shape)); pr = (ar * C).ravel(); nb = 6400 if len(giri) > 4 else 4300
        i, j = np.unravel_index(rng.choice(pr.size, nb, p=pr / pr.sum()), ar.shape); f1, f2 = rng.uniform(size=(2, nb, 1)); x = q[i, j] + e1[i, j] * f1 + e2[i, j] * f2; u = nu[i, j]; x, u = sparsi(x, u, .0225); beads.append(x + u * .0085); nor.append(u)
    # ribosoma: subunità grande sulla membrana e piccola sopra, bitorzolute
    v, f = ico(3); big = v * np.array([1, .92, .80]) * (1 + .16 * noise3(v * 2.2, 11) + .07 * noise3(v * 5, 12))[:, None]; sm = v * np.array([.80, .60, .46]) * (1 + .16 * noise3(v * 2.6, 13))[:, None] + np.array([.08, .1, .82]); v, f = join([(big, f), (sm, f)])
    mb, b, g = jelly('ribo', '#8a4aa4', '#d486c0', 3, .42, '#ffd8f4', .10, .2, 0); g.put(b.inputs['Base Color'], g.mix(g.rand(), g.mix(g.attr('sub'), '#9458b8', '#bc7ccc'), g.mix(g.attr('sub'), '#cc7cbc', '#f0b4d4'))); occl(g, b, .03, '#b468c0', .06); haze(g, b.outputs[0], .14)
    X = np.concatenate(beads); obs.append(scatter(mesh('ribo', v, f, mb, {'sub': (np.arange(len(v)) >= len(big)).astype(float)}), X, rng.uniform(.0092, .0118, len(X)), np.concatenate(nor), rng)); return obs + [obs[-1].children[0]]


def curva2(p):
    from scipy.ndimage import gaussian_filter1d
    q = gaussian_filter1d(p, 3, axis=0, mode='nearest'); w = np.clip(np.minimum(np.arange(len(p)), np.arange(len(p))[::-1]) / 12, 0, 1)[:, None]; return p * (1 - w) + q * w


def golgi(rng, c, ang):
    """Pila di cisterne: sacche schiacciate e curve come scodelle, orli rigonfi, vescicole che si staccano. rng → solo le vescicole libere."""
    r2 = np.random.default_rng(79); inc = math.radians(21); ex = np.array([math.cos(ang), math.sin(ang), 0]); ey = np.array([-math.sin(ang), math.cos(ang), 0]); ez = np.array([0, 0, 1.]); W = math.cos(inc) * ey + math.sin(inc) * ez; Q = math.cos(inc) * ez - math.sin(inc) * ey; O = np.array([c[0], c[1], -.52])
    m, b, g = jelly('golgi', '#d07c18', '#f0bc58', 4, .25, '#ffe2a0', .0, .55, 0, 30, sss=.7); b.inputs['Subsurface Radius'].default_value = (1, .5, .12); b.inputs['Subsurface Scale'].default_value = .17; P3 = g.pos(); k_ = g.attr('k'); o_ = g.attr('orlo')
    col = g.mix(g.noise(P3, 7, 4, .6), g.mix(k_, '#b83c0c', '#eb9a1e'), g.mix(k_, '#e27224', '#ffd46a')); g.put(b.inputs['Base Color'], g.mix(g.math('MULTIPLY', o_, .45), col, g.mix(k_, '#ffae5c', '#ffe292'))); g.put(b.inputs['Normal'], g.bump(g.math('ADD', g.noise(P3, 20, 4, .6), g.math('MULTIPLY', g.vor(P3, 70), .3)), .35, .02))
    occl(g, b, .10, '#a8480c', .05); haze(g, b.outputs[0], .12); gem, gs, obs = [], [], []
    for k in range(7):
        a, bb = .52 - .030 * abs(k - 2.5) - .010 * k, .36 - .03 * abs(k - 3); ro, t0 = .036 + .006 * math.sin(k * 2.1), .015; r = np.linspace(.001, 1, 34) ** .8; h = t0 + (ro - t0) * zl.smooth(.60, .97, r); f = np.linspace(math.pi / 2, -math.pi / 2, 17)[1:-1]
        prof = np.concatenate([np.c_[r, h], np.c_[1 + ro / .44 * np.cos(f), ro * np.sin(f)], np.c_[r, -h][::-1]]); v, F = lathe(prof, 200); th = np.arctan2(v[:, 1], v[:, 0]); rr = np.hypot(v[:, 0], v[:, 1]); cs = np.c_[np.cos(th), np.sin(th)]
        orl = 1 + .10 * noise3(np.c_[cs * 1.3, cs[:, 0] * 0 + k * 3.7], 111) + .035 * noise3(np.c_[cs * 4.5, cs[:, 0] * 0 + k * 3.7], 112) * rr; x, y = v[:, 0] * a * orl, v[:, 1] * bb * orl; z = v[:, 2] * (1 + .45 * zl.smooth(.7, 1, rr) * noise3(np.c_[cs * 3.2, cs[:, 0] * 0 + k * 2.3], 113))
        z = z + (.34 - .030 * k) * (x / .5) ** 2 + .10 * (y / .37) ** 2 + .020 * noise3(np.c_[x * 5, y * 5, x * 0 + k], 114) - .40 + .112 * k; V = O + x[:, None] * ex + y[:, None] * Q + z[:, None] * W; obs.append(mesh('golgi', V, F[:, ::-1], m, {'k': np.full(len(V), k / 6), 'orlo': zl.smooth(.72, 1.0, rr)}))
        i = r2.choice(np.where(rr > 1.03)[0], 9); gem.append(V[i] + (V[i] - V.mean(0)) * .035); gs.append(r2.uniform(.016, .034, 9))
    v, f = ico(4); mv, b, g = jelly('ves', '#d88a1c', '#f6cf68', 5, .32, '#fff0b0', .18, .4, .2, 30, sss=.3); haze(g, b.outputs[0], .25); pr = mesh('ves', v, f, mv); pts, sz = [], []; R = lambda x, y: (c[0] + x * math.cos(ang) - y * math.sin(ang), c[1] + x * math.sin(ang) + y * math.cos(ang))
    for i in range(60): s = rng.choice([-1, 1]); X, Y = R(s * rng.uniform(.5, .82), rng.uniform(-.4, .55)) if i < 34 else R(rng.uniform(-.5, .5), rng.uniform(.5, .95)); pts.append((X, Y, rng.uniform(-.6, .0))); sz.append(rng.uniform(.024, .062))
    pts = np.array(pts); pts[34:, 2] = pts[34:, 2] * .5 - .42; scatter(pr, np.concatenate([pts, *gem]), np.concatenate([np.array(sz), *gs]), None, r2); return obs


def rete(r2):
    """Reticolo corticale: maglia di tubuli poligonali aderente al fondo della cellula, visibile attraverso il vacuolo."""
    from scipy.spatial import Voronoi
    p = r2.uniform(-1.75, 1.75, (330, 2))
    for _ in range(3): d = p[:, None] - p[None]; p = p + np.clip((d / (np.linalg.norm(d, axis=2, keepdims=True) ** 3 + .002)).sum(1) * .0006, -.03, .03)      # li allontana un po'
    vo = Voronoi(p); parts = []
    for i, j in vo.ridge_vertices:
        if i < 0 or r2.uniform() < .10: continue
        a, b = vo.vertices[i], vo.vertices[j]; L = np.linalg.norm(b - a)
        if L < .015 or max(np.hypot(a[0] / 1.08, a[1] / .92), np.hypot(b[0] / 1.08, b[1] / .92)) > 1.5: continue
        t = np.linspace(0, 1, max(5, int(L / .02)))[:, None]; nn = np.array([-(b - a)[1], (b - a)[0]]); q = a + (b - a) * t + nn * r2.normal(0, .14) * np.sin(math.pi * t); r = .0046 + .0045 * (2 * t[:, 0] - 1) ** 6 + .0010 * r2.normal(); q = q + VC[:2]
        parts.append(tube(np.c_[q, -1.17 + .035 * noise3(np.c_[q * 2, q[:, 0] * 0], 150)], np.maximum(r, .0028), 8))
    mm = jelly('rete', '#c4dc94', '#eefac4', 5, .38, '#ffffff', .12, .3, 0); haze(mm[2], mm[1].outputs[0], .2); mesh('rete', *join(parts), mm[0])


def vacuolo():
    """Goccia d'acqua limpida nel tonoplasto: poca rifrazione, un solo riflesso netto di finestra, cristalli e granuli sospesi."""
    r2 = np.random.default_rng(80); V, F = ico(7); v = V * VR * np.array([1.08, .92, .62]) * (1 + .07 * noise3(V * 1.3, 120) + .012 * noise3(V * 4, 121))[:, None]
    m = bpy.data.materials.new('vac'); m.use_nodes = True; g = G(m); g.N.clear(); geo = g.n('NewGeometry'); N, I = geo.outputs['Normal'], geo.outputs['Incoming']; fc = g.facing(); fuori = g.math('SUBTRACT', 1, geo.outputs['Backfacing'])
    rf = g.n('BsdfRefraction'); rf.inputs['Roughness'].default_value = 0; rf.inputs['IOR'].default_value = 1.035; g.put(rf.inputs['Color'], g.mix(g.math('POWER', fc, 2), '#e4f4f0', '#c4e6e0'))
    # finestra riflessa: calcolata sulla direzione riflessa, quindi senza rumore e con bordi netti
    Ne = g.vec('NORMALIZE', g.vec('MULTIPLY', g.vec('SUBTRACT', g.pos(), tuple(VC)), (1 / 1.08 ** 2, 1 / .92 ** 2, 1 / .62 ** 2))); Ne = g.vec('NORMALIZE', g.vec('ADD', g.vec('SCALE', N, None, .22), g.vec('SCALE', Ne, None, .78))); R = g.vec('SUBTRACT', g.vec('SCALE', Ne, None, g.math('MULTIPLY', g.vec('DOT_PRODUCT', Ne, I), 2)), I); lk = np.array([-7, 7, 8.5]) - VC; lk /= np.linalg.norm(lk); tx = np.cross([0, 0, 1.], lk); tx /= np.linalg.norm(tx); ty = np.cross(lk, tx); dl = g.vec('DOT_PRODUCT', R, tuple(lk))
    pa, pb = (g.math('DIVIDE', g.vec('DOT_PRODUCT', R, tuple(q)), g.math('MAXIMUM', dl, .05)) for q in (tx, ty)); lato = lambda p, h: g.rng(g.math('ABSOLUTE', p), h, h - .045)
    fin = g.math('MULTIPLY', g.math('MULTIPLY', lato(pa, .13), lato(pb, .21)), g.rng(g.math('ABSOLUTE', g.math('ADD', pa, .012)), .001, .016, .25, 1)); fin = g.math('MULTIPLY', g.math('MULTIPLY', fin, g.rng(dl, .2, .4)), g.math('MULTIPLY', fuori, g.rng(pb, -.22, .24, .30, .92)))
    cielo = g.rng(g.vec('DOT_PRODUCT', N, (-.62, .62, .2)), -.4, .9, .45, 1); orlo = g.math('MULTIPLY', g.math('MULTIPLY', g.math('POWER', fc, 5), .55), cielo)
    velo = g.math('MULTIPLY', fuori, g.math('ADD', .035, g.math('MULTIPLY', g.math('POWER', fc, 2.4), .20))); ca = g.math('MULTIPLY', g.math('MULTIPLY', g.rng(g.vec('DOT_PRODUCT', N, (.70, -.66, .1)), .52, .80), g.rng(fc, .92, .60)), g.math('MULTIPLY', fuori, .13)); luce = g.adds(g.adds(g.emit('#c4f2ea', g.math('ADD', velo, ca)), g.emit('#dcfff6', orlo)), g.emit('#fbfff4', fin)); sh = g.n('LightPath').outputs['Is Shadow Ray']
    g.out(g.mixs(sh, g.adds(rf.outputs[0], luce), g.clear(g.mix(g.math('POWER', fc, 3), '#f0fff8', '#a8d0b8')))); o = mesh('vac', v, F, m); o.location = VC
    # cristalli di ossalato di calcio: druse (stelle di punte) e rafidi (fasci di aghi)
    mc, b = zl.material('cristallo', '#eef8f4', rough=.12, trans=.35, ior=1.3); g = G(mc); g.put(b.inputs['Emission Color'], '#dff6ee'); b.inputs['Emission Strength'].default_value = .10; g.out(b.outputs[0]); parts = []
    def punta(q, d, L, r, k=4):
        d = d / np.linalg.norm(d); x = np.cross(d, r2.normal(size=3)); x /= np.linalg.norm(x); y = np.cross(d, x); w = np.arange(k) * 2 * math.pi / k; an = lambda h, s: q + d * h + s * (np.cos(w)[:, None] * x + np.sin(w)[:, None] * y)
        return np.concatenate([an(0, r * .7), an(L * .62, r), an(L, r * .04)]), grid(3, k, False, True)
    for cx, cy, cz, rg, n in ((-.62, -.42, -.42, .115, 70), (.60, -.52, -.40, .072, 54), (.12, .70, -.34, .052, 44)):
        for i in range(n): d = r2.normal(size=3); parts.append(punta(VC + np.array([cx, cy, cz]), d, rg * r2.uniform(.75, 1.05), rg * r2.uniform(.14, .22)))
    for cx, cy, cz, an, n in ((-.22, -.78, -.25, .5, 17), (.72, .22, -.30, 2.2, 12)):
        for i in range(n): d = np.array([math.cos(an), math.sin(an), .12]) + r2.normal(0, .045, 3); q = VC + np.array([cx, cy, cz]) + r2.normal(0, .016, 3); L = r2.uniform(.22, .32); parts.append(punta(q - d * L * .5, d, L * .55, .0042)); parts.append(punta(q + d * L * .02, -d, L * .5, .0042))
    v, f = join(parts); mesh('cristalli', v, f, mc, smooth=False)
    mg = jelly('sosp', '#cfe8d8', '#ffffff', 3, .3, '#ffffff', .25, .4, 0); mg[2].out(mg[1].outputs[0]); e = r2.normal(size=(190, 3)); e *= r2.uniform(size=(190, 1)) ** (1 / 3) / np.linalg.norm(e, axis=1, keepdims=True); e = e * np.array([1.30, 1.10, .62]); v, f = ico(3); scatter(mesh('sosp', v, f, mg[0]), VC + e, .0035 + .013 * r2.uniform(size=190) ** 4, None, r2)
    # quello che si vede attraverso: ribosomi e filamenti sul fondo della cellula, sotto il vacuolo
    n = 1700; e = r2.uniform(-1.6, 1.6, (n, 2)); e = e[(np.hypot(e[:, 0] / 1.08, e[:, 1] / .92) < 1.46)]; q = e + VC[:2]; q = q[noise3(np.c_[q * 1.7, q[:, 0] * 0], 130) > -.2]; mm = jelly('rib2', '#b8d880', '#f4ffd0', 3, .4, '#ffffff', .2, .2, 0); haze(mm[2], mm[1].outputs[0], .3); scatter(mesh('rib2', *ico(3), mm[0]), np.c_[q, r2.uniform(-1.24, -1.12, len(q))], r2.uniform(.005, .014, len(q)), None, r2)
    rete(r2)


def build():
    s = zl.reset(7); s.view_settings.exposure = .22; rng = np.random.default_rng(7); c = s.cycles; c.max_bounces = 6; c.diffuse_bounces = c.glossy_bounces = 1; c.transmission_bounces = 6; c.transparent_max_bounces = 10; c.adaptive_threshold = .05; c.adaptive_min_samples = 12
    hdri('studio', .30, (0, 0, 40), bg='#2f5a22'); zl.camera(D); tissue(rng); nucleus(); re = er(); rng.bit_generator.advance(61240); go = golgi(rng, (1.95, -1.55), math.radians(38))
    riempi(re, (((-8, 5, 3.), 4, 460, (.94, .86, 1)), ((9, -5, 2.5), 4, 380, (1, .84, .94)))); riempi(go, (((8, -8, 3), 4, 300, (1, .82, .55)),), (1.95, -1.55, -.5))
    vacuolo(); rng = np.random.default_rng(7); rng.bit_generator.advance(61878)       # il resto della cellula resta dov'era
    # materiali degli organelli
    ms = jelly('chls', '#2c7a1c', '#58a62c', 3, .3, '#c8f088', .5, .5, .12, 24); ms[1].inputs['Coat Weight'].default_value = .6; haze(ms[2], film(*ms, .16, .96, 1.1), .3)
    mg = jelly('grana', '#0f4a12', '#2f8420', 6, .4, '#a8e060', .35, .2, 0); haze(mg[2], mg[1].outputs[0], .3); mst = jelly('starch', '#e8e4cc', '#fffbe8', 4, .3, '#ffffff', .3, .3, 0); haze(mst[2], mst[1].outputs[0], .3); mbe = jelly('belly', '#1f6a16', '#4a9a28', 5, .5, '#a8e060', .1, .1, .2, 20, glow=.03); haze(mbe[2], mbe[1].outputs[0], .3); CH = [chloroplast(k, rng, (ms[0], mg[0], mst[0], mbe[0])) for k in range(5)]
    m, b, g = jelly('mitc', '#a03c1c', '#c8562c', 9, .4, '#ffc890', .35, .3, .3, 40); g.put(b.inputs['Base Color'], g.mix(g.rng(g.attr('mem'), .15, .8), g.mix(g.noise(g.obj(), 14), '#8c3216', '#b85024'), '#ffb478')); haze(g, b.outputs[0], .25)
    mb = jelly('mitb', '#b84c22', '#e88848', 6, .35, '#ffd8a0', .4, .4, .2, 30); haze(mb[2], mb[1].outputs[0], .3); mf = jelly('mitf', '#d8703c', '#f0a060', 6, .3, '#ffe0b0', .5, .5, .1, 30); haze(mf[2], film(*mf, .03, .8, 2.2), .2); MI = [mitochondrion(k, rng, (m, mb[0], mf[0])) for k in range(3)]
    used = [(NC[0] + 1.32 * math.cos(math.radians(a)), NC[1] + 1.32 * math.sin(math.radians(a)), .30) for a in (*range(-108, 29, 12), *range(62, 175, 12))] + [(NC[0], NC[1], 1.0), (VC[0], VC[1], 1.55), (1.95, -1.55, .72)]
    free = lambda x, y, r: all(math.hypot(x - a, y - b) > r + c for a, b, c in used)
    def place(objs, x, y, z, a, sc, tilt=.25):
        rot = (rng.normal(0, tilt), rng.normal(0, tilt), a)
        for o in objs: inst(o, (x, y, z), rot, sc)
    def spot(emin, emax, r, main=True, tries=4000):
        for _ in range(tries):
            a, q = rng.uniform(0, 2 * math.pi), (3.6 * math.sqrt(rng.uniform()) if main else rng.uniform(3.6, 5.6)); x, y = q * math.cos(a), q * math.sin(a); e = sdf(np.array([[x, y], [x + .05, y], [x, y + .05]])); w = e[0].argmax()
            if (w == 0) == main and emin < e[0, w] < emax and free(x, y, r): used.append((x, y, r)); return x, y, math.atan2(e[2, w] - e[0, w], e[1, w] - e[0, w]) + math.pi / 2
    for i in range(8):
        q = spot(.62, 3, .38)
        if q: place(MI[i % 3], q[0], q[1], rng.uniform(-.35, -.1), rng.uniform(0, 6.28), rng.uniform(.92, 1.15), .16)
    for i in range(24):
        q = spot(.50, .82, .33) if i < 17 else spot(.95, 3, .37)
        if q: place(CH[i % 5], q[0], q[1], rng.uniform(-.55, -.25), q[2] + rng.normal(0, .2 if i < 17 else 1.2) + (math.pi if i % 2 else 0), rng.uniform(.46, .54))
    for i in range(46):
        q = spot(.35, 2.2, .36, False)
        if q: place(CH[i % 5], q[0], q[1], rng.uniform(-.7, -.4), q[2] + rng.normal(0, .4), rng.uniform(.38, .46))
    # vescicole, goccioline lipidiche, ribosomi liberi
    V, F = ico(4); cols = (('#e8d48c', '#fff2c0', .5), ('#4a9c94', '#a4e0d0', .4), ('#dfe8c8', '#ffffff', .4))
    for k, (a, b_, rk) in enumerate(cols):
        mm = jelly(f'ves{k}', a, b_, 3, .25, '#ffffff', rk, .6, 0); haze(mm[2], mm[1].outputs[0], .35); pts, sz = [], []
        for _ in range(26):
            r = rng.uniform(.03, .085); q = spot(.3, 3.2, r)
            if q: pts.append((q[0], q[1], rng.uniform(-.8, -.2))); sz.append(r)
        scatter(mesh(f'v{k}', V, F, mm[0]), pts, np.array(sz), None, rng)
    n = 9000; a, r = rng.uniform(0, 2 * math.pi, n), 3.5 * np.sqrt(rng.uniform(size=n)); p = np.c_[r * np.cos(a), r * np.sin(a)]; e = sdf(p); p = p[(e.argmax(1) == 0) & (e[:, 0] > .28) & (np.hypot(p[:, 0] - NC[0], p[:, 1] - NC[1]) > .9) & (np.hypot((p[:, 0] - VC[0]) / 1.08, (p[:, 1] - VC[1]) / .92) > 1.42)]
    V, F = ico(3); mm = jelly('rib', '#b8d880', '#f4ffd0', 3, .4, '#ffffff', .2, .2, 0); haze(mm[2], mm[1].outputs[0], .5); clump = noise3(np.c_[p * 1.4, p[:, 0] * 0], 130) > -.25; p = p[clump]; scatter(mesh('rib', V, F, mm[0]), np.c_[p, rng.uniform(-1.05, .0, len(p))], rng.uniform(.005, .017, len(p)), None, rng)
    # proteine e granuli aderenti alla membrana plasmatica, lungo la parete
    n = 30000; p = rng.uniform(-4, 4, (n, 2)); e = sdf(p); q = (e.argmax(1) == 0) & (e[:, 0] > WALL + .05) & (e[:, 0] < WALL + .42) & (noise3(np.c_[p * 2.5, p[:, 0] * 0], 140) > -.12); p, e = p[q], e[q, 0] - WALL; z = TOP - 1.62 * (1 - np.exp(-(e / .17) ** 1.25)) + .012
    mm = jelly('memb', '#a8cc68', '#f0f8c4', 3, .35, '#ffffff', .25, .4, 0); haze(mm[2], mm[1].outputs[0], .35); scatter(mesh('memb', *ico(3), mm[0]), np.c_[p, z], rng.uniform(.006, .024, len(p)), None, rng)
    # citoscheletro: microtubuli e filamenti sottili
    mm = jelly('cytosk', '#c4dc94', '#f0fcc8', 5, .4, '#ffffff', .3, .2, 0); haze(mm[2], mm[1].outputs[0], .5); parts = []
    for i in range(120):
        a, b_ = rng.uniform(0, 6.28), rng.uniform(-.9, .9); q = 3.4 * math.sqrt(rng.uniform()); x0 = np.array([q * math.cos(a), q * math.sin(a), rng.uniform(-1., -.45)]); L = rng.uniform(.6, 2.2); d = np.array([math.cos(a + 1.57 + b_), math.sin(a + 1.57 + b_), 0]); t = np.linspace(-.5, .5, 26)[:, None]; pp = x0 + d * L * t + np.array([-d[1], d[0], 0]) * (rng.normal(0, .25) * L * t * t + .02 * np.sin(t * 20)); e = sdf(pp[:, :2]); ok = (e.argmax(1) == 0) & (e[:, 0] > .3) & (np.hypot(pp[:, 0] - NC[0], pp[:, 1] - NC[1]) > .9) & (np.hypot((pp[:, 0] - VC[0]) / 1.08, (pp[:, 1] - VC[1]) / .92) > 1.38); pp = pp[ok]
        if len(pp) > 5: parts.append(tube(pp, rng.uniform(.004, .009), 6))
    mesh('cytosk', *join(parts), mm[0])
    quiet(); zl.area((-7, 7, 8.5), (0, 0, -.5), 2.2, 1900, (1, .96, .86)); zl.area((7, -5, 6), (0, 0, -.5), 6, 160, (.75, 1, .8))


def post(a, x, y, w): a = np.clip(a, 0, 1); return zl.bloom(.68 * a + .32 * a * a * (3 - 2 * a), w, .08, .75)


if __name__ == '__main__':
    zl.main(7, build, post=post, details=[(560, 450, 240)])
