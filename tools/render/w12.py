"""12 — Oceano: barriera corallina vista di fronte (camera prospettica), foschia blu con la distanza, raggi di sole,
caustiche vere (fotoni attraverso le onde), coralli cresciuti proceduralmente, pesci, tartaruga, medusa."""
import bpy, math, random
import numpy as np
from mathutils import Vector, Matrix
import zl
from zl import P, lin, smooth

D = 14.0                                      # distanza della camera
SUN = np.array([-.55, 1.0, .62]); SUN = SUN / np.linalg.norm(SUN)
rng = np.random.default_rng(12)
_G = np.random.default_rng(5).random((64, 64, 64)).astype(np.float32)


def stk(l, axis=0): return np.stack(np.broadcast_arrays(*l), axis)      # stack con broadcasting


def noise3(p, f, seed=0):
    """Rumore di valori 3D morbido, -1..1."""
    q = np.asarray(p, np.float64) * f + seed * np.array([7.13, 3.77, 9.41]); i = np.floor(q).astype(int); t = q - i; t = t * t * t * (t * (t * 6 - 15) + 10); r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[..., 0] if a else 1 - t[..., 0]) * (t[..., 1] if b else 1 - t[..., 1]) * (t[..., 2] if c else 1 - t[..., 2])
                r = r + w * _G[(i[..., 0] + a) % 64, (i[..., 1] + b) % 64, (i[..., 2] + c) % 64]
    return 2 * r - 1


def fbm3(p, f, n=4, seed=0): return sum(noise3(p, f * 2.03 ** k, seed + k) * .5 ** k for k in range(n))


# ---------------------------------------------------------------- mesh da numpy
class Geo:
    """Accumula superfici a griglia (tubi, lamine, sfere) in una sola mesh; 'tip' = 0 alla base, 1 in punta; 'Col' = colore."""
    def __init__(s): s.V, s.F, s.T, s.C, s.M, s.n = [], [], [], [], [], 0

    def grid(s, V, tip=None, col=None, close=False, mat=0):
        a, b = V.shape[:2]; i = np.arange(a * b).reshape(a, b); j = np.roll(i, -1, 1) if close else i[:, 1:]; i0 = i if close else i[:, :-1]
        F = stk([i0[:-1], j[:-1], j[1:], i0[1:]], -1).reshape(-1, 4)
        s.V.append(V.reshape(-1, 3)); s.F.append(F + s.n); s.M.append(np.full(len(F), mat)); s.n += a * b
        s.T.append(np.zeros(a * b) if tip is None else np.broadcast_to(tip, (a, b)).reshape(-1))
        s.C.append(np.ones((a * b, 3)) if col is None else np.broadcast_to(col, (a, b, 3)).reshape(-1, 3))

    def tube(s, pts, rad, sides=8, tip=(0, 1), cap=True, mat=0, col=None, flat=1.0):
        pts = np.asarray(pts, float); rad = np.broadcast_to(np.asarray(rad, float), (len(pts),)).copy(); t = np.gradient(pts, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; tp = np.linspace(tip[0], tip[1], len(pts))
        if cap:                                                                   # punta arrotondata
            e, r = t[-1], rad[-1]; pts = np.vstack([pts, pts[-1] + e * r * .6, pts[-1] + e * r * .95]); rad = np.append(rad, [r * .75, r * .05])
            t = np.vstack([t, e, e]); tp = np.append(tp, [tp[-1]] * 2)
        ref = np.array([0, 0, 1.]) if abs(t[0][2]) < .9 else np.array([1., 0, 0]); u = np.empty_like(t); u0 = np.cross(t[0], ref); u0 /= np.linalg.norm(u0)
        for k in range(len(t)): u0 = u0 - t[k] * (u0 @ t[k]); u0 /= np.linalg.norm(u0) + 1e-9; u[k] = u0
        w = np.cross(t, u); a = np.arange(sides) * 2 * math.pi / sides
        s.grid(pts[:, None] + rad[:, None, None] * (np.cos(a)[None, :, None] * u[:, None] + flat * np.sin(a)[None, :, None] * w[:, None]), tp[:, None], col, True, mat)

    def ball(s, c, r, n=8, tip=1, col=None, mat=0):
        th = np.linspace(.02, math.pi - .02, n)[:, None]; ph = np.arange(int(n * 1.6)) * 2 * math.pi / int(n * 1.6)
        s.grid(np.asarray(c) + np.asarray(r) * stk([np.sin(th) * np.cos(ph), np.cos(th) * np.ones_like(ph), np.sin(th) * np.sin(ph)], -1), tip, col, True, mat)

    def mesh(s, name, mats):
        V, F, T, C, M = (np.concatenate(k) for k in (s.V, s.F, s.T, s.C, s.M)); me = bpy.data.meshes.new(name)
        me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel())
        me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
        me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 4, dtype=np.int32))
        me.polygons.foreach_set('material_index', M.astype(np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); me.update()
        me.attributes.new('tip', 'FLOAT', 'POINT').data.foreach_set('value', T.astype(np.float32))
        me.attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[C, np.ones(len(C))].astype(np.float32).ravel())
        for m in mats: me.materials.append(m)
        return me


def put(me, loc, scale=1.0, rot=(0, 0, 0), color=(1, 1, 1), M=None):
    o = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(o)
    if M is not None: o.matrix_world = M
    else: o.location = loc; o.scale = (scale,) * 3 if np.isscalar(scale) else scale; o.rotation_euler = rot
    o.color = tuple(color[:3]) + (1,); return o


# ---------------------------------------------------------------- acqua, raggi, caustiche (immagini numpy)
def srgb(h): return np.array(lin(h)[:3])


def noise2(x, y, seed): return noise3(stk([x, y, np.full_like(x, .37)], -1), 1.0, seed)


def water_image(n=900):
    """Colore dell'acqua dietro ogni punto dello schermo: gradiente, chiarore del sole, raggi."""
    g = (np.arange(n) + .5) / n * 1000; X, Y = np.meshgrid(g, g)
    y = np.clip((Y - 30) / 900, 0, 1)[..., None]; a, b, c = srgb('#2f93cf'), srgb('#0d5fa5'), srgb('#083f78')
    col = np.where(y < .5, a + (b - a) * smooth(0, .5, y), b + (c - b) * smooth(.5, 1, y))
    sx, sy = 340., -90.; r = np.hypot((X - sx) * .85, Y - sy)
    glow = np.exp(-r / 170) * 1.1 + .20 * np.exp(-(r / 430) ** 2)
    th = np.arctan2(X - sx + 30, Y + 520)                                          # i raggi partono da un punto lontano sopra la scena
    ray = np.zeros_like(X)
    for f, am, sd in ((11, .50, 1), (27, .42, 2), (61, .26, 3), (140, .12, 4)): ray += am * noise2(th * f, Y * .0007 + sd * 3.3, sd)
    ray = np.clip(ray * 1.25 + .30, 0, 1.2) ** 1.8 * np.exp(-np.clip(Y - 40, 0, None) / 480) * np.exp(-((X - 390 - .20 * Y) / 310) ** 2)
    col = col + glow[..., None] * np.array([.16, .40, .46]) + ray[..., None] * np.array([.09, .25, .31]) * .80
    q = np.hypot((X - 606) / 150, (Y - 386) / 118) + .22 * noise2(X * .012, Y * .012, 7); dk = (np.exp(-q ** 2) * .72)[..., None]      # acqua profonda verde-petrolio (lì nasce il plancton)
    col = col * (1 - dk) + srgb('#063b50') * dk
    k = smooth(330, 500, np.hypot(X - 500, Y - 500))[..., None] * .68
    return col * (1 - k) + srgb('#0b4f8a') * k


def caustic_image(n=512, m=1400):
    """Fotoni rifratti da una superficie ondosa periodica → istogramma: le vere linee di luce sul fondale."""
    g = (np.arange(m) + .5) / m; X, Y = np.meshgrid(g, g); gx = np.zeros_like(X); gy = np.zeros_like(X); r = np.random.default_rng(8)
    for _ in range(46):
        kx, ky = r.integers(-9, 10, 2); k = math.hypot(kx, ky)
        if k < 1.5: continue
        ph, am = r.uniform(0, 2 * math.pi), 1 / k ** 1.25; c = np.cos(2 * math.pi * (kx * X + ky * Y) + ph) * am; gx += c * kx; gy += c * ky
    f = .0042; x = ((X + f * gx) % 1 * n).astype(int); y = ((Y + f * gy) % 1 * n).astype(int)
    h = np.bincount(y.ravel() * n + x.ravel(), minlength=n * n).reshape(n, n) / (m / n) ** 2
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(h, 1.1, mode='wrap'), 0, 6)


def to_image(name, a):
    a = np.asarray(a, np.float32); a = np.dstack([a] * 3) if a.ndim == 2 else a; h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True, alpha=False); im.colorspace_settings.name = 'Non-Color'
    im.pixels.foreach_set(np.dstack([a, np.ones((h, w), np.float32)])[::-1].ravel()); im.update(); return im


# ---------------------------------------------------------------- materiali
class N:
    """Scorciatoia per scrivere i nodi."""
    def __init__(s, nt): s.nt = nt
    def _set(s, i, v):
        if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, i)
        elif v is not None: i.default_value = lin(v) if isinstance(v, str) else v
    def new(s, t, _p=None, **k):
        n = s.nt.nodes.new('ShaderNode' + t)
        for a, v in (_p or {}).items(): setattr(n, a, v)
        for a, v in k.items(): s._set(n.inputs[a.replace('_', ' ')], v)
        return n
    def m(s, op, a, b=None, c=None, clamp=False):
        n = s.nt.nodes.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, v in zip(n.inputs, (a, b, c)): s._set(i, v)
        return n.outputs[0]
    def v(s, op, a, b=None, scale=None):
        n = s.nt.nodes.new('ShaderNodeVectorMath'); n.operation = op; s._set(n.inputs[0], a); s._set(n.inputs[1], b)
        if scale is not None: s._set(n.inputs['Scale'], scale)
        return n.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH') else 'Vector']
    def mix(s, f, a, b, mode='MIX'):
        n = s.nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode; s._set(n.inputs[0], f); s._set(n.inputs[6], a); s._set(n.inputs[7], b); return n.outputs[2]
    def rng(s, x, a, b, c=0.0, d=1.0):
        n = s.nt.nodes.new('ShaderNodeMapRange'); n.interpolation_type = 'SMOOTHSTEP'
        for i, v in zip(n.inputs[:5], (x, a, b, c, d)): s._set(i, v)
        return n.outputs[0]
    def noise(s, vec, scale, detail=4, rough=.55, dist=0.0): return s.new('TexNoise', Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist).outputs[0]
    def vor(s, vec, scale, feature='F1', rnd=1.0): return s.new('TexVoronoi', dict(feature=feature), Vector=vec, Scale=scale, Randomness=rnd)
    def attr(s, name): return s.new('Attribute', dict(attribute_name=name))
    def img(s, im, vec, ext='REPEAT'): return s.new('TexImage', dict(image=im, extension=ext), Vector=vec).outputs[0]


IM = {}


def sea(name, body, rough=.6, bump=None, haze=True, caust=1.0, spec=.35, sss=0.0, alpha=None, emit=None, trans=None, coat=0.0, metal=0.0, k=.080):
    """Materiale immerso: body(n) → colore; aggiunge caustiche, assorbimento del rosso e foschia blu con la distanza."""
    m, b = zl.material(name, rough=rough, coat=coat, metal=metal); nt = m.node_tree; n = N(nt); out = next(x for x in nt.nodes if x.type == 'OUTPUT_MATERIAL')
    geo = n.new('NewGeometry'); pos = geo.outputs['Position']; sp = n.new('SeparateXYZ', Vector=pos)
    col = body(n); d = n.m('MAXIMUM', n.m('SUBTRACT', 2.6, sp.outputs[2]), 0)
    if caust:                                                                     # luce concentrata dalle onde, proiettata lungo il sole
        px = n.m('SUBTRACT', sp.outputs[0], n.m('MULTIPLY', sp.outputs[1], SUN[0] / SUN[1])); pz = n.m('SUBTRACT', sp.outputs[2], n.m('MULTIPLY', sp.outputs[1], SUN[2] / SUN[1]))
        cv = n.new('CombineXYZ', X=n.m('MULTIPLY', px, .30), Y=n.m('MULTIPLY', pz, .30)); c = n.new('SeparateColor', Color=n.img(IM['caustic'], cv.outputs[0])).outputs[0]
        up = n.rng(n.v('DOT_PRODUCT', geo.outputs['Normal'], tuple(SUN)), .0, .8)
        col = n.mix(1.0, col, n.new('CombineColor', **{a: n.m('ADD', .72, n.m('MULTIPLY', n.m('SUBTRACT', c, .55), n.m('MULTIPLY', up, .62 * caust * w))) for a, w in (('Red', .8), ('Green', 1), ('Blue', .95))}).outputs[0], 'MULTIPLY')
    red = n.m('EXPONENT', n.m('MULTIPLY', d, -.055)); col = n.mix(1.0, col, n.new('CombineColor', Red=red, Green=1.0, Blue=1.0).outputs[0], 'MULTIPLY')
    nt.links.new(col, b.inputs['Base Color']); b.inputs['Specular IOR Level'].default_value = spec
    if sss: b.inputs['Subsurface Weight'].default_value = sss; b.inputs['Subsurface Scale'].default_value = .06; b.inputs['Subsurface Radius'].default_value = (1, .5, .3)
    if bump:
        h, st, ds = bump(n); nt.links.new(n.new('Bump', Height=h, Strength=st, Distance=ds).outputs[0], b.inputs['Normal'])
    if emit: c, e = emit(n); n._set(b.inputs['Emission Color'], c); n._set(b.inputs['Emission Strength'], e)
    sh = b.outputs[0]
    if trans is not None:                                                         # tessuti sottili: luce attraverso
        tr = n.new('BsdfTranslucent', Color=col); mx = n.new('MixShader', Fac=trans); nt.links.new(sh, mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); sh = mx.outputs[0]
    if haze:
        q = n.m('DIVIDE', D / 10, n.m('SUBTRACT', D, sp.outputs[2])); sx, sy = n.m('MULTIPLY', sp.outputs[0], q), n.m('MULTIPLY', sp.outputs[1], q)
        uv = n.new('CombineXYZ', X=n.m('ADD', sx, .5), Y=n.m('ADD', sy, .5)).outputs[0]; wc = n.img(IM['water'], uv, 'EXTEND')
        f = n.m('SUBTRACT', 1, n.m('EXPONENT', n.m('MULTIPLY', d, -k)))
        rr = n.m('SQRT', n.m('ADD', n.m('MULTIPLY', sx, sx), n.m('MULTIPLY', sy, sy))); f = n.m('SUBTRACT', 1, n.m('MULTIPLY', n.m('SUBTRACT', 1, f), n.rng(rr, .31, .50, 1, .03)))
        em = n.new('Emission', Color=wc, Strength=1.0); mx = n.new('MixShader', Fac=f); nt.links.new(sh, mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); sh = mx.outputs[0]
    if alpha:
        a = alpha(n); tr = n.new('BsdfTransparent'); mx = n.new('MixShader', Fac=a); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    nt.links.new(sh, out.inputs[0]); m.cycles.emission_sampling = 'NONE'; return m          # la foschia emette ma non è una lampada: molto più veloce


def coral_mat(name, base, tipc, polyp=60, vary=.25, rough=.75, sss=0, trans=None, bump=.6, bd=.012):
    """Corallo: colore dalla base alla punta (attributo tip), colore dell'oggetto, polipi come rilievo fine."""
    def body(n):
        o = n.new('TexCoord').outputs['Object']; t = n.attr('tip').outputs['Factor']; oi = n.new('ObjectInfo')
        c = n.mix(n.rng(t, .55, 1.0), n.mix(n.rng(n.noise(o, 3), .35, .7), base, tipc), tipc); c = n.mix(n.rng(t, .5, 0, 0, .55), c, '#2c2a22')
        c = n.mix(n.rng(n.vor(o, polyp).outputs['Distance'], .15, .5, .0, .35), c, '#ffffff') if vary else c
        c = n.mix(1.0, c, oi.outputs['Color'], 'MULTIPLY')
        return n.new('HueSaturation', Hue=n.m('ADD', .5, n.m('MULTIPLY', n.m('SUBTRACT', oi.outputs['Random'], .5), .05)), Saturation=1.0, Value=n.m('ADD', .8, n.m('MULTIPLY', oi.outputs['Random'], .45)), Color=c).outputs[0]
    def bp(n):
        o = n.new('TexCoord').outputs['Object']; return n.m('ADD', n.vor(o, polyp).outputs['Distance'], n.m('MULTIPLY', n.noise(o, polyp * .35), .8)), bump, bd
    return sea(name, body, rough, bp, sss=sss, trans=trans)


# ---------------------------------------------------------------- coralli (crescita procedurale)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)


def branch(g, r, p, d, rad, length, depth, up=.35, spread=.8, sides=8, kids=(2, 4), seg=6, total=None, shrink=.72, wig=.18):
    """Ramo ricorsivo tipo Acropora: si piega verso la luce, si divide, si assottiglia."""
    total = total or depth; pts = [np.array(p, float)]; d = unit(d)
    for _ in range(seg): d = unit(d + r.normal(0, wig, 3) + np.array([0, up, 0]) * .5); pts.append(pts[-1] + d * length / seg)
    t0, t1 = 1 - depth / total, 1 - (depth - 1) / total
    g.tube(pts, np.linspace(rad, rad * shrink, seg + 1), sides, (t0, t1), cap=True)
    if depth <= 1: return
    for k in range(r.integers(*kids) + (depth == total)):
        i = r.integers(seg // 2, seg + 1) if k else seg; a = unit(np.cross(d, r.normal(0, 1, 3))); nd = unit(d * (1 - .5 * spread) + a * spread)
        branch(g, r, pts[i], nd, rad * shrink * r.uniform(.8, 1), length * r.uniform(.62, .92), depth - 1, up, spread, sides, kids, seg, total, shrink, wig)


def staghorn(seed, depth=5):
    r = np.random.default_rng(seed); g = Geo()
    for k in range(7):
        a = k * 2.4 + r.uniform(-.3, .3); branch(g, r, (.10 * math.cos(a), -.05, .10 * math.sin(a)), (math.cos(a) * .9, .8, math.sin(a) * .9), .050, .36, depth, .30, .75, 7)
    return g


def bushy(seed):
    """Pocillopora: cupola fitta di rametti tozzi."""
    r = np.random.default_rng(seed); g = Geo()
    for i in range(110):
        y = 1 - (i + .5) / 110 * 1.05; a = i * 2.39996; q = math.sqrt(max(0, 1 - y * y)); d = unit(np.array([q * math.cos(a), y + .12, q * math.sin(a)]) + r.normal(0, .08, 3)); L = .46 * r.uniform(.88, 1.1)
        p = d * L * .35; s = [p + d * L * .65 * t + r.normal(0, .010, 3) for t in (0, .33, .66, 1)]; g.tube(s, (.034, .038, .044, .050), 7, (0, .8))
        for _ in range(3): e = unit(d + r.normal(0, .55, 3)); g.tube([s[2], s[2] + e * .07, s[2] + e * .13], (.030, .034, .036), 7, (.5, 1))
    return g


def table(seed):
    """Acropora a tavola: lamina orizzontale coperta di centinaia di rametti verticali."""
    r = np.random.default_rng(seed); g = Geo(); a = np.linspace(0, 2 * math.pi, 49)[:-1]; edge = 1 + .16 * np.sin(a * 3 + r.uniform(0, 6)) + .09 * np.sin(a * 7 + r.uniform(0, 6))
    prof = [(.05, -.55, .5), (.09, -.35, .5), (.20, -.17, .7), (.55, -.07, 1), (.97, -.015, 1), (1.0, .01, 1), (.96, .025, 1), (.5, 0, 1), (.02, -.02, 1)]
    g.grid(stk([stk([q * np.cos(a) * (1 + (edge - 1) * w), np.full_like(a, y), q * np.sin(a) * (1 + (edge - 1) * w)], -1) for q, y, w in prof]), .25, None, True)
    for i in range(950):
        q = math.sqrt((i + .5) / 950); b = i * 2.39996 + r.normal(0, .05); e = 1 + .16 * math.sin(b * 3) * 0 + (np.interp(b % (2 * math.pi), np.append(a, 2 * math.pi), np.append(edge, edge[0])) - 1)
        x, z = q * math.cos(b) * e, q * math.sin(b) * e; h = r.uniform(.06, .12) * (1.1 - .45 * q); o = np.array([math.cos(b), 0, math.sin(b)]) * (.12 + .75 * q ** 3)
        p = np.array([x, -.02, z]); d1 = unit(np.array([0, 1, 0]) + o + r.normal(0, .16, 3)); g.tube([p, p + d1 * h * .55, p + unit(d1 + [0, .3, 0]) * h], (.021, .017, .011), 5, (.2, 1))
    return g


def labyrinth(n=512, f=26, seed=1):
    """Rumore a banda stretta: meandri identici a quelli del corallo cervello."""
    r = np.random.default_rng(seed); k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n)); a = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((k - f) / 2.6) ** 2)).real
    a = a / a.std(); return np.tanh(a * 2.2)


def dome(seed, f=26, amp=.022, lump=.10, flat=.78, na=300, nt=150, pits=False):
    """Colonia massiccia (cervello, Porites): cupola con rilievo vero."""
    from scipy.ndimage import map_coordinates
    L = labyrinth(512, f, seed); g = Geo(); th = np.linspace(.001, 1.95, nt)[:, None]; ph = np.arange(na) * 2 * math.pi / na
    V = stk([np.sin(th) * np.cos(ph), np.cos(th) * np.ones_like(ph), np.sin(th) * np.sin(ph)], -1); u, v = 256 + th * np.cos(ph) * 118, 256 + th * np.sin(ph) * 118
    h = map_coordinates(L, [v % 512, u % 512], order=1, mode='wrap')
    if pits: h = -np.abs(h) * .6
    R = 1 + lump * fbm3(V, 1.6, 3, seed) + amp * h; g.grid(V * R[..., None] * [1, flat, 1], .5 + .5 * h, None, True); return g


def fan(seed, natt=1600):
    """Gorgonia: colonizzazione dello spazio in 2D, rami sempre più fini (legge di Leonardo)."""
    r = np.random.default_rng(seed); A = r.uniform(-1, 1, (natt * 2, 2)); A = A[(A[:, 0] ** 2 + A[:, 1] ** 2) < 1][:natt] * [.78, .72] + [0, .82]
    P_ = [np.array([0., 0.])]; par = [-1]; step = .029
    for k in range(4): P_.append(P_[-1] + [r.normal(0, .004), step]); par.append(k)
    for it in range(160):
        if not len(A): break
        Q = np.array(P_); d = np.linalg.norm(A[:, None] - Q[None], axis=2); near = d.argmin(1); dm = d.min(1); dirs = {}
        for i, j in enumerate(near): dirs.setdefault(j, []).append((A[i] - Q[j]) / (dm[i] + 1e-9))
        for j, v in dirs.items():
            v = np.mean(v, 0) + r.normal(0, .12, 2); q = Q[j] + v / (np.linalg.norm(v) + 1e-9) * step
            if np.min(np.linalg.norm(Q - q, axis=1)) > step * .45: P_.append(q); par.append(j)
        A = A[np.min(np.linalg.norm(A[:, None] - np.array(P_)[None], axis=2), 1) > .036]
        if len(P_) > 5200: break
    n = len(P_); w = np.ones(n) * .3; ch = [[] for _ in range(n)]
    for i in range(n - 1, 0, -1): w[par[i]] += w[i]; ch[par[i]].append(i)
    rad = .0068 * w ** .30; g = Geo(); Q = np.array(P_); z = .07 * noise3(np.c_[Q * 1.6, np.zeros(n)], 1.3, seed) + .015 * noise3(np.c_[Q * 1.6, np.zeros(n)], 7, seed); Q3 = np.c_[Q, z]; st = [(0, None)]
    while st:                                                                     # catene di segmenti → tubi continui
        i, p = st.pop(); c = [i] if p is None else [p, i]
        while ch[c[-1]]:
            k = sorted(ch[c[-1]], key=lambda q: -w[q]); st += [(q, c[-1]) for q in k[1:]]; c.append(k[0])
        if len(c) > 1: g.tube(Q3[c], rad[c], 5, (.3, 1))
    return g


def sponge(seed):
    r = np.random.default_rng(seed); g = Geo(); a = np.arange(26) * 2 * math.pi / 26
    for k in range(8):
        b = k * 2.4; o = np.array([.17 * math.cos(b) * (k > 0), 0, .17 * math.sin(b) * (k > 0)]); H = r.uniform(.45, 1.0) * (1.1 if k == 0 else .9); R = r.uniform(.075, .105); lean = np.array([math.cos(b) * .18, 0, math.sin(b) * .18]) * (k > 0) + r.normal(0, .04, 3) * [1, 0, 1]; rows = []; tp = []
        for t, q in [(0, .7), (.15, .85), (.3, .95), (.45, .92), (.6, 1.0), (.75, 1.05), (.88, 1.1), (.96, 1.12), (1, 1.04), (.99, .90), (.94, .80), (.8, .74), (.55, .68)]:
            c = o + np.array([0, H * t, 0]) + lean * H * t * t; w = R * q * (1 + .07 * np.sin(a * 8 + k) + .06 * noise3(np.c_[np.cos(a) + k, np.full(26, t * 5), np.sin(a)], 1.7, seed)); rows.append(c + stk([w * np.cos(a), np.zeros(26), w * np.sin(a)], -1)); tp.append(t if len(tp) < 9 else .12)
        g.grid(np.array(rows), np.array(tp)[:, None], None, True)
    return g


def soft(seed):
    """Corallo molle (Dendronephthya): fusto traslucido e grappoli di polipi."""
    r = np.random.default_rng(seed); g = Geo()
    def rec(p, d, rad, L, k):
        q = [np.array(p)]; d = unit(d)
        for _ in range(4): d = unit(d + r.normal(0, .16, 3) + [0, .12, 0]); q.append(q[-1] + d * L / 4)
        g.tube(q, np.linspace(rad, rad * .75, 5), 8, (0, .3), col=(1, .80, .80))
        if k == 0:
            for _ in range(26): e = unit(r.normal(0, 1, 3) + d * .5); g.ball(q[-1] + e * r.uniform(.022, .050), r.uniform(.009, .015), 5, r.uniform(.6, 1), (.95, .10, .13))
            return
        for j in range(4 if k > 1 else 5): e = unit(d * .55 + r.normal(0, .62, 3) + [0, .15, 0]); rec(q[r.integers(2, 5)], e, rad * .62, L * r.uniform(.55, .75), k - 1)
    rec((0, -.05, 0), (0, 1, 0), .085, .42, 3); return g


def anemone(seed, n=420):
    r = np.random.default_rng(seed); g = Geo(); g.ball((0, -.10, 0), (.36, .22, .36), 14, .0)
    for i in range(n):
        q = math.sqrt((i + .5) / n); a = i * 2.39996; p = np.array([q * .36 * math.cos(a), .10 - .20 * q ** 3, q * .36 * math.sin(a)]); d = unit([q * 1.1 * math.cos(a), 1.05 - .75 * q * q, q * 1.1 * math.sin(a)]); L = r.uniform(.22, .37); pts = [p]
        for k in range(7): sw = .55 * np.array([math.sin(3 * p[0] + 1.0), .2, math.cos(4 * p[2])]) + r.normal(0, .10, 3); d = unit(d + sw * .35); pts.append(pts[-1] + d * L / 7)
        g.tube(pts, (.0135, .0135, .013, .0125, .012, .0118, .0125, .0150), 7, (0, 1))
    return g


def lettuce(seed):
    """Corallo a foglie (Turbinaria/Montipora): lamine arricciate in rosetta."""
    r = np.random.default_rng(seed); g = Geo()
    for k in range(11):
        a0, w, R, el = k * 2.4, r.uniform(1.0, 1.7), r.uniform(.42, .72), r.uniform(.35, 1.0); s = np.linspace(0, 1, 16)[:, None]; b = np.linspace(-w, w, 60); q = s * R * (1 + .10 * np.sin(b * 5 + k) + .05 * np.sin(b * 13)) * np.clip(1.12 - (np.abs(b) / w) ** 6, 0, 1); lift = el * s ** 1.4 * R + .05 * s ** 2 * np.sin(b * 11 + k)
        T = stk([q * np.cos(a0 + b), lift - .02, q * np.sin(a0 + b)], -1); U = T - np.array([0, .022, 0]) * (1 - .55 * s)[..., None]; g.grid(np.concatenate([T, U[::-1]]), np.concatenate([s, s[::-1]]) * np.ones(60))
    return g


# ---------------------------------------------------------------- fondale
def ground(x, z):
    """Altezza della scogliera: sale verso il fondo, due dossi ai lati, un canale di sabbia, poi il blu."""
    x, z = np.asarray(x, float), np.asarray(z, float); p = stk([x, np.zeros_like(x), z], -1)
    y = -3.45 - .17 * np.clip(z, -7, 3) - .22 * np.clip(np.abs(x) - 4.2, 0, 9) ** 1.7 - .30 * np.clip(-z - 7.5, 0, 9) ** 1.5
    y = y + 1.75 * np.exp(-((x + 3.1) / 1.35) ** 2 - ((z + 2.9) / 1.6) ** 2) + 1.05 * np.exp(-((x - 3.2) / 1.2) ** 2 - ((z + 3.2) / 1.6) ** 2)
    y = y + smooth(-7.5, -10, z) * (1.0 * fbm3(p, .9, 3, 30) + .5 * np.abs(fbm3(p, 2.1, 2, 31)))
    y = y + 3.9 * np.exp(-np.abs((x + 5.6) / 2.0) ** 3 - ((z + 11) / 2.2) ** 2) + 3.3 * np.exp(-np.abs((x - 6.0) / 1.7) ** 3 - ((z + 12) / 2.2) ** 2) + 2.3 * np.exp(-np.abs((x - 1.2) / 2.4) ** 3 - ((z + 13) / 2) ** 2) + .30 * np.exp(-((x + .2) / 1.3) ** 2 - ((z + 4.6) / 1.5) ** 2)
    chan = np.exp(-((x - .55 - .35 * np.sin(z * .8)) / .62) ** 2) * smooth(-5, -2, z); rough = 1 - .9 * chan
    return y - .16 * chan + rough * (.30 * fbm3(p, .75, 3, 3) + .16 * np.abs(fbm3(p, 2.3, 3, 9)) + .045 * fbm3(p, 7, 3, 4)) + (1 - rough) * .012 * np.sin(z * 9 + 2 * np.sin(x * 2) + x * 3), chan


def build_ground():
    x = np.linspace(-9, 9, 380); z = np.r_[np.linspace(-15, -5, 110), np.linspace(-4.95, 3.4, 270)]; X, Z = np.meshgrid(x, z); Y, c = ground(X, Z); p = stk([X, Y, Z], -1); g = Geo(); g.grid(p[::-1], c[::-1])
    def body(n):
        o = n.new('NewGeometry').outputs['Position']; s = n.attr('tip').outputs['Factor']; a = n.noise(o, 1.9, 5, .6); b = n.noise(o, 6.5, 5, .65); c = n.noise(o, 3.1, 4, .6, .8)
        r = n.mix(n.rng(a, .38, .62), '#5b4a3a', '#6d6440'); r = n.mix(n.rng(b, .52, .66), r, '#9a5a78'); r = n.mix(n.rng(c, .56, .66), r, '#4d5a2c'); r = n.mix(n.rng(n.vor(o, 15).outputs['Distance'], .10, .32, .75, 0), r, '#c79aa0'); r = n.mix(n.rng(n.noise(o, 26, 3), .56, .74, 0, .8), r, '#d8cbb4'); r = n.mix(n.rng(b, .42, .28, 0, .7), r, '#241f1c')
        sand = n.mix(n.rng(n.noise(o, 60, 2), .3, .7), '#cbbb98', '#efe3c6'); return n.mix(n.rng(n.m('ADD', s, n.m('MULTIPLY', n.m('SUBTRACT', b, .5), .5)), .42, .66), r, sand)
    def bp(n): o = n.new('NewGeometry').outputs['Position']; return n.m('ADD', n.noise(o, 11, 7, .7), n.m('MULTIPLY', n.vor(o, 24).outputs['Distance'], .35)), .9, .05
    put(g.mesh('ground', [sea('ground', body, .85, bp)]), (0, 0, 0))


def gy(x, z): return float(ground(x, z)[0])


def build_reef():
    r = random.Random(4)
    tan, pink, blue, green, cream, plum = '#a5803f', '#d0688c', '#5f78c8', '#7f9a45', '#d9c190', '#7d4aa8'
    M = dict(stag=coral_mat('stag', '#8a6a38', '#f3e3c0', 75), table=coral_mat('table', '#6a5a34', '#b7a86c', 70), bush=coral_mat('bush', '#b9577a', '#ffd3dc', 60, bump=.9),
             brain=coral_mat('brain', '#3f5a2a', '#c9b46a', 90, bump=.4), por=coral_mat('por', '#a5863c', '#d8c070', 55), fan=coral_mat('fan', '#7a2a86', '#c86ad0', 90, 0), sponge=coral_mat('sponge', '#7a4fc0', '#c3a0ee', 34, bump=.8, bd=.02), lettuce=coral_mat('lettuce', '#8f7f3a', '#d9d6a0', 60, trans=.2))
    def soft_body(n): o = n.new('ObjectInfo').outputs['Color']; return n.mix(n.rng(n.attr('tip').outputs['Factor'], .3, .6), n.mix(.7, o, '#e8cfc6'), o)
    M['soft'] = sea('soft', soft_body, .4, trans=.25)
    def an_body(n): t = n.attr('tip').outputs['Factor']; return n.mix(n.rng(t, .80, .95), n.mix(n.rng(t, 0, .8), '#8d7c38', '#e2d29a'), '#dba6d0')
    M['anem'] = sea('anem', an_body, .35, trans=.40)
    K = {}
    def lib(k, f, m, n=1): K[k] = [f(s).mesh(k + str(s), [M[m]]) for s in range(1, n + 1)]
    lib('stag', staghorn, 'stag', 2); lib('bush', bushy, 'bush', 2); lib('table', table, 'table', 2); lib('fan', fan, 'fan', 2); lib('sponge', sponge, 'sponge', 2); lib('soft', soft, 'soft', 2); lib('lettuce', lettuce, 'lettuce', 2)
    K['brain'] = [dome(3, 26).mesh('brain', [M['brain']])]; K['por'] = [dome(5, 60, .012, .22, .85, pits=True).mesh('por1', [M['por']]), dome(6, 60, .012, .3, .7, pits=True).mesh('por2', [M['por']])]; K['anem'] = [anemone(2).mesh('anem', [M['anem']])]
    COL = dict(stag=[(1, 1, 1), (.75, .8, 1.5), (1.1, .9, .6), (.8, 1.05, .8)], bush=[(1.15, .9, 1), (1.25, 1.6, .7), (1.2, 1.5, 1.2), (.85, .7, 1.5), (1.4, .8, .8)], table=[(.95, .80, .60), (.62, .78, .85), (1.0, .72, .55)], fan=[(1, 1, 1), (1.9, .9, .25), (1.8, .35, .4)], sponge=[(1, 1, 1), (2.0, 2.0, .28), (1.5, .7, .6)],
               soft=[(.72, .035, .06), (.85, .20, .03), (.78, .16, .30), (.36, .07, .42), (.80, .42, .05)], lettuce=[(1.25, 1.05, .7), (.8, 1.1, .8), (1.3, .75, 1.1)], brain=[(1, 1, 1), (1.2, 1.0, .9), (.7, .95, .9)], por=[(1.25, 1, .7), (.75, .95, .7), (1.0, .75, 1.3), (1.2, .8, .8)], anem=[(1, 1, 1)])
    done = []
    def plant(k, x, z, s, c=None, v=None, dy=0, tilt=.12, ry=None):
        y = gy(x, z) + dy; e = .15; nx = (gy(x - e, z) - gy(x + e, z)) / (2 * e); nz = (gy(x, z - e) - gy(x, z + e)) / (2 * e); t = .45
        R = Matrix.Rotation(math.atan2(nz * t, 1) + r.gauss(0, tilt), 4, 'X') @ Matrix.Rotation(-math.atan2(nx * t, 1) + r.gauss(0, tilt), 4, 'Z') @ Matrix.Rotation((r.uniform(-.75, .75) if k == 'fan' else r.uniform(0, 6.283)) if ry is None else ry, 4, 'Y')
        put(K[k][r.randrange(len(K[k])) if v is None else v], 0, M=Matrix.Translation((x, y, z)) @ R @ Matrix.Diagonal((s, s * r.uniform(.9, 1.1), s, 1)), color=c or r.choice(COL[k])); done.append((x, z, s * .5))
    # --- protagonisti, sistemati a mano
    plant('table', -2.75, -1.6, 1.25, (.86, .74, .58), 0, .42); plant('table', -1.35, -3.6, 1.0, (.62, .80, .88), 1, .5); plant('table', 3.2, -2.6, 1.0, (.95, .70, .55), 1, .45); plant('stag', -1.6, -.5, .95, (1.05, .95, .75), 0); plant('stag', 2.35, -.9, .85, (.72, .82, 1.6), 1)
    plant('brain', -.75, .55, .50, (1, 1, 1), 0, -.02); plant('brain', 1.95, .55, .36, (1.25, 1, .9), 0); plant('por', -2.9, .2, .62, (1, 1, 1), 0); plant('por', 1.2, -3.0, .85, (.75, .95, .7), 1); plant('por', 3.7, -.6, .6, (1.0, .8, 1.15), 0)
    plant('fan', -3.35, -.9, 1.25, (1, 1, 1), 0, -.05, .05, .35); plant('fan', 1.35, -1.9, 1.05, (1.9, .9, .25), 1, -.05, .05, -.3); plant('fan', 3.55, -1.6, 1.15, (1.8, .35, .4), 0, -.05, .05, -.5)
    plant('sponge', -.35, -1.2, .95, (1, 1, 1), 0, -.05); plant('sponge', 2.95, .1, .62, (2, 2, .28), 1, -.05); plant('soft', -2.05, .55, .62, (.72, .035, .06), 0); plant('soft', 1.55, -.35, .72, (.85, .20, .03), 1); plant('soft', .55, -1.6, .6, (.78, .16, .30), 0); plant('por', -.05, .15, .42, (.8, .7, 1.0), 0); plant('anem', -.05, .15, 1.05, None, 0, .40, .02); plant('lettuce', -1.35, .95, .62, (1, 1, 1), 0); plant('lettuce', 2.5, .95, .55, (.75, 1.05, .8), 1); plant('bush', -2.35, 1.15, .62, (1, 1, 1), 0); plant('bush', 1.35, 1.1, .55, (1.1, 1.35, 1.1), 1)
    # --- riempimento: centinaia di colonie, più piccole e fitte, mai nella sabbia
    kinds = ['bush'] * 6 + ['stag'] * 4 + ['por'] * 4 + ['lettuce'] * 3 + ['brain'] * 2 + ['table'] * 2 + ['soft'] * 5 + ['fan'] * 3 + ['sponge'] * 2
    for _ in range(5200):
        if len(done) > 620: break
        z = 2.6 - 11 * r.random() ** 1.25; x = r.uniform(-5.6, 5.6); s = r.uniform(.14, .34) + (.35 * r.random() ** 3) + .02 * max(0, -z)
        if float(ground(x, z)[1]) > .35 or any((x - a) ** 2 + (z - b) ** 2 < ((q + s * .5) * .72) ** 2 for a, b, q in done): continue
        k = r.choice(kinds); plant(k, x, z, s * (1.25 if k in ('fan', 'table') else 1), dy=-.03 + (.3 * s if k == 'table' else 0))
    for _ in range(150): k = r.choice(['por', 'table', 'stag', 'bush', 'fan', 'lettuce']); q = r.uniform(.5, 1.15); plant(k, r.uniform(-8, 8), r.uniform(-13.5, -8.2), q, dy=.35 * q if k == 'table' else -.05)


# ---------------------------------------------------------------- pesci
def curve(pts, s):
    from scipy.interpolate import PchipInterpolator
    x, y = zip(*pts); return PchipInterpolator(x, y)(s)


def fish(top, bot, wid, col, fin, tail=(.24, .24, .45), dorsal=(.24, .92, .11), anal=(.58, .92, .09), eye=(.115, .30, .033), iris=(.75, .62, .25), bend=.0, spike=0, pect=.17, ns=72, na=44):
    """Pesce: corpo in sezioni ellittiche dai profili dorsale/ventrale, pinne raggiate, occhi. Muso verso +x, lunghezza ~1.2."""
    g = Geo(); s = np.linspace(0, 1, ns) ** 1.15; a = np.arange(na) * 2 * math.pi / na; yt, yb, w = curve(top, s), curve(bot, s), curve(wid, s)
    sway = lambda q: bend * np.sin((q - .25) * 3.2) * np.clip(q, 0, 2) ** 1.6
    v = np.sin(a)[None] * np.ones((ns, 1)); S = s[:, None] * np.ones((1, na)); Y = (yt + yb)[:, None] / 2 + (yt - yb)[:, None] / 2 * v; Z = w[:, None] * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .85
    gill = np.exp(-((S - .245 - .035 * np.cos(v * 1.9)) / .008) ** 2) * (np.abs(v) < .82); mouth = np.exp(-((v + .12 + 1.5 * S) / .16) ** 2) * (S < .055)
    C = col(S, v) * (1 - .45 * gill - .65 * mouth)[..., None]; g.grid(stk([.5 - S, Y, Z * (1 - .05 * gill) + sway(S)], -1), S, C, True, 0)
    def sheet(V, c, u): g.grid(V, np.broadcast_to(u, V.shape[:2]), c, False, 1)
    def back(s0, s1, h, sg, prof):                                                # pinna dorsale (sg=1) o anale (-1)
        q = np.linspace(s0, s1, 34); t = np.linspace(0, 1, 7)[:, None]; base = curve(top if sg > 0 else bot, q); k = np.linspace(0, 1, 34); hh = h * curve(prof, k) * (1 - .07 * np.abs(np.sin(k * 40)))
        sheet(stk([.5 - q - .55 * t * hh, base - sg * .012 + sg * t * hh, .006 * np.sin(k * 9) * t + sway(q)], -1), fin(q[None] * np.ones((7, 1)), sg * (1 + t * np.ones(34))), t)
    back(*dorsal, 1, [(0, .15), (.10, .8), (.3, 1), (.7, .85), (.93, .75), (1, .1)]); back(*anal, -1, [(0, .2), (.18, 1), (.6, .8), (.93, .6), (1, .1)])
    if spike:                                                                      # filamento dorsale (idolo moresco)
        t = np.linspace(0, 1, 26)[:, None]; k = np.linspace(-1, 1, 5); wd = .085 * (1 - t) ** 1.8 + .004; y0 = float(curve(top, .34)); sheet(stk([.16 + k * wd - .75 * t ** 1.5, y0 - .02 + spike * t * (1 - .25 * t), 0 * k + 0 * t], -1), (.95, .95, .92), t)
    ln, sp, fk = tail; aa = np.linspace(-1, 1, 41); t = np.linspace(0, 1, 9)[:, None]; pd = float(yt[-1] - yb[-1]) / 2; ym = float(yt[-1] + yb[-1]) / 2
    X = .5 - .985 - t * ln * (1 - fk * (1 - np.abs(aa) ** 1.3)) * (1 - .02 * np.abs(np.sin(aa * 44))); Yq = ym + aa * (pd * (1 - t) + sp * t ** .9); sheet(stk([X, Yq, .012 * np.sin(aa * 7) * t + sway(.5 - X)], -1), fin(1.0 + .25 * t * np.ones(41), aa * np.ones((9, 1))), t)
    for sd in (1, -1):                                                            # pettorali e ventrali
        b = np.linspace(-.55, .75, 17); t = np.linspace(0, 1, 7)[:, None]; L = pect * (1 - .30 * np.abs(b - .1) ** 1.6); z0 = float(curve(wid, .31)); y0 = float(curve(top, .31) * .36 + curve(bot, .31) * .64)
        sheet(stk([.19 - t * L * np.cos(b) * .92, y0 + t * L * np.sin(b) * .8, sd * (z0 * .93 + t * L * .42)], -1), fin(.3 * np.ones((7, 17)), -.2 * np.ones((7, 17))), t)
        b = np.linspace(-.25, .35, 9); yb0 = float(curve(bot, .36)); sheet(stk([.14 - t * .15 * np.cos(b), yb0 * .93 - t * .13 * np.cos(b * 2) + t * .05 * b, sd * (.018 + .02 * t) + 0 * b], -1), fin(.36 * np.ones((7, 9)), -1.2 * np.ones((7, 9))), t)
        e, ev, er = eye; ye = float((curve(top, e) + curve(bot, e)) / 2 + (curve(top, e) - curve(bot, e)) / 2 * ev); ze = float(curve(wid, e)) * math.sqrt(1 - ev * ev) ** .85
        th = np.linspace(.01, 1.5, 14)[:, None]; ph = np.arange(24) * 2 * math.pi / 24; c = np.where(th < .62, 0, np.where(th < .72, 1.25, 1.0))[..., None] * np.array(iris) * np.where(th > 1.15, .35, 1)[..., None] * np.ones((1, 24, 1))
        g.grid(stk([.5 - e + er * np.sin(th) * np.cos(ph), ye + er * np.sin(th) * np.sin(ph), sd * (ze - er * .30 + er * .62 * np.cos(th) * np.ones_like(ph))], -1), 0, c, True, 2)
    return g


def lerp(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]


def bars(col, s, v, L):
    """Fasce verticali: (centro, metà larghezza, colore, curvatura)."""
    for c, w, k, cv in L: col = lerp(col, srgb(k), smooth(w + .012, w - .012, np.abs(s - c - cv * v * v)))
    return col


def species():
    base = lambda s, h: np.ones(np.shape(s) + (3,)) * srgb(h); cs = lambda c, v, d=.55, l=.35: lerp(lerp(c, c * d, smooth(.25, .95, v)), c * .5 + np.array([.5, .55, .6]) * .6, smooth(-.35, -1, v) * l)
    slim = dict(top=[(0, 0), (.06, .055), (.2, .115), (.4, .145), (.65, .115), (.88, .05), (1, .042)], bot=[(0, -.012), (.06, -.05), (.2, -.105), (.42, -.14), (.65, -.105), (.88, -.045), (1, -.040)], wid=[(0, .008), (.06, .035), (.2, .065), (.4, .075), (.7, .05), (.9, .02), (1, .012)])
    deep = dict(top=[(0, -.02), (.05, .03), (.12, .12), (.25, .25), (.45, .30), (.7, .24), (.9, .075), (1, .055)], bot=[(0, -.045), (.05, -.075), (.12, -.13), (.25, -.23), (.45, -.29), (.7, -.23), (.9, -.075), (1, -.055)], wid=[(0, .008), (.06, .03), (.2, .062), (.4, .075), (.7, .05), (.9, .02), (1, .012)])
    oval = dict(top=[(0, 0), (.06, .075), (.18, .165), (.4, .21), (.65, .175), (.88, .07), (1, .058)], bot=[(0, -.02), (.06, -.07), (.18, -.155), (.42, -.205), (.65, -.17), (.88, -.07), (1, -.058)], wid=[(0, .008), (.06, .045), (.2, .085), (.4, .10), (.7, .065), (.9, .028), (1, .016)])
    F = {}
    def anth(s, v): return cs(lerp(base(s, '#ff7a2a'), srgb('#ffb35a'), smooth(.1, -.7, v)) , v, .8, .15) * 1.0 + (np.exp(-((v + .15 + .5 * (s - .12)) / .10) ** 2) * (s < .30))[..., None] * (srgb('#c04ad0') - srgb('#ff7a2a')) * .7
    F['anthias'] = [fish(**slim, col=anth, fin=lambda s, v: lerp(base(s, '#ff8a3a'), srgb('#d85ad0'), smooth(1.05, 1.25, s)), tail=(.34, .20, .72), dorsal=(.22, .9, .13), iris=(.9, .45, .7), bend=b) for b in (.05, -.05)]
    def fus(s, v): c = lerp(base(s, '#3f86d8'), srgb('#cfe4f2'), smooth(.15, -.55, v)); c = lerp(c, srgb('#f2c81e'), smooth(.0, .22, v - .95 + s * 1.25)); return lerp(c, srgb('#123a70'), np.exp(-((v - .1) / .06) ** 2) * .4)
    F['fusilier'] = [fish(**slim, col=fus, fin=lambda s, v: lerp(base(s, '#a8c8e0'), srgb('#f5cc20'), smooth(.8, 1, s)), tail=(.27, .19, .66), bend=b, ns=60, na=36) for b in (.05, -.05, .0)]
    F['tang'] = [fish(**deep, col=lambda s, v: cs(base(s, '#fcc80f'), v, .70, .08), fin=lambda s, v: base(s, '#ffd83a'), tail=(.20, .20, .25), dorsal=(.18, .93, .15), anal=(.42, .93, .13), iris=(.5, .35, .1), bend=.03)]
    def blue(s, v):
        c = base(s, '#1a49c4'); m = smooth(.10, -.02, np.abs(v - .42 - .25 * np.sin((s - .2) * 3.2)) - .20) * smooth(.10, .16, s) * smooth(.99, .92, s); hole = np.exp(-(((s - .42) / .13) ** 2 + ((v - .30) / .22) ** 2) ** 2); c = lerp(c, srgb('#0a1024'), m * (1 - hole)); return lerp(c, srgb('#ffd52a'), smooth(.12, 0, np.abs(v)) * smooth(.80, .95, s))
    F['blue'] = [fish(**oval, col=blue, fin=lambda s, v: lerp(base(s, '#1a48c8'), srgb('#ffd52a'), smooth(1.0, 1.03, s) * smooth(.85, .7, np.abs(v))), tail=(.21, .19, .22), iris=(.2, .25, .5), bend=-.05)]
    def btf(s, v): c = cs(lerp(base(s, '#efe8d2'), srgb('#f6b414'), smooth(.38, .74, s + .16 * v)), v, .72, .05); d = np.abs(((s * 8 + v * 1.7) % 1) - .5); c = lerp(c, srgb('#55503f'), smooth(.17, .08, d) * smooth(.70, .5, s) * smooth(.18, .26, s) * .75); return bars(c, s, v, [(.12, .032, '#14120e', .02), (.955, .014, '#14120e', 0)])
    F['butterfly'] = [fish(**deep, col=btf, fin=lambda s, v: lerp(base(s, '#ffcf30'), srgb('#fff0b0'), smooth(1.05, 1.2, s)), tail=(.17, .16, .06), ns=150, na=96, dorsal=(.22, .95, .12), anal=(.50, .95, .12), eye=(.12, .25, .034), iris=(.1, .08, .06), bend=b) for b in (.03, -.04)]
    def idol(s, v): c = cs(lerp(base(s, '#efe9d4'), srgb('#f5c92e'), smooth(.45, .62, s)), v, .75, .05); return bars(c, s, v, [(.22, .085, '#0d0d10', .03), (.76, .085, '#0d0d10', .03), (.035, .015, '#e88a20', 0), (.885, .02, '#ffd640', 0)])
    F['idol'] = [fish(**deep, col=idol, fin=lambda s, v: lerp(bars(base(s, '#f6e9b0'), s, 0 * s, [(.76, .10, '#0d0d10', 0)]), srgb('#0d0d10'), smooth(.98, 1.04, s)), tail=(.14, .15, .12), dorsal=(.28, .95, .16), anal=(.45, .95, .18), spike=.75, iris=(.3, .15, .05), bend=.02)]
    def clown(s, v): return bars(cs(base(s, '#ff6a10'), v, .75, .1), s, v, [(.24, .060, '#0c0a0a', .02), (.24, .045, '#fbfbff', .02), (.56, .080, '#0c0a0a', -.03), (.56, .065, '#fbfbff', -.03), (.93, .045, '#0c0a0a', 0), (.93, .032, '#fbfbff', 0)])
    F['clown'] = [fish(**{**oval, 'wid': [(0, .02), (.06, .06), (.2, .11), (.4, .12), (.7, .08), (.9, .04), (1, .02)]}, col=clown, fin=lambda s, v: lerp(base(s, '#ff7a18'), srgb('#0c0a0a'), smooth(1.2, 1.25, s) + 0 * v), tail=(.19, .14, -.12), iris=(.8, .35, .08), bend=b, pect=.2) for b in (.06, -.05)]
    def parrot(s, v): c = cs(lerp(lerp(base(s, '#23a08c'), srgb('#d98a8a'), smooth(-.05, -.75, v) * .75), srgb('#2a78b8'), np.clip(.35 + noise3(stk([s * 30, v * 9, 0 * s], -1), 1.0, 3) * .7, 0, .6)), v, .6, .1); return lerp(c, srgb('#f0a060'), smooth(.12, .05, np.abs(v + .1)) * smooth(.25, .1, s))
    F['parrot'] = [fish(**{**oval, 'wid': [(0, .03), (.06, .065), (.2, .105), (.4, .115), (.7, .075), (.9, .04), (1, .02)]}, col=parrot, fin=lambda s, v: lerp(base(s, '#1f9ac0'), srgb('#e58ab0'), np.abs(np.sin(s * 40)) * .5), tail=(.22, .17, .15), eye=(.13, .42, .024), iris=(.9, .6, .2), bend=.05)]
    return F


def fish_mats():
    ci = lambda n: n.attr('Col').outputs['Color']
    def scale(n):
        o = n.new('Mapping', Vector=n.new('TexCoord').outputs['Object'], Scale=(1, 1.15, .3)).outputs[0]; return n.vor(o, 46, rnd=.35).outputs['Distance'], .22, .006
    def ray(n): x = n.attr('tip').outputs['Factor']; return n.mix(n.rng(x, .0, 1), ci(n), n.mix(.35, ci(n), '#ffffff'))
    def tint(n): return n.new('HueSaturation', Value=n.m('ADD', .85, n.m('MULTIPLY', n.new('ObjectInfo').outputs['Random'], .3)), Color=ci(n)).outputs[0]
    return [sea('fish', tint, .32, scale, spec=.6, coat=.25, caust=.6), sea('fin', ray, .4, trans=.45, caust=.3, alpha=lambda n: n.rng(n.attr('tip').outputs['Factor'], .3, 1.0, .96, .66)), sea('eye', ci, .05, spec=.8, coat=1, caust=0)]


def heading(yaw, pitch=0.0, roll=0.0): return Matrix.Rotation(math.radians(yaw), 4, 'Y') @ Matrix.Rotation(math.radians(pitch), 4, 'Z') @ Matrix.Rotation(math.radians(roll), 4, 'X')


def at(x, y, z):
    """Punto che SULLO SCHERMO cade in (x, y), alla profondità z."""
    q = (D - z) / D; return Vector(((x - 500) / 100 * q, (500 - y) / 100 * q, z))


def build_fish():
    r = random.Random(21); F = species(); ms = fish_mats(); K = {k: [g.mesh(k + str(i), ms) for i, g in enumerate(v)] for k, v in F.items()}
    def add(k, x, y, z, s, yaw, pitch=0, pos=None): put(K[k][r.randrange(len(K[k]))], 0, M=Matrix.Translation(pos or at(x, y, z)) @ heading(yaw, pitch, r.gauss(0, 5)) @ Matrix.Scale(s, 4))
    # banco di fucilieri: un nastro che serpeggia nella profondità
    C = np.array([(60, 575, -6.5), (180, 505, -5), (310, 480, -3.6), (440, 530, -2.8), (590, 568, -3.4), (730, 520, -5.0), (860, 430, -7.5)], float); from scipy.interpolate import CubicSpline
    cs = CubicSpline(np.linspace(0, 1, len(C)), C)
    for i in range(250):
        t = r.random(); p, d = cs(t), cs(t, 1); w = 30 * (1 - .4 * abs(t - .45)); x, y, z = p + [r.gauss(0, 14), r.gauss(0, w), r.gauss(0, .6)]
        if math.hypot(x - 600, y - 380) < 85: continue
        add('fusilier', x, y, z, r.uniform(.36, .46), math.degrees(-math.atan2(d[2] * 100, d[0])) * .55 + r.gauss(0, 9), math.degrees(math.atan2(-d[1], d[0])) + r.gauss(0, 6))
    # nuvola di anthias sopra i coralli
    for i in range(130):
        x, y = r.gauss(330, 105), r.gauss(622, 34); z = r.uniform(-3.4, .2)
        if x > 130: add('anthias', x, y - abs(r.gauss(0, 18)), z, r.uniform(.18, .27), r.choice([0, 180]) + r.gauss(0, 32), r.gauss(4, 14))
    for i in range(46): add('anthias', r.gauss(735, 60), r.gauss(655, 24), r.uniform(-3, -.6), r.uniform(.16, .24), r.choice([0, 180]) + r.gauss(0, 32), r.gauss(4, 14))
    # solisti
    for a in (('idol', 505, 610, .5, .62, 162, 4), ('idol', 452, 640, .1, .52, 170, -3), ('butterfly', 246, 560, 1.0, .56, 20, 3), ('butterfly', 192, 596, .6, .50, 14, -6), ('tang', 590, 668, .7, .50, 196, 5), ('tang', 642, 640, -.2, .44, 188, -4), ('tang', 838, 640, -.6, .42, 200, 2), ('blue', 392, 700, 1.1, .56, 12, -8), ('blue', 556, 735, 1.2, .46, 168, 6),
              ('parrot', 640, 712, .4, .95, 190, -10), ('parrot', 232, 690, -.9, .85, 8, -6), ('clown', 0, 0, 0, 0, 0, 0)):
        if a[4]: add(*a)
    return add


# ---------------------------------------------------------------- tartaruga verde
def turtle():
    g = Geo(); nr, na = 150, 420; q = np.linspace(.002, 1, nr)[:, None] ** .8; ph = np.arange(na) * 2 * math.pi / na; cx, sz = np.cos(ph), np.sin(ph)
    ox = .5 * np.sign(cx) * np.abs(cx) ** .95; oz = .405 * sz * (1 + .16 * cx - .10 * cx * cx); ser = 1 + .012 * np.abs(np.sin(ph * 12)) * (cx < .3)
    x, z = q * ox * ser, q * oz * ser; h = .235 * (1 - q ** 2.3) ** .75 * (1 + .06 * np.cos(ph)); h = h + .010 * np.exp(-((q - .93) / .05) ** 2)
    S = [(.405, 0), (.225, 0), (.03, 0), (-.165, 0), (-.345, 0)] + [(a, b * k) for k in (1, -1) for a, b in ((.30, .215), (.115, .255), (-.09, .245), (-.275, .175))]
    d = stk([np.hypot((x - a) * 1.0, (z - b) * (.92 if abs(b) > .01 else 1.12)) for a, b in S], -1); o = np.argsort(d, -1); d1, d2 = np.take_along_axis(d, o[..., :1], -1)[..., 0], np.take_along_axis(d, o[..., 1:2], -1)[..., 0]; idx = o[..., 0]
    e = d2 - d1; seg = np.abs(((ph / (2 * math.pi) * 24) % 1) - .5); marg = q > .865; e = np.where(marg, np.minimum((.5 - seg) * .11, (q - .865) * .45), np.minimum(e, (.865 - q) * .6)); idx = np.where(marg, 20 + (ph / (2 * math.pi) * 24).astype(int), idx)
    groove = np.exp(-(e / .0075) ** 2); X3 = stk([x, 0 * x, z], -1); cxs = np.array([s[0] for s in S] + [0] * 40); czs = np.array([s[1] for s in S] + [0] * 40)
    px, pz = x - (cxs[idx] - .085), z - czs[idx] * .86; th = np.arctan2(pz, px); rr = np.hypot(px, pz)                                    # striature a raggiera di ogni scuto
    st = noise3(stk([np.cos(th) * 5 + idx, np.sin(th) * 5, rr * 3], -1), 1.7, 2) * .6 + noise3(stk([np.cos(th) * 14 + idx, np.sin(th) * 14, rr * 5], -1), 1.6, 3) * .55 + .25 * fbm3(X3, 16, 3, 5)
    C = lerp(np.ones(x.shape + (3,)) * srgb('#463219'), srgb('#9a7038'), smooth(-.25, .75, st)); C = lerp(C, srgb('#271c10'), smooth(.1, .8, -st) * .8); C = lerp(C, srgb('#6f7440'), np.clip(.12 + fbm3(X3, 5, 3, 8) * .9, 0, .6)); C = lerp(C, srgb('#c9b684'), np.exp(-(e / .0045) ** 2) * .7)
    ring = .0016 * np.sin(e * 420) * np.exp(-e / .05); y = h - .010 * groove + .012 * smooth(0, .05, e) + ring + .003 * fbm3(X3, 14, 3, 6)
    g.grid(stk([x, y, z], -1)[:, ::-1], .5, C[:, ::-1], True, 0)
    yb = -.085 * (1 - q ** 3.2) + .0 * ph; g.grid(stk([x * .985, yb, z * .985], -1), .5, lerp(np.ones(x.shape + (3,)) * srgb('#e6d6a2'), srgb('#a8905a'), np.exp(-(e / .008) ** 2) * .7), True, 0)
    def loft(P0, top, bot, wid, L, tip0=.0):
        s = np.linspace(0, 1, 60); a = np.arange(40) * 2 * math.pi / 40; yt, yb, w = curve(top, s), curve(bot, s), curve(wid, s); v = np.sin(a)
        g.grid(stk([P0[0] - s[:, None] * L * np.ones(40), P0[1] + (yt + yb)[:, None] / 2 + (yt - yb)[:, None] / 2 * v, P0[2] + w[:, None] * np.cos(a)], -1), np.clip(.55 + .5 * v, 0, 1)[None] * np.ones((60, 1)), None, True, 1)
    H = (.80, .035, 0)                                                                                                                 # testa con becco, collo che rientra nel guscio
    loft(H, [(0, -.012), (.05, .022), (.15, .058), (.30, .082), (.45, .080), (.62, .066), (1, .075)], [(0, -.030), (.05, -.052), (.15, -.066), (.30, -.074), (.45, -.076), (.62, -.075), (1, -.09)], [(0, .008), (.05, .030), (.15, .052), (.30, .068), (.45, .066), (.62, .060), (1, .11)], .46)
    for sd in (1, -1):
        c = np.array([.722, .062, sd * .0535]); th = np.linspace(.01, 1.5, 12)[:, None]; p2 = np.arange(24) * 2 * math.pi / 24; ax = unit([.35, .25, sd * .9]); u = unit(np.cross(ax, [0, 1, 0])); v = np.cross(ax, u); er = .0205
        g.grid(c + er * (np.cos(th)[..., None] * np.ones((1, 24, 1)) * ax * .7 + (np.sin(th) * np.cos(p2))[..., None] * u + (np.sin(th) * np.sin(p2))[..., None] * v), 0, np.where(th < .75, .004, .035)[..., None] * np.ones((1, 24, 3)) * [1, .75, .45], True, 2)
        t = np.linspace(0, 2 * math.pi, 26)[:-1]; pts = [c + ax * .004 + 1.12 * er * (np.cos(k) * u + .82 * np.sin(k) * v) for k in np.append(t, t[0])]; g.tube(pts, .0062, 8, (.9, .9), cap=False, mat=1)      # palpebre
    def flip(root, out, fwd, L, chord, th, sweep, droop, sd, flex=0.0):
        """Pinna: spina curva, corda variabile, profilo alare."""
        t = np.linspace(0, 1, 64); a = np.arange(36) * 2 * math.pi / 36; out, fwd = unit(out), unit(fwd); up = -unit(np.cross(fwd, out)) * sd; out = unit(out)
        sp = np.array(root) + np.outer(L * (t - .12 * t ** 3), out) + np.outer(L * sweep * (.30 * np.sin(t * 1.9) - 1.05 * t ** 2.1), fwd) + np.outer(L * droop * t ** 1.7, up); dt = np.gradient(sp, axis=0); dt /= np.linalg.norm(dt, axis=1, keepdims=True)
        cd = np.cross(np.broadcast_to(up, dt.shape), dt) * sd; cd /= np.linalg.norm(cd, axis=1, keepdims=True); nn = np.cross(dt, cd) * sd; c, h = curve(chord, t), curve(th, t)
        V = sp[:, None] + c[:, None, None] * (np.cos(a) - .15)[None, :, None] * cd[:, None] + (h[:, None] * np.sin(a) * (.75 + .35 * np.cos(a)))[..., None] * nn[:, None]
        g.grid(V, np.clip(.5 + .55 * np.sin(a) + .30 * np.cos(a) ** 3, 0, 1)[None] * np.ones((64, 1)), None, True, 1)
    fc, ft = [(0, .085), (.15, .098), (.35, .112), (.55, .098), (.8, .062), (.95, .030), (1, .004)], [(0, .055), (.15, .042), (.4, .027), (.7, .015), (1, .004)]
    flip((.30, -.012, .27), (.42, -.12, 1), (1, 0, -.35), .74, fc, ft, .62, .42, 1); flip((.30, -.012, -.27), (.42, .10, -1), (1, 0, .35), .74, fc, ft, .62, -.52, -1)
    rc, rt = [(0, .05), (.3, .075), (.7, .085), (.93, .05), (1, .006)], [(0, .035), (.4, .020), (1, .004)]
    flip((-.36, -.02, .18), (-.75, -.05, .75), (.8, 0, .6), .33, rc, rt, .25, .15, 1); flip((-.36, -.02, -.18), (-.75, .02, -.75), (.8, 0, -.6), .33, rc, rt, .25, -.12, -1)
    g.tube([(-.44, -.03, 0), (-.52, -.035, 0), (-.58, -.03, 0)], (.03, .018, .006), 10, (.6, .8), mat=1); return g


def build_turtle(x, y, z, size, M):
    ci = lambda n: n.attr('Col').outputs['Color']
    def shell_b(n): return n.noise(n.new('TexCoord').outputs['Object'], 55, 5, .6), .35, .01
    def skin(n):
        o = n.new('TexCoord').outputs['Object']; o = n.v('ADD', o, n.v('SCALE', n.new('TexNoise', Vector=o, Scale=9.0).outputs[1], scale=.03)); e = n.vor(o, 21, 'DISTANCE_TO_EDGE').outputs['Distance']; c = n.new('SeparateColor', Color=n.vor(o, 21).outputs['Color']).outputs[0]; t = n.attr('tip').outputs['Factor']
        plate = n.mix(c, '#2e2517', '#5b4626'); return n.mix(n.rng(t, .30, .62), n.mix(n.rng(n.noise(o, 12), .4, .7), '#e0d0a0', '#b59c6a'), n.mix(n.rng(e, .035, .10), '#dccb98', plate))
    def skin_b(n): o = n.new('TexCoord').outputs['Object']; return n.m('ADD', n.rng(n.vor(o, 21, 'DISTANCE_TO_EDGE').outputs['Distance'], 0, .12), n.m('MULTIPLY', n.noise(o, 70), .5)), .5, .012
    me = turtle().mesh('turtle', [sea('shell', ci, .52, shell_b, spec=.4, caust=1.2), sea('skin', skin, .55, skin_b, caust=1.0), sea('teye', ci, .04, spec=.9, coat=1, caust=0)])
    put(me, 0, M=Matrix.Translation(at(x, y, z)) @ M @ Matrix.Scale(size, 4))


# ---------------------------------------------------------------- medusa (Chrysaora)
def jelly(seed=3):
    r = np.random.default_rng(seed); g = Geo(); na = 256; ph = np.arange(na) * 2 * math.pi / na; t = np.linspace(0, 1, 64); R = curve([(0, .002), (.25, .24), (.5, .43), (.72, .55), (.88, .60), (1, .565)], t)[:, None]; Y = curve([(0, .40), (.25, .372), (.5, .27), (.72, .12), (.88, -.02), (1, -.10)], t)[:, None]
    lob = smooth(.70, 1, t)[:, None]; wob = 1 + .035 * np.sin(3 * ph + 1) * t[:, None]; rr = R * wob * (1 - .035 * lob * np.abs(np.sin(ph * 16)) ** .5); yy = Y - .045 * lob * np.abs(np.sin(ph * 16)) + .012 * np.sin(2 * ph) * t[:, None]
    st = np.abs(np.sin(ph * 8)); V_ = stk([smooth(.93 - .45 * k, 1.0, st) for k in t]); C = lerp(np.ones((64, na, 3)) * srgb('#f2a426'), srgb('#a83c08'), V_ * smooth(.12, .35, t)[:, None] * .95); C = lerp(C, srgb('#ffd98a'), smooth(.2, 0, t)[:, None] * .6 * np.ones(na))
    g.grid(stk([rr * np.cos(ph), yy, rr * np.sin(ph)], -1), (V_ * .5 + .3 * lob), C, True, 0)
    g.grid(stk([rr * .90 * np.cos(ph), yy * .86 - .03, rr * .90 * np.sin(ph)], -1)[:58], .35, C[:58] * .8, True, 0)
    flow = lambda y, p: stk([.16 * np.sin(y * 1.15 + .4 + p * .25) * (-y) ** .8, y, .12 * np.sin(y * 1.4 + 1 + p * .4) * (-y) ** .8], -1)
    for k in range(4):                                                            # braccia orali: nastri increspati
        a0 = k * math.pi / 2 + .4
        for lay in range(3):
            u = np.linspace(0, 1, 460)[:, None]; s = np.linspace(-1, 1, 17); L = 2.1 * r.uniform(.65, 1.05); y = .14 - u * L; w = (.17 - .03 * lay) * smooth(-.05, .10, u) * (1 - u) ** .6 + .012; c = flow(np.minimum(y[:, 0], 0), k + lay * .5) + stk([.10 * np.cos(a0) * (1 - .6 * u[:, 0]), 0 * u[:, 0], .10 * np.sin(a0) * (1 - .6 * u[:, 0])], -1); c[:, 1] = y[:, 0]
            tw = a0 + lay * 1.5 + u * 5 * (1 if k % 2 else -1); ruf = np.abs(s) ** 1.5 * (.062 * np.sin(u * 34 + 1.2 * s + k * 1.7 + lay * 2 + 3 * np.sin(u * 7 + k)) + .022 * np.sin(u * 79 + 2 * s + k * 2 + lay)) * (1 - .6 * u) * smooth(0, .1, u); dx = s * w * (1 + .22 * np.sin(u * 27 + k + lay))
            V = stk([c[:, 0:1] + dx * np.cos(tw) - ruf * np.sin(tw), c[:, 1:2] + .02 * np.abs(s) * np.cos(u * 41 + k), c[:, 2:3] + dx * np.sin(tw) + ruf * np.cos(tw)], -1); g.grid(V, .5 + .4 * np.abs(s) * np.ones((460, 1)), lerp(np.ones((460, 17, 3)) * srgb('#f0b468'), srgb('#ffeccb'), np.abs(s) * np.ones((460, 1))), False, 1)
    for k in range(24):                                                           # tentacoli
        a = (k + .5) * 2 * math.pi / 24; L = r.uniform(1.3, 2.9); y = np.linspace(-.09, -.09 - L, 90); tt = np.linspace(0, 1, 90); p = flow(np.minimum(y, 0), a * .4); q = .575 * (1 - .75 * tt + .25 * tt ** 2); f1, f2, p1, p2 = r.uniform(2, 4), r.uniform(6, 11), *r.uniform(0, 6, 2)
        w1 = (.13 * np.sin(y * f1 + p1) + .045 * np.sin(y * f2 + p2)) * tt ** .8; w2 = (.13 * np.cos(y * f1 + p2) + .04 * np.sin(y * f2 + p1)) * tt ** .8
        g.tube(stk([p[:, 0] + q * math.cos(a) + w1, y, p[:, 2] + q * math.sin(a) + w2], -1), np.linspace(.0070, .0026, 90), 5, (.8, .8), col=tuple(srgb('#d2741e')), mat=2)
    return g


def build_jelly(x, y, z, size, M):
    ci = lambda n: n.attr('Col').outputs['Color']; edge = lambda n: n.new('LayerWeight', Blend=.35).outputs['Facing']
    glow = lambda k: (lambda n: (ci(n), k))
    bell = sea('bell', ci, .34, lambda n: (n.noise(n.new('TexCoord').outputs['Object'], 26, 4), .12, .01), spec=.22, trans=.55, caust=0, emit=glow(.42), alpha=lambda n: n.m('ADD', n.m('MULTIPLY', n.m('POWER', edge(n), 1.6), .55), n.m('ADD', .55, n.m('MULTIPLY', n.attr('tip').outputs['Factor'], .5)), clamp=True))
    arms = sea('arms', ci, .5, spec=.15, trans=.5, caust=0, emit=glow(.34), alpha=lambda n: n.m('MULTIPLY', n.m('ADD', .26, n.m('MULTIPLY', edge(n), .75), clamp=True), n.rng(n.m('SUBTRACT', n.m('MULTIPLY', n.noise(n.new('TexCoord').outputs['Object'], 24, 3), 1.5), n.attr('tip').outputs['Factor']), -.20, .02))); tent = sea('tent', ci, .4, trans=.3, caust=0, emit=glow(.36), alpha=lambda n: .62)
    put(jelly().mesh('jelly', [bell, arms, tent]), 0, M=Matrix.Translation(at(x, y, z)) @ M @ Matrix.Scale(size, 4))


# ---------------------------------------------------------------- particelle sospese e bolle
def build_snow():
    r = np.random.default_rng(9); g = Geo(); k = 0
    while k < 2100:                                                               # le ultime 600: polvere di plancton attorno al portale
        z = r.uniform(-5, 7.5); x, y = r.uniform(80, 920), r.uniform(80, 900); fine = k >= 1500
        if fine: z = r.uniform(-1, 1.4); q, w = 115 * r.random() ** .7, r.uniform(0, 6.283); x, y = 600 + q * math.cos(w), 380 + q * math.sin(w)
        if math.hypot(x - 500, y - 500) > 440: continue
        near = max(0, z - 1.5) / 6; s = (.0045 + .012 * r.random() ** 4 + .036 * near ** 1.5 * r.random()) * (.55 if fine else 1) * (D - z) / D; c = at(x, y, z); a = r.uniform(.10, .75) * (1 - .82 * near); u = np.linspace(-1, 1, 3); e, w = 1 + r.normal(0, .25), r.uniform(0, 3)
        V = np.stack(np.meshgrid(u, u), -1); P3 = stk([c[0] + s * (V[..., 0] * math.cos(w) - V[..., 1] * e * math.sin(w)), c[1] + s * (V[..., 0] * math.sin(w) + V[..., 1] * e * math.cos(w)), np.full((3, 3), z)], -1)
        g.V.append(P3.reshape(-1, 3)); i = np.arange(9).reshape(3, 3) + g.n; g.F.append(stk([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)); g.n += 9; g.M.append(np.zeros(4)); g.T.append(np.full(9, a)); g.C.append(np.c_[(V.reshape(-1, 2) + 1) / 2, np.zeros(9)]); k += 1
    m = bpy.data.materials.new('snow'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); uv = n.v('SUBTRACT', n.attr('Col').outputs['Vector'], (.5, .5, 0)); f = n.m('MULTIPLY', n.rng(n.v('LENGTH', uv), .5, .12), n.attr('tip').outputs['Factor'])
    mx = n.new('MixShader', Fac=f); nt.links.new(n.new('BsdfTransparent').outputs[0], mx.inputs[1]); nt.links.new(n.new('Emission', Color='#bfe6ea', Strength=.75).outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling = 'NONE'
    o = put(g.mesh('snow', [m]), (0, 0, 0)); o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False
    # bolle d'aria: quasi invisibili al centro, bordo che riflette la superficie
    m = bpy.data.materials.new('bubble'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); nr = n.new('NewGeometry').outputs['Normal']; fc = n.new('LayerWeight', Blend=.5).outputs['Facing']; y = n.new('SeparateXYZ', Vector=nr).outputs[1]
    hl = n.rng(n.v('DOT_PRODUCT', nr, tuple(unit([-.55, .60, .60]))), .955, .985); em = n.new('Emission', Color=n.mix(n.rng(y, -.8, .9), '#0a4a7c', '#c8f2fa'), Strength=n.m('ADD', .85, n.m('MULTIPLY', hl, 2.0))); mx = n.new('MixShader', Fac=n.m('MAXIMUM', n.m('MULTIPLY', n.m('POWER', fc, 2.6), .92), hl))
    nt.links.new(n.new('BsdfTransparent').outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling = 'NONE'
    g = Geo(); g.ball((0, 0, 0), 1, 20); me = g.mesh('bubble', [m])
    for x, y, s in [(634, 352, .030), (641, 338, .018), (627, 331, .013), (648, 318, .022), (560, 428, .016), (566, 412, .010), (446, 560, .034), (452, 528, .022), (441, 500, .040), (456, 470, .018), (447, 446, .027), (438, 418, .014), (452, 390, .021), (446, 352, .030), (455, 322, .015), (440, 296, .022), (780, 330, .018), (786, 306, .012), (330, 520, .015)]: o = put(me, at(x, y, 1.2), (s, s * .88, s)); o.visible_shadow = False


def build():
    s = zl.reset(12); c = s.cycles; c.max_bounces = 4; c.diffuse_bounces = 0; c.glossy_bounces = 1; c.transmission_bounces = 2; c.transparent_max_bounces = 24; c.adaptive_threshold = .04
    s.view_settings.look = 'None'; s.view_settings.view_transform = 'Khronos PBR Neutral'
    IM['water'] = to_image('water', water_image()); IM['caustic'] = to_image('caustic', caustic_image())
    zl.camera(D)
    # sfondo d'acqua
    m = bpy.data.materials.new('bg'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); uv = n.new('TexCoord').outputs['UV']; em = n.new('Emission', Color=n.img(IM['water'], uv, 'EXTEND')); nt.links.new(em.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling = 'NONE'
    bpy.ops.mesh.primitive_plane_add(size=10 * (D + 40) / D, location=(0, 0, -40)); bpy.context.object.data.materials.append(m)
    # luce: ambiente blu dall'alto, sole filtrato, flash caldo del subacqueo vicino alla camera
    nt = s.world.node_tree; n = N(nt); g = n.new('SeparateXYZ', Vector=n.new('TexCoord').outputs['Generated']).outputs[1]; bg = nt.nodes.get('Background') or nt.nodes.new('ShaderNodeBackground')
    nt.links.new(n.mix(n.rng(g, -.5, .9), '#134a72', '#9fe0f5'), bg.inputs[0]); bg.inputs[1].default_value = 1.05
    zl.sun(SUN, 4.2, 5, (1.0, .97, .86)); a = zl.area((-4, 2.5, 9), (0, -2.2, 0), 2.0, 1900, (1, .88, .74)); a.visible_camera = False
    build_ground(); build_reef(); add = build_fish()
    ax, az = -.05, .15; ay = gy(ax, az) + .75                                      # pesci pagliaccio nel loro anemone
    for dx, dy, dz, q, yaw, pit in ((-.16, .16, .34, .33, 205, 10), (.24, .10, .40, .27, 18, 14), (.02, .34, .10, .24, 170, -8)): add('clown', 0, 0, 0, q, yaw, pit, Vector((ax + dx, ay + dy, az + dz)))
    build_turtle(705, 505, 1.2, 1.75, Matrix.Rotation(math.radians(14), 4, 'Z') @ Matrix.Rotation(math.radians(-22), 4, 'Y') @ Matrix.Rotation(math.radians(46), 4, 'X'))
    build_jelly(305, 205, .6, 1.0, Matrix.Rotation(math.radians(-15), 4, 'Z') @ Matrix.Rotation(math.radians(14), 4, 'X')); build_snow()


if __name__ == '__main__':
    zl.main(12, build, details=[(600, 380, 240)], spp=(24, 64, 48))
