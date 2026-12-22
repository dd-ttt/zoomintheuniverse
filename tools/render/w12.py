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
    p = np.asarray(p); p = p if p.dtype == np.float32 else p.astype(np.float64); q = p * p.dtype.type(f) + (seed * np.array([7.13, 3.77, 9.41])).astype(p.dtype); i = np.floor(q).astype(np.int32); t = q - i; t = t * t * t * (t * (t * 6 - 15) + 10); r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[..., 0] if a else 1 - t[..., 0]) * (t[..., 1] if b else 1 - t[..., 1]) * (t[..., 2] if c else 1 - t[..., 2])
                r = r + w * _G[(i[..., 0] + a) % 64, (i[..., 1] + b) % 64, (i[..., 2] + c) % 64]
    return 2 * r - 1


def fbm3(p, f, n=4, seed=0): return sum(noise3(p, f * 2.03 ** k, seed + k) * .5 ** k for k in range(n))


# ---------------------------------------------------------------- mesh da numpy
class Geo:
    """Accumula superfici a griglia (tubi, lamine, sfere) in una sola mesh; 'tip' = 0 alla base, 1 in punta; 'Col' = colore; 'uvw' = coordinate per texture."""
    def __init__(s): s.V, s.F, s.T, s.C, s.M, s.U, s.n, s.uv = [], [], [], [], [], [], 0, False

    def grid(s, V, tip=None, col=None, close=False, mat=0, uv=None):
        a, b = V.shape[:2]; i = np.arange(a * b).reshape(a, b); j = np.roll(i, -1, 1) if close else i[:, 1:]; i0 = i if close else i[:, :-1]
        F = stk([i0[:-1], j[:-1], j[1:], i0[1:]], -1).reshape(-1, 4)
        s.V.append(V.reshape(-1, 3)); s.F.append(F + s.n); s.M.append(np.full(len(F), mat)); s.n += a * b
        s.T.append(np.zeros(a * b) if tip is None else np.broadcast_to(tip, (a, b)).reshape(-1))
        s.C.append(np.ones((a * b, 3)) if col is None else np.broadcast_to(col, (a, b, 3)).reshape(-1, 3)); s.uv |= uv is not None
        s.U.append(np.zeros((a * b, 3)) if uv is None else np.broadcast_to(uv, (a, b, 3)).reshape(-1, 3))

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
        if s.uv: me.attributes.new('uvw', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.concatenate(s.U).astype(np.float32).ravel())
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


def water_image(n=1536):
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
    lo = noise2(X * .0045, Y * .0075, 7); mi = noise2(X * .011 + Y * .004, Y * .017, 8)                # torbidità: grandi veli morbidi, mai un colore piatto
    q = np.hypot((X - 640 - .25 * (Y - 390)) / 330, (Y - 415) / 185) + .16 * lo; dk = (np.exp(-q ** 2) * .50 + .10 * np.exp(-np.hypot((X - 600) / 105, (Y - 385) / 90) ** 2))[..., None]      # la fascia più profonda dell'acqua, fusa col gradiente (lì nasce il plancton)
    col = col * (1 - dk) + srgb('#063f5e') * dk; col = col * (1 + .085 * lo + .040 * mi)[..., None]
    k = smooth(330, 500, np.hypot(X - 500, Y - 500))[..., None] * .68
    return col * (1 - k) + srgb('#0b4f8a') * k


def caustic_image(n=1024, m=2600):
    """Fotoni rifratti da una superficie ondosa periodica → istogramma: le vere linee di luce sul fondale."""
    g = (np.arange(m) + .5) / m; X, Y = np.meshgrid(g, g); gx = np.zeros_like(X); gy = np.zeros_like(X); r = np.random.default_rng(8)
    for _ in range(46):
        kx, ky = r.integers(-9, 10, 2); k = math.hypot(kx, ky)
        if k < 1.5: continue
        ph, am = r.uniform(0, 2 * math.pi), 1 / k ** 1.25; c = np.cos(2 * math.pi * (kx * X + ky * Y) + ph) * am; gx += c * kx; gy += c * ky
    f = .0042; x = ((X + f * gx) % 1 * n).astype(int); y = ((Y + f * gy) % 1 * n).astype(int)
    h = np.bincount(y.ravel() * n + x.ravel(), minlength=n * n).reshape(n, n) / (m / n) ** 2
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(h, 1.35, mode='wrap'), 0, 6)


def to_image(name, a):
    a = np.asarray(a, np.float32); a = np.dstack([a] * 3) if a.ndim == 2 else a; h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True, alpha=False); im.colorspace_settings.name = 'Non-Color'
    im.pixels.foreach_set(np.dstack([a, np.ones((h, w), np.float32)])[::-1].ravel()); im.update(); return im


def to_image8(name, a):
    """Come to_image ma a 8 bit in sRGB (un quarto della memoria): per i colori, non per i rilievi."""
    a = np.clip(np.asarray(a, np.float32), 0, 1); a = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055); h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=False); im.colorspace_settings.name = 'sRGB'
    im.pixels.foreach_set(np.dstack([a, np.ones((h, w), np.float32)]).astype(np.float32)[::-1].ravel()); im.update(); return im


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


def sea(name, body, rough=.6, bump=None, haze=True, caust=1.0, spec=.35, sss=0.0, alpha=None, emit=None, trans=None, coat=0.0, metal=0.0, k=.080, roughn=None):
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
    if roughn: nt.links.new(roughn(n), b.inputs['Roughness'])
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
        c = n.mix(1.0, c, oi.outputs['Color'], 'MULTIPLY'); g1 = n.rng(n.noise(n.new('NewGeometry').outputs['Position'], 85, 5, .72), .28, .72, .66, 1.30); c = n.mix(1.0, c, n.new('CombineColor', Red=g1, Green=g1, Blue=g1).outputs[0], 'MULTIPLY'); c = n.mix(n.rng(n.noise(n.new('NewGeometry').outputs['Position'], 5.5, 5, .7), .56, .74, 0, .42), c, '#6d6a48')
        return n.new('HueSaturation', Hue=n.m('ADD', .5, n.m('MULTIPLY', n.m('SUBTRACT', oi.outputs['Random'], .5), .05)), Saturation=1.0, Value=n.m('ADD', .8, n.m('MULTIPLY', oi.outputs['Random'], .45)), Color=c).outputs[0]
    def bp(n):
        o = n.new('TexCoord').outputs['Object']; return n.m('ADD', n.m('ADD', n.vor(o, polyp).outputs['Distance'], n.m('MULTIPLY', n.noise(o, polyp * .35), .8)), n.m('MULTIPLY', n.noise(o, polyp * 2.6, 4, .7), .45)), bump, bd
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
        sand = n.mix(n.rng(n.noise(o, 130, 4, .8), .34, .66), '#a8977a', '#f4e9cf'); sand = n.mix(n.rng(n.vor(o, 48).outputs['Distance'], .16, .08, 0, .75), sand, '#6f5f4c'); sand = n.mix(n.rng(n.vor(o, 21).outputs['Distance'], .11, .07, 0, .8), sand, '#f7f1e2'); sand = n.mix(n.rng(n.noise(o, 3.5, 5, .7), .45, .7, 0, .45), sand, '#8f8462'); return n.mix(n.rng(n.m('ADD', s, n.m('MULTIPLY', n.m('SUBTRACT', b, .5), .5)), .42, .66), r, sand)
    def bp(n): o = n.new('NewGeometry').outputs['Position']; return n.m('ADD', n.noise(o, 11, 9, .74), n.m('MULTIPLY', n.vor(o, 24).outputs['Distance'], .35)), .9, .05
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


def scale_tex(n=1024, m=16, seed=3):
    """Mattonella di squame embricate (testa verso u=0): R = rilievo (ogni squama è una lamina inclinata a modo suo), G = caso per squama, B = bordo libero."""
    r = np.random.default_rng(seed); g = (np.arange(n) + .5) / n * m; X, Y = np.meshgrid(g, g); jx, jy, jr, jt, ju = r.normal(0, .07, (m, m)), r.normal(0, .05, (m, m)), r.uniform(.92, 1.08, (m, m)), r.normal(0, 1, (m, m)), r.uniform(0, 1, (m, m))
    best = np.full(X.shape, 1e9); h = np.zeros_like(X); u = np.zeros_like(X); b = np.zeros_like(X); i0, j0 = np.floor(X).astype(int), np.floor(Y).astype(int)
    for dj in (-1, 0, 1, 2):
        for di in (-2, -1, 0, 1, 2):
            i, j = i0 + di, j0 + dj; a, c = i % m, j % m; cx = i + .5 * (c % 2) + jx[c, a]; cy = j + jy[c, a]; dx, dy = (X - cx) / (.98 * jr[c, a]), (Y - cy) / (.88 * jr[c, a]); d = np.hypot(dx, dy); k = (d < 1) & (cx < best); best = np.where(k, cx, best)
            h = np.where(k, .30 + .55 * dx + .16 * jt[c, a] * dy + .012 * np.sin(d * 30) * d, h); u = np.where(k, ju[c, a], u); b = np.where(k, smooth(.62, .98, d) * smooth(-.25, .15, dx), b)
    return np.stack([h, u, b], -1)


def fish(top, bot, wid, col, fin, tail=(.24, .24, .45), dorsal=(.24, .92, .11), anal=(.58, .92, .09), eye=(.115, .30, .033), iris=(.45, .36, .15), bend=.0, spike=0, pect=.17, ns=150, na=88, rays=(26, 19, 19), spiny=.5, clear=.42, mouth=-.12, dprof=None, aprof=None, seed=0):
    """Pesce: corpo in sezioni ellittiche dai profili dorsale/ventrale, opercolo e bocca in rilievo, pinne con raggi veri che nascono dentro il corpo. Muso verso +x, lunghezza ~1.2.
    uvw: corpo = (lungo, dal dorso al ventre, quanto si vedono le squame); pinne = (numero del raggio, dalla base al margine, opacità della membrana)."""
    g = Geo(); s = np.linspace(0, 1, ns) ** 1.12; a = np.arange(na) * 2 * math.pi / na; yt, yb, w = curve(top, s), curve(bot, s), curve(wid, s) * (1 - .88 * smooth(.90, 1, s))      # il peduncolo si assottiglia e sparisce nella coda
    sway = lambda q: bend * np.sin((q - .25) * 3.2) * np.clip(q, 0, 2) ** 1.6
    v = np.sin(a)[None] * np.ones((ns, 1)); S = s[:, None] * np.ones((1, na)); hf = (yt - yb) / 2; Y = (yt + yb)[:, None] / 2 + hf[:, None] * v; Z = w[:, None] * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .85
    p3 = stk([S * 1.0, Y * 1.0, Z * 2 + seed], -1); f1, f2 = fbm3(p3, 7, 3, 1), fbm3(p3, 30, 2, 2); gl = S - .245 - .038 * np.cos(v * 1.9) - .004 * f1; side = smooth(.93, .70, np.abs(v)); e, ev, er = eye; ye = float((curve(top, e) + curve(bot, e)) / 2 + (curve(top, e) - curve(bot, e)) / 2 * ev); de = np.hypot(S - e, Y - ye) / er
    oper = smooth(-.10, -.012, gl) * smooth(.007, .0, gl) * side; pre = np.exp(-((gl + .062 - .02 * v * v) / .007) ** 2) * side; sock = np.exp(-((de - 1.12) / .16) ** 2); vm = mouth - 1.9 * S; mo = np.exp(-((v - vm) / (.05 + .10 * smooth(.03, 0, S))) ** 2) * smooth(.070, .050, S); lip = np.exp(-((v - vm) / .30) ** 2) * smooth(.075, .02, S)
    k = 1 + .060 * oper - .030 * pre + .05 * sock + .10 * lip - .13 * mo + .010 * f1 + .006 * np.sin((S + .10 * np.abs(v - .05)) * 230) * smooth(.3, .45, S) * side
    C = col(S, v); C = C * (1 + .16 * f1 + .10 * f2)[..., None]; C = lerp(C, C * .42, np.exp(-((gl - .004) / .0055) ** 2) * side * .60); C = lerp(C, C * .75, pre * .7); C = lerp(C, C * .20, mo * .85); C = lerp(C, C * .55, np.exp(-((de - 1.0) / .14) ** 2) * .8); C = lerp(C, C * .25, np.exp(-(np.hypot(S - e * .52, Y - ye * .75) / .0045) ** 2))
    C = lerp(C, C * .62, np.exp(-((v - .28 - .34 * np.sin(np.clip(S - .22, 0, 1) * 3.6)) / .022) ** 2) * smooth(.22, .30, S) * smooth(.97, .9, S) * .45)                                 # linea laterale
    C = lerp(C, fin(1.0 + 0 * S, v), smooth(.935, 1.0, S + .012 * np.sin(v * 9) + .015 * f1)); flesh = .022 * (1 - v * v) * smooth(.92, 1, S)
    g.grid(stk([.5 - S - flesh, Y * 1.0, Z * k + sway(S)], -1), S, C, True, 0, stk([S, np.arccos(np.clip(v, -1, 1)) / math.pi, smooth(.15, .31, S + .03 * f1) * (1 - .75 * smooth(.93, 1, S)) * smooth(1.0, .9, np.abs(v))], -1))
    def sheet(V, c, u, U, op): g.grid(V, np.broadcast_to(u, V.shape[:2]), c, False, 1, stk([U, np.broadcast_to(u, V.shape[:2]), op], -1))
    pleat = lambda U, t, am: am * np.cos(2 * math.pi * U) * t
    def back(s0, s1, h, sg, prof, nr):                                            # pinna dorsale (sg=1) o anale (-1): spine davanti, raggi molli dietro
        m = 4 * nr + 1; q = np.linspace(s0, s1, m); t = np.linspace(0, 1, 10)[:, None]; base = curve(top if sg > 0 else bot, q); k = np.linspace(0, 1, m); U = k * nr; sp = smooth(spiny + .04, spiny - .04, k) if sg > 0 else smooth(.15, .1, k)
        hh = h * curve(prof, k) * (1 - (.03 + .15 * sp) * (.5 - .5 * np.cos(2 * math.pi * U))) * (1 + .03 * noise3(np.c_[U * .9, 0 * U, 0 * U + seed], 1.0, 6)); q0 = q[None] + (.62 - .15 * sp) * t * hh
        sheet(stk([.5 - q0, base - sg * .016 * (1 - t) + sg * t * hh, .010 * np.sin(k * 8 + seed) * t ** 1.5 + pleat(U, t, .0022) + sway(q0)], -1), fin(q[None] * np.ones((10, 1)), sg * (1 + t * np.ones(m))), t, U, clear + .25)
    back(*dorsal, 1, dprof or [(0, .15), (.08, .72), (.25, 1), (.5, .88), (.75, .90), (.93, .62), (1, .22)], rays[0]); back(*anal, -1, aprof or [(0, .2), (.14, .85), (.3, 1), (.6, .82), (.93, .55), (1, .2)], rays[1])
    if spike:                                                                      # filamento dorsale (idolo moresco)
        t = np.linspace(0, 1, 60)[:, None]; k = np.linspace(-1, 1, 9); wd = .070 * (1 - t) ** 2.2 + .0022; y0 = float(curve(top, .34)); sheet(stk([.155 + k * wd - .72 * t ** 1.45 - .03 * np.sin(t * 5), y0 - .03 + spike * t * (1 - .27 * t), .012 * np.sin(t * 6 + k) * t + sway(.35 + .5 * t)], -1), np.array((.86, .86, .82)) * (1 - .25 * np.abs(k))[:, None], t * .75, k * 3, .80)
    ln, sp, fk = tail; nr = rays[2]; m = 6 * nr + 1; aa = np.linspace(-1, 1, m); U = (aa * .5 + .5) * nr; t = np.linspace(0, 1, 16)[:, None]; pd = float(hf[-1]) * .96; ym = float(yt[-1] + yb[-1]) / 2; rag = 1 + .035 * noise3(np.c_[U * .8, 0 * U, 0 * U + seed], 1.0, 8) - .018 * (.5 - .5 * np.cos(2 * math.pi * U))
    x0 = .955 + .022 * (1 - aa * aa); Lr = (ln + .03) * (1 - fk * (1 - np.abs(aa) ** 1.35)) * rag; X = .5 - x0 - t * Lr; Yq = ym + aa * (pd * (1 - t) + sp * (t ** .92)) + .010 * np.sign(aa) * np.abs(aa) ** 3 * t * (1 - t)
    sheet(stk([X, Yq, .016 * np.sin(aa * 5 + seed) * t ** 1.5 + pleat(U, t, .0020) + sway(.5 - X)], -1), lerp(fin(1.0 + .25 * t * np.ones(m), aa * np.ones((16, 1))), fin(1.0 + .25 * t * np.ones(m), aa * np.ones((16, 1))) * .72, smooth(.86, 1, np.abs(aa)) * np.ones((16, 1))), t, U, clear + .30)
    for sd in (1, -1):                                                            # pettorali (quasi trasparenti, a ventaglio, staccate dal corpo) e ventrali
        nr = 13; m = 4 * nr + 1; k = np.linspace(0, 1, m); U = k * nr; t = np.linspace(0, 1, 14)[:, None]; be = -.78 + 1.18 * k; L = pect * 1.12 * (1 - .52 * (1 - k) ** 1.5) * (1 - .015 * (1 - np.cos(2 * math.pi * U))) * (1 - .10 * smooth(.85, 1, k)); sb = .292; hm, hc = float(curve(top, sb) + curve(bot, sb)) / 2, float(curve(top, sb) - curve(bot, sb)) / 2; vb = -.22; z0 = float(curve(wid, sb)) * math.sqrt(1 - vb * vb) ** .85
        bx, by = .5 - sb + .004 * (k - .5), hm + hc * vb + (k - .5) * .050; out = .62 * t - .26 * t * t
        sheet(stk([bx - t * L * np.cos(be) * .92, by + t * L * np.sin(be), sd * (z0 * .95 + L * out * (.75 + .5 * k)) + pleat(U, t, .0018) + sway(sb + t * L)], -1), fin(.3 * np.ones((14, m)), -.2 * np.ones((14, m))), t, U, clear * .38)
        nr = 6; m = 4 * nr + 1; k = np.linspace(0, 1, m); U = k * nr; sb = .345; by = float(curve(bot, sb)); be = -.95 + .62 * k; L = .155 * (1 - .50 * k ** 1.2) * (1 - .05 * (1 - np.cos(2 * math.pi * U)))
        sheet(stk([.5 - sb - .035 * k - t * L * np.cos(be), by * (.965 - .02 * k) + t * L * np.sin(be) * .85, sd * (.012 + .055 * t - .02 * t * t) + pleat(U, t, .0015) + sway(sb + .1 * t)], -1), fin(.36 * np.ones((14, m)), -1.2 * np.ones((14, m))), t, U, clear + .25)
        ze = float(curve(wid, e)) * math.sqrt(1 - ev * ev) ** .85; th = np.linspace(.01, 1.5, 22)[:, None]; ph = np.arange(40) * 2 * math.pi / 40; ir = (1 + .30 * noise3(np.c_[np.cos(ph) * 3, np.sin(ph) * 3, 0 * ph + seed], 2.0, 3))[None] * np.where(th < .92, 1.30, 1 - .55 * smooth(.95, 1.25, th))
        c = np.where(th < .84, .010, ir)[..., None] * np.where((th < .84)[..., None], 1, np.array(iris)) * np.where(th > 1.24, .22, 1)[..., None]
        g.grid(stk([.5 - e + er * np.sin(th) * np.cos(ph), ye + er * np.sin(th) * np.sin(ph), sd * (ze - er * .34 + er * .60 * np.cos(th) * np.ones_like(ph)) + sway(e)], -1), 0, c, True, 2)
    return g


def lerp(a, b, t): return a + (b - a) * np.clip(t, 0, 1)[..., None]


def bars(col, s, v, L):
    """Fasce verticali: (centro, metà larghezza, colore, curvatura), con il margine appena seghettato dalle squame."""
    j = .004 * noise3(stk([s * 1.0, v, 0 * s], -1), 26, 9)
    for c, w, k, cv in L: col = lerp(col, srgb(k), smooth(w + .009, w - .007, np.abs(s - c - cv * v * v + j)))
    return col


def species():
    """Specie → (varianti, dati del materiale: squame lungo il corpo, file dal dorso al ventre, rilievo, colore e forza del bordo, argento)."""
    base = lambda s, h: np.ones(np.shape(s) + (3,)) * srgb(h); cs = lambda c, v, d=.55, l=.35: lerp(lerp(c, c * d, smooth(.25, .95, v)), c * .5 + np.array([.5, .55, .6]) * .6, smooth(-.35, -1, v) * l); no = lambda s, v, f, k=0: fbm3(stk([s, v * .3, 0 * s], -1), f, 3, k)
    slim = dict(top=[(0, 0), (.025, .030), (.08, .068), (.2, .115), (.4, .142), (.65, .110), (.88, .048), (.96, .040), (1, .046)], bot=[(0, -.014), (.025, -.034), (.08, -.062), (.2, -.105), (.42, -.138), (.65, -.102), (.88, -.043), (.96, -.038), (1, -.044)], wid=[(0, .008), (.025, .020), (.08, .042), (.2, .065), (.4, .072), (.7, .046), (.9, .018), (1, .012)])
    deep = dict(top=[(0, -.02), (.05, .015), (.10, .070), (.16, .160), (.27, .255), (.45, .300), (.7, .235), (.88, .080), (.95, .052), (1, .060)], bot=[(0, -.045), (.05, -.068), (.12, -.120), (.25, -.225), (.45, -.290), (.7, -.228), (.88, -.080), (.95, -.052), (1, -.060)], wid=[(0, .008), (.05, .024), (.12, .046), (.22, .066), (.4, .074), (.7, .048), (.9, .018), (1, .012)])
    oval = dict(top=[(0, 0), (.03, .045), (.09, .100), (.18, .160), (.4, .205), (.65, .170), (.88, .070), (.95, .055), (1, .062)], bot=[(0, -.022), (.03, -.052), (.09, -.095), (.18, -.150), (.42, -.200), (.65, -.165), (.88, -.068), (.95, -.055), (1, -.062)], wid=[(0, .008), (.03, .028), (.09, .058), (.2, .085), (.4, .096), (.7, .062), (.9, .026), (1, .016)])
    F = {}
    def anth(s, v): return cs(lerp(lerp(base(s, '#e8641f'), srgb('#f0a052'), smooth(.1, -.7, v)), srgb('#b8481c'), smooth(.1, .7, no(s, v, 9))), v, .72, .20) + (np.exp(-((v + .15 + .5 * (s - .12)) / .10) ** 2) * (s < .30))[..., None] * (srgb('#b04ac0') - srgb('#e8641f')) * .6
    F['anthias'] = [fish(**slim, col=anth, fin=lambda s, v: lerp(base(s, '#e8803a'), srgb('#c05ab8'), smooth(1.05, 1.25, s)), tail=(.34, .20, .72), dorsal=(.22, .9, .12), iris=(.55, .28, .40), bend=b, ns=96, na=56, seed=i) for i, b in enumerate((.05, -.05, .015))], dict(nl=40, nr=22, bump=.8, edge='#ffd0a0', ek=.22, silver=.12)
    def fus(s, v): c = lerp(base(s, '#4f8cc4'), srgb('#c3d6e0'), smooth(.15, -.55, v)); c = lerp(c, srgb('#d8b628'), smooth(.0, .20, v - .95 + s * 1.25)); c = lerp(c, srgb('#1c4470'), np.exp(-((v - .1) / .06) ** 2) * .45); return lerp(c, srgb('#20405c'), smooth(.75, 1, v) * .55)
    F['fusilier'] = [fish(**slim, col=fus, fin=lambda s, v: lerp(base(s, '#9cb8c8'), srgb('#d8b62a'), smooth(.8, 1, s)), tail=(.27, .19, .66), dorsal=(.27, .90, .085), anal=(.58, .90, .06), bend=b, ns=72, na=40, seed=i, iris=(.34, .35, .32), clear=.34) for i, b in enumerate((.05, -.05, .0))], dict(nl=62, nr=26, bump=.8, edge='#e8f4fa', ek=.15, silver=.42)
    def tang(s, v): c = cs(lerp(base(s, '#f0b80c'), srgb('#c98a08'), smooth(-.1, .7, no(s, v, 6))), v, .74, .04); return lerp(c, srgb('#f4ecd8'), np.exp(-((s - .925) / .020) ** 2 - ((v - .05) / .22) ** 2) * .9)
    F['tang'] = [fish(**deep, col=tang, fin=lambda s, v: base(s, '#f2c21c') * (1 - .25 * smooth(1.3, 2, np.abs(v)))[..., None], tail=(.20, .20, .22), dorsal=(.17, .93, .165), anal=(.40, .93, .14), eye=(.150, .50, .026), iris=(.32, .22, .06), bend=b, seed=i, spiny=.12, clear=.45) for i, b in enumerate((.03, -.04))], dict(nl=110, nr=80, bump=.45, edge='#fff0a0', ek=.10, silver=.0)
    def blue(s, v):
        c = lerp(base(s, '#1b48b8'), srgb('#15307e'), smooth(-.1, .7, no(s, v, 6))); m = smooth(.07, -.02, np.abs(v - .42 - .25 * np.sin((s - .2) * 3.2)) - .20) * smooth(.10, .16, s) * smooth(.99, .92, s); hole = np.exp(-(((s - .42) / .13) ** 2 + ((v - .30) / .22) ** 2) ** 2); c = lerp(c, srgb('#0a1024'), m * (1 - hole)); return lerp(c, srgb('#f0c42a'), smooth(.12, 0, np.abs(v)) * smooth(.80, .95, s))
    F['blue'] = [fish(**oval, col=blue, fin=lambda s, v: lerp(base(s, '#1f4cc0'), srgb('#f0c42a'), smooth(1.0, 1.03, s) * smooth(.85, .7, np.abs(v))), tail=(.21, .19, .22), eye=(.135, .38, .026), iris=(.10, .13, .26), bend=-.05, spiny=.2, clear=.42)], dict(nl=100, nr=64, bump=.45, edge='#6a90ff', ek=.10, silver=.05)
    def btf(s, v): c = cs(lerp(base(s, '#e6dec6'), srgb('#eaa414'), smooth(.38, .74, s + .16 * v)), v, .74, .05); d = np.abs(((s * 8 + v * 1.7 + .10 * no(s, v, 14)) % 1) - .5); c = lerp(c, srgb('#4a4434'), smooth(.17, .06, d) * smooth(.70, .5, s) * smooth(.18, .26, s) * .75); return bars(c, s, v, [(.12, .032, '#14120e', .02), (.950, .012, '#14120e', 0)])
    F['butterfly'] = [fish(**deep, col=btf, fin=lambda s, v: lerp(lerp(base(s, '#efbe30'), srgb('#f4e2a0'), smooth(1.05, 1.2, s)), srgb('#2a241a'), smooth(1.80, 1.88, np.abs(v)) * smooth(1.96, 1.9, np.abs(v)) * (s < .97) * .8), tail=(.17, .16, .06), ns=170, na=110, dorsal=(.22, .95, .12), anal=(.50, .95, .12), eye=(.12, .25, .030), iris=(.10, .08, .06), bend=b, seed=i, clear=.5) for i, b in enumerate((.03, -.04))], dict(nl=36, nr=30, bump=1.0, edge='#fff6e0', ek=.18, silver=.10)
    def idol(s, v): c = cs(lerp(base(s, '#d3cdb9'), srgb('#dfae22'), smooth(.42, .64, s + .03 * v)), v, .80, .05); c = bars(c, s, v, [(.22, .098, '#b4c4cc', .03), (.76, .090, '#b4c4cc', .03), (.22, .088, '#0d0d10', .03), (.76, .084, '#0d0d10', .03), (.885, .02, '#f0c63c', 0)]); return lerp(c, srgb('#c86a1e'), smooth(.030, .016, np.abs(s - .055)) * smooth(-.1, .5, v))
    F['idol'] = [fish(**{**deep, 'top': [(0, -.028), (.05, -.004), (.10, .040), (.16, .135), (.27, .255), (.45, .300), (.7, .235), (.88, .078), (.95, .048), (1, .056)]}, col=idol, fin=lambda s, v: lerp(lerp(bars(base(s, '#ece2b0'), s, 0 * s, [(.80, .085, '#0d0d10', 0)]), srgb('#0d0d10'), smooth(.98, 1.04, s)), srgb('#dfe8ee'), smooth(1.22, 1.245, s)), tail=(.14, .15, .12), dorsal=(.30, .95, .19), anal=(.42, .95, .19), spike=.80, eye=(.150, .42, .027), iris=(.30, .13, .05), rays=(40, 32, 19), bend=b, seed=i, clear=.55, spiny=.0, dprof=[(0, .55), (.10, 1), (.3, .86), (.6, .52), (.9, .22), (1, .08)], aprof=[(0, .3), (.12, .95), (.25, 1), (.55, .58), (.9, .24), (1, .08)]) for i, b in enumerate((.02, -.03))], dict(nl=84, nr=70, bump=.55, edge='#ffffff', ek=.08, silver=.08)
    def clown(s, v): return bars(cs(lerp(base(s, '#ee5c10'), srgb('#c23c08'), smooth(0, .7, no(s, v, 7))), v, .75, .1), s, v, [(.24, .056, '#0c0a0a', .02), (.24, .045, '#ecf0f4', .02), (.56, .076, '#0c0a0a', -.03), (.56, .065, '#ecf0f4', -.03), (.93, .041, '#0c0a0a', 0), (.93, .032, '#ecf0f4', 0)])
    F['clown'] = [fish(**{**oval, 'wid': [(0, .015), (.03, .040), (.09, .075), (.2, .11), (.4, .12), (.7, .08), (.9, .035), (1, .02)]}, col=clown, fin=lambda s, v: lerp(base(s, '#ea6414'), srgb('#0c0a0a'), smooth(1.2, 1.25, s) + 0 * v), tail=(.19, .14, -.12), iris=(.6, .26, .06), bend=b, pect=.2, seed=i, clear=.5) for i, b in enumerate((.06, -.05))], dict(nl=46, nr=34, bump=.7, edge='#ffb070', ek=.15, silver=.04)
    def parrot(s, v):
        c = lerp(base(s, '#2c8f86'), srgb('#3f7fa6'), np.clip(.45 + no(s, v, 8, 3) * .9, 0, .8)); c = lerp(c, srgb('#b0787c'), smooth(-.10, -.80, v + .25 * no(s, v, 12)) * .72); c = lerp(c, srgb('#7a9a58'), np.exp(-((s - .72) / .11) ** 2 - ((v - .1) / .5) ** 2) * .45); c = cs(c, v, .55, .12); hd = smooth(.255, .20, s)
        c = lerp(c, srgb('#3d8f92'), hd * .5); w = .02 * np.sin(s * 60)
        for v0, k in ((.36, .7), (-.02, -.35), (-.34, -.8)): c = lerp(c, srgb('#d08058' if v0 > -.3 else '#4fb8b0'), np.exp(-((v - v0 - k * (s - .13) + w) / .060) ** 2) * hd * smooth(.02, .06, s) * .85)
        return lerp(c, srgb('#a9c4bc'), smooth(.022, .012, s))                    # becco
    F['parrot'] = [fish(**{**oval, 'top': [(0, .012), (.015, .044), (.05, .082), (.10, .122), (.18, .168), (.4, .202), (.65, .172), (.88, .078), (.95, .066), (1, .076)], 'bot': [(0, -.030), (.015, -.052), (.05, -.082), (.10, -.112), (.18, -.150), (.42, -.196), (.65, -.166), (.88, -.076), (.95, -.066), (1, -.076)], 'wid': [(0, .018), (.015, .032), (.05, .052), (.10, .072), (.2, .100), (.4, .110), (.7, .070), (.9, .032), (1, .02)]}, col=parrot, fin=lambda s, v: lerp(lerp(base(s, '#2f86a4'), srgb('#b8748c'), smooth(1.25, 1.45, np.abs(v)) * smooth(1.8, 1.6, np.abs(v)) * (s < .97)), srgb('#c07a6a'), smooth(1.12, 1.16, s) * smooth(1.22, 1.18, s) * .5), tail=(.20, .17, .12), dorsal=(.24, .93, .085), anal=(.56, .92, .070), eye=(.140, .50, .021), iris=(.55, .27, .07), bend=b, ns=190, na=120, seed=i, mouth=-.05) for i, b in enumerate((.05, -.04))], dict(nl=25, nr=17, bump=1.15, edge='#b8857c', ek=.50, silver=.16)
    return F


def fish_mats(k, nl, nr, bump, edge, ek, silver):
    ci = lambda n: n.attr('Col').outputs['Color']
    def sc(n):
        q = n.new('SeparateXYZ', Vector=n.attr('uvw').outputs['Vector']); o = n.new('TexCoord').outputs['Object']; j = n.v('SCALE', n.v('SUBTRACT', n.new('TexNoise', Vector=o, Scale=5.0, Detail=2.0).outputs[1], (.5, .5, .5)), scale=.10)         # file mai perfettamente dritte
        t = n.new('SeparateColor', Color=n.img(IM['scales'], n.v('ADD', n.new('CombineXYZ', X=n.m('MULTIPLY', q.outputs[0], nl / 16), Y=n.m('MULTIPLY', q.outputs[1], nr / 16)).outputs[0], j))); return t.outputs[0], t.outputs[1], t.outputs[2], q.outputs[2]
    def body(n):
        h, u, b, m = sc(n); c = n.new('HueSaturation', Value=n.m('ADD', .82, n.m('MULTIPLY', n.new('ObjectInfo').outputs['Random'], .3)), Color=ci(n)).outputs[0]
        c = n.mix(1.0, c, n.new('CombineColor', **{a: n.m('ADD', 1.0, n.m('MULTIPLY', n.m('SUBTRACT', u, .5), n.m('MULTIPLY', m, w))) for a, w in (('Red', .46), ('Green', .36), ('Blue', .30))}).outputs[0], 'MULTIPLY')
        return n.mix(n.m('MULTIPLY', n.m('MULTIPLY', b, m), n.m('MULTIPLY', ek, n.rng(n.noise(n.new('TexCoord').outputs['Object'], 7, 3), .32, .66, .25, 1.15))), n.mix(n.m('MULTIPLY', n.m('MULTIPLY', n.rng(h, .45, .1), m), .45), c, '#101418'), edge)
    def bp(n): h, u, b, m = sc(n); return n.m('ADD', n.m('MULTIPLY', h, m), n.m('MULTIPLY', n.noise(n.new('TexCoord').outputs['Object'], 70, 5, .65), n.m('SUBTRACT', .48, n.m('MULTIPLY', m, .25)))), min(1.0, bump), .009 * 25 / nl * max(1, bump)
    def ro(n): h, u, b, m = sc(n); return n.m('ADD', .34, n.m('MULTIPLY', u, .24))
    def fin(n):                                                                   # raggi che si biforcano, membrana sottile fra l'uno e l'altro, margine sfrangiato
        q = n.new('SeparateXYZ', Vector=n.attr('uvw').outputs['Vector']); U, T, K = q.outputs; d = n.rng(T, .30, .85, 0, .22); cs = [n.m('COSINE', n.m('MULTIPLY', n.m(op, U, d), 2 * math.pi)) for op in ('ADD', 'SUBTRACT')]
        return n.rng(n.m('MAXIMUM', *cs), .62, 1.0), T, K, U
    def fc(n): p, T, K, U = fin(n); c = ci(n); seg = n.rng(n.m('SINE', n.m('MULTIPLY', T, 150)), -1, 1, .86, 1.06); return n.mix(p, n.mix(.10, c, '#dfeaf0'), n.mix(1.0, n.mix(1.0, c, (.84, .84, .84, 1), 'MULTIPLY'), n.new('CombineColor', Red=seg, Green=seg, Blue=seg).outputs[0], 'MULTIPLY'))
    def fb(n): p, T, K, U = fin(n); return p, .45, .003
    def fa(n):
        p, T, K, U = fin(n); o = n.new('TexCoord').outputs['Object']; ed = n.rng(n.m('ADD', T, n.m('MULTIPLY', n.m('SUBTRACT', n.noise(o, 38, 3), .5), .16)), .93, 1.0, 1, 0)
        return n.m('MULTIPLY', n.m('ADD', n.m('MULTIPLY', p, n.m('SUBTRACT', n.rng(T, .5, 1, .97, .72), K)), n.m('MULTIPLY', K, n.rng(T, .0, 1, 1.25, .85)), clamp=True), ed)
    return [sea('fish_' + k, body, .42, bp, spec=.30, caust=.55, metal=silver, roughn=ro), sea('fin_' + k, fc, .45, fb, trans=.45, spec=.25, caust=.3, alpha=fa), sea('eye_' + k, ci, .04, spec=.7, coat=1, caust=0)]


def heading(yaw, pitch=0.0, roll=0.0): return Matrix.Rotation(math.radians(yaw), 4, 'Y') @ Matrix.Rotation(math.radians(pitch), 4, 'Z') @ Matrix.Rotation(math.radians(roll), 4, 'X')


def at(x, y, z):
    """Punto che SULLO SCHERMO cade in (x, y), alla profondità z."""
    q = (D - z) / D; return Vector(((x - 500) / 100 * q, (500 - y) / 100 * q, z))


def build_fish():
    r = random.Random(21); IM['scales'] = to_image('scales', scale_tex()); K = {}
    for k, (v, mt) in species().items(): ms = fish_mats(k, **mt); K[k] = [g.mesh(k + str(i), ms) for i, g in enumerate(v)]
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
    for i in range(44):                                                           # banco lontanissimo, quasi sciolto nella foschia, dietro il portale
        t = r.random(); x, y, z = 470 + 330 * t + r.gauss(0, 12), 318 - 70 * math.sin(t * 2.6) + r.gauss(0, 13), r.uniform(-12.5, -10)
        if math.hypot(x - 600, y - 380) > 74: add('fusilier', x, y, z, r.uniform(.20, .27), 8 + r.gauss(0, 14), 10 * math.cos(t * 2.6) + r.gauss(0, 7))
    # solisti
    for a in (('idol', 505, 610, .5, .62, 162, 4), ('idol', 452, 640, .1, .52, 170, -3), ('butterfly', 246, 560, 1.0, .56, 20, 3), ('butterfly', 192, 596, .6, .50, 14, -6), ('tang', 590, 668, .7, .50, 196, 5), ('tang', 642, 640, -.2, .44, 188, -4), ('tang', 838, 640, -.6, .42, 200, 2), ('blue', 392, 700, 1.1, .56, 12, -8), ('blue', 556, 735, 1.2, .46, 168, 6),
              ('parrot', 640, 712, .4, .95, 190, -10), ('parrot', 232, 690, -.9, .85, 8, -6), ('clown', 0, 0, 0, 0, 0, 0)):
        if a[4]: add(*a)
    return add


# ---------------------------------------------------------------- tartaruga verde
TS = [(.405, 0), (.225, 0), (.03, 0), (-.165, 0), (-.345, 0)] + [(a, b * k) for k in (1, -1) for a, b in ((.30, .215), (.115, .255), (-.09, .245), (-.275, .175))]      # centri dei 13 scuti


def shell_pt(q, ph):
    """Punto del carapace (x, z, altezza) dal raggio q (0 centro, 1 bordo) e dall'angolo."""
    cx, sz = np.cos(ph), np.sin(ph); ox = .5 * np.sign(cx) * np.abs(cx) ** .95; oz = .405 * sz * (1 + .16 * cx - .10 * cx * cx); ser = 1 + .012 * np.abs(np.sin(ph * 12)) * (cx < .3)
    h = .235 * np.clip(1 - q ** 2.3, 0, 1) ** .75 * (1 + .06 * cx) + .010 * np.exp(-((q - .93) / .05) ** 2); return q * ox * ser, q * oz * ser, h


_q = np.linspace(0, 1, 4001); _x, _z, _h = shell_pt(_q, np.full(4001, 1.2)); _A = np.r_[0, np.cumsum(np.sqrt(np.diff(np.hypot(_x, _z)) ** 2 + np.diff(_h) ** 2))]; _A /= _A[-1]       # arco lungo il profilo → la texture non si stira sul bordo


def ramp(v, stops):
    """Scala di colori: [(valore, '#hex'), ...] → array lineare."""
    x = [a for a, _ in stops]; c = np.array([srgb(h) for _, h in stops]); return stk([np.interp(v, x, c[:, k]) for k in range(3)], -1)


def shell_tex(n=2048):
    """Carapace dipinto dalla natura: ogni scuto con le sue fiamme, anelli di crescita, graffi, alghe, sedimento. → colore, rilievo (unità del modello)."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter
    g = ((np.arange(n) + .5) / n * 2 - 1).astype(np.float32); U, V = np.meshgrid(g, -g); a = np.clip(np.hypot(U, V) / .985, 0, 1); ph = np.arctan2(V, U) % (2 * math.pi); q = np.interp(a, _A, _q); x, z, h = shell_pt(q, ph)
    X3 = stk([x, h, z], -1).astype(np.float32); r = np.random.default_rng(77); F = {k: fbm3(X3, k, 3, k) for k in (4, 9, 24, 60)}
    wx, wz = x + .010 * noise3(X3, 9, 31) + .0035 * noise3(X3, 31, 32), z + .010 * noise3(X3, 9, 33) + .0035 * noise3(X3, 31, 34)                       # giunti mai perfettamente dritti
    d1 = np.full(x.shape, 9., np.float32); d2 = d1.copy(); idx = np.zeros(x.shape, int)
    for k, (cx, cz) in enumerate(TS):
        d = np.hypot(wx - cx, (wz - cz) * (.92 if abs(cz) > .01 else 1.12)); m = d < d1; d2 = np.where(m, d1, np.minimum(d2, d)); d1 = np.where(m, d, d1); idx[m] = k
    qm = .865 + .006 * noise3(X3, 14, 35); pm = ph / (2 * math.pi) * 24 + .05 * noise3(X3, 12, 36); marg = q > qm; seg = np.abs((pm % 1) - .5)
    e = np.where(marg, np.minimum((.5 - seg) * .11, (q - qm) * .45), np.minimum(d2 - d1, (qm - q) * .6)); idx = np.where(marg, 13 + (pm.astype(int) % 24), idx); ns = 37
    par = lambda lo, hi: r.uniform(lo, hi, ns)[idx]
    # fiamme: raggi larghi e fini che partono da un punto diverso in ogni scuto, spezzati e ondulati
    C = np.array(TS + [(0, 0)] * 24); ang = (np.arange(24) + .5) / 24 * 2 * math.pi; bx, bz, _ = shell_pt(np.full(24, 1.03), ang); C[13:, 0], C[13:, 1] = bx, bz
    off = np.where(np.arange(ns) < 13, r.uniform(.035, .085, ns), 0); sx = C[:, 0] - off; sz = C[:, 1] * np.where(np.arange(ns) < 13, r.uniform(.74, .95, ns), 1) + r.normal(0, .012, ns)
    px, pz = x - sx[idx], z - sz[idx]; th = np.arctan2(pz, px) + .30 * noise3(X3, 8, 41) + .13 * noise3(X3, 24, 42); rr = np.hypot(px, pz); c, s = np.cos(th), np.sin(th); id7 = idx * 5.37
    def rays(f, fr, sd): return noise3(stk([c * f + id7, s * f + idx * 2.1, rr * fr + idx * 3.3], -1), 1.0, sd)
    f1 = r.uniform(2.6, 5.2, ns)[idx]; st = rays(f1, 5, 2) * .95 + rays(f1 * 2.6, 9, 3) * .62 + rays(f1 * 6.5, 16, 4) * .34 + rays(f1 * 15, 30, 5) * .24; st = st * par(.55, 1.15) + par(-.38, .30)
    brk = smooth(-.35, .35, F[9] + .5 * F[4] + par(-.15, .35)); core = smooth(.010, .085, rr + .02 * F[9]); st = st * (.25 + .75 * brk) * (.18 + .82 * core) + .36 * F[24] * (1.35 - .75 * core) + .16 * F[60]
    col = ramp(st, [(-1.1, '#120d09'), (-.55, '#231810'), (-.15, '#3c2917'), (.18, '#5d411f'), (.5, '#86612c'), (.85, '#ab8443'), (1.3, '#c4a263')])
    hue = par(-1, 1); col = col * (1 + .22 * par(-1, 1))[..., None] * stk([1 + .06 * hue, 1 + 0 * hue, 1 - .10 * hue], -1)
    # crescita: linee concentriche al bordo dello scuto, usura al centro
    e0 = np.clip(e, 0, None); pr = e0 * 560 + 3.2 * noise3(X3, 11, 51) + idx; ring = np.sin(pr) * .6 + .4 * np.sin(pr * 2.3 + 1); fade = np.exp(-e0 / .055) * smooth(.004, .016, e0) * (.35 + .65 * smooth(-.4, .4, F[9])); col = col * (1 + .13 * ring * fade)[..., None]
    # giunti: solco scuro e stretto, orlo chiaro che va e viene
    w = .0030 * (1 + .55 * noise3(X3, 26, 52)); gro = np.exp(-(e0 / w) ** 2); hal = np.exp(-((e0 - .0062) / .0036) ** 2) * smooth(-.5, .45, noise3(X3, 13, 53) + .3 * F[24]); col = lerp(col, srgb('#a08c5c'), hal * .50); col = lerp(col, srgb('#17110b'), gro * .82)
    # biofilm verde-bruno e sedimento chiaro negli angoli e verso il retro
    al = smooth(.10, .62, F[4] * .75 + F[9] * .55 + .40 * np.exp(-e0 / .02) + .30 * smooth(.2, -.5, x) + .18 * F[60]); col = lerp(col, ramp(F[60] + .5 * F[24], [(-.7, '#23270f'), (.1, '#454a20'), (.8, '#6c6b38')]), al * .52)
    dust = smooth(.22, .75, F[24] * .7 + F[60] * .8 + .35 * F[9] + .25 * np.exp(-e0 / .012)); col = lerp(col, srgb('#8d8567'), dust * .34)
    cor = smooth(.90, 1.02, noise3(X3, 21, 61) + .30 * F[60] + .30 * F[4]); col = lerp(col, lerp(np.ones(col.shape) * srgb('#a07a80'), srgb('#c9b3aa'), smooth(-.3, .5, F[60])), cor * .62)                    # alga corallina incrostante
    # graffi (alcuni a gruppi paralleli) e scheggiature
    im = Image.new('L', (n, n), 0); dr = ImageDraw.Draw(im)
    for k in range(120):
        gx, gy_, an, L = r.uniform(.12, .88) * n, r.uniform(.15, .85) * n, r.normal(.25, .9), n * (.015 + .11 * r.random() ** 2.5); m = 1 if r.random() < .75 else r.integers(3, 6); cv = r.normal(0, .5); lv = int(r.uniform(60, 230))
        for j in range(m):
            o = (j - m / 2) * n * .0042 * r.uniform(.8, 1.3); t = np.linspace(0, 1, 14); aa = an + cv * t; P2 = np.c_[gx - o * math.sin(an) + np.cumsum(np.cos(aa)) * L / 14, gy_ + o * math.cos(an) + np.cumsum(np.sin(aa)) * L / 14]; dr.line([tuple(p) for p in P2], fill=lv, width=int(r.choice([1, 1, 2, 2, 3]) * n / 2048 + .5))
    sc = gaussian_filter(np.asarray(im, np.float32) / 255, .8 * n / 2048) * smooth(-.55, .25, F[24] + .4 * F[60]); chip = smooth(.80, .86, noise3(X3, 42, 62) + .25 * F[60]); col = lerp(col, srgb('#a59a78'), sc * .55); col = lerp(col, srgb('#0f0b08'), chip * .55)
    H = .0052 * smooth(0, .020, e0) - .0050 * gro + .00055 * ring * fade + .0014 * F[24] + .0009 * F[60] + .0012 * al * (F[60] + .6) + .0012 * cor - .0011 * sc - .0014 * chip + .0010 * st * core * .5
    return np.clip(col, .002, .9), H


def skin_tex(L, half, rad, plate, seed, w=1024, h=512):
    """Pelle a scaglie: poligoni di misura variabile rad(t, c), pelle nuda e rugosa dove plate(t, c)=0. t lungo l'arto, c di traverso (-1..1). → colore, rilievo."""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed); t, c = np.meshgrid((np.arange(w) + .5) / w, 1 - 2 * (np.arange(h) + .5) / h); X = t * L; Y = c * half(t); S = []
    ct = r.uniform(0, 1, 9000); cc = r.uniform(-1, 1, 9000); pts = np.c_[ct * L, cc * half(ct)]; rd = rad(ct, cc) * r.uniform(.86, 1.12, 9000); keep = np.zeros((0, 2)); kr = np.zeros(0)
    for p, q in zip(pts, rd):                                                     # semina a distanza minima variabile
        if not len(keep) or np.min(np.hypot(*(keep - p).T) - .5 * (kr + q)) > 0: keep = np.vstack([keep, p]); kr = np.append(kr, q)
    p3 = stk([X, Y, 0 * X + seed], -1).astype(np.float32); wob = .0060; q2 = np.c_[(X + wob * noise3(p3, 24, 1) + wob * .4 * noise3(p3, 70, 5)).ravel(), (Y + wob * noise3(p3, 24, 2) + wob * .4 * noise3(p3, 70, 6)).ravel()]
    d, i = cKDTree(keep).query(q2, k=2); e = ((d[:, 1] - d[:, 0]) / 2).reshape(X.shape); i = i[:, 0].reshape(X.shape); sz = kr[i]; f1, f2, f3 = fbm3(p3, 18, 3, 3), fbm3(p3, 60, 3, 4), fbm3(p3 * [1, .35, 1], 90, 2, 7)
    pl = np.clip(plate(t, c) + .30 * f1, 0, 1); u = r.uniform(0, 1, len(keep))[i]; lw = (.0011 + .020 * sz) * (1 + .75 * f1 + .35 * f2)
    pc = ramp(u + .30 * f1 + .18 * f2, [(-.2, '#17120c'), (.35, '#2b2116'), (.7, '#43341f'), (1.2, '#5e4b2c')]); pc = pc * (1 + .35 * smooth(.55, .1, e / (sz * .5)) * (r.uniform(-.6, 1, len(keep))[i]))[..., None]
    bare = ramp(f1 * .7 + f2 * .5, [(-.8, '#5c5038'), (0, '#8b7c58'), (.8, '#b0a27a')]); seam = ramp(f2 + f1, [(-.9, '#57503a'), (0, '#8a7d58'), (.9, '#ab9d74')])
    m = smooth(lw * .55, lw * 1.35, e) * pl; col = lerp(lerp(bare, seam, smooth(lw * 1.6, lw * .5, e) * (.35 + .65 * pl)), pc, m); wr = 1 - np.abs(np.clip(f3 * 1.3, -1, 1)); col = col * (1 - .30 * (1 - m) * smooth(.86, 1, wr))[..., None]
    col = lerp(col, srgb('#77704f'), smooth(.25, .9, f2 + .5 * f1) * .28); H = .0030 * smooth(0, .55, e / (sz * .5)) * (.35 + .65 * pl) - .0016 * smooth(.80, 1, wr) * (1.15 - m) + .0007 * f2
    return np.clip(col, .003, .9), H


def turtle():
    from scipy.ndimage import map_coordinates, gaussian_filter
    col, H = shell_tex(); IM['shell'] = to_image8('shell', col); IM['shell_h'] = to_image('shell_h', H * 100)
    g = Geo(); nr, na = 300, 720; q = np.linspace(.002, 1, nr)[:, None] ** .72; ph = np.arange(na) * 2 * math.pi / na; x, z, h = shell_pt(q, ph[None] * np.ones((nr, 1))); a = np.interp(q, _A * 0 + _q, _A) * .985
    u, v = .5 + .5 * a * np.cos(ph), .5 + .5 * a * np.sin(ph); n = H.shape[0]; y = h + map_coordinates(gaussian_filter(H, 5), [(1 - v) * n - .5, u * n - .5], order=1, mode='nearest')
    g.grid(stk([x, y, z], -1)[:, ::-1], .5, None, True, 0, stk([u, v, 0 * u], -1)[:, ::-1])
    yb = -.085 * (1 - q ** 3.2) + .0 * ph; g.grid(stk([x * .985, yb, z * .985], -1), .5, srgb('#cbb987'), True, 3)
    r = np.random.default_rng(6)
    for k in range(8):                                                           # balani: piccoli crateri di calcare incollati al guscio
        q0, p0, R = r.uniform(.35, .97), r.uniform(0, 6.283), r.uniform(.0055, .0125); P0, Pq, Pp = (np.array(shell_pt(np.array(a_), np.array(b_)))[[0, 2, 1]] for a_, b_ in ((q0, p0), (q0 - .01, p0), (q0, p0 + .01))); nn = unit(np.cross(Pp - P0, Pq - P0)); nn = nn * np.sign(nn[1] + 1e-6); e1 = unit(Pq - P0); e2 = np.cross(nn, e1); an = np.arange(30) * 2 * math.pi / 30
        rows = [(1.0, -.15, .55), (.93, .18, .75), (.74, .42, .95), (.52, .55, 1.0), (.40, .53, .8), (.30, .30, .25), (.05, .12, .12)]; rib = 1 + .09 * np.sign(np.sin(an * 6)) * np.abs(np.sin(an * 6)) ** .5
        g.grid(stk([P0 + R * (w_ * rib * (1 + .12 * np.sin(an + k)))[:, None] * (np.cos(an)[:, None] * e1 + np.sin(an)[:, None] * e2) + R * hh * nn for w_, hh, _ in rows]), .5, stk([np.ones((30, 3)) * srgb('#8f8870') * c_ * (1 - .25 * np.abs(np.cos(an * 6)))[:, None] for _, _, c_ in rows]), True, 3)
    def loft(P0, top, bot, wid, L):
        s = np.linspace(0, 1, 150) ** 1.25; a = np.arange(96) * 2 * math.pi / 96; yt, yb, w = curve(top, s), curve(bot, s), curve(wid, s); v = np.sin(a); c = 1 - 2 * np.arccos(np.clip(v, -1, 1)) / math.pi
        g.grid(stk([P0[0] - s[:, None] * L * np.ones(96), P0[1] + (yt + yb)[:, None] / 2 + (yt - yb)[:, None] / 2 * v, P0[2] + w[:, None] * np.cos(a)], -1), np.clip(.62 + .5 * v, 0, 1)[None] * np.ones((150, 1)), None, True, 1, stk([s[:, None], (.5 + .5 * c) * np.ones((150, 1)), 0 * v], -1))
    H_ = (.80, .035, 0)                                                                                                                # testa con becco, collo che rientra nel guscio
    loft(H_, [(0, -.010), (.012, .012), (.05, .034), (.15, .061), (.30, .082), (.45, .080), (.62, .066), (1, .075)], [(0, -.028), (.012, -.042), (.05, -.057), (.15, -.067), (.30, -.074), (.45, -.076), (.62, -.075), (1, -.09)], [(0, .006), (.012, .021), (.05, .037), (.15, .054), (.30, .068), (.45, .066), (.62, .060), (1, .11)], .46)
    for sd in (1, -1):
        c = np.array([.722, .062, sd * .0535]); th = np.linspace(.01, 1.5, 16)[:, None]; p2 = np.arange(32) * 2 * math.pi / 32; ax = unit([.35, .25, sd * .9]); u = unit(np.cross(ax, [0, 1, 0])); v = np.cross(ax, u); er = .0205
        g.grid(c + er * (np.cos(th)[..., None] * np.ones((1, 32, 1)) * ax * .7 + (np.sin(th) * np.cos(p2))[..., None] * u + (np.sin(th) * np.sin(p2))[..., None] * v), 0, np.where(th < .75, .004, .035)[..., None] * np.ones((1, 32, 3)) * [1, .75, .45], True, 2)
        k = np.linspace(0, 2 * math.pi, 57); w = np.linspace(0, 1, 12)[:, None]; op = .60 + .42 * np.abs(np.cos(k)) ** 1.6 + .05 * np.cos(k); tt = op + (1.95 - op) * w; rl = er * (1.10 + .10 * np.exp(-((w - .10) / .10) ** 2) - .05 * w + .035 * np.sin(w * 30) * (1 - w) * w * 3)      # palpebre: pelle che scivola sull'occhio, apertura a mandorla
        g.grid(c - ax * er * .12 + rl[..., None] * ((np.cos(tt) * .80)[..., None] * ax + (np.sin(tt) * np.cos(k))[..., None] * u + (np.sin(tt) * np.sin(k))[..., None] * v), .8, None, False, 1, stk([.80 + .16 * np.abs(k / math.pi - 1), .62 + .12 * w, 0 * k], -1))
    def flip(root, out, fwd, L, chord, th, sweep, droop, sd, tex):
        """Pinna: spina curva, corda variabile, profilo alare."""
        nt, na = 200, 72; t = np.linspace(0, 1, nt); a = np.arange(na) * 2 * math.pi / na; out, fwd = unit(out), unit(fwd); up = -unit(np.cross(fwd, out)) * sd; out = unit(out)
        sp = np.array(root) + np.outer(L * (t - .12 * t ** 3), out) + np.outer(L * sweep * (.30 * np.sin(t * 1.9) - 1.05 * t ** 2.1), fwd) + np.outer(L * droop * t ** 1.7, up); dt = np.gradient(sp, axis=0); dt /= np.linalg.norm(dt, axis=1, keepdims=True)
        cd = np.cross(np.broadcast_to(up, dt.shape), dt) * sd; cd /= np.linalg.norm(cd, axis=1, keepdims=True); nn = np.cross(dt, cd) * sd; c, h = curve(chord, t), curve(th, t)
        ca = np.cos(a); edge = 1 + (.035 * noise3(np.c_[t * 13, 0 * t, 0 * t + sd + tex], 1.0, 4) + .02 * noise3(np.c_[t * 37, 0 * t, 0 * t + sd], 1.0, 5))[:, None] * np.clip(-ca, 0, 1) ** 2          # bordo d'uscita un po' irregolare
        fold = 1 + .10 * np.sin(t * 60 + 3 * np.sin(t * 9))[:, None] * smooth(.30, .02, t)[:, None]                                    # pieghe alla radice
        V = sp[:, None] + c[:, None, None] * ((ca[None] - .15) * edge)[..., None] * cd[:, None] + (h[:, None] * fold * np.sin(a) * (.75 + .35 * ca))[..., None] * nn[:, None]
        g.grid(V, np.clip(.5 + .55 * np.sin(a) + .30 * ca ** 3, 0, 1)[None] * np.ones((nt, 1)), None, True, 1, stk([t[:, None], (.5 + .5 * ca) * np.ones((nt, 1)), tex], -1))
    fc, ft = [(0, .085), (.15, .098), (.35, .112), (.55, .098), (.8, .062), (.95, .030), (1, .004)], [(0, .055), (.15, .042), (.4, .027), (.7, .015), (1, .004)]
    flip((.30, -.012, .27), (.42, -.12, 1), (1, 0, -.35), .74, fc, ft, .62, .42, 1, 1.); flip((.30, -.012, -.27), (.42, .10, -1), (1, 0, .35), .74, fc, ft, .62, -.52, -1, 2.)
    rc, rt = [(0, .05), (.3, .075), (.7, .085), (.93, .05), (1, .006)], [(0, .035), (.4, .020), (1, .004)]
    flip((-.36, -.02, .18), (-.75, -.05, .75), (.8, 0, .6), .33, rc, rt, .25, .15, 1, 3.); flip((-.36, -.02, -.18), (-.75, .02, -.75), (.8, 0, -.6), .33, rc, rt, .25, -.12, -1, 3.)
    g.tube([(-.44, -.03, 0), (-.52, -.035, 0), (-.58, -.03, 0)], (.03, .018, .006), 10, (.6, .8), mat=3, col=tuple(srgb('#7a6a48')))
    # scaglie: grandi sul bordo d'attacco, minute al centro, pelle nuda e chiara verso la coda dell'ala e la radice
    fr = lambda t, c: np.where(c > .55, .050, np.where(c > .1, .034, .026)) * (1 + .25 * smooth(.5, 1, t)) * (.70 + .30 * smooth(.05, .25, t)); fp = lambda t, c: (.55 + .75 * smooth(-.75, .0, c)) * (.30 + .75 * smooth(.02, .22, t))
    hr = lambda t, c: np.where((t < .62) & (c > -.2), .040, .020); hp = lambda t, c: smooth(-.75, -.05, c) * (1.15 - .55 * smooth(.5, .75, t))
    tx = [skin_tex(.46, lambda t: .115 + 0 * t, hr, hp, 11), skin_tex(.80, lambda t: np.maximum(curve(fc, t), .03), fr, fp, 12), skin_tex(.80, lambda t: np.maximum(curve(fc, t), .03), fr, fp, 13), skin_tex(.34, lambda t: np.maximum(curve(rc, t), .03), lambda t, c: np.where(c > .3, .036, .026), fp, 14)]
    hc, hh = tx[0]; t, c = np.meshgrid((np.arange(1024) + .5) / 1024, 1 - 2 * (np.arange(512) + .5) / 512); p3 = stk([t * 1.0, c * .5, 0 * t], -1).astype(np.float32); f = fbm3(p3, 26, 3, 3)                    # becco di corno e taglio della bocca
    bk = smooth(.155, .085, t + .02 * f + .05 * np.abs(c)); hc = lerp(hc, ramp(.8 * fbm3(p3 * [1, 5, 1], 9, 3, 4) + .4 * f, [(-.8, '#3d3322'), (0, '#6b5a3a'), (.8, '#96845a')]), bk * .9); hh = hh * (1 - .8 * bk) + .0006 * f * bk; cut = np.exp(-((c + .30 - .5 * t + .02 * f) / .020) ** 2) * smooth(.34, .28, t); hc = lerp(hc, srgb('#0d0a07'), cut * .9); hh = hh - .0035 * cut; tx[0] = (hc, hh)
    IM['skin'] = to_image8('skin', np.concatenate([a for a, _ in tx])); IM['skin_h'] = to_image('skin_h', np.concatenate([b for _, b in tx]) * 100); return g


def build_turtle(x, y, z, size, M):
    ci = lambda n: n.attr('Col').outputs['Color']; vec = lambda n: n.attr('uvw').outputs['Vector']; sx = lambda n, c: n.new('SeparateColor', Color=c).outputs[0]; g = turtle()
    def oc(n): return n.new('TexCoord').outputs['Object']
    def shell(n): o = oc(n); return n.new('HueSaturation', Value=n.rng(n.noise(o, 150, 4, .7), .25, .75, .84, 1.16), Color=n.img(IM['shell'], vec(n), 'EXTEND')).outputs[0]
    def shell_b(n): o = oc(n); return n.m('ADD', sx(n, n.img(IM['shell_h'], vec(n), 'EXTEND')), n.m('MULTIPLY', n.noise(o, 210, 4, .7), .10)), 1.0, .010
    def suv(n):                                                                   # atlante: testa, pinna, pinna, zampe (dall'alto in basso)
        q = n.new('SeparateXYZ', Vector=vec(n)); return n.new('CombineXYZ', X=q.outputs[0], Y=n.m('DIVIDE', n.m('ADD', n.m('MINIMUM', n.m('MAXIMUM', q.outputs[1], .004), .996), n.m('SUBTRACT', 3.0, q.outputs[2])), 4.0)).outputs[0]
    def skin(n):
        c = n.img(IM['skin'], suv(n), 'EXTEND'); t = n.attr('tip').outputs['Factor']; under = n.mix(.30, n.mix(n.rng(n.noise(oc(n), 14), .35, .7), '#cdbf95', '#a08c62'), c); return n.new('HueSaturation', Value=n.rng(n.noise(oc(n), 120, 4, .7), .25, .75, .85, 1.15), Color=n.mix(n.rng(t, .26, .50), under, c)).outputs[0]
    def skin_b(n): return n.m('ADD', sx(n, n.img(IM['skin_h'], suv(n), 'EXTEND')), n.m('MULTIPLY', n.noise(oc(n), 170, 4, .7), .09)), 1.0, .010
    wet = lambda a, b, s: (lambda n: n.rng(n.noise(oc(n), s, 4, .65), .3, .7, a, b))
    me = g.mesh('turtle', [sea('shell', shell, .5, shell_b, spec=.34, caust=.62, roughn=wet(.34, .66, 22)), sea('skin', skin, .55, skin_b, spec=.30, caust=.70, roughn=wet(.42, .66, 30)), sea('teye', ci, .04, spec=.9, coat=1, caust=0),
                           sea('calc', ci, .8, lambda n: (n.noise(oc(n), 180, 4, .7), .5, .003), spec=.2, caust=.6)])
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
    def bc(n):
        p = n.new('TexCoord').outputs['Object']; w = n.m('MULTIPLY', n.rng(n.noise(p, 44, 5, .7), .28, .72, .84, 1.14), n.rng(n.vor(p, 62).outputs['Distance'], .10, .26, 1.22, 1.0)); return n.mix(1.0, n.mix(n.rng(n.noise(p, 9, 4, .7), .5, .75, 0, .35), ci(n), '#c86a1c'), n.new('CombineColor', Red=w, Green=w, Blue=w).outputs[0], 'MULTIPLY')
    bell = sea('bell', bc, .34, lambda n: (n.m('SUBTRACT', n.noise(n.new('TexCoord').outputs['Object'], 40, 5, .65), n.m('MULTIPLY', n.vor(n.new('TexCoord').outputs['Object'], 62).outputs['Distance'], .5)), .13, .010), spec=.22, trans=.55, caust=0, emit=lambda n: (bc(n), .42), alpha=lambda n: n.m('ADD', n.m('MULTIPLY', n.m('POWER', edge(n), 1.6), .55), n.m('ADD', .55, n.m('MULTIPLY', n.attr('tip').outputs['Factor'], .5)), clamp=True))
    arms = sea('arms', ci, .5, spec=.15, trans=.5, caust=0, emit=glow(.34), alpha=lambda n: n.m('MULTIPLY', n.m('ADD', .26, n.m('MULTIPLY', edge(n), .75), clamp=True), n.rng(n.m('SUBTRACT', n.m('MULTIPLY', n.noise(n.new('TexCoord').outputs['Object'], 24, 3), 1.5), n.attr('tip').outputs['Factor']), -.20, .02))); tent = sea('tent', ci, .4, trans=.3, caust=0, emit=glow(.36), alpha=lambda n: .62)
    put(jelly().mesh('jelly', [bell, arms, tent]), 0, M=Matrix.Translation(at(x, y, z)) @ M @ Matrix.Scale(size, 4))


# ---------------------------------------------------------------- particelle sospese e bolle
def snow_tex(m=8, c=96):
    """64 particelle diverse viste da una macchina fotografica: fiocchi di neve marina, filamenti, dischi fuori fuoco, copepodi. → solo opacità."""
    from scipy.ndimage import gaussian_filter
    r = np.random.default_rng(15); g = (np.arange(c) + .5) / c * 2 - 1; X, Y = np.meshgrid(g, g); R = np.hypot(X, Y); T = np.zeros((m * c, m * c)); safe = smooth(.98, .80, R)
    for k in range(m * m):
        n = lambda f, s=0: noise3(stk([X, Y, np.full_like(X, k * 3.7 + s)], -1), f, 5); a = np.zeros_like(X)
        if k < 26:                                                                # fiocchi: grumi irregolari con filamenti
            e = r.uniform(.55, 1); b = r.uniform(0, 3); x, y = X * math.cos(b) + Y * math.sin(b), (Y * math.cos(b) - X * math.sin(b)) / e; q = np.hypot(x, y); a = smooth(.62, .10, q + .42 * n(2.6) + .22 * n(6, 1)) * (.55 + .45 * smooth(-.5, .6, n(9, 2))); a = gaussian_filter(a, r.uniform(.8, 2.2))
        elif k < 38:                                                              # filamenti e fibre arricciate
            p = np.array([r.uniform(-.6, .6), r.uniform(-.6, .6)]); d = r.uniform(0, 6.28); w = r.normal(0, .05)
            for _ in range(int(r.uniform(60, 170))): w += r.normal(0, .02); w *= .97; d += w; p = np.clip(p + .012 * np.array([math.cos(d), math.sin(d)]), -.8, .8); a[int((p[1] + 1) / 2 * c), int((p[0] + 1) / 2 * c)] = 1
            a = gaussian_filter(a, r.uniform(.8, 1.5)); a = a / a.max() * .8
        elif k < 54:                                                              # fuori fuoco: dischi molli, orlo appena più chiaro
            q = R * (1 + .10 * n(1.6)); s = r.uniform(.10, .30); a = smooth(.80, .80 - s, q) * (.50 + .30 * smooth(.35, .72, q) + .25 * n(3, 1))
        elif k < 60:                                                              # copepodi: corpo a goccia, antenne, coda
            b = r.uniform(0, 6.28); x, y = X * math.cos(b) + Y * math.sin(b), Y * math.cos(b) - X * math.sin(b); w = .15 * np.sqrt(np.clip(1 - ((x + .05) / .42) ** 2, 0, 1)) * (1 + .5 * x); a = smooth(.03, -.02, np.abs(y) - w) * (w > .01) * (.45 + .4 * n(9))
            for sd in (1, -1): a = np.maximum(a, .6 * smooth(.022, .0, np.abs(y - sd * (.10 + .55 * (1 - ((x - .30) / .45 + .6) ** 2 * .6) * (x < .34)) * smooth(.42, .1, x))) * (x > -.1) * (x < .36)); a = np.maximum(a, .7 * smooth(.02, 0, np.abs(y - sd * .05 - sd * .2 * (-.42 - x))) * (x < -.42) * (x > -.74))
            a = gaussian_filter(a, .9)
        else:                                                                     # aggregati di granelli
            for _ in range(9): p = r.normal(0, .26, 2); a = np.maximum(a, smooth(.12, .03, np.hypot(X - p[0], Y - p[1]) * r.uniform(.8, 1.8)))
            a = gaussian_filter(a, 1.2)
        i, j = divmod(k, m); T[i * c:i * c + c, j * c:j * c + c] = np.clip(a, 0, 1) * safe
    return T


def build_snow():
    r = np.random.default_rng(9); IM['snow'] = to_image('snow', snow_tex()); V, UV, A, C = [], [], [], []; k = 0; Q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
    while k < 4300:                                                               # le ultime 2100: nuvola di plancton attorno al portale
        z = r.uniform(-5, 7.5); x, y = r.uniform(80, 920), r.uniform(80, 900); fine = k >= 2200
        if fine: z = r.uniform(-2.5, 2.2); q, w = 150 * r.random() ** .62, r.uniform(0, 6.283); x, y = 600 + q * 1.15 * math.cos(w), 378 + q * .9 * math.sin(w)
        if math.hypot(x - 500, y - 500) > 440: continue
        near = max(0, z - 1.5) / 6; blur = near > .12 or r.random() < .05
        if blur: t, s, a = r.integers(38, 54), .012 + .050 * near ** 1.4 * r.uniform(.3, 1), r.uniform(.10, .30) * (1 - .55 * near)
        else:
            u = r.random(); t = r.integers(0, 26) if u < .80 else r.integers(26, 38) if u < .90 else r.integers(54, 60) if u < .925 else r.integers(60, 64); s = .0045 + .0040 * r.random() + .019 * r.random() ** 7; a = .14 + .66 * r.random() ** 1.6
            if t >= 26: s = s * 1.6 + .008
            if fine: s *= .80
        s *= (D - z) / D; c = np.array(at(x, y, z)); w = r.uniform(0, 6.283); sq = np.array([1, r.uniform(.6, 1)]); q = Q * sq @ np.array([[math.cos(w), math.sin(w)], [-math.sin(w), math.cos(w)]])
        V.append(c + np.c_[q * s, np.zeros(4)]); UV.append((np.array([t % 8, 7 - t // 8]) + (Q + 1) / 2) / 8); A += [a * (.80 + .35 * smooth(700, 100, y))] * 4; C += [ramp(r.random(), [(0, '#93cbdf'), (.6, '#b9dde2'), (1, '#d3dccb')])] * 4; k += 1
    g = Geo(); g.V, g.F, g.M, g.T, g.C = [np.concatenate(V)], [np.arange(4 * k).reshape(k, 4)], [np.zeros(k)], [np.array(A)], [np.array(C)]; g.U = [np.c_[np.concatenate(UV), np.zeros(4 * k)]]; g.n = 4 * k; g.uv = True
    m = bpy.data.materials.new('snow'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); f = n.m('MULTIPLY', n.new('SeparateColor', Color=n.img(IM['snow'], n.attr('uvw').outputs['Vector'])).outputs[0], n.attr('tip').outputs['Factor'])
    mx = n.new('MixShader', Fac=f); nt.links.new(n.new('BsdfTransparent').outputs[0], mx.inputs[1]); nt.links.new(n.new('Emission', Color=n.attr('Col').outputs['Color'], Strength=.80).outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling = 'NONE'
    o = put(g.mesh('snow', [m]), (0, 0, 0)); o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False; o.visible_transmission = False
    # bolle d'aria vere: aria dentro l'acqua (indice 1/1,33), quindi rifrazione e riflessione totale verso il bordo; le grandi sono schiacciate e tremolanti
    m = bpy.data.materials.new('bubble'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); nt.links.new(n.new('BsdfGlass', Color=(1, 1, 1, 1), Roughness=0.0, IOR=1 / 1.333).outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); ms = []
    for k in range(5):
        th = np.linspace(.004, math.pi - .004, 72)[:, None]; ph = np.arange(120) * 2 * math.pi / 120; p = stk([np.sin(th) * np.cos(ph), np.cos(th) * np.ones_like(ph), np.sin(th) * np.sin(ph)], -1); g = Geo(); g.grid(p * (1 + .055 * k / 4 * noise3(p, 1.3, k + 3) * 2)[..., None] * [1, 1 - .085 * k, 1], 1, None, True); ms.append(g.mesh('bubble' + str(k), [m]))
    B = [(634, 352, .030), (641, 338, .018), (627, 331, .013), (648, 318, .022), (560, 428, .016), (566, 412, .010), (446, 560, .034), (452, 528, .022), (441, 500, .040), (456, 470, .018), (447, 446, .027), (438, 418, .014), (452, 390, .021), (446, 352, .030), (455, 322, .015), (440, 296, .022), (780, 330, .018), (786, 306, .012), (330, 520, .015)]
    for x, y, s in list(B):                                                       # ogni bolla si porta dietro qualche bollicina
        for _ in range(4): B.append((x + r.normal(0, 7), y + r.normal(4, 13), s * r.uniform(.10, .38)))
    for x, y, s in B:
        if s < .020 and r.random() < .4: s *= .8
        o = put(ms[min(4, int(max(0, s - .012) * 170))], at(x, y, 1.2), (s,) * 3, (r.normal(0, .15), r.uniform(0, 6), r.normal(0, .15))); o.visible_shadow = False


def post(a, x, y, w):
    """Grana del sensore: appena visibile, toglie le bande dal blu dell'acqua. La stessa a ogni ingrandimento."""
    a = np.array(a, np.float32); g = np.random.default_rng(int(x * 7 + y * 13 + w)); n = g.standard_normal(a.shape[:2], np.float32) * .0052; k = 1.15 - .5 * a[..., 1]
    for c in range(3): a[..., c] += (n + g.standard_normal(n.shape, np.float32) * .0022) * k                                      # un canale alla volta: poca memoria anche a 5200 px
    return np.clip(a, 0, 1, out=a)


def build():
    s = zl.reset(12); c = s.cycles; c.max_bounces = 6; c.diffuse_bounces = 0; c.glossy_bounces = 2; c.transmission_bounces = 5; c.transparent_max_bounces = 24; c.adaptive_threshold = .04
    s.view_settings.look = 'None'; s.view_settings.view_transform = 'Khronos PBR Neutral'
    IM['water'] = to_image('water', water_image()); IM['caustic'] = to_image('caustic', caustic_image())
    zl.camera(D)
    # sfondo d'acqua
    m = bpy.data.materials.new('bg'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); n = N(nt); uv = n.v('ADD', n.v('SCALE', n.v('SUBTRACT', n.new('TexCoord').outputs['UV'], (.5, .5, 0)), scale=8.0), (.5, .5, 0)); em = n.new('Emission', Color=n.img(IM['water'], uv, 'EXTEND')); nt.links.new(em.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling = 'NONE'
    bpy.ops.mesh.primitive_plane_add(size=80 * (D + 40) / D, location=(0, 0, -40)); bpy.context.object.data.materials.append(m); bpy.context.object.visible_shadow = False
    # luce: ambiente blu dall'alto, sole filtrato, flash caldo del subacqueo vicino alla camera
    nt = s.world.node_tree; n = N(nt); g = n.new('SeparateXYZ', Vector=n.new('TexCoord').outputs['Generated']).outputs[1]; bg = nt.nodes.get('Background') or nt.nodes.new('ShaderNodeBackground')
    nt.links.new(n.mix(n.rng(g, -.5, .9), '#134a72', '#9fe0f5'), bg.inputs[0]); bg.inputs[1].default_value = 1.05
    zl.sun(SUN, 4.2, 5, (1.0, .97, .86)); a = zl.area((-4, 2.5, 9), (0, -2.2, 0), 2.0, 1900, (1, .88, .74)); a.visible_camera = False
    build_ground(); build_reef(); add = build_fish()
    ax, az = -.05, .15; ay = gy(ax, az) + .75                                      # pesci pagliaccio nel loro anemone
    for dx, dy, dz, q, yaw, pit in ((-.16, .16, .34, .33, 205, 10), (.24, .10, .40, .27, 18, 14), (.02, .34, .10, .24, 170, -8)): add('clown', 0, 0, 0, q, yaw, pit, Vector((ax + dx, ay + dy, az + dz)))
    build_turtle(705, 505, 1.2, 1.75, Matrix.Rotation(math.radians(14), 4, 'Z') @ Matrix.Rotation(math.radians(-22), 4, 'Y') @ Matrix.Rotation(math.radians(46), 4, 'X'))
    build_jelly(305, 205, .6, 1.0, Matrix.Rotation(math.radians(-15), 4, 'Z') @ Matrix.Rotation(math.radians(14), 4, 'X')); build_snow()
    import gc, ctypes; gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError: pass


if __name__ == '__main__':
    zl.main(12, build, details=[(600, 380, 240)], spp=(24, 48, 48), post=post)
