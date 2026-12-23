"""20 — Alveare: macrofotografia di un favo con api operaie (cera, miele, polline, covata, peli veri)."""
import bpy, math, os
import numpy as np
import zl
from zl import lin

# ================================================================ piccoli aiuti per i nodi
class Nodi:
    """Scorciatoie per costruire materiali: ogni metodo ritorna il socket d'uscita."""
    def __init__(s, nome, **kw):
        s.m, s.b = zl.material(nome, **kw); s.t = s.m.node_tree

    def n(s, tipo, ins=(), **props):
        k = s.t.nodes.new('ShaderNode' + tipo)
        for a, v in props.items(): setattr(k, a, v)
        for a, v in dict(ins).items(): s.set(k.inputs[a], v)
        return k

    def set(s, sock, v):
        if isinstance(v, str): v = lin(v)
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        else: sock.default_value = v

    def bsdf(s, **ins):
        for a, v in ins.items(): s.set(s.b.inputs[a.replace('_', ' ')], v)
        return s

    def pos(s): return s.n('NewGeometry').outputs['Position']
    def obj(s): return s.n('TexCoord').outputs['Object']
    def attr(s, nome, out='Factor'): return s.n('Attribute', attribute_name=nome).outputs[out]
    def z(s, v): return s.n('SeparateXYZ', {0: v}).outputs[2]
    def scala(s, v, k): return s.n('VectorMath', {0: v, 1: k}, operation='MULTIPLY').outputs[0]
    def noise(s, v, scale, det=4, rough=.55, dist=0.0): return s.n('TexNoise', {'Vector': v, 'Scale': scale, 'Detail': det, 'Roughness': rough, 'Distortion': dist}).outputs['Factor']
    def voro(s, v, scale, feat='F1', out='Distance', rnd=1.0): return s.n('TexVoronoi', {'Vector': v, 'Scale': scale, 'Randomness': rnd}, feature=feat).outputs[out]
    def math(s, op, a, b=0.0, c=0.0, clamp=False): return s.n('Math', {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]
    def rng(s, v, a, b, c=0.0, d=1.0): return s.n('MapRange', {'Value': v, 'From Min': a, 'From Max': b, 'To Min': c, 'To Max': d}).outputs[0]
    def bump(s, h, forza=.5, dist=.02, norm=None):
        k = s.n('Bump', {'Height': h, 'Strength': forza, 'Distance': dist})
        if norm is not None: s.set(k.inputs['Normal'], norm)
        return k.outputs[0]

    def ramp(s, f, punti, interp='LINEAR'):
        k = s.n('ValToRGB', {0: f}); e = k.color_ramp; e.interpolation = interp
        while len(e.elements) < len(punti): e.elements.new(.5)
        for el, (p, c) in zip(e.elements, punti): el.position = p; el.color = lin(c) if isinstance(c, str) else c
        return k.outputs[0]

    def mix(s, f, a, b, modo='MIX'):
        k = s.n('Mix', data_type='RGBA', blend_type=modo); s.set(k.inputs[0], f); s.set(k.inputs[6], a); s.set(k.inputs[7], b); return k.outputs[2]

    def shader(s, sock): s.t.links.new(sock, next(n for n in s.t.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])


def ambiente(nome, forza=1.0, rot=(0, 0, 0)):
    """Come zl.world_hdri, ma cerca gli HDRI nella cartella dati indicata da Blender (il modulo bpy li tiene altrove)."""
    nt = bpy.context.scene.world.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    env = N.new('ShaderNodeTexEnvironment'); env.image = bpy.data.images.load(os.path.join(bpy.utils.system_resource('DATAFILES'), 'studiolights', 'world', nome + '.exr'), check_existing=True)
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = [math.radians(a) for a in rot]
    b = N.new('ShaderNodeBackground'); b.inputs[1].default_value = forza; o = N.new('ShaderNodeOutputWorld')
    L.new(tc.outputs['Generated'], mp.inputs[0]); L.new(mp.outputs[0], env.inputs[0]); L.new(env.outputs[0], b.inputs[0]); L.new(b.outputs[0], o.inputs[0])


# ================================================================ geometria numpy → Blender
def mesh(nome, V, F, mat, attrs=(), smooth=True):
    """V (n,3); F = lista di array (k,3|4); attrs = {nome: (n,) oppure (n,4)}."""
    F = F if isinstance(F, (list, tuple)) else [F]; F = [np.asarray(f, np.int32) for f in F if len(f)]
    me = bpy.data.meshes.new(nome); me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    loops = np.concatenate([f.ravel() for f in F]); tot = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in F])
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops); me.polygons.add(len(tot))
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32)); me.update(calc_edges=True)
    if smooth: me.polygons.foreach_set('use_smooth', np.ones(len(tot), bool))
    for k, a in dict(attrs).items():
        a = np.asarray(a, np.float32); t = me.attributes.new(k, 'FLOAT_COLOR' if a.ndim == 2 else 'FLOAT', 'POINT')
        t.data.foreach_set('color' if a.ndim == 2 else 'value', a.ravel())
    me.validate(); o = bpy.data.objects.new(nome, me); bpy.context.collection.objects.link(o)
    if mat: me.materials.append(mat)
    return o


def griglia(nu, nv, chiuso=True):
    """Facce di una griglia nu×nv (v ciclico se chiuso)."""
    i = np.arange(nu - 1)[:, None] * nv; j = np.arange(nv if chiuso else nv - 1)[None]; k = (j + 1) % nv
    return np.stack([i + j, i + k, i + nv + k, i + nv + j], -1).reshape(-1, 4)


def orienta(V, F, su=None):
    """Gira le facce in modo che le normali guardino in fuori (o verso `su`)."""
    q = F[0] if isinstance(F, list) else F; a, b, c = V[q[:, 0]], V[q[:, 1]], V[q[:, 2]]; N = np.cross(b - a, c - a); r = (a - V.mean(0)) if su is None else np.asarray(su, float)
    if (N * r).sum() >= 0: return F
    return [f[:, ::-1] for f in F] if isinstance(F, list) else F[:, ::-1]


class Pezzi:
    """Accumula più pezzi in una sola mesh."""
    def __init__(s): s.V, s.F, s.A, s.n = [], [], {}, 0
    def add(s, V, F, **a):
        V = np.asarray(V, float); s.V.append(V)
        for f in (F if isinstance(F, list) else [F]): s.F.append(np.asarray(f) + s.n)
        for k, v in a.items(): v = np.asarray(v, float); s.A.setdefault(k, []).append(np.broadcast_to(v, (len(V),) + v.shape[1:] if v.ndim and len(v) == len(V) else (len(V),) + v.shape))
        s.n += len(V)
    def obj(s, nome, mat, tr=None):
        V = np.concatenate(s.V); tri = [f for f in s.F if f.shape[1] == 3]; q = [f for f in s.F if f.shape[1] == 4]
        F = [np.concatenate(x) for x in (q, tri) if x]
        return mesh(nome, tr(V) if tr else V, F, mat, {k: np.concatenate(v) for k, v in s.A.items()})


def curva(pts, n):
    """Catmull-Rom campionata in n punti (qualsiasi dimensione)."""
    p = np.asarray(pts, float); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); m = len(p) - 3
    t = np.linspace(0, m, n); i = np.minimum(t.astype(int), m - 1); t = (t - i)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


def tubo(C, r, nv=10, su=(0, 0, 1), piatto=1.0):
    """Tubo lungo i punti C con raggio r (scalare o array); piatto = rapporto spessore/larghezza. Ritorna V, F."""
    C = np.asarray(C, float); r = np.broadcast_to(r, len(C)); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    A = np.cross(T, su); A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; B = np.cross(A, T); th = np.arange(nv) / nv * 2 * np.pi
    V = C[:, None] + r[:, None, None] * (A[:, None] * np.cos(th)[None, :, None] + B[:, None] * np.sin(th)[None, :, None] * piatto)
    V = np.concatenate([V.reshape(-1, 3), C[:1] - T[:1] * r[0] * .4, C[-1:] + T[-1:] * r[-1] * .4]); n = len(C) * nv; j = np.arange(nv); k = (j + 1) % nv
    return V, [griglia(len(C), nv)[:, ::-1], np.stack([np.full(nv, n), j, k], 1), np.stack([np.full(nv, n + 1), n - nv + k, n - nv + j], 1)]


def ellissoide(c, r, nu=24, nv=36, rot=None):
    u = np.linspace(.02, np.pi - .02, nu)[:, None]; v = np.arange(nv) / nv * 2 * np.pi
    V = np.stack([np.cos(u) * np.ones(nv), np.sin(u) * np.cos(v), np.sin(u) * np.sin(v)], -1).reshape(-1, 3) * r
    if rot is not None: V = V @ np.asarray(rot).T
    return V + c, orienta(V, griglia(nu, nv))


def campiona(V, F, n, rng, peso=None):
    """n punti casuali sulla superficie con normale; peso(centro, normale) → densità relativa."""
    T = np.concatenate([np.concatenate([f[:, :3], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f for f in (F if isinstance(F, list) else [F])])
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1); ok = A > 1e-12; a, b, c, N, A = a[ok], b[ok], c[ok], N[ok], A[ok]
    N /= A[:, None]; w = A * (peso((a + b + c) / 3, N) if peso else 1); w = np.clip(w, 0, None); i = rng.choice(len(w), n, p=w / w.sum())
    u, v = rng.random((2, n)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    return a[i] + u[:, None] * (b - a)[i] + v[:, None] * (c - a)[i], N[i]


def peli(nome, R, D, lung, raggio, mat, rng, piega=(0, 0, 0), seg=5, tinta=None, ricci=.12, tr=None, punta=.25):
    """Peli veri (curve): R radici, D direzioni, piega = direzione verso cui si incurvano."""
    n = len(R); L = np.broadcast_to(lung, n)[:, None] * rng.uniform(.65, 1.2, (n, 1)); D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    t = np.linspace(0, 1, seg)[None, :, None]; c = rng.normal(0, ricci, (n, 1, 3)); P = R[:, None] + L[:, None] * (D[:, None] * t + (np.asarray(piega) + c) * t * t)
    P = P.reshape(-1, 3); P = tr(P) if tr else P
    h = bpy.data.hair_curves.new(nome); h.add_curves([seg] * n); h.attributes['position'].data.foreach_set('vector', P.astype(np.float32).ravel())
    a = h.attributes.new('radius', 'FLOAT', 'POINT'); r = np.tile(raggio * np.linspace(1, punta, seg), n); a.data.foreach_set('value', r.astype(np.float32))
    a = h.attributes.new('tinta', 'FLOAT', 'CURVE'); a.data.foreach_set('value', np.asarray(rng.random(n) if tinta is None else np.broadcast_to(tinta, n), np.float32))
    o = bpy.data.objects.new(nome, h); bpy.context.collection.objects.link(o); h.materials.append(mat); return o


# ================================================================ ape operaia (unità: mm, testa verso +x, z=0 = piano d'appoggio)
def materiali_ape():
    M = {}
    k = Nodi('chitina', rough=.32); c = k.attr('Col', 'Color'); g = k.noise(k.obj(), 60, 3)
    k.bsdf(Base_Color=c, Normal=k.bump(g, .15, .01), Coat_Weight=.25, Coat_Roughness=.25, Subsurface_Weight=.15, Subsurface_Scale=.03, Specular_IOR_Level=.45); M['chitina'] = k.m
    k = Nodi('occhio', color='#0c0705', rough=.22, coat=.5); v = k.voro(k.obj(), 90); k.bsdf(Normal=k.bump(v, .35, .006)); M['occhio'] = k.m
    for nome, col, tr in (('pelo', [(0, '#6b4522'), (.35, '#b58543'), (1, '#ecd09a')], .5), ('pelochiaro', [(0, '#a8906c'), (1, '#f0e2c4')], .4), ('peloscuro', [(0, '#1c100a'), (1, '#5a3a20')], .2)):
        k = Nodi(nome); c = k.ramp(k.attr('tinta'), col); d = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .45, 'Specular IOR Level': .35}); t = k.n('BsdfTranslucent', {'Color': c})
        k.shader(k.n('MixShader', {0: tr, 1: d.outputs[0], 2: t.outputs[0]}).outputs[0]); M[nome] = k.m
    k = Nodi('ala', color='#cda66c', rough=.12, ior=1.5); h = k.noise(k.obj(), 7, 3); h2 = k.noise(k.obj(), 45, 2)
    k.bsdf(Normal=k.bump(h2, .12, .01, k.bump(h, .5, .05)), Thin_Film_Thickness=k.rng(h, .3, .7, 250, 520), Thin_Film_IOR=1.4)
    tr = k.n('BsdfTransparent', {0: '#fbf3e4'}); fr = k.n('Fresnel', {0: 1.55}).outputs[0]
    k.shader(k.n('MixShader', {0: k.math('MULTIPLY_ADD', fr, 1.5, .06, True), 1: tr.outputs[0], 2: k.b.outputs[0]}).outputs[0]); M['ala'] = k.m
    k = Nodi('vena', color='#4a2a12', rough=.4); M['vena'] = k.m
    k = Nodi('pallina', rough=.85, sss=.12, sss_scale=.02); v = k.n('TexVoronoi', {'Vector': k.obj(), 'Scale': 88.0}); gd, gc = v.outputs['Distance'], k.n('SeparateColor', {0: v.outputs['Color']}).outputs[0]           # pallottola di granelli
    k.bsdf(Base_Color=k.mix(k.rng(gd, .35, .8, 0, .6), k.ramp(gc, [(.1, '#a85c08'), (.5, '#d68a14'), (.9, '#efb640')]), '#6a3a0a'), Normal=k.bump(k.math('MULTIPLY', gd, -1.0), .8, .011, k.bump(k.noise(k.obj(), 16, 3), .7, .03))); M['polline'] = k.m
    return M


ALA_A = [(0, .15), (1, .35), (2.5, .75), (4, 1.1), (5.3, 1.3), (6.3, 1.32), (7.5, 1.12), (8.5, .68), (9.15, .05), (9.2, -.5), (8.8, -1.1), (7.8, -1.65), (6.5, -1.95), (5.2, -1.92), (4.4, -1.78), (3.6, -1.55), (2.2, -.95), (1, -.4), (0, -.1)]
VENE_A = [([(0, .1), (1, .29), (2.5, .67), (4, 1.02), (5.3, 1.2)], .055), ([(5.2, 1.18), (5.9, 1.2)], .1), ([(5.8, 1.22), (6.6, 1.24), (7.6, 1.02), (8.25, .7)], .04), ([(5.2, 1.1), (5.6, .85), (6.3, .75), (7.2, .66), (8.25, .7)], .035),
          ([(0, .02), (1.5, .1), (3.3, .14)], .045), ([(3.3, .14), (3.6, .55), (4.3, 1.02)], .035), ([(3.65, .58), (4.5, .56), (5.1, .42), (5.7, .1), (6.9, -.1), (7.7, .02)], .03), ([(5.45, .9), (5.1, .42)], .03), ([(6.3, .75), (6.55, -.03)], .028), ([(7.2, .66), (7.6, .0)], .028),
          ([(3.3, .14), (3.7, -.3), (4.9, -.48), (5.7, .1)], .03), ([(4.9, -.48), (5.2, -1.1)], .026), ([(3.7, -.3), (3.6, -.95)], .026), ([(0, -.05), (1.5, -.4), (3, -.8), (3.6, -.95), (4.7, -1.22), (5.2, -1.1), (6.4, -.9), (6.9, -.1)], .032)]
ALA_P = [(0, .05), (2, .38), (4, .52), (5.5, .32), (6.4, -.2), (6.3, -.65), (5.3, -1.12), (3.8, -1.32), (2, -1.05), (.6, -.45), (0, -.1)]
VENE_P = [([(0, 0), (2, .27), (3.6, .38), (4.4, .24), (5.7, .08)], .04), ([(2.2, .28), (3, -.28), (4.8, -.6)], .028), ([(0, -.05), (1.6, -.42), (3, -.28)], .03), ([(1.6, -.42), (2.7, -.95)], .026)]


def _dentro(p, poly):
    x, y = p[:, 0], p[:, 1]; r = np.zeros(len(p), bool); q = np.roll(poly, 1, 0)
    for (x1, y1), (x2, y2) in zip(poly, q): r ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
    return r


def ala(contorno, vene, base, ang, lato, su, rollio, rng):
    """Membrana e venature nello spazio dell'ape: ritorna (V, F) membrana e lista di tubi."""
    from scipy.spatial import Delaunay
    c = curva(contorno, 90)
    gx, gy = np.meshgrid(np.arange(-.2, 9.4, .16), np.arange(-2.1, 1.5, .16)); g = np.stack([gx.ravel(), gy.ravel()], 1); g = g[_dentro(g, c * .985 + np.array([.03, 0]))]
    p = np.vstack([c, g]); T = Delaunay(p).simplices; T = T[_dentro(p[T].mean(1), c)]; f1, f2, f3 = rng.uniform(0, 6, 3)
    def q(p):                                             # piano dell'ala → 3D, con lievi ondulazioni
        x, y = p[:, 0], p[:, 1]; z = .05 * np.sin(x * 1.3 + f1) * (y + .4) + .06 * np.sin(y * 3.2 + f2 + x * .3) * np.clip(x / 5, 0, 1) - .012 * x * x * su + rollio * y
        d = np.stack([-math.cos(ang) * x + math.sin(ang) * y, (math.sin(ang) * x + math.cos(ang) * y) * lato, z], 1); return d + base
    V = []
    for pt, r in vene:
        a = curva(pt, 5 * len(pt)); C = q(a); V.append(tubo(C, r * np.linspace(1.15, .8, len(a)), 6))
    b = np.vstack([c, c[:1]]); V.append(tubo(q(b), .02, 5))
    return (q(p), T), V


def ape(M, x, y, z=0.0, yaw=0.0, s=.19, seed=1, apertura=(12, 16), tono=0.0, densita=1.0, appoggia=None, polline=False):
    """Costruisce un'ape. s = unità Blender per mm; tono 0 = dorata … 1 = scura; appoggia(xy) → punto d'appoggio della zampa."""
    rng = np.random.default_rng(seed); ca, sa = math.cos(yaw), math.sin(yaw)
    def tr(p): p = np.asarray(p, float); return np.stack([x + s * (ca * p[:, 0] - sa * p[:, 1]), y + s * (sa * p[:, 0] + ca * p[:, 1]), z + s * p[:, 2]], 1)
    def inv(X, Y): X, Y = (X - x) / s, (Y - y) / s; return ca * X + sa * Y, -sa * X + ca * Y
    corpo = Pezzi(); bruno = np.array(lin('#1a0f09')); piega = rng.uniform(-.8, .8)
    # --- addome: 6 tergiti telescopici
    nu, nv = 230, 96; u = np.linspace(0, 1, nu); L = 6.9; seg = np.array([0, .14, .33, .52, .70, .85, 1.0]); i = np.clip(np.searchsorted(seg, u, 'right') - 1, 0, 5); f = (u - seg[i]) / (seg[i + 1] - seg[i])
    prof = np.interp(u, [0, .05, .15, .3, .45, .6, .75, .88, .95, 1], [.45, .75, .93, 1.0, 1.0, .95, .80, .55, .33, .06]); prof = np.convolve(np.pad(prof, 9, 'edge'), np.ones(19) / 19, 'valid') * (1 + .045 * (f - .45) * (u > .06) - .05 * np.clip((f - .93) / .07, 0, 1))
    C = np.stack([-1.75 - L * u, piega * u ** 2 * 1.2, 2.45 - .1 * u - .9 * u ** 2], 1); th = np.arange(nv) / nv * 2 * np.pi
    V = C[:, None] + prof[:, None, None] * (np.array([0, 2.2, 0]) * np.cos(th)[None, :, None] + np.array([0, 0, 1.85]) * np.sin(th)[None, :, None]); V = V.reshape(-1, 3); Fa = orienta(V, griglia(nu, nv))
    ondul = .06 * np.sin(3 * th + rng.uniform(0, 6)) + .04 * np.sin(7 * th + rng.uniform(0, 6)); soglia = np.array([.55, .62, .55, .42, .2, .05])[i] - tono * np.array([.25, .45, .6, .6, .3, .1])[i]
    k = zl.smooth(-.09, .09, f[:, None] - soglia[:, None] + ondul[None] - .10 * np.abs(np.cos(th))[None]); k = np.maximum(k, zl.smooth(.8, 1, u)[:, None])
    amb = np.array(lin('#c9761a')) * (1 - .55 * tono); amb2 = np.array(lin('#e8a848')); g = (.25 * (1 - f))[:, None, None]
    col = (amb * (1 - g) + amb2 * g) * (1 - k[..., None]) + bruno * k[..., None]; col = col * (1 + .15 * np.sin(5 * th + 9 * u[:, None])[..., None]); col = np.clip(col.reshape(-1, 4), 0, 1); col[:, 3] = 1
    corpo.add(V, Fa, Col=col); R, N = campiona(V, Fa, int(7000 * densita), rng, lambda c, n: (n[:, 2] > -.35) * 1.0)
    ur = np.clip((-1.75 - R[:, 0]) / L, 0, .999); ii = np.clip(np.searchsorted(seg, ur, 'right') - 1, 0, 5); fr = (ur - seg[ii]) / (seg[ii + 1] - seg[ii]); dietro = np.array([-1, 0, 0])
    fascia = rng.random(len(R)) < np.where(ii == 0, 1.0, np.where(ii < 3, np.clip(.8 - 3.2 * fr, 0, 1), np.clip(1.1 - 2.8 * fr, 0, 1))); q = rng.random(len(R)) < .30; h = fascia; o = ~fascia & q
    peli('fasce', R[h], N[h] * .55 + dietro * .9, np.where(ii[h] == 0, .95, .48), .013 * s, M['pelochiaro'], rng, (-.3, 0, -.1), tr=tr)
    peli('radi', R[o], N[o] * .7 + dietro * .8, .5, .011 * s, M['peloscuro'], rng, (-.3, 0, 0), tr=tr)
    # --- torace
    T, Ft = ellissoide((0, 0, 2.7), (2.15, 2.05, 1.85), 40, 64); T[:, 2] += .12 * np.cos(T[:, 0] * 1.5); corpo.add(T, Ft, Col=np.tile(bruno * 1.2, (len(T), 1)))
    R, N = campiona(T, Ft, int(11000 * densita), rng, lambda c, n: (n[:, 2] > -.5) * (1 - .82 * np.exp(-((c[:, 0] + .1) ** 2 + c[:, 1] ** 2) / .75)))
    peli('torace', R, N + np.array([-.25, 0, .1]) + rng.normal(0, .22, R.shape), 1.05 - .35 * np.clip(N[:, 2], 0, 1), .014 * s, M['pelo'], rng, (-.25, 0, 0), seg=6, ricci=.2, tr=tr)
    # --- testa, occhi, ocelli
    gira = rng.uniform(-.22, .22); rt = np.array([[math.cos(gira), -math.sin(gira), 0], [math.sin(gira), math.cos(gira), 0], [0, 0, 1]]); piv = np.array([2.1, 0, 2.5]); testa = lambda p: (np.asarray(p, float) - piv) @ rt.T + piv
    H, Fh = ellissoide((3.2, 0, 2.35), (1.15, 1.85, 1.7), 32, 48); H = testa(H); corpo.add(H, Fh, Col=np.tile(bruno, (len(H), 1)))
    R, N = campiona(H, Fh, int(3000 * densita), rng, lambda c, n: (n[:, 2] > -.3) * np.exp(-(((c - piv) @ rt[:, 1]) / .75) ** 4)); peli('testa', R, N + np.array([.1, 0, .2]) + rng.normal(0, .2, R.shape), .46, .012 * s, M['pelo'], rng, (.1, 0, 0), tr=tr)
    occhi = Pezzi()
    for l in (1, -1):
        E, Fe = ellissoide((0, 0, 0), (.86, .56, 1.4), 32, 40, [[1, 0, .1], [-.32 * l, 1, 0], [0, 0, 1]]); E = testa(E + np.array([3.3, 1.52 * l, 2.68])); occhi.add(E, Fe)
        R, N = campiona(E, Fe, int(500 * densita), rng); peli('ciglia', R, N, .16, .006 * s, M['pelo'], rng, tr=tr, seg=3)
    for a, b in ((2.8, .3), (2.8, -.3), (3.1, 0)): E, Fe = ellissoide((a, b, 3.93), (.14, .14, .12), 10, 14); occhi.add(testa(E), Fe)
    occhi.obj('occhi', M['occhio'], tr)
    # --- antenne e zampe
    nero = np.array(lin('#22120a')); rosso = np.array(lin('#4a2612')); Rz, Dz, Lz = [], [], []
    for l in (1, -1):
        j = rng.normal(0, .25, 3); sc = curva([(4.15, .42 * l, 3.0), (4.6, .75 * l, 3.35), (5.0, 1.15 * l + .2 * j[0], 3.55)], 10); V, F = tubo(testa(sc), .12, 10); corpo.add(V, F, Col=np.tile(nero, (len(V), 1)))
        a = curva([sc[-1], (5.5, 1.45 * l + .4 * j[0], 3.35), (6.3, 1.7 * l + .9 * j[0], 2.6 + .4 * j[1]), (6.95, 1.75 * l + 1.3 * j[0], 1.7 + .7 * j[1])], 60); r = .115 * (1 - .12 * np.abs(np.cos(np.linspace(0, 10 * np.pi, 60))) ** 6); V, F = tubo(testa(a), r, 10); corpo.add(V, F, Col=np.tile(rosso * .8, (len(V), 1)))
        for q, (pts, rr) in enumerate([([(1.3, .9, 1.5), (2.0, 2.2, 1.95), (3.2, 3.1, 1.0), (4.0, 3.35, .3), (4.7, 3.35, .1)], (.2, .27, .2, .13, .07)),
                                       ([(.1, 1.2, 1.4), (.25, 3.1, 2.3), (-.5, 4.5, 1.2), (-1.1, 5.3, .35), (-1.4, 6.0, .1)], (.22, .28, .22, .15, .07)),
                                       ([(-1.1, 1.1, 1.4), (-1.9, 2.9, 2.3), (-3.6, 3.9, 1.45), (-4.7, 4.35, .55), (-5.8, 4.7, .1)], (.24, .32, .34, .26, .08))]):
            p = np.array(pts); p += rng.normal(0, .22, p.shape) * np.array([0, .7, 1, 1, 1])[:, None] * np.array([1, 1, .3]); p[:, 1] *= l; p[:, 0] += rng.uniform(-.7, .7) * np.array([0, .3, .7, 1, 1.1])
            if appoggia is not None:
                w = tr(p[-1:])[0]; d = np.array(inv(*appoggia(w[0], w[1]))) - p[-1, :2]; d *= min(1, 1.9 / (np.hypot(*d) + 1e-9)); p[1:, :2] += d * np.array([.05, .35, .75, 1])[:, None]
            c = []; rad = []
            for a in range(4):                             # segmenti con strozzature alle giunture
                n = 14; t = np.linspace(0, 1, n, endpoint=a == 3); g = p[a] + (p[a + 1] - p[a]) * t[:, None]; g[:, 2] += .12 * np.sin(np.pi * t) * (a < 3); c.append(g)
                rad.append((rr[a] + (rr[a + 1] - rr[a]) * t) * (.62 + .5 * np.sin(np.pi * np.clip(t, .02, .98)) ** .6) * (1 - (.25 * np.abs(np.cos(t * 5 * np.pi)) ** 4 if a == 3 else 0)))
            c = np.concatenate(c); rad = np.concatenate(rad); V, F = tubo(c, rad, 12, piatto=.75 if q == 2 else 1); k = np.repeat(np.linspace(0, 1, len(c)), 12); k = np.append(k, [0, 1])[:, None]; corpo.add(V, F, Col=nero * (1 - k) + rosso * k)
            R, N = campiona(V, F, int((750 if q == 2 else 480) * densita), rng); vers = p[-1] - p[1]; Rz.append(R); Dz.append(N + .5 * vers / np.linalg.norm(vers)); Lz.append(np.interp(np.hypot(*(R - p[0]).T[:2]), [0, 2, 5], [.55, .4, .2]))
            for e in (-1, 1): V, F = tubo(curva([p[-1], p[-1] + (.12 * np.sign(p[-1, 0]), .1 * l + .09 * e, .05), p[-1] + (.2 * np.sign(p[-1, 0]), .16 * l + .15 * e, -.12)], 6), np.linspace(.04, .012, 6), 5); corpo.add(V, F, Col=np.tile(nero, (len(V), 1)))
            if q == 2 and polline:                         # cestella piena di polline
                b = (p[2] * .72 + p[1] * .28) + np.array([0, .28 * l, .12]); d = p[2] - p[1]; an = math.atan2(d[1], d[0]); V, F = ellissoide((0, 0, 0), (.95, .55, .55), 26, 30, [[math.cos(an), -math.sin(an), 0], [math.sin(an), math.cos(an), 0], [0, 0, 1]])
                V *= 1 + .05 * np.sin(V[:, :1] * 9 + 1) * np.sin(V[:, 1:2] * 8) + .03 * np.sin(V[:, 2:] * 17); mesh('polline', tr(V + b), F, M['polline'])
    Rz, Dz, Lz = map(np.concatenate, (Rz, Dz, Lz)); peli('zampe', Rz, Dz, Lz, .009 * s, M['pelo'], rng, seg=4, tr=tr)
    corpo.obj('corpo', M['chitina'], tr)
    # --- ali
    memb, vene = Pezzi(), Pezzi()
    for l in (1, -1):
        a = math.radians(apertura[0 if l > 0 else 1] + rng.uniform(-3, 3))
        for cont, vv, b, da, su in ((ALA_P, VENE_P, (-.75, 1.35 * l, 3.62), .16, .4), (ALA_A, VENE_A, (.35, 1.5 * l, 3.85), 0, .55)):
            (V, F), t = ala(cont, vv, np.array(b), a + da, l, su, -.10 - .1 * rng.random(), rng); memb.add(V, F)
            for v, f in t: vene.add(v, f)
    memb.obj('ali', M['ala'], tr); vene.obj('vene', M['vena'], tr)


# ================================================================ rumore numpy (serve a scolpire davvero la cera)
_PERM = np.random.default_rng(77).permutation(4096).astype(np.int32)
_GRAD = (lambda g: g / np.linalg.norm(g, axis=1, keepdims=True))(np.random.default_rng(78).normal(size=(4096, 3))).astype(np.float32)


def perlin(P, scala, seme=0):
    """Rumore di Perlin 3D, circa -1..1, nei punti P (n,3)."""
    p = np.asarray(P, np.float32) * scala + 191.7 + 17.3 * seme; i = np.floor(p).astype(np.int32); f = p - i; w = f * f * f * (f * (f * 6 - 15) + 10); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = _PERM[(_PERM[(_PERM[(i[:, 0] + a) & 4095] + i[:, 1] + b) & 4095] + i[:, 2] + c) & 4095]
                d = ((f - np.array([a, b, c], np.float32)) * _GRAD[h]).sum(1)
                out = out + d * (w[:, 0] if a else 1 - w[:, 0]) * (w[:, 1] if b else 1 - w[:, 1]) * (w[:, 2] if c else 1 - w[:, 2])
    return out * 1.6


def frattale(P, scala, ott=3, seme=0): return sum(perlin(P, scala * 2.1 ** k, seme + k) * .5 ** k for k in range(ott))


# ================================================================ favo
PASSO = 1.06                                                   # distanza fra i centri di due celle
AP = PASSO / 2


def _onda(x, y, k, seme):
    r = np.random.default_rng(seme); s = 0
    for _ in range(5): a = r.uniform(0, 2 * np.pi); f = k * r.uniform(.6, 1.6); s = s + np.sin(f * (x * math.cos(a) + y * math.sin(a)) + r.uniform(0, 6.3))
    return s / 5


def deforma(V):
    """Irregolarità naturali del favo: la stessa funzione per tutte le celle, così i bordi combaciano."""
    x, y = V[:, 0].copy(), V[:, 1].copy(); k = zl.smooth(.2, 1.4, np.hypot(x, y)); V = V.copy()
    V[:, 0] += k * (.10 * _onda(x, y, 1.1, 1) + .035 * _onda(x, y, 4, 2)); V[:, 1] += k * (.10 * _onda(x, y, 1.1, 3) + .035 * _onda(x, y, 4, 4))
    V[:, 2] += .11 * _onda(x, y, 1.3, 5) + .02 * _onda(x, y, 7, 6); return V


def celle():
    out = []
    for r in range(-8, 9):
        for q in range(-12, 13):
            x, y = PASSO * (q + r / 2), PASSO * r * math.sqrt(3) / 2
            if max(abs(x), abs(y)) < 6.2: out.append((x, y))
    return out


def in_vista(c): return math.hypot(*c) < 5.75                    # oltre, l'immagine è già sfumata del tutto


def bordo_vicino(X, Y):
    """Punto del bordo esagonale più vicino (per appoggiare le zampe)."""
    c = min(celle(), key=lambda c: (c[0] - X) ** 2 + (c[1] - Y) ** 2); dx, dy = X - c[0], Y - c[1]
    a = max(np.arange(6) * np.pi / 3, key=lambda a: dx * math.cos(a) + dy * math.sin(a)); d = AP - (dx * math.cos(a) + dy * math.sin(a)); return X + d * math.cos(a), Y + d * math.sin(a)


def giro(n): return np.arange(n) / n * 2 * np.pi
def esa(th): return AP / np.cos((th + np.pi / 6) % (np.pi / 3) - np.pi / 6)      # contorno esagonale (lati verticali)
KT = 72
TH = giro(KT)
LATI = np.arange(6) * np.pi / 3


def _sorte(x, y, n=1):
    """Numeri casuali legati a un punto del favo: le due celle che condividono una parete leggono lo stesso valore."""
    return np.random.default_rng((int(round(x * 97.3 + 5000)), int(round(y * 97.3 + 5000)))).random(n)


def spessori(c): return np.array([.046 + .021 * _sorte(c[0] + AP * math.cos(a), c[1] + AP * math.sin(a))[0] for a in LATI])


def contorno(th, sp, k):
    """Raggio interno della cella: sei pareti di mezzo spessore sp (una per lato) raccordate negli angoli con raggio ~k."""
    co = np.cos(np.asarray(th)[..., None] - LATI); r = np.where(co > .25, (AP - sp) / np.maximum(co, .25), 9.); m = r.min(-1, keepdims=True)
    return m[..., 0] - k * np.log(np.exp(-(r - m) / k).sum(-1))


PIR = np.pi / 6 + np.arange(3) * np.pi * 2 / 3
def fondo(x, y, k=.014):
    """Fondo della cella: tre rombi inclinati di 35° che si incontrano al centro. Ritorna quota e vicinanza alle pieghe."""
    p = np.stack([.62 * (x * np.cos(a) + y * np.sin(a)) for a in PIR], -1); m = p.max(-1, keepdims=True); s = np.sort(p, -1)
    return -2.25 + m[..., 0] + k * np.log(np.exp((p - m) / k).sum(-1)), np.exp(-((s[..., 2] - s[..., 1]) / .022) ** 2)


def cella(c, th, nb, nm, nf, fine):
    """Parete di una cella con bordo a cordolo, parete sottile e fondo a tre rombi, scolpita col rumore. Ritorna V, F, attributi."""
    n = len(th); E = esa(th); sp = spessori(c); g = np.random.default_rng((int(c[0] * 97 + 5000), int(c[1] * 97 + 5000), 3)); H = .066
    X, Z, NR, NZ, AL, FO = [], [], [], [], [], []
    bo = contorno(th, sp, .062)
    for f in np.linspace(0, 1, nb) ** .9 * np.pi / 2:                                       # cordolo: quarto d'ellisse dalla cresta alla parete
        X.append(E + (bo - E) * math.sin(f)); Z.append(np.full(n, H * (math.cos(f) - 1))); NR.append(-math.sin(f)); NZ.append(math.cos(f)); AL.append(math.cos(f) ** .5); FO.append(0.)
    pr = contorno(th, np.full(6, .029), .05); zb, _ = fondo(pr * np.cos(th), pr * np.sin(th)); zb = zb + .05
    for s in np.linspace(0, 1, nm + 1)[1:] ** 1.35:                                        # parete: sotto il cordolo si assottiglia
        z = -H + s * (zb + H); t = 1 - zl.smooth(0, .24, -z - H); X.append(pr + (bo - pr) * t); Z.append(z); NR.append(-1.); NZ.append(0.); AL.append(0.); FO.append(0.)
    for f in 1 - np.linspace(0, 1, nf + 1)[1:] ** 1.1 * .9985:
        r = pr * f; z, _ = fondo(r * np.cos(th), r * np.sin(th)); X.append(r); Z.append(z + .05 * np.exp(-(1 - f) / .05)); k = float(zl.smooth(1, .85, f)); NR.append(-(1 - k)); NZ.append(k); AL.append(0.); FO.append(1.)
    m = len(X); X = np.array(X); Z = np.array(Z); cs, sn = np.cos(th), np.sin(th); V = np.stack([c[0] + X * cs, c[1] + X * sn, Z], -1).reshape(-1, 3)
    NR, NZ, AL, FO = [np.repeat(np.array(a), n) for a in (NR, NZ, AL, FO)]; D = np.stack([NR * np.tile(cs, m), NR * np.tile(sn, m), NZ], 1); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    r = np.hypot(V[:, 0] - c[0], V[:, 1] - c[1]); xx, yy = V[:, 0] - c[0], V[:, 1] - c[1]; pie = fondo(xx, yy)[1] * FO
    # gobbe della cera; negli angoli il cordolo è un po' più alto e grosso
    a = np.pi / 6 + LATI; ang = np.zeros(len(V))
    for t in a: px, py = c[0] + AP / math.cos(np.pi / 6) * math.cos(t), c[1] + AP / math.cos(np.pi / 6) * math.sin(t); ang += (.004 + .030 * _sorte(px, py)[0]) * np.exp(-((V[:, 0] - px) ** 2 + (V[:, 1] - py) ** 2) / .012)
    su = AL ** 2; h = su * ang + (.45 + .55 * su) * (1 - FO) * (.017 * perlin(V, 5.5, 1) + .008 * perlin(V, 14, 2)); cav = np.zeros(len(V)); st = np.zeros(len(V))
    if fine:
        h += (1 - FO) * (.4 + .6 * su) * (.0042 * perlin(V, 31, 3) + .0022 * perlin(V, 68, 4))
        # bozzolo: strati di pellicola strappata sul fondo e in basso sulle pareti
        q = FO + (1 - FO) * zl.smooth(-1.1, -1.8, V[:, 2]); t = frattale(V, 4.2, 4, 5); st = zl.smooth(-.035, .035, t) + zl.smooth(-.03, .03, perlin(V, 6.5, 9) - .30); h += q * (.010 * st + .012 * perlin(V, 7, 6) + .005 * perlin(V, 19, 7) + .0025 * perlin(V, 47, 8)); st = st * q
        cav = np.clip(-perlin(V, 14, 2) - .15, 0, 1) * 1.2
    h += FO * (.016 * pie * (.6 + .5 * perlin(V, 8, 11))); V = V + D * h[:, None]
    n1, n2, n3 = (np.clip(.5 + .24 * frattale(V, k, o, q), 0, 1) for k, o, q in ((3.4, 4, 41), (6, 4 if fine else 3, 42), (4.6, 2, 43)))      # rumori larghi già pronti: lo shader costa meno
    return V, griglia(m, n), dict(alto=AL, fondo=FO, piega=pie, strati=st, cavo=cav, n1=n1, n2=n2, n3=n3)


def salda(o, dist=2e-5):
    """Unisce i vertici in comune fra celle vicine: normali continue sulla cresta del bordo."""
    import bmesh
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=[v for v in b.verts if v.is_boundary], dist=dist); b.to_mesh(o.data); b.free(); return o


def disco(c, z, n=26, forma=None, sp=.032, k=.05, th=TH, esp=.85):
    """Superficie che chiude la cella a quota z; forma(ρ, θ, x, y) → dislivello."""
    q = np.maximum(np.linspace(1, 0, n)[:, None], 2e-4) ** esp; R = q * contorno(th, np.full(6, sp), k); x, y = c[0] + R * np.cos(th), c[1] + R * np.sin(th)
    h = z + (forma(q, th, x, y) if forma else 0); return np.stack([x, y, np.broadcast_to(h, x.shape)], -1).reshape(-1, 3), griglia(n, len(th))


def larva(c, z, d, a0, giovane, seme, nt=280, nv=76):
    """Larva vera: corpo a C disteso sul fianco, 13 segmenti con pieghe morbide, cordone pleurico, stigmi, capo piccolo. z = quota del fondo.
    Ritorna V, F, attributi (t, fi = coordinate sul corpo; stigma; piega; intestino) e livello della pappa reale."""
    g = np.random.default_rng(seme); t = .5 - .5 * np.cos(np.linspace(0, 1, nt) * np.pi); t = .55 * t + .45 * np.linspace(0, 1, nt); giro_c = 4.55 if giovane else 5.45
    a = a0 + giro_c * t + .10 * np.sin(5 * t + g.uniform(0, 6)); fi = giro(nv); r0 = d * .47 * (np.interp(t, [0, .04, .10, .2, .35, .55, .75, .9, 1], [.46, .52, .66, .82, .95, 1, .96, .82, .62] if not giovane else [.42, .47, .56, .68, .80, .86, .82, .70, .5]))
    from scipy.ndimage import gaussian_filter1d
    r0 = gaussian_filter1d(r0, nt * .02, mode='nearest'); cap = lambda s, w: np.sqrt(np.clip(1 - np.clip(1 - s / w, 0, 1) ** 2, 0, 1)); r0 = r0 * cap(t, .045) * cap(1 - t, .06)
    Rp = d * (.55 + .03 * np.sin(3 * a + g.uniform(0, 6))) * (1 - .06 * t); T, Fi = np.meshgrid(t, fi, indexing='ij'); lato = np.sin(Fi)                                    # fi: 0 dorso (fuori), 90° fianco in vista, 180° ventre
    q = np.stack([T * 9, np.cos(Fi) * 1.1, np.sin(Fi) * 1.1], -1).reshape(-1, 3); w = lambda s, k: perlin(q, s, seme + k).reshape(T.shape)
    s = 13 * T + .16 * w(1, 1) + .05 * w(3, 2); fr = np.abs(s - np.round(s)); testa_ = zl.smooth(.02, .09, T) * zl.smooth(1.0, .93, T); forza = testa_ * (.55 if giovane else 1) * (.72 + .28 * np.cos(2 * (Fi - 1.9))) * (1 + .5 * w(1.6, 3))
    pg = np.exp(-(fr / .085) ** 2); rigo = -.075 * pg - .095 * np.exp(-(fr / .26) ** 2)
    an = np.exp(-((s - np.floor(s) - .5 - .06 * w(2, 5)) / .07) ** 2); rigo = rigo - .016 * an * np.clip(np.cos(Fi - .35), 0, 1)      # piega secondaria sul dorso
    gonf = .5 + .5 * np.cos(2 * np.pi * s + np.pi); cord = np.exp(-((Fi - 2.05) / .26) ** 2); solco = np.exp(-((Fi - 1.62) / .16) ** 2)
    rel = 1 + forza * (rigo + .035 * gonf + .085 * cord * gonf ** 1.5 - .030 * solco) + .022 * w(1.3, 6) + .012 * w(4, 7) + .004 * w(11, 8)
    stig = np.zeros_like(T); fs = 1.30
    for k in range(2, 12):                                                                                                                          # dieci paia di stigmi
        ts = k / 13 + .0385; e = np.hypot((T - ts) * giro_c * .55 * d, (Fi - fs - .05 * math.sin(k * 2.1)) * np.interp(ts, t, r0)) / (.017 * max(d, .22)); stig += np.exp(-e ** 2); rel += (-.028 * np.exp(-(e / .8) ** 2) + .012 * np.exp(-((e - 1.7) / .6) ** 2)) * testa_
    r = r0[:, None] * rel; er = np.stack([np.cos(a), np.sin(a)], 1); piatto = .93
    zc = z + .62 * d * .55 * .72 + r0.max() * 1.02 + .035 * d * np.sin(a * 2 + g.uniform(0, 6)) - (r0.max() - r0) * .55
    liv = zc.max() - (.62 if giovane else .42) * r0.max()                                  # il corpo emerge dalla pappa per più di metà
    V = np.stack([c[0] + er[:, :1] * (Rp[:, None] + r * np.cos(Fi)), c[1] + er[:, 1:] * (Rp[:, None] + r * np.cos(Fi)), zc[:, None] + r * piatto * lato], -1).reshape(-1, 3)
    inte = np.exp(-((Fi - 1.0) / .55) ** 2) * zl.smooth(.12, .3, T) * zl.smooth(.97, .75, T); capo = zl.smooth(.055, .02, T); F = griglia(nt, nv); F = orienta(V, F)
    return V, F, dict(t=T.ravel() * d * 3, fi=Fi.ravel(), stigma=np.clip(stig, 0, 1).ravel(), piega=(pg * forza).ravel(), intestino=inte.ravel(), capo=capo.ravel()), liv


def uovo(p, dirz, lung, seme, nt=70, nv=40):
    """Uovo d'ape: chicco sottile (1,5 × 0,35 mm) appena curvo, più grosso all'estremità libera."""
    g = np.random.default_rng(seme); t = np.linspace(0, 1, nt); u = .5 - .5 * np.cos(np.pi * t); d = np.asarray(dirz, float); d /= np.linalg.norm(d); l = np.cross(d, (0, 0, 1)); l /= np.linalg.norm(l) + 1e-9; su = np.cross(l, d)
    C = np.asarray(p, float) + lung * (u[:, None] * d + .13 * np.sin(np.pi * u)[:, None] * su + .05 * np.sin(np.pi * u)[:, None] * l * g.choice([-1, 1])); r = lung * .125 * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) ** .82 * (.84 + .26 * u)
    V, F = tubo(C, r, nv); return V + .0012 * (V - V.mean(0)) / .05 * perlin(V, 30, 3)[:, None], F


def pappa(c, liv, seme, th, n=54, cc=None, R0=None):
    """Pappa reale: con R0=None un velo a livello `liv` che arriva alle pareti e vi sale col menisco; altrimenti una goccia irregolare di
    raggio ~R0 attorno a cc, che segue il fondo. Ritorna V, F e lo spessore (attributo)."""
    if R0 is None:
        Rm = contorno(th, np.full(6, .024), .05)
        def fo(q, t, x, y): v = np.stack([x, y, np.full_like(x, seme * 1.7)], -1).reshape(-1, 3); return .050 * np.exp(-(1 - q) * Rm / .045) + (.034 * perlin(v, 3.3, 1) + .006 * perlin(v, 9, 2)).reshape(x.shape)
        V, F = disco(c, liv, n, fo, .024, .05, th, .8); return V, F, V[:, 2] - fondo(V[:, 0] - c[0], V[:, 1] - c[1])[0]
    q = np.linspace(1, .001, n)[:, None] ** .7; v = np.stack([1.1 * np.cos(th), 1.1 * np.sin(th), np.full(len(th), seme * 1.7)], 1); R = R0 * (1 + .26 * perlin(v, 1.15, 1) + .035 * perlin(v, 3.4, 2)); x, y = cc[0] + q * R * np.cos(th), cc[1] + q * R * np.sin(th)
    u = np.stack([x, y, np.full_like(x, seme)], -1).reshape(-1, 3); s = ((liv - fondo(0., 0.)[0]) * (1 - q ** 2 * .999) ** .95 * np.ones_like(x)).ravel() * (1 + .25 * perlin(u, 6, 3)); fz = fondo(u[:, 0] - c[0], u[:, 1] - c[1], .10)[0] - .055
    z = np.maximum(fz, fondo(u[:, 0] - c[0], u[:, 1] - c[1])[0] - .004); return np.stack([u[:, 0], u[:, 1], z + s], 1), griglia(n, len(th)), s


def scaglie(R, N, r, seme):
    """Schegge di cera: lamelle irregolari (ventagli di 7 punti) posate sulla superficie."""
    g = np.random.default_rng(seme); n = len(R); r = np.broadcast_to(r, n); th = giro(7)[None] + g.uniform(0, 6.3, (n, 1)); rr = r[:, None] * g.uniform(.45, 1.2, (n, 7)); N = N / np.linalg.norm(N, axis=1, keepdims=True) + g.normal(0, .28, (n, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    A = np.cross(N, g.normal(size=(n, 3))); A /= np.linalg.norm(A, axis=1, keepdims=True); B = np.cross(N, A); el = g.uniform(.45, 1, (n, 1)); ring = R[:, None] + A[:, None] * (rr * np.cos(th))[..., None] + B[:, None] * (rr * np.sin(th) * el)[..., None]
    sp = (r * .045)[:, None, None] * N[:, None]; ring = ring + N[:, None] * (r[:, None] * g.normal(.12, .22, (n, 7)))[..., None]; c = R + N * r[:, None] * .10; V = np.concatenate([ring - sp, ring * .985 + R[:, None] * .015 + sp, c[:, None]], 1)       # 7 sotto, 7 sopra, 1 centro
    o = np.arange(n)[:, None, None] * 15; j = np.arange(7); k = (j + 1) % 7; Q = (np.stack([j, k, 7 + k, 7 + j], 1)[None] + o).reshape(-1, 4); T = (np.stack([7 + j, 7 + k, np.full(7, 14)], 1)[None] + o).reshape(-1, 3); return V.reshape(-1, 3), [Q, T]


def granelli(R, r, seme, sudd=1, irr=.2):
    """Granelli di polline: icosaedri irregolari, lisciati dallo shading."""
    import bmesh
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=sudd, radius=1); S = np.array([v.co[:] for v in b.verts]); F = np.array([[v.index for v in f.verts] for f in b.faces]); b.free()
    g = np.random.default_rng(seme); n = len(R); V = R[:, None] + np.broadcast_to(r, n)[:, None, None] * S[None] * g.uniform(1 - irr, 1 + irr, (n, 1, 3)); return V.reshape(-1, 3), (F[None] + np.arange(n)[:, None, None] * len(S)).reshape(-1, 3), len(S)


def softbox(loc, target, lato, power, colore, lato_y=None, bordo=1.15):
    """Luce morbida da studio: più intensa al centro e sfumata ai bordi, così i riflessi su miele e cera non hanno contorni netti."""
    o = zl.area(loc, target, lato, power, colore); l = o.data
    if lato_y: l.shape = 'RECTANGLE'; l.size_y = lato_y
    t = l.node_tree; N, L = t.nodes, t.links; e = next(n for n in N if n.type == 'EMISSION'); g = N.new('ShaderNodeNewGeometry'); s = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Parametric'], s.inputs[0])
    def m(op, a, b, c=0.0, clamp=False):
        k = N.new('ShaderNodeMath'); k.operation = op; k.use_clamp = clamp
        for i, v in zip(k.inputs, (a, b, c)):
            if isinstance(v, float): i.default_value = v
            else: L.new(v, i)
        return k.outputs[0]
    u, v = (m('ABSOLUTE', m('MULTIPLY_ADD', s.outputs[i], 2.0, -1.0), 0.0) for i in (0, 1)); r = m('POWER', m('ADD', m('POWER', u, 3.0), m('POWER', v, 3.0)), 1 / 3)
    f = m('POWER', m('SUBTRACT', 1.0, r, 0.0, True), bordo); a = (np.arange(200) + .5) / 100 - 1; q = np.clip(1 - (np.abs(a)[:, None] ** 3 + np.abs(a)[None] ** 3) ** (1 / 3), 0, 1) ** bordo
    L.new(m('MULTIPLY', f, float(1 / q.mean())), e.inputs['Strength']); return o


def build(api=True):
    zl.reset(20); s = bpy.context.scene; rng = np.random.default_rng(20)
    s.cycles.transparent_max_bounces = 20; s.cycles.max_bounces = 6; s.cycles.diffuse_bounces = 2; s.cycles.debug_use_spatial_splits = True; s.cycles.adaptive_threshold = .06; s.cycles.adaptive_min_samples = 6; s.view_settings.exposure = .0
    # --- materiali del favo (fuori dal centro la luce del flash cala)
    buio = lambda k, c: k.mix(k.rng(k.n('VectorMath', {0: k.scala(k.pos(), (1, 1, 0))}, operation='LENGTH').outputs['Value'], 3.0, 4.7, 0, .85), c, k.mix(1.0, c, '#a98030', 'MULTIPLY'))
    def fai_cera(nome, vicino):
        """Cera del favo; vicino=True aggiunge i fili di seta del bozzolo, che si vedono solo nei primi piani."""
        k = Nodi(nome, rough=.42, sss=.18 if vicino else .12, sss_radius=(1, .66, .25), sss_scale=.10); p = k.pos(); z = k.z(p); v = k.attr('vecchia'); M = lambda *a: k.math('MULTIPLY', *a)
        al, fo, pi, st, ca, bu, n1, n2, n3 = (k.attr(a) for a in ('alto', 'fondo', 'piega', 'strati', 'cavo', 'buia', 'n1', 'n2', 'n3'))
        nuova = k.ramp(n1, [(.28, '#925a0a'), (.5, '#bd8216'), (.72, '#dcaa3a')]); vecchia = k.ramp(n1, [(.28, '#5e360a'), (.5, '#925c14'), (.72, '#bd8630')]); c = k.mix(v, nuova, vecchia)
        c = k.mix(M(k.rng(z, -.10, -.75), k.math('MULTIPLY_ADD', v, .55, .25)), c, k.ramp(n2, [(.3, '#70401a'), (.55, '#a4682a'), (.75, '#c8904a')]))          # pareti verniciate di propoli
        f2 = k.ramp(n2, [(.30, '#84481a'), (.5, '#c08240'), (.68, '#e4b670')]); f2 = k.mix(M(st, .22), f2, '#d6ab6c'); f2 = k.mix(M(pi, .45), f2, '#dcb87c'); c = k.mix(M(fo, .92), c, f2); fine = k.noise(p, 52, 3, .75)
        if vicino:                                                                                          # fili di seta del bozzolo
            dv = k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 6.0, 'Detail': 2.0}).outputs['Color'], (.35, .35, .35))}).outputs[0]
            seta = M(M(k.rng(k.voro(dv, 13, 'DISTANCE_TO_EDGE'), .003, .020, 1, 0), k.rng(n3, .38, .62)), k.math('MAXIMUM', fo, k.rng(z, -1.2, -1.8, 0, .8))); c = k.mix(M(seta, .30), c, '#e6c795')
        c = k.mix(M(k.rng(fine, .42, .66, 0, .38), k.math('SUBTRACT', 1.0, M(al, .6))), c, k.mix(1.0, c, '#8f6a48', 'MULTIPLY')); c = k.mix(M(ca, .75), c, '#3f220c')
        c = k.mix(k.rng(k.noise(p, 15, 4, .75), .55, .72, 0, .6), c, '#5a330f'); c = k.mix(M(k.rng(k.noise(p, 44, 3, .7), .60, .74, 0, .4), k.math('MULTIPLY_ADD', al, .8, .2)), c, '#f2d79c')
        c = k.mix(M(bu, k.rng(z, -.25, -1.7, 0, .80)), c, k.mix(1.0, c, '#8a6858', 'MULTIPLY'))
        par = M(k.math('SUBTRACT', 1.0, fo), k.rng(z, -.12, -.5)); im = k.attr('miele'); mi = k.rng(im, 0, .014); lp = k.n('LightPath'); via = k.math('MAXIMUM', im, 0.0)           # 'miele' = profondità sotto la linea di contatto (−1: cella senza miele)
        via = k.n('Mix', {0: lp.outputs['Is Transmission Ray'], 2: via, 3: lp.outputs['Ray Length']}).outputs[0]            # il raggio rifratto misura lo strato vero: sottile = oro, profondo = ambra scura
        ambra = k.ramp(M(via, .45), [(0, '#ffe794'), (.05, '#fdce5a'), (.18, '#ebac2c'), (.40, '#cc8a18'), (.70, '#a86c10'), (1, '#8a5409')]); ambra = buio(k, k.mix(.55, ambra, k.mix(1.0, ambra, k.ramp(n2, [(.30, '#a8854a'), (.55, '#f4e2c0'), (.72, '#ffffff')]), 'MULTIPLY'))); c = k.mix(M(k.rng(im, -.10, 0), .45), c, k.mix(1.0, c, '#e8a83c', 'MULTIPLY')); c = k.mix(mi, buio(k, c), ambra)
        k.bsdf(Emission_Color=c, Emission_Strength=k.math('ADD', M(M(mi, k.math('MULTIPLY_ADD', k.math('EXPONENT', M(via, -1.3)), .72, .28)), k.rng(k.noise(p, .55, 2), .38, .62, .10, .42)), M(M(M(par, k.math('SUBTRACT', 1.0, mi)), k.rng(z, -1.7, -.25, .06, .17)), k.math('SUBTRACT', 1.0, M(bu, .9)))))        # luce che filtra dalla cera sottile dentro il miele
        asc = k.math('SUBTRACT', 1.0, mi)                                                                   # cera immersa: nessun riflesso proprio
        h = k.math('ADD', k.noise(p, 26, 4, .62), M(k.noise(p, 110, 2, .6), .30))                              # impronte delle mandibole sul bordo:
        if vicino:                                                                                          # conche tonde con il fondo e il ciglio morbidi, mai spigoli
            mo = k.voro(k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 16.0, 'Detail': 2.0}).outputs['Color'], (.09, .09, .09))}).outputs[0], 21); mo = M(k.n('MapRange', {'Value': mo, 'From Min': .04, 'From Max': .62}, interpolation_type='SMOOTHSTEP').outputs[0], k.rng(n3, .34, .60, .10, .42)); mo = k.math('ADD', mo, M(k.noise(p, 19, 3, .55), .75))
        else: mo = k.math('ADD', M(k.noise(p, 17, 4, .60), .8), M(k.n('MapRange', {'Value': k.voro(p, 14), 'From Min': .04, 'From Max': .62}, interpolation_type='SMOOTHSTEP').outputs[0], k.rng(n3, .40, .62, 0, .30)))                                                                    # lontano dal centro: cera liscia e granulosa, con qualche conca appena accennata
        no = k.bump(mo, k.math('MULTIPLY_ADD', al, .8, .10), .055 if vicino else .075)
        k.bsdf(Base_Color=c, Normal=k.bump(h, .75, .016, no), Roughness=k.math('ADD', k.rng(fine, .3, .7, .24, .44), M(al, .14)), Coat_Weight=M(asc, M(fo, k.rng(z, -.1, -.5, .04, .35))), Coat_Roughness=.22, Specular_IOR_Level=M(asc, k.math('MULTIPLY_ADD', par, -.40, .4)), Specular_Tint='#ffe6bc'); return k.m
    cera, cera2 = fai_cera('cera', True), fai_cera('cera2', False)
    # miele: rifrazione vera; si specchiano solo due luci piccole (vedi in fondo), così i riflessi sono brevi e vivi come su un liquido
    k = Nodi('miele'); p = k.pos(); no = k.bump(k.noise(p, 1.3, 1), .10, .05); fr = k.math('MULTIPLY', k.n('Fresnel', {'IOR': 1.49, 'Normal': no}).outputs[0], .8)
    vetro = k.n('MixShader', {0: fr, 1: k.n('BsdfRefraction', {'Color': '#fff0cc', 'Roughness': .02, 'IOR': 1.49, 'Normal': no}).outputs[0], 2: k.n('BsdfGlossy', {'Color': '#ffe3ae', 'Roughness': .06, 'Normal': no}).outputs[0]}).outputs[0]
    t = k.n('BsdfTransparent', {0: '#ffe2a0'}); lp = k.n('LightPath'); f = k.math('MAXIMUM', lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']); k.shader(k.n('MixShader', {0: f, 1: vetro, 2: t.outputs[0]}).outputs[0])
    miele = k.m
    k = Nodi('bolla'); k.shader(k.n('MixShader', {0: k.math('MAXIMUM', (lp := k.n('LightPath')).outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']), 1: k.n('BsdfGlass', {'Color': '#fff6e0', 'Roughness': 0.0, 'IOR': 1 / 1.49}).outputs[0], 2: k.n('BsdfTransparent').outputs[0]}).outputs[0]); bolla = k.m      # aria dentro il miele
    k = Nodi('opercolo', rough=.6, sss=.4, sss_radius=(1, .5, .2), sss_scale=.07); p = k.pos(); v = k.attr('covata'); g = k.noise(p, 5, 6, .65); fo = k.noise(p, 28, 4, .7)
    c = k.mix(v, k.ramp(g, [(.25, '#a06a22'), (.45, '#c48f42'), (.62, '#d9b672'), (.8, '#e8cd98')]), k.ramp(g, [(.25, '#6e4318'), (.55, '#a06a2c'), (.8, '#c08c48')])); c = k.mix(k.rng(fo, .58, .75, 0, .5), c, '#5c3510')
    k.bsdf(Base_Color=buio(k, c), Normal=k.bump(k.math('ADD', k.math('ADD', k.noise(p, 11, 5, .6), k.math('MULTIPLY', fo, .5)), k.math('MULTIPLY', k.noise(p, 75, 4, .7), .22)), .9, .05)); operc = k.m
    k = Nodi('pollinefavo', rough=.9); p = k.pos(); wa = k.n('TexNoise', {'Vector': p, 'Scale': 11.0, 'Detail': 5.0, 'Roughness': .7}).outputs['Color']; vp = k.n('VectorMath', {0: p, 1: k.scala(wa, (.24, .24, .24))}).outputs[0]
    pal = k.n('SeparateColor', {0: k.n('TexVoronoi', {'Vector': vp, 'Scale': 9.0}).outputs['Color']}).outputs[0]; tinta = k.ramp(pal, [(.05, '#a8641a'), (.25, '#d8962a'), (.45, '#b9762a'), (.6, '#e2b858'), (.78, '#8e6630'), (.95, '#c0a050')])      # chiazze di voli diversi, pestate insieme
    c = k.mix(.50, k.attr('Col', 'Color'), tinta); gv = k.n('TexVoronoi', {'Vector': p, 'Scale': 88.0}); gd, gc = gv.outputs['Distance'], k.n('SeparateColor', {0: gv.outputs['Color']}).outputs[0]                                       # i singoli granelli
    c = k.mix(k.rng(gc, .2, 1, 0, .42), c, '#f0cf86'); c = k.mix(k.rng(gc, .35, 0, 0, .45), c, '#5e3814'); c = k.mix(k.rng(gd, .35, .75, 0, .55), c, '#4a2a10'); fos = k.noise(p, 7, 5, .7); c = k.mix(k.rng(fos, .50, .36, 0, .6), c, k.mix(1.0, c, '#7a4c28', 'MULTIPLY'))
    k.bsdf(Base_Color=buio(k, c), Normal=k.bump(k.math('MULTIPLY', gd, -1.0), .75, .010, k.bump(k.math('ADD', fos, k.math('MULTIPLY', k.noise(p, 24, 3, .6), .4)), .8, .05)), Specular_IOR_Level=.25); poll = k.m
    # larva: tegumento umido e traslucido, corpo grasso bianco, intestino giallo in trasparenza, stigmi bruni
    M = lambda *a: k.math('MULTIPLY', *a)
    k = Nodi('larva', rough=.3, sss=.8, sss_radius=(1, .82, .62), sss_scale=.036, coat=.6); p = k.pos(); sul = k.n('CombineXYZ', {0: k.attr('t'), 1: k.math('MULTIPLY', k.attr('fi'), .06), 2: 0.0}).outputs[0]
    gr = k.noise(p, 34, 4, .65); c = k.mix(k.rng(gr, .35, .65), '#f2e6c8', '#fff8ea'); c = k.mix(k.math('MULTIPLY', k.attr('intestino'), k.rng(k.noise(p, 7, 3), .3, .7, .15, .55)), c, '#dcc083'); c = k.mix(k.math('MULTIPLY', k.attr('piega'), .28), c, '#dfc79a'); c = k.mix(k.math('MULTIPLY', k.attr('stigma'), .62), c, '#9a6832'); c = k.mix(k.math('MULTIPLY', k.attr('capo'), .35), c, '#d8a868')
    h = k.math('ADD', k.math('MULTIPLY', k.noise(sul, 42, 3, .6), .8), k.math('MULTIPLY', k.noise(p, 85, 3, .6), .35))
    k.bsdf(Base_Color=c, Normal=k.bump(h, .5, .012), Roughness=k.rng(k.noise(p, 16, 3), .3, .7, .22, .42), Coat_Roughness=.13, Specular_IOR_Level=.5, Emission_Color='#ffeccb', Emission_Strength=.07); larv = k.m
    k = Nodi('uovo', color='#f6eedb', rough=.30, sss=.7, sss_radius=(1, .8, .55), sss_scale=.012, coat=.4, emit='#ffeccb', emit_strength=.02); k.bsdf(Normal=k.bump(k.voro(k.pos(), 130), .12, .004)); uov = k.m
    # pappa reale: lattiginosa dove è spessa, trasparente e lucida dove è un velo
    k = Nodi('gelatina', color='#f0e2c0', rough=.4, sss=.5, sss_radius=(1, .8, .55), sss_scale=.04); p = k.pos(); sp = k.attr('spessore'); nu = k.rng(k.noise(p, 9, 4, .6), .3, .7, 5, 11)
    op = k.math('SUBTRACT', 1.0, k.math('EXPONENT', k.math('MULTIPLY', k.math('MAXIMUM', sp, 0.0), k.math('MULTIPLY', nu, -1.0))), clamp=True); no = k.bump(k.noise(p, 8, 2, .5), .10, .02); k.bsdf(Normal=no, Specular_IOR_Level=0.0)
    t = k.n('BsdfTransparent', {0: '#fbf0d6'}); sotto = k.n('MixShader', {0: k.math('MULTIPLY', op, .88), 1: t.outputs[0], 2: k.b.outputs[0]}).outputs[0]; lu = k.n('BsdfGlossy', {'Color': '#fff4e0', 'Roughness': .07, 'Normal': no})
    k.shader(k.n('MixShader', {0: k.math('MULTIPLY', k.n('Fresnel', {'IOR': 1.38, 'Normal': no}).outputs[0], k.rng(sp, 0, .012)), 1: sotto, 2: lu.outputs[0]}).outputs[0]); gela = k.m
    k = Nodi('scaglia', rough=.4, sss=.5, sss_radius=(1, .6, .25), sss_scale=.03); k.bsdf(Base_Color=k.ramp(k.noise(k.pos(), 12, 2), [(.35, '#a8701c'), (.5, '#d6a244'), (.65, '#ecca80')])); scag = k.m
    k = Nodi('granello', rough=.75, sss=.3, sss_scale=.01); k.bsdf(Base_Color=k.attr('Col', 'Color')); gran = k.m
    # --- celle: zone come in un vero telaio (covata al centro, polline attorno, miele in alto)
    W, W2, H, O, Q, B, J, U, A_ = (Pezzi() for _ in range(9)); tinte = ['#c98a1c', '#d8a030', '#b86414', '#8c4a18', '#a8842c', '#6e3a20']; TF, tm = giro(168), giro(72); bordi, suoli = [], []
    for c in celle():
        r = math.hypot(*c); a = math.degrees(math.atan2(c[1], c[0])); u = rng.random(); old = np.clip(.95 - .75 * zl.smooth(.8, 2.4, r) + .75 * zl.smooth(3.0, 4.6, r) + rng.normal(0, .12), 0, 1); vis = in_vista(c); fine = r < 2.2; g = np.random.default_rng((int(c[0] * 97 + 5000), int(c[1] * 97 + 5000)))
        if r < .1: tipo = 'uovo'
        elif r < 1.5: tipo = ['larva', 'larva', 'vuota', 'uovo'][int(u * 4)]
        elif -100 < a < -5 and r < 4.3: tipo = 'covata' if u < .8 else ['larva', 'vuota'][u > .9]
        elif r < 2.7: tipo = 'polline' if u < .5 else 'larva' if u < .68 else 'miele' if u < .85 else 'vuota'
        elif 20 < a < 100: tipo = 'opercolo' if u < .62 else 'miele'
        else: tipo = 'miele' if u < .7 else 'opercolo' if u < .84 else 'polline' if u < .93 else 'vuota'
        f1, f2, f3 = rng.uniform(0, 6.3, 3); liv_m = None
        if tipo == 'miele':                                                                                  # livello diverso in ogni cella; il menisco sale lungo le pareti
            z = -rng.choice([rng.uniform(.10, .2), rng.uniform(.2, .55)]) - .05; a1, a2, tx, ty = g.uniform(.10, .15), g.uniform(.018, .030), *g.normal(0, .030, 2)
            liv_m = lambda x, y, c=c, z=z, tx=tx, ty=ty: z + tx * (x - c[0]) + ty * (y - c[1]) + .008 * _onda(x, y, 4.5, 15)
        if vis:
            coperta = tipo in ('opercolo', 'covata'); th = TF if fine else TH; nb, nm, nf = (21, 30, 42) if fine else (12, 11, 7) if tipo == 'miele' else (12, 14, 18); nm, nf = (10, 3) if coperta else (nm, nf)
            V, F, A = cella(c, th, nb, nm, nf, fine); at = dict(vecchia=float(old), miele=liv_m(V[:, 0], V[:, 1]) - V[:, 2] if liv_m else -1., buia=1.0 if r < .1 else .12, **A); (W if fine else W2).add(V, F, **at)
            if fine: n = nb * len(th); bordi.append(V[:n:3]); suoli.append(V[-(nf - 8) * len(th)::5]) if tipo in ('vuota', 'uovo', 'larva') else None
        if tipo == 'miele':
            if vis:
                t = 1 - zl.smooth(0, .24, -z - .066); R1, R2 = contorno(tm, np.full(6, .029), .05), contorno(tm, spessori(c), .062); R = R1 + (R2 - R1) * t + .012; q = np.maximum(np.linspace(1, 0, 32), 1e-6)[:, None] ** .6; x, y = c[0] + q * R * np.cos(tm), c[1] + q * R * np.sin(tm)
                u2 = lambda q, x, y: (lambda w: w * q ** 2 + (1 - w) * ((x - c[0]) ** 2 + (y - c[1]) ** 2) / .225)(zl.smooth(.25, 1, q))        # conca tonda al centro, esagonale solo alla parete (niente pieghe nei riflessi)
                sup = lambda q, x, y: -.02 * _onda(x, y, 7, 6) * (1 - q ** 6) + a1 * (.65 * u2(q, x, y) + .35 * u2(q, x, y) ** 2 - 1) + a2 * (np.exp((q - 1) / .06) - 1); V = np.stack([x, y, liv_m(x, y) + sup(q, x, y)], -1).reshape(-1, 3); H.add(V, griglia(32, len(tm)))                   # il liquido non segue le ondine fini della cera (deforma): conca liscia
                b = np.random.default_rng((int(c[0] * 97 + 5000), int(c[1] * 97 + 5000), 9)); m = b.integers(5, 17)            # bollicine: quasi tutte raccolte sotto il menisco
                i = b.integers(0, len(tm), m); i = np.where(b.random(m) < .6, (i[0] + b.integers(-4, 5, m)) % len(tm), i); qb = np.where(b.random(m) < .7, b.uniform(.74, .93, m), b.uniform(.1, .8, m)); rb = np.clip(b.lognormal(-4.5, .5, m), .004, .026)
                xb, yb = c[0] + qb * R[i] * np.cos(tm[i]), c[1] + qb * R[i] * np.sin(tm[i]); zb = liv_m(xb, yb) + sup(qb, xb, yb) - rb * 1.6 - np.where(b.random(m) < .3, b.uniform(0, .35, m), 0); V, F, _ = granelli(np.stack([xb, yb, zb], 1), rb, 0, 2, 0.); A_.add(V, F)
        elif tipo in ('opercolo', 'covata'):
            cv = tipo == 'covata'; b = rng.uniform(.05, .10) if cv else rng.uniform(-.02, .05)
            def fo(q, t, x, y, b=b, cv=cv): return b * (1 - q ** 2.5) + (.024 if cv else .05) * (1 - q ** 4) * (_onda(x, y, 9, 11) + .7 * _onda(x, y, 19, 12)) - (.03 * np.exp(-((q - .0) / .16) ** 2) if cv else 0)
            V, F = disco(c, -.085, 32, fo, .036, .06)
            if vis: V[:, 2] += .010 * perlin(V, 12, 21) + .006 * perlin(V, 27, 22); O.add(V, F, covata=float(cv))
        elif tipo == 'polline':
            z = -rng.uniform(.35, 1.0); V, F = disco(c, z, 36, lambda q, t, x, y: .07 * q ** 4, .024); co = np.tile(np.array(lin(tinte[rng.integers(6)])), (len(V), 1))
            if vis: V[:, 2] += .045 * perlin(V, 4, 23) + .034 * perlin(V, 9, 24) + .012 * perlin(V, 22, 25); Q.add(V, F, Col=co)
        elif tipo == 'larva':
            d = rng.choice([.2, .3, .42, .45]) * rng.uniform(.92, 1.03); gio = d < .28; cc = (c[0] + rng.normal(0, .02), c[1] + rng.normal(0, .02)); a0 = rng.uniform(0, 6.3); f0 = -2.25
            if vis:
                V, F, A, liv = larva(cc, f0 + .045 if not gio else f0 + .02, min(d * 1.12, .455), a0, gio, int(g.integers(900)), *((280, 76) if fine else (150, 44))); B.add(V, F, **A)
                V, F, sp = pappa(c, liv, int(g.integers(90)), TF if fine else TH, 42 if fine else 26, *((cc, d * 1.55) if gio else ())); J.add(V, F, spessore=sp)
        elif tipo == 'uovo':
            if r < .1:
                V, F, A, liv = larva(c, -2.225, .155, np.random.default_rng(4).uniform(0, 6.3), True, 4, 300, 80); B.add(V, F, **A); V, F, sp = pappa(c, liv, 7, TF, 46, c, .20); J.add(V, F, spessore=sp)
            else: e = rng.normal(0, .05, 2); e = e / np.hypot(*e); V, F = uovo((c[0] - .02 * e[0], c[1] - .02 * e[1], -2.235), (e[0], e[1], .62 if g.random() < .5 else .95), .29, int(g.integers(900))); U.add(V, F)
    # briciole: schegge di cera, polline e peli caduti sui bordi e sui fondi della parte centrale
    g = np.random.default_rng(21); R = np.concatenate(bordi); S_ = np.concatenate(suoli); D = Pezzi(); G = Pezzi()
    i = g.choice(len(R), 260); j = g.choice(len(S_), 120); su = np.array([0, 0, 1.])
    V, F = scaglie(np.concatenate([R[i], S_[j]]), np.tile(su, (380, 1)) + g.normal(0, .25, (380, 3)), g.lognormal(-4.55, .55, 380), 5); D.add(V, F)
    i = g.choice(len(R), 700, p=(lambda w: w / w.sum())(np.exp(4 * perlin(R, 2.2, 31)))); j = g.choice(len(S_), 350); pt = np.concatenate([R[i], S_[j]]); V, F, m = granelli(pt + g.normal(0, .003, pt.shape), g.uniform(.0028, .0062, len(pt)), 6); co = np.array([lin(h) for h in ('#e0a020', '#f0c848', '#d88a1c', '#c86a18', '#e8dc90')])[g.integers(0, 5, len(pt))]; G.add(V, F, Col=np.repeat(co, m, 0))
    salda(W.obj('favo', cera, deforma)); salda(W2.obj('favo2', cera2, deforma)); H.obj('miele', miele, deforma); A_.obj('bolle', bolla, deforma); O.obj('opercoli', operc, deforma); Q.obj('polline', poll, deforma); B.obj('larve', larv, deforma); J.obj('gelatina', gela, deforma); U.obj('uova', uov, deforma); D.obj('scaglie', scag, deforma); G.obj('granelli', gran, deforma)
    # --- api
    M = materiali_ape()
    n = 60; pt = R[g.choice(len(R), n)] + [0, 0, .012]; d = g.normal(0, 1, (n, 3)); d[:, 2] = g.uniform(-.05, .25, n); peli('caduti', pt, d, .13, .0021, M['pelochiaro'], g, (0, 0, -.25), seg=7, ricci=.35, tr=deforma)
    for i, (x, y, yaw, ap, tono, pol) in enumerate([(-2.05, 1.75, -40, (13, 17), .15, False), (1.75, 2.15, 205, (20, 12), .55, False), (2.55, -1.0, 118, (11, 14), .3, True), (-.15, -2.45, 172, (16, 30), .75, False), (-2.75, -1.15, 62, (14, 10), .4, True)]):
        if api: ape(M, x, y, .03, math.radians(yaw), .19, 40 + i, ap, tono, appoggia=bordo_vicino, polline=pol)
    # --- luce: softbox in alto a sinistra + ambiente
    ambiente('interior', .42); grandi = [softbox((-5.5, 6, 6.5), (0, 0, 0), 4.2, 1080, (1, .93, .82)), softbox((-1.2, 1.6, 13), (0, 0, 0), 4.2, 780, (1, .95, .88))]
    for x, y, r in ((4.5, 5.5, 0), (-6.5, -3.5, 0), (5.5, -5.5, 0)): grandi.append(softbox((x, y, 15), (x * .4, y * .4, 0), 2.4, 110, (1, .97, .92), 3.6))
    fl = zl.area((.5, -.4, 14.3), (0, 0, 0), 1.2, 900, (1, .95, .87)); fl.visible_glossy = False                             # flash anulare: porta luce in fondo alle celle, senza riflessi
    o = zl.area((-2.6, 3.3, 12.6), (0, 0, 0), 1.4, 460, (1, .97, .93)); C = {n: bpy.data.collections.new(n) for n in ('bagnati', 'ombre', 'celle')}; fl.light_linking.receiver_collection = C['celle']; o.light_linking.receiver_collection = C['bagnati']; o.light_linking.blocker_collection = C['ombre']
    for x in bpy.data.objects:                                                                              # flash per larve, uova e pappa reale: la cera sottile lo lascia passare
        if x.name in ('larve', 'gelatina', 'uova'): C['bagnati'].objects.link(x)
        if x.name in ('favo', 'favo2', 'larve', 'gelatina', 'uova', 'polline', 'scaglie', 'granelli'): C['celle'].objects.link(x)
        if x.type in ('MESH', 'CURVES') and x.name not in ('favo', 'favo2', 'miele', 'bolle', 'opercoli', 'polline', 'scaglie', 'granelli'): C['ombre'].objects.link(x)
    fuori = bpy.data.collections.new('senza_miele'); solo = bpy.data.collections.new('solo_miele')                          # il miele non vede i softbox grandi (macchie color panna): ha due luci piccole tutte sue
    for x in ('miele', 'bolle'):
        fuori.objects.link(bpy.data.objects[x]); solo.objects.link(bpy.data.objects[x])
    for x in fuori.collection_objects: x.light_linking.link_state = 'EXCLUDE'
    for l in grandi: l.light_linking.receiver_collection = fuori
    for l in (softbox((-4.4, 5.0, 12.5), (0, 0, 0), 2.5, 125, (1, .94, .83), 1.6, 2.0), softbox((1.7, -1.3, 14), (0, 0, 0), 2.0, 100, (1, .94, .83), 1.3, 1.6)): l.light_linking.receiver_collection = solo; l.light_linking.blocker_collection = C['ombre']
    zl.camera(15)


if __name__ == '__main__':
    zl.main(20, build, spp=(14, 10, 18), details=[(500, 500, 240)])
