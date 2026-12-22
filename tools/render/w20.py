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
    k = Nodi('pallina', rough=.85, sss=.3, sss_scale=.03); v = k.voro(k.obj(), 55); k.bsdf(Base_Color=k.mix(k.noise(k.obj(), 30), '#d98a10', '#f2b83a'), Normal=k.bump(v, -.8, .02)); M['polline'] = k.m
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


def bordo_vicino(X, Y):
    """Punto del bordo esagonale più vicino (per appoggiare le zampe)."""
    c = min(celle(), key=lambda c: (c[0] - X) ** 2 + (c[1] - Y) ** 2); dx, dy = X - c[0], Y - c[1]
    a = max(np.arange(6) * np.pi / 3, key=lambda a: dx * math.cos(a) + dy * math.sin(a)); d = AP - (dx * math.cos(a) + dy * math.sin(a)); return X + d * math.cos(a), Y + d * math.sin(a)


KT = 72
TH = np.arange(KT) / KT * 2 * np.pi
ESA = AP / np.cos((TH + np.pi / 6) % (np.pi / 3) - np.pi / 6)     # contorno esagonale (lati verticali)


def anello(sp, tondo):
    """Raggio interno: esagono assottigliato di sp, con spigoli arrotondati."""
    e = ESA - sp / np.cos((TH + np.pi / 6) % (np.pi / 3) - np.pi / 6); m = (AP - sp) * (1.155 - .105 * tondo); k = .02 + .02 * tondo; return -k * np.log(np.exp(-e / k) + np.exp(-m / k))


def cella(c, bordo=.054):
    """Parete di una cella: bordo arrotondato, parete sottile, fondo a tre rombi. Ritorna V, F."""
    A = [(ESA, np.zeros(KT))]
    for f in np.linspace(.25, 1, 6) * np.pi / 2: A.append((ESA + (anello(bordo, 1) - ESA) * math.sin(f), np.full(KT, bordo * 1.15 * (math.cos(f) - 1))))
    for z, sp, t in ((-.12, .058, .95), (-.18, .045, .85), (-.27, .034, .7), (-.45, .03, .55), (-.7, .03, .45), (-1.0, .03, .4), (-1.35, .03, .4), (-1.7, .03, .4), (-1.9, .032, .4)): A.append((anello(sp, t), np.full(KT, z)))
    pir = np.max([np.cos(TH - a) for a in (np.pi / 6, np.pi * 5 / 6, np.pi * 1.5)], 0)
    for f in (.97, .9, .8, .65, .5, .35, .2, .1, .001): r = anello(.032, .4) * f; A.append((r, -2.25 + .62 * r * pir + .05 * (f > .95)))
    r = np.array([a for a, _ in A]); z = np.array([b for _, b in A]); return np.stack([c[0] + r * np.cos(TH), c[1] + r * np.sin(TH), z], -1).reshape(-1, 3), griglia(len(A), KT)


def disco(c, sp, z, n=26, f=None, forma=None):
    """Superficie che chiude la cella a quota z; forma(ρ, θ, x, y) → dislivello."""
    q = np.maximum(np.linspace(1, 0, n)[:, None], 2e-4) ** .85; R = q * anello(sp, .8); x, y = c[0] + R * np.cos(TH), c[1] + R * np.sin(TH)
    h = z + (forma(q, TH, x, y) if forma else 0); return np.stack([x, y, np.broadcast_to(h, x.shape)], -1).reshape(-1, 3), griglia(n, KT)


def larva(c, z, d, rng):
    """Larva perlacea arrotolata a C: corpo a segmenti."""
    a = rng.uniform(0, 6.3) + np.linspace(0, 5.35, 130); t = np.linspace(0, 1, 130); r = d * (.35 + .65 * np.sin(np.pi * np.clip(t, .03, .985)) ** .6) * .47; r = r * (1 - .13 * np.abs(np.cos(t * 13 * np.pi)) ** 4)
    C = np.stack([c[0] + d * .55 * np.cos(a), c[1] + d * .55 * np.sin(a), z + .06 * np.sin(a * 2) + r], 1); return tubo(C, r, 24)


def build():
    zl.reset(20); s = bpy.context.scene; rng = np.random.default_rng(20)
    s.cycles.transparent_max_bounces = 20; s.cycles.max_bounces = 6; s.cycles.diffuse_bounces = 2; s.cycles.debug_use_spatial_splits = True; s.cycles.adaptive_threshold = .05; s.view_settings.exposure = .16
    # --- materiali del favo (fuori dal centro la luce del flash cala)
    buio = lambda k, c: k.mix(k.rng(k.n('VectorMath', {0: k.scala(k.pos(), (1, 1, 0))}, operation='LENGTH').outputs['Value'], 3.0, 4.7, 0, .85), c, k.mix(1.0, c, '#a98030', 'MULTIPLY'))
    k = Nodi('cera', rough=.42, sss=.28, sss_radius=(1, .6, .22), sss_scale=.07); p = k.pos(); z = k.z(p); v = k.attr('vecchia'); g = k.noise(p, 2.2, 5, .6)
    chiara = k.mix(g, '#a4690f', '#d8a63a'); scura = k.mix(g, '#583708', '#9a6a14'); c = k.mix(v, chiara, scura)
    c = k.mix(k.math('MULTIPLY', k.rng(z, -.25, -1.9, 0, .75), k.attr('buia')), c, '#3a1c08'); c = k.mix(k.rng(z, -1.2, -2.0, 0, .5), c, '#a8703a'); c = k.mix(k.rng(k.noise(p, 14, 5, .75), .52, .70, 0, .6), c, '#6e3f0e'); c = k.mix(k.rng(k.noise(p, 38, 3, .7), .62, .76, 0, .22), c, '#f0cc80')
    mi = k.math('MULTIPLY', k.attr('miele'), k.rng(z, -.13, -.24)); ambra = k.ramp(k.rng(z, -2.3, -.2), [(0, '#8a5406'), (.45, '#cc900c'), (.8, '#eeb826'), (1, '#fbdc62')]); ambra = buio(k, ambra); c = k.mix(mi, buio(k, c), ambra)
    k.bsdf(Emission_Color=ambra, Emission_Strength=k.math('MULTIPLY', mi, k.rng(k.noise(p, .55, 2), .38, .62, .08, .40)))        # luce che filtra dalla cera sottile dentro il miele
    h = k.math('ADD', k.math('MULTIPLY', k.noise(p, 9, 5, .6), 1.0), k.math('MULTIPLY', k.noise(p, 34, 3, .55), .22))
    k.bsdf(Base_Color=c, Normal=k.bump(h, .6, .04), Roughness=k.rng(k.noise(p, 20, 3), .3, .7, .3, .55), Coat_Weight=.05, Coat_Roughness=.3, Specular_IOR_Level=.36, Specular_Tint='#ffdca0'); cera = k.m
    k = Nodi('miele', color='#ffeab4', rough=.03, trans=1, ior=1.49); p = k.pos(); k.bsdf(Normal=k.bump(k.noise(p, 3.5, 2), .25, .05), Specular_IOR_Level=.5)
    t = k.n('BsdfTransparent', {0: '#ffe2a0'}); lp = k.n('LightPath'); f = k.math('MAXIMUM', lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']); k.shader(k.n('MixShader', {0: f, 1: k.b.outputs[0], 2: t.outputs[0]}).outputs[0])
    miele = k.m
    k = Nodi('opercolo', rough=.6, sss=.4, sss_radius=(1, .5, .2), sss_scale=.07); p = k.pos(); v = k.attr('covata'); g = k.noise(p, 5, 6, .65); fo = k.noise(p, 28, 4, .7)
    c = k.mix(v, k.ramp(g, [(.25, '#a06a22'), (.45, '#c48f42'), (.62, '#d9b672'), (.8, '#e8cd98')]), k.ramp(g, [(.25, '#6e4318'), (.55, '#a06a2c'), (.8, '#c08c48')])); c = k.mix(k.rng(fo, .58, .75, 0, .5), c, '#5c3510')
    k.bsdf(Base_Color=buio(k, c), Normal=k.bump(k.math('ADD', k.noise(p, 11, 5, .6), k.math('MULTIPLY', fo, .5)), .9, .05)); operc = k.m
    k = Nodi('pollinefavo', rough=.9); p = k.pos(); vo = k.voro(k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 9.0}).outputs['Color'], (.08, .08, .08))}).outputs[0], 17); c = k.attr('Col', 'Color')
    c = k.mix(k.rng(vo, .1, .6, 0, .55), c, k.mix(.5, c, '#2a1404', 'MULTIPLY')); c = k.mix(k.rng(k.noise(p, 6), .4, .65, 0, .5), c, '#e0a12e'); k.bsdf(Base_Color=c, Normal=k.bump(k.math('ADD', k.math('MULTIPLY', vo, -1), k.math('MULTIPLY', k.noise(p, 60, 3), .3)), .9, .05), Subsurface_Weight=.15, Subsurface_Scale=.03); poll = k.m
    k = Nodi('larva', color='#fbf3dc', rough=.16, sss=.35, sss_radius=(1, .8, .6), sss_scale=.05, coat=.6, emit='#f4e8cc', emit_strength=.09); larv = k.m
    gela, _ = zl.material('gelatina', '#efe2c2', .06, sss=.3, sss_radius=(1, .8, .5), sss_scale=.05, coat=1)      # pappa reale
    # --- celle: zone come in un vero telaio (covata al centro, polline attorno, miele in alto)
    W, H, O, Q, B, J = (Pezzi() for _ in range(6)); tinte = ['#c98a1c', '#d8a030', '#b86414', '#8c4a18', '#a8842c', '#6e3a20']
    for c in celle():
        r = math.hypot(*c); a = math.degrees(math.atan2(c[1], c[0])); u = rng.random(); old = np.clip(.95 - .75 * zl.smooth(.8, 2.4, r) + .75 * zl.smooth(3.0, 4.6, r) + rng.normal(0, .12), 0, 1)
        if r < .1: tipo = 'uovo'
        elif r < 1.5: tipo = ['larva', 'larva', 'vuota', 'uovo'][int(u * 4)]
        elif -100 < a < -5 and r < 4.3: tipo = 'covata' if u < .8 else ['larva', 'vuota'][u > .9]
        elif r < 2.7: tipo = 'polline' if u < .5 else 'larva' if u < .68 else 'miele' if u < .85 else 'vuota'
        elif 20 < a < 100: tipo = 'opercolo' if u < .62 else 'miele'
        else: tipo = 'miele' if u < .7 else 'opercolo' if u < .84 else 'polline' if u < .93 else 'vuota'
        V, F = cella(c); W.add(V, F, vecchia=float(old), miele=float(tipo == 'miele'), buia=1.0 if r < .1 else .35); f1, f2, f3 = rng.uniform(0, 6.3, 3)
        if tipo == 'miele':
            z = -rng.choice([rng.uniform(.10, .2), rng.uniform(.2, .55)]); V, F = disco(c, .03, z, forma=lambda q, t, x, y: .075 * np.exp((q - 1) / .06) + .045 * (1 - q * q) + .012 * _onda(x, y, 5, 15)); H.add(V, F)
        elif tipo in ('opercolo', 'covata'):
            cv = tipo == 'covata'; b = rng.uniform(.05, .10) if cv else rng.uniform(-.02, .05)
            def fo(q, t, x, y, b=b, cv=cv): return b * (1 - q ** 2.5) + (.024 if cv else .05) * (1 - q ** 4) * (_onda(x, y, 9, 11) + .7 * _onda(x, y, 19, 12)) - (.03 * np.exp(-((q - .0) / .16) ** 2) if cv else 0)
            V, F = disco(c, .05, -.075, 34, forma=fo); O.add(V, F, covata=float(cv))
        elif tipo == 'polline':
            z = -rng.uniform(.35, 1.0); V, F = disco(c, .03, z, 30, forma=lambda q, t, x, y: .05 * _onda(x, y, 14, 13) + .03 * _onda(x, y, 30, 14) + .05 * q ** 3); Q.add(V, F, Col=np.tile(np.array(lin(tinte[rng.integers(6)])), (len(V), 1)))
        elif tipo == 'larva':
            d = rng.choice([.2, .3, .42, .45]) * rng.uniform(.92, 1.03); V, F = larva((c[0] + rng.normal(0, .02), c[1] + rng.normal(0, .02)), -2.05 + (.55 if d > .28 else .1), d, rng); B.add(V, F); gq = np.linspace(1, .001, 14)[:, None]; gr = gq * d * 1.12 * (1 + .06 * np.sin(2 * TH + f1) + .04 * np.sin(5 * TH + f2)); gz = -2.0 + (.55 if d > .28 else .1) - .05 * np.exp((gq - 1) / .08) + .01 * np.sin(3 * TH + f3) * gq; V, F = np.stack([c[0] + gr * np.cos(TH), c[1] + gr * np.sin(TH), gz + 0 * gr], -1).reshape(-1, 3), griglia(14, KT); J.add(V, F)
        elif tipo == 'uovo':
            if r < .1: V, F = larva(c, -2.12, .15, np.random.default_rng(4))
            else: e = rng.normal(0, .05, 2); V, F = tubo(curva([(c[0], c[1], -2.2), (c[0] + e[0], c[1] + e[1], -2.0), (c[0] + 3 * e[0], c[1] + 3 * e[1], -1.86)], 12), .040 * np.sin(np.linspace(.6, 2.6, 12)) ** .5, 10)
            B.add(V, F)
    W.obj('favo', cera, deforma); H.obj('miele', miele, deforma); O.obj('opercoli', operc, deforma); Q.obj('polline', poll, deforma); B.obj('larve', larv, deforma); J.obj('gelatina', gela, deforma)
    # --- api
    M = materiali_ape()
    for i, (x, y, yaw, ap, tono, pol) in enumerate([(-2.05, 1.75, -40, (13, 17), .15, False), (1.75, 2.15, 205, (20, 12), .55, False), (2.55, -1.0, 118, (11, 14), .3, True), (-.15, -2.45, 172, (16, 30), .75, False), (-2.75, -1.15, 62, (14, 10), .4, True)]):
        ape(M, x, y, .03, math.radians(yaw), .19, 40 + i, ap, tono, appoggia=bordo_vicino, polline=pol)
    # --- luce: softbox in alto a sinistra + ambiente
    ambiente('interior', .42); zl.area((-5.5, 6, 6.5), (0, 0, 0), 2.2, 1250, (1, .93, .82)); zl.area((-1.2, 1.6, 13), (0, 0, 0), 3, 800, (1, .95, .88))
    for x, y, r in ((4.5, 5.5, 0), (-6.5, -3.5, 0), (5.5, -5.5, 0)): a = zl.area((x, y, 15), (x * .4, y * .4, 0), 1.6, 110, (1, .97, .92)); a.data.shape = 'RECTANGLE'; a.data.size_y = 2.6
    zl.camera(15)


if __name__ == '__main__':
    zl.main(20, build, spp=(14, 14, 32), details=[(500, 500, 240)])
