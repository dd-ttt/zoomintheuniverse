"""22 — Occhio: macrofotografia di un occhio umano (iride a fibre vere, cornea che rifrange, ciglia, pori, bordo lacrimale)."""
import bpy, math, os
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import zl
from zl import lin

TAU = 2 * np.pi


# ================================================================ aiuti per i nodi
class Nodi:
    """Scorciatoie per i materiali: ogni metodo ritorna il socket d'uscita."""
    def __init__(s, nome, color='#cccccc', **kw): s.m, s.b = zl.material(nome, color, **kw); s.t = s.m.node_tree
    def set(s, sock, v):
        if isinstance(v, str): v = lin(v)
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        else: sock.default_value = v
    def n(s, tipo, ins=(), **props):
        k = s.t.nodes.new('ShaderNode' + tipo)
        for a, v in props.items(): setattr(k, a, v)
        for a, v in dict(ins).items(): s.set(k.inputs[a], v)
        return k
    def bsdf(s, **ins):
        for a, v in ins.items(): s.set(s.b.inputs[a.replace('_', ' ')], v)
        return s
    def pos(s): return s.n('NewGeometry').outputs['Position']
    def obj(s): return s.n('TexCoord').outputs['Object']
    def uv(s): return s.n('TexCoord').outputs['UV']
    def attr(s, nome, out='Factor'): return s.n('Attribute', attribute_name=nome).outputs[out]
    def scala(s, v, k): return s.n('VectorMath', {0: v, 1: k}, operation='MULTIPLY').outputs[0]
    def vadd(s, v, k): return s.n('VectorMath', {0: v, 1: k}, operation='ADD').outputs[0]
    def warp(s, v, scale, q): return s.vadd(v, s.scala(s.n('TexNoise', {'Vector': v, 'Scale': scale, 'Detail': 2}).outputs['Color'], (q, q, 0)))
    def noise(s, v, scale, det=4, rough=.55, dist=0.0): return s.n('TexNoise', {'Vector': v, 'Scale': scale, 'Detail': det, 'Roughness': rough, 'Distortion': dist}).outputs['Factor']
    def voro(s, v, scale, feat='F1', out='Distance', rnd=1.0): return s.n('TexVoronoi', {'Vector': v, 'Scale': scale, 'Randomness': rnd}, feature=feat).outputs[out]
    def math(s, op, a, b=0.0, c=0.0): return s.n('Math', {0: a, 1: b, 2: c}, operation=op).outputs[0]
    def mul(s, a, b): return s.math('MULTIPLY', a, b)
    def add(s, *v):
        r = v[0]
        for q in v[1:]: r = s.math('ADD', r, q)
        return r
    def rng(s, v, a, b, c=0.0, d=1.0, liscio=False): return s.n('MapRange', {'Value': v, 'From Min': a, 'From Max': b, 'To Min': c, 'To Max': d}, interpolation_type='SMOOTHSTEP' if liscio else 'LINEAR').outputs[0]
    def bump(s, h, forza=.5, dist=.02, norm=None):
        k = s.n('Bump', {'Height': h, 'Strength': forza, 'Distance': dist})
        if norm is not None: s.set(k.inputs['Normal'], norm)
        return k.outputs[0]
    def ramp(s, f, punti):
        k = s.n('ValToRGB', {0: f}); e = k.color_ramp
        while len(e.elements) < len(punti): e.elements.new(.5)
        for el, (p, c) in zip(e.elements, punti): el.position = p; el.color = lin(c)
        return k.outputs[0]
    def mix(s, f, a, b, modo='MIX'): k = s.n('Mix', data_type='RGBA', blend_type=modo); s.set(k.inputs[0], f); s.set(k.inputs[6], a); s.set(k.inputs[7], b); return k.outputs[2]
    def img(s, im, vec, interp='Cubic', ext='REPEAT'): return s.n('TexImage', {'Vector': vec}, image=im, interpolation=interp, extension=ext).outputs['Color']
    def shader(s, sock): s.t.links.new(sock, next(n for n in s.t.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0]); return s.m
    def vetro(s, sh, tinta='#ffffff', diffusa=True):
        """Trasparente per i raggi d'ombra: la luce attraversa senza caustiche."""
        lp = s.n('LightPath'); f = s.math('MAXIMUM', lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray']) if diffusa else lp.outputs['Is Shadow Ray']
        return s.n('MixShader', {0: f, 1: sh, 2: s.n('BsdfTransparent', {0: tinta}).outputs[0]}).outputs[0]


# ================================================================ numpy → Blender
def mesh(nome, V, F, mat=None, attrs=(), uv=None):
    """V (n,3); F = array (o lista di array) di facce; attrs = {nome: (n,), (n,3) o (n,4)}; uv per vertice."""
    F = [np.asarray(f, np.int32) for f in (F if isinstance(F, list) else [F]) if len(f)]
    me = bpy.data.meshes.new(nome); me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    loops = np.concatenate([f.ravel() for f in F]); tot = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in F])
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops); me.polygons.add(len(tot))
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32))
    if uv is not None: me.uv_layers.new(name='UV').data.foreach_set('uv', np.asarray(uv, np.float32)[loops].ravel())
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(tot), bool))
    for k, a in dict(attrs).items():
        a = np.asarray(a, np.float32); t = {1: ('FLOAT', 'value'), 3: ('FLOAT_VECTOR', 'vector'), 4: ('FLOAT_COLOR', 'color')}[1 if a.ndim == 1 else a.shape[1]]
        me.attributes.new(k, t[0], 'POINT').data.foreach_set(t[1], a.ravel())
    o = bpy.data.objects.new(nome, me); bpy.context.collection.objects.link(o)
    if mat: me.materials.append(mat)
    return o


def griglia(nu, nv, chiuso=True):
    """Facce di una griglia nu×nv (v ciclico se chiuso)."""
    i = np.arange(nu - 1)[:, None] * nv; j = np.arange(nv if chiuso else nv - 1)[None]; k = (j + 1) % nv
    return np.stack([i + j, i + nv + j, i + nv + k, i + k], -1).reshape(-1, 4)


def peli(nome, P, R, mat, attrs=()):
    """P (n,k,3) punti dei peli, R (n,k) raggi → curve capelli di Blender."""
    n, k = P.shape[:2]; h = bpy.data.hair_curves.new(nome); h.add_curves([k] * n); h.position_data.foreach_set('vector', np.asarray(P, np.float32).ravel())
    h.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(R, np.float32).ravel())
    h.attributes.new('t', 'FLOAT', 'POINT').data.foreach_set('value', np.tile(np.linspace(0, 1, k, dtype=np.float32), n))
    for a, v in dict(attrs).items(): h.attributes.new(a, 'FLOAT', 'CURVE').data.foreach_set('value', np.asarray(v, np.float32))
    o = bpy.data.objects.new(nome, h); bpy.context.collection.objects.link(o); h.materials.append(mat); return o


def immagine(nome, a, dati=False):
    """Array HxW o HxWx3 (0..1, riga 0 = v 0) → immagine Blender. dati=True → virgola mobile, senza spazio colore."""
    h, w = a.shape[:2]; im = bpy.data.images.new(nome, w, h, float_buffer=dati, is_data=dati)
    q = np.ones((h, w, 4), np.float32); q[..., :3] = a if a.ndim == 3 else a[..., None]
    im.pixels.foreach_set(q.ravel()); im.update(); im.pack(); return im


def curva(p, n):
    """Catmull-Rom campionata a passo d'arco costante in n punti."""
    p = np.asarray(p, float); q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); m = len(p) - 1
    t = np.linspace(0, m, m * 60 + 1); i = np.minimum(t.astype(int), m - 1); t = (t - i)[:, None]; a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    r = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; u = np.linspace(0, s[-1], n); return np.stack([np.interp(u, s, r[:, k]) for k in range(r.shape[1])], 1)


def fbm(V, seme, f=1.0, ott=4, ruv=.5):
    """Rumore liscio: somma di onde casuali sui punti V (…, d)."""
    r = np.random.default_rng(seme); V = np.asarray(V, np.float32); s = np.zeros(V.shape[:-1], np.float32); a = 1.0
    for _ in range(ott):
        for _ in range(6): d = r.normal(size=V.shape[-1]); d /= np.linalg.norm(d); s += np.float32(a / 6 * 1.7) * np.sin(V @ d.astype(np.float32) * np.float32(f * r.uniform(.6, 1.5)) + np.float32(r.uniform(0, TAU)))
        f *= 2.05; a *= ruv
    return s


def ss(a, b, x): return zl.smooth(a, b, x)
def smax(a, b, k): h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return b + (a - b) * h + k * h * (1 - h)
def esa(h): return np.array(lin(h)[:3])


def memo(f, *a):
    """Calcola f(*a) una volta sola: il risultato resta in ZL_OUT finché il codice di f non cambia."""
    import hashlib, inspect; q = os.path.join(zl.OUT, f'.{f.__name__}_{hashlib.md5((inspect.getsource(f) + repr(a)).encode()).hexdigest()[:10]}.npz')
    if os.path.exists(q): z = np.load(q); return [z[k] for k in z.files]
    r = f(*a); np.savez(q[:-4] + f'_{os.getpid()}.tmp.npz', *r); os.replace(q[:-4] + f'_{os.getpid()}.tmp.npz', q); return list(r)


# ================================================================ iride: mappa polare (θ × ρ) dipinta fibra per fibra
def iride(seme=22, A=8192, M=1024):
    """Ritorna (colore sRGB M×A×3, altezza M×A). ρ=0 bordo pupilla, ρ=1 limbo."""
    r = np.random.default_rng(seme); rho = (np.arange(M) + .5) / M; H = np.zeros((M, A), np.float32); T = np.zeros((M, A), np.float32); righe = np.arange(M)[:, None]
    # cripte: i «buchi» a losanga fra le fibre
    nc = 44; ct = r.uniform(0, TAU, nc); cr = np.where(r.random(nc) < .72, r.uniform(.30, .50, nc), r.uniform(.55, .85, nc)); ca = r.uniform(.022, .075, nc) * np.where(cr > .5, .5, 1); cb = r.uniform(.05, .13, nc) * np.where(cr > .5, .6, 1)
    raggio = 60 + 80 * rho          # px per radiante / unità, per avere larghezze costanti
    def sposta(t0):
        d = (t0[:, None] - ct + np.pi) % TAU - np.pi; g = ca * np.exp(-((rho[:, None] - cr) / cb) ** 2); return t0 + (np.sign(d) * (np.sqrt(d * d + g * g) - np.abs(d)) * np.exp(-(d / (5 * ca)) ** 2)).sum(1)
    onda = np.stack([gaussian_filter1d(r.normal(size=(2400, M + 400)).astype(np.float32), s, axis=1)[:, 200:-200] * math.sqrt(s) * 1.9 for s in (30, 95)])      # ondulazioni pronte
    k = 0
    def fibra(t0, r0, r1, larg, alt, tono, amp, dritta=False):
        nonlocal k
        w = onda[0, k % 2400] * .20 + onda[1, (k * 7) % 2400]; k += 1; t = t0 + amp * w; t = t if dritta else sposta(t)
        ta = ss(r0, r0 + .06, rho) * (1 - ss(r1 - .16, r1, rho)); L = larg * (.45 + .55 * ta) * (1 + .18 * onda[0, (k * 3) % 2400]); px = np.maximum(L / raggio / TAU * A, .6)
        W = int(px.max()) + 2; off = np.arange(-W, W + 1)[None]; c = t / TAU * A; i0 = np.floor(c).astype(int)[:, None]; u = (i0 + off + .5 - c[:, None]) / px[:, None]
        p = np.clip(1 - u * u, 0, 1); h = (alt * (.7 + .3 * ta) * (ta > .001))[:, None] * (.62 + .38 * np.sqrt(p)) * (p > 0); col = (i0 + off) % A; v = H[righe, col]; m = h > v
        H[righe, col] = np.where(m, h, v); T[righe, col] = np.where(m, (tono + .10 * onda[0, (k * 5) % 2400])[:, None] * (.62 + .38 * p), T[righe, col])
    for a in np.sort(r.random(950)) * TAU: fibra(a, .10, 1.1, r.uniform(1.0, 2.2), r.uniform(.12, .34), r.uniform(.10, .38), .019)
    for a in r.random(700) * TAU: fibra(a, r.uniform(.2, .4), 1.1, r.uniform(.6, 1.5), r.uniform(.34, .60), r.uniform(.30, .62), .014)
    for a in r.random(620) * TAU: fibra(a, -.1, r.uniform(.26, .42), r.uniform(.35, .8), r.uniform(.30, .58), r.uniform(.35, .75), .008, True)
    for a in r.random(330) * TAU:
        w, h, t = r.uniform(.7, 1.7), r.uniform(.60, .92), r.uniform(.55, .95); e = r.uniform(.8, 1.3); q = r.uniform(.22, .33); fibra(a, q, e, w, h, t, .013)
        if r.random() < .5: fibra(a + r.normal(0, .02), q + r.uniform(.1, .3), 1.1, w * .7, h * .92, t, .016)
    # collaretto: archi a zig-zag che uniscono le fibre
    for a in np.arange(90) / 90 * TAU + r.normal(0, .03, 90):
        n = int(r.uniform(.05, .15) / TAU * A); j = np.arange(n); u = np.linspace(-1, 1, n); c = .285 + .03 * math.sin(3 * a + 1) + .02 * math.sin(7 * a) + r.normal(0, .014) + r.uniform(-.045, .055) * (1 - u * u) + r.normal(0, .03) * u
        i = (j + int(a / TAU * A)) % A; w = r.uniform(.006, .015) * (1.02 - u ** 4) * M; off = np.arange(-20, 21)[:, None]; c = c * M; i0 = np.floor(c).astype(int); q = np.clip(1 - ((i0 + off + .5 - c) / w) ** 2, 0, 1); rr = np.clip(i0 + off, 0, M - 1); h = r.uniform(.6, .95) * (.6 + .4 * np.sqrt(q)) * (q > 0); v = H[rr, i[None]]; m = h > v; H[rr, i[None]] = np.where(m, h, v); T[rr, i[None]] = np.where(m, r.uniform(.45, .8) * (.6 + .4 * q), T[rr, i[None]])
    # le fibre vere sono traslucide: bordi morbidi e un velo diffuso
    sf = lambda a, y, x: gaussian_filter(a, (y, x), mode=('nearest', 'wrap')); T = .60 * sf(T, 1.6, 1.3) + .26 * sf(T, 9, 4.5) + .16 * sf(T, 26, 22); H = .7 * sf(H, 1.8, 1.5) + .3 * sf(H, 8, 6)
    # solchi di contrazione (cerchi parziali)
    th = (np.arange(A) + .5) / A * TAU; cs = np.stack([np.cos(th), np.sin(th)], 1)
    for q, s in ((.60, 5), (.74, 6), (.86, 7)): g = np.exp(-((rho[:, None] - q - .018 * fbm(cs, s, 3, 3)[None]) / .018) ** 2) * np.clip(.5 + fbm(cs, s + 9, 2, 2), 0, 1)[None]; H -= .16 * g.astype(np.float32); T *= 1 - .30 * g.astype(np.float32)
    rr = (np.arange(M) + .5) / M; Q = np.stack([(1 + rr[:, None]) * cs[None, :, 0], (1 + rr[:, None]) * cs[None, :, 1]], -1); grana = fbm(Q, 71, 60, 4, .75); neb = fbm(Q, 72, 3.2, 4)
    T = np.clip(T + .05 * grana + .10 * neb * T, 0, 1.2); H = H + .02 * grana
    # colore: fondo blu notte → azzurro → fibre quasi bianche, alone ambrato al collaretto, limbo scuro
    pt = np.array([0, .18, .40, .62, .85, 1.2]); pc = np.array([esa(c) for c in ('#0d1c2c', '#1f4360', '#3f7ca6', '#76aed0', '#bcdcec', '#eef6fa')]); C = np.stack([np.interp(T, pt, pc[:, i]) for i in range(3)], -1).astype(np.float32)
    amb = np.clip(1.05 * np.exp(-((rho - .20) / .13) ** 2)[:, None] * (1 + .55 * neb) + .30 * np.exp(-((rho - .36) / .10) ** 2)[:, None] * np.clip(grana * .5 + neb * 1.3, 0, 1), 0, 1)[..., None]
    pa = np.array([esa(c) for c in ('#1c0e05', '#4f2c10', '#96602a', '#c99a55', '#ecd09a', '#fbeed2')]); Ca = np.stack([np.interp(T, pt, pa[:, i]) for i in range(3)], -1); C = C * (1 - .85 * amb) + Ca * .85 * amb
    for _ in range(9):          # piccole macchie di melanina
        a, q, s = r.uniform(0, TAU), r.uniform(.4, .92), r.uniform(.012, .035); d = np.hypot(((th - a + np.pi) % TAU - np.pi)[None] * (1 + q) * .75, rho[:, None] - q) + .010 * neb; f = (.75 * (1 - ss(s * .5, s, d)))[..., None]; C = C * (1 - f) + f * esa('#7a4a1c') * (.4 + T[..., None])
    lim = ss(.80, 1.0, rho)[:, None]; lim = np.clip(lim + ss(.78, 1.02, rho[:, None] + .035 * fbm(cs, 33, 12, 3)[None]) * .35, 0, 1)[..., None]
    C = C * (1 - .86 * lim) + esa('#0c1a28') * .86 * lim
    # orlo pigmentato della pupilla (perline brune)
    o = 1 - ss(.012, .040, rho[:, None] + .010 * np.sin(th * 95 + 5 * fbm(cs, 41, 8, 2))[None] + .006 * fbm(cs, 42, 30, 2)[None]); C = C * (1 - o[..., None]) + esa('#170a05') * o[..., None]; H = H * (1 - o) + .55 * o
    return np.clip(C, 0, 1).astype(np.float32) ** (1 / 2.2), H.astype(np.float32)


# ================================================================ forma dell'occhio (unità Blender, centro pupilla = origine)
def B(L): p = np.asarray(L, float); return np.stack([(p[:, 0] - 500) / 100, (500 - p[:, 1]) / 100], 1)


SOPRA = B([(166, 531), (190, 517), (222, 498), (270, 462), (340, 424), (420, 401), (500, 393), (580, 398), (660, 416), (735, 444), (795, 473), (840, 497)])      # bordo palpebra superiore (contatto col bulbo)
SOTTO = B([(166, 531), (196, 541), (240, 553), (310, 583), (400, 615), (490, 630), (580, 632), (660, 618), (735, 588), (795, 543), (840, 497)])
PIEGA = B([(196, 452), (240, 408), (310, 358), (400, 322), (500, 308), (600, 311), (690, 332), (770, 370), (840, 422), (900, 474)])      # solco palpebrale
RS, RC, RL = 4.2, 1.84, 1.42       # raggi: sclera, cornea, limbo


def zsfera(r): return np.sqrt(np.maximum(RS * RS - r * r, .3)) - RS


def profilo_bulbo(r):
    """Altezza della superficie bagnata dell'occhio: cornea + sclera con raccordo morbido."""
    g = np.linspace(-6, 6, 2401); a = np.abs(g); z0 = zsfera(RL); c = np.sqrt(np.maximum(RC ** 2 - a ** 2, 0)) - math.sqrt(RC ** 2 - RL ** 2) + z0
    return np.interp(r, g, gaussian_filter1d(np.where(a < RL, c, zsfera(a)), 13))


class Linea:
    """Distanza con segno da una linea aperta (positiva verso l'alto) e posizione 0..1 lungo la linea."""
    def __init__(s, P, n=900): s.P = curva(P, n); s.k = cKDTree(s.P); t = np.gradient(s.P, axis=0); s.N = np.stack([-t[:, 1], t[:, 0]], 1); s.N /= np.linalg.norm(s.N, axis=1)[:, None]; s.n = n
    def __call__(s, p): d, i = s.k.query(p, workers=2); return np.where(((p - s.P[i]) * s.N[i]).sum(1) >= 0, d, -d), i / (s.n - 1)


def pelle(mat):
    su, gi = curva(SOPRA, 820), curva(SOTTO, 780); C = np.vstack([su, gi[::-1][1:-1]]); n = len(C)         # anello orario del bordo
    for _ in range(3): C = gaussian_filter1d(C, 1.5, axis=0, mode='wrap')
    t = np.gradient(np.vstack([C[-3:], C, C[:3]]), axis=0)[3:-3]; N = np.stack([-t[:, 1], t[:, 0]], 1); N /= np.linalg.norm(N, axis=1)[:, None]; N = gaussian_filter1d(N, 6, axis=0, mode='wrap')
    pol = np.unwrap(np.arctan2(C[:, 1], C[:, 0])); nor = np.unwrap(np.arctan2(N[:, 1], N[:, 0])); nor += TAU * round((pol - nor).mean() / TAU); a = gaussian_filter1d(.5 * (pol + nor) - np.linspace(0, -TAU, n), 12, mode='wrap') + np.linspace(0, -TAU, n)
    Bo = 7.6 * np.stack([np.cos(a), np.sin(a)], 1)
    alto = np.r_[np.ones(820), np.zeros(n - 820)]; alto = gaussian_filter1d(alto, 18, mode='wrap')      # 1 palpebra superiore, 0 inferiore
    larg = (.075 * alto + .20 * (1 - alto)) * np.clip(.35 + .65 * np.minimum(ss(-3.2, -2.2, C[:, 0]), 1 - ss(2.9, 3.35, C[:, 0])), 0, 1)      # larghezza del bordo umido
    # righe: retro nascosto, bordo (0..1), poi pelle
    e = np.linspace(0, 1, 235) ** 2.3; U = np.r_[np.linspace(-.5, 1, 17), np.ones(len(e) - 1) * 1]; E = np.r_[np.zeros(17), e[1:]]
    P = C[None] + (N * larg[:, None])[None] * U[:, None, None]; P = P + (Bo - (C + N * larg[:, None]))[None] * E[:, None, None]; m = len(U); X = P.reshape(-1, 2); u = np.repeat(U, n); al = np.tile(alto, m)
    orlo = C + N * larg[:, None]; k = cKDTree(np.vstack([orlo, orlo[:1]])); d = k.query(X, workers=2)[0] * (np.repeat(E, n) > 0)          # distanza dal bordo esterno
    x, y = X.T; r = np.hypot(x, y); S = np.where(r < 3.9, zsfera(np.minimum(r, 3.9)), zsfera(3.9) - (r - 3.9) * .9)
    # --- palpebra appoggiata sul bulbo
    sp = .27 * np.sqrt(np.clip(1 - (1 - np.clip(u, 0, 1)) ** 2.2, 0, 1)) - .10 * ss(0, -.5, u); bordo = -.075 * np.exp(-d / .035) * (np.repeat(E, n) > 0) - .075 * (np.repeat(E, n) == 0) * ss(.6, 1, u)
    canto = np.minimum(ss(-3.3, -2.4, x), 1 - ss(2.8, 3.4, x)); sp = sp * (.55 + .45 * canto)
    L = S + sp + bordo + (1 - al) * .075 * np.exp(-((d - .34) / .26) ** 2) * canto
    # --- viso: orbita, arcata sopraccigliare, naso, guancia
    F = -1.15 + 2.0 * ss(1.4, 4.9, y) + .75 * ss(-1.2, -4.9, y) + 1.9 * ss(-2.9, -5.6, x) * (.7 + .3 * ss(3, -2, y)) - .55 * ss(2.6, 5.6, x) + .30 * np.exp(-((x - 1.2) / 2.2) ** 2 - ((y - 2.9) / .9) ** 2)
    pi = Linea(PIEGA); dk, tk = pi(X); f = ss(.0, .16, tk) * (1 - ss(.86, 1.0, tk)); sopra = np.clip(dk, 0, 9)
    piega = np.where(dk > 0, .02 + (.20 + .10 * np.sin(np.pi * np.clip(tk, 0, 1))) * (1 - np.exp(-sopra / .10)) + .10 * (1 - np.exp(-sopra / .6)), -.055 * np.exp(dk / .10)) * f * (y > 0)
    Z = smax(L + piega, F, .42)
    # --- solchi fini: pieghe secondarie, sotto l'occhio, zampe di gallina leggere
    solchi = [([(300, 338), (400, 300), (510, 285), (620, 290), (720, 318), (800, 358)], .022, .045), ([(330, 392), (420, 366), (510, 357), (600, 361), (690, 380)], .012, .025), ([(262, 430), (330, 386), (410, 352), (500, 339), (590, 341), (690, 362), (760, 392)], .012, .022),
              ([(196, 566), (250, 606), (330, 650), (430, 684), (540, 696), (650, 688)], .032, .07), ([(214, 596), (290, 660), (390, 712), (500, 738), (610, 738)], .034, .10), ([(330, 622), (430, 652), (530, 664), (640, 655), (720, 628)], .014, .028), ([(420, 640), (520, 676), (640, 674), (740, 636), (800, 590)], .010, .022),
              ([(858, 502), (900, 520), (950, 548)], .020, .03), ([(862, 484), (910, 482), (965, 490)], .016, .03), ([(850, 520), (890, 552), (930, 594)], .014, .03), ([(160, 536), (128, 548), (90, 566)], .02, .035), ([(560, 716), (660, 708), (760, 668)], .012, .03)]
    r0 = np.random.default_rng(5)
    for _ in range(26):          # rughette casuali della palpebra inferiore e superiore
        a0 = r0.uniform(300, 700); b0 = r0.choice([r0.uniform(645, 790), r0.uniform(322, 380)]); l = r0.uniform(50, 130); s = (a0 - 510) / 330 * (.55 if b0 > 500 else -.45); solchi.append(([(a0 + q * l, b0 - q * l * s + r0.normal(0, 4) - (abs(q) ** 2) * l * .18 * (1 if b0 > 500 else -1)) for q in (-1, -.5, 0, .5, 1)], r0.uniform(.004, .009), r0.uniform(.012, .022)))
    for q, h, w in solchi:
        g = Linea(B(q), 300); v = np.abs(X - g.P.mean(0)).max(1) < np.ptp(g.P, axis=0).max() * .6 + .3; dd, tt = g(X[v]); Z[v] -= h * np.exp(-(dd / w) ** 2) * ss(0, .25, tt) * (1 - ss(.75, 1, tt)) - .35 * h * np.exp(-((np.abs(dd) - 2.2 * w) / (1.2 * w)) ** 2) * ss(0, .25, tt) * (1 - ss(.75, 1, tt))
    fuori = ss(.02, .5, d); V3 = np.c_[X, 0 * x]; Z += fuori * (.014 * fbm(X, 3, 2.2, 3) + .006 * fbm(X, 4, 9, 3))
    umido = np.where(np.repeat(E, n) > 0, np.exp(-d / .03), 1.0); dir_ = np.abs(y - .1) / (np.hypot(x, y - .1) + 1e-6)
    aperta = np.exp(-d / .55) * (np.repeat(E, n) > 0); o = mesh('pelle', np.c_[X, Z], griglia(m, n)[:, ::-1], mat, {'umido': umido, 'dir': dir_, 'vicino': aperta, 'alto': al, 'piega': np.exp(-(dk / .13) ** 2) * f * (y > 0)})
    from scipy.interpolate import LinearNDInterpolator; q = (np.arange(m) % 3 == 0)[:, None] & (np.arange(n) % 6 == 0)[None]; q = q.ravel() & (np.repeat(U, n) >= 1); zf = LinearNDInterpolator(X[q], Z[q], fill_value=0)
    return dict(orlo=orlo, N=N, C=C, alto=alto, z=zf, n=n)


def mat_pelle():
    k = Nodi('pelle', sss=1.0, sss_radius=(1, .36, .19), sss_scale=.22); p = k.pos(); q = k.warp(p, 2.3, .10); dr, um, vi, al, pi = (k.attr(a) for a in ('dir', 'umido', 'vicino', 'alto', 'piega'))
    ro = lambda sx, sy: k.scala(q, (sx, sy, .4)); bordo = lambda v, s, w: k.rng(k.voro(v, s, 'DISTANCE_TO_EDGE'), 0, w, 0, 1, True)
    def trama(s, w): return k.n('Mix', {0: dr, 2: bordo(ro(1.35, .75), s, w), 3: bordo(ro(.75, 1.35), s, w)}).outputs[0]      # losanghe allungate lungo le palpebre
    g1, g2 = trama(8.5, .16), trama(21, .22); po = k.rng(k.voro(q, 6.4), .02, .12, 0, 1, True); po2 = k.rng(k.voro(k.vadd(q, (5, 3, 0)), 13), .02, .12, 0, 1, True); fin = k.noise(p, 55, 3, .6)
    soft = k.noise(p, 3.1, 3); h = k.add(k.mul(g1, .55), k.mul(g2, .28), k.mul(po, .75), k.mul(po2, .30), k.mul(fin, .22)); asciutto = k.math('SUBTRACT', 1, um)
    # colore: chiazze di sangue, melanina, vene azzurrine, bordo rosato
    m1, m2, m3 = k.noise(p, .55, 4), k.noise(p, 2.6, 5, .65), k.noise(p, 13, 4, .7)
    c = k.mix(k.rng(m1, .36, .66), '#c08560', '#d19a75'); c = k.mix(k.rng(m2, .46, .72, 0, .42), c, '#c0705a'); c = k.mix(k.rng(m3, .52, .80, 0, .40), c, '#9b603f'); c = k.mix(k.rng(m3, .20, .44, .30, 0), c, '#e2b594')
    c = k.mix(k.mul(vi, .55), c, '#bd6555'); c = k.mix(k.mul(k.mul(vi, k.math('SUBTRACT', 1, al)), k.rng(soft, .4, .7, 0, .4)), c, '#94607a')      # sotto l'occhio, un po' violaceo
    ve = k.n('TexNoise', {'Vector': k.warp(p, 1.1, .5), 'Scale': .9, 'Detail': 1.5}).outputs['Factor']; c = k.mix(k.mul(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', ve, .5)), .022, .0, 0, .20, True), k.rng(vi, .0, .3, .35, 1)), c, '#7d7f8c')
    c = k.mix(k.mul(pi, .38), c, '#a5553f'); len_ = k.voro(k.warp(p, 5, .08), 1.7, rnd=1); c = k.mix(k.rng(len_, .05, .085, .55, 0), c, '#8b4f2e')      # efelidi
    c = k.mix(k.mul(k.math('SUBTRACT', 1, po), .40), c, '#8a4c35'); c = k.mix(k.mul(k.math('SUBTRACT', 1, g1), .16), c, '#9c5f42'); c = k.mix(um, c, k.mix(k.noise(p, 9, 4), '#cf7f70', '#e2a294'))
    ruv = k.add(k.rng(k.noise(p, 1.3, 3), .3, .7, .36, .47), k.mul(fin, .10)); ruv = k.n('Mix', {0: um, 2: ruv, 3: .13}).outputs[0]
    k.bsdf(Base_Color=c, Roughness=ruv, Specular_IOR_Level=.5, Normal=k.bump(k.mul(h, asciutto), .55, .026)); return k.m


# ================================================================ bulbo: sclera con capillari, cornea, iride
def vene(seme=9, px=3000, R=3.7):
    """Capillari della congiuntiva: rami tortuosi che partono dai canti e si assottigliano verso l'iride."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(seme); strati = []
    for prof, (nn, w0, sf, inten) in enumerate(((26, 9, 7, .55), (60, 5.0, 2.0, .75), (130, 2.6, .8, .85))):
        im = Image.new('L', (px, px), 0); d = ImageDraw.Draw(im)
        def ramo(x, y, a, w, liv):
            n = int(r.uniform(50, 130) / (1 + .5 * liv)); q = [(x, y)]; cur = 0; ww = w
            for i in range(n):
                cur = .86 * cur + r.normal(0, .10); a2 = math.atan2(-y, -x); a += cur * .5 + .035 * math.sin(a2 - a); st = R * .011; x2, y2 = x + st * math.cos(a), y + st * math.sin(a)
                if math.hypot(x2, y2) < 1.50 + .1 * r.random(): break
                d.line([((x / R + 1) * px / 2, (1 - y / R) * px / 2), ((x2 / R + 1) * px / 2, (1 - y2 / R) * px / 2)], fill=int(255 * min(1, .35 + ww / w0)), width=max(1, round(ww))); x, y = x2, y2; ww = max(1, w * (1 - i / n * .75))
                if r.random() < .035 and liv < 3: ramo(x, y, a + r.choice([-1, 1]) * r.uniform(.3, .8), ww * .7, liv + 1)
        for _ in range(nn):
            lato = r.choice([0, math.pi]); a = lato + r.normal(0, .42); rr = r.uniform(3.0, 3.6); ramo(rr * math.cos(a), rr * math.sin(a), a + math.pi + r.normal(0, .5), w0 * r.uniform(.5, 1), 0)
        strati.append(gaussian_filter(np.asarray(im, np.float32) / 255, sf) * inten)
    return np.clip(np.maximum.reduce(strati), 0, 1)[::-1]


def bulbo(r):
    # --- superficie esterna: vetro della cornea che sfuma nella sclera
    rg = np.r_[0.0005, np.linspace(.03, 1.2, 40), np.linspace(1.22, 1.62, 40), np.linspace(1.65, 3.9, 70)]; th = np.arange(540) / 540 * TAU; X = (rg[:, None] * np.cos(th)).ravel(); Y = (rg[:, None] * np.sin(th)).ravel(); q = np.hypot(X, Y)
    Z = profilo_bulbo(q); W = np.c_[X, Y]; Z = Z + ss(1.5, 2.0, q) * (.010 * fbm(W, 11, 3.0, 3) + .0025 * fbm(W, 12, 14, 3))
    # plica semilunare e caruncola, sul canto interno (a sinistra)
    Z += .13 * np.exp(-((np.hypot(X + 1.72, Y + .15) - .98) / .10) ** 2) * ss(-2.3, -2.55, X) * np.exp(-((Y + .25) / .55) ** 2)
    k = Nodi('sclera', rough=.12, sss=1, sss_radius=(1, .5, .35), sss_scale=.10, coat=.6); p = k.pos(); ve = k.img(immagine('vene', vene(), True), k.vadd(k.scala(p, (1 / 7.4, 1 / 7.4, 0)), (.5, .5, 0)), ext='EXTEND')
    sx = k.n('SeparateXYZ', {0: p}); rad = k.n('VectorMath', {0: k.scala(p, (1, 1, 0))}, operation='LENGTH').outputs['Value']; bo = k.add(rad, k.mul(k.math('SUBTRACT', k.noise(p, 3.5, 4), .5), .10))
    c = k.mix(k.noise(p, 1.4, 4), '#d9d0c6', '#e9e4dc'); c = k.mix(k.rng(rad, 1.42, 1.95, .45, 0), c, '#b9c2c6'); c = k.mix(k.rng(rad, 2.0, 3.2, 0, .55), c, '#d8a595'); c = k.mix(k.mul(k.rng(k.noise(p, 5, 5, .7), .42, .75), .30), c, '#d79a8c')
    c = k.mix(k.mul(ve, .78), c, '#a82c26'); c = k.mix(k.rng(sx.outputs[0], -2.42, -2.85, 0, .85), c, k.mix(k.noise(p, 8, 4), '#c8665c', '#dc9084')); c = k.mix(k.rng(bo, 1.52, 1.36, 0, .85, True), c, '#55686f')
    k.bsdf(Base_Color=c, Normal=k.bump(k.add(k.mul(ve, .6), k.mul(k.noise(p, 26, 3), .25)), .22, .012))
    g = k.n('BsdfGlass', {'Color': '#ffffff', 'Roughness': 0.0, 'IOR': 1.376}); g = k.vetro(g.outputs[0], '#f4f7f8'); mm = k.shader(k.n('MixShader', {0: k.rng(bo, 1.27, 1.47, 0, 1, True), 1: g, 2: k.b.outputs[0]}).outputs[0]); mesh('bulbo', np.c_[X, Y, Z], griglia(len(rg), 540), mm)
    # --- caruncola
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1); o = bpy.context.object; o.name = 'caruncola'; me = o.data; V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3); V *= (1 + .10 * fbm(V, 5, 3.2, 3) + .03 * fbm(V, 6, 12, 2))[:, None]
    V = V * [.27, .20, .17] + [-2.93, -.27, zsfera(2.94) + .10]; me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    k = Nodi('caruncola', rough=.16, sss=1, sss_radius=(1, .35, .25), sss_scale=.09, coat=.6); p = k.pos(); k.bsdf(Base_Color=k.mix(k.noise(p, 11, 4), '#cc6f63', '#e6a496'), Normal=k.bump(k.noise(p, 22, 3), .35, .015)); me.materials.append(k.m)
    # --- iride con rilievo reale
    C, H = memo(iride); im = immagine('iride', np.clip(C, 0, 1)); im.colorspace_settings.name = 'sRGB'; ih = immagine('iride_h', H[::2, ::2], True); na, nr = 2049, 240; a = np.linspace(0, TAU, na); q = np.linspace(0, 1, nr) ** .9; Rg = .575 + (1.46 - .575) * q
    hs = gaussian_filter(H, (3, 2), mode=('nearest', 'wrap')); hh = hs[np.minimum((q * 1023).astype(int), 1023)][:, (np.linspace(0, 8191, na)).astype(int) % 8192]; hh[:, -1] = hh[:, 0]
    z = (-.40 + .055 * np.sin(np.pi * np.clip(q * 1.1, 0, 1)))[:, None] + .085 * hh
    V = np.stack([Rg[:, None] * np.cos(a), Rg[:, None] * np.sin(a), z], -1).reshape(-1, 3); uv = np.stack([np.broadcast_to(a / TAU, (nr, na)), np.broadcast_to(q[:, None], (nr, na))], -1).reshape(-1, 2)
    k = Nodi('iride', rough=.42, sss=.25, sss_radius=(.5, .7, 1), sss_scale=.03); u = k.uv(); c = k.img(im, u, ext='EXTEND'); k.bsdf(Base_Color=c, Specular_IOR_Level=.35, Normal=k.bump(k.img(ih, u, ext='EXTEND'), .5, .05)); mesh('iride', V, griglia(nr, na, False), k.m, uv=uv)
    # fondo nero dietro la pupilla
    k = Nodi('fondo', '#010101', rough=1); k.bsdf(Specular_IOR_Level=0); a = np.linspace(0, TAU, 64, endpoint=False); mesh('fondo', np.c_[1.45 * np.cos(a), 1.45 * np.sin(a), 0 * a - .9], np.arange(64)[None], k.m)


# ================================================================ ciglia, sopracciglio, peluria
def hermite(P0, D0, P1, D1, k): t = np.linspace(0, 1, k)[None, :, None]; return (2 * t ** 3 - 3 * t ** 2 + 1) * P0[:, None] + (t ** 3 - 2 * t ** 2 + t) * D0[:, None] + (-2 * t ** 3 + 3 * t ** 2) * P1[:, None] + (t ** 3 - t ** 2) * D1[:, None]


def ciglia(r, G):
    k = Nodi('ciglia', rough=.3); k.bsdf(Base_Color=k.mix(k.attr('t'), '#0d0806', '#24150d'), Specular_IOR_Level=.55, Coat_Weight=.25); C, N, al, n = G['orlo'], G['N'], G['alto'], G['n']
    def fila(quali, m, lun, su, disp, raggio, seme):
        r = np.random.default_rng(seme); i = np.sort(r.choice(quali, m, p=None)); P = C[i] + N[i] * r.uniform(-.055, .035, m)[:, None]; x = P[:, 0]; z = np.interp(np.hypot(*P.T), np.linspace(0, 3.9, 200), zsfera(np.linspace(0, 3.9, 200))) + .20
        f = np.clip((x + 2.55) / 5.6, 0, 1); L = lun * (.55 + .55 * np.sin(np.pi * np.clip(.12 + .80 * f, 0, 1)) ** .8 + .12 * f) * r.uniform(.72, 1.12, m)
        ang = np.arctan2(N[i, 1], N[i, 0]); ver = math.pi / 2 if su else -math.pi / 2; dv = (ang - ver + np.pi) % TAU - np.pi; apr = ver + .55 * dv - np.clip(x, -3, 3) * (.17 if su else -.17) + r.normal(0, disp, m); D = np.stack([np.cos(apr), np.sin(apr)], 1)
        # le ciglia si raccolgono a ciuffi: le punte convergono
        gr = np.round(np.cumsum(r.uniform(.6, 1.4, m)) / 3.0).astype(int); T = P + D * L[:, None]; Tm = np.stack([np.bincount(gr, T[:, j]) / np.maximum(np.bincount(gr), 1) for j in (0, 1)], 1)[gr]; T = T + (Tm - T) * r.uniform(.15, .75, m)[:, None]
        P0 = np.c_[P, z]; alza = (.95 if su else .55) * L; P1 = np.c_[T, z + alza * r.uniform(.8, 1.15, m)]; D0 = np.c_[-D * L[:, None] * (.10 if su else -.25), 1.5 * alza]; D1 = np.c_[(T - P) * (1.7 if su else 1.25), .35 * alza]
        K = hermite(P0, D0, P1, D1, 14); t = np.linspace(0, 1, 14); R = raggio * r.uniform(.8, 1.15, m)[:, None] * (np.clip(1.05 - t ** 1.7, .06, 1))[None]; peli('ciglia', K, R, k.m)
    x = C[:, 0]; s = np.where((al > .5) & (x > -2.35) & (x < 3.32))[0]; g = np.where((al < .5) & (x > -2.0) & (x < 3.25))[0]
    fila(s, 118, 1.32, True, .10, .0165, 1); fila(s, 62, .95, True, .16, .013, 2); fila(g, 74, .62, False, .15, .0105, 3); fila(g, 40, .40, False, .22, .008, 4)
    # sopracciglio
    arco = curva(B([(150, 226), (240, 176), (350, 146), (470, 128), (590, 124), (710, 142), (810, 178), (890, 226)]), 400); T = np.gradient(arco, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; m = 1500; f = r.random(m) ** .85; i = (f * 399).astype(int); lar = np.interp(f, [0, .12, .5, .8, 1], [.30, .52, .46, .28, .10]); v = np.clip(r.normal(0, .5, m), -1, 1)
    Nn = np.stack([-T[i, 1], T[i, 0]], 1); P = arco[i] + Nn * (v * lar)[:, None]; tilt = np.interp(f, [0, .15, .5, 1], [1.25, .75, .32, .05]) - .50 * v * ss(0, .3, f) + r.normal(0, .12, m); D = T[i] * np.cos(tilt)[:, None] + Nn * np.sin(tilt)[:, None]; L = r.uniform(.34, .72, m) * np.interp(f, [0, .2, .8, 1], [.8, 1, .95, .7])
    z = G['z'](P); E = P + D * L[:, None] + T[i] * (.12 * L)[:, None]; ze = G['z'](E); P0, P1 = np.c_[P, z - .01], np.c_[E, ze + r.uniform(.03, .12, m)]; K = hermite(P0, np.c_[D * L[:, None], .22 * L + .06], P1, np.c_[(D + T[i] * .35) * L[:, None] * .9, -.10 * L], 9); t = np.linspace(0, 1, 9)
    k = Nodi('sopracciglio', rough=.38); rn = k.n('HairInfo').outputs['Random']; k.bsdf(Base_Color=k.mix(rn, '#2a180e', '#5a3820')); peli('sopracciglio', K, .0125 * r.uniform(.6, 1.1, m)[:, None] * np.clip(1.05 - t ** 2, .08, 1)[None], k.m)
    # peluria quasi trasparente
    m = 5200; P = r.uniform(-5.1, 5.1, (m, 2)); q = C[::12]; a = np.arctan2(q[None, :, 1] - P[:, None, 1], q[None, :, 0] - P[:, None, 0]); giri = np.abs(((np.diff(np.c_[a, a[:, :1]], axis=1) + np.pi) % TAU - np.pi).sum(1)) > 3; P = P[~giri & (cKDTree(G['orlo']).query(P)[0] > .12)]; m = len(P)
    a = np.arctan2(P[:, 1] - .2, P[:, 0]) * .0 + np.where(P[:, 1] > 1, .25, -.5) + .9 * fbm(P, 44, .7, 2) + r.normal(0, .3, m); D = np.stack([np.cos(a), np.sin(a)], 1); L = r.uniform(.10, .34, m); z = G['z'](P); E = P + D * L[:, None]; ze = G['z'](E)
    K = hermite(np.c_[P, z - .005], np.c_[D * L[:, None] * .7, .9 * L], np.c_[E, ze + .25 * L], np.c_[D * L[:, None], -.2 * L], 6); k = Nodi('peluria', '#e8c8a4', rough=.35); k.bsdf(Alpha=.55); peli('peluria', K, .0032 * r.uniform(.6, 1.2, m)[:, None] * np.linspace(1, .2, 6)[None], k.m)


def lacrima(G):
    """Menisco lacrimale: filo d'acqua lungo la palpebra inferiore."""
    C, N, al = G['C'], G['N'], G['alto']; i = np.where(al < .35)[0]; P = C[i][4:-4]; Nn = N[i][4:-4]; n = len(P); f = np.linspace(0, 1, n); R = .042 * (ss(0, .06, f) * (1 - ss(.94, 1, f)) * .85 + .15) * (1 + .18 * fbm(f[:, None] * 9, 2, 1, 2)); P = P + Nn * .012; r = np.hypot(*P.T); z = profilo_bulbo(r) + .012
    a = np.arange(10) / 10 * TAU; V = np.stack([P[:, 0, None] + R[:, None] * np.cos(a) * Nn[:, 0, None], P[:, 1, None] + R[:, None] * np.cos(a) * Nn[:, 1, None], z[:, None] + .8 * R[:, None] * np.sin(a)], -1).reshape(-1, 3)
    k = Nodi('lacrima'); mesh('lacrima', V, griglia(n, 10), k.shader(k.vetro(k.n('BsdfGlass', {'Roughness': .0, 'IOR': 1.336}).outputs[0])))


# ================================================================ luce: una finestra vera, in alto a sinistra, che si riflette nella cornea
def finestra(centro, largo, alto, forza):
    from mathutils import Vector
    w, h = 384, 512; Y, X = np.mgrid[0:h, 0:w]; u, v = X / w, Y / h; q = np.stack([u * 3, v * 4], -1); cielo = np.stack([.72 + .25 * v, .84 + .14 * v, np.ones_like(v)], -1) * (1.0 + .25 * fbm(q, 2, 2.2, 4))[..., None]
    alb = v < .24 + .05 * fbm(np.stack([u * 5, 0 * u], -1), 3, 3, 5, .7) + .05 * np.exp(-((u - .75) / .12) ** 2) * 3; cielo[alb] = np.array([.10, .13, .08]) * (1 + .5 * fbm(q, 5, 22, 3))[alb][:, None]
    tel = np.minimum.reduce([np.abs(u - .5) * w / 9, np.abs(v - .52) * h / 9, np.minimum(u, 1 - u) * w / 14, np.minimum(v, 1 - v) * h / 14]); cielo *= gaussian_filter((tel > 1).astype(float), 1.2)[..., None]
    k = Nodi('finestra'); e = k.n('Emission', {0: k.img(immagine('finestra', cielo.clip(0, 2), True), k.uv(), 'Linear', 'EXTEND'), 1: forza}); m = k.shader(e.outputs[0]); m.cycles.emission_sampling = 'FRONT_BACK'
    o = mesh('finestra', np.array([[-largo, -alto, 0], [largo, -alto, 0], [largo, alto, 0], [-largo, alto, 0]]) / 2, np.array([[0, 1, 2, 3]]), m, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); o.location = centro; o.rotation_euler = Vector(centro).to_track_quat('Z', 'Y').to_euler(); o.visible_camera = False


def build():
    s = zl.reset(22); s.cycles.transparent_max_bounces = 24; s.cycles.adaptive_threshold = .02; s.cycles_curves.shape = 'THICK'; r = np.random.default_rng(22)
    zl.world_color('#8d96a3', .42)
    bulbo(r); G = pelle(mat_pelle()); lacrima(G); ciglia(r, G)
    finestra((-6.6, 8.0, 7.6), 7.5, 9.5, 17); zl.area((9, 2, 9), size=8, power=420, color=(1, .86, .74)); zl.area((-1, -11, 7), size=7, power=170, color=(1, .84, .74))
    zl.camera()


if __name__ == '__main__': zl.main(22, build, details=[(500, 500, 240)])
