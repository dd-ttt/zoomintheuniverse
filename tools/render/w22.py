"""22 — Occhio: macrofotografia di un occhio umano (iride a fibre vere, cornea che rifrange, pelle con pori e linee, ciglia, bordo lacrimale).
Mappe grandi (iride, pelle, vene) calcolate in numpy una volta sola e salvate in ZL_OUT."""
import bpy, math, os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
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
    def mix_f(s, f, a, b): return s.n('Mix', {0: f, 2: a, 3: b}).outputs[0]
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


def immagine_file(nome, f, *a, colore=False):
    """Mappa grande su disco: PNG 16 bit in grigio (dati) o 8 bit sRGB (colore). f(*a) → array, o lista di array; riga 0 = alto.
    Cycles legge il file da solo, senza tenerne una copia in virgola mobile. Ritorna (immagini, [(min, max)…])."""
    import hashlib, inspect; k = hashlib.md5((inspect.getsource(f) + repr(a)).encode()).hexdigest()[:8]; base = os.path.join(zl.OUT, f'.w22_{nome}_{k}'); lim = base + '.npy'
    if not os.path.exists(lim):
        ar = f(*a); ar = list(ar) if isinstance(ar, (tuple, list)) else [ar]; L = []
        for i, x in enumerate(ar):
            if x.ndim == 3: g = np.random.default_rng(i); q, L0 = np.concatenate([(np.clip(b, 0, 1) * 255 + g.random(b.shape, np.float32) * .98).astype(np.uint8) for b in np.array_split(x, 16)]), (0, 1)
            else: L0 = (float(x.min()), float(x.max())); q = ((x - L0[0]) / max(L0[1] - L0[0], 1e-6) * 65535).astype(np.uint16)
            Image.fromarray(q).save(base + f'_{i}.png', compress_level=2); L.append(L0)
        np.save(lim, np.array(L))
    L = np.load(lim); im = []
    for i in range(len(L)):
        m = bpy.data.images.load(base + f'_{i}.png'); im.append(m); m.colorspace_settings.name = 'sRGB' if m.depth in (24, 32) else 'Non-Color'
    return im, L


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
def iride(seme=22, A=8192, M=1280):
    """Ritorna (colore sRGB M×A×3, altezza M×A). ρ=0 bordo pupilla, ρ=1 limbo. Dal fondo alla superficie: strato profondo sfocato, ragnatele semitrasparenti
    (creste di un rumore pettinato: si biforcano e si fondono da sole), cordoni di spessore molto vario che escono a festoni dal collaretto, filamenti."""
    r = np.random.default_rng(seme); R = r.uniform; rho = (np.arange(M, dtype=np.float32) + .5) / M; rc = rho[:, None]; righe = np.arange(M)[:, None]; raggio = 57.5 + 88.5 * rho; th = ((np.arange(A) + .5) / A * TAU).astype(np.float32)
    cs = np.stack([np.cos(th), np.sin(th)], 1); Q = np.stack([(.65 + rc) * cs[None, :, 0], (.65 + rc) * cs[None, :, 1]], -1).astype(np.float32); neb, neb2 = fbm(Q, 72, 2.6, 4), fbm(Q, 73, 7, 4); del Q
    dt = lambda a: (th[None] - a + np.pi) % TAU - np.pi
    coll = .27 + .030 * fbm(cs, 11, 2.2, 3, .6) + .016 * fbm(cs, 12, 13, 3, .6); dc = rc - coll[None]; fuori = ss(-.03, .16, dc)
    def liscio(sy, sx, k, ny=160, nx=A):
        """Rumore liscio M×A (σ in righe di 1280 e in colonne di 8192), calcolato in piccolo lungo ρ."""
        a = np.random.default_rng(k).normal(size=(ny, nx)).astype(np.float32); a = gaussian_filter(a, (sy * ny / 1280, sx * nx / 8192), mode=('nearest', 'wrap'), truncate=3); a /= a.std(); y = np.clip((np.arange(M) + .5) * ny / M - .5, 0, ny - 1.001); i = y.astype(int); f = (y - i)[:, None].astype(np.float32); a = a[i] * (1 - f) + a[i + 1] * f
        return a if nx == A else np.repeat(a, A // nx, 1)
    sfuma = lambda a, y, x: gaussian_filter(a, (y, x), mode=('nearest', 'wrap'), truncate=3)
    # --- corrente: le fibre vicine ondeggiano insieme e si aprono attorno alle cripte
    corr = (.0065 * liscio(150, 95, 1) + .0027 * liscio(62, 34, 2)) * (.25 + .75 * fuori)
    nc = 74; ct = np.sort(R(0, TAU, nc) * .5 + np.arange(nc) / nc * TAU * .5 + .5 * np.repeat(R(0, 1.2, nc // 2), 2)) % TAU; dentro = r.random(nc) < .66; cr = np.where(dentro, np.interp(ct, th, coll) + R(.04, .15, nc), R(.55, .90, nc)); ca = np.where(dentro, np.exp(r.normal(math.log(.026), .55, nc)).clip(.007, .062), R(.004, .012, nc)); cb = np.where(dentro, R(.045, .10, nc) + ca * 1.5, R(.03, .08, nc)); inc = r.normal(0, .010, nc)
    for a, q, w, h, s in zip(ct, cr, ca, cb, inc): d = dt(a) - s * (rc - q) / h; corr += -np.sign(d) * .80 * w * np.clip(1 - ((rc - q) / (h * 1.15)) ** 2, 0, 1) * np.exp(-np.abs(d) / (1.8 * w)) * ss(0, .35 * w, np.abs(d))
    def storce(a, f=1.0):          # legge la trama nella posizione prima della corrente
        x = np.arange(A) + .5; return np.stack([np.interp(x + f * corr[i] / TAU * A, x, a[i], period=A) for i in range(M)]).astype(np.float32)
    def ragna(sx, sy, w, k, soglia=0.0, f=1.0): a = np.exp(-(liscio(sy, sx, k) / w) ** 2) * ss(-1.1 + soglia, .9 + soglia, liscio(sy * 1.3, sx * 3.2, k + 500)); return storce(a, f)
    crip = np.zeros((M, A), np.float32)
    for a, q, w, h, s in zip(ct, cr, ca, cb, inc): d = dt(a) - s * (rc - q) / h; crip = np.maximum(crip, np.exp(-(np.abs(d) / (w * .85)) ** 2.4 - (np.abs(rc - q) / (h * .80)) ** 2.4) * R(.55, 1))
    fibr = storce(liscio(70, 1.7, 90, 256)) * .6 + storce(liscio(110, 4.2, 91)) * .55; fibr = np.clip(.5 + .42 * fibr, -.1, 1.25).astype(np.float32)      # la fibra larga è un fascio di fibrille
    # --- fondo: strato profondo scuro, sfocato
    T = .115 + .030 * neb + .055 * sfuma(storce(liscio(300, 9, 3), .4), 2, 5) + .035 * liscio(120, 40, 4) + .05 * np.exp(-(dc / .07) ** 2); T = np.clip(T, .03, .5).astype(np.float32); H = np.zeros((M, A), np.float32)
    def posa(l, tono, op, omb, sy=8, sx=9, dx=5):          # uno strato semitrasparente con la sua ombra morbida su quello sotto
        nonlocal T; T *= 1 - omb * np.roll(sfuma(l, sy, sx), dx, 1); T += (tono - T) * (l * op)
    posa(sfuma(ragna(17, 210, .42, 11, 0, .5), 3, 4), .27, .60, .20, 12, 14); posa(ragna(5.5, 240, .55, 12, .1, .5), .22, .55, .15); posa(ragna(2.6, 200, .8, 13, .3, .6), .30, .35, .05)
    T *= 1 - .60 * crip; vela = 1 - .88 * crip          # in fondo alle cripte resta lo strato profondo, con le sue fibre fini
    posa(sfuma(ragna(12, 130, .30, 14) * vela, 1.5, 2) * (.55 + .45 * fibr), .38 + .05 * neb2, .58, .28, 10, 12); posa(ragna(6.0, 120, .32, 15, .1) * (.25 + .75 * vela) * (.7 + .3 * fibr), .44 + .07 * neb2, .55, .22, 6, 7); posa(ragna(2.4, 100, .30, 18, .1) * (.35 + .65 * vela), .46 + .06 * neb2, .42, .10, 3, 3); H += .30 * sfuma(ragna(12, 130, .30, 14) * vela, 5, 5)
    # --- cordoni e filamenti, uno per uno: spessori molto diversi, bordi di cotone, tono che cambia lungo la fibra
    onda = np.stack([gaussian_filter1d(r.normal(size=(1500, M + 900)).astype(np.float32), s, axis=1)[:, 450:-450] * math.sqrt(s) * 1.9 for s in (24, 60, 170)]); k = 0
    def fibra(t0, r0, r1, larg, tono, amp, alt, op=1.0, f=1.0, ombra=.22, sf=.14, sfoc=0.0, radice=1.0):
        nonlocal k
        i = k % 1500; k += 1; t = t0 + (amp * (.06 * onda[0, i] + .22 * onda[1, (i * 7) % 1500] + onda[2, (i * 11) % 1500]) * .0075 * 80 / raggio); c0 = np.minimum((t % TAU) / TAU * A, A - 1).astype(int); t = t - f * corr[righe[:, 0], c0]
        ta = ss(r0, r0 + sf * .5, rho) * (1 - ss(r1 - sf * 2, r1, rho)); L = larg * (.45 + .55 * ta) * (1 + radice * np.exp(-((rho - r0) / .05) ** 2)) * np.clip(1 + .30 * onda[1, (i * 3) % 1500] + .25 * onda[2, (i * 5) % 1500], .35, 2); px = np.maximum(L / raggio / TAU * A, .75); vit = np.clip(.85 + .30 * onda[1, (i * 5) % 1500] + .30 * onda[2, (i * 13) % 1500], .15, 1.25)
        W = int(px.max() * 3.0) + 2; off = np.arange(-W, W + 1)[None]; c = t / TAU * A; i0 = np.floor(c).astype(int)[:, None]; u = (i0 + off + .5 - c[:, None]) / px[:, None]; col = (i0 + off) % A; q = u * u
        a = (.78 * np.exp(-q * (1.7 - sfoc)) + .22 * np.exp(-q * .42)) * (op * ta * vit)[:, None]; om = np.exp(-((u - .7) ** 2) / 3.4) * (ombra * ta)[:, None]; v = T[righe, col] * (1 - om); T[righe, col] = v + (tono * (.80 + .16 * vit[:, None] + .10 * fibr[righe, col]) * (1 - .10 * np.clip(u, -1, 1)) - v) * a
        if alt > 0: h = H[righe, col]; H[righe, col] = h + np.maximum(alt - h, 0) * a
    spess = lambda m, s: float(np.clip(np.exp(r.normal(math.log(m), s)), .09, 2.6))
    fascio = lambda n, sp: np.repeat(R(0, TAU, n // 5 + 1), 5)[:n] + r.normal(0, sp, n)
    def tratto(P, larg, tono, alt, op, ombra=.2):
        """Pennellata morbida lungo una curva qualsiasi (θ, ρ): gli archi del collaretto."""
        P = np.asarray(P, float); m = np.linspace(0, 1, len(P)); q = np.linspace(0, 1, 160); a, b = np.interp(q, m, P[:, 0]), np.interp(q, m, P[:, 1]); a, b = gaussian_filter1d(a, 9, mode='nearest'), gaussian_filter1d(b, 9, mode='nearest'); a0 = a.mean(); g = 57.5 + 88.5 * b.mean(); mar = larg * 5; x0, x1 = int(((a.min() - a0) * g - mar) / g / TAU * A), int(((a.max() - a0) * g + mar) / g / TAU * A); y0, y1 = max(int((b.min() - mar / 88.5) * M), 0), min(int((b.max() + mar / 88.5) * M), M)
        ox = np.arange(x0, x1); oy = np.arange(y0, y1); D, i = cKDTree(np.c_[(a - a0) * g, b * 88.5]).query(np.stack(np.meshgrid(ox / A * TAU * g, (oy + .5) / M * 88.5), -1).reshape(-1, 2)); s = q[i]; w = larg * (.55 + .9 * gaussian_filter1d(r.random(160), 14)[i]) * (.35 + .65 * np.sin(np.pi * np.clip(s, .02, .98)) ** .6); u2 = ((D / w) ** 2).reshape(len(oy), -1); vit = (np.sin(np.pi * s) ** .5 * np.clip(gaussian_filter1d(r.normal(size=160), 12)[i] * 2.2 + .8, .15, 1.2)).reshape(u2.shape).astype(np.float32)
        al = ((.75 * np.exp(-1.5 * u2) + .25 * np.exp(-.4 * u2)) * op).astype(np.float32) * vit; ix = np.ix_(oy, (ox + int(a0 / TAU * A)) % A); v = T[ix] * (1 - ombra * np.exp(-u2 / 5).astype(np.float32) * vit); T[ix] = v + (tono - v) * al; h = H[ix]; H[ix] = h + np.maximum(alt - h, 0) * al
    cz = lambda a: float(np.interp(a % TAU, th, coll))
    for a in fascio(520, .05): q = R(.25, .6); fibra(a, q, R(.8, 1.25), spess(.55, .5), R(.30, .46), 1.0, .3, R(.35, .65), 1, .20, .16, .5)      # mezzo fondo, morbide
    # zona pupillare: fibre fini e dritte, fitte, che si perdono nel collaretto a quote diverse
    for a in R(0, TAU, 900): fibra(a, -.10, cz(a) + r.normal(-.02, .05), spess(.30, .45), R(.26, .50), .30, R(.2, .35), R(.35, .75), .5, .16, .10, .3, 0)
    for a in fascio(420, .02): fibra(a, -.10, cz(a) + r.normal(.0, .035), spess(.40, .50), R(.42, .72), .35, R(.3, .5), R(.4, .8), .5, .22, .09, 0, 0)
    # collaretto: nessuna linea disegnata. Tessuto rialzato fatto di archi corti e spessi, a quote diverse, quasi trasparenti, i cui capi diventano fibre
    posa(ragna(5, 28, .40, 19, .0) * np.exp(-(dc / .050) ** 2), .50, .42, .18, 5, 6); H += .34 * np.exp(-(dc / .045) ** 2) * np.clip(.7 + .5 * neb2, .15, 1.2); T *= 1 + .16 * np.exp(-(dc / .035) ** 2) * np.clip(neb2 + .3, 0, 1.2)
    pal = np.sort(R(0, TAU, 170))
    for strato in range(4):
        for j in range(len(pal)):
            if r.random() < .30: continue
            a, b = pal[j], pal[(j + 1 + (r.random() < .35)) % len(pal)]; b = a + ((b - a) % TAU)
            if b - a > .22: continue
            a, b = a + r.normal(0, .006), b + r.normal(0, .006); c1 = (cz(a) + cz(b)) / 2 + r.normal(0, .028) - .01; h1, h2 = R(.015, .085, 2); m = (a + b) / 2 + R(-.25, .25) * (b - a); tratto([(a, c1 + h1), (a + .06 * (b - a), c1 + h1 * .45), (m - .22 * (b - a), c1 + .008), (m, c1 - R(0, .012)), (m + .22 * (b - a), c1 + .008), (b - .06 * (b - a), c1 + h2 * .45), (b, c1 + h2)], max(spess(.80, .45), .42), R(.36, .68), R(.25, .5), R(.12, .54), .18)
    # zona ciliare: trabecole che nascono dai piedi degli archi, larghe alla base, e si dividono verso la periferia
    for a in np.r_[pal + r.normal(0, .006, len(pal)), fascio(170, .03)]:
        c0 = cz(a) + r.normal(.035, .030); w = spess(.62, .55); e = R(.50, 1.25); t = R(.42, .76); fibra(a, c0, e, w, t, 1.2, R(.5, .9), R(.55, .95), 1, .30, .15, 0, .9)
        for _ in range(r.integers(0, 4)): q = c0 + R(.03, .40); fibra(a + r.normal(0, .010), q, min(1.2, q + R(.15, .6)), w * R(.25, .75), t * R(.8, 1.1), 1.3, R(.4, .7), R(.45, .9), 1, .22, .16)
    for a in fascio(900, .05): q = R(.26, .85); fibra(a, q, q + R(.10, .45), spess(.24, .55), R(.42, .80), 1.5, .45, R(.35, .85), 1, .14, .16)      # filamenti
    posa(ragna(3.4, 90, .22, 16, .5) * (.4 + .6 * vela) * fuori, .62, .34, .0); posa(ragna(8, 80, .16, 17, .7) * (.3 + .7 * vela) * fuori, .72, .42, .10, 5, 6)
    for a in R(0, TAU, 60): q = R(.30, .75); fibra(a, q, q + R(.12, .40), spess(.45, .5), R(.70, .90), 1.6, .6, R(.5, .9), .8, .26, .16)      # poche, quasi bianche, in primo piano
    T *= 1 - .30 * crip
    # --- grana del tessuto, solchi di contrazione, foschia del limbo
    bianco = lambda y, x, s: (lambda g: g / g.std())(sfuma(np.random.default_rng(s).normal(size=(M, A)).astype(np.float32), y, x)); grana = .55 * bianco(1.2, 1.1, 81) + .70 * bianco(6, 2.2, 82)
    for q, s in ((.60, 5), (.74, 6), (.86, 7)): g = (np.exp(-((dc - q + .27 - .035 * fbm(cs, s, 2.4, 3)[None]) / .020) ** 2) * np.clip(.15 + .9 * fbm(cs, s + 9, 2.2, 2), 0, 1)[None]).astype(np.float32); H -= .12 * g; T *= 1 - .16 * g
    T = .72 * sfuma(T, .8, .7) + .16 * sfuma(T, 5, 4) + .12 * sfuma(T, 26, 22); lon = ss(.72, 1.0, rc + .03 * fbm(cs, 33, 9, 3)[None]).astype(np.float32); T = T * (1 - .75 * lon) + sfuma(T, 7, 6) * .75 * lon
    T = np.clip(1.10 * T * (1 + .055 * grana + .20 * (fibr - .5) + .14 * neb + .10 * neb2), .01, 1.2); H = .55 * sfuma(H, 3.4, 3.0) + .45 * sfuma(H, 13, 12) + .006 * sfuma(grana, 4, 3)
    # --- colore: blu ardesia in fondo, grigio‑azzurro in superficie; melanina bruna fra pupilla e collaretto, a chiazze
    pt = np.array([0, .12, .27, .45, .68, 1.0]); tav = lambda cc: np.stack([np.interp(T, pt, np.array([esa(c) for c in cc])[:, i]) for i in range(3)], -1).astype(np.float32)
    C = tav(('#0e1a27', '#1e3950', '#416a8c', '#719bb9', '#a3c0d0', '#d8e3e6')); f = np.clip(.30 + .55 * neb2, 0, 1)[..., None]; C += (tav(('#111d24', '#26424f', '#4f7685', '#84a6b0', '#b3c6ca', '#dee2dd')) - C) * f
    amb = np.exp(-((dc + .07) / .10) ** 2) * np.clip(.74 + .55 * neb + .30 * neb2, 0, 1) + .42 * np.exp(-((dc - .06) / .09) ** 2) * np.clip(.1 + 1.0 * neb2 + .5 * neb, 0, 1); amb = np.clip(amb * (.80 + .25 * np.clip(1.6 * T, 0, 1)), 0, 1)[..., None]; C += (tav(('#170d07', '#3d2715', '#7a5636', '#ab875e', '#cfb592', '#ebdfc8')) - C) * .78 * amb
    for _ in range(6):          # nei minuscoli
        a, q, s = R(0, TAU), R(.45, .90), R(.006, .015); d = np.hypot(dt(a) * (.65 + q), rc - q) + .007 * neb2 + .003 * grana; g = (.32 * (1 - ss(0, s * 1.5, d)))[..., None]; C += (esa('#6d4a2a') * (.35 + T[..., None]) - C) * g
    C += (esa('#16242f') * (.75 + .9 * T[..., None]) - C) * (.84 * ss(.77, 1.0, rc + .035 * fbm(cs, 33, 9, 3)[None]))[..., None]; C += (esa('#5d7482') - C) * (.16 * lon)[..., None]
    o = (1 - ss(.010, .030, rc + .0045 * np.abs(np.sin(th * 48 + 9 * fbm(cs, 41, 7, 2)))[None] + .005 * fbm(cs, 42, 40, 2)[None]))[..., None]; C += (esa('#1c0f08') * (.5 + 1.2 * T[..., None]) - C) * o; H = H * (1 - o[..., 0]) + .35 * o[..., 0]
    return np.clip(C, 0, 1).astype(np.float32) ** (1 / 2.2), H.astype(np.float32)


# ================================================================ forma dell'occhio (unità Blender, centro pupilla = origine)
def B(L): p = np.asarray(L, float); return np.stack([(p[:, 0] - 500) / 100, (500 - p[:, 1]) / 100], 1)


SOPRA = B([(166, 531), (170, 520), (189, 508), (222, 491), (270, 462), (340, 424), (420, 401), (500, 393), (580, 398), (660, 416), (735, 444), (795, 473), (840, 497)])      # bordo palpebra superiore (contatto col bulbo)
SOTTO = B([(166, 531), (173, 542), (198, 550), (240, 558), (310, 583), (400, 615), (490, 630), (580, 632), (660, 618), (735, 588), (795, 543), (840, 497)])
PIEGA = B([(196, 452), (240, 408), (310, 358), (400, 322), (500, 308), (600, 311), (690, 332), (770, 370), (840, 422), (900, 474)])      # solco palpebrale
RS, RC, RL = 4.6, 1.84, 1.42       # raggi: sclera, cornea, limbo


def zsfera(r): return np.sqrt(np.maximum(RS * RS - r * r, .3)) - RS


def profilo_bulbo(r):
    """Altezza della superficie bagnata dell'occhio: cornea + sclera con raccordo morbido."""
    g = np.linspace(-6, 6, 2401); a = np.abs(g); z0 = zsfera(RL); c = np.sqrt(np.maximum(RC ** 2 - a ** 2, 0)) - math.sqrt(RC ** 2 - RL ** 2) + z0
    return np.interp(r, g, gaussian_filter1d(np.where(a < RL, c, zsfera(a)), 13))


class Linea:
    """Distanza con segno da una linea aperta (positiva verso l'alto) e posizione 0..1 lungo la linea."""
    def __init__(s, P, n=900): s.P = curva(P, n); s.k = cKDTree(s.P); t = np.gradient(s.P, axis=0); s.N = np.stack([-t[:, 1], t[:, 0]], 1); s.N /= np.linalg.norm(s.N, axis=1)[:, None]; s.n = n
    def __call__(s, p): d, i = s.k.query(p, workers=2); return np.where(((p - s.P[i]) * s.N[i]).sum(1) >= 0, d, -d), i / (s.n - 1)


def viso(n=161):
    """Forma vera del viso attorno all'occhio sinistro: rete anatomica MakeHuman (CC0) suddivisa e campionata dall'alto. Griglia n×n su ±7,8 unità."""
    from mathutils import Vector; from mathutils.bvhtree import BVHTree
    V, F, g = [], [], ''
    for l in open(os.path.join(zl.TEX, 'human', 'base.obj')):
        if l[:2] == 'v ': V.append([float(a) for a in l.split()[1:4]])
        elif l[:2] == 'g ': g = l.split()[1]
        elif l[:2] == 'f ' and g == 'body': F.append([int(a.split('/')[0]) - 1 for a in l.split()[1:]])
    V = np.array(V); c = np.array([.30775, 7.28415, 1.24535]); F = [f for f in F if np.abs(V[f] - c).max() < .75]; us = sorted({i for f in F for i in f}); k = {a: i for i, a in enumerate(us)}
    W = (V[us] - c) * 24.2 + [.26, .15, 0]; me = bpy.data.meshes.new('viso'); me.from_pydata(W.tolist(), [], [[k[i] for i in f] for f in F]); o = bpy.data.objects.new('viso', me); bpy.context.collection.objects.link(o); m = o.modifiers.new('s', 'SUBSURF'); m.levels = 3
    dg = bpy.context.evaluated_depsgraph_get(); b = BVHTree.FromObject(o, dg); q = np.linspace(-7.8, 7.8, n); Z = np.full((n, n), np.nan)
    for i, y in enumerate(q):
        for j, x in enumerate(q): h = b.ray_cast(Vector((x, y, 60)), Vector((0, 0, -1)))[0]; Z[i, j] = h.z if h else np.nan
    bpy.data.objects.remove(o); return [Z.astype(np.float32)]


# aumentare `versione` se si modificano le curve SOPRA/SOTTO/PIEGA, viso() o gli aiuti: la forma è salvata in ZL_OUT
def forma(seme=22, versione=4):
    """Superficie della pelle: palpebre appoggiate sul bulbo + viso anatomico. Ritorna le reti già pronte per Blender."""
    NU = 900; su, gi = curva(SOPRA, NU), curva(SOTTO, NU - 40); C = np.vstack([su, gi[::-1][1:-1]]); n = len(C)         # anello orario del bordo
    for _ in range(3): C = gaussian_filter1d(C, 1.5, axis=0, mode='wrap')
    gir = np.arange(n) / n * TAU; cc = np.stack([np.cos(gir), np.sin(gir)], 1); C = C + .010 * np.stack([fbm(cc, 61, 14, 3), fbm(cc, 62, 14, 3)], 1)      # il bordo non è mai perfetto
    t = np.gradient(np.vstack([C[-3:], C, C[:3]]), axis=0)[3:-3]; N = np.stack([-t[:, 1], t[:, 0]], 1); N = gaussian_filter1d(N / np.linalg.norm(N, axis=1)[:, None], 7, axis=0, mode='wrap'); N /= np.linalg.norm(N, axis=1)[:, None]
    pol = np.unwrap(np.arctan2(C[:, 1], C[:, 0])); nor = np.unwrap(np.arctan2(N[:, 1], N[:, 0])); nor += TAU * round((pol - nor).mean() / TAU); a = gaussian_filter1d(.5 * (pol + nor) - np.linspace(0, -TAU, n), 12, mode='wrap') + np.linspace(0, -TAU, n)
    Bo = 7.6 * np.stack([np.cos(a), np.sin(a)], 1)
    alto = np.r_[np.ones(NU), np.zeros(n - NU)]; alto = gaussian_filter1d(alto, 18, mode='wrap')      # 1 palpebra superiore, 0 inferiore
    larg = (.070 * alto + .165 * (1 - alto)) * np.clip(.35 + .65 * np.minimum(ss(-3.2, -2.2, C[:, 0]), 1 - ss(2.0, 3.35, C[:, 0])), 0, 1) * (1 + .10 * fbm(cc, 63, 9, 3))      # larghezza del bordo umido
    # righe: retro nascosto, bordo (0..1), poi pelle
    e = np.linspace(0, 1, 250) ** 2.3; U = np.r_[np.linspace(-.5, 1, 22), np.ones(len(e) - 1)]; E = np.r_[np.zeros(22), e[1:]]
    P = C[None] + (N * larg[:, None])[None] * U[:, None, None]; P = P + (Bo - (C + N * larg[:, None]))[None] * E[:, None, None]; m = len(U); X = P.reshape(-1, 2); u = np.repeat(U, n); al = np.tile(alto, m); fuo = np.repeat(E, n) > 0
    orlo = C + N * larg[:, None]; k = cKDTree(np.vstack([orlo, orlo[:1]])); d = k.query(X, workers=2)[0] * fuo          # distanza dal bordo esterno
    x, y = X.T; r = np.hypot(x, y); S = np.where(r < 3.9, zsfera(np.minimum(r, 3.9)), zsfera(3.9) - (r - 3.9) * .9)
    # --- palpebra appoggiata sul bulbo
    sp = (.21 + .06 * al) * np.sqrt(np.clip(1 - (1 - np.clip(u, 0, 1)) ** 2.2, 0, 1)) - .10 * ss(0, -.5, u); bordo = -.020 * np.exp(-d / .05) * fuo - .020 * ~fuo * ss(.5, 1, u)
    canto = np.minimum(ss(-3.3, -2.4, x), 1 - ss(2.8, 3.4, x)); sp = sp * (.55 + .45 * canto)
    L = S + sp + bordo + (1 - al) * .085 * np.exp(-((d - .36) / .27) ** 2) * canto * (1 + .25 * fbm(X, 64, 1.4, 2))
    # --- viso: rete anatomica vera, ripulita dalle palpebre (che modelliamo noi)
    Zv = memo(viso)[0]; q = np.linspace(-7.8, 7.8, len(Zv)); QX, QY = np.meshgrid(q, q); buco = (np.hypot(QX / 3.6, (QY - .05) / 1.55) < 1) | ~np.isfinite(Zv); w = (~buco).astype(float); A = np.where(buco, 0, Zv); g1 = gaussian_filter(A, 6) / np.maximum(gaussian_filter(w, 6), 1e-3); Zv = gaussian_filter(np.where(buco, g1 - .35, Zv), 3.2)
    F = map_coordinates(Zv, [(y + 7.8) / 15.6 * (len(q) - 1), (x + 7.8) / 15.6 * (len(q) - 1)], order=1, mode='nearest') - 3.86 - .85 * np.exp(-((x + 3.3) / 1.2) ** 2 - ((y + .2) / .9) ** 2)
    pi = Linea(PIEGA); dk, tk = pi(X); f = ss(.0, .16, tk) * (1 - ss(.86, 1.0, tk)); sopra = np.clip(dk, 0, 9)
    piega = np.where(dk > 0, .01 + (.20 + .10 * np.sin(np.pi * np.clip(tk, 0, 1))) * (1 - np.exp(-sopra / .16)) + .10 * (1 - np.exp(-sopra / .6)), -.065 * np.exp(dk / .10)) * f * (y > 0)
    Z = smax(L + piega, F, .55)
    # --- solchi: pieghe secondarie, sotto l'occhio, zampe di gallina leggere
    solchi = [([(300, 338), (400, 300), (510, 285), (620, 290), (720, 318), (800, 358)], .010, .08), ([(330, 392), (420, 366), (510, 357), (600, 361), (690, 380)], .010, .025), ([(262, 430), (330, 386), (410, 352), (500, 339), (590, 341), (690, 362), (760, 392)], .012, .022),
              ([(196, 566), (250, 606), (330, 650), (430, 684), (540, 696), (650, 688)], .034, .07), ([(214, 596), (290, 660), (390, 712), (500, 738), (610, 738)], .032, .10), ([(330, 622), (430, 652), (530, 664), (640, 655), (720, 628)], .014, .028), ([(420, 640), (520, 676), (640, 674), (740, 636), (800, 590)], .012, .022),
              ([(858, 502), (900, 520), (950, 548)], .040, .035), ([(862, 484), (910, 482), (965, 490)], .030, .03), ([(850, 520), (890, 552), (930, 594)], .032, .032), ([(866, 470), (910, 452), (958, 440)], .022, .028), ([(160, 536), (128, 548), (90, 566)], .02, .035), ([(560, 716), (660, 708), (760, 668)], .012, .03)]
    r0 = np.random.default_rng(5)
    for _ in range(34):          # rughette casuali della palpebra inferiore e superiore
        a0 = r0.uniform(300, 720); b0 = r0.choice([r0.uniform(645, 800), r0.uniform(322, 380)]); l = r0.uniform(40, 130); s = (a0 - 510) / 330 * (.55 if b0 > 500 else -.45); solchi.append(([(a0 + q * l, b0 - q * l * s + r0.normal(0, 4) - (abs(q) ** 2) * l * .18 * (1 if b0 > 500 else -1)) for q in (-1, -.5, 0, .5, 1)], r0.uniform(.004, .011), r0.uniform(.012, .024)))
    for q, h, w in solchi:
        g = Linea(B(q), 300); v = np.abs(X - g.P.mean(0)).max(1) < np.ptp(g.P, axis=0).max() * .6 + .3; dd, tt = g(X[v]); dd = dd + .018 * fbm(X[v], 65, 6, 3); Z[v] -= (h * np.exp(-(dd / w) ** 2) - .35 * h * np.exp(-((np.abs(dd) - 2.2 * w) / (1.2 * w)) ** 2)) * ss(0, .25, tt) * (1 - ss(.75, 1, tt)) * (1 + .35 * fbm(X[v], 66, 3, 2))
    fuori = ss(.02, .5, d); Z += fuori * (.014 * fbm(X, 3, 2.2, 3) + .006 * fbm(X, 4, 9, 3)) + (.012 * fbm(X, 67, 9, 3) + .005 * fbm(X, 68, 30, 2)) * np.where(fuo, np.exp(-d / .12), ss(.1, .5, u))
    umido = np.where(fuo, np.exp(-d / .035), 1.0)
    from scipy.interpolate import LinearNDInterpolator; q = (np.arange(m) % 3 == 0)[:, None] & (np.arange(n) % 6 == 0)[None]; q = q.ravel() & (np.repeat(U, n) >= 1); qq = np.linspace(-6, 6, 481); zg = LinearNDInterpolator(X[q], Z[q], fill_value=0)(*np.meshgrid(qq, qq))
    return [np.c_[X, Z].astype(np.float32), np.array([m, n]), umido.astype(np.float32), np.clip(u, 0, 1).astype(np.float32), al.astype(np.float32), np.tile(gir, m).astype(np.float32), orlo, N, C, alto, zg.astype(np.float32)]


def pelle(radici):
    V, mn, um, u, al, gir, orlo, N, C, alto, zg = memo(forma); m, n = mn; q = lambda p: map_coordinates(zg, [(p[:, 1] + 6) * 40, (p[:, 0] + 6) * 40], order=1, mode='nearest')
    G = dict(orlo=orlo, N=N, C=C, alto=alto, n=n, z=q, bordo=V[:22 * n].reshape(22, n, 3)); R = radici(G); k = cKDTree(np.concatenate([a[:, :2] for a in R])); vic = np.zeros(len(V), np.float32); v = um > .01; vic[v] = np.exp(-(k.query(V[v, :2], workers=2)[0] / .020) ** 2)
    V = V.copy(); V[:, 2] += .012 * vic; F = griglia(m, n)[:, ::-1]; o = mesh('pelle', V, F, mat_pelle(), {'umido': um, 'margine': u, 'alto': al, 'giro': gir, 'radice': vic}); o.data.materials.append(mat_pelle(False)); o.data.polygons.foreach_set('material_index', (um[F].max(1) < .004).astype(np.int32)); return G


# ================================================================ micro‑rilievo e colore della pelle
def campo(X, Y):
    """Zone della pelle attorno all'occhio (unità Blender): direzione delle linee, palpebra, zampe di gallina, distanza dal bordo."""
    su, gi, pi = Linea(SOPRA), Linea(SOTTO), Linea(PIEGA); p = np.c_[X.ravel(), Y.ravel()]; f = lambda a: a.reshape(X.shape).astype(np.float32)
    ds, dg, dp = f(su(p)[0]), f(gi(p)[0]), f(pi(p)[0]); d = np.minimum(np.abs(ds), np.abs(dg)); sopra = ss(-.3, .3, Y - .1 + .08 * X)
    pend = -2 * Y * X / 4.3 ** 2; pend = np.where(Y > 0, pend * .8, pend * .75 - .22 * ss(0, -2.5, Y) * ss(-4, -1, X)); zampe = ss(3.1, 4.0, X) * np.exp(-((Y + .1) / 1.7) ** 2); pend = pend * (1 - zampe) + zampe * np.clip((Y + .1) / np.maximum(X - 1.9, .5), -1, 1) * .75
    pend = pend * (1 - .7 * ss(3.0, 4.6, np.abs(Y))) + .10 * fbm(np.stack([X, Y], -1), 91, .9, 3)
    lid = np.where(Y > .1 - .08 * X, 1 - ss(-.15, .35, dp), 1 - ss(.55, 1.5, np.abs(dg))) * (1 - ss(2.5, 3.8, np.abs(X)))
    return np.arctan(pend).astype(np.float32), lid.astype(np.float32), zampe.astype(np.float32), d, dp, sopra.astype(np.float32)


def pelle_mappe(N=5120, seme=3):
    """Micro‑rilievo e colore della pelle, vista dall'alto: (altezza N×N in unità di scena, colore lineare N×N×3). Riga 0 = alto."""
    r = np.random.default_rng(seme); u = N / 1000; g = (np.arange(320) + .5) / 320 * 10 - 5; X, Y = np.meshgrid(g, -g); base = campo(X, Y)
    su = lambda a: map_coordinates(a, np.meshgrid((np.arange(N) + .5) * 320 / N - .5, (np.arange(N) + .5) * 320 / N - .5, indexing='ij'), order=1, mode='nearest', output=np.float32)
    phi, lid = su(base[0]), su(base[1]); nb = lambda s, k: (lambda a: a / a.std())(gaussian_filter(np.random.default_rng(k).standard_normal((N, N), np.float32), s * u, mode='wrap', truncate=3))
    def nube(s, k): n = max(64, int(N / max(1, s * u / 4))); a = gaussian_filter(np.random.default_rng(k).normal(size=(n, n)).astype(np.float32), s * n / 1000, mode='wrap'); a /= a.std(); return zoom2(a, N)
    def zoom2(a, N): n = len(a); c = (np.arange(N) + .5) * n / N - .5; out = np.empty((N, N), np.float32); [out.__setitem__(slice(i, i + 256), map_coordinates(a, np.meshgrid(c[i:i + 256], c, indexing='ij'), order=1, mode='nearest', output=np.float32)) for i in range(0, N, 256)]; return out
    def lic(s, ang, lung, k, passi=13):
        """Rumore pettinato lungo la direzione locale: le linee fini della pelle."""
        a = nb(s, k); o = np.empty_like(a); j = np.arange(N, dtype=np.float32)
        for i in range(0, N, 256):
            f = phi[i:i + 256] + ang; c, z = np.cos(f), -np.sin(f); y0 = j[i:i + 256, None]; b = 0
            for t in np.linspace(-1, 1, passi): w = math.exp(-2 * t * t); q = t * lung * u; b = b + w * map_coordinates(a, [y0 + q * z, j[None] + q * c], order=1, mode='grid-wrap', output=np.float32)
            o[i:i + 256] = b
        return o / o.std()
    solco = lambda n, a=.8, b=2.3: ss(a, b, n)      # solo le creste del rumore: tratti che nascono e muoiono, niente anelli
    # --- rete di linee: primarie lungo la piega della pelle, secondarie incrociate (losanghe), e un reticolo più fitto sulla palpebra
    prof = lambda s, k: np.clip(.72 + .28 * nube(s, k), .15, 1.4)      # la profondità cambia da zona a zona
    # si somma uno strato alla volta: in memoria restano solo rilievo e rete
    H, rete = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    for sg, an, lu, sm, pa, pf, ph, pr in ((1.25, .10, 24, 1, 21, (26, 31), .40, .28), (.95, .85, 13, 2, 17, (18, 32), .22, .18), (.95, -.75, 13, 3, 17, (18, 33), .22, .18), (.60, .35, 7, 4, 13, (12, 34), 0, 0), (.60, -.5, 6, 5, 13, (12, 35), 0, 0)):
        x = solco(lic(sg, an, lu, sm, pa)); x *= prof(*pf); H -= x * (ph * (1 - .55 * lid) if ph else .13); rete += x * (pr if pr else .16 * (.6 + .6 * lid))
    x = solco(lic(.85, .03, 34, 6, 35)); x *= prof(30, 36); rete += .5 * x * lid; x *= np.clip(lid + .6 * su(base[2]), 0, 1); H -= .75 * x; del x; np.clip(rete, 0, 1.4, rete)
    # isole poligonali fra una linea e l'altra: cuscinetti piatti, allungati lungo la tensione della pelle (Voronoi anisotropo, più piccolo sulla palpebra)
    def isole(passo, k, all=1.5):
        q = np.random.default_rng(k); m = int(1080 / passo); g = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + q.uniform(-.46, .46, (m * m, 2)) + .5) * passo - 40; n = N // 2; c = (np.arange(n, dtype=np.float32) + .5) / n * 1000; wx, wy = nube(passo * .55, k + 1)[::2, ::2] * passo * .07, nube(passo * .55, k + 2)[::2, ::2] * passo * .07; t = cKDTree(g); g = g.astype(np.float32); E = np.empty((n, n), np.float32)
        for i in range(0, n, 64):
            x, y = (c[None] + wx[i:i + 64]).ravel(), (c[i:i + 64, None] + wy[i:i + 64]).ravel(); j = t.query(np.stack([x, y], -1), 7, workers=2)[1]; dx, dy = g[j, 0] - x[:, None], g[j, 1] - y[:, None]; f = phi[2 * i:2 * i + 128:2, ::2].ravel() + .10; co, si = np.cos(f)[:, None], -np.sin(f)[:, None]
            D = np.sort(np.hypot((dx * co + dy * si) / all, (dy * co - dx * si)), 1); E[i:i + 64] = (D[:, 1] - D[:, 0]).reshape(-1, n)
        return zoom2(1 - np.exp(-(E / (passo * .13)) ** 1.3), N)
    pf = prof(24, 47)
    I = isole(9.5, 41); H += .80 * I * (1 - .70 * lid) * pf; rete += .42 * (1 - I) * (1 - .7 * lid); I = isole(4.4, 44, 1.35); H += .38 * I * (.55 + .40 * lid) * pf; rete += .20 * (1 - I) * (.5 + .4 * lid); del I, pf
    # rughe sottili: poche, lunghe, lungo il contorno dell'occhio
    zampe, d, dp, sopra = [su(b).astype(np.float16) for b in base[2:]]; R = np.exp(-(lic(4.2, 0, 85, 7, 21) / .13) ** 2); R *= np.clip(nube(45, 37) * .8 + .2, 0, 1.3); R *= np.clip(.95 * (1 - sopra) * np.exp(-((d - .85) / .75) ** 2) + 1.5 * zampe + .5 * sopra * np.exp(-((dp - .1) / .35) ** 2), 0, 1.4); H -= 1.2 * R; rete += .4 * R; del R, zampe
    H += .10 * nb(.40, 8); H += .085 * nb(1.0, 10); H += .07 * nb(2.6, 9) * (1 - .5 * lid); H += .10 * nube(8, 38); H += .45 * nube(26, 39)
    # --- pori: grandi sulla guancia e accanto al naso, rari e minuscoli sulla palpebra
    po = np.zeros((N, N), np.float32); Lb, Zb = base[1], base[2]
    def pori(n, r0, r1, forza, soglia, k):
        q = np.random.default_rng(k); P = q.uniform(0, 1000, (n, 2)); i = np.minimum((P * .32).astype(int), 319); pr = 1 - soglia * Lb[i[:, 1], i[:, 0]]; pr *= np.clip(.75 + .5 * base[4][i[:, 1], i[:, 0]] * 0 + .35 * (P[:, 1] > 600) + .25 * (P[:, 0] < 260), 0, 1.3); P = P[q.random(n) < pr]
        t = cKDTree(P); vicini = t.query(P, 2)[0][:, 1]; P = P[vicini > r1 * 1.5]; m = len(P); ra = r0 + (r1 - r0) * q.random(m) ** 2.0; fo = forza * q.uniform(.35, 1, m); fi = phi[np.minimum((P[:, 1] * u).astype(int), N - 1), np.minimum((P[:, 0] * u).astype(int), N - 1)] + q.normal(0, .5, m); el = q.uniform(1.0, 1.55, m)
        for (x, y), a, f, c, e in zip(P, ra, fo, fi, el):
            w = int(a * 2.6 * u) + 2; ix, iy = int(x * u), int(y * u); y0, y1, x0, x1 = max(iy - w, 0), min(iy + w + 1, N), max(ix - w, 0), min(ix + w + 1, N)
            yy = (np.arange(y0, y1) + .5) / u - y; xx = (np.arange(x0, x1) + .5) / u - x; cc, sn = math.cos(c), math.sin(c); p = (xx[None] * cc - yy[:, None] * sn) / e; s = (xx[None] * sn + yy[:, None] * cc) * 1.05; q2 = (p * p + s * s) / (a * a)
            po[y0:y1, x0:x1] = np.maximum(po[y0:y1, x0:x1], f * np.exp(-q2 ** 1.25)); H[y0:y1, x0:x1] += .08 * f * a * np.exp(-(np.sqrt(q2) - 1.6) ** 2 / .22)
        return P
    pori(4300, 1.0, 2.4, 1.0, .88, 51); pori(26000, .45, 1.0, .60, .45, 52); H -= 1.75 * po
    # --- colore
    esaf = lambda h: esa(h).astype(np.float32); C = np.empty((N, N, 3), np.float32); C[:] = esaf('#c8906c')
    def velo(m, col):
        m = np.clip(m, 0, 1); q = esaf(col)
        for i in range(3): C[..., i] += (q[i] - C[..., i]) * m
    velo(.32 + .22 * nube(90, 61), '#d5a27e'); n2, n3, n4 = [nube(*q).astype(np.float16) for q in ((30, 62), (9, 63), (3.2, 64))]; velo(.12 + .13 * n2 + .07 * n3 + .03 * n4, '#c67d60'); velo(np.clip(n4 * .5 + n3 * .5 - .35, 0, 1) * .13, '#b4553f'); velo(np.clip(n2 * .5 + nube(16, 65) * .6 - .45, 0, 1) * .30, '#a9694a'); velo(np.clip(-n4 - .2, 0, 1) * .10 + np.clip(-n3 - .5, 0, 1) * .10, '#e0b290')
    velo(.42 * np.exp(-d / .30) + .14 * np.exp(-d / 1.1), '#bb6a56'); velo(.26 * (1 - sopra) * np.exp(-((d - .75) / .55) ** 2) * (1 + .3 * n2), '#9a6470'); velo(.30 * sopra * lid * (1 + .3 * n2), '#c07a68'); velo(.40 * np.exp(-(dp / .16) ** 2) * sopra * ss(.0, .3, d), '#a45a43')
    velo(.32 * np.exp(-np.hypot(X0(N) + 3.75, (Y0(N) + .3) * .9) / .9), '#b0604f')      # canto interno, più rosso
    # veline azzurre sotto la pelle sottile e qualche capillare
    v = lic(9, .5, 60, 71, 17); velo(np.exp(-(v / .10) ** 2) * np.clip(nube(60, 72) - .1, 0, 1) * (.10 + .20 * lid), '#7c7a8c'); v = lic(3.0, .2, 30, 73, 15); velo(np.exp(-(v / .05) ** 2) * np.clip(nube(28, 74) - .9, 0, 1) * .20 * (.3 + lid), '#a83a34')
    q = np.random.default_rng(75); Q = np.r_[q.uniform(0, 1000, (150, 2)), q.normal((640, 780), (150, 90), (60, 2))]      # efelidi
    for x, y in Q:
        a = q.uniform(1.6, 5.0); f = q.uniform(.10, .32); w = int(a * 3 * u); iy, ix = int(y * u), int(x * u)
        if min(ix, iy) < w or max(ix, iy) > N - w - 1: continue
        k = np.arange(-w, w + 1) / u; b = n4[iy - w:iy + w + 1, ix - w:ix + w + 1]; m = f * np.exp(-((k[None] ** 2 + k[:, None] ** 2 * q.uniform(.7, 1.4)) / a ** 2) ** 1.4 * (1 + .30 * np.clip(b, -1.5, 1.5))); C[iy - w:iy + w + 1, ix - w:ix + w + 1] += (esaf('#8a5232') - C[iy - w:iy + w + 1, ix - w:ix + w + 1]) * m[..., None]
    velo(.29 * np.clip(rete, 0, 1.3) * (.8 + .3 * n3), '#a35d43'); velo(.46 * po, '#7e4230'); velo(.13 * np.clip(H * .4 + .1, 0, 1), '#ecc3a0'); C *= (1 + .04 * nb(.6, 81) + .035 * nb(2.2, 82))[..., None]; np.clip(C, 0, 1, C); np.power(C, np.float32(1 / 2.2), C)
    return H, C
def X0(N): return np.broadcast_to(((np.arange(N, dtype=np.float32) + .5) / N * 10 - 5)[None], (N, N))
def Y0(N): return -X0(N).T


def mat_pelle(bordo=True):
    """bordo=False → pelle asciutta, lontana dall'occhio: stesso aspetto senza i nodi della mucosa (che costerebbero su tutta l'immagine)."""
    k = Nodi('pelle', sss=.45, sss_radius=(1, .36, .20), sss_scale=.075); p = k.pos(); um, u, al, gir, rad = (k.attr(a) for a in ('umido', 'margine', 'alto', 'giro', 'radice'))
    (ih, ic), lim = immagine_file('pelle', pelle_mappe, 5120, 3); q = k.vadd(k.scala(p, (.1, .1, 0)), (.5, .5, 0)); h = k.img(ih, q, 'Linear', 'EXTEND'); c = k.img(ic, q, 'Linear', 'EXTEND'); amp = (lim[0][1] - lim[0][0]) / 100
    v = k.n('VectorMath', {0: k.vadd(k.scala(p, (1, 1, 0)), (5, -5, 0))}, operation='LENGTH').outputs['Value']; smorza = lambda c: k.mix(k.rng(v, 6.2, .8, 0, .36, True), c, '#8a4f36')      # meno luce in alto a sinistra, vicino alla finestra
    ruv = k.add(k.rng(k.noise(p, 1.6, 4), .3, .7, .35, .50), k.rng(h, .35, .75, .05, -.05)); fine = k.add(k.noise(p, 75, 3, .6), k.mul(k.noise(p, 190, 2, .6), .5))
    if not bordo: k.bsdf(Base_Color=smorza(c), Roughness=ruv, Specular_IOR_Level=.5, Normal=k.bump(fine, .25, .0065, k.bump(h, 1, amp * .54))); return k.m
    asc = k.math('SUBTRACT', 1, um)
    # bordo palpebrale: mucosa rosa, venuzze, orifizi delle ghiandole in fila (chiari e unti), linea grigia
    vo = k.n('TexVoronoi', {'W': k.mul(gir, 25), 'Scale': 1, 'Randomness': .55}, voronoi_dimensions='1D', feature='F1'); sc = k.n('SeparateColor', {0: vo.outputs['Color']}); sz = k.n('SeparateColor', {0: k.n('TexWhiteNoise', {'Vector': vo.outputs['Color']}).outputs['Color']}); dl = k.math('SUBTRACT', u, k.add(.42, k.mul(sc.outputs[0], .24))); lato = k.mul(vo.outputs['Distance'], k.rng(sc.outputs[1], 0, 1, 8, 15)); dist = k.math('ADD', k.mul(k.math('SUBTRACT', k.noise(p, 55, 3), .5), .9), k.mul(k.math('SQRT', k.add(k.mul(lato, lato), k.math('POWER', k.mul(k.math('ABSOLUTE', dl), k.mix_f(al, 17, 8)), 2))), k.rng(sz.outputs[0], 0, 1, .80, 2.1)))
    anello = k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', dist, .85)), .95, .05, 0, 1, True); foro = k.rng(dist, .80, .15, 0, 1, True); vs = k.mul(k.rng(sc.outputs[2], .36, .50), k.rng(u, 1, .9)); anello = k.mul(k.mul(anello, vs), k.mul(k.rng(sz.outputs[1], .15, .95), k.rng(k.noise(p, 24, 3), .36, .60, .15, 1))); foro = k.mul(k.mul(foro, vs), k.rng(sz.outputs[2], 0, 1, .25, 1))      # sbocchi delle ghiandole: puntino scuro e, solo in alcuni, un anellino chiaro incompleto; circa uno su due non si vede
    st = k.math('SUBTRACT', k.noise(p, 3.6, 3, .6), .5); lungo = k.n('CombineXYZ', {0: k.add(k.mul(gir, 25), k.mul(st, 4)), 1: k.mul(u, .9)}).outputs[0]; trav = k.n('CombineXYZ', {0: k.add(k.mul(gir, 58), k.mul(st, 26)), 1: k.mul(u, 2.6)}).outputs[0]      # st piega le venuzze: mai perpendicolari e parallele come una trama
    mu = k.mix(k.rng(k.noise(p, 6, 5, .65), .35, .65), '#c5806e', '#dbac95'); mu = k.mix(k.rng(u, .02, .50, .62, 0, True), mu, '#b4524a'); mu = k.mix(k.mul(k.rng(k.noise(lungo, 1, 3), .48, .66, 0, .45), k.rng(u, .10, .45)), mu, '#e6c49c')      # più rosso verso il bulbo, ghiandole giallastre in trasparenza
    mu = k.mix(k.mul(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', k.noise(trav, 1, 5, .62, .5), .5)), .034, .003, 0, .46), k.mul(k.rng(u, .95, .35), k.rng(k.noise(p, 5.5, 3), .42, .62, .08, 1))), mu, '#a5302b'); mu = k.mix(k.mul(k.rng(k.noise(p, 21, 5, .7), .42, .66), .45), mu, '#b9584a')      # venuzze trasversali
    mu = k.mix(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', u, k.add(.27, k.mul(k.noise(p, 9, 3), .08)))), .055, 0, 0, .35, True), mu, '#8f4a4c'); mu = k.mix(k.mul(anello, .42), mu, '#f0d8b6'); mu = k.mix(k.mul(foro, .55), mu, '#9a5b48')
    c = k.mix(k.mul(um, k.rng(u, 1.0, .45, .30, 1)), c, mu); c = smorza(k.mix(k.mul(rad, .45), c, '#6e3a28')); ruv = k.n('Mix', {0: um, 2: ruv, 3: k.add(k.rng(u, .10, .85, .10, .40), k.rng(k.noise(p, 30, 4, .65), .3, .7, -.05, .12))}).outputs[0]
    b1 = k.bump(k.mul(h, k.math('MAXIMUM', asc, k.rng(u, .35, .85))), 1, amp * .54); b1 = k.bump(fine, k.mul(asc, .25), .0065, b1); b2 = k.bump(k.add(k.mul(k.noise(p, 13, 6, .68), 1.5), k.mul(k.noise(p, 60, 3, .6), .45), k.mul(anello, .40), k.mul(foro, -.55)), k.mul(um, .85), .017, b1)
    k.bsdf(Base_Color=c, Roughness=ruv, Specular_IOR_Level=.5, Normal=b2, Coat_Weight=k.mul(um, k.rng(u, .8, .15, 0, .65)), Coat_Roughness=.07, Subsurface_Scale=k.rng(um, 0, 1, .075, .045), Subsurface_Weight=k.rng(um, 0, 1, .45, .55)); return k.m


# ================================================================ bulbo: sclera con capillari, cornea, iride
def vene(seme=9, px=4096, R=3.7):
    """Capillari su tre profondità → (superficiali nitidi, profondi sfocati). Tronchi tortuosi dai canti, che si ramificano e si assottigliano verso l'iride."""
    from PIL import ImageDraw
    r = np.random.default_rng(seme); fuori = []; u = px / 740      # pixel per unità di scena
    for prof, (nn, w0, sf, inten, bif) in enumerate(((26, 2.6, 1.9, .70, .016), (34, 1.25, .28, .95, .034), (74, .60, .16, .80, .030))):
        im = Image.new('L', (px, px), 0); d = ImageDraw.Draw(im)
        def ramo(x, y, a, w, liv, passi):
            cur = 0; f = r.uniform(.25, 1) ** 1.3; fase, giro = r.uniform(0, TAU), r.uniform(.35, 1.1); dev = r.normal(0, .55)
            for i in range(passi):
                cur = .80 * cur + r.normal(0, .10); a2 = math.atan2(-y, -x) + dev; a += cur * .5 + .09 * math.sin(i * giro + fase) + .11 * math.sin(a2 - a); st = R * .0050; x2, y2 = x + st * math.cos(a), y + st * math.sin(a); q = math.hypot(x2, y2)
                if q < 1.50 + .30 * r.random() or q > 3.68: break
                ww = w * (1 - .65 * i / passi); l = ww * u; f = float(np.clip(f + r.normal(0, .05), .15, 1)); d.line([((x / R + 1) * px / 2, (1 - y / R) * px / 2), ((x2 / R + 1) * px / 2, (1 - y2 / R) * px / 2)], fill=int(255 * f * min(1, l) * ss(1.45, 2.1, q) * (min(1, (i + 2) / 24) if liv == 0 else 1)), width=max(1, round(l))); x, y = x2, y2
                if r.random() < bif and liv < 4: ramo(x, y, a + r.choice([-1, 1]) * r.uniform(.3, .8), ww * r.uniform(.5, .8), liv + 1, int(passi * r.uniform(.3, .7)))
        for _ in range(nn): lato = r.choice([0, math.pi]); a = lato + r.normal(0, .42); q = r.uniform(2.3, 3.65); ramo(q * math.cos(a), q * math.sin(a), a + math.pi + r.normal(0, .5), w0 * r.uniform(.45, 1.1), 0, int(r.uniform(70, 230)))
        fuori.append(gaussian_filter(np.asarray(im, np.float32) / 255, sf * u) * inten)
    a = np.maximum(fuori[1], fuori[2]).clip(0, 1); b = (fuori[0] * 1.5 + .25 * gaussian_filter(a, 2.2 * u)).clip(0, 1)
    for q in (a, b): q[0, 0] = 1; q[0, 1] = 0
    return a, b


# v = versione: aumentarla se si modifica iride(), altrimenti resta in uso la mappa salvata in ZL_OUT
def iride_file(v): C, H = iride(); return C[::-1], H[::-1]


def ombra(W):
    """Ombra di contatto delle palpebre e delle ciglia sul bulbo."""
    a, b = Linea(SOPRA)(W)[0], Linea(SOTTO)(W)[0]; return (.54 * np.exp(-np.clip(-a, 0, 9) / .18) + .38 * np.exp(-np.clip(-a, 0, 9) / .62) + .26 * np.exp(-np.clip(b, 0, 9) / .10)).clip(0, .82)


def z_bulbo(W):
    """Altezza vera della superficie bagnata nei punti W → (z, plica, caruncola)."""
    X, Y = np.asarray(W, float).T; q = np.hypot(X, Y); Z = profilo_bulbo(q) + ss(1.5, 2.0, q) * (.012 * fbm(W, 11, 3.0, 3) + .0025 * fbm(W, 12, 14, 3))
    # plica semilunare e caruncola carnosa, sul canto interno (a sinistra)
    pl = np.exp(-((np.hypot(X + 1.55, (Y + .15) * .9) - 1.05) / .085) ** 2) * ss(-2.25, -2.5, X) * np.exp(-((Y + .22) / .34) ** 2); e = np.hypot((X + 3.02 + .05 * fbm(W, 8, 5, 2)) / .37, (Y + .27 - .12 * (X + 3.0) + .03 * fbm(W, 9, 5, 2)) / .20); ca = np.exp(-e ** 2.6); bern = fbm(W, 5, 11, 3); Z += .11 * pl + ca * (.21 + .060 * bern + .024 * fbm(W, 6, 30, 2))
    return Z, pl, ca


def bulbo(r):
    # --- superficie esterna: vetro della cornea che sfuma nella sclera
    rg = np.r_[0.0005, np.linspace(.03, 1.2, 40), np.linspace(1.22, 1.62, 40), np.linspace(1.65, 2.3, 32), np.linspace(2.306, 3.5, 200), np.linspace(3.52, 3.9, 18)]
    th = np.linspace(0, TAU, 20001); fit = np.cumsum(1 + 5 * np.exp(-((th - np.pi) / .30) ** 4)); fit = (fit - fit[0]) / (fit[-1] - fit[0]); th = np.interp(np.arange(1080) / 1080, fit, th)      # più fitta sul canto interno: lì la rete larga seghettava i riflessi
    X = (rg[:, None] * np.cos(th)).ravel(); Y = (rg[:, None] * np.sin(th)).ravel(); q = np.hypot(X, Y)
    W = np.c_[X, Y]; Z, pl, ca = z_bulbo(W)
    k = Nodi('sclera', rough=.10, sss=.45, sss_radius=(1, .5, .35), sss_scale=.055, coat=.7); p = k.pos(); (iv, iv2), _ = immagine_file('vene', vene, 9); pv = k.vadd(k.scala(p, (1 / 7.4, 1 / 7.4, 0)), (.5, .5, 0)); ve, ve2 = k.img(iv, pv, 'Linear', 'EXTEND'), k.img(iv2, pv, 'Linear', 'EXTEND'); car, pli = k.attr('car'), k.attr('plica')
    sx = k.n('SeparateXYZ', {0: p}); rad = k.n('VectorMath', {0: k.scala(p, (1, 1, 0))}, operation='LENGTH').outputs['Value']; bo = k.add(rad, k.mul(k.math('SUBTRACT', k.noise(p, 3.5, 4), .5), .11))
    c = k.mix(k.rng(k.noise(p, 1.7, 4), .35, .65), '#cfc1ae', '#e2dacf'); c = k.mix(k.rng(k.noise(k.vadd(p, (7, 3, 0)), 1.3, 3), .44, .66, 0, .42), c, '#a9b5c1'); c = k.mix(k.rng(rad, 1.42, 1.90, .55, 0), c, '#a9b4bc'); c = k.mix(k.mul(k.rng(k.noise(p, 2.6, 5, .6), .46, .70, 0, .34), k.rng(rad, 1.5, 2.1)), c, '#d3b878'); c = k.mix(k.rng(rad, 1.9, 3.2, 0, .55), c, '#d79f8c'); c = k.mix(k.mul(k.rng(k.noise(p, 5, 5, .7), .42, .75), .30), c, '#d3937f')
    c = k.mix(k.math('MINIMUM', k.mul(ve2, 1.0), .60), c, '#ab6a78')
    c = k.mix(k.math('MINIMUM', k.mul(ve, 1.5), .85), c, '#ab2f28'); c = k.mix(k.rng(sx.outputs[0], -2.40, -2.95, 0, .80), c, k.mix(k.noise(p, 8, 4), '#c0645a', '#d98d80')); c = k.mix(k.mul(pli, .6), c, '#cf7a70'); c = k.mix(k.rng(car, .0, .6, 0, .85), c, k.mix(k.rng(k.noise(p, 12, 5, .65), .30, .70), '#c4685b', '#e2a593')); c = k.mix(k.rng(bo, 1.54, 1.34, 0, .88, True), c, '#4c5d66')
    c = k.mix(k.attr('ombra'), c, '#4a2c26'); pl2 = k.rng(pli, .03, .45); velo = k.mul(k.math('MAXIMUM', pl2, k.mul(car, .45)), k.rng(k.noise(p, 9, 3, .6), .36, .64, .55, 1))      # sulla plica il velo d'acqua è rotto: riflesso morbido, dal bordo sfumato
    orl = k.attr('orlo')      # accanto alla palpebra inferiore il bulbo specchiava il bordo rosa: una seconda striscia che sembrava plastica
    k.bsdf(Base_Color=c, Roughness=k.add(.10, k.mul(velo, .22), k.mul(orl, .25)), Specular_IOR_Level=k.rng(orl, 0, 1, .5, .15), Coat_Roughness=k.add(.03, k.mul(velo, .30)), Coat_Weight=k.mul(k.rng(pl2, 0, 1, .7, .30), k.rng(orl, 0, 1, 1, .08)), Normal=k.bump(k.add(k.mul(ve, k.rng(pl2, 0, 1, .5, .1)), k.mul(k.mul(k.noise(p, 8, 2), pli), 1.2), k.mul(k.noise(p, 26, 3), .22), k.mul(k.noise(k.scala(p, (1, 2.2, 1)), 5.5, 4), 1.3), k.mul(k.mul(k.noise(p, 30, 5, .65), car), 2.4)), .32, .014))
    g = k.n('BsdfGlass', {'Color': '#ffffff', 'Roughness': 0.0, 'IOR': 1.376}); g = k.vetro(g.outputs[0], '#f4f7f8'); mm = k.shader(k.n('MixShader', {0: k.rng(bo, 1.27, 1.47, 0, 1, True), 1: g, 2: k.b.outputs[0]}).outputs[0]); mesh('bulbo', np.c_[X, Y, Z], griglia(len(rg), len(th)), mm, {'car': ca, 'plica': pl, 'ombra': ombra(W), 'orlo': 1 - ss(.10, .30, np.abs(Linea(SOTTO)(W)[0]))})
    # --- iride con rilievo reale
    (im, ih), lim = immagine_file('iride', iride_file, 5); H = np.asarray(Image.open(bpy.path.abspath(ih.filepath)), np.float32)[::-1] / 65535 * (lim[1][1] - lim[1][0]) + lim[1][0]; na, nr = 2049, 300; a = np.linspace(0, TAU, na); q = np.linspace(0, 1, nr) ** .9; Rg = .575 + (1.46 - .575) * q
    hs = gaussian_filter(H, (4, 3), mode=('nearest', 'wrap')); hh = hs[np.minimum((q * len(H)).astype(int), len(H) - 1)][:, (np.linspace(0, H.shape[1], na)).astype(int) % H.shape[1]]; hh[:, -1] = hh[:, 0]
    z = (-.40 + .055 * np.sin(np.pi * np.clip(q * 1.1, 0, 1)))[:, None] + .030 * hh - (.10 * np.exp(-q / .012))[:, None]
    V = np.stack([Rg[:, None] * np.cos(a), Rg[:, None] * np.sin(a), z], -1).reshape(-1, 3); uv = np.stack([np.broadcast_to(a / TAU, (nr, na)), np.broadcast_to(q[:, None], (nr, na))], -1).reshape(-1, 2)
    k = Nodi('iride', rough=.45, sss=.20, sss_radius=(.6, .8, 1), sss_scale=.02); u = k.uv(); k.bsdf(Base_Color=k.mix(k.attr('ombra'), k.n('HueSaturation', {'Color': k.img(im, u, 'Linear', 'EXTEND'), 'Saturation': .92, 'Value': .90}).outputs[0], '#05080c'), Specular_IOR_Level=.18, Normal=k.bump(k.img(ih, u, 'Linear', 'EXTEND'), .13, .075 * (lim[1][1] - lim[1][0]))); mesh('iride', V, griglia(nr, na, False), k.m, {'ombra': ombra(V[:, :2])}, uv=uv)
    # fondo nero dietro la pupilla
    k = Nodi('fondo', '#010101', rough=1); k.bsdf(Specular_IOR_Level=0); a = np.linspace(0, TAU, 64, endpoint=False); mesh('fondo', np.c_[1.45 * np.cos(a), 1.45 * np.sin(a), 0 * a - .9], np.arange(64)[None], k.m)


# ================================================================ ciglia, sopracciglio, peluria
FILE = [(True, 92, 2.05, .0118, 1), (True, 50, 1.40, .0094, 2), (False, 62, 1.15, .0088, 3), (False, 30, .75, .0070, 4)]      # (sopra?, numero, lunghezza, raggio, seme)


def radici_ciglia(G):
    """Punti d'attacco delle ciglia, in due o tre file irregolari lungo lo spigolo della palpebra."""
    C, N, al, n = G['orlo'], G['N'], G['alto'], G['n']; x = C[:, 0]; R = []; G['fili'] = []
    for su, m, lun, ra, seme in FILE:
        r = np.random.default_rng(seme); q = np.where((al > .5) & (x > -2.45) & (x < 3.30))[0] if su else np.where((al < .5) & (x > -2.0) & (x < 3.22))[0]
        i = q[np.unique(np.clip((np.cumsum(r.gamma(2.2, 1, m)) / (m * 2.2) * 1.0 * len(q)).astype(int), 0, len(q) - 1))]; m = len(i); P = C[i] + N[i] * (r.uniform(-.045, .035, m) if su else r.uniform(-.035, .055, m))[:, None]; R.append(np.c_[P, G['z'](P)]); G['fili'].append(i)
    return R


def ciglia(r, G, R):
    C, N = G['orlo'], G['N']; mh = Nodi('ciglia', rough=.32); rn = mh.n('HairInfo').outputs['Random']; mh.bsdf(Base_Color=mh.mix(mh.attr('t'), mh.mix(rn, '#0c0705', '#1d100a'), mh.mix(rn, '#22130b', '#4a2c19')), Specular_IOR_Level=.6, Coat_Weight=.2); lp = mh.n('LightPath').outputs['Is Singular Ray']; mh.shader(mh.n('MixShader', {0: mh.mul(lp, mh.rng(rn, .20, .45, .35, 1)), 1: mh.b.outputs[0], 2: mh.n('BsdfTransparent').outputs[0]}).outputs[0])
    K = 22; t = np.linspace(0, 1, K)
    for (su, _, lun, ra, seme), P, i in zip(FILE, R, G['fili']):
        r = np.random.default_rng(seme + 40); m = len(P); x = P[:, 0]; f = np.clip((x + 2.5) / 5.7, 0, 1); L = lun * (.52 + .48 * np.sin(np.pi * np.clip(.10 + .70 * f, 0, 1)) ** .8 + (.10 if su else .05) * f) * r.uniform(.70, 1.12, m); corte = r.random(m) < .14; L[corte] *= r.uniform(.35, .65, corte.sum())
        ver = math.pi / 2 if su else -math.pi / 2; dv = (np.arctan2(N[i, 1], N[i, 0]) - ver + np.pi) % TAU - np.pi; s = 1 if su else -1
        b0 = ver + .60 * dv - s * (np.clip(x, -3, 3) * .13 + .05) + r.normal(0, .13 if su else .22, m); fuori = r.random(m) < .08; b0[fuori] += r.normal(0, .35, fuori.sum())
        cur = -s * (.06 + .42 * np.clip(x / 2.5, -1, 1)) + r.normal(0, .26, m); onda = r.normal(0, .06, (m, 1)) * np.sin(t[None] * r.uniform(3, 7, (m, 1)) + r.uniform(0, 6, (m, 1)))      # curva laterale e piccole irregolarità
        a0 = np.radians(r.normal(84 if su else 78, 8, m)); a1 = np.radians(r.normal(12 if su else 22, 11, m)); al = a0[:, None] + (a1 - a0)[:, None] * t[None] ** (.80 if su else .72); be = b0[:, None] + cur[:, None] * t[None] + onda
        D = np.stack([np.cos(al) * np.cos(be), np.cos(al) * np.sin(be), np.sin(al)], -1) * L[:, None, None] / (K - 1); Q = np.cumsum(np.concatenate([np.zeros((m, 1, 3)), D[:, :-1]], 1), 1)
        # a ciuffi: le punte vicine si cercano, ma ognuna a modo suo
        g = np.cumsum(r.random(m) < (.34 if su else .30)); T = P + Q[:, -1]; Tm = np.stack([np.bincount(g, T[:, j]) / np.maximum(np.bincount(g), 1) for j in range(3)], 1)[g]; w = r.uniform(.0, .85, m) ** 1.2; w[fuori | corte] = 0; Q = P[:, None] + Q + ((Tm - T) * w[:, None])[:, None] * (t ** 1.6)[None, :, None]; Q[:, :, 2] -= .055 if su else .10
        peli('ciglia', Q, ra * r.uniform(.72, 1.15, m)[:, None] * np.interp(t, [0, .12, .35, .8, 1], [.92, 1, .98, .52, .10])[None], mh.m)


def campo_peli(P, f): i = [np.clip((5 - P[:, 1]) / 10 * 320, 0, 319).astype(int), np.clip((P[:, 0] + 5) / 10 * 320, 0, 319).astype(int)]; return f[i[0], i[1]]


def sopracciglio(r, G):
    arco = curva(B([(168, 226), (250, 196), (350, 176), (470, 163), (590, 163), (705, 180), (800, 210), (872, 246)]), 400); T = np.gradient(arco, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; Np = np.stack([-T[:, 1], T[:, 0]], 1)
    k = Nodi('sopracciglio', rough=.36); rn = k.n('HairInfo').outputs['Random']; k.bsdf(Base_Color=k.mix(k.attr('t'), k.mix(rn, '#22130b', '#4b2e1b'), k.mix(rn, '#3b2415', '#80583a')), Specular_IOR_Level=.55, Coat_Weight=.15); K = 14; t = np.linspace(0, 1, K)
    for m, lu, ra, sig, z0 in ((340, 1.0, .0090, .44, .05), (190, .62, .0066, .60, .02), (120, .40, .0040, .95, .0)):      # peli lunghi, corti, e una corona sfumata di peli sottili
        f = r.random(m) ** .92; i = (f * 399).astype(int); lar = np.interp(f, [0, .10, .5, .8, 1], [.34, .46, .40, .24, .09]); v = np.clip(r.normal(0, sig, m), -1.5, 1.5); P = arco[i] + Np[i] * (v * lar)[:, None] - T[i] * .12
        tilt = np.interp(f, [0, .12, .35, 1], [1.30, .85, .42, .06]) - .62 * np.clip(v, -1, 1) * ss(.05, .35, f) * np.interp(f, [0, .6, 1], [1, .9, .45]) + r.normal(0, .17, m) * np.interp(f, [0, .5, 1], [1, .8, .45]); piega = -np.interp(f, [0, .2, 1], [.55, .45, .10]) * np.sign(tilt) * r.uniform(.3, 1.3, m); L = lu * r.uniform(.6, 1.35, m) * np.interp(f, [0, .15, .75, 1], [.75, 1.05, 1.0, .62])
        be = np.arctan2(T[i, 1], T[i, 0])[:, None] + tilt[:, None] + piega[:, None] * t[None] + r.normal(0, .05, (m, 1)) * np.sin(t[None] * 6 + r.uniform(0, 6, (m, 1))); D = np.stack([np.cos(be), np.sin(be)], -1) * L[:, None, None] / (K - 1); Q = P[:, None] + np.cumsum(np.concatenate([np.zeros((m, 1, 2)), D[:, :-1]], 1), 1)
        z = G['z'](Q.reshape(-1, 2)).reshape(m, K); h = (.03 + z0 + r.uniform(0, .10, m))[:, None] * np.sin(np.pi * np.clip(t * .75 + .04, 0, 1))[None] ** .8 - .06 * np.exp(-t / .03); peli('sopracciglio', np.dstack([Q, z + h]), ra * r.uniform(.65, 1.2, m)[:, None] * np.interp(t, [0, .15, .6, 1], [.8, 1, .75, .08])[None], k.m)


def peluria(r, G):
    m = 2600; P = r.uniform(-5.1, 5.1, (m, 2)); q = G['C'][::12]; a = np.arctan2(q[None, :, 1] - P[:, None, 1], q[None, :, 0] - P[:, None, 0]); giri = np.abs(((np.diff(np.c_[a, a[:, :1]], axis=1) + np.pi) % TAU - np.pi).sum(1)) > 3; P = P[~giri & (cKDTree(G['orlo']).query(P)[0] > .16)]; m = len(P)
    be = np.where(P[:, 1] > 1, .15, -.55) + .8 * fbm(P, 44, .7, 2) + r.normal(0, .20, m); K = 8; t = np.linspace(0, 1, K); L = r.uniform(.10, .36, m) * (1 + .3 * ss(-1, -4, P[:, 1])); be = be[:, None] + r.normal(0, .32, (m, 1)) * t[None]; D = np.stack([np.cos(be), np.sin(be)], -1) * L[:, None, None] / (K - 1); Q = P[:, None] + np.cumsum(np.concatenate([np.zeros((m, 1, 2)), D[:, :-1]], 1), 1)
    z = G['z'](Q.reshape(-1, 2)).reshape(m, K); h = L[:, None] * .32 * np.sin(np.pi * np.clip(t * .8 + .02, 0, 1))[None] ** .9 - .01 * (t < .01); k = Nodi('peluria', '#d8b48e', rough=.30); k.bsdf(Alpha=.30); peli('peluria', np.dstack([Q, z + h]), .0026 * r.uniform(.6, 1.3, m)[:, None] * np.linspace(1, .15, K)[None], k.m)


def lacrima(G):
    """Menisco lacrimale: un velo d'acqua concavo, largo un paio di unità, che risale dal bulbo sul bordo della palpebra inferiore. Niente rifrazione
    (a questa scala non si vede, e raddoppiava i bordi): solo un'ombra sottile al contatto e il riflesso della finestra, che la curva stringe in un filo di luce."""
    C, N, al = G['C'], G['N'], G['alto']; i = np.where(al < .35)[0]; i = i[4:-4]; Nn = N[i]; n = len(i); f = np.linspace(0, 1, n)[:, None]; e = (ss(0, .05, f) * (1 - ss(.95, 1, f)))[:, 0]
    larg = .017 * (.45 + .55 * e) * (1 + .30 * fbm(f * 9, 2, .9, 2)).clip(.4, 1.6); alt = .019 * (.45 + .55 * e) * (1 + .28 * fbm(f * 9, 3, 1.4, 3)).clip(.4, 1.6)
    # contatto vero fra palpebra e bulbo: lungo ogni sezione del bordo si cerca dove la pelle emerge dall'acqua, e dove arriva all'altezza del menisco
    L = G['bordo'][:, i].astype(float); D = L[..., 2] - z_bulbo(L[..., :2].reshape(-1, 2))[0].reshape(L.shape[:2]); j = np.arange(n)
    def quota(h): sotto = D < h; a = np.clip(len(D) - 1 - np.argmax(sotto[::-1], 0), 0, len(D) - 2); g = np.clip((h - D[a, j]) / np.maximum(D[a + 1, j] - D[a, j], 1e-5), 0, 1)[:, None]; return gaussian_filter1d(L[a, j, :2] * (1 - g) + L[a + 1, j, :2] * g, 1.5, axis=0, mode='nearest')
    s = np.linspace(0, 1, 14)[None, :, None]; P1 = quota(alt); P0 = quota(0 * alt); salto = np.linalg.norm(P0 - gaussian_filter1d(P0, 25, axis=0, mode='nearest'), axis=1); peso = e * gaussian_filter1d(np.exp(-(salto / .03) ** 2), 9, mode='nearest') ** 1.5; P0 = P0 - Nn * larg[:, None]; W = P1[:, None] * (1 - s) + P0[:, None] * s; X = W.reshape(-1, 2); z = z_bulbo(X)[0].reshape(n, 14) + .0012 + alt[:, None] * (1 - s[..., 0]) ** 2.6
    k = Nodi('lacrima'); q = k.attr('bordo'); p = k.pos(); nor = k.bump(k.noise(p, 22, 3), .30, .006)
    riga = k.mul(k.rng(q, 1, .45, 0, 1, True), k.rng(k.noise(p, 3.2, 4, .65), .36, .62, .10, 1)); fr = k.mul(k.n('Fresnel', {'IOR': 1.336, 'Normal': nor}).outputs[0], k.mul(riga, 2.3))
    mesh('lacrima', np.c_[X, z.ravel()], griglia(n, 14, False), k.shader(k.n('MixShader', {0: fr, 1: k.n('BsdfTransparent', {0: k.mix(k.rng(q, .55, 0, 0, .42, True), '#ffffff', '#b98a84')}).outputs[0], 2: k.n('BsdfGlossy', {'Roughness': .055, 'Normal': nor}).outputs[0]}).outputs[0]), {'bordo': (1 - (1 - s[..., 0]) * peso[:, None]).ravel()})


# ================================================================ luce: una finestra vera, in alto a sinistra, che si riflette nella cornea
def pannello(nome, centro, largo, alto, mat):
    """Rettangolo rivolto verso l'occhio, girato in modo che il suo riflesso sulla cornea (specchio convesso) appaia quasi diritto."""
    from mathutils import Vector, Matrix
    o = mesh(nome, np.array([[-largo, -alto, 0], [largo, -alto, 0], [largo, alto, 0], [-largo, alto, 0]]) / 2, np.array([[0, 1, 2, 3]]), mat, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); o.visible_camera = False
    d = Vector(centro).normalized(); a = d.orthogonal().normalized(); b = d.cross(a); nn = lambda e: (Vector((d + e).normalized()) + Vector((0, 0, 1))).normalized(); da, db = (nn(a * .01) - nn(a * 0)), (nn(b * .01) - nn(b * 0)); det = da.x * db.y - da.y * db.x; t = math.radians(97); ca, cb = (math.cos(t) * db.y - math.sin(t) * db.x) / det, (math.sin(t) * da.x - math.cos(t) * da.y) / det
    su = (a * ca + b * cb).normalized(); de = su.cross(d).normalized(); o.matrix_world = Matrix.Translation(centro) @ Matrix((de, su, d)).transposed().to_4x4(); return o


def finestra(centro, largo, alto, forza, riflesso):
    """Due pannelli: uno illumina la scena (cielo luminoso, invisibile ai raggi speculari puri), l'altro è la finestra che si vede specchiata nella cornea:
    vetri chiari con sfumatura di cielo, telaio sottile, bordi morbidi. `riflesso` = (centro, largo, alto, forza)."""
    k = Nodi('luce_finestra'); lp = k.n('LightPath').outputs['Is Singular Ray']; v = k.n('SeparateXYZ', {0: k.uv()}).outputs[1]; e = k.n('Emission', {0: k.mix(v, '#d9d4c8', '#cfdcee'), 1: forza}); m = k.shader(k.n('MixShader', {0: lp, 1: e.outputs[0], 2: k.n('BsdfTransparent').outputs[0]}).outputs[0]); m.cycles.emission_sampling = 'FRONT_BACK'; pannello('luce_finestra', centro, largo, alto, m)
    w, h = 480, 640; Y, X = np.mgrid[0:h, 0:w]; u, v = (X + .5) / w * 2.2 - 1.1, (Y + .5) / h * 2.2 - 1.1; u, v = u * (1 + .050 * (v * v - 1)), v * (1 + .050 * (u * u - 1)); nub = fbm(np.stack([u * 1.5, v * 3], -1), 2, 1.5, 4, .5)[..., None]      # lati appena bombati, come in uno specchio sferico
    t = np.clip(v * .5 + .5, 0, 1)[..., None]; cielo = np.array([.80, .86, .90]) * (1 - t) + np.array([.34, .55, .98]) * t; cielo = cielo + (np.array([1.15, 1.13, 1.10]) - cielo) * np.clip(.15 + .75 * nub, 0, 1) * (1 - .45 * t) * (.62 + .55 * np.clip(.5 - .3 * u + .25 * v, 0, 1))[..., None]; oriz = ss(.10, -.10, v + .80 - .10 * fbm(np.stack([u * 2.5, 0 * u], -1), 3, 2.2, 4, .6))[..., None]; cielo = cielo * (1 - .62 * oriz) * (.34 + .46 * ss(-1.0, 1.0, .45 * u - .85 * v))[..., None]      # in alto a sinistra il vetro è velato e si vede l'iride attraverso
    est = np.minimum(1 - np.abs(u), (1 - np.abs(v)) * 1.27); ang = np.hypot(np.maximum(np.abs(u) - .93, 0), np.maximum(np.abs(v) - .945, 0) * 1.27) < .07; tel = np.minimum(np.abs(u - .02) / .032, np.abs(v - .22) / .025)
    from PIL import ImageDraw; im = Image.new('L', (w, h), 0); dr = ImageDraw.Draw(im); r = np.random.default_rng(8)      # poche ciglia specchiate: fili scuri che scendono dal lato alto
    for x in np.sort(r.uniform(.10, .92, 9)): l = r.uniform(.10, .30) * h; c = r.normal(-.12, .12); q = np.linspace(0, 1, 14); xs, ys = x * w + c * l * q + .10 * l * q * q, h * (1 - .03) - l * q; [dr.line([(xs[i], ys[i]), (xs[i + 1], ys[i + 1])], fill=int(210 * (1 - q[i] * .6)), width=max(1, round(5 * (1 - q[i])))) for i in range(13)]
    masch = gaussian_filter((ang & (est > 0)).astype(float), 5.5); cielo = gaussian_filter(cielo * np.where(tel > 1, 1, .15)[..., None], (3.0, 3.0, 0)) * masch[..., None] * (1 - .8 * gaussian_filter(np.asarray(im, float) / 255, 1.8))[..., None]
    q = np.hypot(*((np.mgrid[0:2 * h, 0:2 * w] + .5) / np.array([h, w])[:, None, None] * 2 - 2)); cielo = np.pad(cielo, ((h // 2,) * 2, (w // 2,) * 2, (0, 0))) + (.022 * np.exp(-1.6 * q * q) * ss(1.95, 1.0, q))[..., None] * np.array([1, .95, .88]) + np.array(lin('#8d96a3')[:3]) * .42 / riflesso[3]      # attorno, il muro della stanza appena illuminato: la pupilla non è un buco nero piatto
    k = Nodi('finestra'); lp = k.n('LightPath').outputs['Is Singular Ray']; e = k.n('Emission', {0: k.img(immagine('finestra', cielo.clip(0, 2), True), k.uv(), 'Cubic', 'EXTEND'), 1: riflesso[3]}); m = k.shader(k.n('MixShader', {0: lp, 1: k.n('BsdfTransparent').outputs[0], 2: e.outputs[0]}).outputs[0]); m.cycles.emission_sampling = 'NONE'
    o = pannello('finestra', riflesso[0], 2 * riflesso[1], 2 * riflesso[2], m); o.visible_diffuse = o.visible_shadow = o.visible_volume_scatter = False


def build():
    s = zl.reset(22); s.cycles.transparent_max_bounces = 24; s.cycles.adaptive_threshold = .02; s.cycles_curves.shape = 'THICK'; r = np.random.default_rng(22)
    zl.world_color('#8d96a3', .42); s.view_settings.exposure = .26
    R = []; radici = lambda G: R.extend(radici_ciglia(G)) or R
    bulbo(r); G = pelle(radici); lacrima(G); ciglia(r, G, R); sopracciglio(r, G); peluria(r, G)
    finestra((-10.4, 10.7, 10.1), 10.7, 13.5, 28, ((-5.7, 6.5, 9.4), 6.9, 8.8, 30))
    # luci di riempimento, radenti: danno rilievo e lucentezza alla pelle, ma non si specchiano nell'occhio (light linking); solo il menisco ne prende un filo di luce
    pelle_sola = bpy.data.collections.new('senza_occhio'); [pelle_sola.objects.link(o) for o in bpy.data.objects if o.name.split('.')[0] == 'bulbo']
    for o in pelle_sola.collection_objects: o.light_linking.link_state = 'EXCLUDE'
    zl.area((10.5, 3.5, 5.2), size=6, power=820, color=(1, .87, .76)).light_linking.receiver_collection = pelle_sola; zl.area((-1, -11, 7), size=7, power=200, color=(1, .84, .74)).visible_glossy = False
    zl.area((9, 2, 9), size=8, power=170, color=(1, .87, .76)).visible_glossy = False
    zl.camera()


if __name__ == '__main__': zl.main(22, build, details=[(500, 500, 240)], spp=(28, 26, 36))
