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
            if x.ndim == 3: q, L0 = (np.clip(x, 0, 1) * 255 + np.random.default_rng(i).random(x.shape, np.float32) * .98).astype(np.uint8), (0, 1)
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
def iride(seme=22, A=8192, M=1024):
    """Ritorna (colore sRGB M×A×3, altezza M×A). ρ=0 bordo pupilla, ρ=1 limbo. Le fibre si dipingono dalle profonde alle superficiali:
    ognuna getta un'ombra morbida su quelle sotto, come nello stroma vero."""
    r = np.random.default_rng(seme); rho = (np.arange(M) + .5) / M; T = np.full((M, A), .10, np.float32); H = np.zeros((M, A), np.float32); righe = np.arange(M)[:, None]
    raggio = 57.5 + 88.5 * rho      # unità di scena per radiante
    th = (np.arange(A) + .5) / A * TAU; cs = np.stack([np.cos(th), np.sin(th)], 1); Q = np.stack([(.65 + rho[:, None]) * cs[None, :, 0], (.65 + rho[:, None]) * cs[None, :, 1]], -1).astype(np.float32)
    neb, neb2 = fbm(Q, 72, 2.6, 4), fbm(Q, 73, 7, 4); T *= 1 + .5 * neb2
    coll = .27 + .035 * fbm(cs, 11, 2.2, 3, .6) + .012 * fbm(cs, 12, 17, 2)      # raggio del collaretto, irregolare
    # cripte: losanghe morbide fra i fasci, quasi tutte appena fuori dal collaretto; in fondo si vede lo strato profondo
    nc = 66; ct = r.uniform(0, TAU, nc); dentro = r.random(nc) < .62; cr = np.where(dentro, np.interp(ct, th, coll) + r.uniform(.05, .13, nc), r.uniform(.62, .90, nc)); ca = np.where(dentro, r.uniform(.014, .060, nc), r.uniform(.005, .014, nc)); cb = np.where(dentro, r.uniform(.05, .10, nc) + ca * 1.8, r.uniform(.03, .08, nc))
    def sposta(t0, f=1.0):
        d = (t0[:, None] - ct + np.pi) % TAU - np.pi; g = f * ca * np.clip(1 - ((rho[:, None] - cr) / cb) ** 2, 0, 1) ** .8; s = np.sign(d[np.clip((cr * M).astype(int), 0, M - 1), np.arange(nc)]); return t0 + (s * g * np.exp(-np.abs(d) / (1.9 * ca))).sum(1)
    onda = np.stack([gaussian_filter1d(r.normal(size=(2400, M + 700)).astype(np.float32), s, axis=1)[:, 350:-350] * math.sqrt(s) * 1.9 for s in (16, 42, 130)]); k = 0
    def fibra(t0, r0, r1, larg, tono, amp, alt, op=1.0, f=1.0, ombra=.35, sf=.10):
        nonlocal k
        i = k % 2400; k += 1; t = t0 + (amp[0] * onda[0, i] + amp[1] * onda[1, (i * 7) % 2400] + amp[2] * onda[2, (i * 11) % 2400]) * 80 / raggio
        if f: t = sposta(t, f * (0 if r.random() < .06 else r.uniform(.8, 1.2)))
        ta = ss(r0, r0 + sf * .6, rho) * (1 - ss(r1 - sf * 2, r1, rho)); L = larg * (.5 + .5 * ta) * np.clip(1 + .22 * onda[1, (i * 3) % 2400], .5, 1.6); px = np.maximum(L / raggio / TAU * A, .8); tn = tono * np.clip(1 + .20 * onda[1, (i * 5) % 2400] + .16 * onda[2, (i * 13) % 2400], .3, 1.6)
        W = int(px.max() * 3.2) + 2; off = np.arange(-W, W + 1)[None]; c = t / TAU * A; i0 = np.floor(c).astype(int)[:, None]; u = (i0 + off + .5 - c[:, None]) / px[:, None]; col = (i0 + off) % A
        a = np.exp(-(u * u) * 1.6) * (op * ta)[:, None]; om = np.exp(-(u * u) / 3.2) * (ombra * ta)[:, None]; v = T[righe, col] * (1 - om); T[righe, col] = v + (tn[:, None] * (.80 + .20 * np.exp(-((u + .25) * 2) ** 2)) - v) * a
        h = H[righe, col]; H[righe, col] = np.maximum(h, h + (alt - h) * a) if alt > 0 else h
    R = r.uniform; o1, o2, o3 = (.0010, .003, .008), (.0016, .0050, .011), (.0022, .0062, .012)
    for a in R(0, TAU, 1500): fibra(a, R(.05, .5), 1.12, R(.35, .85), R(.10, .27), o1, R(.05, .2), .75, 0, .18)       # strato profondo, dritto: si intravede nelle cripte
    dep = np.zeros((M, 1), np.float32)      # le cripte si scuriscono
    for a, q, w, h in zip(ct, cr, ca, cb):
        d = (th[None] - a + np.pi) % TAU - np.pi; T *= 1 - .50 * np.exp(-(d / (w * .9)) ** 2 - ((rho[:, None] - q) / (h * .72)) ** 2).astype(np.float32)
    for a in R(0, TAU, 700): fibra(a, R(.05, .5), 1.12, R(.25, .5), R(.12, .30), o1, R(.1, .25), .7, 0, .14)
    for a in R(0, TAU, 1500): fibra(a, R(.22, .60), 1.12, R(.30, .75), R(.22, .48), o1, R(.2, .45), .8, .9, .22)
    fascio = lambda n, sp: (np.repeat(R(0, TAU, n // 5), 5)[:n] + r.normal(0, sp, n))                                  # le fibre corrono a fasci
    for a in fascio(900, .030): fibra(a, R(.24, .45), R(.75, 1.2), R(.40, .95), R(.34, .66), o2, R(.4, .65), .85, 1, .30)
    for a in R(0, TAU, 900): fibra(a, -.08, R(.20, .36), R(.28, .60), R(.25, .55), (.0008, .002, .002), R(.3, .5), .8, 0, .30)      # zona pupillare: fibre fini e dritte
    for a in R(0, TAU, 380): fibra(a, -.08, R(.24, .34), R(.35, .75), R(.45, .82), (.0010, .003, .003), R(.45, .62), .85, 0, .38)
    # collaretto: archi irregolari che legano le trabecole (quasi tutti sotto, qualcuno sopra)
    def archi(n, giri, op, alt):
        nodi = np.sort(R(0, TAU, n)); nodi = np.r_[nodi, nodi[0] + TAU]
        for a, b in zip(nodi[:-1], nodi[1:]):
            for giro in range(giri):
                if r.random() < .25: continue
                ex = R(.0, .35) * (b - a); n = max(int((b - a + 2 * ex) / TAU * A), 24); u = np.linspace(-1, 1, n); tt = np.linspace(a - ex, b + ex, n); q = min(1, (b - a) / .16); c = np.interp(tt % TAU, th, coll) + q * (R(-.055, .055) * (1 - u * u) + R(-.03, .03) * u + .008 * np.sin(u * R(3, 8) + a)) + r.normal(0, .010); c = c * M
                i = (np.arange(n) + int((a - ex) / TAU * A)) % A; w = R(.35, .95) / 88.5 * M * (.45 + .55 * (1 - u ** 4)); off = np.arange(-40, 41)[:, None]; i0 = np.floor(c).astype(int); q = (i0 + off + .5 - c) / w; al = np.exp(-(q * q) * 1.6) * (1 - u ** 4) * R(.5, 1) * op; om = np.exp(-((q - .6) ** 2) / 5) * .34 * (1 - u ** 4); rr = np.clip(i0 + off, 0, M - 1)
                v = T[rr, i[None]] * (1 - om); T[rr, i[None]] = v + (R(.5, .84) - v) * al; h = H[rr, i[None]]; H[rr, i[None]] = np.maximum(h, h + (alt - h) * al)
    archi(84, 3, .85, .7)
    # trabecole: cordoni chiari e ondulati che partono dal collaretto e si tuffano verso la periferia, a volte sdoppiandosi
    for a in fascio(330, .045):
        c0 = float(np.interp(a % TAU, th, coll)); w, e, t = R(.55, 1.25), R(.60, 1.15), R(.60, .98); fibra(a, c0 - .02, e, w, t, o3, R(.7, .95), .92, 1, .42)
        if r.random() < .6: q = c0 + R(.06, .3); fibra(a + r.normal(0, .016), q, min(1.15, q + R(.25, .6)), w * .65, t * .92, o3, R(.6, .85), .85, 1, .35)
    for a in R(0, TAU, 420): q = R(.32, .8); fibra(a, q, q + R(.10, .30), R(.22, .45), R(.55, .95), o2, .7, .7, 1, .20)              # filamenti sottili
    archi(60, 1, .75, .85)
    for a, q, w, h in zip(ct, cr, ca, cb): d = (th[None] - a + np.pi) % TAU - np.pi; g = np.exp(-(d / (w * .68)) ** 2 - ((rho[:, None] - q) / (h * .60)) ** 2).astype(np.float32); T *= 1 - .55 * g; H *= 1 - .6 * g
    sf = lambda a, y, x: gaussian_filter(a, (y, x), mode=('nearest', 'wrap')); T = .80 * sf(T, .9, .7) + .14 * sf(T, 6, 5) + .10 * sf(T, 30, 26); H = .75 * sf(H, 1.6, 1.4) + .25 * sf(H, 9, 8)
    for q, s in ((.56, 5), (.70, 6), (.83, 7)):      # solchi di contrazione, appena accennati
        g = np.exp(-((rho[:, None] - q - .030 * fbm(cs, s, 2.4, 3)[None]) / .022) ** 2) * np.clip(.35 + .9 * fbm(cs, s + 9, 1.6, 2), 0, 1)[None]; H -= .14 * g.astype(np.float32); T *= 1 - .20 * g.astype(np.float32)
    bianco = lambda y, x: (lambda g: g / g.std())(sf(np.random.default_rng(int(y * 10)).normal(size=(M, A)).astype(np.float32), y, x)); grana = .5 * bianco(1.2, 1.1) + .7 * bianco(5, 2.2); T = np.clip(1.06 * T * (1 + .07 * grana + .16 * neb + .08 * neb2) + .035, 0, 1.3); H += .008 * gaussian_filter(grana, (5, 3), mode=('nearest', 'wrap'))
    # colore: grigio‑blu acciaio, fibre quasi bianche; melanina ambrata attorno al collaretto, a chiazze
    pt = np.array([0, .16, .34, .55, .78, 1.1]); pal = lambda cc: np.stack([np.interp(T, pt, np.array([esa(c) for c in cc])[:, i]) for i in range(3)], -1).astype(np.float32)
    C = pal(('#0d1a28', '#24425c', '#4d7898', '#83acc6', '#bad3e0', '#eef4f5')); C2 = pal(('#101d24', '#29474f', '#587f8b', '#93b4bc', '#c5d8da', '#f0f4f0')); f = np.clip(.28 + .55 * neb2, 0, 1)[..., None]; C = C * (1 - f) + C2 * f
    dc = rho[:, None] - coll[None]; amb = (np.exp(-((dc + .05) / .085) ** 2) * np.clip(.62 + .75 * neb + .25 * neb2, 0, 1) + .45 * np.exp(-((dc - .08) / .10) ** 2) * np.clip(.1 + 1.1 * neb2 + .4 * neb, 0, 1)) * (.75 + .25 * np.clip(1.4 * T, 0, 1)); amb = np.clip(amb, 0, 1)[..., None]
    Ca = pal(('#140b05', '#3f2612', '#7f5630', '#b38a58', '#d9bd90', '#f2e6cc')); C = C * (1 - .80 * amb) + Ca * .80 * amb
    for _ in range(7):          # nei minuscoli
        a, q, s = R(0, TAU), R(.45, .92), R(.006, .016); d = np.hypot(((th - a + np.pi) % TAU - np.pi)[None] * (.65 + q), rho[:, None] - q) + .006 * neb2 + .003 * grana; g = (.6 * (1 - ss(s * .3, s * 1.2, d)))[..., None]; C = C * (1 - g) + g * esa('#6d4a2a') * (.35 + T[..., None])
    lim = np.clip(ss(.74, 1.0, rho[:, None] + .035 * fbm(cs, 33, 9, 3)[None]), 0, 1)[..., None]; C = C * (1 - .80 * lim) + (esa('#16232e') * (.7 + .8 * T[..., None])) * .80 * lim
    o = (1 - ss(.012, .036, rho[:, None] + .008 * np.sin(th * 88 + 6 * fbm(cs, 41, 7, 2))[None] + .008 * fbm(cs, 42, 26, 2)[None]))[..., None]; C = C * (1 - o) + esa('#160b06') * (.5 + T[..., None]) * o; H = H * (1 - o[..., 0]) + .45 * o[..., 0]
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
    G = dict(orlo=orlo, N=N, C=C, alto=alto, n=n, z=q); R = radici(G); k = cKDTree(np.concatenate([a[:, :2] for a in R])); vic = np.zeros(len(V), np.float32); v = um > .01; vic[v] = np.exp(-(k.query(V[v, :2], workers=2)[0] / .020) ** 2)
    V = V.copy(); V[:, 2] += .012 * vic; mesh('pelle', V, griglia(m, n)[:, ::-1], mat_pelle(), {'umido': um, 'margine': u, 'alto': al, 'giro': gir, 'radice': vic}); return G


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
    phi, lid, zampe, d, dp, sopra = map(su, base); nb = lambda s, k: (lambda a: a / a.std())(gaussian_filter(np.random.default_rng(k).normal(size=(N, N)).astype(np.float32), s * u, mode='wrap', truncate=3))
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
    A = solco(lic(1.25, .10, 24, 1, 21)) * prof(26, 31); B1 = solco(lic(.95, .85, 13, 2, 17)) * prof(18, 32); B2 = solco(lic(.95, -.75, 13, 3, 17)) * prof(18, 33); F1 = solco(lic(.60, .35, 7, 4)) * prof(12, 34); F2 = solco(lic(.60, -.5, 6, 5)) * prof(12, 35)
    L = solco(lic(.85, .03, 34, 6, 35)) * prof(30, 36)
    H = -(.85 * A + .60 * B1 + .60 * B2) * (1 - .55 * lid) - .24 * (F1 + F2) - .85 * L * np.clip(lid + .6 * zampe, 0, 1)
    rete = np.clip(.5 * A + .4 * B1 + .4 * B2 + .25 * (F1 + F2) * (.6 + .6 * lid) + .5 * L * lid, 0, 1.4)
    # isole poligonali fra una linea e l'altra: cuscinetti appena bombati (Voronoi irregolare, più piccolo sulla palpebra)
    def isole(passo, k):
        q = np.random.default_rng(k); m = int(1080 / passo); g = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + q.uniform(-.48, .48, (m * m, 2)) + [.5, .5] * 1) * passo - 40; n = N // 2; c = (np.arange(n, dtype=np.float32) + .5) / n * 1000; wx, wy = (nube(passo * 1.3, k + 1)[::2, ::2] * passo * .34, nube(passo * 1.3, k + 2)[::2, ::2] * passo * .34); t = cKDTree(g); E = np.empty((n, n), np.float32)
        for i in range(0, n, 128): D = t.query(np.stack([c[None] * .86 + wx[i:i + 128] + 60, c[i:i + 128, None] * 1.0 + wy[i:i + 128]], -1).reshape(-1, 2), 2, workers=3)[0]; E[i:i + 128] = (D[:, 1] - D[:, 0]).reshape(-1, n)
        return zoom2(1 - np.exp(-E / (passo * .20)), N)
    I1, I2 = isole(8.5, 41), isole(4.6, 44); H += (.95 * I1 * (1 - .75 * lid) + .62 * I2 * (.45 + .25 * lid + .30 * lid * np.clip(nube(28, 48), -1, 1))) * prof(24, 47); rete = rete + .45 * (1 - I1) * (1 - .7 * lid) + .22 * (1 - I2) * (.4 + .4 * lid); del I1, I2
    # rughe sottili: poche, lunghe, lungo il contorno dell'occhio
    G = lic(4.2, 0, 85, 7, 21); R = np.exp(-(G / .13) ** 2) * np.clip(nube(45, 37) * .8 + .2, 0, 1.3) * np.clip(.95 * (1 - sopra) * np.exp(-((d - .85) / .75) ** 2) + 1.5 * zampe + .5 * sopra * np.exp(-((dp - .1) / .35) ** 2), 0, 1.4); H -= 1.6 * R; rete = rete + .5 * R
    del A, B1, B2, F1, F2, L, G
    H += .12 * nb(.45, 8) + .11 * nb(1.1, 10) + .17 * nb(2.6, 9) * (1 - .5 * lid) + .28 * nube(8, 38) + .8 * nube(22, 39)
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
    pori(4600, 1.2, 2.8, 1.0, .88, 51); pori(24000, .5, 1.15, .55, .45, 52); H -= 1.9 * po
    # --- colore
    esaf = lambda h: esa(h).astype(np.float32); C = np.empty((N, N, 3), np.float32); C[:] = esaf('#c8906c')
    def velo(m, col): nonlocal C; m = np.clip(m, 0, 1)[..., None]; C += (esaf(col) - C) * m
    n1, n2, n3, n4 = nube(90, 61), nube(30, 62), nube(9, 63), nube(3.2, 64); velo(.32 + .22 * n1, '#d5a27e'); velo(.12 + .13 * n2 + .09 * n3, '#c67d60'); velo(np.clip(n2 * .5 + nube(16, 65) * .6 - .45, 0, 1) * .30, '#a9694a'); velo(np.clip(-n4 - .2, 0, 1) * .10 + np.clip(-n3 - .5, 0, 1) * .10, '#e0b290')
    velo(.42 * np.exp(-d / .30) + .14 * np.exp(-d / 1.1), '#bb6a56'); velo(.26 * (1 - sopra) * np.exp(-((d - .75) / .55) ** 2) * (1 + .3 * n2), '#9a6470'); velo(.30 * sopra * lid * (1 + .3 * n2), '#c07a68'); velo(.40 * np.exp(-(dp / .16) ** 2) * sopra * ss(.0, .3, d), '#a45a43')
    velo(.32 * np.exp(-np.hypot(X0(N) + 3.75, (Y0(N) + .3) * .9) / .9), '#b0604f')      # canto interno, più rosso
    # veline azzurre sotto la pelle sottile e qualche capillare
    v = lic(9, .5, 60, 71, 17); velo(np.exp(-(v / .10) ** 2) * np.clip(nube(60, 72) - .1, 0, 1) * (.10 + .20 * lid), '#7c7a8c'); v = lic(3.0, .2, 30, 73, 15); velo(np.exp(-(v / .05) ** 2) * np.clip(nube(28, 74) - .9, 0, 1) * .35 * (.3 + lid), '#a83a34')
    q = np.random.default_rng(75); Q = np.r_[q.uniform(0, 1000, (150, 2)), q.normal((640, 780), (150, 90), (60, 2))]      # efelidi
    for x, y in Q:
        a = q.uniform(1.6, 5.0); f = q.uniform(.10, .32); w = int(a * 3 * u); iy, ix = int(y * u), int(x * u)
        if min(ix, iy) < w or max(ix, iy) > N - w - 1: continue
        k = np.arange(-w, w + 1) / u; b = n4[iy - w:iy + w + 1, ix - w:ix + w + 1]; m = f * np.exp(-((k[None] ** 2 + k[:, None] ** 2 * q.uniform(.7, 1.4)) / a ** 2) ** 1.4 * (1 + .30 * np.clip(b, -1.5, 1.5))); C[iy - w:iy + w + 1, ix - w:ix + w + 1] += (esaf('#8a5232') - C[iy - w:iy + w + 1, ix - w:ix + w + 1]) * m[..., None]
    velo(.24 * np.clip(rete, 0, 1.3) * (.8 + .3 * n3), '#a8644a'); velo(.40 * po, '#8a4a34'); velo(.13 * np.clip(H * .4 + .1, 0, 1), '#ecc3a0'); C *= (1 + .035 * nb(.7, 81) + .03 * nb(2.2, 82))[..., None]
    return H, np.clip(C, 0, 1) ** (1 / 2.2)
def X0(N): return np.broadcast_to(((np.arange(N, dtype=np.float32) + .5) / N * 10 - 5)[None], (N, N))
def Y0(N): return -X0(N).T


def mat_pelle():
    k = Nodi('pelle', sss=.55, sss_radius=(1, .36, .20), sss_scale=.11); p = k.pos(); um, u, al, gir, rad = (k.attr(a) for a in ('umido', 'margine', 'alto', 'giro', 'radice'))
    (ih, ic), lim = immagine_file('pelle', pelle_mappe, 5120, 3); q = k.vadd(k.scala(p, (.1, .1, 0)), (.5, .5, 0)); h = k.img(ih, q, 'Linear', 'EXTEND'); c = k.img(ic, q, 'Linear', 'EXTEND'); asc = k.math('SUBTRACT', 1, um)
    # bordo palpebrale: mucosa rosa, venuzze, orifizi delle ghiandole in fila (chiari e unti), linea grigia
    gv = k.n('CombineXYZ', {0: k.mul(gir, 1.0), 1: k.mul(u, .35)}).outputs[0]; orif = k.mul(k.rng(k.voro(k.n('CombineXYZ', {0: k.mul(gir, 15), 1: k.mul(u, 1.2), 2: 3.3}).outputs[0], 1, rnd=.55), .06, .16, 1, 0, True), k.mul(k.rng(u, .30, .42), k.rng(u, .70, .58)))
    mu = k.mix(k.noise(p, 7, 5, .65), '#c47d6d', '#d9a592'); mu = k.mix(k.rng(k.noise(k.n('CombineXYZ', {0: k.mul(gir, 60), 1: k.mul(u, 1.5)}).outputs[0], 1, 3), .54, .66, 0, .30), mu, '#b0483e'); mu = k.mix(k.rng(u, .45, .0, 0, .55), mu, '#c4705f'); mu = k.mix(k.mul(k.rng(k.noise(p, 19, 5, .7), .40, .68), .55), mu, '#b9604f'); mu = k.mix(k.mul(orif, .85), mu, '#f0dcb8'); mu = k.mix(k.mul(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', u, .52)), .06, 0, 0, .25), 1), mu, '#a87a78')
    c = k.mix(k.mul(um, k.rng(u, 1.0, .45, .30, 1)), c, mu); c = k.mix(k.mul(rad, .45), c, '#6e3a28')
    ruv = k.add(k.rng(k.noise(p, 1.6, 4), .3, .7, .35, .50), k.rng(h, .35, .75, .05, -.05)); ruv = k.n('Mix', {0: um, 2: ruv, 3: k.add(k.rng(u, .15, .8, .14, .40), k.rng(k.noise(p, 24, 3), .3, .7, -.05, .08))}).outputs[0]
    amp = (lim[0][1] - lim[0][0]) / 100; b1 = k.bump(k.mul(h, k.math('MAXIMUM', asc, k.rng(u, .35, .85))), 1, amp * .65); b2 = k.bump(k.add(k.mul(k.noise(p, 16, 5, .65), 1.2), k.mul(orif, .5)), k.mul(um, .7), .016, b1)
    k.bsdf(Base_Color=c, Roughness=ruv, Specular_IOR_Level=.5, Normal=b2, Coat_Weight=k.mul(um, k.rng(u, .7, .2, 0, .4)), Coat_Roughness=.08); return k.m


# ================================================================ bulbo: sclera con capillari, cornea, iride
def vene(seme=9, px=3000, R=3.7):
    """Capillari della congiuntiva: rami tortuosi che partono dai canti e si assottigliano verso l'iride."""
    from PIL import ImageDraw
    r = np.random.default_rng(seme); strati = []
    for prof, (nn, w0, sf, inten) in enumerate(((34, 11, 9, .50), (80, 5.5, 1.8, .85), (90, 2.4, .8, .80))):
        im = Image.new('L', (px, px), 0); d = ImageDraw.Draw(im)
        def ramo(x, y, a, w, liv):
            n = int(r.uniform(60, 170) / (1 + .5 * liv)); cur = 0; ww = w
            for i in range(n):
                cur = .86 * cur + r.normal(0, .11); a2 = math.atan2(-y, -x); a += cur * .5 + .030 * math.sin(a2 - a); st = R * .0065; x2, y2 = x + st * math.cos(a), y + st * math.sin(a)
                if math.hypot(x2, y2) < 1.52 + .25 * r.random(): break
                d.line([((x / R + 1) * px / 2, (1 - y / R) * px / 2), ((x2 / R + 1) * px / 2, (1 - y2 / R) * px / 2)], fill=int(255 * min(1, (.35 + ww / w0) * r.uniform(.75, 1))), width=max(1, round(ww))); x, y = x2, y2; ww = max(1, w * (1 - i / n * .75))
                if r.random() < .030 and liv < 3: ramo(x, y, a + r.choice([-1, 1]) * r.uniform(.3, .9), ww * .7, liv + 1)
        for _ in range(nn):
            lato = r.choice([0, math.pi]); a = lato + r.normal(0, .45); rr = r.uniform(2.6, 3.6); ramo(rr * math.cos(a), rr * math.sin(a), a + math.pi + r.normal(0, .6), w0 * r.uniform(.5, 1), 0)
        strati.append(gaussian_filter(np.asarray(im, np.float32) / 255, sf) * inten)
    a = np.clip(np.maximum.reduce(strati), 0, 1); a[0, 0] = 1; a[0, 1] = 0; return a


# v = versione: aumentarla se si modifica iride(), altrimenti resta in uso la mappa salvata in ZL_OUT
def iride_file(v): C, H = iride(); return C[::-1], H[::-1]


def ombra(W):
    """Ombra di contatto delle palpebre e delle ciglia sul bulbo."""
    a, b = Linea(SOPRA)(W)[0], Linea(SOTTO)(W)[0]; return (.50 * np.exp(-np.clip(-a, 0, 9) / .20) + .16 * np.exp(-np.clip(-a, 0, 9) / .55) + .22 * np.exp(-np.clip(b, 0, 9) / .10)).clip(0, .8)


def bulbo(r):
    # --- superficie esterna: vetro della cornea che sfuma nella sclera
    rg = np.r_[0.0005, np.linspace(.03, 1.2, 40), np.linspace(1.22, 1.62, 40), np.linspace(1.65, 3.9, 110)]; th = np.arange(720) / 720 * TAU; X = (rg[:, None] * np.cos(th)).ravel(); Y = (rg[:, None] * np.sin(th)).ravel(); q = np.hypot(X, Y)
    Z = profilo_bulbo(q); W = np.c_[X, Y]; Z = Z + ss(1.5, 2.0, q) * (.012 * fbm(W, 11, 3.0, 3) + .0025 * fbm(W, 12, 14, 3))
    # plica semilunare e caruncola carnosa, sul canto interno (a sinistra)
    pl = np.exp(-((np.hypot(X + 1.55, (Y + .15) * .9) - 1.05) / .085) ** 2) * ss(-2.25, -2.5, X) * np.exp(-((Y + .22) / .34) ** 2); e = np.hypot((X + 3.02 + .05 * fbm(W, 8, 5, 2)) / .37, (Y + .27 - .12 * (X + 3.0) + .03 * fbm(W, 9, 5, 2)) / .20); ca = np.exp(-e ** 2.6); bern = fbm(W, 5, 11, 3); Z += .11 * pl + ca * (.21 + .060 * bern + .024 * fbm(W, 6, 30, 2))
    k = Nodi('sclera', rough=.10, sss=1, sss_radius=(1, .5, .35), sss_scale=.10, coat=.7); p = k.pos(); (iv,), _ = immagine_file('vene', vene, 9); ve = k.img(iv, k.vadd(k.scala(p, (1 / 7.4, 1 / 7.4, 0)), (.5, .5, 0)), 'Linear', 'EXTEND'); car, pli = k.attr('car'), k.attr('plica')
    sx = k.n('SeparateXYZ', {0: p}); rad = k.n('VectorMath', {0: k.scala(p, (1, 1, 0))}, operation='LENGTH').outputs['Value']; bo = k.add(rad, k.mul(k.math('SUBTRACT', k.noise(p, 3.5, 4), .5), .11))
    c = k.mix(k.noise(p, 1.4, 4), '#d9cdc2', '#ebe3d9'); c = k.mix(k.rng(rad, 1.42, 1.95, .45, 0), c, '#b4bdc1'); c = k.mix(k.rng(rad, 1.9, 3.2, 0, .62), c, '#d6a08c'); c = k.mix(k.mul(k.rng(k.noise(p, 5, 5, .7), .42, .75), .30), c, '#d3937f'); c = k.mix(k.rng(k.noise(p, 2.2, 5, .6), .55, .75, 0, .20), c, '#d8c79a')
    c = k.mix(k.math('MINIMUM', k.mul(ve, 1.5), .9), c, '#a62f28'); c = k.mix(k.rng(sx.outputs[0], -2.40, -2.95, 0, .80), c, k.mix(k.noise(p, 8, 4), '#c0645a', '#d98d80')); c = k.mix(k.mul(pli, .6), c, '#cf7a70'); c = k.mix(k.rng(car, .0, .6, 0, .85), c, k.mix(k.rng(k.noise(p, 12, 5, .65), .30, .70), '#c4685b', '#e2a593')); c = k.mix(k.rng(bo, 1.54, 1.34, 0, .88, True), c, '#4c5d66')
    c = k.mix(k.attr('ombra'), c, '#4a2c26'); k.bsdf(Base_Color=c, Normal=k.bump(k.add(k.mul(ve, .6), k.mul(k.noise(p, 26, 3), .25), k.mul(k.mul(k.noise(p, 34, 4), car), 1.6)), .25, .012))
    g = k.n('BsdfGlass', {'Color': '#ffffff', 'Roughness': 0.0, 'IOR': 1.376}); g = k.vetro(g.outputs[0], '#f4f7f8'); mm = k.shader(k.n('MixShader', {0: k.rng(bo, 1.27, 1.47, 0, 1, True), 1: g, 2: k.b.outputs[0]}).outputs[0]); mesh('bulbo', np.c_[X, Y, Z], griglia(len(rg), 720), mm, {'car': ca, 'plica': pl, 'ombra': ombra(W)})
    # --- iride con rilievo reale
    (im, ih), lim = immagine_file('iride', iride_file, 1); H = np.asarray(Image.open(bpy.path.abspath(ih.filepath)), np.float32)[::-1] / 65535 * (lim[1][1] - lim[1][0]) + lim[1][0]; na, nr = 2049, 300; a = np.linspace(0, TAU, na); q = np.linspace(0, 1, nr) ** .9; Rg = .575 + (1.46 - .575) * q
    hs = gaussian_filter(H, (3, 3), mode=('nearest', 'wrap')); hh = hs[np.minimum((q * 1023).astype(int), 1023)][:, (np.linspace(0, 8191, na)).astype(int) % 8192]; hh[:, -1] = hh[:, 0]
    z = (-.40 + .055 * np.sin(np.pi * np.clip(q * 1.1, 0, 1)))[:, None] + .075 * hh - (.10 * np.exp(-q / .012))[:, None]
    V = np.stack([Rg[:, None] * np.cos(a), Rg[:, None] * np.sin(a), z], -1).reshape(-1, 3); uv = np.stack([np.broadcast_to(a / TAU, (nr, na)), np.broadcast_to(q[:, None], (nr, na))], -1).reshape(-1, 2)
    k = Nodi('iride', rough=.45, sss=.20, sss_radius=(.6, .8, 1), sss_scale=.02); u = k.uv(); k.bsdf(Base_Color=k.mix(k.attr('ombra'), k.n('HueSaturation', {'Color': k.img(im, u, 'Linear', 'EXTEND'), 'Saturation': .92, 'Value': 1.22}).outputs[0], '#05080c'), Specular_IOR_Level=.18, Normal=k.bump(k.img(ih, u, 'Linear', 'EXTEND'), .55, .075 * (lim[1][1] - lim[1][0]))); mesh('iride', V, griglia(nr, na, False), k.m, {'ombra': ombra(V[:, :2])}, uv=uv)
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
    C, N = G['orlo'], G['N']; mh = Nodi('ciglia', rough=.32); rn = mh.n('HairInfo').outputs['Random']; mh.bsdf(Base_Color=mh.mix(mh.attr('t'), mh.mix(rn, '#0c0705', '#1d100a'), mh.mix(rn, '#22130b', '#4a2c19')), Specular_IOR_Level=.6, Coat_Weight=.2)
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
    """Menisco lacrimale: filo d'acqua lungo la palpebra inferiore."""
    C, N, al = G['C'], G['N'], G['alto']; i = np.where(al < .35)[0]; P = C[i][4:-4]; Nn = N[i][4:-4]; n = len(P); f = np.linspace(0, 1, n); R = .040 * (ss(0, .06, f) * (1 - ss(.94, 1, f)) * .85 + .15) * (1 + .22 * fbm(f[:, None] * 9, 2, 1, 3)); P = P + Nn * .012; r = np.hypot(*P.T); z = profilo_bulbo(r) + .012
    a = np.arange(12) / 12 * TAU; V = np.stack([P[:, 0, None] + R[:, None] * np.cos(a) * Nn[:, 0, None], P[:, 1, None] + R[:, None] * np.cos(a) * Nn[:, 1, None], z[:, None] + .8 * R[:, None] * np.sin(a)], -1).reshape(-1, 3)
    k = Nodi('lacrima'); mesh('lacrima', V, griglia(n, 12), k.shader(k.vetro(k.n('BsdfGlass', {'Roughness': .0, 'IOR': 1.336}).outputs[0])))


# ================================================================ luce: una finestra vera, in alto a sinistra, che si riflette nella cornea
def finestra(centro, largo, alto, forza, riflesso):
    """Pannello luminoso con cielo, alberi e telaio. `forza` illumina la scena; `riflesso` è quanto si vede specchiato nella cornea (raggi singolari)."""
    from mathutils import Vector, Matrix
    w, h = 576, 768; Y, X = np.mgrid[0:h, 0:w]; u, v = X / w, Y / h; q = np.stack([u * 3, v * 4], -1); nub = np.clip(.5 + .55 * fbm(q * [1, 1.6], 2, 1.9, 6, .55), 0, 1)
    cielo = np.stack([.20 + .20 * (1 - v) + .75 * nub, .34 + .20 * (1 - v) + .60 * nub, .62 + .10 * (1 - v) + .38 * nub], -1) * (.55 + .55 * v)[..., None]
    prof = .15 + .05 * fbm(np.stack([u * 5, 0 * u], -1), 3, 3, 6, .7) + .20 * np.exp(-((u - .80) / .13) ** 2) + .10 * np.exp(-((u - .15) / .12) ** 2); alb = ss(.012, -.012, v - prof - .02 * fbm(q, 6, 40, 3))[..., None]; cielo = cielo * (1 - alb) + np.array([.030, .038, .030]) * np.clip(1 + .5 * fbm(q, 5, 26, 3), .1, 2)[..., None] * alb
    tel = np.minimum.reduce([np.abs(u - .5) * w / 9, np.abs(v - .60) * h / 7, np.minimum(u, 1 - u) * w / 16, np.minimum(v, 1 - v) * h / 16]); cielo = gaussian_filter(cielo * (tel > 1)[..., None], (3.5, 3.5, 0))
    k = Nodi('finestra'); lp = k.n('LightPath').outputs['Is Singular Ray']; e = k.n('Emission', {0: k.img(immagine('finestra', cielo.clip(0, 2), True), k.uv(), 'Linear', 'EXTEND'), 1: k.n('Mix', {0: lp, 2: forza, 3: riflesso}).outputs[0]}); m = k.shader(e.outputs[0]); m.cycles.emission_sampling = 'FRONT_BACK'
    o = mesh('finestra', np.array([[-largo, -alto, 0], [largo, -alto, 0], [largo, alto, 0], [-largo, alto, 0]]) / 2, np.array([[0, 1, 2, 3]]), m, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); o.visible_camera = False
    # orientata in modo che il suo riflesso sulla cornea (specchio convesso) appaia quasi diritto
    d = Vector(centro).normalized(); a = d.orthogonal().normalized(); b = d.cross(a); nn = lambda e: (Vector((d + e).normalized()) + Vector((0, 0, 1))).normalized(); da, db = (nn(a * .01) - nn(a * 0)), (nn(b * .01) - nn(b * 0)); det = da.x * db.y - da.y * db.x; t = math.radians(97); ca, cb = (math.cos(t) * db.y - math.sin(t) * db.x) / det, (math.sin(t) * da.x - math.cos(t) * da.y) / det
    su = (a * ca + b * cb).normalized(); de = su.cross(d).normalized(); o.matrix_world = Matrix.Translation(centro) @ Matrix((de, su, d)).transposed().to_4x4()


def build():
    s = zl.reset(22); s.cycles.transparent_max_bounces = 24; s.cycles.adaptive_threshold = .02; s.cycles_curves.shape = 'THICK'; r = np.random.default_rng(22)
    zl.world_color('#8d96a3', .42); s.view_settings.exposure = .26
    R = []; radici = lambda G: R.extend(radici_ciglia(G)) or R
    bulbo(r); G = pelle(radici); lacrima(G); ciglia(r, G, R); sopracciglio(r, G); peluria(r, G)
    finestra((-7.4, 7.6, 7.2), 7.6, 9.6, 46, 22)
    # luci di riempimento, radenti: danno rilievo e lucentezza alla pelle, ma non si specchiano nell'occhio (light linking)
    pelle_sola = bpy.data.collections.new('senza_occhio'); [pelle_sola.objects.link(o) for o in bpy.data.objects if o.name.split('.')[0] in ('bulbo', 'lacrima')]
    for o in pelle_sola.collection_objects: o.light_linking.link_state = 'EXCLUDE'
    zl.area((10.5, 3.5, 5.2), size=6, power=820, color=(1, .87, .76)).light_linking.receiver_collection = pelle_sola; zl.area((-1, -11, 7), size=7, power=200, color=(1, .84, .74)).visible_glossy = False
    zl.area((9, 2, 9), size=8, power=170, color=(1, .87, .76)).visible_glossy = False
    zl.camera()


if __name__ == '__main__': zl.main(22, build, details=[(500, 500, 240)])
