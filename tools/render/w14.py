"""14 — Corpo umano: un adulto (27 anni) vestito, sdraiato sul prato, fotografato dall'alto.
Base anatomica MakeHuman (CC0, $ZL_TEX/human): morph + rig in numpy, stoffa simulata, capelli/sopracciglia/ciglia/barba ed erba filo per filo."""
import bpy, math, os, json, gzip, sys
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import zl
from zl import lin

H = os.path.join(zl.TEX, 'human'); TAU = 2 * np.pi
SOLO = [q for q in os.environ.get('W14', '').split(',') if q]          # per le prove: costruisce solo alcune parti
def parte(n): return not SOLO or n in SOLO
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
    if uv is not None: me.uv_layers.new(name='UV').data.foreach_set('uv', (np.asarray(uv, np.float32) if len(uv) == len(loops) else np.asarray(uv, np.float32)[loops]).ravel())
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


# ================================================================ corpo: morph + scheletro (unità MakeHuman = decimetri)
MORPH = {'caucasian-male-young': .93, 'caucasian-male-old': .07, 'universal-male-young-averagemuscle-minweight': .15, 'universal-male-young-maxmuscle-averageweight': .30,
         'male-young-averagemuscle-averageweight-idealproportions': .6, 'male-young-averagemuscle-averageweight-maxheight': .1,
         # lineamenti: un viso qualsiasi, non quello di serie
         'head-rectangular': .25, 'head-oval': .30, 'chin-jaw-drop-incr': .15, 'chin-width-incr': .2, 'nose-hump-incr': .25, 'nose-scale-vert-incr': .15, 'nose-point-width-decr': .2, 'nose-width2-decr': .15,
         'mouth-scale-horiz-incr': .25, 'mouth-upperlip-volume-decr': .15, 'l-eye-eyefold-down': .3, 'r-eye-eyefold-down': .3, 'l-ear-wing-decr': .3, 'r-ear-wing-decr': .3, 'l-cheek-bones-incr': .25, 'r-cheek-bones-incr': .25,
         # espressione: sorriso leggero, palpebre rilassate
         'mouth-corner-puller': .42, 'mouth-retraction': .10, 'eye-left-slit': .16, 'eye-right-slit': .18, 'mouth-dimples-in': .3, 'mouth-laugh-lines-in': .12}


class Base:
    """Maglia di base MakeHuman: vertici, facce del corpo con UV, gruppi, pesi dello scheletro."""
    def __init__(s):
        V, T, F, G, g = [], [], [], {}, None
        for l in open(os.path.join(H, 'base.obj')):
            if l.startswith('v '): V.append(l.split()[1:4])
            elif l.startswith('vt '): T.append(l.split()[1:3])
            elif l.startswith('g '): g = l.split()[1]
            elif l.startswith('f '): q = [tuple(int(x) - 1 for x in t.split('/')[:2]) for t in l.split()[1:]]; G.setdefault(g, set()).update(a for a, _ in q); (F.append(q) if g == 'body' else None)
        s.V = np.array(V, float); s.T = np.array(T, float); s.G = {k: np.array(sorted(v)) for k, v in G.items()}; F = np.array([q if len(q) == 4 else q + q[-1:] for q in F]); s.F, s.FT = F[..., 0], F[..., 1]
        for k, w in MORPH.items(): s.morph(k, w)
        s.rig = json.load(open(os.path.join(H, 'rig.default.json'))); W = json.load(open(os.path.join(H, 'weights.default.json')))['weights']; s.ossa = list(s.rig); s.ib = {b: i for i, b in enumerate(s.ossa)}
        s.W = np.zeros((len(s.V), len(s.ossa)), np.float32)
        for b, L in W.items(): L = np.array(L, float).reshape(-1, 2); s.W[L[:, 0].astype(int), s.ib[b]] = L[:, 1]
        s.W /= s.W.sum(1, keepdims=True); s.J = {b: s.punta(r['head']) for b, r in s.rig.items()}; s.C = {b: s.punta(r['tail']) for b, r in s.rig.items()}
        s.M = {}; s.R = {}
    def morph(s, nome, w):
        d = np.loadtxt(gzip.open(os.path.join(H, 'targets', nome + '.target.gz')), ndmin=2, comments=('#', '"')); s.V[d[:, 0].astype(int)] += w * d[:, 1:]
    def punta(s, q):
        if q['strategy'] == 'CUBE': return s.V[s.G[q['cube_name']]].mean(0)
        if q['strategy'] == 'VERTEX': return s.V[q['vertex_index']]
        return s.V[q['vertex_indices']].mean(0)
    # --- posa: R[b] = rotazione globale desiderata in più rispetto al genitore, attorno alla testa dell'osso
    def ruota(s, b, R): s.R[b] = R @ s.R.get(b, np.eye(3))
    def catena(s):
        s.M = {}
        def f(b):
            if b in s.M: return s.M[b]
            p = s.rig[b]['parent']; A = f(p) if p else np.eye(4); L = np.eye(4); L[:3, :3] = s.R.get(b, np.eye(3)); L[:3, 3] = s.J[b] - L[:3, :3] @ s.J[b]; s.M[b] = A @ L; return s.M[b]
        for b in s.ossa: f(b)
    def dove(s, b, coda=False): p = s.C[b] if coda else s.J[b]; return s.M[b][:3, :3] @ p + s.M[b][:3, 3]
    def punta_a(s, b, fine, d, giro=0.0):
        """Orienta l'osso b in modo che il segmento b→fine (testa di un altro osso) punti lungo d; giro = torsione in gradi attorno a d."""
        s.catena(); p = s.rig[b]['parent']; Rp = s.M[p][:3, :3]; u = Rp @ s.R.get(b, np.eye(3)) @ (s.J[fine] - s.J[b]); Q = asse(d, giro) @ fra(u, d); s.R[b] = Rp.T @ Q @ Rp @ s.R.get(b, np.eye(3))
    def torci(s, b, gradi):
        """Torsione attorno all'asse dell'osso stesso."""
        s.R[b] = s.R.get(b, np.eye(3)) @ asse(s.C[b] - s.J[b], gradi)
    def posa(s, V, W): s.catena(); M = np.stack([s.M[b] for b in s.ossa]); A = np.einsum('vb,bij->vij', W, M); return np.einsum('vij,vj->vi', A[:, :3, :3], V) + A[:, :3, 3]
    def proxy(s, nome, corpo=None):
        """Abito MakeHuman: vertici appoggiati ai triangoli del corpo. Ritorna V, W, facce, indici uv, uv."""
        c = json.load(open(os.path.join(H, nome + '.json'))); i = np.array(c['ref_vIdxs']); w = np.array(c['weights']); o = np.array(c['offsets']); f = np.array(c['faces']).reshape(-1, 10); assert (f[:, 0] == 11).all()
        return (s.V[i] * w[..., None]).sum(1) + o, (s.W[i] * w[..., None]).sum(1).astype(np.float32), f[:, 1:5], f[:, 6:10], np.array(c['uvs'][0]).reshape(-1, 2)


def asse(d, g):
    d = np.asarray(d, float) / np.linalg.norm(d); a = math.radians(g); K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
def fra(a, b):
    """Rotazione minima che porta a su b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b); v = np.cross(a, b); n = np.linalg.norm(v); return np.eye(3) if n < 1e-9 else asse(v, math.degrees(math.atan2(n, a @ b)))
def dirz(az, z):
    """Direzione nel piano dell'immagine (az in gradi, 0 = destra, 90 = alto) con pendenza z verso la camera."""
    a = math.radians(az); return np.array([math.cos(a), math.sin(a), z])


def posa_sdraiato(b, t=1.0):
    """Sdraiato sulla schiena: braccia aperte sull'erba, palmi in su, dita morbide, gambe un po' divaricate con le punte in fuori. t = 0 → posa di partenza."""
    X, Y, Z = np.eye(3); b.R = {}
    def m(a, c): d = np.asarray(a, float); d = d / np.linalg.norm(d); c = np.asarray(c, float); c = c / np.linalg.norm(c); r = d * (1 - t) + c * t; return r / np.linalg.norm(r)
    for o, g in (('spine04', -3), ('spine02', 2), ('spine01', 2), ('neck01', -7), ('neck02', -3), ('neck03', 2), ('head', 9)): b.ruota(o, asse(X, g * t))      # schiena distesa, nuca a terra
    b.ruota('head', asse(Y, 5 * t)); b.ruota('neck02', asse(Z, -3 * t)); b.ruota('spine03', asse(Z, 2 * t)); b.ruota('spine01', asse(Z, -2 * t))
    for l, sg, az1, az2, z1, z2, tw in (('.R', -1, 205, 194, -.17, -.05, 1), ('.L', 1, -8, 40, -.17, -.05, 1)):
        c = az1 if sg > 0 else 180 - az1      # elevazione rispetto all'orizzontale
        b.ruota('clavicle' + l, asse(Z, sg * t * (10 + .18 * c))); b.ruota('shoulder01' + l, asse(Z, sg * t * (4 + .12 * c)))
        u = b.J['lowerarm01' + l] - b.J['upperarm01' + l]; b.punta_a('upperarm01' + l, 'lowerarm01' + l, m(u, dirz(az1, z1)), sg * 18 * t); b.torci('upperarm02' + l, 0)
        b.catena(); u = b.J['wrist' + l] - b.J['lowerarm01' + l]; b.punta_a('lowerarm01' + l, 'wrist' + l, m(b.M['upperarm02' + l][:3, :3] @ u, dirz(az2, z2)))
    for l, sg, az, est in (('.R', -1, -97, -26), ('.L', 1, -81, -34)):
        u = b.J['foot' + l] - b.J['upperleg01' + l]; b.punta_a('upperleg01' + l, 'foot' + l, m(u, dirz(az, .012)), sg * est * t); b.ruota('lowerleg01' + l, asse(X, 3 * t)); b.ruota('foot' + l, asse(X, 12 * t))
    b.catena(); return b


def mani(b, t=1.0):
    """Palmo verso il cielo e dita rilassate, più chiuse verso il mignolo."""
    for l, sg, incl in (('.R', -1, 20), ('.L', 1, -14)):
        b.catena(); w = b.dove('wrist' + l); n = np.cross(b.dove('finger2-1' + l) - w, b.dove('finger5-1' + l) - w) * -sg; ax = w - b.dove('lowerarm01' + l); ax /= np.linalg.norm(ax)
        q = asse([0, 1, 0], incl) @ np.array([0, 0, 1.0]); n = n - ax * (n @ ax); q = q - ax * (q @ ax); g = math.degrees(math.atan2(np.cross(n, q) @ ax, n @ q)); g = g if abs(g) < 178 else abs(g) * sg
        print(l, 'torsione', round(g)); b.torci('lowerarm01' + l, .12 * g * t); b.torci('lowerarm02' + l, .43 * g * t); b.torci('wrist' + l, .45 * g * t)
        nr = np.cross(b.J['finger2-1' + l] - b.J['wrist' + l], b.J['finger5-1' + l] - b.J['wrist' + l]) * -sg          # normale del palmo a riposo
        for k, c in ((2, (16, 22, 14)), (3, (22, 27, 17)), (4, (27, 31, 19)), (5, (30, 32, 20))):
            b.ruota(f'finger{k}-1{l}', asse(nr, {2: -5, 3: 0, 4: 5, 5: 11}[k] * -sg * t))
            for j in (1, 2, 3):
                o = f'finger{k}-{j}{l}'; d = b.C[o] - b.J[o]; b.ruota(o, asse(np.cross(d, nr), c[j - 1] * t * (1.15 if sg < 0 else .75)))
        b.ruota(f'finger1-2{l}', asse(np.cross(b.C['finger1-2' + l] - b.J['finger1-2' + l], nr), 12 * t)); b.ruota(f'finger1-3{l}', asse(np.cross(b.C['finger1-3' + l] - b.J['finger1-3' + l], nr), 16 * t))
    b.catena(); return b


# ================================================================ dalla posa alla scena
D = 18.0; PUP = (528.0, 245.5); SC = .358; GIRO = 1.0          # camera a 18 unità (≈ 4,8 m), pupilla del portale, unità Blender per decimetro, corpo appena in diagonale


class Scena:
    """Trasformazione rigida decimetri → unità Blender: la pupilla sinistra (a destra nella foto) cade esattamente sul portale."""
    def __init__(s, b):
        s.b = b; s.Rz = asse([0, 0, 1], GIRO); s.t = np.zeros(3); V = s(b.posa(b.V[:13380], b.W[:13380])); s.t[2] = .02 - np.percentile(V[b.V[:13380, 1] > 0][:, 2], .5)
        o = b.V[b.G['helper-l-eye']]; c = (o.min(0) + o.max(0)) / 2; p = c + [0, 0, (o[:, 2].max() - c[2])]; w = b.W[b.G['helper-l-eye'][:1]]; q = s(b.posa(p[None], w))[0]
        k = (D - q[2]) / D; s.t[:2] = np.array([(PUP[0] - 500) / 100, (500 - PUP[1]) / 100]) * k - q[:2]; s.pupilla = q + [s.t[0], s.t[1], 0]
    def __call__(s, V): return V @ s.Rz.T * SC + s.t


def persona(t=1.0): b = Base(); posa_sdraiato(b, t); mani(b, t); return b, Scena(b)


def visibili(b, F):
    """Facce della pelle che restano scoperte: testa e collo, braccia fuori dalle maniche, gambe sotto l'orlo dei pantaloncini, fino al calzino."""
    c = b.V[F].mean(1); x = np.abs(c[:, 0]); w = lambda *n: sum(b.W[F, b.ib[o]].mean(1) for q in n for o in b.ossa if o.startswith(q)); bra = w('lowerarm', 'wrist', 'metacarpal', 'finger'); om = b.J['upperarm01.L']; go = b.J['lowerarm01.L']; q = np.stack([x, c[:, 1]], 1); d = (go - om)[:2]; u = ((q - om[:2]) @ d) / (d @ d)
    return (c[:, 1] > b.J['neck01'][1] - .55) & (x < 1.3) | (bra > .4) | (u > .45) & (x > 2.0) & (c[:, 1] > .8) | (c[:, 1] < -2.0) & (c[:, 1] > -7.6)


# ================================================================ abiti: maglia di base + simulazione della stoffa
def dividi(V, F, L=(), C=(), n=1):
    """Suddivisione di quadrilateri: V e gli attributi per vertice L; C = attributi per angolo di faccia (f,4,k)."""
    for _ in range(n):
        E = np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1); u, inv = np.unique(E[:, 0] * 10 ** 7 + E[:, 1], return_inverse=True); a, b = u // 10 ** 7, u % 10 ** 7; nv, nf = len(V), len(F); e = nv + inv.reshape(4, nf).T; c = nv + len(u) + np.arange(nf)
        g = lambda A: np.concatenate([A, (A[a] + A[b]) / 2, A[F].mean(1)]); V = g(V); L = [g(A) for A in L]
        C = [np.stack([np.stack([q[:, i], (q[:, i] + q[:, (i + 1) % 4]) / 2, q.mean(1), (q[:, i] + q[:, i - 1]) / 2], 1) for i in range(4)], 1).reshape(-1, 4, q.shape[2]) for q in C]
        F = np.stack([np.stack([F[:, i], e[:, i], c, e[:, i - 1]], 1) for i in range(4)], 1).reshape(-1, 4)
    return V, F, list(L), list(C)


def spigoli(F): return np.unique(np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
def bordo(F):
    E = np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1); u, n = np.unique(E, axis=0, return_counts=True); return u[n == 1]
def liscia(V, F, k=1, fermi=None, q=.5):
    E = spigoli(F); n = np.bincount(E.ravel(), minlength=len(V)).astype(float)[:, None]
    for _ in range(k):
        S = np.zeros_like(V); np.add.at(S, E[:, 0], V[E[:, 1]]); np.add.at(S, E[:, 1], V[E[:, 0]]); W = V + q * (S / np.maximum(n, 1) - V); W[n[:, 0] == 0] = V[n[:, 0] == 0]; V = W if fermi is None else np.where(fermi[:, None], V, W)
    return V
def normali(V, F): N = np.zeros_like(V); n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); [np.add.at(N, F[:, i], n) for i in range(4)]; return N / np.maximum(np.linalg.norm(N, axis=1)[:, None], 1e-9)
def compatta(F, *A): u, i = np.unique(F, return_inverse=True); return [i.reshape(F.shape)] + [a[u] for a in A]
def fuori(V, B, NB, gioco):
    """Spinge i punti fuori dal corpo di almeno `gioco`."""
    k = cKDTree(B)
    for _ in range(4): d, i = k.query(V, k=6); n = NB[i].mean(1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; h = ((V[:, None] - B[i]) * NB[i]).sum(2).mean(1); V = V + n * np.maximum(gioco - h, 0)[:, None]
    return V


def cartamodello(b):
    """Maglietta e pantaloncini a riposo (decimetri): V, W, F, uv per angolo, isola (0 dietro, 1 davanti, 2-3 maniche) per faccia."""
    V, W, F, FT, uv = b.proxy('male_casualsuit06'); lato = V[:, 0] > 0; pant = np.zeros(len(V), bool); E = spigoli(F); lab = np.arange(len(V))
    for _ in range(200):
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]]); l2 = lab.copy(); np.minimum.at(l2, E[:, 0], m); np.minimum.at(l2, E[:, 1], m)
        if (l2 == lab).all(): break
        lab = l2
    mag = lab == lab[np.argmax(V[:, 1])]; fm = mag[F[:, 0]]; u = uv[FT].mean(1); isola = np.where(u[:, 1] > .58, np.where(u[:, 0] < .37, 1, np.where(u[:, 0] < .69, 0, np.where(V[F].mean(1)[:, 0] > 0, 2, 3))), 4 + (V[F].mean(1)[:, 0] > 0))
    B = b.V[:13380]; NB = normali(B, b.F); out = []
    for quale in (0, 1):
        k = fm if quale == 0 else ~fm; f, v, w = compatta(F[k], V, W); c = uv[FT[k]]; isv = isola[k]; v, f, (w,), (c, iso) = dividi(v, f, [w], [c, np.repeat(isv[:, None], 4, 1)[..., None].astype(float)], 2 if quale == 0 else 3); bo = np.unique(bordo(f)); fer = np.zeros(len(v), bool); fer[bo] = True; v = liscia(v, f, 6, fer)
        if quale == 0:          # maglietta: più lunga e comoda di quella aderente di serie
            y = v[:, 1]; v[:, 1] = np.where(y < 3.2, 3.2 - (3.2 - y) * 1.27, y); bra = np.clip((np.abs(v[:, 0]) - 1.75) / .35, 0, 1) * (y > 3.9); n = normali(v, f); v = liscia(v, f, 25, fer & (y > 6.2)); v += n * (.10 + .06 * bra)[:, None]; v = fuori(v, B, NB, .10)
        else:          # pantaloncini: jeans tagliati sopra il ginocchio e allargati
            orlo = -2.35; ce = v[f][:, :, 1].mean(1); k = ce > orlo; f, v, w = compatta(f[k], v, w); c, iso = c[k], iso[k]; bo = np.unique(bordo(f)); bo = bo[v[bo, 1] < 0]; v[bo, 1] = orlo
            for sg, l in ((1, '.L'), (-1, '.R')):
                a, d = b.J['upperleg01' + l], b.J['lowerleg01' + l]; s = v[:, 0] * sg > .02; h = np.clip((.2 - v[:, 1]) / 2.4, 0, 1); ax = a + (d - a) * np.clip((a[1] - v[:, 1]) / (a[1] - d[1]), 0, 1)[:, None]; r = v - ax; r[:, 1] = 0; v = np.where(s[:, None], v + r * (.30 * h ** .8)[:, None], v)
            v = liscia(v, f, 8, np.isin(np.arange(len(v)), np.unique(bordo(f)))); v = fuori(v, B, NB, .06)
        out.append((v, w, f, c, iso[:, 0, 0].round().astype(int)))
    return out


MT = .1 / SC          # unità Blender → metri


def simula(b, sc, v, w, f, fermo, ostacoli, fot=(34, 80), **kw):
    """Stoffa di Blender in metri: il corpo si muove dalla posa di partenza a quella sdraiata, poi il tessuto si assesta. Ritorna le posizioni (unità Blender) ai fotogrammi chiave."""
    s = bpy.context.scene; s.frame_start = 1; s.frame_end = fot[1]; s.gravity = (0, 0, -9.81)
    def chiavi(o, P, fr):          # posizioni per fotogramma → chiavi di forma animate linearmente
        o.shape_key_add(name='b')
        for j, (q, t) in enumerate(zip(P[1:], fr[1:])):
            k = o.shape_key_add(name=str(j)); k.data.foreach_set('co', np.asarray(q, np.float32).ravel())
            for g, val in ((fr[j], 0), (t, 1), (fr[j + 2] if j + 2 < len(fr) else t + 1, 0 if j + 2 < len(fr) else 1)): k.value = val; k.keyframe_insert('value', frame=g)
        for c in curve_fc(o.data.shape_keys): [setattr(p, 'interpolation', 'LINEAR') for p in c.keyframe_points]
    tmp = []
    for V, F, fr in ostacoli:
        o = mesh('ostacolo', V[0] * MT, F); chiavi(o, [q * MT for q in V], fr); m = o.modifiers.new('c', 'COLLISION'); c = o.collision; c.thickness_outer = .0025; c.thickness_inner = .02; c.cloth_friction = 12; c.damping = .2; tmp.append(o)
    bpy.ops.mesh.primitive_plane_add(size=5, location=(0, 0, 0)); g = bpy.context.object; g.modifiers.new('c', 'COLLISION'); g.collision.thickness_outer = .002; g.collision.cloth_friction = 20; tmp.append(g)
    o = mesh('stoffa', v[0] * MT, f); chiavi(o, [q * MT for q in v], kw.pop('fr')); vg = o.vertex_groups.new(name='p')
    for q in np.unique(fermo.round(2)):
        if q > 0: vg.add(np.where(np.abs(fermo - q) < .005)[0].tolist(), float(q), 'REPLACE')
    m = o.modifiers.new('c', 'CLOTH'); S = m.settings; S.vertex_group_mass = 'p'; S.quality = 8; S.mass = .25; S.tension_stiffness = S.compression_stiffness = 18; S.shear_stiffness = 6; S.bending_stiffness = .6; S.tension_damping = S.compression_damping = 6; S.shear_damping = 5; S.bending_damping = .6; S.air_damping = 1.5; S.pin_stiffness = 1; S.shrink_min = -.05
    C = m.collision_settings; C.collision_quality = 3; C.distance_min = .0025; C.use_self_collision = True; C.self_distance_min = .003; C.self_friction = 8
    for k, a in kw.items(): setattr(C if hasattr(C, k) else S, k, a)
    m.point_cache.frame_start = 1; m.point_cache.frame_end = fot[1]; R = []; fr = [1, 6, 11, 16, 21, 26, 31, 36, 42, 50, 62, fot[1]]; a = np.empty(len(v[0]) * 3, np.float32)
    for t in range(1, fot[1] + 1):
        s.frame_set(t)
        if t in fr: e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; e.vertices.foreach_get('co', a); R.append(a.reshape(-1, 3) / MT)
    for q in tmp + [o]: bpy.data.objects.remove(q, do_unlink=True)
    return np.array(R), np.array(fr)


def curve_fc(id):
    a = id.animation_data.action
    try: return list(a.fcurves)
    except AttributeError: return [c for l in a.layers for st in l.strips for cb in st.channelbags for c in cb.fcurves]


def vesti(versione=1):
    """Simula prima i pantaloncini sul corpo, poi la maglietta sopra a tutto. (Una volta sola: vedi memo.)"""
    b = Base(); posa_sdraiato(b, 1); mani(b, 1); sc = Scena(b); mag, pan = cartamodello(b); T = np.linspace(0, 1, 9); fr = np.round(1 + T * 33).astype(int); P = [[], [], []]
    Fb = b.F[(np.abs(b.V[b.F].mean(1)[:, 0]) < 3.6) & (b.V[b.F].mean(1)[:, 1] < 7.2) & (b.V[b.F].mean(1)[:, 1] > -4.6)]; Fb, idx = compatta(Fb, np.arange(len(b.V)))
    for t in T: posa_sdraiato(b, t); mani(b, t); [P[i].append(sc(b.posa(v, w))) for i, (v, w) in enumerate(((b.V[idx], b.W[idx]), mag[:2], pan[:2]))]
    def pin(v, f, extra): n = normali(v, f); return np.maximum(np.clip((-.45 - n[:, 2]) / .3, 0, 1), extra)
    v, w, f = pan[:3]; R1, k1 = simula(b, sc, P[2], w, f, pin(v, f, np.clip((v[:, 1] - 1.0) / .3, 0, 1)), [(P[0], Fb, fr)], fr=fr, bending_stiffness=2.5, mass=.35, shrink_min=-.02)
    v, w, f = mag[:3]; d = np.hypot(v[:, 0], v[:, 1] - b.J['neck01'][1]); R0, k0 = simula(b, sc, P[1], w, f, pin(v, f, 0 * d), [(P[0], Fb, fr), (R1, pan[2], k1)], fr=fr)
    return [R0[-1], R1[-1]]


# ================================================================ pelle
def occhi_rif(b): O = np.concatenate([b.V[b.G['helper-l-eye']], b.V[b.G['helper-r-eye']]]); return (O.min(0) + O.max(0)) / 2
QX, QY, QL = -1.0, -1.25, 2.0          # riquadro del viso dipinto: x −1..1, y −1.25..0.75 dm, origine fra gli occhi


def viso(px=2048, seme=5):
    """Dipinge il viso: fattore di colore (px,px,3) e rilievo in mm (px,px). Pori, lentiggini, rossori, ombra della barba, labbra, rughette."""
    r = np.random.default_rng(seme); g = (np.arange(px) + .5) / px * QL; X, Y = np.meshgrid(QX + g, QY + g); X, Y = X.astype(np.float32), Y.astype(np.float32); u = px / QL; gau = lambda x, y, a, b=None: np.exp(-((X - x) / a) ** 2 - ((Y - y) / (b or a)) ** 2)
    def nub(s, k=1.0): q = gaussian_filter(r.normal(size=(px, px)).astype(np.float32), s * u, mode='wrap'); return q / q.std() * k
    n1, n2, n3 = nub(.06), nub(.018), nub(.006); C = np.ones((px, px, 3), np.float32)
    def tinta(m, c): nonlocal C; C *= 1 + m[..., None] * (np.array(c, np.float32) - 1)
    ax = np.abs(X); gote = np.exp(-((ax - .43) / .20) ** 2 - ((Y + .36) / .19) ** 2); naso = gau(0, -.42, .13, .10); mento = gau(0, -1.0, .16, .10); ross = np.clip(gote * .85 + naso * 1.0 + mento * .45 + .25 * np.exp(-((ax - .3) / .13) ** 2 - ((Y - .07) / .05) ** 2), 0, 1) * np.clip(1 + .28 * n1 + .16 * n2, .3, 1.7)
    tinta(np.clip(ross, 0, 1.3), (1.0, .80, .77)); tinta(gau(0, .42, .5, .22) * .5, (1.02, 1.0, .93)); tinta(np.exp(-((ax - .29) / .13) ** 2 - ((Y + .135) / .045) ** 2) * .65, (.90, .86, .92))
    C *= (1 + .025 * n1 + .022 * n2 + .02 * n3)[..., None] * np.array([1, 1, 1], np.float32); C[..., 1] *= 1 - .02 * nub(.03); C[..., 2] *= 1 - .025 * nub(.045)
    # barba di due giorni: più fitta su mento, baffi e mascella
    barba = barba_densa(X, Y); tinta(barba * .55, (.80, .82, .87))
    # lentiggini e nei
    L = np.zeros((px, px), np.float32)
    def macchia(x, y, a, f, asp=1.0):
        q = int(a * u * 3) + 2; i, j = int((y - QY) * u), int((x - QX) * u)
        if q < i < px - q and q < j < px - q: s = np.s_[i - q:i + q, j - q:j + q]; d = np.hypot((X[s] - x) * asp, Y[s] - y) / a + .22 * n3[s] * .5; L[s] = np.maximum(L[s], f * ss(1.15, .45, d))
    for _ in range(620):
        x, y = r.normal(0, .36), r.normal(-.22, .20)
        if r.random() < .35: x, y = r.uniform(-.75, .75), r.uniform(-.9, .7)
        macchia(x, y, r.gamma(4, .0016) + .003, r.uniform(.12, .5), r.uniform(.8, 1.3))
    tinta(np.clip(L, 0, 1), (.70, .55, .44)); L[:] = 0; neo = np.zeros_like(L)
    for x, y, a in ((.47, -.62, .011), (-.21, -.29, .008), (-.56, -.12, .009), (.17, .37, .007)): macchia(x, y, a, .9)
    neo += L; tinta(L, (.42, .27, .20))
    # rilievo in mm: pori (fitti su naso e guance), grana della pelle, rughette d'espressione, labbra
    H_ = np.zeros((px, px), np.float32); dens = .35 + .65 * np.clip(gote * 1.1 + gau(0, -.3, .17, .25) * 1.3 + gau(0, .35, .45, .25) * .5 + mento, 0, 1)
    for s, n, k in ((.0016, 90000, .9), (.0026, 34000, 1.5), (.0038, 7000, 2.2)):
        q = np.zeros((px, px), np.float32); i, j = r.integers(0, px, n), r.integers(0, px, n); v = r.uniform(.3, 1, n) * (r.random(n) < dens[i, j] * (1 if s < .003 else dens[i, j])); np.add.at(q, (i, j), v); H_ -= gaussian_filter(q, s * u, mode='wrap') * (2 * np.pi * (s * u) ** 2) * .035 * k * (.6 + .6 * dens)
    H_ += .012 * nub(.0022) + .010 * n3 + .03 * n2 * .5 + neo * .12
    def ruga(P, prof, larg):          # solco lungo una curva
        k = cKDTree(curva(P, 160)); x0, x1 = min(p[0] for p in P) - .05, max(p[0] for p in P) + .05; y0, y1 = min(p[1] for p in P) - .05, max(p[1] for p in P) + .05; s = np.s_[max(int((y0 - QY) * u), 0):int((y1 - QY) * u), max(int((x0 - QX) * u), 0):int((x1 - QX) * u)]
        d, i = k.query(np.stack([X[s], Y[s]], -1)); t = np.sin(np.clip(i / 159, 0, 1) * np.pi) ** .6; H_[s] -= prof * t * np.exp(-(d / larg) ** 2) * (1 + .4 * n3[s])
    for sg in (-1, 1):
        for a, l in ((18, .10), (2, .13), (-14, .12), (-30, .09)): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); ruga([(sg * (.475 + r.uniform(0, .02)), -.03 + .03 * s), (sg * (.475 + l * .5 * c), -.03 + l * .5 * s - .006), (sg * (.475 + l * c), -.03 + l * s - .015)], .11, .0045)
        for k, y in enumerate((-.092, -.118, -.150)): ruga([(sg * .19, y + .015), (sg * .27, y - .012), (sg * (.37 + .02 * k), y + .0), (sg * .44, y + .03)], .08 - .015 * k, .005)
        ruga([(sg * .055, .10), (sg * .050, .16), (sg * .058, .22)], .06, .006)
    for k, y in enumerate((.36, .45, .55)): ruga([(-.42, y + .02), (-.2, y + r.uniform(-.008, .008)), (.02, y - .012), (.24, y + r.uniform(-.008, .008)), (.43, y + .02)], .06, .008)
    lab = labbra(X, Y); q = gaussian_filter(gaussian_filter1d(r.normal(size=(px, px)).astype(np.float32), .0022 * u, axis=1), (.03 * u, 0)); q /= q.std(); H_ += lab * (-.055 * np.maximum(q, -.3) - .02 * n3); H_ *= 1 - 0 * lab
    tinta(lab * .55, (1.02, .80, .82)); C *= (1 + lab * .05 * q)[..., None]
    return C.astype(np.float16), H_.astype(np.float32)


def labbra(X, Y):
    """Maschera morbida delle labbra (coordinate del viso, dm)."""
    u = np.clip(np.abs(X) / .295, 0, 1); su = -.695 + (.050 * (1 - u ** 1.6)) - .012 * np.exp(-(X / .035) ** 2) + .006 * u; gi = -.705 - .118 * (1 - u ** 2.4); return ss(-.010, .008, np.minimum(su - Y, Y - gi)) * (u < 1)


def barba_densa(X, Y):
    """Densità della barba 0..1 sul viso."""
    ax = np.abs(X); alto = np.interp(ax, (0, .10, .26, .36, .46, .58, .72), (-.545, -.55, -.60, -.70, -.68, -.52, -.25)); m = ss(.03, -.05, Y - alto)          # limite superiore: baffi, guance, basette
    m = m * (.45 + .55 * np.exp(-((ax - .0) / .33) ** 2) + .25 * ss(.45, .62, ax)); m = m * (1 - .85 * np.exp(-((ax - .15) / .07) ** 2 - ((Y + .88) / .035) ** 2)) * (1 - labbra(X, Y)); return np.clip(m, 0, 1) * ss(-1.62, -1.2, Y)


def mat_pelle(nome='pelle', testa=True):
    n = Nodi(nome, rough=.45, sss=1.0, sss_radius=(1.0, .36, .20), sss_scale=.0105); ri = n.attr('riposo', 'Vector'); uv = n.uv(); T = bpy.data.images.load(os.path.join(H, 'pelle.jpg'), check_existing=True); te = n.img(T, uv)
    te = n.n('HueSaturation', {'Saturation': 1.05, 'Value': .93, 'Hue': .5, 'Color': te}).outputs[0]; no = n.noise(ri, 3.0, 5, .6); col = n.mix(n.rng(no, .35, .7, 0, .35), te, n.mix(1.0, te, '#f2bfae', 'MULTIPLY')); no2 = n.noise(ri, 16, 4, .65); col = n.mix(n.rng(no2, .3, .7, 0, .20), col, n.mix(1.0, col, '#dba493', 'MULTIPLY'))
    lum = n.n('RGBToBW', {0: te}).outputs[0]
    # rilievo procedurale in decimetri: rombi della pelle + pori
    v1 = n.voro(ri, 95, 'DISTANCE_TO_EDGE'); v2 = n.voro(n.warp(ri, 60, .004), 210, 'DISTANCE_TO_EDGE'); po = n.voro(ri, 44); micro = n.add(n.mul(n.rng(v1, 0, .12), .5), n.mul(n.rng(v2, 0, .14), .4), n.mul(n.rng(po, .0, .16), .35), n.mul(n.noise(ri, 22, 3), .5))
    if testa:
        C, Q = memo(viso); k = n.n('SeparateXYZ', {0: ri}); q = n.n('CombineXYZ', {0: n.rng(k.outputs[0], QX, QX + QL), 1: n.rng(k.outputs[1], QY, QY + QL)}).outputs[0]; ic = immagine('visoC', np.clip(C.astype(np.float32) * .5, 0, 1), True); ih = immagine('visoH', Q * 1.0 + .5, True)
        fr = n.attr('fronte'); mc = n.img(ic, q, ext='EXTEND'); mc = n.mix(n.math('SUBTRACT', 1.0, fr), mc, (.5, .5, .5, 1)); col = n.mix(1.0, col, mc, 'MULTIPLY'); col = n.n('Mix', {0: 1.0, 6: col, 7: (2, 2, 2, 1)}, data_type='RGBA', blend_type='MULTIPLY', clamp_result=False).outputs[2]
        hv = n.mul(n.math('SUBTRACT', n.n('SeparateColor', {0: n.img(ih, q, ext='EXTEND')}).outputs[0], .5), fr); b1 = n.bump(hv, 1.0, .0036 * 1.35); lab = n.attr('labbra'); ross = n.attr('orecchie'); col = n.mix(n.mul(ross, .55), col, n.mix(1.0, col, '#ee9c88', 'MULTIPLY'))
        b2 = n.bump(micro, .32, .00065, b1); rug = n.add(n.rng(n.attr('lucido'), 0, 1, .50, .36), n.mul(n.math('SUBTRACT', no2, .5), .12)); rug = n.n('Mix', {0: lab, 2: rug, 3: .33}).outputs[0]
    else:
        nocche = n.attr('nocche'); col = n.mix(n.mul(nocche, .7), col, n.mix(1.0, col, '#ec9c88', 'MULTIPLY')); b1 = n.bump(lum, .5, .008); b2 = n.bump(micro, .5, .0010, b1); rug = n.rng(no2, .3, .7, .44, .56)
    n.bsdf(Base_Color=col, Roughness=rug, Normal=b2); n.b.inputs['Specular IOR Level'].default_value = .42; return n.m


def valuta(o):
    """Maglia dopo i modificatori: V, F (quadrilateri), attributi."""
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; V = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get('co', V); L = np.empty(len(e.loops), np.int32); e.loops.foreach_get('vertex_index', L); A = {}
    for a in e.attributes:
        if a.domain == 'POINT' and a.data_type in ('FLOAT', 'FLOAT_VECTOR') and a.name != 'position': k = 1 if a.data_type == 'FLOAT' else 3; q = np.empty(len(V) // 3 * k, np.float32); a.data.foreach_get('value' if k == 1 else 'vector', q); A[a.name] = q.reshape(-1, 3) if k == 3 else q
    return V.reshape(-1, 3), L.reshape(-1, 4), A


def pelle(b, sc):
    """Testa e arti scoperti. Ritorna le maglie suddivise (V, F, attributi) su cui piantare i peli."""
    V = sc(b.posa(b.V[:13380], b.W[:13380])); vis = visibili(b, b.F); R = b.V[:13380] - occhi_rif(b); N = normali(b.V[:13380], b.F); ce = R[b.F].mean(1); te = (ce[:, 1] > -2.6) & (np.abs(ce[:, 0]) < 1.4); out = []
    for nome, k, lv in (('testa', vis & te, 3), ('arti', vis & ~te, 2)):
        F, v, r, n, i = compatta(b.F[k], V, R, N, np.arange(13380)); A = {'riposo': r}
        if nome == 'testa':
            A['fronte'] = ss(.12, .45, n[:, 2]) * ss(-1.24, -1.12, r[:, 1]) * ss(.74, .62, r[:, 1]) * (r[:, 2] > -.75); A['labbra'] = labbra(r[:, 0], r[:, 1]) * (r[:, 2] > -.2); A['orecchie'] = ss(.72, .84, np.abs(r[:, 0])) * (r[:, 2] < -.55) * ss(-.6, -.48, r[:, 1])
            A['lucido'] = np.clip(np.exp(-(r[:, 0] / .14) ** 2 - ((r[:, 1] + .25) / .25) ** 2) + .8 * np.exp(-(r[:, 0] / .4) ** 2 - ((r[:, 1] - .42) / .2) ** 2) + .5 * np.exp(-((np.abs(r[:, 0]) - .42) / .15) ** 2 - ((r[:, 1] + .22) / .12) ** 2), 0, 1)
        else:
            J = np.array([b.J[f'finger{a}-{c}{l}'] for a in (1, 2, 3, 4, 5) for c in (1, 2, 3) for l in ('.L', '.R')] + [b.C[f'finger{a}-3{l}'] for a in (1, 2, 3, 4, 5) for l in ('.L', '.R')] + [b.J['lowerarm01.L'], b.J['lowerarm01.R'], b.J['lowerleg01.L'] + [0, 0, .5], b.J['lowerleg01.R'] + [0, 0, .5]]) - occhi_rif(b); d, _ = cKDTree(J).query(r); A['nocche'] = ss(.45, .05, d)
        o = mesh(nome, v, F, mat_pelle(nome, nome == 'testa'), A, b.T[b.FT[k]].reshape(-1, 2)); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = lv; m.boundary_smooth = 'PRESERVE_CORNERS'; out.append(valuta(o))
    return out


# ================================================================ occhi
class Quota:
    """Mappa di quota (z visto dall'alto) di una maglia, per appoggiare peli e lacrime sulla superficie."""
    def __init__(s, V, F, x, y, w, px=1200, n=None):
        s.x0, s.y0, s.w, s.px = x - w / 2, y - w / 2, w, px; Z = np.full(px * px, -9.0, np.float32); c = V[F][..., :2]; ok = ((c > [s.x0, s.y0]) & (c < [s.x0 + w, s.y0 + w])).all(2).any(1); F = F[ok]; q = V[F]; lato = np.linalg.norm(q[:, 2] - q[:, 0], axis=1).max() * px / w; n = n or int(lato * 1.6) + 2
        t = (np.arange(n) + .5) / n; a, b = [k.ravel()[None, :, None] for k in np.meshgrid(t, t)]
        ch = max(1, int(1.5e6 / n ** 2))
        for i in range(0, len(q), ch): g = q[i:i + ch]; p = (g[:, :1] * (1 - a) * (1 - b) + g[:, 1:2] * a * (1 - b) + g[:, 2:3] * a * b + g[:, 3:] * (1 - a) * b).reshape(-1, 3); u, v = ((p[:, 0] - s.x0) / w * px).astype(int), ((p[:, 1] - s.y0) / w * px).astype(int); k = (u >= 0) & (u < px) & (v >= 0) & (v < px); np.maximum.at(Z, v[k] * px + u[k], p[k, 2])
        s.Z = Z.reshape(px, px)
    def __call__(s, x, y): return s.Z[np.clip(((np.asarray(y) - s.y0) / s.w * s.px).astype(int), 0, s.px - 1), np.clip(((np.asarray(x) - s.x0) / s.w * s.px).astype(int), 0, s.px - 1)]


RB, RL, RC = .0545, .0232, .0345          # bulbo, limbo, curvatura della cornea (unità Blender)


def profilo(r):
    """Quota della superficie bagnata rispetto al polo della sclera."""
    zs = lambda q: np.sqrt(np.maximum(RB ** 2 - q ** 2, 0)) - RB
    g = np.linspace(-RB, RB, 4001); a = np.abs(g); c = np.sqrt(np.maximum(RC ** 2 - a ** 2, 0)) - math.sqrt(RC ** 2 - RL ** 2) + zs(RL); return np.interp(r, g, gaussian_filter1d(np.where(a < RL, c, zs(a)), 40))


def occhi(b, sc, testa):
    """Bulbi con cornea rifrangente, iride dipinta fibra per fibra, sclera con vene, orlo lacrimale. Ritorna il contorno delle palpebre per le ciglia."""
    V = sc(b.posa(b.V, b.W)); m_u, m_i, m_t = mat_occhi(); bordi = []
    for lato in ('l', 'r'):
        q = V[b.G[f'helper-{lato}-eye']]; c = (q.min(0) + q.max(0)) / 2; polo = q[:, 2].max() - .0022 - profilo(np.zeros(1))[0]; c = np.array([c[0], c[1], 0]); sg = 1 if lato == 'l' else -1; cz = polo - RB
        # maglia di rivoluzione, fitta al centro
        rr = np.concatenate([np.linspace(0, RL * 1.3, 40)[1:], RB * np.sin(np.linspace(math.asin(RL * 1.3 / RB), np.pi / 2 * .98, 26))[1:]]); nt = 96; th = np.arange(nt) / nt * TAU; P = np.stack([rr[:, None] * np.cos(th), rr[:, None] * np.sin(th), np.repeat((polo + profilo(rr))[:, None], nt, 1)], -1).reshape(-1, 3); P[:, :2] += c[:2]
        z0 = polo + profilo(np.zeros(1))[0]; P = np.vstack([P, [c[0], c[1], z0]]); F = griglia(len(rr), nt); ce = len(P) - 1; T = np.stack([np.arange(nt), (np.arange(nt) + 1) % nt, np.full(nt, ce)], 1); R = np.append(np.repeat(rr, nt), 0)
        loc = np.stack([(P[:, 0] - c[0]) * sg, P[:, 1] - c[1], P[:, 2] - polo], 1); mesh('bulbo', P, [T[:, [0, 1, 2]], F], m_u, {'r': R / RL, 'loc': loc / RB})
        # iride: cono appena concavo, uv sull'immagine quadrata; pupilla = foro nero
        ri = np.linspace(.0, 1.06, 40) * RL; zi = polo - .0125 + .0022 * (ri / RL - .4); I = np.stack([ri[:, None] * np.cos(th), ri[:, None] * np.sin(th), np.repeat(zi[:, None], nt, 1)], -1).reshape(-1, 3); uv = I[:, :2] / RL * .5 * .985 + .5; I[:, :2] += c[:2]; mesh('iride', I, griglia(40, nt), m_i, {'r': np.repeat(ri / RL, nt)}, uv)
        # contorno visibile: dove la pelle copre il bulbo
        w = .15; Qp = Quota(testa[0], testa[1], c[0], c[1] - .003, w, 900); Qb = Quota(np.vstack([P]), F, c[0], c[1] - .003, w, 900); vis = Qb.Z > Qp.Z; vis &= Qb.Z > -5; from_c = int(.5 * 900)
        from scipy.ndimage import label
        la, _ = label(vis); k = la[int((c[1] - Qp.y0) / w * 900) - 12, from_c]; vis = la == k; col = np.where(vis.any(0))[0]; xs = Qp.x0 + (col + .5) * w / 900; su = Qp.y0 + (900 - np.argmax(vis[::-1][:, col], 0)) * w / 900; giu = Qp.y0 + np.argmax(vis[:, col], 0) * w / 900
        su, giu = gaussian_filter1d(su, 9), gaussian_filter1d(giu, 9); print('occhio', lato, 'apertura', (xs[-1] - xs[0]) * 100, 'x', (su - giu).max() * 100, 'centro', c[:2]); bordi.append(dict(sg=sg, c=c, x=xs, su=su, giu=giu, Q=Qp, polo=polo, zb=lambda x, y, c=c, polo=polo: polo + profilo(np.hypot(x - c[0], y - c[1]))))
        # orlo lacrimale: menisco sottile lungo la palpebra inferiore, più pieno negli angoli
        d = bordi[-1]; L = curva(np.stack([xs, giu], 1)[::12], 160); z = d['zb'](L[:, 0], L[:, 1]); t = np.linspace(0, 1, 160); sp = .0013 * (1 + .9 * np.exp(-((t - (0 if sg > 0 else 1)) / .12) ** 2)) * np.minimum(1, np.sin(np.clip(t, .01, .99) * np.pi) * 6); a = np.arange(10) / 10 * TAU
        G = np.gradient(L, axis=0); G /= np.linalg.norm(G, axis=1)[:, None]; NN = np.stack([-G[:, 1], G[:, 0]], 1); X = np.concatenate([L[:, None] + NN[:, None] * (np.cos(a)[None, :, None] * 1.15 + .35) * sp[:, None, None], (z[:, None] + np.sin(a) * sp[:, None] * .75 + .0003)[..., None]], -1); mesh('lacrima', X.reshape(-1, 3), griglia(160, 10), m_t)
        # caruncola: grumo rosa nell'angolo interno
    return bordi


def mat_occhi():
    # superficie bagnata: vetro sopra l'iride, sclera lucida altrove
    n = Nodi('bulbo', rough=.06, sss=1.0, sss_radius=(1, .5, .35), sss_scale=.006); r = n.attr('r'); loc = n.attr('loc', 'Vector'); k = n.n('SeparateXYZ', {0: loc}); ang = n.rng(r, .95, 2.1)
    w = n.warp(loc, 3.0, .30); v = n.voro(n.scala(w, (1.0, 2.6, 1)), 3.2, 'DISTANCE_TO_EDGE'); v2 = n.voro(n.scala(n.warp(loc, 7, .16), (1.2, 2.2, 1)), 7.5, 'DISTANCE_TO_EDGE'); ven = n.add(n.mul(n.rng(v, .0, .035, 1, 0, True), .55), n.mul(n.rng(v2, 0, .03, 1, 0, True), .35)); ven = n.mul(n.mul(ven, n.rng(r, 1.15, 2.2, .05, .9)), n.rng(n.noise(loc, 2.2, 3), .35, .6))
    base = n.ramp(ang, [(0, '#9fa6ac'), (.10, '#dcd8d2'), (.5, '#e4dcd2'), (1, '#dcb8a6')]); base = n.mix(n.mul(ven, .62), base, '#b03a34'); ca = n.rng(k.outputs[0], -.62, -.86, 0, 1, True); base = n.mix(ca, base, '#d98f80'); n.bsdf(Base_Color=base); n.b.inputs['Coat Weight'].default_value = 1; n.b.inputs['Coat Roughness'].default_value = .02
    n.set(n.b.inputs['Normal'], n.bump(n.noise(loc, 14, 3), .06, .002))
    gl = n.n('BsdfGlass', {'Color': '#ffffff', 'Roughness': 0.0, 'IOR': 1.336}).outputs[0]; ve = n.vetro(gl); fac = n.rng(r, .90, 1.10, 0, 1, True); sh = n.n('MixShader', {0: fac, 1: ve, 2: n.b.outputs[0]}).outputs[0]; mu = n.shader(sh)
    i = Nodi('iride', rough=.55); im = bpy.data.images.load(os.path.join(H, 'iris.png'), check_existing=True); ri = i.attr('r'); c = i.img(im, i.uv(), ext='EXTEND'); c = i.n('HueSaturation', {'Color': c, 'Saturation': .80, 'Value': .80}).outputs[0]; c = i.mix(i.rng(ri, .80, 1.0, 0, .85, True), c, '#1c2a36'); i.bsdf(Base_Color=c); i.b.inputs['Specular IOR Level'].default_value = .2; lum = i.n('RGBToBW', {0: c}).outputs[0]; i.set(i.b.inputs['Normal'], i.bump(lum, .5, .0008))
    t = Nodi('lacrima', '#ffffff', rough=.0, trans=1.0, ior=1.336); mt = t.shader(t.vetro(t.b.outputs[0])); return mu, i.m, mt


# ================================================================ luce: sole morbido da in alto a sinistra + cielo
def luce():
    f = bpy.__file__; bpy.__file__ = os.path.join(os.path.dirname(bpy.utils.system_resource('DATAFILES')), os.pardir, '__init__.py')          # qui bpy.__file__ punta a scripts/modules
    try: zl.world_hdri('forest', .75, (0, 0, 60))
    finally: bpy.__file__ = f
    zl.sun((-1, 1, 1.25), 3.6, 2.2, (1, .95, .87)); s = bpy.context.scene; s.view_settings.look = 'AgX - Medium High Contrast'; s.view_settings.exposure = .1


def build():
    zl.reset(14); b, sc = persona(); luce(); testa, arti = pelle(b, sc); O = occhi(b, sc, testa)


if __name__ == '__main__': zl.main(14, build, details=[(530, 425, 240), (528, 245.5, 130), (528, 245.5, 42)], persp=D)
