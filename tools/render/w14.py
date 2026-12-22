"""14 — Corpo umano: un adulto (27 anni) vestito, sdraiato sul prato, fotografato dall'alto.
Base anatomica MakeHuman (CC0, $ZL_TEX/human): morph + rig in numpy, stoffa simulata (cache abiti_v3.npz, ~3 minuti se manca), capelli/sopracciglia/ciglia/barba ed erba filo per filo.
L'occhio a destra ha proporzioni vere: per combaciare col mondo 22 il portale (528, 245.5) vuole un rapporto di zoom r = 64."""
import bpy, math, os, json, gzip
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import zl
from zl import lin

H = os.path.join(zl.TEX, 'human'); TAU = 2 * np.pi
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
         'mouth-corner-puller': .70, 'mouth-retraction': .10, 'eye-left-opened-up': .30, 'eye-right-opened-up': .27, 'mouth-dimples-in': .3, 'mouth-laugh-lines-in': .12}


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
def norma1(v): return np.asarray(v, float) / np.linalg.norm(v)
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
    for l, sg, cos_, sti, pie, tw in (('.R', -1, dirz(-97, .012), dirz(-94, -.035), 14, -36), ('.L', 1, dirz(-66, .23), dirz(-99, -.255), 24, -8)):          # una gamba distesa, l'altra piegata e abbandonata di lato
        o1, o2, o3 = 'upperleg01' + l, 'lowerleg01' + l, 'foot' + l; u0, v0 = norma1(b.J[o2] - b.J[o1]), norma1(b.J[o3] - b.J[o2]); u1, v1 = m(u0, cos_), m(v0, sti)
        if sg > 0: a1 = np.cross(cos_, sti); a1 = norma1(a1 * np.sign(a1[0] + a1[2] * -1e-3)); a1 = norma1(X * (1 - t) + a1 * t)          # asse del ginocchio perpendicolare al piano della piega
        else: a1 = asse(Y, tw * t) @ X
        f = lambda u, a: np.stack([u, norma1(a - u * (a @ u)), np.cross(u, norma1(a - u * (a @ u)))], 1); b.catena(); Rp = b.M[b.rig[o1]['parent']][:3, :3]; b.R[o1] = Rp.T @ f(u1, a1) @ f(Rp @ u0, Rp @ X).T @ Rp; b.punta_a(o2, o3, v1); b.ruota(o3, asse(X, pie * t))
    b.catena(); return b


def mani(b, t=1.0):
    """Palmo verso il cielo e dita rilassate, più chiuse verso il mignolo."""
    for l, sg, incl in (('.R', -1, 20), ('.L', 1, -14)):
        b.catena(); w = b.dove('wrist' + l); n = np.cross(b.dove('finger2-1' + l) - w, b.dove('finger5-1' + l) - w) * -sg; ax = w - b.dove('lowerarm01' + l); ax /= np.linalg.norm(ax)
        q = asse([0, 1, 0], incl) @ np.array([0, 0, 1.0]); n = n - ax * (n @ ax); q = q - ax * (q @ ax); g = math.degrees(math.atan2(np.cross(n, q) @ ax, n @ q)); g = g if abs(g) < 178 else abs(g) * sg
        b.torci('lowerarm01' + l, .12 * g * t); b.torci('lowerarm02' + l, .43 * g * t); b.torci('wrist' + l, .45 * g * t)
        nr = np.cross(b.J['finger2-1' + l] - b.J['wrist' + l], b.J['finger5-1' + l] - b.J['wrist' + l]) * -sg          # normale del palmo a riposo
        for k, c in ((2, (16, 22, 14)), (3, (22, 27, 17)), (4, (27, 31, 19)), (5, (30, 32, 20))):
            b.ruota(f'finger{k}-1{l}', asse(nr, {2: -5, 3: 0, 4: 5, 5: 11}[k] * -sg * t))
            for j in (1, 2, 3):
                o = f'finger{k}-{j}{l}'; d = b.C[o] - b.J[o]; b.ruota(o, asse(np.cross(d, nr), c[j - 1] * t * (.86 if sg < 0 else .72)))
        b.ruota(f'finger1-2{l}', asse(np.cross(b.C['finger1-2' + l] - b.J['finger1-2' + l], nr), 12 * t)); b.ruota(f'finger1-3{l}', asse(np.cross(b.C['finger1-3' + l] - b.J['finger1-3' + l], nr), 16 * t))
    b.catena(); return b


# ================================================================ dalla posa alla scena
D = 18.0; PUP = (528.0, 245.5); SC = .358; GIRO = 1.0          # camera a 18 unità (≈ 4,8 m), pupilla del portale, unità Blender per decimetro, corpo appena in diagonale


class Scena:
    """Trasformazione rigida decimetri → unità Blender: la pupilla sinistra (a destra nella foto) cade esattamente sul portale."""
    def __init__(s, b):
        s.b = b; s.Rz = asse([0, 0, 1], GIRO); s.t = np.zeros(3); V = s(b.posa(b.V[:13380], b.W[:13380])); s.t[2] = .02 - np.percentile(V[b.V[:13380, 1] > 0][:, 2], .5)
        for _ in range(3): q = pupilla(b, s, 'l'); k = (D - q[2]) / D; s.t[:2] += np.array([(PUP[0] - 500) / 100, (500 - PUP[1]) / 100 + .0012]) * k - q[:2]
        s.pupilla = pupilla(b, s, 'l')
    def __call__(s, V): return V @ s.Rz.T * SC + s.t


def persona(t=1.0): b = Base(); posa_sdraiato(b, t); mani(b, t); return b, Scena(b)


def visibili(b, F):
    """Facce della pelle che restano scoperte: testa e collo, braccia fuori dalle maniche, gambe sotto l'orlo dei pantaloncini, fino al calzino."""
    c = b.V[F].mean(1); x = np.abs(c[:, 0]); w = lambda *n: sum(b.W[F, b.ib[o]].mean(1) for q in n for o in b.ossa if o.startswith(q)); bra = w('lowerarm', 'wrist', 'metacarpal', 'finger'); om = b.J['upperarm01.L']; go = b.J['lowerarm01.L']; q = np.stack([x, c[:, 1]], 1); d = (go - om)[:2]; u = ((q - om[:2]) @ d) / (d @ d)
    return (c[:, 1] > b.J['neck01'][1] - .55) & (x < 1.3) | (bra > .4) | (u > .45) & (x > 2.0) & (c[:, 1] > .8) | (c[:, 1] < -2.0) & (c[:, 1] > -6.6)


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
        k = fm if quale == 0 else ~fm; f, v, w = compatta(F[k], V, W); c = uv[FT[k]]; isv = isola[k]; v, f, (w,), (c, iso) = dividi(v, f, [w], [c, np.repeat(isv[:, None], 4, 1)[..., None].astype(float)], 1 if quale == 0 else 2); bo = np.unique(bordo(f)); fer = np.zeros(len(v), bool); fer[bo] = True; v = liscia(v, f, 6, fer)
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
    ve = kw.pop('vento', 0)
    if ve:          # turbolenza durante il movimento: pieghe asimmetriche, mai uguali
        bpy.ops.object.effector_add(type='TURBULENCE', location=(0, 0, .1)); g = bpy.context.object; g.field.size = .16; g.field.noise = .4; g.field.seed = 7; tmp.append(g)
        for t, q in ((1, ve), (30, ve), (48, 0)): g.field.strength = q; g.field.keyframe_insert('strength', frame=t)
    o = mesh('stoffa', v[0] * MT, f); chiavi(o, [q * MT for q in v], kw.pop('fr')); vg = o.vertex_groups.new(name='p')
    for q in np.unique(fermo.round(2)):
        if q > 0: vg.add(np.where(np.abs(fermo - q) < .005)[0].tolist(), float(q), 'REPLACE')
    m = o.modifiers.new('c', 'CLOTH'); S = m.settings; S.vertex_group_mass = 'p'; S.quality = 6; S.mass = .25; S.tension_stiffness = S.compression_stiffness = 18; S.shear_stiffness = 6; S.bending_stiffness = .6; S.tension_damping = S.compression_damping = 6; S.shear_damping = 5; S.bending_damping = 2; S.air_damping = 1.5; S.pin_stiffness = 1; S.shrink_min = -.05
    C = m.collision_settings; C.collision_quality = 2; C.distance_min = .0025; C.use_self_collision = True; C.self_distance_min = .003; C.self_friction = 8
    for k, a in kw.items(): setattr(C if hasattr(C, k) else S, k, a)
    m.point_cache.frame_start = 1; m.point_cache.frame_end = fot[1]; R = []; fr = [1, 6, 11, 16, 21, 26, 31, 36, 42, 50, 62, fot[1]]; a = np.empty(len(v[0]) * 3, np.float32)
    for t in range(1, fot[1] + 1):
        s.frame_set(t); t % 10 == 0 and print('sim', t, flush=True)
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
    for t, q in zip(T, P[1]): v = mag[0]; q[:, 1] += SC * t * .55 * ss(3.8, .5, v[:, 1]) * (1 + .35 * np.sin(v[:, 0] * 1.7)); q[:, 0] += SC * t * .10 * ss(3.8, .5, v[:, 1])          # la schiena della maglietta è risalita: si creano pieghe in vita
    def pin(v, f, extra): n = normali(v, f); return np.maximum(np.clip((-.45 - n[:, 2]) / .3, 0, 1), extra)
    v, w, f = pan[:3]; R1, k1 = simula(b, sc, P[2], w, f, pin(v, f, np.clip((v[:, 1] - 1.0) / .3, 0, 1)), [(P[0], Fb, fr)], fr=fr, bending_stiffness=90, mass=.35, shrink_min=-.01)
    v, w, f = mag[:3]; a = np.concatenate([q for q in anelli(f) if v[q, 1].mean() > 6.2 and abs(v[q, 0].mean()) < 1]); d = cKDTree(v[a]).query(v)[0]; R0, k0 = simula(b, sc, P[1], w, f, pin(v, f, .55 * ss(.30, .15, d)), [(P[0], Fb, fr), (R1, pan[2], k1)], fr=fr, bending_stiffness=9, shrink_min=-.115, vento=3.5)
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
    tinta(lab * .5, (.98, .84, .87)); C *= (1 + lab * .05 * q)[..., None]
    hp = H_ - gaussian_filter(H_, .012 * u); C *= (1 + np.clip(hp * 1.9, -.11, .05))[..., None] * np.array([1, 1, 1], np.float32); C[..., 1:] *= (1 + np.clip(hp * .9, -.06, .03))[..., None]
    return C.astype(np.float16), H_.astype(np.float32)


def labbra(X, Y):
    """Maschera morbida delle labbra (coordinate del viso, dm)."""
    u = np.clip(np.abs(X) / .295, 0, 1); su = -.695 + (.050 * (1 - u ** 1.6)) - .012 * np.exp(-(X / .035) ** 2) + .006 * u; gi = -.705 - .118 * (1 - u ** 2.4); return ss(-.010, .008, np.minimum(su - Y, Y - gi)) * (u < 1)


def barba_densa(X, Y):
    """Densità della barba 0..1 sul viso."""
    ax = np.abs(X); alto = np.interp(ax, (0, .10, .26, .36, .46, .58, .72), (-.545, -.55, -.60, -.70, -.68, -.52, -.25)); m = ss(.03, -.05, Y - alto)          # limite superiore: baffi, guance, basette
    m = m * (.45 + .55 * np.exp(-((ax - .0) / .33) ** 2) + .25 * ss(.45, .62, ax)); m = m * (1 - .85 * np.exp(-((ax - .15) / .07) ** 2 - ((Y + .88) / .035) ** 2)) * (1 - labbra(X, Y)); return np.clip(m, 0, 1) * ss(-1.62, -1.2, Y)


def mat_pelle(nome='pelle', testa=True):
    n = Nodi(nome, rough=.45, sss=1.0, sss_radius=(1.0, .36, .20), sss_scale=.0062); ri = n.attr('riposo', 'Vector'); uv = n.uv(); T = bpy.data.images.load(os.path.join(H, 'pelle.jpg'), check_existing=True); te = n.img(T, uv)
    te = n.n('HueSaturation', {'Saturation': .98, 'Value': .84, 'Hue': .5, 'Color': te}).outputs[0]; no = n.noise(ri, 3.0, 5, .6); col = n.mix(n.rng(no, .35, .7, 0, .35), te, n.mix(1.0, te, '#f2bfae', 'MULTIPLY')); no2 = n.noise(ri, 16, 4, .65); col = n.mix(n.rng(no2, .3, .7, 0, .20), col, n.mix(1.0, col, '#dba493', 'MULTIPLY'))
    lum = n.n('RGBToBW', {0: te}).outputs[0]
    # rilievo procedurale in decimetri: rombi della pelle + pori
    v1 = n.voro(ri, 95, 'DISTANCE_TO_EDGE'); v2 = n.voro(n.warp(ri, 60, .004), 210, 'DISTANCE_TO_EDGE'); po = n.voro(ri, 44); micro = n.add(n.mul(n.rng(v1, 0, .12), .5), n.mul(n.rng(v2, 0, .14), .4), n.mul(n.rng(po, .0, .16), .35), n.mul(n.noise(ri, 22, 3), .5))
    if testa:
        C, Q = memo(viso); k = n.n('SeparateXYZ', {0: ri}); q = n.n('CombineXYZ', {0: n.rng(k.outputs[0], QX, QX + QL), 1: n.rng(k.outputs[1], QY, QY + QL)}).outputs[0]; ic = immagine('visoC', np.clip(C.astype(np.float32) * .5, 0, 1)); ic.colorspace_settings.name = 'Non-Color'; ih = immagine('visoH', Q * 1.0 + .5, True)
        fr = n.attr('fronte'); mc = n.img(ic, q, ext='EXTEND'); mc = n.mix(n.math('SUBTRACT', 1.0, fr), mc, (.5, .5, .5, 1)); col = n.mix(1.0, col, mc, 'MULTIPLY'); col = n.n('Mix', {0: 1.0, 6: col, 7: (2, 2, 2, 1)}, data_type='RGBA', blend_type='MULTIPLY', clamp_result=False).outputs[2]
        hv = n.mul(n.math('SUBTRACT', n.n('SeparateColor', {0: n.img(ih, q, ext='EXTEND')}).outputs[0], .5), fr); b1 = n.bump(hv, 1.0, .0036 * 2.1); lab = n.attr('labbra'); ross = n.attr('orecchie'); cu = n.rng(n.n('SeparateXYZ', {0: ri}).outputs[1], .50, .72, 0, 1, True); col = n.mix(n.mul(cu, .75), col, '#8d6a56'); col = n.mix(n.mul(ross, .22), col, n.mix(1.0, col, '#ee9c88', 'MULTIPLY'))
        b2 = n.bump(micro, .45, .0010, b1); col = n.mix(n.mul(n.attr('bocca'), .85), col, '#3a1210'); col = n.mix(n.mul(n.attr('palpebra'), .36), col, '#c9786a'); rug = n.add(n.rng(n.attr('lucido'), 0, 1, .50, .36), n.mul(n.math('SUBTRACT', no2, .5), .12)); rug = n.n('Mix', {0: n.math('MAXIMUM', lab, n.attr('palpebra')), 2: rug, 3: .30}).outputs[0]
    else:
        col = n.mix(.34, col, '#c9977a'); chz = n.noise(ri, 5.5, 6, .72); col = n.mix(n.rng(chz, .42, .68, 0, .34), col, n.mix(1.0, col, '#c98a76', 'MULTIPLY')); col = n.mix(n.rng(chz, .44, .28, 0, .22), col, n.mix(.5, col, '#ead0b4')); vn = n.voro(n.warp(ri, 6, .06), 2.6); col = n.mix(n.mul(n.rng(vn, .030, .018, 0, 1, True), .8), col, '#6d4630'); lt = n.voro(ri, 11); col = n.mix(n.mul(n.rng(lt, .11, .05, 0, 1, True), n.rng(n.noise(ri, 2.4, 2), .48, .62, 0, .42)), col, '#9a6a4c'); nocche = n.attr('nocche'); col = n.mix(n.mul(nocche, .30), col, n.mix(1.0, col, '#ec9c88', 'MULTIPLY')); b1 = n.bump(lum, .7, .012); pal = n.attr('palmo'); pz = n.n('SeparateXYZ', {0: n.attr('piega', 'Vector')}).outputs; gs = lambda j, c0, l_: n.math('EXPONENT', n.mul(n.math('POWER', n.math('DIVIDE', n.math('SUBTRACT', n.add(pz[j], n.mul(n.math('SUBTRACT', n.noise(ri, 14, 2), .5), .05)), c0), l_), 2.0), -1.0)); sol = n.mul(n.mul(n.add(gs(0, 0, .0060), n.mul(gs(0, .022, .0045), .5), gs(1, 0, .0060), n.mul(gs(1, .022, .0045), .6), n.mul(gs(1, -.019, .004), .45), n.mul(gs(2, 0, .0055), .9), n.mul(gs(2, -.018, .004), .4)), n.rng(n.noise(ri, 9, 2), .3, .6, .5, 1.1)), pal); col = n.mix(n.mul(sol, .40), col, n.mix(1.0, col, '#c98472', 'MULTIPLY'))
        lin1 = n.voro(n.warp(n.scala(ri, (1, 1.6, 1)), 9, .05), 13, 'DISTANCE_TO_EDGE'); lin2 = n.voro(n.warp(ri, 30, .02), 46, 'DISTANCE_TO_EDGE'); ruv = n.mul(n.add(n.mul(n.rng(lin1, 0, .035, 0, 1, True), .8), n.mul(n.rng(lin2, 0, .10), .6)), pal); col = n.mix(n.mul(n.mul(n.rng(lin1, .02, 0), pal), .22), col, n.mix(1.0, col, '#d39a86', 'MULTIPLY'))
        b1 = n.bump(n.math('SUBTRACT', ruv, n.mul(sol, 1.6)), .8, .0022, b1); b1 = n.bump(n.noise(n.scala(ri, (1, .45, 1)), 3.4, 3, .5), .55, .030, b1); b2 = n.bump(micro, .8, .0021, b1); rug = n.rng(no2, .3, .7, .44, .56)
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
            A['palpebra'] = sum(ss(.0075, .0015, np.abs(np.linalg.norm(v - centro_occhio(b, sc, l), axis=1) - RB)) * (v[:, 2] > centro_occhio(b, sc, l)[2] + .012) for l in 'lr'); uu = b.T[b.FT[k]].mean(1); A['bocca'] = np.zeros(len(v)); np.maximum.at(A['bocca'], F[(uu[:, 0] > .745) & (uu[:, 1] < .145)].ravel(), 1.0) ; A['lucido'] = np.clip(np.exp(-(r[:, 0] / .14) ** 2 - ((r[:, 1] + .25) / .25) ** 2) + .8 * np.exp(-(r[:, 0] / .4) ** 2 - ((r[:, 1] - .42) / .2) ** 2) + .5 * np.exp(-((np.abs(r[:, 0]) - .42) / .15) ** 2 - ((r[:, 1] + .22) / .12) ** 2), 0, 1)
        else:
            J = np.array([b.J[f'finger{a}-{c}{l}'] for a in (1, 2, 3, 4, 5) for c in (1, 2, 3) for l in ('.L', '.R')] + [b.C[f'finger{a}-3{l}'] for a in (1, 2, 3, 4, 5) for l in ('.L', '.R')] + [b.J['lowerarm01.L'], b.J['lowerarm01.R'], b.J['lowerleg01.L'] + [0, 0, .5], b.J['lowerleg01.R'] + [0, 0, .5]]) - occhi_rif(b); d, _ = cKDTree(J).query(r); A['nocche'] = ss(.45, .05, d); O_ = occhi_rif(b); pm = np.zeros(len(r))
            pg = np.full((len(r), 3), -9.0)
            for l, sg in (('.L', 1), ('.R', -1)):          # pieghe delle dita (ascissa lungo il dito rispetto a ogni giuntura) e palmo
                nr = norma(np.cross(b.J['finger2-1' + l] - b.J['wrist' + l], b.J['finger5-1' + l] - b.J['wrist' + l]) * -sg); hm = np.linalg.norm(r + O_ - (b.J['wrist' + l] + b.J['finger3-2' + l]) / 2, axis=1) < 1.35; pm = np.maximum(pm, hm * ss(.0, .5, n @ nr)); dd = np.full(len(r), 9.0)
                for a in (1, 2, 3, 4, 5):
                    ca = [b.J[f'finger{a}-{c}{l}'] for c in (1, 2, 3)] + [b.C[f'finger{a}-3{l}']]; di = np.min([np.linalg.norm(r + O_ - (P0 + np.clip(((r + O_ - P0) @ (P1 - P0)) / ((P1 - P0) @ (P1 - P0)), 0, 1)[:, None] * (P1 - P0)), axis=1) for P0, P1 in zip(ca, ca[1:])], 0); k_ = (di < dd) & hm; dd[k_] = di[k_]
                    for c in range(3): pg[k_, c] = ((r + O_ - ca[c]) @ norma(ca[c + 1] - ca[c]))[k_] - (.17 if c == 0 and a > 1 else 0)
                    if a == 1: pg[k_, 0] = -9
            A['piega'], A['palmo'] = pg, pm
        o = mesh(nome, v, F, mat_pelle(nome, nome == 'testa'), A, b.T[b.FT[k]].reshape(-1, 2)); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = lv; m.boundary_smooth = 'PRESERVE_CORNERS'; out.append(valuta(o))
    return out


# ================================================================ occhi
class Quota:
    """Mappa di quota (z visto dall'alto) di una maglia, per appoggiare peli e lacrime sulla superficie."""
    def __init__(s, V, F, x, y, w, px=1200, n=None):
        s.x0, s.y0, s.w, s.px = x - w / 2, y - w / 2, w, px; Z = np.full(px * px, -9.0, np.float32); c = V[F][..., :2]; ok = ((c > [s.x0, s.y0]) & (c < [s.x0 + w, s.y0 + w])).all(2).any(1); F = F[ok]; q = V[F]; lato = np.maximum(np.linalg.norm(q[:, 2, :2] - q[:, 0, :2], axis=1), np.linalg.norm(q[:, 3, :2] - q[:, 1, :2], axis=1)) * px / w; o = np.argsort(lato); q, lato = q[o], lato[o]; i = 0
        while i < len(q):          # quadrilateri raggruppati per grandezza: campioni quanto basta
            n = int(lato[min(i + 200, len(q) - 1)] * 1.25) + 2; j = min(max(np.searchsorted(lato, (n - 1) / 1.25), i + 1), i + max(1, int(1.2e6 / n ** 2))); g = q[i:j]; i = j; t = (np.arange(n) + .5) / n; a, b = [k.ravel()[None, :, None] for k in np.meshgrid(t, t)]
            p = (g[:, :1] * (1 - a) * (1 - b) + g[:, 1:2] * a * (1 - b) + g[:, 2:3] * a * b + g[:, 3:] * (1 - a) * b).reshape(-1, 3); u, v = np.floor((p[:, 0] - s.x0) / w * px).astype(int), np.floor((p[:, 1] - s.y0) / w * px).astype(int); k = (u >= 0) & (u < px) & (v >= 0) & (v < px); np.maximum.at(Z, v[k] * px + u[k], p[k, 2])
        s.Z = Z.reshape(px, px)
    def __call__(s, x, y): return s.Z[np.clip(((np.asarray(y) - s.y0) / s.w * s.px).astype(int), 0, s.px - 1), np.clip(((np.asarray(x) - s.x0) / s.w * s.px).astype(int), 0, s.px - 1)]


RB, RL, RC = .0545, .0232, .0345          # bulbo, limbo, curvatura della cornea (unità Blender)


def profilo(r):
    """Quota della superficie bagnata rispetto al polo della sclera."""
    zs = lambda q: np.sqrt(np.maximum(RB ** 2 - q ** 2, 0)) - RB
    g = np.linspace(-RB, RB, 4001); a = np.abs(g); c = np.sqrt(np.maximum(RC ** 2 - a ** 2, 0)) - math.sqrt(RC ** 2 - RL ** 2) + zs(RL); return np.interp(r, g, gaussian_filter1d(np.where(a < RL, c, zs(a)), 40))


def centro_occhio(b, sc, lato):
    q = b.V[b.G[f'helper-{lato}-eye']]; q = sc(b.posa(q, b.W[b.G[f'helper-{lato}-eye']])); c = (q.min(0) + q.max(0)) / 2; return np.array([c[0], c[1], q[:, 2].max() - .0022 - profilo(np.zeros(1))[0] - RB])


def sguardo(C): return fra([0, 0, 1], np.array([0, 0, D]) - C)          # rotazione che porta l'occhio a guardare l'obiettivo
def pupilla(b, sc, lato): C = centro_occhio(b, sc, lato); return C + sguardo(C) @ np.array([0, 0, RB - .0125])


def occhi(b, sc, testa):
    """Bulbi con cornea rifrangente, iride dipinta fibra per fibra, sclera con vene, orlo lacrimale. Ritorna il contorno delle palpebre per le ciglia."""
    V = sc(b.posa(b.V, b.W)); m_u, m_i, m_t = mat_occhi(); bordi = []
    for lato in ('l', 'r'):
        q = V[b.G[f'helper-{lato}-eye']]; c = (q.min(0) + q.max(0)) / 2; polo = q[:, 2].max() - .0022 - profilo(np.zeros(1))[0]; c = np.array([c[0], c[1], 0]); sg = 1 if lato == 'l' else -1; cz = polo - RB
        # maglia di rivoluzione, fitta al centro
        rr = np.concatenate([np.linspace(0, RL * 1.3, 40)[1:], RB * np.sin(np.linspace(math.asin(RL * 1.3 / RB), np.pi / 2 * .98, 26))[1:]]); nt = 96; th = np.arange(nt) / nt * TAU; P = np.stack([rr[:, None] * np.cos(th), rr[:, None] * np.sin(th), np.repeat((polo + profilo(rr))[:, None], nt, 1)], -1).reshape(-1, 3); P[:, :2] += c[:2]
        z0 = polo + profilo(np.zeros(1))[0]; P = np.vstack([P, [c[0], c[1], z0]]); F = griglia(len(rr), nt); ce = len(P) - 1; T = np.stack([np.arange(nt), (np.arange(nt) + 1) % nt, np.full(nt, ce)], 1); R = np.append(np.repeat(rr, nt), 0)
        loc = np.stack([(P[:, 0] - c[0]) * sg, P[:, 1] - c[1], P[:, 2] - polo], 1); CO = np.array([c[0], c[1], cz]); G0 = sguardo(CO); P = CO + (P - CO) @ G0.T; mesh('bulbo', P, [T[:, [0, 1, 2]], F], m_u, {'r': R / RL, 'loc': loc / RB})
        # iride: cono appena concavo, uv sull'immagine quadrata; pupilla = foro nero
        ri = np.linspace(.0, 1.06, 40) * RL; zi = polo - .0125 + .0022 * (ri / RL - .4); I = np.stack([ri[:, None] * np.cos(th), ri[:, None] * np.sin(th), np.repeat(zi[:, None], nt, 1)], -1).reshape(-1, 3); uv = I[:, :2] / RL * .5 * .985 + .5; I[:, :2] += c[:2]; I = CO + (I - CO) @ G0.T; mesh('iride', I, griglia(40, nt), m_i, {'r': np.repeat(ri / RL, nt)}, uv)
        # contorno visibile: dove la pelle copre il bulbo
        w = .15; Qp = Quota(testa[0], testa[1], c[0], c[1] - .003, w, 900); Qb = Quota(np.vstack([P]), F, c[0], c[1] - .003, w, 900); vis = Qb.Z > Qp.Z; vis &= Qb.Z > -5; from_c = int(.5 * 900)
        from scipy.ndimage import label
        la, _ = label(vis); k = la[int((c[1] - Qp.y0) / w * 900) - 12, from_c]; vis = la == k; col = np.where(vis.any(0))[0]; xs = Qp.x0 + (col + .5) * w / 900; su = Qp.y0 + (900 - np.argmax(vis[::-1][:, col], 0)) * w / 900; giu = Qp.y0 + np.argmax(vis[:, col], 0) * w / 900
        su, giu = gaussian_filter1d(su, 9), gaussian_filter1d(giu, 9); print('occhio', lato, 'apertura', (xs[-1] - xs[0]) * 100, 'x', (su - giu).max() * 100, 'centro', c[:2]); bordi.append(dict(sg=sg, c=c, x=xs, su=su, giu=giu, Q=Qp, polo=polo, zb=Qb))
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
    i = Nodi('iride', rough=.55); im = bpy.data.images.load(os.path.join(H, 'iris.png'), check_existing=True); ri = i.attr('r'); c = i.img(im, i.uv(), ext='EXTEND'); c = i.n('HueSaturation', {'Color': c, 'Saturation': .82, 'Value': .52}).outputs[0]; c = i.mix(i.rng(ri, .80, 1.0, 0, .85, True), c, '#1c2a36'); c = i.mix(i.rng(ri, .415, .435, 1, 0), c, '#000000'); i.bsdf(Base_Color=c, Roughness=.7); i.set(i.b.inputs['Specular IOR Level'], i.rng(ri, .42, .45, 0, .2)); lum = i.n('RGBToBW', {0: c}).outputs[0]; i.set(i.b.inputs['Normal'], i.bump(lum, .5, .0008))
    t = Nodi('lacrima', '#ffffff', rough=.0, trans=1.0, ior=1.336); mt = t.shader(t.vetro(t.b.outputs[0])); return mu, i.m, mt


# ================================================================ peli: capelli, sopracciglia, ciglia, barba, peluria
def semina(V, F, dens, n, r):
    """n punti sulla maglia con densità per faccia `dens`. Ritorna posizioni, facce, coordinate bilineari."""
    a = np.linalg.norm(np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]), axis=1) * dens; f = np.searchsorted(np.cumsum(a) / a.sum(), r.random(n)).clip(0, len(F) - 1); u, v = r.random((2, n)); w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)[..., None]; return f, w
def su(A, F, f, w): return (A[F[f]] * w).sum(1)
def norma(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def mat_peli(nome, melanina, rosso=.35, rug=.28, chiari=0.0, var=.12):
    n = Nodi(nome); h = n.n('BsdfHairPrincipled', parametrization='MELANIN'); 
    try: h.model = 'CHIANG'
    except Exception: pass
    rnd = n.n('HairInfo').outputs['Random']
    for k, v in (('Melanin', n.rng(rnd, 0, 1, melanina - var, melanina + var)), ('Melanin Redness', rosso), ('Roughness', rug), ('Radial Roughness', .35), ('Random Roughness', .15), ('Coat', .0)):
        if k in h.inputs: n.set(h.inputs[k], v)
    n.shader(h.outputs[0]); return n.m


ATTACCO = np.array([(0, .640), (14, .665), (28, .705), (38, .69), (48, .57), (58, .37), (66, .17), (71, -.12), (79, -.16), (84, .10), (100, .12), (112, .02), (124, -.35), (140, -.75), (180, -.92)])


def capelli(b, sc, testa, seme=8, nguide=1300, nf=52000, K=15):
    """Capelli castani di media lunghezza: guide che partono dalla cute, scorrono sul cranio e ricadono sull'erba; ciocche e capelli ribelli attorno alle guide."""
    r = np.random.default_rng(seme); V, F, A = testa; R = A['riposo']; ce = R[F].mean(1); fi = np.degrees(np.arctan2(np.abs(ce[:, 0]), ce[:, 2] + .75)); y0 = np.interp(fi, *ATTACCO.T) + .018 * np.sin(ce[:, 0] * 41) + .014 * np.sin(ce[:, 0] * 97 + 1.3); dens = ss(-.055, .075, ce[:, 1] - y0) * (ce[:, 1] > -.95)
    N = normali(V, F); cute = dens > .02; vi = np.unique(F[ce[:, 1] > -1.2]); kd = cKDTree(V[vi]); HM = sc.Rz @ b.M['head'][:3, :3]; ex, ey, ez = HM.T[:, 0] * 0 + HM[:, 0], HM[:, 1], HM[:, 2]
    def radici(n): f, w = semina(V, F[cute], dens[cute], n, r); return su(V, F[cute], f, w), norma(su(N, F[cute], f, w)), su(R, F[cute], f, w)
    P, Nn, Q = radici(nguide); alto = ss(.45, .95, Q[:, 1]); fr = ss(-.55, -.15, Q[:, 2]); L = (.13 + .22 * alto + .05 * fr) * r.uniform(.70, 1.15, nguide)          # lunghezza (1 unità ≈ 28 cm)
    riga = .24; lato = np.tanh((Q[:, 0] - riga) / .10); flusso = norma(ey * (.75 * alto + .15)[:, None] + ex * (lato * (.62 * alto + .10) + .5 * np.sign(Q[:, 0]) * (1 - alto) * .35)[:, None] - ez * (.35 + .75 * (1 - alto))[:, None])
    amp = np.stack([fbm(Q, 40 + k, 6.0, 3) for k in range(3)], 1) * .42; flusso = norma(flusso + amp); ciuf = (np.abs(Q[:, 1] - np.interp(np.degrees(np.arctan2(np.abs(Q[:, 0]), Q[:, 2] + .75)), *ATTACCO.T)) < .05) & (Q[:, 1] > .50) & (fbm(Q, 77, 9.0, 1) > .15); flusso[ciuf] = norma(ex * (np.where(Q[ciuf, 0] > riga, 1.0, -1.0) * 1.0)[:, None] - ey * r.uniform(-.1, .75, (ciuf.sum(), 1)) + amp[ciuf]); L[ciuf] *= .72
    def spingi(p, h): d, i = kd.query(p, k=3); n = N[vi[i]].mean(1); q = V[vi[i]].mean(1); e = ((p - q) * n).sum(1); vic = np.linalg.norm(p - q, axis=1) < .5; return p + n * (np.maximum(h - e, 0) * vic)[:, None]
    G = np.empty((nguide, K, 3)); G[:, 0] = P; d = norma(flusso - Nn * (flusso * Nn).sum(1)[:, None] + Nn * (.35 + .55 * alto * fr)[:, None]); ds = L / (K - 1); vol = .004 + .040 * r.random(nguide) ** 1.2 * (.25 + .75 * alto); terra = .04 + .10 * r.random(nguide); fase = r.uniform(0, TAU, (nguide, 2)); ric = r.uniform(.10, .30, nguide)
    for i in range(1, K):
        t = i / (K - 1); osc = ex * np.sin(fase[:, :1] + t * 6.5) + ey * np.sin(fase[:, 1:] + t * 4.4); d = norma(d * .66 + flusso * .22 * (1 - .75 * t) + np.array([0, 0, -1.0]) * (.05 + .34 * t) + osc * (ric * .9)[:, None]); p = G[:, i - 1] + d * ds[:, None]; p = spingi(p, .003 + vol * min(1, t * 3)); p[:, 2] = np.maximum(p[:, 2], terra); d = norma(p - G[:, i - 1]); G[:, i] = G[:, i - 1] + d * ds[:, None]
    # ciocche: ogni capello segue una guida vicina, stringendosi verso la punta
    P, Nn, Q = radici(nf); kg = cKDTree(G[:, 0]); dd, ig = kg.query(P + r.normal(0, .006, P.shape), k=1); t = np.linspace(0, 1, K); ribelle = r.random(nf) < .05; cioc = np.where(ribelle, .1, r.uniform(.50, .95, nf)); lun = r.uniform(.62, 1.0, nf) ** .8
    s = np.minimum(lun[:, None] * t[None], .9999) * (K - 1); i0 = s.astype(int); a = (s - i0)[..., None]; C = G[ig[:, None], i0] * (1 - a) + G[ig[:, None], i0 + 1] * a; off = P - G[ig, 0]; C = C + off[:, None] * (1 - cioc[:, None] * t[None] ** .8)[..., None]
    f1 = r.uniform(0, TAU, (nf, 3)); fq = r.uniform(3, 9, (nf, 3)); am = np.where(ribelle, .016, .0028) * r.uniform(.4, 1.6, nf); C += (np.sin(f1[:, None] + fq[:, None] * t[None, :, None]) - np.sin(f1)[:, None]) * (am[:, None] * t[None] ** .8)[..., None]; C[ribelle] += (Nn[ribelle, None] * .035 * r.random((ribelle.sum(), 1, 1))) * t[None, :, None] ** 1.5
    C[..., 2] = np.maximum(C[..., 2], .03); peli('capelli', C, np.repeat((np.linspace(1, .45, K) * .00020)[None], nf, 0) * r.uniform(.8, 1.2, nf)[:, None], mat_peli('capelli', .69, .17, .30, var=.09))


class Faccia:
    """Dalle coordinate del viso a riposo (x, y in dm, origine fra gli occhi) alla superficie della testa in posa."""
    def __init__(s, b, sc, testa): V, F, A = testa; N = normali(V, F); R = A['riposo']; k = np.where((R[:, 2] > -.62) & (R[:, 1] > -1.45) & (R[:, 1] < .8))[0]; nr = normali(R, F); k = k[nr[k, 2] > .08]; s.V, s.N, s.kd = V[k], N[k], cKDTree(R[k, :2]); s.M = sc.Rz @ b.M['head'][:3, :3]; s.ex, s.ey, s.ez = s.M[:, 0], s.M[:, 1], s.M[:, 2]
    def __call__(s, x, y): d, i = s.kd.query(np.stack([x, y], 1), k=4); w = 1 / (d + 1e-4) ** 2; w = (w / w.sum(1, keepdims=True))[..., None]; return (s.V[i] * w).sum(1), norma((s.N[i] * w).sum(1))


def peluria(b, sc, testa, arti, bordi, seme=3):
    r = np.random.default_rng(seme); fa = Faccia(b, sc, testa); scuro = mat_peli('sopracciglia', .86, .10, .40, var=.09); K = 7; t = np.linspace(0, 1, K)[None, :, None]
    def pianta(P, N, d, L, alza, piega): d = norma(d - N * (d * N).sum(1)[:, None]); L = L[:, None, None]; return P[:, None] - N[:, None] * .0004 + L * (d[:, None] * t * np.cos(alza)[:, None, None] + N[:, None] * (np.sin(alza)[:, None, None] * t - piega * t ** 2))
    # sopracciglia
    X, RR = [], []
    for sg in (-1, 1):
        n = 880; c = curva([(.090, .112), (.20, .130), (.31, .140), (.41, .131), (.500, .098)], 200); u = r.beta(1.15, 1.35, n); i = (u * 199).astype(int); v = np.clip(r.normal(0, .56, n), -1.35, 1.35); sp = np.interp(u, (0, .12, .45, .8, 1), (.026, .042, .040, .028, .012)); x = c[i, 0] + r.normal(0, .004, n); y = c[i, 1] + v * sp + (.004 * sg if sg < 0 else 0); P, N = fa(sg * x, y)
        ang = np.radians(np.interp(u, (0, .15, .45, .8, 1), (78, 42, 18, -4, -20)) - v * np.interp(u, (0, .3, 1), (4, 24, 14)) + r.normal(0, 13, n)); d = fa.ex * (sg * np.cos(ang))[:, None] + fa.ey * np.sin(ang)[:, None]; L = np.interp(u, (0, .3, 1), (.024, .033, .024)) * r.uniform(.45, 1.15, n); X.append(pianta(P, N, d, L, np.radians(r.uniform(12, 30, n)), .22)); RR.append(np.outer(r.uniform(.75, 1.1, n), np.linspace(1, .30, K)) * .00023)
    peli('sopracciglia', np.concatenate(X), np.concatenate(RR), scuro)
    # ciglia: partono dal bordo esterno della palpebra, a piccoli gruppi
    X, RR = [], []
    for B in bordi:
        sg = B['sg']; w0, w1 = B['x'][0], B['x'][-1]; esterno = (lambda q: q if sg > 0 else 1 - q)          # 0 = angolo interno
        for sopra, n in ((True, 84), (False, 50)):
            u = np.sort(r.uniform(.13, .985, n)); u += .0055 * np.sin(u * 118 + 1); q = u if sg > 0 else 1 - u; x = w0 + (w1 - w0) * q; ym = np.interp(x, B['x'], B['su' if sopra else 'giu']); y = ym + (.0022 if sopra else -.0026) + r.normal(0, .0005, n); z = np.maximum(B['Q'](x, y), B['Q'](x, y + (.0030 if sopra else -.0020))); z = np.where(z > 0, z, B['zb'](x, y) + .002); L = (np.interp(u, (0, .3, .75, 1), (.011, .018, .022, .018)) if sopra else np.interp(u, (0, .5, 1), (.005, .009, .011))) * r.uniform(.60, 1.12, n); s = t[..., 0]; fan = ((q - .5) * 1.5 + r.normal(0, .14, n))[:, None] + .25 * np.sin(u * 90 + 1)[:, None] * s
            if sopra: dx, dy, dz = fan * .55 * s, -.22 * s + .84 * s ** 1.9, .92 * np.sin(1.35 * s)
            else: dx, dy, dz = fan * .6 * s, -.62 * s - .10 * s ** 2, .62 * s - .30 * s ** 2
            X.append(np.stack([x[:, None] + L[:, None] * dx, y[:, None] + L[:, None] * dy, z[:, None] - .0002 + L[:, None] * dz], -1)); RR.append(np.outer(r.uniform(.8, 1.1, n), np.linspace(1, .15, K)) * (.00024 if sopra else .00016))
    peli('ciglia', np.concatenate(X), np.concatenate(RR), mat_peli('ciglia', .97, .02, .35, var=.02))
    # barba corta e peluria del viso
    V, F, A = testa; R = A['riposo']; N = normali(V, F); ce = R[F].mean(1); giu = -fa.ey; K = 4; t = np.linspace(0, 1, K)[None, :, None]
    dn = barba_densa(ce[:, 0], ce[:, 1]) * ((np.abs(ce[:, 0]) < .70) | (ce[:, 1] < -.5)) * (ce[:, 2] > -.80) * ss(-1.58, -1.12, ce[:, 1]) ** 1.5 ; n = 17000; f, w = semina(V, F, dn, n, r); P, Nn, Q = su(V, F, f, w), norma(su(N, F, f, w)), su(R, F, f, w); d = giu + fa.ex * (np.sign(Q[:, 0]) * .25 * (np.abs(Q[:, 0]) > .1))[:, None] + r.normal(0, .35, P.shape); peli('barba', pianta(P, Nn, d, r.uniform(.0040, .0092, n), np.radians(r.uniform(22, 55, n)), .15), np.repeat([[.00027, .00026, .00023, .00015]], n, 0) * r.uniform(.7, 1.15, n)[:, None], mat_peli('barba', .80, .35, .35, var=.14))
    dn = (ce[:, 2] > -.8) * (ce[:, 1] < .7) * (ce[:, 1] > -1.4) * (1 - A['labbra'][F].mean(1)) * 1.0; n = 9000; f, w = semina(V, F, dn, n, r); P, Nn, Q = su(V, F, f, w), norma(su(N, F, f, w)), su(R, F, f, w); peli('lanugine', pianta(P, Nn, giu * .7 + fa.ex * np.sign(Q[:, :1]) * .7 + r.normal(0, .3, P.shape), r.uniform(.004, .010, n), np.radians(r.uniform(15, 40, n)), .2), np.repeat([[.00006, .00005, .00004, .00003]], n, 0), mat_peli('lanugine', .16, .3, .4, var=.05))
    # braccia e gambe
    V, F, A = arti; R = A['riposo'] + occhi_rif(b); N = normali(V, F); ce = R[F].mean(1); nr = normali(R, F)[F].mean(1); K = 6; t = np.linspace(0, 1, K)[None, :, None]; X, RR = [], []
    for l, sg in (('.L', 1), ('.R', -1)):
        for o1, o2, n, dors in (('lowerarm01', 'wrist', 2600, True), ('lowerleg01', 'foot', 7600, False), ('upperleg02', 'lowerleg01', 1800, False), ('upperarm02', 'lowerarm01', 350, True)):
            a, c = b.J[o1 + l], b.J[o2 + l]; ax = c - a; u = ((ce - a) @ ax) / (ax @ ax); dist = np.linalg.norm(ce - a - np.clip(u, 0, 1)[:, None] * ax, axis=1); dn = ss(-.05, .15, u) * ss(1.02, .85, u) * (dist < 1.1) * (ce[:, 0] * sg > 0) * ((.12 + .88 * ss(.2, -.5, nr[:, 2])) if dors else 1.0) * np.clip(.7 + .6 * fbm(ce, 9, 5, 2), .1, 2); f, w = semina(V, F, dn, n, r); P, Nn = su(V, F, f, w), norma(su(N, F, f, w)); d = norma(sc(b.dove(o2 + l)[None])[0] - sc(b.dove(o1 + l)[None])[0])[None] + np.cross(Nn, norma(sc(b.dove(o2 + l)[None])[0] - sc(b.dove(o1 + l)[None])[0])) * .35 + r.normal(0, .30, P.shape); L = r.uniform(.022, .058, n) * (.75 if dors else 1.0); X.append(pianta(P, Nn, d, L, np.radians(r.uniform(12, 38, n)), .28)); RR.append(np.outer(r.uniform(.6, 1.1, n), np.linspace(1, .3, K)) * .00024)
    peli('peli', np.concatenate(X), np.concatenate(RR), mat_peli('peli', .74, .30, .35, var=.13))


# ================================================================ prato: ogni filo ha costola, piega e curvatura proprie
def fili(base, az, L, w0, alza, piega, giro, sem, ns=6, terra=None, largo=5):
    """Nastro per ogni filo d'erba. base (n,2|3); az azimut; alza = elevazione iniziale; piega = curvatura verso terra; giro = torsione. Ritorna V, F, uv, seme per vertice."""
    n = len(az); t = np.linspace(0, 1, ns + 1) ** .92; th = alza[:, None] - piega[:, None] * (t[None] ** 1.25); ds = np.diff(np.concatenate([[0], t]))[None] * L[:, None]; r = np.cumsum(np.cos(th) * ds, 1); z = np.cumsum(np.sin(th) * ds, 1); r -= r[:, :1]; z -= z[:, :1]
    c, s = np.cos(az)[:, None], np.sin(az)[:, None]; P = np.stack([base[:, :1] + r * c, base[:, 1:2] + r * s, z + (base[:, 2:3] if base.shape[1] > 2 else 0)], -1); T = np.stack([np.cos(th) * c, np.cos(th) * s, np.sin(th)], -1); S = np.stack([-s + 0 * th, c + 0 * th, 0 * th], -1); Nn = np.cross(S, T); g = (giro[:, None] * t[None])[..., None]; S, Nn = S * np.cos(g) + Nn * np.sin(g), Nn * np.cos(g) - S * np.sin(g)
    w = w0[:, None] * np.minimum(1, .55 + 1.6 * t[None]) * (1 - t[None] ** 2.6) + 1e-5; cx, cz = (np.array([-1, -.33, 0, .33, 1.0]), np.array([.30, .05, -.10, .05, .30])) if largo == 5 else (np.array([-1, 0, 1.0]), np.array([.28, -.10, .28])); V = P[:, :, None] + S[:, :, None] * (cx * w[..., None])[..., None] * .5 + Nn[:, :, None] * (cz * w[..., None])[..., None] * .5; m = largo; V = V.reshape(-1, 3)
    if terra is not None: V[:, 2] = np.maximum(V[:, 2], terra)
    k = np.arange(n)[:, None, None] * ((ns + 1) * m) + np.arange(ns)[None, :, None] * m + np.arange(m - 1)[None, None]; F = np.stack([k, k + 1, k + m + 1, k + m], -1).reshape(-1, 4); uv = np.stack(np.broadcast_arrays((cx * .5 + .5)[None, None], t[None, :, None]), -1); uv = np.broadcast_to(uv, (n, ns + 1, m, 2)).reshape(-1, 2); return V, F, uv, np.repeat(sem, (ns + 1) * m)


def mat_erba():
    n = Nodi('erba', rough=.42); se, uv = n.attr('sem'), n.n('SeparateXYZ', {0: n.uv()}); u, v = uv.outputs[0], uv.outputs[1]; oi = n.n('ObjectInfo').outputs['Random']; pos = n.pos(); eta = n.math('FRACT', n.add(se, n.mul(oi, .37)))
    zona = n.noise(n.scala(pos, (1, 1, 0)), .55, 3); zona2 = n.noise(n.scala(pos, (1, 1, 0)), 2.6, 2)
    c = n.ramp(eta, [(0, '#528447'), (.22, '#6ca35a'), (.45, '#86b869'), (.66, '#9ec479'), (.82, '#b2ca89'), (.905, '#c0c28c'), (.93, '#c9b78a'), (1, '#d8c8a4')]); c = n.mix(n.rng(zona, .35, .68, 0, .45), c, n.mix(1.0, c, '#d9d08a', 'MULTIPLY')); c = n.mix(n.rng(zona2, .4, .7, 0, .30), c, n.mix(1.0, c, '#9fc48a', 'MULTIPLY'))
    base = n.rng(v, 0, .28, .75, 0, True); c = n.mix(base, c, '#a9b777'); punta = n.mul(n.rng(v, .80, .99, 0, 1, True), n.rng(n.math('FRACT', n.mul(se, 7.31)), .55, .8, 0, .9)); c = n.mix(punta, c, '#a98f58')          # base chiara, qualche punta secca
    lat = n.math('ABSOLUTE', n.math('SUBTRACT', u, .5)); cost = n.rng(lat, .0, .075, 1, 0, True); ven = n.math('SINE', n.mul(u, 92.0)); c = n.mix(n.mul(cost, .38), c, n.mix(1.0, c, '#fff2b8', 'SOFT_LIGHT')); c = n.mix(n.rng(ven, -1, 1, 0, .16), c, n.mix(1.0, c, '#8fae6a', 'MULTIPLY'))
    mac = n.voro(n.vadd(n.n('CombineXYZ', {0: n.mul(u, 1.0), 1: n.mul(v, 9.0)}).outputs[0], n.n('CombineXYZ', {0: n.mul(se, 91.0)}).outputs[0]), 2.2); c = n.mix(n.mul(n.rng(mac, .10, .16, 1, 0, True), n.rng(n.math('FRACT', n.mul(se, 3.7)), .6, .7, 0, .7)), c, '#7d6a3a')
    ril = n.add(n.mul(ven, .5), n.mul(cost, 1.6)); nb = n.bump(ril, .55, .0007); n.bsdf(Base_Color=c, Normal=nb, Roughness=n.rng(n.noise(pos, 30, 2), .3, .7, .34, .55)); n.b.inputs['Specular IOR Level'].default_value = .45
    tr = n.n('BsdfTranslucent', {'Color': n.mix(1.0, c, '#e6f08a', 'MULTIPLY'), 'Normal': nb}).outputs[0]; n.shader(n.n('MixShader', {0: .42, 1: n.b.outputs[0], 2: tr}).outputs[0]); return n.m


def istanze(nome, pezzi, P, rot, sc, idx=None):
    """Sparge i pezzi (oggetti) sui punti P con rotazione (n,3) e scala, tramite nodi geometria."""
    col = bpy.data.collections.new(nome + '_pezzi')
    for o in pezzi:
        for c in list(o.users_collection): c.objects.unlink(o)
        col.objects.link(o)
    me = bpy.data.meshes.new(nome); me.vertices.add(len(P)); me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel())
    for k, a, t, c in (('rot', rot, 'FLOAT_VECTOR', 'vector'), ('sca', sc, 'FLOAT', 'value'), ('idx', idx if idx is not None else np.arange(len(P)) % len(pezzi), 'INT', 'value')): me.attributes.new(k, t, 'POINT').data.foreach_set(c, np.asarray(a, np.int32 if t == 'INT' else np.float32).ravel())
    o = bpy.data.objects.new(nome, me); bpy.context.collection.objects.link(o); g = bpy.data.node_groups.new(nome, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N, L = g.nodes, g.links
    i, u = N.new('NodeGroupInput'), N.new('NodeGroupOutput'); ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = col; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True; ip = N.new('GeometryNodeInstanceOnPoints'); ip.inputs['Pick Instance'].default_value = True
    def att(n, t): a = N.new('GeometryNodeInputNamedAttribute'); a.data_type = t; a.inputs['Name'].default_value = n; return a.outputs['Attribute']
    L.new(i.outputs[0], ip.inputs['Points']); L.new(ci.outputs[0], ip.inputs['Instance']); L.new(att('idx', 'INT'), ip.inputs['Instance Index']); er = N.new('FunctionNodeEulerToRotation'); L.new(att('rot', 'FLOAT_VECTOR'), er.inputs[0]); L.new(er.outputs[0], ip.inputs['Rotation']); L.new(att('sca', 'FLOAT'), ip.inputs['Scale']); L.new(ip.outputs[0], u.inputs[0]); o.modifiers.new('g', 'NODES').node_group = g; return o


def ciuffi(r, m, nt=12, nb=68, R=.095):
    """Zolle di fili vivi e di paglia, da istanziare."""
    out = []
    for k in range(nt):
        q = R * np.sqrt(r.random(nb)); a = r.uniform(0, TAU, nb); B = np.stack([q * np.cos(a), q * np.sin(a)], 1); gr = r.gamma(3, .33, nb); L = np.clip(.115 + .085 * gr * .55 + r.normal(0, .015, nb), .06, .30); A = fili(B, r.uniform(0, TAU, nb), L, r.uniform(.0055, .0108, nb), r.uniform(1.0, 1.5, nb), r.uniform(.5, 1.9, nb), r.normal(0, 1.1, nb), r.random(nb) * .90, 6, .004)
        n2 = 12; q = R * np.sqrt(r.random(n2)); a = r.uniform(0, TAU, n2); C = fili(np.stack([q * np.cos(a), q * np.sin(a), r.uniform(.004, .035, n2)], 1), r.uniform(0, TAU, n2), r.uniform(.08, .2, n2), r.uniform(.006, .011, n2), r.uniform(-.1, .3, n2), r.uniform(-.1, .5, n2), r.normal(0, 1.5, n2), r.uniform(.93, 1.0, n2), 5, .003)
        V = np.vstack([A[0], C[0]]); F = np.vstack([A[1], C[1] + len(A[0])]); o = mesh(f'zolla{k:02d}', V, F, m, {'sem': np.concatenate([A[3], C[3]])}, np.vstack([A[2], C[2]])); out.append(o)
    return out


def mat_suolo():
    n = Nodi('suolo', rough=.95); p = n.pos(); a, b = n.noise(p, 5, 6, .7), n.noise(p, 38, 4, .7); c = n.ramp(a, [(.3, '#1d160d'), (.5, '#33281a'), (.7, '#4b3e27')]); c = n.mix(n.rng(b, .45, .7, 0, .6), c, '#5b5a2c'); n.bsdf(Base_Color=c, Normal=n.bump(n.add(a, b), .8, .02)); return n.m


def prato(corpo, seme=21):
    """Prato attorno e sotto il corpo. corpo = lista di (V, F) di tutto ciò che poggia sull'erba."""
    r = np.random.default_rng(seme); m = mat_erba(); bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, 0)); bpy.context.object.data.materials.append(mat_suolo())
    from scipy.ndimage import distance_transform_edt as edt
    px = 1100; Z = np.full((px, px), -9.0)
    for V, F in corpo: Z = np.maximum(Z, Quota(V, F, 0, 0, 11, px).Z)
    den = Z > -5; dist = edt(~den) - edt(den); q = lambda x, y, A: A[np.clip(((y + 5.5) / 11 * px).astype(int), 0, px - 1), np.clip(((x + 5.5) / 11 * px).astype(int), 0, px - 1)]          # distanza con segno dalla sagoma, in unità di scena
    gy, gx = np.gradient(gaussian_filter(dist, 3))
    s = .118; g = np.arange(-5.7, 5.7, s); X, Y = np.meshgrid(g, g); X = X + (np.arange(len(g))[:, None] % 2) * s / 2; P = np.stack([X.ravel(), Y.ravel()], 1) + r.normal(0, s * .28, (X.size, 2)); d = q(P[:, 0], P[:, 1], dist); P = P[(d > 13) | (np.abs(P) > 5.4).any(1)]; n = len(P)
    alt = .82 + .30 * np.clip(fbm(P, 4, .9, 3) * .5 + .5, 0, 1) + r.normal(0, .08, n); istanze('erba', ciuffi(r, m), np.column_stack([P, np.zeros(n)]), np.column_stack([r.normal(0, .10, (n, 2)), r.uniform(0, TAU, n)]), alt, r.integers(0, 12, n))
    # corona attorno al corpo: fili piegati in fuori dal peso, altri che scavalcano il bordo
    A = (dist > -3) & (dist < 24); yy, xx = np.where(A); nb = int(len(xx) * 1e-4 * 4300); i = r.integers(0, len(xx), nb); B = np.stack([(xx[i] + r.random(nb)) / px * 11 - 5.5, (yy[i] + r.random(nb)) / px * 11 - 5.5], 1); d = q(B[:, 0], B[:, 1], dist); k = r.random(nb) < np.where(d > 12, 1 - (d - 12) / 14, 1); B, d = B[k], d[k]; nb = len(B)
    nx, ny = q(B[:, 0], B[:, 1], gx), q(B[:, 0], B[:, 1], gy); fuo = np.arctan2(ny, nx); vicino = ss(16, 2, d); dentro = r.random(nb) < .36; az = np.where(dentro, fuo + np.pi + r.normal(0, .8, nb), fuo + r.normal(0, .75, nb)); az = np.where(r.random(nb) < vicino, az, r.uniform(0, TAU, nb)); L = np.clip(r.normal(.185, .04, nb), .07, .30) * np.where(d < 1, .7, 1)
    V, F, uv, se = fili(B, az, L, r.uniform(.0055, .0108, nb), np.where(dentro, r.uniform(1.05, 1.5, nb), r.uniform(.65, 1.4, nb)), r.uniform(.5, 1.8, nb), r.normal(0, 1.1, nb), r.random(nb) * .93, 6, .004, 3); mesh('corona', V, F, m, {'sem': se}, uv); return dist, q


# ================================================================ margherite e trifogli
def lamina(L, W, forma, alza, piega, conca, ns=7, nt=4):
    """Petali o foglioline: griglia ns×2nt con profilo di larghezza forma(s). Ritorna V (n,…,3) nel piano xz del pezzo, F, uv."""
    s = np.linspace(0, 1, ns); t = np.linspace(-1, 1, 2 * nt + 1); th = alza[:, None] - piega[:, None] * s[None]; ds = np.r_[0, np.diff(s)][None] * L[:, None]; r, z = np.cumsum(np.cos(th) * ds, 1), np.cumsum(np.sin(th) * ds, 1); sx = r[:, :, None] * np.ones(len(t)); sy = (W[:, None] * forma(s)[None])[..., None] * t * .5; sz = z[:, :, None] + (conca[:, None, None] * W[:, None, None] * (t ** 2)[None, None]) * np.sin(np.pi * np.clip(s, .1, .95))[None, :, None]
    V = np.stack([sx, sy, sz], -1); n, m = len(L), len(t); k = np.arange(n)[:, None, None] * (ns * m) + np.arange(ns - 1)[None, :, None] * m + np.arange(m - 1)[None, None]; F = np.stack([k, k + m, k + m + 1, k + 1], -1).reshape(-1, 4); uv = np.stack(np.broadcast_arrays(t[None, None] * .5 + .5, s[None, :, None]), -1); return V, F, np.broadcast_to(uv, (n, ns, m, 2)).reshape(-1, 2)
def gira(V, az, C): c, s = np.cos(az), np.sin(az); c, s = c.reshape(-1, *[1] * (V.ndim - 2)), s.reshape(-1, *[1] * (V.ndim - 2)); return np.stack([V[..., 0] * c - V[..., 1] * s, V[..., 0] * s + V[..., 1] * c, V[..., 2]], -1) + C
def stelo(p0, p1, r0, curv, k=10, m=8): t = np.linspace(0, 1, k)[:, None]; P = p0 * (1 - t) + p1 * t + curv * np.sin(t * np.pi); X, F, uv = nastro(P, np.tile([[1.0, .2, 0]], (k, 1)), r0 * 2, r0 * 2, m // 2); return X, F


def fiori(q, dist, seme=9):
    r = np.random.default_rng(seme); n = Nodi('petalo', '#f4f2ee', rough=.55); k = n.n('SeparateXYZ', {0: n.uv()}); u, v = k.outputs[0], k.outputs[1]; ve = n.math('SINE', n.mul(u, 34.0)); c = n.mix(n.rng(v, .0, .25, .5, 0), '#f3f1ec', '#dfe3c4'); c = n.mix(n.mul(n.rng(v, .82, 1, 0, .5), n.rng(n.attr('sem'), .45, .8)), c, '#e6a9bd'); n.bsdf(Base_Color=c, Normal=n.bump(ve, .35, .0006)); tr = n.n('BsdfTranslucent', {'Color': '#f3f0e6'}).outputs[0]; n.shader(n.n('MixShader', {0: .35, 1: n.b.outputs[0], 2: tr}).outputs[0]); mp = n.m
    n = Nodi('disco', '#e3ad1d', rough=.6, sss=.4, sss_scale=.004); n.bsdf(Base_Color=n.ramp(n.attr('sem'), [(0, '#c98a10'), (.5, '#e6b01f'), (1, '#f2cf4a')])); md = n.m; ms = Nodi('stelo', '#6f8f45', rough=.5).m
    n = Nodi('trifoglio', rough=.5); k = n.n('SeparateXYZ', {0: n.uv()}); u, v = n.math('ABSOLUTE', n.math('SUBTRACT', k.outputs[0], .5)), k.outputs[1]; seg = n.rng(n.math('ABSOLUTE', n.math('SUBTRACT', v, n.math('SUBTRACT', .58, n.mul(u, .55)))), .02, .10, 1, 0, True); ner = n.math('SINE', n.mul(n.math('SUBTRACT', v, n.mul(u, 1.1)), 75.0)); c = n.ramp(n.attr('sem'), [(0, '#3c6a2b'), (.6, '#55853a'), (1, '#75a04a')]); c = n.mix(n.mul(seg, .5), c, '#b9cfa0'); c = n.mix(n.rng(ner, .4, 1, 0, .22), c, '#93b56c'); c = n.mix(n.rng(u, 0, .03, .5, 0), c, '#9dbb74'); nb = n.bump(n.add(ner, n.rng(u, 0, .03, 2, 0)), .4, .0007); n.bsdf(Base_Color=c, Normal=nb); tr = n.n('BsdfTranslucent', {'Color': n.mix(1.0, c, '#e8f290', 'MULTIPLY')}).outputs[0]; n.shader(n.n('MixShader', {0: .38, 1: n.b.outputs[0], 2: tr}).outputs[0]); mt = n.m
    P, S, D, T = [[], [], [], [], 0], [[], [], 0], [[], [], [], 0], [[], [], [], [], 0]
    def agg(X, V, F, *a):
        V = V.reshape(-1, 3); X[0].append(V); X[1].append(F + X[-1]); X[-1] += len(V); [X[2 + i].append(q_) for i, q_ in enumerate(a)]
    dove = [(303, 516), (292, 531), (318, 540), (690, 498), (706, 511), (742, 620), (331, 668), (352, 655), (250, 300), (640, 168), (655, 180), (791, 452), (402, 128), (215, 640), (680, 760), (540, 690), (525, 742), (383, 560), (830, 560), (180, 470)]
    for x, y in dove:
        c = np.array(B2(x, y)); 
        if q(c[:1], c[1:], dist)[0] < 6: continue
        h = r.uniform(.17, .27); inc = r.normal(0, .035, 2); C = np.array([c[0] + inc[0], c[1] + inc[1], h]); R = r.uniform(.030, .039); np_ = r.integers(30, 44); az = np.arange(np_) / np_ * TAU + r.normal(0, .06, np_); strato = np.arange(np_) % 2; ap = r.uniform(-.05, .35); se = r.random(np_) * .4 + r.uniform(0, .6)
        V, F, uv = lamina(R * r.uniform(.86, 1.06, np_), R * r.uniform(.20, .27, np_), lambda s: np.sqrt(np.clip(1 - (2 * np.clip(s, 0, 1) ** 1.25 - 1) ** 6, .02, 1)) * (.55 + .45 * s), ap + .10 * strato + r.normal(0, .10, np_), r.uniform(-.1, .5, np_), r.uniform(-.12, .18, np_)); V = V + [R * .20, 0, 0]; V = gira(V, az, 0); tilt = asse([-inc[1], inc[0], 1e-4], 14 * r.random() + 4); agg(P, V.reshape(-1, 3) @ tilt.T + C, F, uv, np.repeat(se, V.shape[1] * V.shape[2]))
        nf = 130; i = np.arange(nf); rr = R * .33 * np.sqrt((i + .5) / nf); a = i * 2.39996; zz = R * .16 * (1 - (rr / (R * .33)) ** 2); a6 = np.arange(6) / 6 * TAU; g = R * .030; b1 = np.stack([(rr * np.cos(a))[:, None] + g * np.cos(a6), (rr * np.sin(a))[:, None] + g * np.sin(a6), zz[:, None] + 0 * a6], -1); b2 = np.stack([(rr * np.cos(a))[:, None] + g * .55 * np.cos(a6), (rr * np.sin(a))[:, None] + g * .55 * np.sin(a6), zz[:, None] + g * 1.5 + 0 * a6], -1); top = np.stack([rr * np.cos(a), rr * np.sin(a), zz + g * 1.75], -1)[:, None]; top = np.repeat(top, 6, 1); V = np.stack([b1, b2, top], 1); k = i[:, None, None] * 18 + np.arange(2)[None, :, None] * 6 + np.arange(6)[None, None]; k2 = i[:, None, None] * 18 + np.arange(2)[None, :, None] * 6 + ((np.arange(6) + 1) % 6)[None, None]; F = np.stack([k, k2, k2 + 6, k + 6], -1).reshape(-1, 4); agg(D, V.reshape(-1, 3) @ tilt.T + C + [0, 0, .001], F, np.repeat(np.clip(1 - rr / (R * .33) + r.normal(0, .15, nf), 0, 1), 18))
        V, F = stelo(np.array([c[0], c[1], 0]), C - [0, 0, .001], .0038, np.array([*r.normal(0, .012, 2), 0])); agg(S, V, F)
    for x, y, ra, m in ((318, 610, 26, 26), (712, 560, 30, 30), (355, 215, 20, 16), (770, 700, 24, 20), (236, 505, 18, 12), (612, 770, 16, 12), (655, 235, 16, 12), (525, 800, 14, 9)):
        for _ in range(m):
            c = np.array(B2(x + r.normal(0, ra * .55), y + r.normal(0, ra * .55)))
            if q(c[:1], c[1:], dist)[0] < 4: continue
            h = r.uniform(.10, .20); C = np.array([c[0] + r.normal(0, .03), c[1] + r.normal(0, .03), h]); R = r.uniform(.034, .058); az = r.uniform(0, TAU) + np.array([0, TAU / 3, 2 * TAU / 3]) + r.normal(0, .06, 3); V, F, uv = lamina(R * r.uniform(.95, 1.05, 3), R * r.uniform(.86, 1.0, 3), lambda s: np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** .85 * .80 + .02) ** .75, .03, 1), r.uniform(-.05, .35, 3), r.uniform(-.1, .45, 3), r.uniform(.05, .22, 3), 9, 5); t = np.linspace(-1, 1, 11); s = np.linspace(0, 1, 9); V[..., 0] -= (R * .15 * np.exp(-(t / .30) ** 2)[None, None] + R * .10 * (np.abs(t) ** 3)[None, None]) * (s[None, :, None] ** 5); V = gira(V, az, 0); tilt = asse([*r.normal(0, 1, 2), 1e-4], r.uniform(0, 16)); agg(T, V.reshape(-1, 3) @ tilt.T + C, F, uv, np.full(V.size // 3, r.random())); V, F = stelo(np.array([c[0], c[1], 0]), C, .0030, np.array([*r.normal(0, .015, 2), 0])); agg(S, V, F)
    j = np.concatenate; mesh('petali', j(P[0]), j(P[1]), mp, {'sem': j(P[3])}, j(P[2])); mesh('dischi', j(D[0]), j(D[1]), md, {'sem': j(D[2])}); mesh('steli', j(S[0]), j(S[1]), ms); mesh('trifogli', j(T[0]), j(T[1]), mt, {'sem': j(T[3])}, j(T[2]))


def B2(x, y): return (x - 500) / 100, (500 - y) / 100


# ================================================================ scarpe da ginnastica, lacci e calzini
def nastro(P, N, larg, spess, m=7):
    """Laccio piatto: P (k,3) asse, N (k,3) normale. Ritorna V, F, uv (u attraverso, v = lunghezza)."""
    T = norma(np.gradient(P, axis=0)); S = norma(np.cross(T, N)); N = np.cross(S, T); a = np.arange(2 * m) / (2 * m) * TAU; x, z = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6 * larg / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8 * spess / 2; V = P[:, None] + S[:, None] * x[None, :, None] + N[:, None] * z[None, :, None]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; uv = np.stack([np.broadcast_to(x / larg + .5, V.shape[:2]), np.broadcast_to(l[:, None], V.shape[:2])], -1); return V.reshape(-1, 3), griglia(len(P), 2 * m), uv.reshape(-1, 2)


def disegno_scarpa(px=1500):
    """Pannelli, cuciture e traforo della tomaia dipinti sulle UV: rilievo (mm) e maschera blu del tallone."""
    g = (np.arange(px) + .5) / px; X, Y = np.meshgrid(g, g); X, Y = X.astype(np.float32), Y.astype(np.float32); R = np.zeros((px, px), np.float32); B = np.zeros_like(R); Q = np.stack([X, Y], -1).reshape(-1, 2)
    def pannello(P, alt, blu=False, punti=2):
        nonlocal R, B
        C = curva(P, 900); k = cKDTree(C); box = (X > C[:, 0].min() - .04) & (X < C[:, 0].max() + .04) & (Y > C[:, 1].min() - .04) & (Y < C[:, 1].max() + .04); d, i = k.query(Q[box.ravel()]); T = np.gradient(C, axis=0); lato = np.sign(T[i, 0] * (Q[box.ravel()][:, 1] - C[i, 1]) - T[i, 1] * (Q[box.ravel()][:, 0] - C[i, 0])); s = d * lato; est = ss(.0025, -.0025, np.abs(s) - 9) * 0; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))][i]
        r = np.where((i > 2) & (i < 897), alt * ss(-.0012, .0012, s) * ss(.05, .012, s) - .25 * np.exp(-((s + .0018) / .0016) ** 2), 0)
        for j in range(punti): o = .0065 + .0065 * j; r += np.exp(-((s - o) / .0011) ** 2) * (.30 * ss(-.2, .5, np.sin(l / .0072 * TAU)) - .16)
        R[box] += r.astype(np.float32)
    for sg in (1, -1):
        m = lambda P: [(.494 + sg * x, y) for x, y in P][::sg]
        pannello(m([(.062, .505), (.052, .40), (.045, .29), (.048, .235), (.03, .215), (0, .208)]), .45); pannello(m([(.135, .53), (.125, .42), (.115, .30), (.10, .22), (.065, .175), (0, .160)])[::-1], .45); pannello(m([(.365, .70), (.33, .60), (.335, .52), (.37, .44)])[::-1], .5); pannello(m([(.27, .16), (.17, .125), (.09, .095), (0, .088)])[::-1], .4)
        for k in range(5): pannello(m([(.150 + .028 * k, .46), (.170 + .030 * k, .37), (.195 + .028 * k, .29)]), .0, punti=1)
    B = ss(.335, .345, np.abs(X - .494)) * ss(.42, .44, Y); xx = np.abs(X - .494)
    for i in range(6):
        for j in range(-5 + i // 2, 6 - i // 2): R -= .8 * np.exp(-(((X - .494 - j * .013) ** 2 + (Y - .105 - i * .0085) ** 2) / .0022 ** 2))
    return R, B


def scarpe(b, sc):
    r = np.random.default_rng(6); V, W, F, FT, uv = b.proxy('shoes05'); u = uv[FT].mean(1); calz = (u[:, 0] > .77) & (u[:, 1] < .15); suola = (u[:, 1] > .72) & (u[:, 0] > .25) & ~calz; C = uv[FT]; tutto = []
    R, Bl = memo(disegno_scarpa); iR, iB = immagine('scarpaR', R * .25 + .5, True), immagine('scarpaB', Bl)
    n = Nodi('pelle_scarpa', '#e9e6df', rough=.42); ri = n.attr('riposo', 'Vector'); u = n.uv(); b1 = n.bump(n.img(iR, u), 1.0, .0150); gr = n.voro(n.warp(ri, 30, .01), 62, 'DISTANCE_TO_EDGE'); nb = n.bump(n.add(n.mul(n.rng(gr, 0, .16), .6), n.mul(n.noise(ri, 26, 4), .7)), .5, .0024, b1); sp = n.noise(ri, 4.2, 6, .65); c = n.mix(n.rng(sp, .48, .75, 0, .5), '#d3cfc6', '#aca594'); c = n.mix(n.n('SeparateColor', {0: n.img(iB, u)}).outputs[0], c, '#1d2a4a'); alt = n.attr('alt'); c = n.mix(n.mul(n.rng(alt, .55, .2, 0, 1), n.rng(n.noise(ri, 9, 5, .7), .42, .62)), c, '#8d9159'); n.bsdf(Base_Color=c, Normal=nb, Roughness=n.rng(sp, .3, .7, .36, .55)); mp = n.m
    n = Nodi('gomma', '#e4e0d6', rough=.55, sss=.25, sss_scale=.01); uv2 = n.n('SeparateXYZ', {0: n.uv()}); ri = n.attr('riposo', 'Vector'); s = n.noise(ri, 7, 6, .7); c = n.mix(n.rng(s, .42, .68, 0, .8), '#d2cdc0', '#8f8a70'); c = n.mix(n.mul(n.rng(uv2.outputs[1], .35, .05), n.rng(n.noise(ri, 13, 5, .7), .35, .6)), c, '#6f6a45'); zig = n.math('SINE', n.mul(uv2.outputs[0], 420.0)); n.bsdf(Base_Color=c, Normal=n.bump(n.add(n.mul(n.mul(zig, n.rng(uv2.outputs[1], .12, .14)), n.rng(uv2.outputs[1], .30, .28)), n.mul(n.noise(ri, 40, 3), .4)), .5, .004)); mg = n.m
    n = Nodi('laccio', '#eceae4', rough=.85, sheen=.3); k = n.n('SeparateXYZ', {0: n.uv()}); x, y = n.mul(k.outputs[0], 26.0), n.mul(k.outputs[1], 1500.0); tr = n.mul(n.math('SINE', n.add(x, y)), n.math('SINE', n.math('SUBTRACT', x, y))); n.bsdf(Base_Color=n.mix(n.rng(tr, -1, 1, .55, 0), '#dcd8cf', '#8f8a7c'), Normal=n.bump(tr, .8, .0012)); ml = n.m
    n = Nodi('calzino', '#dfe0e2', rough=.95, sheen=.4); k = n.n('SeparateXYZ', {0: n.attr('giro', 'Vector')}); co = n.math('SINE', n.mul(k.outputs[0], 74.0)); mg2 = n.math('ABSOLUTE', n.math('SINE', n.add(n.mul(k.outputs[1], 210.0), n.mul(n.math('ABSOLUTE', co), 1.2)))); riga = n.mul(n.rng(k.outputs[1], .30, .31), n.rng(k.outputs[1], .42, .41)); c = n.mix(n.rng(co, -1, .2, .5, 0), '#cfd0d1', '#8e9096'); c = n.mix(riga, c, '#27375c'); n.bsdf(Base_Color=c, Normal=n.bump(n.add(co, n.mul(mg2, .45)), .8, .0035)); mc = n.m
    mo = Nodi('occhiello', '#8b8b8e', rough=.35, metal=1.0).m
    for sg in (1, -1):
        dx = V[F].mean(1)[:, 0] * sg > 0; k = dx & ~calz; f, v, w = compatta(F[k], V, W); es = (~suola[k]).astype(float); v, f, (w,), (c, e4) = dividi(v, f, [w], [C[k], np.repeat(es[:, None], 4, 1)[..., None]], 2); v = liscia(v, f, 2, np.isin(np.arange(len(v)), np.unique(bordo(f)))); up = e4[:, 0, 0] > .5; y0 = v[:, 1].min(); P = sc(b.posa(v, w)); N = normali(P, f)
        o = mesh('tomaia', P, f, None, {'riposo': v, 'alt': v[:, 1] - y0}, c.reshape(-1, 2)); [o.data.materials.append(q) for q in (mp, mg)]; o.data.polygons.foreach_set('material_index', (~up).astype(np.int32)); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 1; tutto.append((P, f))
        # suola: anello fra tomaia e battistrada, con profilo a cassetta
        a = set(map(tuple, spigoli(f[up]))) & set(map(tuple, spigoli(f[~up]))); A = v[sorted({i for e in a for i in e})]; ce = (A.max(0) + A.min(0)) / 2; an = np.arctan2(A[:, 2] - ce[2], A[:, 0] - ce[0]); ra = np.hypot(A[:, 2] - ce[2], A[:, 0] - ce[0]); o = np.argsort(an); A, an, ra = A[o], an[o], ra[o]
        ok = np.array([q >= .93 * ra[np.abs((an - w_ + np.pi) % TAU - np.pi) < .06].max() for q, w_ in zip(ra, an)]); A = A[ok]; per = np.vstack([A, A[:1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(per, axis=0), axis=1))]; nt = 260; s_ = np.linspace(0, l[-1], nt, endpoint=False); A = np.stack([np.interp(s_, l, per[:, i]) for i in range(3)], 1); A = np.stack([gaussian_filter1d(A[:, i], 3, mode='wrap') for i in range(3)], 1); T = np.roll(A, -1, 0) - np.roll(A, 1, 0); nh = np.stack([T[:, 2], 0 * s_, -T[:, 0]], 1); nh = norma(nh); ce = A.mean(0); nh *= np.sign(((A - ce) * nh).sum(1).mean())
        fia = v[np.unique(f[up])]; fia = fia[(fia[:, 1] - y0 > .10) & (fia[:, 1] - y0 < .46)]; kt = cKDTree(fia[:, [0, 2]]); _, i = kt.query(A[:, [0, 2]], k=60); sp = gaussian_filter1d(((fia[i] - A[:, None]) * nh[:, None]).sum(2).max(1), 4, mode='wrap'); sp = np.clip(sp, 0, .12) + .006
        prof = np.array([(-.10, -.045, 0), (.0, -.05, 0), (.024, -.03, 0), (.030, .03, .4), (.026, .055, .5), (.032, .07, .7), (.036, .17, 1), (.031, .20, .95), (.032, .235, 1), (.022, .262, 1), (.000, .270, 1), (-.045, .262, 1), (-.15, .225, 1)]); hh = np.clip(prof[:, 1] / .25, 0, 1)
        S = A[:, None] + nh[:, None] * (prof[None, :, 0] + sp[:, None] * prof[None, :, 2])[..., None]; S[..., 1] = A[:, 1:2] + prof[None, :, 1] + .05 * ss(.6, 0, A[:, 2:3] - A[:, 2].min()) * hh[None]; nn = len(prof); S = S.reshape(-1, 3); _, i = cKDTree(v).query(S); PS = sc(b.posa(S, w[i])); G = griglia(nn, nt); iv = lambda q: (q % nn) * nt + q // nn; g = np.arange(nt)[:, None] * nn; j = np.arange(nn - 1)[None]; g2 = ((np.arange(nt) + 1) % nt)[:, None] * nn; G = np.stack([g + j, g + j + 1, g2 + j + 1, g2 + j], -1).reshape(-1, 4); us = np.stack([np.repeat(s_, nn), np.tile(prof[:, 1], nt)], 1)
        o = mesh('suola', PS, G, mg, {'riposo': S}, us); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 1; tutto.append((PS, G))
        # lacci appoggiati alla tomaia: dalla UV al punto 3D
        fu = f[up]; cu = c[up].reshape(-1, 2); pu, nu_ = P[fu].reshape(-1, 3), N[fu].reshape(-1, 3); ku = cKDTree(cu); fuori_ = np.sign((nu_ * (pu - P.mean(0))).sum(1).mean())
        def su_uv(q): q = np.atleast_2d(q); d, i = ku.query(q, k=8); w_ = 1 / (d + 2e-3) ** 2; w_ = (w_ / w_.sum(1, keepdims=True))[..., None]; return (pu[i] * w_).sum(1), norma((nu_[i] * w_).sum(1)) * fuori_
        def laccio(U, alza, la=.021, sp_=.0052, m_=60): q = curva(np.array(U), m_); p, nn_ = su_uv(q); h = np.interp(np.linspace(0, 1, m_), np.linspace(0, 1, len(alza)), alza); p = p + nn_ * h[:, None]; p = np.stack([gaussian_filter1d(p[:, i], 2.0, mode='nearest') for i in range(3)], 1); nn_ = norma(np.stack([gaussian_filter1d(nn_[:, i], 3.0, mode='nearest') for i in range(3)], 1)); X, G_, t_ = nastro(p, nn_, la, sp_); mesh('laccio', X, G_, ml, (), t_)
        ce_ = .494; rg = [(.047 + .0035 * i, .252 + .041 * i) for i in range(6)]; L_ = [(ce_ - x, y) for x, y in rg]; R_ = [(ce_ + x, y) for x, y in rg]; med = lambda a_, b_, dy=0: ((a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2 + dy)
        laccio([L_[0], med(L_[0], R_[0]), R_[0]], (.001, .008, .001))
        for i in range(5):
            j1, j2 = r.normal(0, .002, 2); laccio([L_[i], med(L_[i], R_[i + 1], j1), R_[i + 1]], (.001, .008, .010, .008, .001)); laccio([R_[i], med(R_[i], L_[i + 1], j2), L_[i + 1]], (.001, .010, .017, .010, .001))
        nd = (ce_, .478); laccio([L_[5], (ce_ - .02, .470), nd], (.001, .012, .02)); laccio([R_[5], (ce_ + .02, .470), nd], (.001, .012, .022)); d1, d2 = r.uniform(-.02, .02, 2)
        laccio([nd, (ce_ - .07, .505 + d1), (ce_ - .155, .47 + d1), (ce_ - .175, .425 + d1), (ce_ - .13, .415), (ce_ - .05, .46), nd], (.024, .040, .024, .016, .020, .026, .022), m_=110); laccio([nd, (ce_ + .06, .515 + d2), (ce_ + .15, .50 + d2), (ce_ + .185, .445 + d2), (ce_ + .14, .42), (ce_ + .05, .458), nd], (.026, .044, .026, .014, .018, .026, .022), m_=110)
        laccio([nd, (ce_ - .045, .43), (ce_ - .10, .37 + d1), (ce_ - .15, .335 + d2)], (.022, .024, .010, .006)); laccio([nd, (ce_ + .035, .42), (ce_ + .105, .385 + d2), (ce_ + .165, .33 + d1)], (.022, .024, .011, .006)); laccio([(ce_ - .018, .470), (ce_, .492), (ce_ + .018, .474)], (.022, .036, .022), .024, .012)
        for q in L_ + R_:
            p, nn_ = su_uv(q); T1 = norma(np.cross(nn_[0], [.3, .8, .1])); T2 = np.cross(nn_[0], T1); a1, a2 = np.arange(20) / 20 * TAU, np.arange(8) / 8 * TAU; rr = .0085 + .0026 * np.cos(a2); X = p[0] + (T1 * np.cos(a1)[:, None, None] + T2 * np.sin(a1)[:, None, None]) * rr[None, :, None] + nn_[0] * (.0012 + .0026 * np.sin(a2))[None, :, None]; g = np.arange(20)[:, None] * 8; g2 = ((np.arange(20) + 1) % 20)[:, None] * 8; j = np.arange(8)[None]; mesh('occhiello', X.reshape(-1, 3), np.stack([g + j, g + (j + 1) % 8, g2 + (j + 1) % 8, g2 + j], -1).reshape(-1, 4), mo)
        # calzino
        k = dx & calz; f, v, w = compatta(F[k], V, W); v, f, (w,), _ = dividi(v, f, [w], [], 2); ax = b.J['foot' + ('.L' if sg > 0 else '.R')]; an_ = np.arctan2(v[:, 2] - ax[2], v[:, 0] - ax[0]); top = v[:, 1].max(); v = liscia(v, f, 3, np.isin(np.arange(len(v)), np.unique(bordo(f)))); qv = v - [ax[0], 0, ax[2]]; qv[:, 1] = 0; v = v + norma(qv) * (.035 + .018 * np.sin((top - v[:, 1]) * 17 + 1.5 * np.sin(an_ * 2 + sg)) * ss(.35, .7, top - v[:, 1]))[:, None]; P = sc(b.posa(v, w)); o = mesh('calzino', P, f, mc, {'giro': np.stack([np.abs(an_), top - v[:, 1], 0 * an_], 1)}); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 1; m = o.modifiers.new('t', 'SOLIDIFY'); m.thickness = .010; m.offset = 0; tutto.append((P, f))
    return tutto


# ================================================================ abiti: attributi di cucitura e materiali dei tessuti
def anelli(f):
    """Bordi aperti della maglia come sequenze ordinate di vertici."""
    vic = {}; [(vic.setdefault(i, []).append(j), vic.setdefault(j, []).append(i)) for i, j in bordo(f)]; visti, out = set(), []
    for q in vic:
        if q in visti: continue
        c = [q]; visti.add(q)
        while True:
            nx = [j for j in vic[c[-1]] if j not in visti]
            if not nx: break
            c.append(nx[0]); visti.add(nx[0])
        out.append(np.array(c))
    return out


def metrica(v, f, c, iso):
    """UV in decimetri di tessuto vero (isola per isola) e distanza di ogni vertice dalle cuciture fra i pannelli."""
    u = c.copy(); cuc = []
    for k in np.unique(iso):
        q = iso == k; a = np.linalg.norm(v[f[q][:, 1]] - v[f[q][:, 0]], axis=1).sum() + np.linalg.norm(v[f[q][:, 2]] - v[f[q][:, 1]], axis=1).sum(); b_ = np.linalg.norm(c[q][:, 1] - c[q][:, 0], axis=1).sum() + np.linalg.norm(c[q][:, 2] - c[q][:, 1], axis=1).sum(); u[q] *= a / b_; cuc.append(spigoli(f[q])); 
    e, n = np.unique(np.concatenate([bordo(f[iso == k]) for k in np.unique(iso)]), axis=0, return_counts=True); s = e[n > 1]; m = (v[s[:, 0]] + v[s[:, 1]]) / 2; m = np.concatenate([m, v[s[:, 0]], v[s[:, 1]]]); return u, cKDTree(m).query(v)[0]


def bordi_attr(v, f, scegli):
    """Distanza dal bordo scelto e ascissa lungo il bordo."""
    P, S = [], []
    for a in anelli(f):
        if scegli(v[a].mean(0)): p = np.vstack([v[a], v[a[:1]]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; s = np.linspace(0, l[-1], int(l[-1] / .02)); P.append(np.stack([np.interp(s, l, p[:, i]) for i in range(3)], 1)); S.append(s)
    d, i = cKDTree(np.concatenate(P)).query(v); return d, np.concatenate(S)[i]


def punti(n, d, l, quota, passo=.030, sp=.0045):
    """Riga di punti a macchina a distanza `quota` dal bordo."""
    r = n.rng(n.math('ABSOLUTE', n.math('SUBTRACT', d, quota)), sp * .4, sp, 1, 0, True); return n.mul(r, n.rng(n.math('SINE', n.mul(l, TAU / passo)), -.5, .1, 0, 1, True)), r


def vista(P, f, a):
    """Toglie dalla maglia le facce rivolte a terra: dall'alto non si vedono mai. Ritorna P, f, attributi per vertice e maschera."""
    n = normali(P, f)[f].mean(1)[:, 2]; k = (n > -.45) | (P[f][:, :, 2].mean(1) > .55); q = compatta(f[k], P, *a.values()); return q[1], q[0], dict(zip(a, q[2:])), k


def mat_maglia():
    n = Nodi('jersey', rough=.92, sheen=.22, sss=.0); n.b.inputs['Specular IOR Level'].default_value = .18; k = n.n('SeparateXYZ', {0: n.n('Attribute', attribute_name='tela').outputs['Vector']}); xx, yy = k.outputs[0], k.outputs[1]; tela = n.n('CombineXYZ', {0: xx, 1: yy}).outputs[0]; w = .0125
    w2 = n.warp(tela, 7, .010); k2 = n.n('SeparateXYZ', {0: w2}); X, Y = n.math('DIVIDE', k2.outputs[0], w), n.math('DIVIDE', k2.outputs[1], w * .78); a = n.mul(n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', X), .5)), 2.0); col = n.math('SINE', n.mul(a, math.pi)); rig = n.add(n.mul(n.math('SINE', n.mul(n.add(Y, n.mul(a, .75)), TAU)), .5), .5); magl = n.mul(n.math('POWER', n.math('MAXIMUM', col, 0.0), .7), n.add(.55, n.mul(rig, .45)))
    orl, col_, cuc, l1, l2 = n.attr('orlo'), n.attr('collo'), n.attr('cucitura'), n.attr('orlo_l'), n.attr('collo_l'); p1, r1 = punti(n, orl, l1, .185); p2, r2 = punti(n, orl, l1, .240, .030); p3, r3 = punti(n, col_, l2, .225); cost = n.mul(n.math('SINE', n.mul(l2, TAU / .034)), n.rng(col_, .175, .165)); inc = n.rng(col_, .165, .185, 0, 1, True); giun = n.rng(cuc, .004, .022, 1, 0, True); fil = n.math('MAXIMUM', n.math('MAXIMUM', p1, p2), p3)
    lana = n.noise(n.scala(tela, (1, 7, 1)), 14, 5, .7); fia = n.noise(n.scala(tela, (18, 1.2, 1)), 5, 3, .6); gr = n.noise(tela, 1.4, 4); c = n.ramp(n.add(n.mul(lana, .55), n.mul(fia, .45)), [(.30, '#5a88b4'), (.5, '#6f9dc6'), (.70, '#88b2d6')]); c = n.mix(n.rng(gr, .35, .7, 0, .22), c, n.mix(1.0, c, '#dfe6f2', 'MULTIPLY')); c = n.mix(n.mul(n.rng(magl, .55, .12), .62), c, n.mix(1.0, c, '#5f7f9e', 'MULTIPLY')); c = n.mix(n.mul(fil, .8), c, '#93b7d6'); c = n.mix(n.mul(giun, .35), c, n.mix(1.0, c, '#7f97b0', 'MULTIPLY')); c = n.mix(n.mul(n.mul(n.rng(cost, 0, -1), .45), 1.0), c, n.mix(1.0, c, '#6f8cab', 'MULTIPLY'))
    b1 = n.bump(n.add(n.mul(inc, -.6), n.mul(n.rng(orl, .205, .235, 1, 0, True), .45), n.mul(giun, -1.1), n.mul(n.add(r1, r2, r3), -.55), n.mul(fil, .75), n.mul(cost, .5)), .8, .0040); piega = n.add(n.noise(n.warp(tela, 1.3, .3), 2.6, 4, .5), n.mul(n.mul(n.noise(n.n('CombineXYZ', {0: n.mul(l1, 9.0), 1: orl}).outputs[0], 1.0, 2), n.rng(orl, .34, .10)), 1.4)); b2 = n.bump(piega, .45, .012, b1); b3 = n.bump(n.add(magl, n.mul(lana, .5)), .75, .0019, b2); n.bsdf(Base_Color=c, Normal=b3); n.b.inputs['Sheen Roughness'].default_value = .5
    return n.m


def mat_twill():
    n = Nodi('twill', rough=.85, sheen=.05); n.b.inputs['Specular IOR Level'].default_value = .22; k = n.n('SeparateXYZ', {0: n.n('Attribute', attribute_name='tela').outputs['Vector']}); xx, yy = k.outputs[0], k.outputs[1]; tela = n.n('CombineXYZ', {0: xx, 1: yy}).outputs[0]; dg = n.math('SINE', n.mul(n.add(xx, n.mul(yy, .8)), TAU / .0125)); fi = n.math('SINE', n.mul(xx, TAU / .0085)); tr = n.add(n.mul(dg, .65), n.mul(fi, .2))
    orl, l1, cuc, fia, tas = n.attr('orlo'), n.attr('orlo_l'), n.attr('cucitura'), n.attr('fianco'), n.attr('tasca'); yv = n.attr('alto'); p1, r1 = punti(n, orl, l1, .27, .036); pf, rf = punti(n, n.math('ABSOLUTE', fia), yv, .035, .036); pc, rc = punti(n, cuc, yv, .035, .036); pt, rt = punti(n, tas, yv, .06, .036); fil = n.math('MAXIMUM', n.math('MAXIMUM', p1, pf), n.math('MAXIMUM', pc, pt)); sol = n.math('MAXIMUM', n.rng(cuc, .002, .016, 1, 0, True), n.math('MAXIMUM', n.rng(n.math('ABSOLUTE', fia), .002, .014, 1, 0, True), n.rng(tas, .002, .016, 1, 0, True)))
    nz, sl = n.noise(tela, 2.0, 5, .6), n.noise(n.scala(tela, (30, 2, 1)), 3, 4, .6); c = n.ramp(n.add(n.mul(nz, .5), n.mul(sl, .5)), [(.3, '#141d36'), (.5, '#1c2847'), (.72, '#28375a')]); us = n.math('MAXIMUM', n.rng(orl, .03, .0), n.rng(n.math('ABSOLUTE', n.math('SUBTRACT', sol, .5)), .25, 0)); c = n.mix(n.mul(us, .45), c, '#4d5d82'); c = n.mix(n.rng(tr, -.4, .6, .38, 0), c, '#131b31'); c = n.mix(n.mul(fil, .85), c, '#435377')
    b1 = n.bump(n.add(n.mul(sol, -1.0), n.mul(n.rng(orl, .30, .33, 1, 0, True), .5), n.mul(n.add(r1, rf, rc, rt), -.4), n.mul(fil, .7)), .9, .0045); b2 = n.bump(n.noise(n.warp(tela, 1.6, .3), 3.2, 4, .5), .4, .012, b1); n.bsdf(Base_Color=c, Normal=n.bump(tr, .55, .0014, b2)); return n.m


def stoffe(b, sc, v_=3):
    """Posizioni simulate (cache in $ZL_TEX/human)."""
    q = os.path.join(H, f'abiti_v{v_}.npz')
    if not os.path.exists(q): M, P = vesti(v_); np.savez(q[:-4] + '.tmp.npz', M=M, P=P, t=sc.t); os.replace(q[:-4] + '.tmp.npz', q)
    z = np.load(q); d = sc.t - z['t']; return z['M'] + d, z['P'] + d


def risalta(V, F, k, n=26):
    """Accentua le pieghe: aggiunge k volte la differenza rispetto alla stoffa lisciata."""
    bo = np.isin(np.arange(len(V)), np.unique(bordo(F))); W = liscia(V, F, 1, q=.3); L = liscia(W, F, n, q=.5); d = W - L; l = np.linalg.norm(d, axis=1, keepdims=True); d = d * np.minimum(1, .05 / np.maximum(l, 1e-6)); d[bo] *= .3; return liscia(W + k * d, F, 1, q=.25)


def abiti(b, sc):
    M, Pn = stoffe(b, sc); (v, w, f, c, iso), (vp, wp, fp, cp, isp) = cartamodello(b); r = np.random.default_rng(4); out = []
    u, cuc = metrica(v, f, c, iso); so = lambda q: q[1] < 6.2 if abs(q[0]) < 1.2 else True; do, lo = bordi_attr(v, f, so); dc, lc = bordi_attr(v, f, lambda q: not so(q)); M = risalta(M, f, (.62 * ss(.25, 1.1, dc))[:, None]); N = normali(M, f); M = M + N * (.0045 * ss(.19, .15, dc) + .0020 * ss(.25, .19, do))[:, None]
    Zs = Quota(Pn, fp, 0, -.6, 2.6, 900); zs = Zs(M[:, 0], M[:, 1]); k = (zs > -5) & (M[:, 2] > zs - .10) & (N[:, 2] > -.35); dz = np.where(k, np.maximum(zs + .009 - M[:, 2], 0), 0); M[:, 2] += dz; M = np.where((dz > 0)[:, None] | (do < .3)[:, None], liscia(M, f, 2, q=.4), M)          # l'orlo sta sempre sopra i pantaloncini
    M2, f2, A2, kk = vista(M, f, {'orlo': do, 'orlo_l': lo, 'collo': dc, 'collo_l': lc, 'cucitura': cuc}); u = u[kk]; o = mesh('maglietta', M2, f2, mat_maglia(), A2); a = o.data.attributes.new('tela', 'FLOAT_VECTOR', 'CORNER'); a.data.foreach_set('vector', np.concatenate([u.reshape(-1, 2), np.zeros((len(f2) * 4, 1))], 1).astype(np.float32).ravel()); out.append((M, f))
    u, cuc = metrica(vp, fp, cp, isp); do, lo = bordi_attr(vp, fp, lambda q: q[1] < 0); Pn = risalta(Pn, fp, .6); fia, tas = np.full(len(vp), 9.0), np.full(len(vp), 9.0)
    for sg, l in ((1, '.L'), (-1, '.R')): a, d = b.J['upperleg01' + l], b.J['lowerleg01' + l]; s = vp[:, 0] * sg > 0; ax = a + (d - a) * np.clip((a[1] - vp[:, 1]) / (a[1] - d[1]), 0, 1)[:, None]; q = vp - ax; an = np.arctan2(q[:, 2], q[:, 0] * sg); fia[s] = (np.hypot(q[:, 0], q[:, 2]) * an)[s]; C = curva([(.85, 1.2), (1.1, .75), (1.42, .25), (1.72, -.12)], 200); t = cKDTree(C).query(np.stack([vp[:, 0] * sg, vp[:, 1]], 1))[0]; tas[s & (vp[:, 2] > .2)] = t[s & (vp[:, 2] > .2)]
    M2, f2, A2, kk = vista(Pn, fp, {'orlo': do, 'orlo_l': lo, 'cucitura': cuc, 'fianco': fia, 'tasca': tas, 'alto': vp[:, 1]}); u = u[kk]; o2 = mesh('pantaloncini', M2, f2, mat_twill(), A2); a = o2.data.attributes.new('tela', 'FLOAT_VECTOR', 'CORNER'); a.data.foreach_set('vector', np.concatenate([u.reshape(-1, 2), np.zeros((len(f2) * 4, 1))], 1).astype(np.float32).ravel()); out.append((Pn, fp))
    for q, sp in ((o, .0045), (o2, .006)): m = q.modifiers.new('t', 'SOLIDIFY'); m.thickness = sp; m.offset = -1; m.use_rim_only = True; m = q.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 2
    # lanugine del cotone: fibre finissime che escono dal tessuto
    n = 26000; g, wq = semina(M, f, (N[f].mean(1)[:, 2] > .05) * 1.0, n, r); P, Nn = su(M, f, g, wq), norma(su(N, f, g, wq)); K = 5; t = np.linspace(0, 1, K)[None, :, None]; d = norma(np.cross(Nn, r.normal(size=Nn.shape))); e = np.cross(Nn, d); L = r.uniform(.003, .010, n)[:, None, None]; an = r.normal(0, 1.6, n)[:, None, None] * t
    X = P[:, None] + L * (d[:, None] * np.cos(an) * t + e[:, None] * np.sin(an) * t + Nn[:, None] * (t * r.uniform(.15, .7, n)[:, None, None])); peli('fibre', X, np.repeat([[.00006, .00006, .00005, .00004, .00003]], n, 0), Nodi('fibre', '#b9d3ea', rough=.7).m); return out


# ================================================================ luce: sole morbido da in alto a sinistra + cielo
def luce():
    f = bpy.__file__; bpy.__file__ = os.path.join(os.path.dirname(bpy.utils.system_resource('DATAFILES')), os.pardir, '__init__.py')          # qui bpy.__file__ punta a scripts/modules
    try: zl.world_hdri('forest', .48, (0, 0, 60))
    finally: bpy.__file__ = f
    zl.sun((-1, 1, 1.05), 4.9, 1.6, (1, .95, .87)); zl.area((-3.2, 3.1, 10.1), (.27, 2.44, .8), .95, 125, (1, .98, .95))          # nuvola chiara: riflesso vivo negli occhi
    s = bpy.context.scene; s.view_settings.look = 'AgX - Medium High Contrast'; s.view_settings.exposure = .16


def build():
    zl.reset(14); b, sc = persona(); luce(); testa, arti = pelle(b, sc); O = occhi(b, sc, testa); capelli(b, sc, testa); peluria(b, sc, testa, arti, O); T = scarpe(b, sc)
    T += abiti(b, sc)
    dist, q = prato([testa[:2], arti[:2]] + T); fiori(q, dist)


if __name__ == '__main__': zl.main(14, build, details=[(530, 425, 240), (528, 245.5, 130), (528, 245.5, 42)], persp=D)
