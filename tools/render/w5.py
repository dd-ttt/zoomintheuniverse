"""5 — Giardino visto dall'alto: prato vero (≈500 000 fili, ognuno con costola, piega e taglio propri), stagno, arnia di paglia,
grande foglia (le sue vene sono quelle del mondo 6, lette da w6.pinnate: ingrandendo sul portale combaciano), formicaio, fiori, farfalle.
Le formiche sono quelle del mondo 23, le api quelle del mondo 20. stato(...) blocca la disposizione: si può ritoccare un pezzo senza spostare gli altri."""
import bpy, math, os, sys
import numpy as np
from PIL import Image
import zl
from zl import lin
from w20 import Nodi as Nodi_, Pezzi, mesh, griglia, curva, tubo, ellissoide, campiona, peli, ape, materiali_ape, ambiente


class Nodi(Nodi_):
    def __init__(s, nome, color='#cccccc', **kw): super().__init__(nome, color=color, **kw)
    def mul(s, a, b): return s.math('MULTIPLY', a, b)
    def vadd(s, a, b): return s.n('VectorMath', {0: a, 1: b}, operation='ADD').outputs[0]
    def add(s, *v):
        r = v[0]
        for q in v[1:]: r = s.math('ADD', r, q)
        return r
    def rng(s, v, a, b, c=0.0, d=1.0, liscio=False): return s.n('MapRange', {'Value': v, 'From Min': a, 'From Max': b, 'To Min': c, 'To Max': d}, interpolation_type='SMOOTHSTEP' if liscio else 'LINEAR').outputs[0]
    def img(s, im, vec, interp='Cubic', ext='EXTEND'): return s.n('TexImage', {'Vector': vec}, image=im, interpolation=interp, extension=ext).outputs['Color']


def B(x, y): return np.array([(x - 500) / 100, (500 - y) / 100])      # scena → Blender (x, y)


# ================================================================ sorgenti e istanze
def sorgente(o):
    """Toglie l'oggetto dalla scena: resta solo come modello da istanziare."""
    for c in list(o.users_collection): c.objects.unlink(o)
    return o


def sparpaglia(nome, P, rot, sc, idx, oggetti):
    """Istanzia oggetti[idx] nei punti P con rotazione (n,3) e scala (n,) attraverso i nodi geometria."""
    n = len(P); me = bpy.data.meshes.new(nome); me.vertices.add(n); me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel())
    me.attributes.new('gira', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.asarray(rot, np.float32).ravel())
    s = np.asarray(sc, np.float32); s = np.repeat(s[:, None], 3, 1) if s.ndim == 1 else s; me.attributes.new('scala', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', s.ravel())
    me.attributes.new('quale', 'INT', 'POINT').data.foreach_set('value', np.asarray(idx, np.int32))
    o = bpy.data.objects.new(nome, me); bpy.context.collection.objects.link(o); co = bpy.data.collections.new(nome)
    for i, q in enumerate(oggetti): q.name = f'{nome}_{i:03d}'; co.objects.link(q)
    g = bpy.data.node_groups.new(nome, 'GeometryNodeTree'); N, L = g.nodes, g.links
    g.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    i, u, k, c = N.new('NodeGroupInput'), N.new('NodeGroupOutput'), N.new('GeometryNodeInstanceOnPoints'), N.new('GeometryNodeCollectionInfo')
    c.inputs['Collection'].default_value = co; c.inputs['Separate Children'].default_value = True; c.inputs['Reset Children'].default_value = True; k.inputs['Pick Instance'].default_value = True
    def at(nm, t, dove): a = N.new('GeometryNodeInputNamedAttribute'); a.data_type = t; a.inputs[0].default_value = nm; L.new(a.outputs[0], k.inputs[dove])
    at('gira', 'FLOAT_VECTOR', 'Rotation'); at('scala', 'FLOAT_VECTOR', 'Scale'); at('quale', 'INT', 'Instance Index')
    L.new(i.outputs[0], k.inputs['Points']); L.new(c.outputs[0], k.inputs['Instance']); L.new(k.outputs[0], u.inputs[0]); o.modifiers.new('G', 'NODES').node_group = g; return o


def stato(n, h=0, u=0):
    """Generatore casuale ripreso da uno stato fissato: ritoccando l'erba o i fiori la disposizione delle cose non cambia."""
    g = np.random.default_rng(5); s = g.bit_generator.state; s['state']['state'] = n; s['has_uint32'], s['uinteger'] = h, u; g.bit_generator.state = s; return g


def fbm(V, seme, f=1.0, ott=4):
    """Rumore liscio (somma di onde casuali) sui punti V."""
    r = np.random.default_rng(seme); V = np.asarray(V, float); s = 0; a = 1
    for _ in range(ott):
        for _ in range(5): d = r.normal(size=V.shape[1]); d /= np.linalg.norm(d); s = s + a / 5 * 1.6 * np.sin(V @ d * f * r.uniform(.7, 1.4) + r.uniform(0, 6.3))
        f *= 2.1; a *= .5
    return s


# ================================================================ disposizione (unità di scena)
STAGNO = B(300, 310); FORMICAIO = B(430, 800); ARNIA = B(480, 470); PORTALE = B(660, 620); CESPO = B(722, 722)
PASSI = [(845, 172, 27), (792, 236, 33), (738, 292, 31), (684, 338, 33), (624, 380, 30), (562, 420, 27), (420, 556, 28), (372, 618, 31), (318, 684, 33), (262, 742, 30), (206, 806, 31), (146, 862, 26)]
LAVANDE = [(228, 566, .62), (172, 640, .45), (585, 852, .55)]


def rstagno(t): return 1.16 * (1 + .09 * np.sin(2 * t + .6) + .055 * np.sin(3 * t + 2.2) + .025 * np.sin(5 * t + 1))


def distanza(p):
    """Distanza (in unità Blender) dal bordo più vicino di ciò che non è prato; negativa dentro."""
    d = np.full(len(p), 9.0); q = p - STAGNO; d = np.minimum(d, np.hypot(*q.T) - rstagno(np.arctan2(q[:, 1], q[:, 0])) - .20)
    for x, y, r in PASSI: d = np.minimum(d, np.hypot(*(p - B(x, y)).T) - r / 100 * .86)
    d = np.minimum(d, np.hypot(*(p - ARNIA).T) - .66); return d


# ================================================================ erba: ogni filo ha costola, piega, torsione e punta proprie
def fili(base, az, L, w0, alza, piega, giro, sem, taglio, ns=7, terra=None, largo=5, svolta=None):
    """Nastro per ogni filo. base (n,2|3); az azimut; alza = elevazione iniziale; piega = curvatura verso terra; giro = torsione; taglio = 1 se la punta è mozzata dal tosaerba."""
    n = len(az); t = np.linspace(0, 1, ns + 1) ** .92; th = alza[:, None] - piega[:, None] * (t[None] ** 1.25); ds = np.diff(np.r_[0, t])[None] * L[:, None]; a = az[:, None] + (0 if svolta is None else svolta[:, None]) * t[None] ** 1.5; c, s = np.cos(a), np.sin(a)
    P = np.stack([np.cumsum(np.cos(th) * c * ds, 1), np.cumsum(np.cos(th) * s * ds, 1), np.cumsum(np.sin(th) * ds, 1)], -1); P -= P[:, :1]; P[..., :2] += base[:, None, :2]; P[..., 2] += base[:, 2:3] if base.shape[1] > 2 else 0
    T = np.stack([np.cos(th) * c, np.cos(th) * s, np.sin(th)], -1); S = np.stack([-s, c, 0 * th], -1); Nn = np.cross(S, T); g = (giro[:, None] * t[None])[..., None]; S, Nn = S * np.cos(g) + Nn * np.sin(g), Nn * np.cos(g) - S * np.sin(g)
    tg = taglio[:, None]; w = w0[:, None] * np.minimum(1, .55 + 1.6 * t[None]) * (tg * (1 - .22 * t[None] ** 2) + (1 - tg) * (1 - t[None] ** 2.6)) + 1e-5
    cx, cz = (np.array([-1, -.33, 0, .33, 1.]), np.array([.30, .05, -.10, .05, .30])) if largo == 5 else (np.array([-1, 0, 1.]), np.array([.28, -.10, .28])); V = P[:, :, None] + S[:, :, None] * (cx * w[..., None])[..., None] * .5 + Nn[:, :, None] * (cz * w[..., None])[..., None] * .5
    V[:, -1] += (T[:, -1, None] * (np.random.default_rng(n).uniform(-.9, .9, (n, largo)) * w0[:, None] * taglio[:, None])[..., None]); m = largo; V = V.reshape(-1, 3)      # taglio sfrangiato
    if terra is not None: V[:, 2] = np.maximum(V[:, 2], terra)
    k = np.arange(n)[:, None, None] * ((ns + 1) * m) + np.arange(ns)[None, :, None] * m + np.arange(m - 1)[None, None]; F = np.stack([k, k + 1, k + m + 1, k + m], -1).reshape(-1, 4); q = (n, ns + 1, m); piatto = lambda A: np.broadcast_to(A, q).ravel()
    return V, F, {'u': piatto((cx * .5 + .5)[None, None]), 't': piatto(t[None, :, None]), 'tinta': piatto(sem[:, None, None]), 'mozzo': piatto(taglio[:, None, None])}


def mat_prato():
    n = Nodi('prato', rough=.42); se, u, v, mo = n.attr('tinta'), n.attr('u'), n.attr('t'), n.attr('mozzo'); oi = n.n('ObjectInfo').outputs['Random']; pos = n.pos(); pi = n.scala(pos, (1, 1, 0)); eta = n.math('FRACT', n.add(se, n.mul(oi, .37))); vivo = n.math('LESS_THAN', se, .915); eta = n.math('MULTIPLY_ADD', n.mul(eta, .90), vivo, n.mul(se, n.math('SUBTRACT', 1, vivo)))
    c = n.ramp(eta, [(0, '#4f8a3b'), (.22, '#69a84c'), (.46, '#87bc5a'), (.68, '#a3cb6a'), (.84, '#bcd37c'), (.90, '#cacd8a'), (.925, '#cab888'), (1, '#e2d2ac')])
    c = n.mix(n.rng(n.noise(pi, .62, 4, .6), .40, .66, 0, .62), c, n.mix(1.0, c, '#dcd486', 'MULTIPLY')); c = n.mix(n.rng(n.noise(pi, 2.4, 3), .42, .68, 0, .55), c, n.mix(1.0, c, '#86b884', 'MULTIPLY'))          # chiazze: più secco, più azotato
    c = n.mix(.55, c, n.mix(1.0, c, n.ramp(n.math('FRACT', n.mul(oi, 5.3)), [(0, '#ffe07a'), (.22, '#f4ea9c'), (.40, '#ffffff'), (.66, '#ffffff'), (.84, '#9cc8a4'), (1, '#7fb394')]), 'MULTIPLY'))          # ogni ciuffo ha il suo verde: giallastro, neutro, azzurrato
    c = n.mix(n.rng(v, 0, .30, .72, 0, True), c, '#a4b070'); punta = n.mul(n.rng(v, .80, .99, 0, 1, True), n.rng(n.math('FRACT', n.mul(se, 7.31)), .58, .82, 0, .9)); c = n.mix(punta, c, '#a98f58'); c = n.mix(n.mul(n.rng(v, .93, .985), n.mul(mo, .85)), c, '#d3c79a')      # base pallida, punte secche, taglio sbiancato
    lat = n.math('ABSOLUTE', n.math('SUBTRACT', u, .5)); cost = n.rng(lat, 0, .075, 1, 0, True); ven = n.math('SINE', n.mul(u, 92.0)); c = n.mix(n.mul(cost, .42), c, n.mix(1.0, c, '#fff2b8', 'SOFT_LIGHT')); c = n.mix(n.rng(ven, -1, 1, 0, .16), c, n.mix(1.0, c, '#8fae6a', 'MULTIPLY'))
    mac = n.voro(n.vadd(n.n('CombineXYZ', {0: u, 1: n.mul(v, 9.0)}).outputs[0], n.n('CombineXYZ', {0: n.mul(se, 91.0)}).outputs[0]), 2.2); c = n.mix(n.mul(n.rng(mac, .10, .16, 1, 0, True), n.rng(n.math('FRACT', n.mul(se, 3.7)), .6, .7, 0, .7)), c, '#7d6a3a')      # ruggine
    nb = n.bump(n.add(n.mul(ven, .5), n.mul(cost, 1.6)), .55, .0007); n.bsdf(Base_Color=c, Normal=nb, Roughness=n.rng(n.noise(pos, 30, 2), .3, .7, .34, .55)); n.b.inputs['Specular IOR Level'].default_value = .45
    tr = n.n('BsdfTranslucent', {'Color': n.mix(1.0, c, '#e8f292', 'MULTIPLY'), 'Normal': nb}).outputs[0]; n.shader(n.n('MixShader', {0: .42, 1: n.b.outputs[0], 2: tr}).outputs[0]); return n.m


def zolla(r, m, nb, R=.095, lung=(.10, .24), larg=(.0055, .0105), alza=(.95, 1.5), piega=(.5, 1.9), secchi=13, tagliati=.38, cespo=0.):
    """Un ciuffo di fili vivi e di paglia. cespo = quanto i fili partono dal centro aprendosi a rosetta."""
    disco = lambda n, R: (lambda q, a: np.stack([q * np.cos(a), q * np.sin(a)], 1))(R * np.sqrt(r.random(n)), r.uniform(0, 2 * np.pi, n))
    B_ = disco(nb, R); fuori = np.arctan2(B_[:, 1], B_[:, 0]) + r.normal(0, .5, nb); az = np.where(r.random(nb) < cespo, fuori, r.uniform(0, 2 * np.pi, nb)); g = np.clip(r.gamma(3, .33, nb), .2, 2) / 2; L = lung[0] + (lung[1] - lung[0]) * g; tg = (r.random(nb) < tagliati) * 1.; L = np.where(tg > 0, np.minimum(L, lung[0] + .62 * (lung[1] - lung[0])), L)
    A = fili(B_, az, L, r.uniform(*larg, nb), r.uniform(*alza, nb), r.uniform(*piega, nb), r.normal(0, 1.1, nb), r.random(nb) * .90, tg, 7, .003, svolta=r.normal(0, .35, nb))
    n2 = secchi; C = fili(np.c_[disco(n2, R), r.uniform(.004, .035, n2)], r.uniform(0, 2 * np.pi, n2), r.uniform(.07, .19, n2), r.uniform(.005, .010, n2), r.uniform(-.1, .3, n2), r.uniform(-.1, .5, n2), r.normal(0, 1.5, n2), r.uniform(.93, 1.0, n2), np.zeros(n2), 6, .003, svolta=r.normal(0, .6, n2))
    return sorgente(mesh('zolla', np.vstack([A[0], C[0]]), np.vstack([A[1], C[1] + len(A[0])]), m, {k: np.r_[A[2][k], C[2][k]] for k in A[2]}))


def prato(r):
    # terreno con feltro, muschio e briciole sotto l'erba (con il buco dello stagno)
    k = Nodi('terra', rough=.95); p = k.pos(); g, f = k.noise(p, 9, 6, .7), k.noise(p, 46, 5, .75); c = k.ramp(g, [(.3, '#2a2013'), (.5, '#453722'), (.7, '#65543a')]); c = k.mix(k.rng(f, .42, .66, 0, .7), c, '#6f7436'); c = k.mix(k.rng(k.noise(p, 3.1, 3), .45, .62, 0, .65), c, '#51652a'); k.bsdf(Base_Color=c, Normal=k.bump(k.add(g, f), .9, .03))
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False); rr = np.concatenate([np.array([1.0, 1.06, 1.15, 1.35]), np.linspace(1.7, 9, 14)]); q = rr[:, None] * rstagno(th)[None]; V = np.stack([STAGNO[0] + q * np.cos(th), STAGNO[1] + q * np.sin(th), np.where(rr < 1.02, -.12, 0)[:, None] * np.ones(160)], -1).reshape(-1, 3)
    mesh('terreno', V, griglia(len(rr), 160), k.m)
    m = mat_prato(); comuni = [zolla(r, m, 88) for _ in range(14)]; fini = [zolla(r, m, 135, .095, (.09, .25), (.0032, .0056), (.9, 1.5), (.4, 1.6), 12, .35) for _ in range(7)]; larghi = [zolla(r, m, 56, .090, (.12, .31), (.0095, .0145), (.75, 1.4), (.6, 1.7), 9, .35, .75) for _ in range(7)]; alti = [zolla(r, m, 30, .07, (.26, .50), (.007, .0125), (.9, 1.5), (.7, 1.9), 4, .05, .6) for _ in range(5)]
    modelli = comuni + fini + larghi + alti; vuoto = lambda P: np.minimum(distanza(P), np.hypot(*(P - FORMICAIO).T) - .60 - .05 * np.sin(5 * np.arctan2(P[:, 1] - FORMICAIO[1], P[:, 0] - FORMICAIO[0])))
    s = .116; g = np.arange(-5.25, 5.25, s); X, Y = np.meshgrid(g, g); X = X + (np.arange(len(g))[:, None] % 2) * s / 2; P = np.stack([X.ravel(), Y.ravel()], 1) + r.normal(0, s * .30, (X.size, 2)); P = P[np.hypot(*P.T) < 5.2]; d = vuoto(P); P, d = P[d > .055], d[d > .055]; n = len(P)
    sp = fbm(P, 41, 1.6, 4) + r.normal(0, .35, n); idx = np.where(sp > .62, 14 + r.integers(0, 7, n), np.where(sp < -.72, 21 + r.integers(0, 7, n), r.integers(0, 14, n))); alt = (.90 + .22 * np.clip(fbm(P, 4, 1.1, 3), -1, 1) + r.normal(0, .08, n)) * np.clip(.55 + 2.4 * d, .62, 1)
    ds = np.hypot(*(P - STAGNO).T); al = ((ds < 1.75) & (d < .16) & (r.random(n) < .45)) | (r.random(n) < .012); idx = np.where(al, 28 + r.integers(0, 5, n), idx); alt = np.where(al, r.uniform(.75, 1.0, n), alt)
    # radure: qui e là l'erba si dirada e si vedono feltro secco e terra; altrove ciuffi più alti. Generatore a parte: il resto non si sposta
    q = np.random.default_rng(91); f = fbm(P, 93, 2.7, 3); lib = np.hypot(*(P - FORMICAIO).T) > .80; ra = lib & ~al & (f > .74) & (q.random(n) < .85); idx = np.where(ra, 33 + q.integers(0, 3, n), idx); alt = np.where(ra, q.uniform(.6, 1.0, n), alt); alt = np.where(ra | al, alt, alt * np.exp(q.normal(0, .13, n)) * (1 + .22 * np.clip(fbm(P, 95, 2.2, 2), -1, 1)))
    modelli += [zolla(q, m, 20, .10, (.05, .16), (.0045, .0095), (.6, 1.4), (.5, 1.9), 40, .3, .5) for _ in range(3)]
    sparpaglia('Erba', np.c_[P, np.zeros(n)], np.c_[r.normal(0, .11, (n, 2)), r.uniform(0, 2 * np.pi, n)], np.clip(alt, .5, 1.3), idx, modelli)
    # bordi di pietre, ceppo, stagno e formicaio: fili sparsi che si piegano sopra il bordo o se ne allontanano
    B_ = r.uniform(-5.2, 5.2, (330000, 2)); d = vuoto(B_); k = (d > .004) & (d < .15) & (r.random(len(d)) < 1.15 - d * 6); B_, d = B_[k], d[k]; nb = len(B_); e = .01; gx, gy = (vuoto(B_ + [e, 0]) - d) / e, (vuoto(B_ + [0, e]) - d) / e; fuo = np.arctan2(gy, gx); dentro = r.random(nb) < .42; az = np.where(dentro, fuo + np.pi + r.normal(0, .8, nb), fuo + r.normal(0, .9, nb)); L = np.clip(r.normal(.165, .045, nb), .06, .30) * np.where(dentro, .85, 1)
    V, F, A = fili(B_, az, L, r.uniform(.0050, .0105, nb), r.uniform(.85, 1.5, nb), r.uniform(.5, 1.8, nb), r.normal(0, 1.1, nb), np.where(r.random(nb) < .07, r.uniform(.93, 1, nb), r.random(nb) * .9), (r.random(nb) < .25) * 1., 7, .003, 5, r.normal(0, .4, nb)); mesh('bordi', V, F, m, A); print('[zl] zolle', n, 'fili di bordo', nb)
    tri = trifoglio(r); trifogli_sparsi(tri); rosette(r); detriti(r); spighette(np.random.default_rng(92))


def lamina(L, W, forma, alza, piega, conca, ns=9, nt=5, solchi=0., tacche=0., rollio=None):
    """Petali o foglioline, uno per riga: griglia ns×(2nt+1) nel piano xz del pezzo. Ritorna V (n, ns, m, 3), F, u, t."""
    s = np.linspace(0, 1, ns); t = np.linspace(-1, 1, 2 * nt + 1); th = alza[:, None] - piega[:, None] * s[None]; ds = np.r_[0, np.diff(s)][None] * L[:, None]; r, z = np.cumsum(np.cos(th) * ds, 1), np.cumsum(np.sin(th) * ds, 1); fo = (W[:, None] * forma(s)[None])[..., None]
    sx = r[:, :, None] * np.ones(len(t)); sy = fo * t * .5; sz = z[:, :, None] + (conca[:, None, None] * W[:, None, None] * (t ** 2)[None, None]) * np.sin(np.pi * np.clip(s, .1, .95))[None, :, None]; so = np.exp(-((np.abs(t) - .36) / .13) ** 2); sz = sz - solchi * fo * so * np.sin(np.pi * np.clip(s, .06, .97))[None, :, None]; sx = sx - tacche * L[:, None, None] * (so + .5 * np.abs(t) ** 3)[None, None] * (s ** 9)[None, :, None]
    if rollio is not None: a = (rollio[:, None] * s[None])[..., None]; sy, sz = sy * np.cos(a) - (sz - z[:, :, None]) * np.sin(a), z[:, :, None] + (sz - z[:, :, None]) * np.cos(a) + sy * np.sin(a)
    V = np.stack([sx, sy, sz], -1); n, m = len(L), len(t); k = np.arange(n)[:, None, None] * (ns * m) + np.arange(ns - 1)[None, :, None] * m + np.arange(m - 1)[None, None]; F = np.stack([k, k + m, k + m + 1, k + 1], -1).reshape(-1, 4); q = (n, ns, m); return V, F, np.broadcast_to(t[None, None] * .5 + .5, q).ravel(), np.broadcast_to(s[None, :, None], q).ravel()


def gira(V, az, C=0.): c, s = np.cos(az)[:, None, None], np.sin(az)[:, None, None]; return np.stack([V[..., 0] * c - V[..., 1] * s, V[..., 0] * s + V[..., 1] * c, V[..., 2]], -1) + C


def trifoglio(r):
    n = Nodi('trifoglio', rough=.5); u, v = n.math('ABSOLUTE', n.math('SUBTRACT', n.attr('u'), .5)), n.attr('t'); se = n.attr('tinta'); seg = n.rng(n.math('ABSOLUTE', n.math('SUBTRACT', v, n.math('SUBTRACT', .58, n.mul(u, .55)))), .02, .10, 1, 0, True); ner = n.math('SINE', n.mul(n.math('SUBTRACT', v, n.mul(u, 1.1)), 75.0))
    c = n.ramp(n.math('FRACT', n.add(se, n.mul(n.n('ObjectInfo').outputs['Random'], .6))), [(0, '#3c6a2b'), (.6, '#55853a'), (1, '#75a04a')]); c = n.mix(n.mul(seg, .36), c, '#b9cfa0'); c = n.mix(n.rng(ner, .4, 1, 0, .22), c, '#93b56c'); c = n.mix(n.rng(u, 0, .03, .5, 0), c, '#9dbb74'); nb = n.bump(n.add(ner, n.rng(u, 0, .03, 2, 0)), .4, .0007); n.bsdf(Base_Color=c, Normal=nb)
    tr = n.n('BsdfTranslucent', {'Color': n.mix(1.0, c, '#e8f290', 'MULTIPLY')}).outputs[0]; n.shader(n.n('MixShader', {0: .38, 1: n.b.outputs[0], 2: tr}).outputs[0]); ms = Nodi('gambetto', '#7d9a55', rough=.5).m; tri = []
    for _ in range(6):
        q, s = Pezzi(), Pezzi()
        for _ in range(9):
            c0 = np.array([*r.normal(0, .085, 2), r.uniform(.10, .19)]); R = r.uniform(.034, .058); az = r.uniform(0, 6.28) + np.arange(3) * 2.0944 + r.normal(0, .06, 3); V, F, a, t = lamina(R * r.uniform(.95, 1.05, 3), R * r.uniform(.86, 1.0, 3), lambda s: np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** .85 * .80 + .02) ** .75, .03, 1), r.uniform(-.05, .35, 3), r.uniform(-.1, .45, 3), r.uniform(.05, .22, 3), 9, 5)
            tt = np.linspace(-1, 1, 11); ss = np.linspace(0, 1, 9); V[..., 0] -= (R * .15 * np.exp(-(tt / .30) ** 2) + R * .10 * np.abs(tt) ** 3)[None, None] * (ss[None, :, None] ** 5); V = gira(V, az).reshape(-1, 3); V[:, 2] += V[:, :2] @ r.normal(0, .22, 2); q.add(V + c0, F, u=a, t=t, tinta=r.random()); V, F = tubo(curva([(c0[0] * .6, c0[1] * .6, 0), (*(c0[:2] * .85), c0[2] * .6), tuple(c0)], 7), .0028, 5); s.add(V, F)
        a, b = q.obj('tri', n.m), s.obj('gambi', ms); tri.append(unisci([a, b]))
    P = r.uniform(-5, 5, (9000, 2)); ok = (r.random(9000) < np.clip((fbm(P, 8, 1.7, 3) - .55) * 1.3, 0, .75) * np.clip(4.6 - np.hypot(*P.T), .15, 1)) & (distanza(P) > .05) & (np.hypot(*(P - FORMICAIO).T) > .62); P = P[ok]; n = len(P); sparpaglia('Trifogli', np.c_[P, r.uniform(-.01, .05, n)], np.c_[r.normal(0, .12, (n, 2)), r.uniform(0, 6, n)], r.uniform(.7, 1.05, n), r.integers(0, 6, n), tri); print('[zl] trifogli', n); return tri


def trifogli_sparsi(tri):
    """Qualche pianta di trifoglio isolata in mezzo all'erba, fuori dalle macchie fitte."""
    r = np.random.default_rng(94); P = r.uniform(-4.9, 4.9, (420, 2)); P = P[(fbm(P, 97, 2.1, 3) > .25) & (distanza(P) > .06) & (np.hypot(*(P - FORMICAIO).T) > .80)]; n = len(P); sparpaglia('Trifogli2', np.c_[P, r.uniform(-.02, .03, n)], np.c_[r.normal(0, .12, (n, 2)), r.uniform(0, 6, n)], r.uniform(.55, .95, n), r.integers(0, 6, n), [bpy.data.objects.new('tri2', o.data) for o in tri]); print('[zl] trifogli sparsi', n)


def spighette(r):
    """Pannocchie di erba fienarola in fiore: rametti sottili e spighette, dal verde al viola alla paglia."""
    k = Nodi('spighette', rough=.6); t = k.attr('t'); c = k.ramp(k.math('FRACT', k.add(k.mul(k.attr('tinta'), .35), k.mul(k.n('ObjectInfo').outputs['Random'], .64))), [(0, '#7f9a50'), (.4, '#9aa866'), (.65, '#8c8060'), (1, '#c4b27c')]); c = k.mix(k.rng(t, .6, 1, 0, .35), c, '#d8cd9c'); k.bsdf(Base_Color=c); tr = k.n('BsdfTranslucent', {'Color': c}).outputs[0]; k.shader(k.n('MixShader', {0: .3, 1: k.b.outputs[0], 2: tr}).outputs[0]); mo = []
    for _ in range(6):
        q = Pezzi(); H = r.uniform(.34, .46); g = curva([(0, 0, 0), (.05, .01, H * .5), (.16 + .06 * r.random(), .03 * r.normal(), H * .86), (.31 + .08 * r.random(), .05 * r.normal(), H * .92)], 40); V, F = tubo(g[::2], np.linspace(.0042, .0016, 20), 5); q.add(V, F, t=0., tinta=.2)
        for j, h in enumerate(np.linspace(.50, 1, 13)):
            p = g[int(h * 39)]; T = g[min(int(h * 39) + 1, 39)] - g[min(int(h * 39), 38)]; T /= np.linalg.norm(T); N = np.cross(T, [0, 0, 1.]); N /= np.linalg.norm(N)
            for l in (-1, 1):
                L = (.105 * (1 - .80 * (h - .5) / .5) + .012) * r.uniform(.7, 1.2); d = T * r.uniform(.45, .9) + l * N * r.uniform(.5, .9) + [0, 0, r.normal(0, .25)]; d /= np.linalg.norm(d); e = p + d * L + [0, 0, -.12 * L]; V, F = tubo(np.stack([p, (p + e) / 2 + [0, 0, .006], e]), .0011, 4); q.add(V, F, t=0., tinta=.4)
                for f in np.linspace(.42, 1.05, 2 + int(L / .015)):
                    a = d + r.normal(0, .35, 3); a /= np.linalg.norm(a); b = np.cross(a, [0, 0, 1.]); b /= np.linalg.norm(b) + 1e-9; V, F = ellissoide((0, 0, 0), (.0095 * r.uniform(.8, 1.25), .0025, .0021), 6, 6); x = V[:, 0] / .0095; q.add(p + (e - p) * f + a * .006 + np.outer(V[:, 0], a) + np.outer(V[:, 1], b) + np.outer(V[:, 2], np.cross(a, b)), F, t=np.clip(x * .5 + .5, 0, 1), tinta=r.random())
        mo.append(sorgente(q.obj('pannocchia', k.m)))
    P = r.uniform(-4.9, 4.9, (1100, 2)); ok = (r.random(1100) < np.clip(.10 + .5 * (fbm(P, 96, 1.2, 3) - .1), .03, .55)) & (distanza(P) > .08) & (np.hypot(*(P - FORMICAIO).T) > 1.0) & (np.hypot(*(P - CESPO).T) > .5); P = P[ok]; n = len(P); sparpaglia('Pannocchie', np.c_[P, np.zeros(n)], np.c_[r.normal(0, .15, (n, 2)), r.uniform(0, 6.3, n)], r.uniform(.65, 1.1, n), r.integers(0, 6, n), mo); print('[zl] pannocchie', n)


def rosette(r):
    """Piantaggine: rosette di foglie larghe con nervature parallele."""
    k = Nodi('rosetta', rough=.5); v, t = k.attr('v'), k.attr('t'); av = k.math('ABSOLUTE', v); ra = k.math('PINGPONG', k.math('MULTIPLY', v, 2.5), .5); p = k.pos(); g = k.noise(p, 34, 4, .65); c = k.mix(k.noise(p, 4, 3), '#3d6c26', '#6b9440'); c = k.mix(k.rng(g, .35, .7, 0, .35), c, '#8aa650'); c = k.mix(k.rng(ra, .035, 0, 0, .40), c, '#a5bd7c'); c = k.mix(k.rng(k.noise(p, 22, 5, .7), .66, .72, 0, .8), c, '#7c6030'); c = k.mix(k.rng(av, .90, 1, 0, .4), c, '#a09a58'); nb = k.bump(k.add(k.rng(ra, 0, .14, 0, .28), k.mul(g, .6), k.mul(k.noise(p, 120, 3), .25)), .45, .005)
    k.bsdf(Base_Color=c, Normal=nb); tr = k.n('BsdfTranslucent', {'Color': k.mix(1.0, c, '#e8f290', 'MULTIPLY')}).outputs[0]; k.shader(k.n('MixShader', {0: .28, 1: k.b.outputs[0], 2: tr}).outputs[0]); ros = []
    for _ in range(5):
        q = Pezzi(); n = r.integers(7, 12)
        for j in range(n):
            L = r.uniform(.15, .26); V, F, t = petalo(L, L * r.uniform(.24, .34), r.uniform(.15, .45), r.uniform(-.40, -.15), 26, 15, 1.35); vv = np.tile(np.linspace(-1, 1, 15), 26); V[:, 1] += .02 * np.sin(t * 9 + j); V[:, 2] += .0035 * np.sin(t * 13 + j * 2 + vv) * np.abs(vv) + .0009 * np.cos(vv * np.pi * 5) * np.sin(np.pi * t); q.add(rz(V, j * 2.4 + r.normal(0, .2), (0, 0, .09 + .005 * j)), F, t=t, v=vv)
        ros.append(sorgente(q.obj('rosetta', k.m)))
    g = stato(154816691473541252455335858930900397089); P = g.uniform(-4.7, 4.7, (70, 2)); P = P[(distanza(P) > .22) & (np.hypot(*(P - FORMICAIO).T) > .95) & (np.hypot(*(P - CESPO).T) > 1.2)]; n = len(P); sparpaglia('Rosette', np.c_[P, np.zeros(n)], np.c_[g.normal(0, .1, (n, 2)), g.uniform(0, 6, n)], g.uniform(.6, 1.1, n), g.integers(0, 5, n), ros)


def detriti(r):
    """Ciò che cade su un prato vero: foglioline secche, stecchi, qualche petalo."""
    k = Nodi('foglia_secca', rough=.75); v, t = k.attr('v'), k.attr('t'); ra = k.math('PINGPONG', k.math('SUBTRACT', k.mul(t, 7), k.mul(k.math('ABSOLUTE', v), 1.6)), .5); g = k.noise(k.pos(), 20, 5, .7); c = k.ramp(k.add(k.mul(g, .7), k.mul(k.n('ObjectInfo').outputs['Random'], .4)), [(.25, '#3e2816'), (.5, '#74532e'), (.75, '#a08658')]); c = k.mix(k.math('MAXIMUM', k.rng(ra, .05, 0), k.rng(k.math('ABSOLUTE', v), .07, .03)), c, '#b09a6c'); k.bsdf(Base_Color=c, Normal=k.bump(k.add(k.rng(ra, 0, .1), g), .7, .006)); fo = []
    for i in range(5): V, F, t = petalo(.17, .058, .05, r.uniform(-.2, .5), 22, 13, .85); vv = np.tile(np.linspace(-1, 1, 13), 22); V[:, 2] += .030 * vv ** 2 * r.uniform(.2, 1.4) + .010 * np.sin(t * 9 + vv * 3 + i); V[:, 0] -= .08; fo.append(sorgente(mesh('secca', V, F, k.m, {'t': t, 'v': vv})))
    P = r.uniform(-4.9, 4.9, (330, 2)); f = fbm(P, 90, 1.3, 2); P = P[(distanza(P) > .06) & (r.random(330) < .10 + .22 * (f > .3))]; n = len(P); sparpaglia('Secche', np.c_[P, r.uniform(.09, .16, n)], np.c_[r.normal(0, .35, (n, 2)), r.uniform(0, 6.28, n)], r.uniform(.35, 1.0, n), r.integers(0, 5, n), fo)
    k = Nodi('stecchi', rough=.8); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#4a3018'), (.6, '#80623a'), (1, '#a89064')])); P = r.uniform(-4.9, 4.9, (240, 2)); P = P[distanza(P) > .0]; n = len(P); peli('stecchi', np.c_[P, r.uniform(.08, .15, n)], r.normal(0, 1, (n, 3)) * [1, 1, .14], .20, .0048, k.m, r, ricci=.12, seg=7, punta=.6)


def unisci(parti):
    """Più pezzi (con materiali diversi) in un solo modello da istanziare."""
    bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in parti]; bpy.context.view_layer.objects.active = parti[0]; bpy.ops.object.join(); return sorgente(parti[0])


# ciuffi più semplici: canne sulla riva e foglie della lavanda
def ciuffo(rng, n=60, R=.16, lung=(.16, .34), larg=(.013, .021), apre=(.15, 1.15), mat=None, k=6, quadra=False):
    """Un ciuffo di fili piegati a V, incurvati dal loro peso."""
    a = rng.uniform(0, 2 * np.pi, n); r = R * np.sqrt(rng.random(n)); x0 = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    if quadra: x0[:, :2] = rng.uniform(-R / 2, R / 2, (n, 2))
    f = rng.uniform(0, 2 * np.pi, n); L = rng.uniform(*lung, n); w = rng.uniform(*larg, n)
    th = rng.uniform(*apre, n)[:, None] + rng.uniform(.1, 1.1, n)[:, None] * np.linspace(0, 1, k)[None]; d = np.stack([np.cos(f), np.sin(f), 0 * f], 1); l = np.stack([-np.sin(f), np.cos(f), 0 * f], 1)
    passo = L[:, None] / (k - 1); h = np.concatenate([np.zeros((n, 1)), np.cumsum(np.sin(th[:, :-1]) * passo, 1)], 1); z = np.concatenate([np.zeros((n, 1)), np.cumsum(np.cos(th[:, :-1]) * passo, 1)], 1)
    C = x0[:, None] + h[..., None] * d[:, None] + z[..., None] * np.array([0, 0, 1]); t = np.linspace(0, 1, k); W = w[:, None] * (np.minimum(1, .55 + 2 * t) * (1 - t ** 2.6) + .03)[None]
    nn = -np.cos(th)[..., None] * d[:, None] + np.sin(th)[..., None] * np.array([0, 0, 1]); tor = rng.uniform(-.5, .5, n)[:, None, None]; lato = l[:, None] * np.cos(tor) + nn * np.sin(tor)
    V = np.stack([C - W[..., None] * lato * .5 + nn * W[..., None] * .22, C, C + W[..., None] * lato * .5 + nn * W[..., None] * .22], 2)      # n,k,3,3
    b = np.arange(n)[:, None, None] * k * 3 + np.arange(k - 1)[None, :, None] * 3 + np.arange(2)[None, None]; F = np.stack([b, b + 1, b + 4, b + 3], -1).reshape(-1, 4)
    return sorgente(mesh('ciuffo', V.reshape(-1, 3), F, mat, {'t': np.tile(np.repeat(t, 3), n), 'tinta': np.repeat(rng.random(n), k * 3)}))


def mat_erba(nome='erba', punte=('#417a2f', '#82bb5a', '#bfdf8c'), secco='#b9aa72', trasl=.35):
    k = Nodi(nome); t = k.attr('t'); q = k.attr('tinta'); p = k.pos(); rn = k.n('ObjectInfo').outputs['Random']
    c = k.ramp(k.math('ADD', k.math('MULTIPLY', q, .75), k.math('MULTIPLY', rn, .25)), [(0, punte[0]), (.5, punte[1]), (1, punte[2])])
    c = k.mix(k.rng(k.noise(p, .62, 5, .6), .42, .66, 0, .8), c, k.mix(.45, c, '#9fae4e')); c = k.mix(k.rng(k.noise(k.scala(p, (1, 1, 0)), 1.1, 4, .65), .50, .66, 0, .6), c, k.mix(.6, c, '#6a9450', 'MULTIPLY')) if nome == 'erba' else c; c = k.mix(k.rng(q, .93, .96), c, secco)      # chiazze e fili secchi
    c = k.mix(k.rng(t, 0, .5, .7, 0), c, k.mix(1.0, c, '#545e38', 'MULTIPLY')); c = k.mix(k.rng(t, .9, 1, 0, .35), c, '#c2b878')
    d = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .48, 'Specular IOR Level': .35}); r = k.n('BsdfTranslucent', {'Color': k.mix(.4, c, '#b8d040')}); k.shader(k.n('MixShader', {0: trasl, 1: d.outputs[0], 2: r.outputs[0]}).outputs[0]); return k.m


# ================================================================ pietre
def pietre(rng, mat, n=9, piatte=False):
    out = []
    for i in range(n):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1); o = bpy.context.object; me = o.data; V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3).astype(float); s = int(rng.integers(1e6))
        for _ in range(9 if not piatte else 12):               # tagli piani → facce naturali
            d = rng.normal(size=3) * ([1, 1, .25] if piatte else 1); d /= np.linalg.norm(d); h = rng.uniform(.72, .95); e = V @ d - h; V -= np.where(e > 0, e * .88, 0)[:, None] * d
        V *= 1 + .08 * fbm(V, s, 2.2, 3)[:, None] + .022 * fbm(V, s + 1, 11, 4)[:, None]
        if piatte: V[:, 2] = np.where(V[:, 2] > 0, np.tanh(V[:, 2] * 3.2) * .30, V[:, 2] * .3) + .035 * fbm(V[:, :2], s + 2, 3.2, 5) - .03 * np.exp(-(fbm(V[:, :2], s + 3, 1.6, 3) / .07) ** 2)
        else: V *= [1, rng.uniform(.68, .9), rng.uniform(.5, .68)]
        me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); me.materials.append(mat); out.append(sorgente(o))
    return out


def mat_pietra(nome, toni, muschio=.0):
    """Pietra vera: chiazze larghe, granuli minerali, pori, crepe sottili, licheni a rosetta e muschio dove ristagna l'acqua."""
    k = Nodi(nome, rough=.86); k.b.inputs['Specular IOR Level'].default_value = .3; p = k.pos(); rn = k.n('ObjectInfo').outputs['Random']; g = k.noise(p, 5, 8, .66, .4); med = k.noise(p, 26, 7, .72); fine = k.noise(p, 150, 4, .7); pg = k.vadd(p, k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 240.0}).outputs['Color'], (.006, .006, .006))); lum = k.n('SeparateColor', {0: k.voro(pg, 290, out='Color')}).outputs[0]; lu2 = k.n('SeparateColor', {0: k.voro(pg, 125, out='Color')}).outputs[0]
    pw = k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 9.0, 'Detail': 4}).outputs['Color'], (.22, .22, .22))}).outputs[0]; cr = k.voro(pw, 3.0, 'DISTANCE_TO_EDGE'); cm = k.rng(k.noise(p, 3.5, 2), .54, .62)
    c = k.ramp(k.math('ADD', k.mul(g, .65), k.mul(rn, .38)), [(.22, toni[0]), (.42, toni[1]), (.62, toni[2]), (.8, toni[3])]); c = k.mix(k.rng(med, .36, .60, .55, 0), c, k.mix(1.0, c, '#8a7f70', 'MULTIPLY')); c = k.mix(k.rng(med, .58, .74, 0, .35), c, '#e2dccb')
    c = k.mix(k.mul(k.rng(lum, .86, .93, 0, .6), k.rng(med, .35, .65, .25, 1)), c, '#e6dfcf'); c = k.mix(k.rng(lum, .15, .06, 0, .55), c, '#37312a'); c = k.mix(k.mul(k.rng(lu2, .90, .96, 0, .42), k.rng(fine, .35, .6, .3, 1)), c, '#e2dac8'); c = k.mix(k.rng(lu2, .07, .03, 0, .45), c, '#2e2923'); c = k.mix(k.rng(fine, .34, .48, .55, 0), c, '#3a332a'); c = k.mix(k.mul(k.rng(cr, .008, 0, 0, .75), cm), c, '#231d16')
    def licheni(scala, soglia, r0, bordo):                     # rosette: cerchi irregolari attorno a punti sparsi, bordo netto e più chiaro
        q = k.vadd(p, k.scala(k.n('TexNoise', {'Vector': p, 'Scale': scala * 3.2, 'Detail': 6, 'Roughness': .68}).outputs['Color'], (.62 / scala,) * 3)); v = k.n('TexVoronoi', {'Vector': q, 'Scale': scala}); co = k.n('SeparateColor', {0: v.outputs['Color']}); si = k.rng(co.outputs[1], soglia, soglia + .03); d = k.math('DIVIDE', v.outputs['Distance'], k.rng(co.outputs[0], 0, 1, .35, 1.15)); return k.mul(k.rng(d, r0, r0 * .88), si), k.mul(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', d, r0 * .84)), .035, 0), k.mul(si, bordo))
    l1, b1 = licheni(6.0, .58, .38, .5); l2, b2 = licheni(11, .86, .34, .35); c = k.mix(k.mul(l1, k.rng(med, .30, .55, .55, .92)), c, k.mix(fine, '#8f957e', '#c3c8ac')); c = k.mix(b1, c, '#d3d6be'); c = k.mix(k.mul(l2, k.mul(k.rng(fine, .32, .56, .15, .85), k.rng(med, .40, .56, .25, 1))), c, '#a57f3c'); c = k.mix(k.mul(b2, .4), c, '#bf9c5a')
    z = k.z(k.n('NewGeometry').outputs['Normal']); mu = k.math('ADD', k.noise(p, 5, 7, .75), k.mul(z, -.12)); mm = k.rng(mu, .50 - muschio, .56 - muschio, 0, .92); c = k.mix(mm, c, k.mix(k.noise(p, 90, 3, .7), '#2c3c12', '#7d8f34'))
    h = k.add(k.mul(g, 1.0), k.mul(med, .32), k.mul(fine, .10), k.mul(k.mul(k.rng(cr, 0, .012, -.30, 0), cm), 1.0), k.mul(l1, .04), k.mul(k.mul(mm, k.noise(p, 90, 3, .7)), .35)); k.bsdf(Base_Color=c, Normal=k.bump(h, 1.0, .032)); return k.m


# ================================================================ stagno
def koi(rng, x, y, z, yaw, L, tinta, mat):
    n, nv = 60, 24; u = np.linspace(0, 1, n); th = np.arange(nv) / nv * 2 * np.pi; r = np.interp(u, [0, .05, .15, .35, .6, .82, .92, 1], [.02, .055, .085, .105, .08, .035, .025, .02]); on = .06 * np.sin(u * 4.5 + rng.uniform(0, 6)) * u ** 1.3
    C = np.stack([.5 - u, on, 0 * u], 1); V = C[:, None] + r[:, None, None] * (np.array([0, .82, 0]) * np.cos(th)[None, :, None] + np.array([0, 0, 1.05]) * np.sin(th)[None, :, None]); q = Pezzi(); V = V.reshape(-1, 3)
    m = np.clip((fbm(V, tinta, 7, 2) - .05) / .12, 0, 1)[:, None]; bi, ar, ne = (np.array(lin(c)) for c in ('#f2e6d4', '#e2581a', '#1c1a1a')); col = bi * (1 - m) + (ar if tinta % 3 else ne * .5 + ar * .5) * m; q.add(V, griglia(n, nv), Col=col)
    for l in (1, -1):
        a = np.linspace(-.9, .5, 9); t = np.linspace(0, 1, 6)[:, None]; F = np.stack([.24 - t * .16 * np.cos(a - .5), l * (.07 + t * .14 * np.cos(a * .8)), -.03 - .03 * t * np.ones(9)], -1).reshape(-1, 3); q.add(F, griglia(6, 9, False), Col=np.tile(bi * .9, (54, 1)))
    a = np.linspace(-.55, .55, 11); t = np.linspace(0, 1, 7)[:, None]; F = np.stack([-.49 - t * .22 * (.75 + .5 * np.abs(a)), on[-1] + t * .2 * np.sin(a) + t ** 2 * .05, .02 * np.sin(a * 9) * t], -1).reshape(-1, 3); q.add(F, griglia(7, 11, False), Col=np.tile(bi * .85, (77, 1)))
    ca, sa = math.cos(yaw), math.sin(yaw); q.obj('koi', mat, lambda p: np.stack([x + L * (ca * p[:, 0] - sa * p[:, 1]), y + L * (sa * p[:, 0] + ca * p[:, 1]), z + L * p[:, 2]], 1))


def stagno(rng, sassi):
    cx, cy = STAGNO; th = np.linspace(0, 2 * np.pi, 160, endpoint=False); q = np.linspace(1.04, .0005, 60)[:, None]; R = q * rstagno(th)[None]; x, y = cx + R * np.cos(th), cy + R * np.sin(th); X = np.stack([x, y], -1).reshape(-1, 2)
    z = -.10 - .85 * (1 - np.clip(q, 0, 1) ** 2.6) * np.ones(160); z = z.ravel() + .05 * fbm(X, 5, 4, 4) * np.clip(1.04 - q, 0, .3).repeat(160) * 3
    k = Nodi('fondo', rough=.9); p = k.pos(); g = k.noise(p, 6, 6, .7); k.bsdf(Base_Color=k.ramp(g, [(.3, '#2b2a16'), (.55, '#54502c'), (.75, '#7d7548')]), Normal=k.bump(g, .7, .05)); mesh('fondo', np.c_[X, z], griglia(60, 160), k.m)
    # ghiaia sulla riva sommersa
    a = rng.uniform(0, 6.3, 2600); r = np.sqrt(rng.uniform(.30, 1.02, 2600)); P = np.stack([cx + r * rstagno(a) * np.cos(a), cy + r * rstagno(a) * np.sin(a), -.10 - .85 * (1 - np.clip(r, 0, 1) ** 2.6)], 1); n = len(P)
    sparpaglia('Ghiaia', P, rng.uniform(0, 6.3, (n, 3)) * [.1, .1, 1], rng.uniform(.018, .055, n) * (1 + (rng.random(n) < .05)), rng.integers(0, len(sassi), n), [sorgente(o.copy()) for o in sassi])
    # acqua: riflesso del cielo + rifrazione, assorbimento verde-azzurro
    k = Nodi('acqua', color='#ffffff', rough=.0, trans=1, ior=1.33); p = k.pos(); on = k.math('ADD', k.noise(p, 3.0, 2, .5, .8), k.math('MULTIPLY', k.noise(p, 11, 2), .22)); k.bsdf(Normal=k.bump(on, .12, .08))
    gl = k.n('BsdfGlossy', {'Color': '#dfeeff', 'Roughness': .02, 'Normal': k.bump(on, .10, .08)}); t = k.n('BsdfTransparent', {0: '#cfe6da'}); lp = k.n('LightPath'); f = k.math('MAXIMUM', lp.outputs['Is Shadow Ray'], lp.outputs['Is Diffuse Ray'])
    a = k.n('MixShader', {0: .055, 1: k.b.outputs[0], 2: gl.outputs[0]}); k.shader(k.n('MixShader', {0: f, 1: a.outputs[0], 2: t.outputs[0]}).outputs[0]); va = k.n('VolumeAbsorption', {0: '#5fa08c', 1: 1.5}); k.t.links.new(va.outputs[0], next(n for n in k.t.nodes if n.type == 'OUTPUT_MATERIAL').inputs[1])
    mesh('acqua', np.c_[X, np.full(len(X), -.13)], griglia(60, 160), k.m)
    # pietre del bordo: due giri irregolari
    P, S, Rz = [], [], []; a = 0
    while a < 2 * np.pi - .08: s = rng.uniform(.14, .26); w = s / 1.25; a += w * .92; r = rstagno(a) + rng.uniform(.03, .11); P.append((cx + r * math.cos(a), cy + r * math.sin(a), rng.uniform(.04, .11))); S.append(s); Rz.append(a + np.pi / 2 + rng.normal(0, .35)); a += w * .86
    for _ in range(46): a = rng.uniform(0, 6.3); r = rstagno(a) + rng.uniform(.20, .30); P.append((cx + r * math.cos(a), cy + r * math.sin(a), rng.uniform(.02, .07))); S.append(rng.uniform(.05, .11)); Rz.append(rng.uniform(0, 6))
    n = len(P); sparpaglia('Bordo', P, np.c_[rng.normal(0, .18, n), rng.normal(0, .18, n), Rz], S, rng.permutation(np.arange(n) % len(sassi)), sassi)
    # ninfee
    k = Nodi('ninfea', rough=.30, coat=.2); u, v = k.attr('u'), k.attr('v'); p = k.pos(); ra = k.mul(k.math('PINGPONG', k.mul(v, 15), .5), u); rb = k.mul(k.math('PINGPONG', k.mul(k.math('ADD', v, k.mul(k.noise(p, 9, 2), .012)), 60), .5), u); bi = k.mul(k.rng(rb, .07, .0), k.rng(u, .45, .62)); g = k.noise(p, 5, 5, .65); re = k.voro(k.vadd(p, k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 30.0}).outputs['Color'], (.02, .02, 0))), 48, 'DISTANCE_TO_EDGE')
    c = k.mix(k.rng(g, .3, .7), '#2c6420', '#5b8a30'); c = k.mix(k.rng(re, .10, 0, 0, .22), c, '#8fb050'); c = k.mix(k.rng(ra, .034, .008, 0, .60), c, '#a9c46e'); c = k.mix(k.mul(bi, .35), c, '#9dba62'); c = k.mix(k.mul(k.rng(k.noise(p, 3.2, 4), .52, .68), k.rng(u, .3, .9)), c, '#9a9a3a'); c = k.mix(k.rng(u, .955, 1, 0, .7), c, '#7a4a28'); c = k.mix(k.rng(k.noise(p, 23, 5, .7), .64, .69, 0, .85), c, '#6e4d22'); c = k.mix(k.rng(k.noise(p, 70, 4, .7), .56, .72, 0, .25), c, '#c9c6a8')
    k.bsdf(Base_Color=c, Roughness=k.rng(k.noise(p, 7, 5), .35, .65, .34, .56), Normal=k.bump(k.add(k.rng(ra, .04, 0, 0, .8), k.mul(bi, .3), k.mul(k.rng(re, 0, .12), .10), k.mul(k.noise(p, 34, 3), .12)), .45, .012)); nin = k.m
    for x, y, R, a0 in ((262, 262, .27, 2.0), (322, 250, .17, .3), (292, 322, .31, 5.2), (238, 318, .19, 3.6), (352, 332, .24, 1.0), (268, 372, .20, 4.3), (316, 372, .13, .5), (222, 280, .13, 5.5), (346, 288, .12, 2.7), (330, 392, .11, 3.3)):
        (bx, by), tp = B(x, y), .16; q = np.linspace(.0, 1, 22)[:, None]; t = np.linspace(tp, 2 * np.pi - tp, 90); bo = R * (1 + .009 * np.sin(5 * t + R * 90) + .014 * np.sin(2 * t + R * 50) + .008 * np.sin(11 * t + R * 70) + .005 * np.sin(23 * t + R * 30) - .05 * np.exp(-((t - 1.6 - R * 9) / .05) ** 2)); ap = np.where(np.minimum(t, 2 * np.pi - t) < .5, np.minimum(t, 2 * np.pi - t) - tp, 1); rr = q * bo * (1 - .06 * np.exp(-ap / .05)); zz = -.118 + .03 * R * np.sin(2 * t + R * 40) * q ** 2 + .06 * R * np.exp((q - 1) / .06) * (1 + .8 * np.sin(4 * t + R * 70)) - .02 * R * np.exp(-q / .1)
        mesh('ninfea', np.stack([bx + rr * np.cos(t + a0), by + rr * np.sin(t + a0), np.broadcast_to(zz, rr.shape)], -1).reshape(-1, 3), griglia(22, 90, False), nin, {'u': np.repeat(q[:, 0], 90), 'v': np.tile(t / 6.2832, 22)})
    k = Nodi('petalo_ninfea', rough=.42); t = k.attr('t'); ve = k.math('SINE', k.mul(k.attr('u'), 70)); c = k.ramp(k.math('ADD', t, k.mul(k.math('SUBTRACT', k.attr('tinta'), .5), .3)), [(0, '#e2759b'), (.30, '#f6b6c9'), (.65, '#ffe6ea'), (1, '#fffaf8')]); c = k.mix(k.rng(ve, .2, 1, 0, .16), c, '#ee9db6'); nb = k.bump(ve, .25, .0015); k.bsdf(Base_Color=c, Normal=nb); tr = k.n('BsdfTranslucent', {'Color': k.mix(.3, c, '#ffc0cc'), 'Normal': nb}).outputs[0]; k.shader(k.n('MixShader', {0: .38, 1: k.b.outputs[0], 2: tr}).outputs[0]); pn = k.m; st, _ = zl.material('stami', '#f0b21c', .55, sss=.3)
    r = np.random.default_rng(55)
    for x, y, R in ((276, 288, .185), (336, 262, .13), (250, 352, .11)): fiore_ninfea(r, *B(x, y), R, pn, st)
    # koi
    k = Nodi('koi', rough=.35, coat=.5); sq = k.voro(k.pos(), 62, 'DISTANCE_TO_EDGE', rnd=.55); c = k.attr('Col', 'Color'); c = k.mix(k.rng(sq, .16, 0, 0, .45), c, k.mix(1.0, c, '#8a6a52', 'MULTIPLY')); k.bsdf(Base_Color=c, Normal=k.bump(k.rng(sq, 0, .3), .5, .006)); [koi(rng, *B(x, y), z, w, L, t, k.m) for x, y, z, w, L, t in ((384, 262, -.28, 2.2, .44, 11), (352, 366, -.30, .5, .46, 16), (236, 352, -.32, -.9, .40, 21), (268, 214, -.30, 3.6, .40, 14), (392, 318, -.36, -1.9, .32, 20))]
    # iris e canne sulla riva sinistra
    rng = stato(38379602355089300949056249553282217344, 0, 1317637698); m = mat_erba('canne', ('#2f5a22', '#4d7c30', '#7fa044')); ca = [ciuffo(rng, 22, .10, (.55, .95), (.022, .036), (.05, .5), m, 9) for _ in range(4)]; a = np.array([2.55, 2.75, 2.95, 3.12, 3.35, 3.9, 4.05, .75, .92]); r = rstagno(a) + rng.uniform(.10, .24, len(a)); n = len(a)
    sparpaglia('Canne', np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(n)], np.c_[np.zeros((n, 2)), rng.uniform(0, 6, n)], rng.uniform(.7, 1.05, n), np.arange(n) % 4, ca)


def petalo(L, W, su, conca, nu=10, nv=7, punta=1.0):
    """Petalo lungo x: larghezza a mandorla, incurvato verso l'alto. Ritorna V, F, t."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); w = W * np.sin(np.pi * np.clip(u, .03, .985) ** punta) ** .8; z = L * (su * u + conca * u ** 2) + .5 * w * v ** 2; return np.stack([u * L, v * w, z], -1).reshape(-1, 3), griglia(nu, nv, False), u.ravel()


def rz(V, a, t=(0, 0, 0)): c, s = math.cos(a), math.sin(a); return np.stack([c * V[:, 0] - s * V[:, 1] + t[0], s * V[:, 0] + c * V[:, 1] + t[1], V[:, 2] + t[2]], 1)


def fiore_ninfea(rng, x, y, R, mp, ms):
    q, s = Pezzi(), Pezzi()
    for g, (n, l, su, co, la) in enumerate(((4, 1.04, .06, -.06, .40), (9, 1.0, .14, -.18, .33), (9, .86, .34, -.22, .30), (8, .70, .60, -.22, .26), (7, .52, .86, -.15, .20))):
        a = np.arange(n) * 2 * np.pi / n + g * .43 + rng.normal(0, .07, n); V, F, u, t = lamina(R * l * rng.uniform(.93, 1.05, n), R * la * rng.uniform(.9, 1.1, n), lambda s: np.clip(np.sin(np.pi * np.clip(s * .93 + .06, 0, 1) ** 1.05), .015, 1) ** .72, su + rng.normal(0, .06, n), co + rng.normal(0, .12, n), rng.uniform(.18, .34, n), 17, 6, .03, 0., rng.normal(0, .12, n)); V = gira(V, a, [x, y, -.095 + .010 * g]); q.add(V.reshape(-1, 3), F, u=u, t=t, tinta=np.repeat(rng.random(n), 17 * 13))
    for j in range(70):
        a, e = rng.uniform(0, 6.3), rng.random(); l = R * (.05 + .22 * e); h = R * (.44 - .20 * e) * rng.uniform(.85, 1.1); V, F = tubo(curva([(x + l * .3 * math.cos(a), y + l * .3 * math.sin(a), -.07), (x + l * math.cos(a), y + l * math.sin(a), -.07 + h * .55), (x + l * .80 * math.cos(a), y + l * .80 * math.sin(a), -.07 + h)], 9), R * np.array([.010, .012, .014, .016, .018, .018, .016, .013, .006]), 6, piatto=.5); s.add(V, F)
    q.obj('ninfeafiore', mp); s.obj('stami', ms)


# ================================================================ la foglia grande: nervature gerarchiche, in continuità con quelle del mondo 6
PORT_V = B(660, 620)                                          # centro del portale, come si vede dalla camera (alta 22)
M6 = ((-420, 1330), (-160, 1140), (120, 905), (325, 716), (522, 516), (702, 312), (862, 100), (975, -90))      # costola del mondo 6 (sue unità)


def polilinea(p, n): p = np.asarray(p, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1), t


def dist_curve(X, Y, curve, passo=.0013, vicino=.30):
    """Distanza da un insieme di curve [(punti, raggio)] → (distanza, raggio della curva più vicina)."""
    from scipy.spatial import cKDTree
    p, r = [], []
    for q, w in curve: s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = np.arange(0, s[-1], passo); p.append(np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)); r.append(np.interp(t, s, np.broadcast_to(w, len(q))))
    p = np.vstack(p); r = np.r_[np.concatenate(r), 1e-3]; d, i = cKDTree(p).query(np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32), workers=-1, distance_upper_bound=vicino)
    return np.minimum(d, vicino).reshape(X.shape).astype(np.float32), r[i].reshape(X.shape).astype(np.float32)


def rumore(X, Y, cella, seme, ott=3):
    """Rumore liscio 2D in circa -1..1 (spline su griglie casuali)."""
    from scipy.ndimage import map_coordinates
    r = np.random.default_rng(seme); a = 0; g = 1.
    for _ in range(ott): k = r.uniform(-1, 1, (64, 64)); a = a + g * map_coordinates(k, [Y / cella % 64, X / cella % 64], order=2, mode='grid-wrap').astype(np.float32); g *= .5; cella *= .5
    return a


class Lamina:
    """Forma della foglia grande e mappe (colore, rilievo) calcolate nel piano della foglia; le altre foglie riusano le stesse mappe."""
    L, W, CUORE, SEME = 3.0, 2.12, .12, 2

    @staticmethod
    def piano(u, v, L, W, cuore, seme):
        av = np.abs(v); w = W / 2 * np.sin(np.pi * np.clip(u, .004, .999) ** .62) ** .72 * (1 - .25 * u ** 3); w = np.where(u < .12, np.maximum(w, W * .5 * (u / .12) ** .5 * .75), w)
        x = L * (u - cuore * av ** 1.6 * (1 - u) ** 5) + .05 * L * av * u * (1 - u); y = v * w * (1 + .02 * np.sin(u * 23 + v * 2 + seme)); return x, y, w

    def __init__(s, base, ang, quota):
        """quota(u, v) = altezza liscia: serve a proiettare le nervature del mondo 6 dove la camera le vede."""
        from scipy.spatial import cKDTree
        r = np.random.default_rng(66); s.nu, s.nv = (3200, 2300) if {'final', 'medio'} & set(sys.argv) else (1900, 1370)
        u, v = np.meshgrid(np.linspace(0, 1, 240), np.linspace(-1, 1, 200), indexing='ij'); x, y, _ = s.piano(u, v, s.L, s.W, s.CUORE, s.SEME); y1 = y + .05 * s.L * np.sin(u * 2.4 + s.SEME) * u; ca, sa = math.cos(ang), math.sin(ang)
        Q = np.stack([base[0] + ca * x - sa * y1, base[1] + sa * x + ca * y1], -1) * (22 / (22 - quota(u, v)))[..., None]; albero = cKDTree(Q.reshape(-1, 2)); xy = np.stack([x, y], -1).reshape(-1, 2)
        (Qu, Qv), (xu, xv) = ([np.gradient(A, axis=k).reshape(-1, 2) for k in (0, 1)] for A in (Q, np.stack([x, y], -1)))
        def giu(p):                                            # vista → piano della foglia: punto più vicino della griglia + correzione lineare
            d, i = albero.query(p); e = p - Q.reshape(-1, 2)[i]; a, b = Qu[i], Qv[i]; D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; D = np.where(np.abs(D) < 1e-7, 1e9, D)
            return xy[i] + xu[i] * np.clip((e[:, 0] * b[:, 1] - e[:, 1] * b[:, 0]) / D, -1, 1)[:, None] + xv[i] * np.clip((a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / D, -1, 1)[:, None]
        # la nervatura secondaria S* è la costola del mondo 6; le sue figlie le secondarie del mondo 6
        sei = lambda q: PORT_V + np.asarray(q)[:, :2] / 10; m6 = np.array([((x - 500) / 100, (500 - y) / 100) for x, y in M6]); fig = [], []
        try:                                                   # le stesse vene del mondo 6: ingrandendo, le due foglie combaciano
            import w6
            m, a, b = w6.pinnate(m6, 1.12, 56, 24, 15, np.random.default_rng(66)); q = m[0][0]; vic = lambda q, R: np.hypot(*(q - PORT_V).T).min() < R; fig = [[c for c in (sei(polilinea(c, n)[0]) for c, _ in g) if vic(c, R)] for g, R, n in ((a, 1.4, 380), (b, .75, 16))]; fig = [np.split(giu(np.vstack(g)), len(g)) for g in fig]
        except Exception as e: print('[zl] vene del mondo 6 non trovate:', e); q = curva(m6, 400)
        q = sei(q); S = giu(q[np.hypot(*(q - PORT_V).T) < .62]); S = S[np.argsort(-S[:, 1])]; s.xp, s.yp = giu(PORT_V[None])[0]; s.crea(S, fig, r)

    def crea(s, S, fig, r):
        """Gerarchia vera: secondarie → terziarie a ponte da una secondaria all'altra (ordinate, quindi non si incrociano mai) → maglie poligonali chiuse."""
        from scipy.spatial import cKDTree
        from scipy.interpolate import PchipInterpolator
        from scipy.ndimage import gaussian_filter1d
        L = s.L; x0 = float(np.interp(0, -S[:, 1], S[:, 0])); bordo = lambda x, l: l * np.interp(x, BX, BY); uu = np.linspace(0, 1, 300); BX, BY, _ = s.piano(uu, 1 + 0 * uu, L, s.W, s.CUORE, s.SEME); BX = np.maximum.accumulate(BX); mid = np.stack([np.linspace(-.02, L * .999, 200), 0 * np.linspace(0, 1, 200)], 1); m = [(mid, (.10 + 1.15 * np.linspace(1, 0, 200) ** .85) * .046)]
        sec, ter, rag, q3 = [], [], np.linspace(0, 1, 40), np.random.default_rng(77)
        def secondaria(x, l, P=None):
            """Parte quasi perpendicolare alla costola, si piega verso la punta vicino al margine e si chiude ad arco sulla vicina."""
            p = np.array([x, 0.]) if P is None else P[-1].copy(); out = [p.copy()] if P is None else list(P); h = .012; w = r.uniform(0, 6.3); giro = 0; f0 = 93 - 30 * zl.smooth(.45, 1.0, x / L) + r.normal(0, 2)
            for _ in range(260):
                q = min(1, abs(p[1]) / max(.05, abs(bordo(p[0], 1)))); a = f0 - 13 * q - 62 * zl.smooth(.66, .97, q) + 2.5 * math.sin(q * 9 + w); p = p + h * np.array([math.cos(math.radians(a)), l * math.sin(math.radians(a))]); out.append(p.copy())
                giro += q > .80
                if q > .955 or p[0] > L * .97 or giro > 42: break
            return np.array(out)
        fitta = lambda q: polilinea(q, max(8, int(np.hypot(*np.diff(q, axis=0).T).sum() / .004)))
        vers = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
        def bez(p, a, b, q, n=40): t = np.linspace(0, 1, n)[:, None]; return p * (1 - t) ** 3 + 3 * a * t * (1 - t) ** 2 + 3 * b * t * t * (1 - t) + q * t ** 3
        def ponti(A, B, nodi, passo=.098):
            """Terziarie fra due bordi. nodi = corrispondenza crescente (tratto di A, tratto di B); ogni ponte sta sempre fra i due vicini."""
            (A, a_), (B, b_) = fitta(A), fitta(B); f = PchipInterpolator(*np.array(nodi, float).T); t = np.linspace(0, a_[-1], 900); g = np.clip(f(t), 0, b_[-1]); c = (t + g) / 2; pos = []; k = passo * q3.uniform(.45, .7)
            while k < c[-1] - .035: pos.append(k); k += passo * q3.uniform(.80, 1.22)
            pt = lambda Q, q_, z: np.stack([np.interp(z, q_, Q[:, 0]), np.interp(z, q_, Q[:, 1])], -1)
            pos = np.array(pos); ta = np.interp(pos, c, t); tb = np.interp(ta, t, g); ok = []
            for i in range(len(pos)):                          # niente ventagli: due ponti non toccano la stessa vena troppo vicini
                if not ok or min(ta[i] - ta[ok[-1]], tb[i] - tb[ok[-1]]) > passo * .46: ok.append(i)
            pos, ta, tb = pos[ok], ta[ok], tb[ok]; P, Q = pt(A, a_, ta), pt(B, b_, tb)
            def nor(X, x_, z, verso): T = np.stack([gaussian_filter1d(np.gradient(X[:, i]), 16, mode='nearest') for i in (0, 1)], 1); T = vers(pt(T, x_, z)); N = np.stack([-T[:, 1], T[:, 0]], 1); return N * np.sign((N * verso).sum(1, keepdims=True) + 1e-9)
            D = Q - P; lu = np.linalg.norm(D, axis=1, keepdims=True); na, nb = nor(A, a_, ta, D), nor(B, b_, tb, -D); fa, fb = q3.uniform(0, 6.3, 2); C = []
            for i in range(len(pos)):
                d = D[i] / lu[i]; z = bez(P[i], P[i] + lu[i] * .34 * vers(.40 * na[i] + .60 * d), Q[i] + lu[i] * .34 * vers(.40 * nb[i] - .60 * d), Q[i]); n = np.array([-d[1], d[0]]); on = lu[i] * (.035 * math.sin(pos[i] * 6 + fa) * np.sin(np.pi * rag) + .020 * np.sin(2 * np.pi * rag + pos[i] * 5 + fb)) + min(.008, .05 * lu[i, 0]) * np.sin(rag * q3.uniform(7, 13) + q3.uniform(0, 6.3)) * np.sin(np.pi * rag); C.append(z + n * on[:, None])
            varco = np.zeros(len(C) + 1, bool); rotto = varco.copy(); spess = lambda n, a=1., b=1.: .0023 * np.interp(np.linspace(0, 1, n), [0, .5, 1], [a, .62 * (a + b) / 2, b])
            for i, z in enumerate(C):                          # qualcuna si spezza e i due rami si appoggiano alle vicine; altre mandano un ramo che si unisce alla vicina
                u = q3.random()
                if 0 < i < len(C) - 1 and not rotto[i] and lu[i] > .17 and not rotto[i - 1] and not varco[i - 1] and u < .26:
                    rotto[i] = varco[i - 1] = varco[i] = True; su = 1 if q3.random() < .5 else -1
                    for w, v, e in ((z, C[i + su], int(q3.integers(20, 26))), (z[::-1], C[i - su][::-1], int(q3.integers(20, 26)))):
                        j = e - 9; q = v[e + 3]; ter.append((np.vstack([w[:j], bez(w[j], w[j] + (w[j] - w[j - 1]) * 4, q - (v[e + 3] - v[e - 1]) * .9 - (q - w[j]) * .12, q, 16)]), spess(j + 16, 1, .5)))
                    continue
                ter.append((z, spess(40)))
                if i + 1 < len(C) and lu[i] > .15 and u > .62 and not (varco[i] or varco[i - 1]):
                    varco[i] = rotto[i + 1] = True; a, b = (z, C[i + 1]) if q3.random() < .5 else (C[i + 1], z); j = int(q3.integers(10, 18)); e = min(37, j + int(q3.integers(7, 13))); q = b[e]; ter.append((bez(a[j], a[j] + (a[j + 1] - a[j]) * 4, q - (b[e] - b[e - 1]) * 3, q, 18), .0016 * np.linspace(1, .8, 18)))
        def chiusura(A, B):
            """Arco vicino al margine: la punta di A raggiunge B. Ritorna la curva e il punto di B (lunghezza d'arco)."""
            (B, b_), e = fitta(B), A[-1]; j = int(np.argmin(np.hypot(*(B - e).T))); q = B[j]; d = np.hypot(*(q - e)); T = vers(A[-1] - A[-4]); w = vers(B[min(j + 2, len(B) - 1)] - B[max(j - 2, 0)]); n = np.array([-w[1], w[0]]); n = n * np.sign(n @ (e - q)); z = bez(e, e + T * d * .40, q + n * d * .35, q, 30); lim = np.abs(bordo(z[:, 0], 1)) * .965; z[:, 1] = np.sign(z[:, 1]) * np.minimum(np.abs(z[:, 1]), lim); return z, b_[j]
        def dentro(p, G):
            a, b = G, np.roll(G, -1, 0); x, y = p[:, :1], p[:, 1:]; q = (a[:, 1] > y) != (b[:, 1] > y); return ((q & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-12) + a[:, 0])).sum(1) % 2) == 1
        xs = {-1: [x0 - 1.29, x0 - .97, x0 - .53, None, x0 + .51, x0 + .91, x0 + 1.19], 1: [x0 - 1.33, x0 - 1.10, x0 - .74, x0 - .27, x0 + .23, x0 + .67, x0 + 1.03, x0 + 1.27]}; pioli = []; lung = lambda q: np.hypot(*np.diff(q, axis=0).T).sum()
        for l in (-1, 1):
            if l > 0: r = stato(162474447544164356161680937210783581164)            # le secondarie di questo lato restano dove sono
            g = [secondaria(x, l) if x is not None else secondaria(x0, l, np.vstack([[x0, 0], S[(S[:, 1] < -.01) & (S[:, 1] > -.66)]])) for x in xs[l]]; sec += [(q, .0062 * np.linspace(1.15, .30, len(q)) ** .8 * np.clip((len(q) - np.arange(len(q))) / 16, .45, 1)) for q in g]
            orlo = np.stack(s.piano(uu, l * .95 + 0 * uu, L, s.W, s.CUORE, s.SEME)[:2], 1); costa = lambda a, b: np.stack([np.linspace(a, b, 60), np.zeros(60)], 1)
            for k in range(len(g) - 1):                        # settore fra la secondaria k e la seguente
                A, B = g[k], g[k + 1]; z, bs = chiusura(A, B); ter.append((z, .0062 * .30 ** .8 * .8 * np.linspace(.62, .55, 30))); xa, xb = A[0, 0], B[0, 0]; W = xb - xa; bb, bl = fitta(B); bb = bb[bl <= bs + 1e-6]; AA = np.vstack([A, z[1:]])
                if fig[0] and l < 0 and k in (2, 3):           # accanto a S* le figlie sono quelle del mondo 6
                    G = np.vstack([costa(xa, xb) + [0, -.012], bb, AA[::-1]]); lim = cKDTree(np.vstack([G, bb]))
                    for gr, tipo in ((fig[0], ter), (fig[1], pioli)):
                        for c in gr:
                            ok = dentro(c, G); q = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])).reshape(-1, 2)
                            if not len(q): continue
                            i, j = q[np.argmax(q[:, 1] - q[:, 0])]
                            if tipo is ter:
                                i, j = max(i - 1, 0), min(j + 1, len(c))
                                w = c[i:j]; e = [lim.query(w[k])[0] for k in (0, -1)]
                                if lung(w) > .05 and max(e) < .035:             # i capi arrivano fino alla vena, mai sospesi
                                    w = np.vstack([lim.data[lim.query(w[0] - vers(w[3] - w[0]) * e[0])[1]], w, lim.data[lim.query(w[-1] + vers(w[-1] - w[-4]) * e[1])[1]]]); ter.append((w, .0026 * np.interp(np.linspace(0, 1, len(w)), [0, .7, 1], [1, .6, .7])))
                            elif j - i == len(c) and np.hypot(*(c[0] - c[-1])) < .16 and np.hypot(*(c.mean(0) - [s.xp, s.yp])) < .62: pioli.append((c, .0012))
                    continue
                tl = .15 + .28 * W if not (l < 0 and k == 4) else -.16                    # pendenza: verso la punta le terziarie risalgono alla costola
                if tl > 0: P_ = np.vstack([costa(xb - .01, xa)[:-1], A, z[1:]]); ponti(P_, bb, [(0, 0), (W, tl), (W + (lung(AA) - .0) * .5, tl + (bs - tl) * .60), (lung(P_), lung(bb))])
                else: P_ = np.vstack([costa(xa + .01, xb)[:-1], bb]); ponti(P_, AA, [(0, 0), (W, -tl), (W + bs * .5, -tl + (lung(AA) + tl) * .42), (lung(P_), lung(AA))])
            # base e punta: ponti verso un arco parallelo al margine
            e = int(np.argmin(np.hypot(*(orlo - g[0][-1]).T))); q = orlo[:e]; rag_ = .0017 * np.linspace(.5, 1, e); ter.append((np.vstack([q, g[0][-1:]]), np.r_[rag_, .0017])); P_ = np.vstack([costa(0, g[0][0, 0])[:-1], g[0]]); ponti(P_, q, [(0, .20), (lung(P_) * .5, .20 + (lung(q) - .20) * .5), (lung(P_), lung(q))], .11)
            e = int(np.argmin(np.hypot(*(orlo - g[-1][-1]).T))); q = orlo[e:-2]; ter.append((np.vstack([g[-1][-1:], q]), np.r_[.0015, .0015 * np.linspace(1, .4, len(q))])); P_ = np.vstack([g[-1][::-1], costa(g[-1][0, 0], L * .99)[1:]]); ponti(P_, q, [(0, 0), (lung(P_) * .5, lung(q) * .5), (lung(P_), lung(q))], .085)
        s.vene = m, sec, ter, pioli; s.bordo = bordo
        # maglie: semi a coppie ai due lati di ogni nervatura (così la nervatura è un lato delle celle e la rete vi si attacca), poi riempimento regolare
        M = .034; semi, griglia_ = [], {}
        def metti(p, d):
            i, j = int(p[0] // M), int(p[1] // M)
            for a in (i - 1, i, i + 1):
                for b in (j - 1, j, j + 1):
                    for q in griglia_.get((a, b), ()):
                        if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < d * d: return False
            semi.append(p); griglia_.setdefault((i, j), []).append(p); return True
        for gr in (m, sec, ter, pioli):
            for c, _ in gr:
                c, t = fitta(c); T = vers(np.gradient(c, axis=0)); i = 3
                while i < len(c) - 2:
                    h = M * q3.uniform(.36, .46); n = np.array([-T[i, 1], T[i, 0]]) * h; a, b = tuple(c[i] + n), tuple(c[i] - n)
                    if metti(a, M * .62): metti(b, M * .62)
                    i += max(1, int(M * q3.uniform(.80, 1.15) / .004))
        for p in np.stack([q3.uniform(-.38, 3.02, 60000), q3.uniform(-1.12, 1.12, 60000)], 1): metti(tuple(p), M * q3.uniform(.80, 1.0))
        s.semi = np.array(semi); print('[zl] nervature', len(sec), len(ter), len(pioli), 'maglie', len(semi))

    def mappe(s):
        from scipy.ndimage import gaussian_filter
        from scipy.spatial import cKDTree
        r = np.random.default_rng(12); u, v = np.meshgrid(np.linspace(0, 1, s.nu), np.linspace(-1, 1, s.nv), indexing='ij'); X, Y, w = (a.astype(np.float32) for a in s.piano(u, v, s.L, s.W, s.CUORE, s.SEME)); del u; m, sec, ter, qua = s.vene; wx, wy = rumore(X, Y, .040, 1, 2) * .0022 + rumore(X, Y, .0085, 41, 2) * .0011, rumore(X, Y, .040, 2, 2) * .0022 + rumore(X, Y, .0085, 42, 2) * .0011
        ga = lambda d, w: np.exp(-(d / w) ** 2); d1, r1 = dist_curve(X, Y, m); d2, r2 = dist_curve(X, Y, sec); d3, r3 = dist_curve(X + .5 * wx, Y + .5 * wy, ter); d4, _ = dist_curve(X + wx, Y + wy, qua, .0012, .08)
        # maglie chiuse fra le terziarie: distanza dal lato della cella (minimo sulle bisettrici coi vicini), a blocchi per usare poca memoria
        dm = np.empty(X.size, np.float32); al, qm, xy = cKDTree(s.semi), s.semi, np.stack([(X + 1.3 * wx).ravel(), (Y + 1.3 * wy).ravel()], 1)
        for a in range(0, X.size, 1 << 19):
            b = slice(a, a + (1 << 19)); D, I = al.query(xy[b], k=4, workers=-1); dm[b] = ((D[:, 1:] ** 2 - D[:, :1] ** 2) / (2 * np.linalg.norm(qm[I[:, 1:]] - qm[I[:, :1]], axis=2) + 1e-9)).min(1)
        dm = dm.reshape(X.shape); del xy, D, I
        # areole: celle di misura variabile (semi più fitti a zone), chiuse dentro le maglie più grandi
        n = 74000; q = np.stack([r.uniform(X.min(), X.max(), n), r.uniform(-1.1, 1.1, n)], 1); q = q[r.random(n) < np.clip(.42 + .55 * rumore(q[:, 0], q[:, 1], .09, 7, 2), .08, 1)]; dd, ii = cKDTree(q).query(np.stack([(X + 1.6 * wx).ravel(), (Y + 1.6 * wy).ravel()], 1), k=2, workers=-1); d5 = ((dd[:, 1] ** 2 - dd[:, 0] ** 2) / (2 * np.linalg.norm(q[ii[:, 0]] - q[ii[:, 1]], axis=1) + 1e-9)).reshape(X.shape).astype(np.float32); c5 = r.random(len(q))[ii[:, 0]].reshape(X.shape).astype(np.float32); del dd, ii
        big = np.minimum(np.minimum(d1 - .006, d2 - .002), d3); sm = zl.smooth
        h = .0085 * (1 - ga(np.minimum(d1, d2), .045)) + .0026 * sm(0, .024, big) + .00085 * sm(0, .009, np.minimum(d4, big)) + .00042 * sm(0, .008, np.minimum(np.minimum(d4, dm), big)) + .00052 * sm(0, .0055, np.minimum(np.minimum(d5, d4), dm)) * (.55 + .45 * c5); h -= .016 * ga(d1, .30 * r1 / .046 * .05) + .0050 * ga(d2, r2 * 2.0); h += .017 * ga(d1, r1 * .62) + .0036 * ga(d2, r2 * .8) + .0004 * ga(d3, r3 * .8); h += .00040 * (c5 - .5) + .0003 * rumore(X, Y, .012, 8, 2)
        # colore
        c = lambda t: np.array(lin(t)[:3], np.float32); k = np.clip(.5 + .5 * rumore(X, Y, .30, 12, 5), 0, 1)[..., None]; col = c('#1d4a11') * (1 - k) + c('#2e5e18') * k; col *= (1 + .13 * (c5 - .5) + .10 * rumore(X, Y, .06, 15, 3))[..., None]
        gi = np.clip(rumore(X, Y, .55, 16, 4) - .35, 0, 1)[..., None] * .55; col = col * (1 - gi) + c('#5d8a2a') * gi                 # zone più gialle
        al = (.5 * ga(d1, .032) + .35 * ga(d2, .012) + .18 * ga(d3, .005))[..., None]; col = col * (1 - al) + c('#447c28') * al
        for q, t, p in ((ga(np.minimum(d5, d4), .0011), '#4f832b', .17), (np.maximum(.50 * ga(dm, .0012), .85 * ga(d4, .0013)), '#5f9036', .50), (ga(d3, r3 * .75), '#76a143', .72), (1 - sm(r2 * .55, r2 * 1.15, d2), '#8bad55', .82), (1 - sm(r1 * .50, r1 * .74, d1), '#9db768', .90)): p = (q * p)[..., None]; col = col * (1 - p) + c(t) * p
        st = rumore(X * .06, Y, .010, 31, 3) * (1 - sm(r1 * .5, r1 * .74, d1)); col *= (1 + .16 * st)[..., None]; h += .0010 * st                                  # striature della costola
        # macchie, punture d'insetto, margine appena secco
        sp = np.zeros(X.shape, np.float32); av = np.abs(v); mar = w * (1 - av)
        for _ in range(170):
            x, y, R, o = r.uniform(.1, 2.9), r.uniform(-1, 1), .0025 + .010 * r.power(.35), r.uniform(.3, .9)
            if np.hypot(x - s.xp, y - s.yp) < .10: continue
            A = np.abs(X[:, s.nv // 2] - x) < R * 3 + .12; i = np.flatnonzero(A); a = slice(i[0], i[-1] + 1); d = np.hypot(X[a] - x, Y[a] - y) / R * (1 + .25 * rumore(X[a], Y[a], .008, 9, 1)); sp[a] = np.maximum(sp[a], (1 - sm(.6, 1.25, d)) * o)
        sp = sp[..., None]; col = col * (1 - .8 * sp) + c('#4e3a14') * .8 * sp; q = (sm(.009, .0, mar) * .5 + sm(.05, 0, mar) * .25 * np.clip(rumore(X, Y, .12, 21, 3) + .2, 0, 1))[..., None]; col = col * (1 - q) + c('#8f8f3c') * q
        px = s.nu / s.L; bas = gaussian_filter(h, (.055 * px, .055 * s.nv / s.W)); H = h - bas; s.bas = bas; s.hs = .030
        def salva(a, nome, bit): f = os.path.join(zl.OUT, f'.w5{os.getpid()}_{nome}.png'); Image.fromarray(a[::-1]).save(f, compress_level=1); im = bpy.data.images.load(f); im.name = nome; im.pack(); os.remove(f); return im
        a = np.where(col < .0031308, col * 12.92, 1.055 * np.clip(col, 0, 1) ** (1 / 2.4) - .055); s.col = salva((np.clip(a, 0, 1) * 255).round().astype(np.uint8), 'foglia_colore', 8); s.ril = salva((np.clip(H / s.hs + .5, 0, 1) * 65535).astype(np.uint16), 'foglia_rilievo', 16); s.ril.colorspace_settings.name = 'Non-Color'; return s

    def altezza(s, u, v):
        from scipy.ndimage import map_coordinates
        return map_coordinates(s.bas, [u * (s.nu - 1), (v * .5 + .5) * (s.nv - 1)], order=1)


def mat_foglia(nome, F, tono='#ffffff', q=0.0, riflesso=.42):
    k = Nodi(nome, rough=riflesso); vec = k.n('CombineXYZ', {0: k.math('MULTIPLY_ADD', k.attr('v'), .5, .5), 1: k.attr('u')}).outputs[0]; c = k.img(F.col, vec, 'Cubic', 'EXTEND'); p = k.pos(); h = k.img(F.ril, vec, 'Cubic', 'EXTEND')
    if q: c = k.mix(q, c, k.mix(1.0, c, tono, 'MULTIPLY'))
    po = k.noise(p, 60, 4, .7); c = k.mix(k.rng(po, .60, .82, 0, .07), c, '#b9b49a')                                   # un velo di polvere
    nn = k.bump(h, 1.0, F.hs, k.bump(k.noise(p, 260, 2), .25, .0012)); d = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': k.rng(k.noise(p, 9, 5), .3, .7, riflesso - .02, riflesso + .18), 'Specular IOR Level': .30, 'Normal': nn})
    t = k.n('BsdfTranslucent', {'Color': k.mix(1.0, c, '#e6f07a', 'MULTIPLY'), 'Normal': nn}); k.shader(k.n('MixShader', {0: .20, 1: d.outputs[0], 2: t.outputs[0]}).outputs[0]); return k.m


def quota_foglia(u, v, L, W, z0, arco, seme):
    """Portamento della lamina senza i rilievi fini: arco, gronda lungo la costola, margine ondulato."""
    av = np.abs(v); w = Lamina.piano(u, v, L, W, .12, seme)[2]; tw = np.random.default_rng(seme).normal()
    return z0 + arco * L * np.sin(np.pi * np.clip(u * .82 + .1, 0, 1)) + .16 * w * av ** 1.4 + .022 * L * np.sin(u * 14 + (v > 0) * 2 + seme) * av ** 4 + .010 * L * np.sin(u * 31 + v * 2 + seme * 2) * av ** 8 + .02 * L * tw * v


def foglia(F, mat, base, ang, L, W, z0, arco, seme, picc=None, nu=150, nv=101, morsi=()):
    """base = attacco del picciolo; ang = direzione della punta; arco = quanto si alza prima di ricadere; F = mappe della lamina."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); av = np.abs(v); x, y, w = Lamina.piano(u, v, L, W, .12, seme); lato = -1 if seme % 2 else 1
    for u0, l, a, b in morsi: y = y * (1 - a * np.exp(-np.abs((u - u0) / b) ** 2.6) * (v * l > 0) * zl.smooth(.55, 1, av))                  # rosicchiature
    y = y + .05 * L * np.sin(u * 2.4 + seme) * u; z = quota_foglia(u, v, L, W, z0, arco, seme) + F.altezza(u, v * lato) * L / 3 * 1.5 - .07 * w * np.exp(-(av / .06)); ca, sa = math.cos(ang), math.sin(ang); V = np.stack([base[0] + ca * x - sa * y, base[1] + sa * x + ca * y, z], -1); mesh('foglia', V.reshape(-1, 3), griglia(nu, nv, False), mat, {'u': u.ravel(), 'v': (v * lato).ravel()})
    mid = V[:, nv // 2] - np.array([0, 0, .012]); q = Pezzi(); n = np.linspace(.030, .006, nu) * L / 2.4; a, b = tubo(mid[::3], n[::3], 8); q.add(a, b)
    if picc is not None: a, b = tubo(curva([(picc[0], picc[1], .02), (picc[0] * .5 + base[0] * .5, picc[1] * .5 + base[1] * .5, z0 * .75), tuple(mid[1])], 20), np.linspace(.045, .032, 20) * L / 2.4, 10); q.add(a, b)
    q.obj('nervo', GAMBO); return V


def rugiada(V, r):
    """Gocce sulla foglia grande, come nel mondo 6: quasi tutte minuscole. Per i raggi d'ombra l'acqua è trasparente e concentra la luce."""
    k = Nodi('goccia', '#ffffff', rough=0, trans=1, ior=1.333); ge = k.n('NewGeometry'); d = k.math('ABSOLUTE', k.n('VectorMath', {0: ge.outputs['Normal'], 1: ge.outputs['Incoming']}, operation='DOT_PRODUCT').outputs['Value']); f = k.rng(d, .80, .99, .30, 1.6, True); lp = k.n('LightPath'); t = k.n('BsdfTransparent', {0: k.n('CombineColor', {0: f, 1: f, 2: f}).outputs[0]}).outputs[0]
    k.shader(k.n('MixShader', {0: lp.outputs['Is Shadow Ray'], 1: k.n('MixShader', {0: lp.outputs['Is Diffuse Ray'], 1: k.b.outputs[0], 2: k.n('BsdfTransparent').outputs[0]}).outputs[0], 2: t}).outputs[0]); go = []
    for i in range(4): a, b = ellissoide((0, 0, 0), (1, 1, .72), 24, 32); th = np.arctan2(a[:, 1], a[:, 0]); a[:, :2] *= (1 + (.05 * np.cos(2 * th + i) + .04 * np.cos(3 * th + 2 * i)) * np.hypot(a[:, 0], a[:, 1]))[:, None]; go.append(sorgente(mesh('goccia', a, b, k.m)))
    nu, nv = V.shape[:2]; P, S = [], []
    while len(P) < 330:
        i, j = int(r.uniform(.04, .93) * nu), int(r.uniform(.05, .95) * nv); p = V[i, j]; s = min(.0032 * r.uniform(.012, 1) ** -.60, .042); a = p[:2] * 22 / (22 - p[2]) - PORT_V; d = np.hypot(*a)
        if d < .50 and s > .006 or np.sin(p[0] * 5 + 1.7 * np.sin(p[1] * 4)) + np.sin(p[1] * 6 + 2) < r.uniform(-2, 1.4) or any(np.hypot(*(p[:2] - q[:2])) < (s + t) * 1.15 for q, t in zip(P, S)): continue
        P.append(p + [0, 0, s * .45]); S.append(s)
    sparpaglia('Rugiada', np.array(P), np.c_[np.zeros((len(P), 2)), r.uniform(0, 6, len(P))], np.array(S), r.integers(0, 4, len(P)), go)


def cespo(rng):
    global GAMBO
    ang = math.radians(137); dr = np.array([math.cos(ang), math.sin(ang)]); no = np.array([-dr[1], dr[0]]); ce = PORTALE + no * .50 * (1 if no[0] < 0 else -1); base = ce - dr * 1.45      # la foglia della coccinella: il portale cade fra nervatura e margine
    F = Lamina(base, ang, lambda u, v: quota_foglia(u, v, 3.0, 2.12, .55, .05, 2)).mappe()
    k = Nodi('gambo', rough=.45); k.bsdf(Base_Color=k.mix(k.noise(k.pos(), 9), '#6f9a4a', '#a2b872')); GAMBO = k.m; m2, m3 = mat_foglia('foglia2', F, '#a8bf8a', .7), mat_foglia('foglia3', F, '#dcdc9a', .6); C = CESPO
    for i, (a, L, W, z, d) in enumerate(((-75, 1.35, .95, .22, .14), (-22, 1.25, .92, .26, .12), (28, 1.5, 1.05, .30, .14), (78, 1.42, .98, .24, .12), (-125, 1.45, 1.02, .28, .12), (176, 1.3, .95, .2, .1), (-50, .95, .68, .42, .1), (3, .98, .7, .46, .1), (52, .9, .62, .5, .08), (-100, .9, .64, .44, .1), (205, 1.05, .74, .36, .1))):
        t = math.radians(a + rng.normal(0, 5)); foglia(F, m2 if i % 3 else m3, C + d * np.array([math.cos(t), math.sin(t)]), t, L, W, z, .10 + .03 * rng.random(), i + 3, C, morsi=((.55 + .03 * i, 1 if i % 2 else -1, .10, .012),) if i % 3 == 1 else ())
    V = foglia(F, mat_foglia('foglia1', F), base, ang, 3.0, 2.12, .55, .05, 2, C, 420, 281, ((.315, 1, .055, .010), (.342, 1, .035, .007), (.805, -1, .06, .009))); rugiada(V, np.random.default_rng(51))


# ================================================================ arnia di paglia (bugno) su una fetta di tronco
def arnia(rng):
    X, Y = ARNIA; k = Nodi('legno', rough=.72); k.b.inputs['Specular IOR Level'].default_value = .3; p = k.pos(); q = k.n('VectorMath', {0: p, 1: (X + .03, Y - .02, 0)}, operation='SUBTRACT').outputs[0]; q = k.vadd(q, k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 2.6, 'Detail': 3}).outputs['Color'], (.07, .07, 0))); q = k.vadd(q, (-.035, -.035, 0))
    ra = k.n('VectorMath', {0: k.scala(q, (1, 1, 0))}, operation='LENGTH').outputs['Value']; di = k.scala(k.n('VectorMath', {0: q}, operation='NORMALIZE').outputs[0], (1, 1, 0)); rag = k.n('CombineXYZ', {0: ra}).outputs[0]; an = k.math('FRACT', k.add(k.mul(ra, 46), k.mul(k.noise(rag, 8, 3), 9))); scuri = k.noise(rag, 17, 2)      # anelli: legno chiaro in primavera, riga scura in estate, annate diverse
    fib = k.noise(k.vadd(k.scala(di, (24, 24, 1)), k.scala(rag, (3, 1, 1))), 2.2, 5, .7); cre = k.mul(k.rng(k.noise(k.scala(di, (1, 1, 0)), 5.2, 5, .62), .645, .662), k.rng(k.add(ra, k.mul(fib, .2)), .22, .50)); por = k.noise(p, 210, 3, .7); g = k.noise(p, 7, 6, .7)
    c = k.mix(k.math('POWER', an, 3.4), k.mix(k.rng(scuri, .35, .65), '#c9a878', '#b48f5e'), '#8a6238'); c = k.mix(k.rng(k.add(ra, k.mul(g, .12)), .36, .26, 0, .5), c, k.mix(1.0, c, '#c89a70', 'MULTIPLY')); c = k.mix(k.rng(fib, .35, .7, .35, 0), c, '#7d5a36'); c = k.mix(k.rng(por, .36, .5, .45, 0), c, '#5e4226'); c = k.mix(k.rng(g, .46, .72, 0, .62), c, '#9b9384'); c = k.mix(k.rng(k.noise(p, 11, 6, .75), .62, .72, 0, .55), c, '#5f5a3c'); c = k.mix(k.mul(cre, .92), c, '#1e140c')
    cp = k.voro(k.vadd(k.scala(p, (1, 1, .5)), k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 16.0, 'Detail': 3}).outputs['Color'], (.06, .06, .06))), 15, 'DISTANCE_TO_EDGE'); gc = k.noise(p, 34, 6, .75); ct = k.mix(k.rng(gc, .3, .7), '#2c1f15', '#7c6650'); ct = k.mix(k.rng(cp, .10, .0), ct, '#120c08'); ct = k.mix(k.rng(k.noise(p, 9, 5, .7), .55, .63, 0, .8), ct, '#6d7a34'); ct = k.mix(k.rng(k.noise(p, 14, 5, .8), .62, .67, 0, .7), ct, '#a9ab92'); mc = k.rng(k.n('Attribute', attribute_name='corteccia').outputs['Factor'], .45, .55)
    c = k.mix(mc, c, ct); h = k.n('Mix', {0: mc, 2: k.add(k.mul(an, -.10), k.mul(cre, -2.2), k.mul(fib, .45), k.mul(por, .20)), 3: k.add(k.rng(cp, 0, .20, 0, 1.8), k.mul(gc, 1.3))}, data_type='FLOAT').outputs[0]; k.bsdf(Base_Color=c, Normal=k.bump(h, .9, .022))
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False); ta = np.linspace(0, 2 * np.pi, 900, endpoint=False); b = 1 + .02 * np.sin(5 * ta) + .015 * np.sin(11 * ta + 1) + .01 * np.sin(23 * ta); rr = np.r_[np.array([1.0, 1.03, 1.035, 1.03, 1.02, 1.005, .990, .975, .962, .955, .945, .93]), np.linspace(.9, .02, 14)] * .72; zt = np.r_[[-.02, .06, .12, .165, .195, .212, .220, .222, .220, .2235, .225, .2255], np.full(14, .225)]; w = np.r_[np.array([1, 1, 1, 1, 1, 1, .9, .7, .4, .1]), np.zeros(16)]
    U = np.stack([np.cos(ta) * 11, np.sin(ta) * 11], 1); ru = np.stack([fbm(np.c_[U, np.full(900, i_ * .9)], 71, 1.6, 4) for i_ in range(len(rr))]); R_ = rr[:, None] * b * (1 + .022 * ru * w[:, None]); mesh('tronco', np.stack([X + R_ * np.cos(ta), Y + R_ * np.sin(ta), zt[:, None] + .016 * np.roll(ru, 3, 0) * w[:, None]], -1).reshape(-1, 3), griglia(len(rr), 900), k.m, {'corteccia': np.repeat(np.r_[np.ones(9), np.zeros(17)], 900)})
    k = Nodi('paglia'); q = k.attr('tinta'); c = k.ramp(q, [(0, '#8a5a1e'), (.35, '#b98534'), (.7, '#d8ab56'), (1, '#ecd08a')]); k.bsdf(Base_Color=c, Roughness=.42, Specular_IOR_Level=.45); pg = k.m
    # corda a spirale: base 0.47, sale a cupola; ogni giro è un fascio di steli veri
    giri = 12; r0 = .47; H = .64; pr = .058; n = 2600; t = np.linspace(0, 1, n); s = t * giri; s0 = np.linspace(0, 1, 400); prof = np.stack([r0 * np.cos(s0 * np.pi / 2) ** .82, .28 + H * np.sin(s0 * np.pi / 2)], 1); al = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]); al /= al[-1]
    R = np.interp(t * .985, al, prof[:, 0]); Z = np.interp(t * .985, al, prof[:, 1]); a = s * 2 * np.pi; dRZ = np.gradient(np.stack([R, Z], 1), axis=0); no = np.stack([np.interp(t, al, np.gradient(prof[:, 1])), -np.interp(t, al, np.gradient(prof[:, 0]))], 1); no /= np.linalg.norm(no, axis=1, keepdims=True)
    C = np.stack([R * np.cos(a), R * np.sin(a), Z], 1); ra = np.stack([np.cos(a), np.sin(a), 0 * a], 1); N = no[:, :1] * ra + no[:, 1:] * np.array([0, 0, 1]); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.cross(T, N)
    V, F = tubo(C, .024, 10); k = Nodi('anima', color='#6a4214', rough=.9); mesh('anima', V + [X, Y, 0], F, k.m)
    R0, D0, tin = [], [], []; K = 30; h = bpy.data.hair_curves.new('steli'); m = 150; Pt = []
    for i in range(3400):                                     # steli lunghi attorcigliati attorno all'anima
        c0 = rng.random() ** 1.0 * (n - 60); ln = int(rng.uniform(70, 220) * (1 + c0 / n)); j = np.linspace(c0, min(c0 + ln, n - 1), 16); j0 = j.astype(int); f = rng.uniform(0, 6.3) + np.linspace(0, rng.uniform(.3, .9), 16); rr = .0275 * rng.uniform(.9, 1.12); e = np.linspace(-1, 1, 16) ** 8 * rng.uniform(0, .012)
        Pt.append(C[j0] + (rr + e)[:, None] * (np.cos(f)[:, None] * N[j0] + np.sin(f)[:, None] * S[j0]) + [X, Y, 0])
    Pt = np.array(Pt); h.add_curves([16] * len(Pt)); h.attributes['position'].data.foreach_set('vector', Pt.astype(np.float32).ravel()); r = np.repeat(rng.uniform(.0018, .0036, len(Pt)), 16); h.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', r.astype(np.float32)); h.attributes.new('tinta', 'FLOAT', 'CURVE').data.foreach_set('value', rng.random(len(Pt)).astype(np.float32)); h.materials.append(pg); o = bpy.data.objects.new('steli', h); bpy.context.collection.objects.link(o)
    # legature di rovo che fermano ogni giro al precedente
    k = Nodi('rovo', color='#a8783c', rough=.5); q = Pezzi(); lung = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); d = 0
    while d < lung[-1] - .1:
        i = int(np.searchsorted(lung, d)); f = np.linspace(-1.9, 1.9, 9); L = C[i] + .036 * (np.cos(f)[:, None] * N[i] + np.sin(f)[:, None] * S[i]) + T[i] * np.linspace(-.016, .016, 9)[:, None]; a, b = tubo(L,   .0042, 6, su=T[i], piatto=.5); q.add(a + [X, Y, 0], b); d += .115 * rng.uniform(.9, 1.1)
    # cima: un anellino di paglia legato col rovo, lo stesso intreccio della corda (generatore a parte: il resto della scena non si sposta)
    g = np.random.default_rng(515); zc = .295 + H; gi = lambda u, f, e: np.stack([X + (.028 + e * np.cos(f)) * np.cos(u), Y + (.028 + e * np.cos(f)) * np.sin(u), zc + e * np.sin(f)], -1)
    for f in np.arange(7) * .9 + g.normal(0, .07, 7): a, b = tubo(gi(f + np.linspace(-.05, .05, 15), np.linspace(-.4, 5.9, 15), .0166), .0019, 6); q.add(a, b)
    q.obj('rovo', k.m); a, b = tubo(gi(th[::6], 0 * th[::6], 0.), .0125, 8); mesh('cima', a, b, bpy.data.materials['anima'])
    m = 420; u = g.uniform(0, 6.3, (m, 1)) + np.linspace(0, 1, 14) * g.uniform(.7, 2.4, (m, 1)); f = g.uniform(0, 6.3, (m, 1)) + np.linspace(0, 1, 14) * g.uniform(.3, 1.1, (m, 1)); e = .0138 * g.uniform(.88, 1.12, (m, 1)) + np.linspace(-1, 1, 14) ** 8 * g.uniform(0, .005, (m, 1))
    h = bpy.data.hair_curves.new('steli cima'); h.add_curves([14] * m); h.attributes['position'].data.foreach_set('vector', gi(u, f, e).astype(np.float32).ravel()); h.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', np.repeat(g.uniform(.0009, .0018, m), 14).astype(np.float32)); h.attributes.new('tinta', 'FLOAT', 'CURVE').data.foreach_set('value', g.random(m).astype(np.float32)); h.materials.append(pg); o = bpy.data.objects.new('steli cima', h); bpy.context.collection.objects.link(o)
    P = np.c_[X + rng.normal(0, .5, 260), Y + rng.normal(0, .5, 260)]; P = P[(np.hypot(*(P - ARNIA).T) < .75)]; D = rng.normal(0, 1, (len(P), 3)) * [1, 1, .12]; peli('pagliuzze', np.c_[P, np.full(len(P), .24)], D, .13, .003, pg, rng)
    # api al lavoro: alcune posate, altre in volo
    M = materiali_ape()
    for i, (dx, dy, z, w, f) in enumerate(((-.17, .13, None, 40, 0), (.20, .08, None, 200, 0), (.02, -.24, None, 110, 0), (.33, -.20, None, 160, 0), (-.44, -.34, .235, 60, 0), (.57, .10, .235, 185, 0), (-.05, .58, .235, -80, 0), (-.66, .46, .75, -30, 1), (.76, .50, .9, 215, 1), (.62, -.52, .5, 130, 1), (-.80, -.12, .8, 10, 1), (.10, .86, .6, -100, 1), (1.12, .1, .5, 170, 1))):
        if z is None: z = .31 + H * math.sin(math.acos(min(1, (math.hypot(dx, dy) / r0) ** (1 / .82))))
        ape(M, X + dx, Y + dy, z, math.radians(w), .0112, 70 + i, (75, 75) if f else (18, 20), rng.uniform(0, .6), .2, polline=i % 3 == 0)


# ================================================================ formicaio
def formica(rng, mat):
    """Formica nera, testa verso +x, lunghezza ≈ 1."""
    q = Pezzi(); scuro = np.array(lin('#1a0d08')); br = np.array(lin('#3a1a0c')); w = rng.normal(0, .05, 2)
    for c, r, cl in (((.34, w[0], .15), (.13, .115, .085), scuro), ((.12, 0, .17), (.13, .065, .07), br), ((-.02, 0, .15), (.085, .055, .055), br), ((-.115, 0, .15), (.035, .035, .06), br), ((-.32, w[1], .16), (.19, .125, .115), scuro)): V, F = ellissoide(c, r, 14, 18); q.add(V, F, Col=np.tile(cl, (len(V), 1)))
    for l in (1, -1):
        for x, dx in ((.17, .26), (.09, -.03), (.02, -.30)):
            g = rng.normal(0, .05); V, F = tubo(curva([(x, .04 * l, .14), (x + dx * .45, .17 * l, .24), (x + dx + g, .31 * l, .07), (x + dx * 1.45 + g, .40 * l, .0)], 12), np.linspace(.019, .009, 12), 6); q.add(V, F, Col=np.tile(br, (len(V), 1)))
        V, F = tubo(curva([(.43, .05 * l, .19), (.52, .15 * l, .25), (.66, .13 * l + rng.normal(0, .04), .17), (.76, .16 * l, .10)], 12), .010, 6); q.add(V, F, Col=np.tile(br, (len(V), 1)))
        V, F = tubo([(.45, .05 * l, .12), (.51, .035 * l, .11), (.53, .005 * l, .11)], .012, 5); q.add(V, F, Col=np.tile(br, (len(V), 1)))
    return sorgente(q.obj('formica', mat))


def alt_formicaio(p):
    d = p - FORMICAIO; r = np.hypot(*d.T); a = np.arctan2(d[:, 1], d[:, 0]); R = .72 * (1 + .10 * np.sin(2 * a + 1) + .07 * np.sin(5 * a)); q = np.clip(1 - r / R, 0, 1); return .38 * zl.smooth(0, 1, q) + .03 * fbm(d, 9, 7, 4) * np.clip(q * 4, 0, 1) - .16 * np.exp(-(r / .065) ** 2)


def modelli_formica(r):
    """Le stesse formiche del mondo 23 (testa a cuore, antenne a gomito, zampe con peli); se mancano, il modello semplice di qui sopra. Ritorna [(corpo, peli)]."""
    try:
        import w23
        from mathutils import Matrix
        ch = w23.chitin('chitina', '#4a1a0a', '#7c3412', '#a26230'); oc, _ = zl.material('occhi_formica', '#050404', rough=.15, coat=1); pe, _ = zl.material('peli_formica', '#c08a55', rough=.4); out = []; g = Matrix.Rotation(-math.pi / 2, 4, 'Z') @ Matrix.Translation((0, 0, .10))
        for i in range(7):
            a, h = w23.ant(f'formica{i}', r, [ch, oc, pe]); a.transform(g); p = np.empty(len(h.points) * 3, np.float32); h.attributes['position'].data.foreach_get('vector', p); p = p.reshape(-1, 3); h.attributes['position'].data.foreach_set('vector', np.stack([p[:, 1], -p[:, 0], p[:, 2] + .10], 1).astype(np.float32).ravel()); out.append((bpy.data.objects.new('formica', a), bpy.data.objects.new('pelo', h)))
        return out
    except Exception as e:
        print('[zl] formiche del mondo 23 non trovate:', e); k = Nodi('formica', rough=.28, coat=.3); k.bsdf(Base_Color=k.attr('Col', 'Color')); return [(formica(r, k.m), None) for _ in range(5)]


def formicaio(rng):
    k = Nodi('suolo', rough=.95); k.b.inputs['Specular IOR Level'].default_value = .25; p = k.pos(); g = k.noise(p, 14, 6, .75); fi = k.noise(p, 90, 5, .75); c = k.ramp(g, [(.25, '#38220f'), (.5, '#5a3b22'), (.75, '#80603f')]); c = k.mix(k.rng(fi, .35, .65, .45, 0), c, '#20130a'); k.bsdf(Base_Color=c, Normal=k.bump(k.add(k.noise(p, 55, 5, .75), k.mul(fi, .6)), 1.0, .025)); su = k.m
    k = Nodi('granelli', rough=.92); k.b.inputs['Specular IOR Level'].default_value = .3; o = k.obj(); p = k.pos(); rn = k.n('ObjectInfo').outputs['Random']; g = k.noise(o, 1.6, 6, .72); v = k.noise(p, 130, 4, .7); c = k.ramp(rn, [(0, '#3a2412'), (.35, '#5c3c20'), (.70, '#7d5836'), (.90, '#8f6c48'), (.965, '#a98a63'), (.98, '#85796a'), (1, '#ab9c82')]); c = k.mix(1.0, c, k.n('CombineColor', {i: k.rng(g, .3, .7, .55, 1.35) for i in range(3)}).outputs[0], 'MULTIPLY'); c = k.mix(k.rng(v, .36, .60, .5, 0), c, '#2a190c'); k.bsdf(Base_Color=c, Normal=k.bump(k.add(k.mul(g, .8), k.mul(v, .5)), 1.0, .010)); mg = k.m
    r = np.random.default_rng(54); n = 260; g = np.linspace(-.9, .9, n); P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + FORMICAIO; h = alt_formicaio(P) + .010 * fbm(P, 61, 22, 4); q = np.hypot(*(P - FORMICAIO).T); mesh('mucchio', np.c_[P, h - .02 * (q > .5) - .03 * (q > .66)], griglia(n, n, False), su)
    gr = []
    for i in range(14):                                         # zollette: facce spezzate, non palline
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1); o = bpy.context.object; me = o.data; V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3).astype(float)
        for _ in range(12): d = r.normal(size=3); d /= np.linalg.norm(d); e = V @ d - r.uniform(.50, .95); V -= np.where(e > 0, e * .86, 0)[:, None] * d
        V *= 1 + (.13 * fbm(V, 50 + i, 2.4, 3) + .055 * fbm(V, 80 + i, 8, 3))[:, None]; V *= [1, r.uniform(.65, .95), r.uniform(.6, .85)]; me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); me.materials.append(mg); gr.append(sorgente(o))
    m = 30000; a = r.uniform(0, 6.3, m); q = np.abs(r.normal(0, .38, m)) + .02; P = FORMICAIO + np.stack([q * np.cos(a), q * np.sin(a)], 1); ok = (q < .98) & (q > .062 + .012 * np.sin(3 * a)); P, q = P[ok], q[ok]; m = len(P); t = np.clip(r.lognormal(-5.05, .62, m), .0028, .036) * (1 - .35 * (q > .62)); sparpaglia('Grumi', np.c_[P, alt_formicaio(P) + t * .25], r.uniform(0, 6.3, (m, 3)), t, r.integers(0, 14, m), gr)
    # aghi, fuscelli, briciole di foglia, radichette
    k = Nodi('fuscelli', rough=.7); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#3a2412'), (.5, '#75552f'), (1, '#b09a68')])); P = FORMICAIO + r.normal(0, .3, (140, 2)); D = r.normal(0, 1, (140, 3)) * [1, 1, .15]; peli('aghi', np.c_[P, alt_formicaio(P) + .018], D, .12, .0030, k.m, r, ricci=.08, seg=7, punta=.5); P = FORMICAIO + r.normal(0, .33, (90, 2)); D = r.normal(0, 1, (90, 3)) * [1, 1, .1]; peli('radichette', np.c_[P, alt_formicaio(P) + .014], D, .16, .0012, k.m, r, tinta=r.uniform(.3, .8, 90), ricci=.45, seg=12, punta=.4)
    a = rng.uniform(0, 6.3, 62); q = .06 + .55 * rng.random(62) ** .8; P = FORMICAIO + np.stack([q * np.cos(a), q * np.sin(a)], 1); e = .02; z = alt_formicaio(P); gx = (alt_formicaio(P + [e, 0]) - z) / e; gy = (alt_formicaio(P + [0, e]) - z) / e; w = a + np.where(rng.random(62) < .5, np.pi, 0) + rng.normal(0, .7, 62); gi = gx * np.cos(w) + gy * np.sin(w); sg = -gx * np.sin(w) + gy * np.cos(w)
    tieni = np.ones(62, bool)
    for i in range(62): tieni[i] = not np.any(np.hypot(*(P[:i][tieni[:i]] - P[i]).T) < .062)               # non una sopra l'altra
    F = modelli_formica(r); n = tieni.sum(); T = np.c_[P, z + .026][tieni]; R_ = np.stack([np.arctan(np.clip(sg, -1, 1)), -np.arctan(np.clip(gi, -1, 1)), w], 1)[tieni]; t = r.uniform(.105, .135, n); ix = r.integers(0, len(F), n); sparpaglia('Formiche', T, R_, t, ix, [a for a, _ in F])
    if F[0][1]: sparpaglia('Peli formiche', T, R_, t, ix, [b for _, b in F])
    # qualcuna in cerca di cibo fra l'erba e sulla foglia grande
    print('[zl] formiche', n)


# ================================================================ margherite
def margherite(r):
    """Leucantemo: 24-34 petali scanalati con la punta dentellata, bottone di fiorellini a spirale. Raggio 1, capolino a quota 1,5."""
    k = Nodi('margherita', rough=.55); u, t, se = k.attr('u'), k.attr('t'), k.attr('tinta'); ve = k.math('SINE', k.mul(u, 58.0)); p = k.obj(); c = k.mix(k.rng(t, .0, .22, .75, 0), '#f6f4ee', '#d9dda8'); c = k.mix(k.mul(k.rng(t, .88, 1, 0, .45), k.rng(se, .72, .9)), c, '#c9b48c'); c = k.mix(k.mul(k.rng(k.noise(p, 9, 4, .7), .62, .74), .16), c, '#cfc7ae'); so = k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', k.math('ABSOLUTE', k.math('SUBTRACT', u, .5)), .18)), 0, .05, .16, 0); c = k.mix(so, c, '#c8cbb8')
    nb = k.bump(ve, .16, .005); k.bsdf(Base_Color=c, Normal=nb); k.b.inputs['Specular IOR Level'].default_value = .3; tr = k.n('BsdfTranslucent', {'Color': '#f3f0e4', 'Normal': nb}).outputs[0]; k.shader(k.n('MixShader', {0: .30, 1: k.b.outputs[0], 2: tr}).outputs[0]); mp = k.m
    k = Nodi('disco', rough=.6, sss=.25, sss_scale=.02); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#8a9422'), (.16, '#c2ae22'), (.36, '#e6b51c'), (.7, '#eeb014'), (1, '#f7cf48')])); md = k.m; k = Nodi('fondo_disco', '#8a6410', rough=.9); mf = k.m; k = Nodi('stelo', rough=.5); k.bsdf(Base_Color=k.mix(k.noise(k.pos(), 12), '#4f7430', '#7d9c4c')); ms = k.m; out = []
    for i in range(9):
        n = int(r.integers(24, 35)); az = np.arange(n) / n * 2 * np.pi + r.normal(0, .045, n); st = np.arange(n) % 2; ap = r.uniform(.02, .34); vecchio = r.random() < .35; L = r.uniform(.74, .84, n) * np.where(r.random(n) < .06, r.uniform(.6, .85, n), 1); W = r.uniform(4.6, 5.6, n) / n * 1.05; W = np.clip(W, .14, .21)
        V, F, u, t = lamina(L, W, lambda s: (.50 + .50 * np.sin(np.pi * np.clip(s, 0, .62) / 1.24)) * np.sqrt(np.clip(1 - np.clip((s - .60) / .415, 0, 1) ** 3.2, .03, 1)), ap + .09 * st + r.normal(0, .07, n), r.uniform(.15, .60, n) + (.55 if vecchio else 0) * r.random(n), r.uniform(.02, .22, n), 15, 6, .055, .045, r.normal(0, .22, n)); V = gira(V + [.19, 0, 0], az, [0, 0, 1.5]); q = Pezzi(); q.add(V.reshape(-1, 3), F, u=u, t=t, tinta=np.repeat(r.random(n), V.shape[1] * V.shape[2])); parti = [q.obj('petali', mp)]
        RD = .285; a, b = ellissoide((0, 0, 0), (.11, RD * .97, RD * .97), 20, 28); a = a[:, [1, 2, 0]]; a[:, 2] = np.sqrt(np.clip(1 - (np.hypot(a[:, 0], a[:, 1]) / (RD * .98)) ** 2, 0, 1)) * .11 * np.sign(a[:, 2] + 1e-9); a[:, 2] -= .045 * np.exp(-(np.hypot(a[:, 0], a[:, 1]) / .09) ** 2) * (a[:, 2] > 0); parti.append(mesh('fondo', a + [0, 0, 1.505], b, mf))
        nf = 420; j = np.arange(nf); x = np.sqrt((j + .5) / nf); rr = RD * x; a = j * 2.399963 + r.normal(0, .03, nf); zz = .11 * np.sqrt(1 - (.97 * x) ** 2) - .045 * np.exp(-(rr / .09) ** 2) + 1.505; ap_ = np.clip((x - .52) / .12, 0, 1); g = RD * (.030 + .010 * ap_) * r.uniform(.85, 1.15, nf); h = g * (1.5 + 1.3 * ap_) * r.uniform(.8, 1.2, nf); N = np.stack([np.cos(a) * x * .75, np.sin(a) * x * .75, np.sqrt(1 - (.75 * x) ** 2)], 1); A_ = np.cross(N, [0, 0, 1.0001]); A_ /= np.linalg.norm(A_, axis=1, keepdims=True) + 1e-9; B1 = np.cross(N, A_); th = np.arange(10) / 10 * 2 * np.pi; C = np.stack([rr * np.cos(a), rr * np.sin(a), zz], 1)
        stella = 1 + .38 * np.where(np.arange(10) % 2, -1, 1)[None] * ap_[:, None]                       # fiorellini aperti: cinque lobi; al centro boccioli chiusi
        liv = ((.72, 0, 1), (1.0, .55, 1), (.95, .95, stella), (.34, 1.02 - .0, 1), (.05, 1.0, 1)); V = []
        for k_, (q_, z_, s_) in enumerate(liv): R_ = g[:, None] * q_ * s_ * np.ones(10); zf = h[:, None] * (z_ - (.35 * ap_[:, None] if k_ > 2 else 0) + (.18 * (1 - ap_[:, None]) if k_ > 2 else 0)); V.append(C[:, None] + R_[..., None] * (np.cos(th)[None, :, None] * A_[:, None] + np.sin(th)[None, :, None] * B1[:, None]) + zf[..., None] * N[:, None])
        V = np.stack(V, 1); m = j[:, None, None] * 50 + np.arange(4)[None, :, None] * 10; i0 = np.arange(10)[None, None]; i1 = (i0 + 1) % 10; F = np.stack(np.broadcast_arrays(m + i0, m + i1, m + 10 + i1, m + 10 + i0), -1).reshape(-1, 4); ti = np.clip(.06 + .80 * zl.smooth(.0, .75, x) + r.normal(0, .10, nf), 0, 1)[:, None, None] * np.array([.7, .9, 1.1, .8, .7])[None, :, None] * np.ones((1, 1, 10)); q = Pezzi(); q.add(V.reshape(-1, 3), F, tinta=np.clip(ti, 0, 1).ravel()); parti.append(q.obj('fiorellini', md))
        V, F = tubo(curva([(r.normal(0, .35), r.normal(0, .35), 0), (r.normal(0, .08), r.normal(0, .08), .8), (0, 0, 1.46)], 10), np.r_[np.full(8, .045), .06, .16], 9); s = Pezzi(); s.add(V, F); parti.append(s.obj('stelo', ms)); out.append(unisci(parti))
    return out


# ================================================================ farfalle: ali con vene, squame e frangia disegnate su mappa
ALI = {0: dict(
    ant=(((.02, .04), (.30, .27), (.60, .50), (.79, .60), (.89, .62), (.955, .57), (.945, .49), (.895, .39), (.880, .31), (.862, .20), (.835, .11), (.79, .04)), ((.60, .005), (.40, -.04), (.18, -.05), (.02, -.03))),
    pos=(((.02, .02), (.25, .035), (.50, .02), (.68, -.03), (.775, -.13), (.79, -.24), (.765, -.35), (.735, -.44), (.66, -.52), (.56, -.60), (.47, -.68), (.40, -.665), (.30, -.62)), ((.20, -.50), (.10, -.30), (.02, -.08)))),
    1: dict(
    ant=(((.02, .04), (.32, .26), (.62, .45), (.80, .53), (.90, .53), (.935, .47), (.915, .37), (.885, .27), (.855, .17), (.82, .08), (.77, .02)), ((.60, -.02), (.40, -.05), (.18, -.05), (.02, -.03))),
    pos=(((.02, .02), (.25, .03), (.50, .01), (.66, -.05), (.75, -.15), (.77, -.27), (.745, -.39), (.68, -.50), (.58, -.59), (.46, -.645), (.34, -.63)), ((.22, -.53), (.11, -.31), (.02, -.08))))}
VENE = dict(ant=(((.02, .03), (.30, .235), (.60, .455), (.74, .545)), ((.02, .02), (.28, .17), (.48, .30), (.66, .44), (.87, .60)), ((.48, .30), (.70, .43), (.94, .505)), ((.50, .28), (.72, .37), (.91, .41)), ((.50, .24), (.72, .30), (.88, .325)), ((.47, .18), (.68, .22), (.87, .235)), ((.40, .13), (.62, .14), (.85, .155)), ((.30, .08), (.55, .07), (.81, .08)), ((.02, .0), (.30, .08), (.40, .13), (.47, .18), (.50, .24), (.50, .28), (.48, .30)), ((.02, -.005), (.35, .01), (.76, .03))),
    pos=(((.02, 0), (.3, -.05), (.55, -.07), (.76, -.11)), ((.30, -.08), (.50, -.16), (.79, -.22)), ((.33, -.13), (.50, -.24), (.765, -.345)), ((.33, -.17), (.47, -.32), (.70, -.47)), ((.30, -.21), (.42, -.39), (.60, -.57)), ((.22, -.19), (.33, -.42), (.46, -.68)), ((.02, -.02), (.16, -.26), (.33, -.635)), ((.02, -.03), (.10, -.22), (.21, -.51)), ((.02, -.01), (.2, -.04), (.30, -.08), (.33, -.13), (.33, -.17), (.30, -.21), (.22, -.19), (.02, -.03))))


def mappa_ala(tipo, ala, n=1100):
    """Colore (sRGB) e rilievo di un'ala vista da sopra: X 0..1 verso l'apice, Y −0,75..0,75 verso la testa."""
    X, Y = np.meshgrid(np.linspace(-.02, 1.0, n, dtype=np.float32), np.linspace(-.75, .70, int(n * 1.42), dtype=np.float32)); bo, inn = ALI[tipo][ala]; fuori = curva(np.array(bo[4 if ala == 'ant' else 2:], float), 240); sm = zl.smooth; ga = lambda d, w: np.exp(-(d / w) ** 2)
    vv = [(curva(np.array(v, float), 60), np.linspace(1, .55, 60)) for v in VENE[ala]]; dv, wv = dist_curve(X, Y, vv, .003, .3); dm, _ = dist_curve(X, Y, [(fuori, 1.)], .003, 1.5); wob = rumore(X, Y, .05, 3 + tipo, 3); fine = rumore(X, Y, .012, 5, 2); R = np.hypot(X, Y); c = lambda t: np.array(lin(t)[:3], np.float32)
    mac = lambda x, y, a, b, ang=0.: 1 - sm(.80, 1.18, np.hypot(((X - x) * math.cos(ang) + (Y - y) * math.sin(ang)) / a, (-(X - x) * math.sin(ang) + (Y - y) * math.cos(ang)) / b) + .13 * wob)
    def su(col, t, m): m = np.clip(m, 0, 1)[..., None]; return col * (1 - m) + c(t) * m
    if tipo == 0:
        col = c('#c8460c') * (1 + .10 * wob + .10 * fine)[..., None]; col = su(col, '#e0761e', .55 * sm(.30, .75, R + .05 * wob)); dm_ = dm + .010 * wob
        if ala == 'ant':
            for x, y, a, b, an in ((.40, .275, .055, .075, .7), (.585, .425, .045, .060, .7)): col = su(col, '#f0c264', mac(x, y, a * 1.1, b * 1.1, an))
            for x, y, a, b, an in ((.29, .200, .050, .072, .7), (.485, .345, .050, .070, .7), (.675, .485, .052, .058, .7), (.60, .235, .036, .034, 0), (.63, .115, .030, .029, 0), (.40, .035, .062, .046, .1)): col = su(col, '#17100c', mac(x, y, a, b, an))
            col = su(col, '#f6f0e2', mac(.800, .555, .036, .030, .5)); col = su(col, '#5a2a10', .85 * sm(.30, .06, R + .06 * wob)); lar = .085
        else: col = su(col, '#38200f', .95 * sm(.47, .33, np.hypot(X, Y * .92) + .05 * wob)); lar = .105
        col = su(col, '#1a110d', sm(lar + .012, lar - .012, dm_)); lun = sm(.020, .040, dv) * sm(lar * .38, lar * .50, dm) * sm(lar * .86, lar * .72, dm); col = su(col, '#5b86bd', lun * (.70 + .30 * fine + .25 * wob)); col = su(col, '#8a5a2c', .8 * ga(dm - .022, .006)); col = su(col, '#241812', .8 * ga(dm - .011, .005))
        col = su(col, '#2a130a', .85 * ga(dv, .0042 * wv) + .28 * ga(dv, .013)); fr = sm(.0065, .001, dm); col = su(col, '#d8c6a4', fr * (.35 + .65 * sm(.015, .03, dv)))
    else:
        col = c('#efeede') * (1 + .035 * wob + .03 * fine)[..., None]; col = su(col, '#e6e2b4', .35 * sm(.35, .8, R)); col = su(col, '#7f8278', .75 * sm(.26, .03, R + .07 * wob)); col = su(col, '#a7a894', .42 * ga(dv, .0050 * wv) + .16 * ga(dv, .016))
        if ala == 'ant': col = su(col, '#33312e', .93 * sm(.76, .86, X + .55 * (Y - .30) + .05 * wob) * sm(.10, .16, Y)); [col := su(col, '#2b2926', .92 * mac(x, y, a, b)) for x, y, a, b in ((.62, .285, .045, .042), (.60, .075, .040, .038))]
        else: col = su(col, '#2f2d2a', .85 * mac(.50, -.035, .040, .034))
    righe = np.sin(R * 780 + 4 * wob + 1.5 * np.sin(np.arctan2(Y, X) * 90)); col = col * (1 + .07 * righe + .06 * np.random.default_rng(4).normal(0, 1, X.shape).astype(np.float32))[..., None]          # file di squame
    h = ga(dv, .006 * wv) * .7 + .10 * righe + .10 * fine; a = np.where(col < .0031308, col * 12.92, 1.055 * np.clip(col, 0, 1) ** (1 / 2.4) - .055); return (np.clip(a, 0, 1) * 255).astype(np.uint8), (np.clip(h * .5 + .3, 0, 1) * 255).astype(np.uint8)


def immagine(a, nome, dati=False):
    """Matrice (riga 0 = y minima) → immagine di Blender impacchettata."""
    f = os.path.join(zl.OUT, f'.w5{os.getpid()}_{nome}.png'); Image.fromarray(a[::-1]).save(f, compress_level=1); im = bpy.data.images.load(f); im.name = nome; im.pack(); os.remove(f)
    if dati: im.colorspace_settings.name = 'Non-Color'
    return im


def mat_ala(tipo, ala, C={}):
    if (tipo, ala) in C: return C[tipo, ala]
    a, h = mappa_ala(tipo, ala); k = Nodi(f'ala{tipo}{ala}', rough=.62, sheen=.15); vec = k.n('CombineXYZ', {0: k.attr('u'), 1: k.attr('v')}).outputs[0]; c = k.img(immagine(a, f'ala{tipo}{ala}'), vec, 'Linear', 'EXTEND'); nb = k.bump(k.img(immagine(h, f'alarilievo{tipo}{ala}', True), vec, 'Linear', 'EXTEND'), .6, .0022); k.bsdf(Base_Color=c, Normal=nb); k.b.inputs['Specular IOR Level'].default_value = .35
    tr = k.n('BsdfTranslucent', {'Color': c, 'Normal': nb}).outputs[0]; k.shader(k.n('MixShader', {0: .26 if tipo == 0 else .36, 1: k.b.outputs[0], 2: tr}).outputs[0]); C[tipo, ala] = k.m; return k.m


def farfalla(x, y, z, yaw, S, tipo, inc=.12, seme=0):
    """Farfalla ad ali aperte; tipo 0 = vanessa dell'ortica, 1 = cavolaia. Vene, squame e frangia sono nella mappa; il corpo è peloso."""
    r = np.random.default_rng(100 + seme); ca, sa = math.cos(yaw), math.sin(yaw); X0, Y0 = B(x, y); posa = lambda p: np.stack([X0 + S * (ca * p[:, 0] - sa * p[:, 1]), Y0 + S * (sa * p[:, 0] + ca * p[:, 1]), z + S * p[:, 2]], 1)
    for ala, h in (('pos', .0), ('ant', .016)):
        q = Pezzi(); bo, inn = ALI[tipo][ala]; est = curva(np.array(bo, float), 260); c = np.vstack([est, curva(np.array(bo[-1:] + inn, float), 90)[1:], ]); nc = len(c); d = np.gradient(c, axis=0); no = np.stack([d[:, 1], -d[:, 0]], 1); no /= np.linalg.norm(no, axis=1, keepdims=True) + 1e-9
        ond = np.zeros(nc); i = np.arange(nc); fu = (i > 90) & (i < 258); ond[fu] = .0065 * np.sin(i[fu] * (.23 if ala == 'ant' else .21)); 
        for l in (1, -1):
            c_ = c + no * (ond + r.normal(0, .0008, nc) - .012 * np.exp(-((i - r.uniform(130, 240)) / 2.6) ** 2) * (r.random() < .7))[:, None]      # smerli, qualche strappo
            o = np.array([.015, .0]); f = np.linspace(0, 1, 60)[:, None, None]; V = o + f * (c_ - o)[None]; X, Y = V[..., 0], V[..., 1]; an = np.arctan2(Y, X + 1e-6); inc_ = inc * (1 + .15 * l * r.normal())
            Z = h + inc_ * X + .020 * np.sin(np.clip(X, 0, 1) * np.pi) - .030 * X ** 3 + .010 * np.sin(an * 14 + l) * X * (f[..., 0]) + .012 * np.sin(X * 7 + Y * 5 + 2 * l + seme); q.add(np.stack([Y, l * X, Z], -1).reshape(-1, 3), griglia(60, nc, False), u=((X + .02) / 1.02).ravel(), v=((Y + .75) / 1.45).ravel())
        q.obj('ala', mat_ala(tipo, ala), posa)
    k = Nodi('corpo_farfalla', rough=.55); k.bsdf(Base_Color=k.mix(k.math('PINGPONG', k.mul(k.attr('t'), 9), .5), '#0f0a08', '#3a281c' if tipo == 0 else '#4a4844')); m = k.m; q = Pezzi(); R_, D_ = [], []
    for c, r_, n in (((.06, 0, .035), (.115, .052, .050), 2200), ((-.20, 0, .022), (.21, .034, .034), 1500), ((.195, 0, .036), (.040, .038, .036), 500)):
        V, F = ellissoide(c, r_, 18, 20); V[:, 1:] = c[1:] + (V[:, 1:] - c[1:]) * (1 - .35 * np.clip((c[0] - V[:, 0:1]) / r_[0], 0, 1) ** 2); q.add(V, F, t=V[:, 0] * 2 + 1); a, b = campiona(V, F, n, r); R_.append(a); D_.append(b + [-1.0, 0, .1])
    for l in (1, -1): V, F = ellissoide((.212, .026 * l, .040), (.018, .014, .018), 10, 12); q.add(V, F, t=0.); V, F = tubo(curva([(.225, .016 * l, .05), (.40, .085 * l, .10), (.56, .175 * l, .12)], 20), np.r_[np.full(16, .0045), .006, .011, .013, .010], 6); q.add(V, F, t=np.linspace(0, 6, len(V)))
    q.obj('corpo', m, posa); a = r.uniform(-.10, .10, (1100, 2)); base = np.c_[a[:, 0] * .9 + .01, np.sign(a[:, 1]) * (.03 + np.abs(a[:, 1]) * 1.4), np.full(1100, .03) + inc * np.abs(a[:, 1])]; R_.append(base); D_.append(np.c_[r.normal(-.5, .4, 1100), np.sign(a[:, 1]) * 1.0, r.uniform(.05, .4, 1100)]); R_, D_ = np.vstack(R_), np.vstack(D_); DD = np.stack([ca * D_[:, 0] - sa * D_[:, 1], sa * D_[:, 0] + ca * D_[:, 1], D_[:, 2]], 1)
    k = Nodi('pelo_farfalla', rough=.5); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#3a2414'), (.5, '#7a4a22'), (1, '#c08a48')] if tipo == 0 else [(0, '#5a5852'), (.6, '#a8a698'), (1, '#e8e6da')])); peli('pelo', posa(R_), DD, .040 * S, .0013 * S, k.m, r, piega=(0, 0, -.1), seg=4, ricci=.2)


# ================================================================ lavanda
def spighe(r, mf):
    """Spighe di lavanda: verticilli di calici a costole, vellutati, da cui spuntano corolle a cinque lobi."""
    k = Nodi('calice', rough=.75, sheen=.5); t, q = k.attr('t'), k.attr('tinta'); p = k.obj(); c = k.mix(k.rng(t, 0, 1), k.mix(q, '#56604a', '#5a4a78'), k.mix(q, '#6a4a90', '#8f70b2')); c = k.mix(k.rng(k.noise(p, 160, 3, .7), .45, .7, 0, .45), c, '#b3a6cf'); k.bsdf(Base_Color=c, Normal=k.bump(k.noise(p, 190, 3), .5, .003)); mk = k.m
    k = Nodi('corolla', rough=.6); u, t, q = k.attr('u'), k.attr('t'), k.attr('tinta'); c = k.mix(k.rng(t, 0, .9), '#6a3f9e', k.mix(q, '#9670c6', '#c6abe4')); c = k.mix(k.rng(k.math('ABSOLUTE', k.math('SUBTRACT', u, .5)), .10, .0, 0, .35), c, '#7a4eae'); k.bsdf(Base_Color=c); tr = k.n('BsdfTranslucent', {'Color': c}).outputs[0]; k.shader(k.n('MixShader', {0: .32, 1: k.b.outputs[0], 2: tr}).outputs[0]); mc = k.m; out = []; th = np.arange(12) / 12 * 2 * np.pi; costole = 1 + .16 * np.cos(6 * th)
    for i in range(9):
        a, o, s = Pezzi(), Pezzi(), Pezzi(); g = curva([(0, 0, 0), (0, .02, .5), (.06 * r.normal(), .05 * r.normal(), 1.0)], 60); V, F = tubo(g[::3], .0095, 7); s.add(V, F, t=.55, tinta=.4); nv = int(r.integers(7, 10)); q = .60 + .41 * (np.arange(nv) / (nv - 1)) ** .92; q[0] -= r.uniform(.0, .06)
        for j, h in enumerate(q):
            c0 = g[min(int(h * 59), 59)] + [0, 0, max(0, h - 1)]; m = int(r.integers(9, 13)) if j < nv - 1 else 6; gr = (1.08 - .42 * (j / nv) ** 2) * r.uniform(.92, 1.08)
            for b in range(m):
                w = b * 2 * np.pi / m + j * .4 + r.normal(0, .12); inc = r.normal(.62, .13) + .45 * (j / nv) ** 2 + (.35 if j == nv - 1 else 0); d = np.array([math.cos(w) * math.cos(inc), math.sin(w) * math.cos(inc), math.sin(inc)]); A = np.cross(d, [0, 0, 1.]); A /= np.linalg.norm(A); B_ = np.cross(A, d); L = .055 * gr * r.uniform(.85, 1.15); st = np.linspace(0, 1, 9); ra = .0125 * gr * np.array([.45, .72, .92, 1.0, 1.0, .95, .88, .86, .55]); base = c0 + d * .008 + [0, 0, r.normal(0, .006)]
                V = base + (st[:, None] * L)[..., None] * d + (ra[:, None] * costole)[..., None] * (np.cos(th)[None, :, None] * A + np.sin(th)[None, :, None] * B_); a.add(V.reshape(-1, 3), griglia(9, 12), t=np.repeat(st, 12), tinta=r.random())
                if r.random() < .46 * (1 if j < nv - 1 else .6):
                    V, F, u, t = lamina(np.array([1, 1, .78, .85, .78]) * .021 * gr * r.uniform(.85, 1.2), np.array([1.1, 1.1, .85, .95, .85]) * .017 * gr, lambda s: np.sqrt(np.clip(1 - (2 * np.clip(s * .86 + .10, 0, 1) - 1) ** 2, .05, 1)), r.normal(.55, .15, 5), r.normal(.75, .25, 5), r.uniform(-.1, .2, 5), 7, 3); V = gira(V + [.0035, 0, 0], np.array([1.15, 1.99, 3.5, 4.71, 5.9]) + r.normal(0, .08, 5)).reshape(-1, 3); o.add(base + d * L * .97 + V[:, :1] * A + V[:, 1:2] * B_ + V[:, 2:] * d, F, u=u, t=t, tinta=r.random())
                    V, F = tubo(np.stack([base + d * L * .85, base + d * L * 1.10]), .0052 * gr, 7); o.add(V, F, u=.5, t=.1, tinta=.2)
        out.append(unisci([a.obj('calici', mk), o.obj('corolle', mc), s.obj('gambo', mf)]))
    return out


# ================================================================ fiori
def fiori(rng):
    stelo = mat_erba('steli', ('#3f6422', '#5f8a34', '#86a84a'))
    k = Nodi('ranuncolo', rough=.16, coat=.35); u, t = k.attr('u'), k.attr('t'); ve = k.math('SINE', k.mul(u, 80)); c = k.mix(k.rng(t, .05, .45), '#d99a00', '#ffd80f'); c = k.mix(k.mul(k.rng(ve, .3, 1), .20), c, '#e3a800'); c = k.mix(k.rng(t, .90, 1, 0, .4), c, '#ffee70'); nb = k.bump(k.add(ve, k.mul(k.noise(k.obj(), 4, 3), 3)), .18, .02); k.bsdf(Base_Color=c, Normal=nb); tr = k.n('BsdfTranslucent', {'Color': '#ffdc20', 'Normal': nb}).outputs[0]; k.shader(k.n('MixShader', {0: .25, 1: k.b.outputs[0], 2: tr}).outputs[0]); ran = k.m; k = Nodi('stami_ranuncolo', rough=.6); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#7f9a2a'), (.4, '#b6b52c'), (.55, '#e8b414'), (1, '#f8d24a')])); sr = k.m
    marg = margherite(np.random.default_rng(52)); rng = stato(80388127774875500884923013527071017435, 1, 2558212411)
    P = rng.uniform(-4.9, 4.9, (2600, 2)); f = fbm(P, 21, .9, 2); ok = (rng.random(2600) < np.clip((f - .05) * .55, .012, .42)) & (distanza(P) > .10) & (np.hypot(*(P - FORMICAIO).T) > .72) & (np.hypot(*(P - CESPO).T) > .5); P = P[ok]; tieni = np.ones(len(P), bool)
    for i in range(len(P)): tieni[i] = not np.any(np.hypot(*(P[:i][tieni[:i]] - P[i]).T) < .15)
    P = P[tieni]; n = len(P); print('[zl] margherite', n); sparpaglia('Margherite', np.c_[P, np.full(n, .035)], np.c_[rng.normal(0, .22, n) - .08, rng.normal(0, .22, n) - .08, rng.uniform(0, 6.3, n)], np.clip(rng.normal(.118, .018, n), .07, .16), np.random.default_rng(53).integers(0, 9, n), marg); rng = stato(269835752010036022341902929570222497671, 0, 2780637636)
    ra = []; r = np.random.default_rng(56)
    for i in range(6):                                       # ranuncoli: cinque petali larghi e lucidi a coppa, corona di stami, carpelli verdi al centro
        q, d, g = Pezzi(), Pezzi(), Pezzi(); V, F, u, t = lamina(r.uniform(.90, 1.02, 5), r.uniform(.98, 1.14, 5), lambda s: (.16 + .84 * np.sin(np.pi / 2 * np.clip(s / .72, 0, 1)) ** 1.3) * np.sqrt(np.clip(1 - np.clip((s - .66) / .35, 0, 1) ** 2.6, .02, 1)), r.uniform(.10, .30) + np.array([0, .10, .03, .13, .06]), r.uniform(-.85, -.25, 5), r.uniform(.04, .16, 5), 15, 8, .012, .03); V = gira(V, np.arange(5) * 1.2566 + r.normal(0, .07, 5), [0, 0, 2.6]); q.add(V.reshape(-1, 3), F, u=u, t=t)
        for j in range(52): a, l, h = r.uniform(0, 6.3), r.uniform(.15, .36), r.uniform(.14, .27); V, F = tubo([(.10 * math.cos(a), .10 * math.sin(a), 2.62), (l * .8 * math.cos(a), l * .8 * math.sin(a), 2.62 + h * .7), (l * math.cos(a), l * math.sin(a), 2.62 + h)], .010, 5); d.add(V, F, tinta=.6); V, F = ellissoide((0, 0, 0), (.048, .022, .020), 7, 8); d.add(rz(V, a + r.normal(0, .5), (l * math.cos(a), l * math.sin(a), 2.63 + h)), F, tinta=r.uniform(.6, 1))
        for j in range(34): e = math.sqrt((j + .5) / 34); a = j * 2.4; V, F = ellissoide((.14 * e * math.cos(a), .14 * e * math.sin(a), 2.80 - .10 * e * e), (.030, .026, .034), 7, 8); d.add(V, F, tinta=r.uniform(0, .35))
        V, F = tubo(curva([(r.normal(0, .5), r.normal(0, .5), 0), (0, 0, 1.6), (0, 0, 2.58)], 9), .05, 7); g.add(V, F, t=.6, tinta=.3); ra.append(unisci([q.obj('petali', ran), d.obj('stami', sr), g.obj('stelo', stelo)]))
    rng = stato(336497893869886585337344323592993842757, 0, 2780637636)
    P = rng.uniform(-4.6, 4.6, (900, 2)); ok = (fbm(P, 33, 1.1, 2) > .62) & (distanza(P) > .08) & (np.hypot(*(P - FORMICAIO).T) > .75) & (np.hypot(*(P - CESPO).T) > .6); P = P[ok]; n = len(P); sparpaglia('Ranuncoli', np.c_[P, np.zeros(n)], np.c_[rng.normal(0, .25, n), rng.normal(0, .25, n), rng.uniform(0, 6, n)], rng.uniform(.062, .09, n), np.random.default_rng(57).integers(0, 6, n), ra); rng = stato(241328131003400990360919232594391051167, 1, 2381293353)
    # papaveri: quattro petali larghi e stropicciati
    k = Nodi('papavero', rough=.55); t = k.attr('t'); p = k.obj(); g = k.noise(p, 3, 4); c = k.mix(k.rng(t, .04, .30), '#16060a', k.mix(g, '#c21a0c', '#e8391c')); pi = k.noise(k.scala(k.n('CombineXYZ', {0: k.attr('v'), 1: k.math('MULTIPLY', t, .25)}).outputs[0], (9, 9, 9)), 1.6, 4, .6); dd = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .5, 'Specular IOR Level': .3, 'Normal': k.bump(pi, .55, .06)}); tt = k.n('BsdfTranslucent', {'Color': k.mix(.4, c, '#ff5a28')}); k.shader(k.n('MixShader', {0: .35, 1: dd.outputs[0], 2: tt.outputs[0]}).outputs[0]); pap = k.m
    k = Nodi('capsula', color='#6a7a3c', rough=.6); cap = k.m; k = Nodi('antere', color='#17121c', rough=.8); ant = k.m; pp = []
    for i in range(6):
        q, d, e = Pezzi(), Pezzi(), Pezzi(); ch = rng.uniform(.35, .75)
        for j in range(4):
            u, v = np.meshgrid(np.linspace(0, 1, 26), np.linspace(-1, 1, 33), indexing='ij'); a = v * (1.02 if j < 2 else .92) + j % 2 * np.pi + (np.pi / 2 if j > 1 else 0) + rng.normal(0, .08); l = (1 + .05 * np.sin(v * 6 + i + j) - .10 * v ** 4) * (.98 if j < 2 else .88); cr = .055 * u ** 2 * np.sin(v * 13 + i * 2 + j) + .03 * u ** 3 * np.sin(v * 29 + j + u * 4); z = 2.1 + ch * u ** 1.7 * .62 + cr - .03 * (j > 1); r = u * l * (1 - .18 * ch * u)
            q.add(np.stack([r * np.cos(a), r * np.sin(a), z], -1).reshape(-1, 3), griglia(26, 33, False), t=u.ravel(), v=(v + 3 * j).ravel())
        V, F = ellissoide((0, 0, 2.24), (.12, .12, .15), 14, 18); d.add(V, F)
        for j in range(9): V, F = tubo([(0, 0, 2.40), (.05 * math.cos(j * .7), .05 * math.sin(j * .7), 2.41), (.11 * math.cos(j * .7), .11 * math.sin(j * .7), 2.385)], .012, 5); e.add(V, F)
        for j in range(90): a, l = rng.uniform(0, 6.3), rng.uniform(.15, .34); V, F = ellissoide((l * math.cos(a), l * math.sin(a), 2.18 + rng.uniform(.02, .14)), (.030, .016, .016), 6, 8); e.add(V, F)
        pp.append(unisci([q.obj('petali', pap), d.obj('capsula', cap), e.obj('antere', ant)]))
    P = np.array([(690, 212), (722, 236), (668, 244), (752, 206), (706, 262), (640, 214), (778, 372), (812, 398), (790, 428), (836, 372), (828, 440), (610, 268), (560, 196), (848, 418), (98, 420), (128, 452), (112, 396), (486, 872), (516, 846), (540, 884)], float) + rng.normal(0, 4, (20, 2)); P = B(P[:, 0], P[:, 1]).T if P.ndim == 1 else np.c_[(P[:, 0] - 500) / 100, (500 - P[:, 1]) / 100]; n = len(P)
    sparpaglia('Papaveri', np.c_[P, np.zeros(n)], np.c_[rng.normal(-.1, .22, n), rng.normal(-.1, .22, n), rng.uniform(0, 6, n)], rng.uniform(.17, .275, n), np.arange(n) % 6, pp)
    # lavanda: cespugli di steli a raggiera con la spiga
    fo = mat_erba('lavfoglie', ('#5c6d4a', '#8a9b6a', '#afbd92')); sp = spighe(np.random.default_rng(58), fo); rng = stato(9852483903622844558362938036151766944, 1, 2381293353)
    cu = [ciuffo(rng, 70, .20, (.18, .34), (.010, .016), (.1, 1.2), fo) for _ in range(3)]; P, Q, S, G, H = [], [], [], [], []
    for x, y, R in LAVANDE:
        n = int(230 * R / .6); a = rng.uniform(0, 6.3, n); q = np.sqrt(rng.random(n)); c = B(x, y); P.append(np.c_[c[0] + .30 * R * q * np.cos(a), c[1] + .30 * R * q * np.sin(a), np.full(n, .10)]); Q.append(np.c_[np.zeros(n), q * 1.12 + rng.normal(0, .10, n), a + rng.normal(0, .15, n)]); S.append(R * rng.uniform(.95, 1.3, n)); n = int(60 * R / .6); a = rng.uniform(0, 6.3, n); q = R * .62 * np.sqrt(rng.random(n)); G.append(np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a), .02 + .16 * (1 - (q / R) ** 2)]); H.append(np.c_[np.zeros((n, 2)), a])
    r = np.random.default_rng(60)
    for x, y, R in LAVANDE: n = int(120 * R / .6); a = r.uniform(0, 6.3, n); q = np.sqrt(r.random(n)); c = B(x, y); P.append(np.c_[c[0] + .30 * R * q * np.cos(a), c[1] + .30 * R * q * np.sin(a), np.full(n, .08)]); Q.append(np.c_[np.zeros(n), q * 1.12 + r.normal(0, .12, n), a + r.normal(0, .2, n)]); S.append(R * r.uniform(.82, 1.12, n))          # steli più bassi: il cespo è pieno
    P, Q, S, G, H = map(np.concatenate, (P, Q, S, G, H)); sparpaglia('Lavanda', P, Q, S, np.random.default_rng(59).integers(0, 9, len(P)), sp); sparpaglia('LavFoglie', G, H, rng.uniform(.8, 1.2, len(G)), rng.integers(0, 3, len(G)), cu)


# ================================================================ ombra degli alberi
def fronde(rng, sole):
    """Un albero fuori campo, in alto a sinistra: le sue foglie proiettano ombre screziate sul prato."""
    d = np.array(sole, float); d /= np.linalg.norm(d); P = rng.uniform(-5.4, 5.4, (5200, 2)); f = fbm(P, 77, 1.5, 4) + .5 * zl.smooth(-1, 5, -P[:, 0] + P[:, 1]) - .35; P = P[rng.random(len(P)) < np.clip(f * .6, 0, .34) * (np.hypot(*P.T) < 4.3) * (np.hypot(*(P - PORTALE).T) > 2.7)]; n = len(P); L = rng.uniform(13, 17, n)[:, None]
    fo, F, _ = petalo(.52, .15, .0, .1); m, _ = zl.material('fronda', '#3a6a20', .5); o = sorgente(mesh('fronda', fo, F, m)); sparpaglia('Fronde', np.c_[P, np.zeros(n)] + d * L, np.c_[rng.normal(0, .5, (n, 2)), rng.uniform(0, 6, n)], rng.uniform(.5, 1.0, n), np.zeros(n), [o]).visible_camera = False; print('[zl] fronde', n)


def build():
    s = zl.reset(5); rng = np.random.default_rng(5); s.cycles.transparent_max_bounces = 8; s.cycles.max_bounces = 5; s.cycles.transmission_bounces = 4; s.cycles.diffuse_bounces = 2; s.cycles.debug_use_spatial_splits = True; s.cycles.adaptive_threshold = .05
    s.cycles.use_fast_gi = True; s.cycles.fast_gi_method = 'REPLACE'; s.cycles.ao_bounces_render = 1; s.world.light_settings.distance = .6; s.world.light_settings.ao_factor = .7
    prato(np.random.default_rng(50)); rng = stato(307073207528737521247443351336689273920, 1, 349796248); sassi = pietre(rng, mat_pietra('sasso', ('#4e4a44', '#7f7a72', '#a39a8a', '#8f7f68'))); stagno(rng, sassi)
    rng = stato(300634735136956808265875657444251722211, 0, 1317637698); la = pietre(rng, mat_pietra('lastra', ('#6e6250', '#9a8a70', '#b8a888', '#a48a68'), .05), 8, True); P = np.array([[*B(x, y), .085] for x, y, r in PASSI]); n = len(P); sparpaglia('Passi', P, np.c_[rng.normal(0, .03, (n, 2)), rng.uniform(0, 6, n)], np.array([[r * 1.2, r * rng.uniform(.9, 1.08), 34] for *_, r in PASSI]) / 100, np.arange(n) % 8, la)
    cespo(rng); arnia(rng); formicaio(stato(69914180718518440177536294191277494741, 0, 4137625188)); fiori(rng)
    farfalla(738, 292, .23, 2.2, .24, 0); farfalla(366, 604, .24, .4, .17, 1, .5, 1); farfalla(236, 548, .98, 1.1, .20, 0, .35, 2); fronde(stato(206349748958829584232661128159709950136, 0, 3893523277), (-1, 1, 1.35))
    s.view_settings.exposure = .17; zl.sun((-1, 1, 1.35), 6.2, 1.0, (1, .94, .84)); ambiente('forest', .46, (0, 0, 40)); zl.camera(22)


def nitido(a, x, y, w):
    """Un filo di nitidezza da obiettivo: ridà ai fili d'erba il bordo che il riduttore di rumore ammorbidisce."""
    from scipy.ndimage import gaussian_filter
    l = a @ np.array([.3, .59, .11], np.float32); d = l - gaussian_filter(l, 1.1); return np.clip(a + np.clip(.55 * d, -.07, .07)[..., None], 0, 1)


if __name__ == '__main__':
    zl.main(5, build, post=nitido, spp=(14, 16, 28), details=[(660, 620, 240), (480, 470, 240), (430, 800, 240)])
