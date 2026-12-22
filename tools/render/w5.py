"""5 — Giardino visto dall'alto: prato vero (≈1 milione di fili), stagno, arnia di paglia, grande foglia, formicaio, fiori."""
import bpy, math
import numpy as np
import zl
from zl import lin
from w20 import Nodi, Pezzi, mesh, griglia, curva, tubo, ellissoide, campiona, peli, ape, materiali_ape, ambiente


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


# ================================================================ erba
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


def prato(rng):
    # terreno e feltro sotto l'erba (con il buco dello stagno)
    k = Nodi('terra', rough=.95); p = k.pos(); g = k.noise(p, 9, 6, .7); k.bsdf(Base_Color=k.ramp(g, [(.3, '#2a2413'), (.55, '#4a4524'), (.75, '#6b6236')]), Normal=k.bump(g, .8, .05))
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False); rr = np.concatenate([np.array([1.0, 1.06, 1.15, 1.35]), np.linspace(1.7, 9, 14)]); q = rr[:, None] * rstagno(th)[None]; V = np.stack([STAGNO[0] + q * np.cos(th), STAGNO[1] + q * np.sin(th), np.where(rr < 1.02, -.12, 0)[:, None] * np.ones(160)], -1).reshape(-1, 3)
    mesh('terreno', V, griglia(len(rr), 160), k.m)
    m = mat_erba(); corti = [ciuffo(rng, 64, mat=m) for _ in range(10)]; alti = [ciuffo(rng, 26, .10, (.28, .5), (.015, .024), (.1, .9), m, 8) for _ in range(5)]
    def zolla(lato): n = int(64 * (lato / .076) ** 2); return ciuffo(rng, n, lato, mat=m, quadra=True)
    grandi, medie = [zolla(.532) for _ in range(6)], [zolla(.266) for _ in range(6)]; modelli = grandi + medie + corti + alti; dati = []      # (P, rotazione, scala, modello)
    vuoto = lambda P: np.minimum(distanza(P), np.hypot(*(P - FORMICAIO).T) - .68); celle_ = lambda g: np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    P = celle_(np.arange(-5.3, 5.4, .532)); ok = vuoto(P) > .42; n = ok.sum(); dati.append((P[ok], np.c_[np.zeros((n, 2)), rng.integers(0, 4, n) * np.pi / 2], np.ones(n), rng.integers(0, 6, n)))
    P = (P[~ok][:, None] + celle_(np.array([-.133, .133]))[None]).reshape(-1, 2); ok = vuoto(P) > .21; n = ok.sum(); dati.append((P[ok], np.c_[np.zeros((n, 2)), rng.integers(0, 4, n) * np.pi / 2], np.ones(n), 6 + rng.integers(0, 6, n)))
    P = (P[~ok][:, None] + celle_(np.array([-.095, -.019, .057]) + .019)[None]).reshape(-1, 2); P = P + rng.normal(0, .022, P.shape); d = distanza(P); f = np.hypot(*(P - FORMICAIO).T); ok = (d > .02) & (f > .60 + .16 * rng.random(len(P))); P, d, f = P[ok], d[ok], f[ok]; n = len(P)
    ds = np.hypot(*(P - STAGNO).T); alto = (ds < 1.75) & (d < .10) & (rng.random(n) < .35); sc = rng.uniform(.8, 1.15, n) * np.where(alto, 1, np.clip(.5 + 2.6 * d, .5, 1)) * np.where(f < .9, .75, 1); dati.append((P, np.c_[rng.normal(0, .12, (n, 2)), rng.uniform(0, 6.3, n)], sc, np.where(alto, 22 + rng.integers(0, 5, n), 12 + rng.integers(0, 10, n))))
    P = rng.uniform(-5.2, 5.2, (420, 2)); P = P[vuoto(P) > .3]; n = len(P); dati.append((P, np.c_[np.zeros((n, 2)), rng.uniform(0, 6, n)], rng.uniform(.6, .95, n), 22 + rng.integers(0, 5, n)))
    P, ro, sc, i = (np.concatenate(x) for x in zip(*dati)); sparpaglia('Erba', np.c_[P, np.full(len(P), -.01)], ro, sc, i, modelli); print('[zl] zolle', len(P))
    # trifoglio a chiazze
    k = Nodi('trifoglio', rough=.5); t = k.attr('t'); c = k.mix(k.rng(t, .45, .62), '#3a6420', k.mix(k.rng(t, .62, .8), '#7d9c4c', '#466f24')); dd = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .5}); tt = k.n('BsdfTranslucent', {'Color': c}); k.shader(k.n('MixShader', {0: .25, 1: dd.outputs[0], 2: tt.outputs[0]}).outputs[0])
    tri = []
    for _ in range(4):
        q = Pezzi()
        for _ in range(9):
            c0 = np.array([*rng.normal(0, .09, 2), rng.uniform(.12, .2)]); a0 = rng.uniform(0, 6.3); R = rng.uniform(.032, .05); inc = rng.normal(0, .2, 2)
            for j in range(3):
                u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 9), indexing='ij'); w = .62 * np.sin(np.pi * np.clip(u, 0, .985) ** .75) ** .8; x = R * (u - .10 * (1 - np.abs(v)) * u ** 6); y = R * v * w; z = R * (.35 * np.abs(v) * w + .1 * u); a = a0 + j * 2.094
                q.add(np.stack([c0[0] + x * math.cos(a) - y * math.sin(a), c0[1] + x * math.sin(a) + y * math.cos(a), c0[2] + z + inc[0] * x + inc[1] * y], -1).reshape(-1, 3), griglia(7, 9, False), t=u.ravel())
        tri.append(sorgente(q.obj('tri', k.m)))
    P = rng.uniform(-5, 5, (9000, 2)); ok = (rng.random(9000) < np.clip((fbm(P, 8, 1.7, 3) - .55) * 1.3, 0, .75) * np.clip(4.6 - np.hypot(*P.T), .15, 1)) & (distanza(P) > .05) & (np.hypot(*(P - FORMICAIO).T) > .62); P = P[ok]; n = len(P); sparpaglia('Trifogli', np.c_[P, rng.uniform(-.02, .05, n)], np.stack([rng.normal(0, .15, n), rng.normal(0, .15, n), rng.uniform(0, 6, n)], 1), rng.uniform(.6, 1.05, n), rng.integers(0, 4, n), tri)


    # piantaggine e altre erbacce a rosetta
    k = Nodi('rosetta', rough=.5); v, t = k.attr('v'), k.attr('t'); ra = k.math('PINGPONG', k.math('MULTIPLY', v, 2.5), .5); c = k.mix(k.noise(k.pos(), 4, 3), '#3d6c26', '#6b9440'); k.bsdf(Base_Color=k.mix(k.rng(ra, .06, 0, 0, .5), c, '#a9c080'), Normal=k.bump(ra, .5, .01)); ros = []
    for _ in range(5):
        q = Pezzi(); n = rng.integers(7, 12)
        for j in range(n):
            L = rng.uniform(.15, .26); V, F, t = petalo(L, L * rng.uniform(.24, .32), rng.uniform(.25, .7), -.45, 14, 9, 1.35); V[:, 1] += .02 * np.sin(t * 9 + j); a = j * 2.4 + rng.normal(0, .2); c_, s_ = math.cos(a), math.sin(a); q.add(np.stack([c_ * V[:, 0] - s_ * V[:, 1], s_ * V[:, 0] + c_ * V[:, 1], V[:, 2] + .09 + .005 * j], 1), F, t=t, v=np.tile(np.linspace(-1, 1, 9), 14))
        ros.append(sorgente(q.obj('rosetta', k.m)))
    P = rng.uniform(-4.7, 4.7, (70, 2)); P = P[(distanza(P) > .22) & (np.hypot(*(P - FORMICAIO).T) > .95) & (np.hypot(*(P - CESPO).T) > 1.2)]; n = len(P); sparpaglia('Rosette', np.c_[P, np.zeros(n)], np.c_[rng.normal(0, .1, (n, 2)), rng.uniform(0, 6, n)], rng.uniform(.6, 1.1, n), rng.integers(0, 5, n), ros)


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
    k = Nodi(nome, rough=.88); o = k.obj(); p = k.pos(); rn = k.n('ObjectInfo').outputs['Random']; g = k.noise(p, 6, 7, .68, .4); gr = k.noise(p, 75, 5, .75); gra = k.voro(p, 95, out='Color'); cr = k.voro(k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 8.0}).outputs['Color'], (.25, .25, .25))}).outputs[0], 3.2, 'DISTANCE_TO_EDGE')
    c = k.ramp(k.math('ADD', k.math('MULTIPLY', g, .65), k.math('MULTIPLY', rn, .38)), [(.22, toni[0]), (.42, toni[1]), (.62, toni[2]), (.8, toni[3])]); c = k.mix(.12, c, gra, 'OVERLAY')      # grana cristallina
    c = k.mix(k.rng(gr, .30, .52, .75, 0), c, '#24201a'); c = k.mix(k.rng(gr, .58, .72, 0, .55), c, '#e4dece'); cm = k.rng(k.noise(p, 3.5, 2), .56, .62); c = k.mix(k.math('MULTIPLY', k.rng(cr, .009, .0, 0, .55), cm), c, '#2a241c')
    li = k.noise(p, 9, 6, .8, .8); c = k.mix(k.math('MULTIPLY', k.rng(li, .57, .62), k.rng(gr, .35, .6, .4, .9)), c, '#b4b494'); c = k.mix(k.rng(k.noise(p, 13, 5, .8, .5), .66, .70, 0, .7), c, '#c08a34')      # licheni grigi e arancio
    z = k.z(k.n('NewGeometry').outputs['Normal']); mu = k.math('ADD', k.noise(p, 5, 6, .75), k.math('MULTIPLY', z, -.12)); c = k.mix(k.rng(mu, .50 - muschio, .58 - muschio, 0, .85), c, k.mix(gr, '#2c3a12', '#6b7c2c'))      # muschio sui fianchi
    k.bsdf(Base_Color=c, Normal=k.bump(k.math('ADD', k.math('ADD', g, k.math('MULTIPLY', gr, .5)), k.math('MULTIPLY', k.rng(cr, 0, .014, -.3, 0), cm)), 1.0, .04)); return k.m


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
    k = Nodi('ninfea', rough=.32, coat=.25); u, v = k.attr('u'), k.attr('v'); ra = k.math('PINGPONG', k.math('MULTIPLY', v, 15), .5); g = k.noise(k.pos(), 5, 4); c = k.mix(g, '#24521a', '#4d7a28'); c = k.mix(k.rng(ra, .04, .0, 0, .55), c, '#9dbb62'); c = k.mix(k.rng(u, .9, 1, 0, .6), c, '#7a4a28'); c = k.mix(k.rng(k.noise(k.pos(), 23, 4, .7), .64, .7, 0, .7), c, '#a08a34')
    k.bsdf(Base_Color=c, Normal=k.bump(k.math('ADD', k.rng(ra, .08, 0), k.math('MULTIPLY', k.noise(k.pos(), 30), .5)), .4, .015)); nin = k.m
    for x, y, R, a0 in ((262, 262, .27, 2.0), (322, 250, .17, .3), (292, 322, .31, 5.2), (238, 318, .19, 3.6), (352, 332, .24, 1.0), (268, 372, .20, 4.3), (316, 372, .13, .5), (222, 280, .13, 5.5), (346, 288, .12, 2.7), (330, 392, .11, 3.3)):
        (bx, by), tp = B(x, y), .16; q = np.linspace(.0, 1, 22)[:, None]; t = np.linspace(tp, 2 * np.pi - tp, 90); bo = R * (1 + .025 * np.sin(7 * t + R * 90) + .02 * np.sin(3 * t + R * 50)); ap = np.where(np.minimum(t, 2 * np.pi - t) < .5, np.minimum(t, 2 * np.pi - t) - tp, 1); rr = q * bo * (1 - .06 * np.exp(-ap / .05)); zz = -.118 + .03 * R * np.sin(2 * t + R * 40) * q ** 2 + .06 * R * np.exp((q - 1) / .06) * (1 + .8 * np.sin(4 * t + R * 70)) - .02 * R * np.exp(-q / .1)
        mesh('ninfea', np.stack([bx + rr * np.cos(t + a0), by + rr * np.sin(t + a0), np.broadcast_to(zz, rr.shape)], -1).reshape(-1, 3), griglia(22, 90, False), nin, {'u': np.repeat(q[:, 0], 90), 'v': np.tile(t / 6.2832, 22)})
    k = Nodi('petalo_ninfea', rough=.4, sss=.3, sss_radius=(1, .5, .5), sss_scale=.03, emit='#ffe4ea', emit_strength=.14); k.bsdf(Base_Color=k.ramp(k.attr('t'), [(0, '#e07a9e'), (.45, '#f3b4c6'), (1, '#fff2f2')])); pn = k.m; st, _ = zl.material('stami', '#f0b21c', .6, sss=.3)
    for x, y, R in ((276, 288, .185), (336, 262, .13), (250, 352, .11)): fiore_ninfea(rng, *B(x, y), R, pn, st)
    # koi
    k = Nodi('koi', rough=.35, coat=.5); k.bsdf(Base_Color=k.attr('Col', 'Color'), Normal=k.bump(k.voro(k.pos(), 45), .2, .01)); [koi(rng, *B(x, y), z, w, L, t, k.m) for x, y, z, w, L, t in ((384, 262, -.28, 2.2, .44, 11), (352, 366, -.30, .5, .46, 16), (236, 352, -.32, -.9, .40, 21), (268, 214, -.30, 3.6, .40, 14), (392, 318, -.36, -1.9, .32, 20))]
    # iris e canne sulla riva sinistra
    m = mat_erba('canne', ('#2f5a22', '#4d7c30', '#7fa044')); ca = [ciuffo(rng, 22, .10, (.55, .95), (.022, .036), (.05, .5), m, 9) for _ in range(4)]; a = np.array([2.55, 2.75, 2.95, 3.12, 3.35, 3.9, 4.05, .75, .92]); r = rstagno(a) + rng.uniform(.10, .24, len(a)); n = len(a)
    sparpaglia('Canne', np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(n)], np.c_[np.zeros((n, 2)), rng.uniform(0, 6, n)], rng.uniform(.7, 1.05, n), np.arange(n) % 4, ca)


def petalo(L, W, su, conca, nu=10, nv=7, punta=1.0):
    """Petalo lungo x: larghezza a mandorla, incurvato verso l'alto. Ritorna V, F, t."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); w = W * np.sin(np.pi * np.clip(u, .03, .985) ** punta) ** .8; z = L * (su * u + conca * u ** 2) + .5 * w * v ** 2; return np.stack([u * L, v * w, z], -1).reshape(-1, 3), griglia(nu, nv, False), u.ravel()


def rz(V, a, t=(0, 0, 0)): c, s = math.cos(a), math.sin(a); return np.stack([c * V[:, 0] - s * V[:, 1] + t[0], s * V[:, 0] + c * V[:, 1] + t[1], V[:, 2] + t[2]], 1)


def fiore_ninfea(rng, x, y, R, mp, ms):
    q, s = Pezzi(), Pezzi()
    for g, (n, l, su, co) in enumerate(((9, 1.0, .12, .10), (9, .86, .45, .15), (8, .66, .95, .1), (6, .45, 1.5, .0))):
        for j in range(n): V, F, t = petalo(R * l * rng.uniform(.93, 1.05), R * .20, su, co, 12, 7, .85); q.add(rz(V, j * 2 * np.pi / n + g * .4 + rng.normal(0, .06), (x, y, -.09 + .01 * g)), F, t=t)
    for j in range(40): a, l = rng.uniform(0, 6.3), R * rng.uniform(.1, .28); V, F = tubo(curva([(x, y, -.06), (x + l * .5 * math.cos(a), y + l * .5 * math.sin(a), -.06 + R * .3), (x + l * math.cos(a), y + l * math.sin(a), -.06 + R * rng.uniform(.32, .5))], 6), R * .02, 5); s.add(V, F)
    q.obj('ninfeafiore', mp); s.obj('stami', ms)


# ================================================================ foglie grandi (tipo hosta / colocasia)
def mat_foglia(nome, base, vena, riflesso=.4):
    k = Nodi(nome); u, v = k.attr('u'), k.attr('v'); av = k.math('ABSOLUTE', v); p = k.pos()
    fase = k.math('SUBTRACT', k.math('MULTIPLY', u, 10.5), k.math('MULTIPLY', k.math('POWER', av, 1.25), 2.3)); ra = k.math('PINGPONG', fase, .5)          # nervature laterali
    lat = k.math('MULTIPLY', k.rng(ra, .045, .012), k.rng(av, 1, .75)); med = k.rng(k.math('DIVIDE', av, k.math('SUBTRACT', 1.12, u)), .035, .014); ve = k.math('MAXIMUM', k.math('MULTIPLY', lat, .55), med)
    fini = k.voro(k.n('VectorMath', {0: p, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 6.0}).outputs['Color'], (.04, .04, 0))}).outputs[0], 33, 'DISTANCE_TO_EDGE'); g = k.noise(p, 3, 5, .6)
    c = k.mix(k.rng(g, .3, .7, 0, .5), base, k.mix(.5, base, '#5f9a34')); c = k.mix(k.math('MULTIPLY', k.rng(fini, .06, .0), .30), c, vena); c = k.mix(ve, c, vena); c = k.mix(k.rng(k.noise(p, 17, 5, .7), .70, .76, 0, .6), c, '#7a6a2a'); c = k.mix(k.rng(av, .975, 1, 0, .5), c, '#8a9a40')
    h = k.math('ADD', k.math('MULTIPLY', ve, -1), k.math('ADD', k.math('MULTIPLY', k.rng(fini, 0, .12), .10), k.math('MULTIPLY', k.noise(p, 90, 3), .12))); nn = k.bump(h, .5, .018)
    d = k.n('BsdfPrincipled', {'Base Color': c, 'Roughness': riflesso, 'Specular IOR Level': .4, 'Normal': nn}); t = k.n('BsdfTranslucent', {'Color': k.mix(.5, c, '#86b52c')}); k.shader(k.n('MixShader', {0: .22, 1: d.outputs[0], 2: t.outputs[0]}).outputs[0]); return k.m


def foglia(mat, base, ang, L, W, z0, arco, seme, picc=None, cuore=.12, nu=150, nv=91):
    """base = attacco del picciolo; ang = direzione della punta; arco = quanto si alza prima di ricadere."""
    r = np.random.default_rng(seme); u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); av = np.abs(v)
    w = W / 2 * np.sin(np.pi * np.clip(u, .004, .999) ** .62) ** .72 * (1 - .25 * u ** 3); w = np.where(u < .12, np.maximum(w, W * .5 * (u / .12) ** .5 * .75), w); x = L * (u - cuore * av ** 1.6 * (1 - u) ** 5) + .05 * L * av * u * (1 - u)
    y = v * w * (1 + .02 * np.sin(u * 23 + v * 2 + seme)) + .05 * L * np.sin(u * 2.4 + seme) * u; fase = u * 10.5 - av ** 1.25 * 2.3
    z = z0 + arco * L * np.sin(np.pi * np.clip(u * .82 + .1, 0, 1)) + .16 * w * av ** 1.4 - .10 * w * np.exp(-(av / .05)) + .012 * L * np.abs(np.sin(np.pi * fase)) ** .7 * (1 - av ** 4) * np.sin(np.pi * u) + .035 * L * np.sin(u * 14 + (v > 0) * 2 + seme) * av ** 4 + .02 * L * r.normal() * v
    ca, sa = math.cos(ang), math.sin(ang); V = np.stack([base[0] + ca * x - sa * y, base[1] + sa * x + ca * y, z], -1); mesh('foglia', V.reshape(-1, 3), griglia(nu, nv, False), mat, {'u': u.ravel(), 'v': v.ravel()})
    mid = V[:, nv // 2] - np.array([0, 0, .012]); q = Pezzi(); n = np.linspace(.030, .006, nu) * L / 2.4; a, b = tubo(mid[::3], n[::3], 8); q.add(a, b)
    if picc is not None: a, b = tubo(curva([(picc[0], picc[1], .02), (picc[0] * .5 + base[0] * .5, picc[1] * .5 + base[1] * .5, z0 * .75), tuple(mid[1])], 20), np.linspace(.045, .032, 20) * L / 2.4, 10); q.add(a, b)
    q.obj('nervo', GAMBO)


def cespo(rng):
    global GAMBO
    k = Nodi('gambo', rough=.45); k.bsdf(Base_Color=k.mix(k.noise(k.pos(), 9), '#6f9a4a', '#a2b872')); GAMBO = k.m; m2, m3 = mat_foglia('foglia2', '#265a1c', '#6d944c'), mat_foglia('foglia3', '#3a6c22', '#93ad5e')
    C = CESPO
    for i, (a, L, W, z, d) in enumerate(((-75, 1.35, .95, .22, .14), (-22, 1.25, .92, .26, .12), (28, 1.5, 1.05, .30, .14), (78, 1.42, .98, .24, .12), (-125, 1.45, 1.02, .28, .12), (176, 1.3, .95, .2, .1), (-50, .95, .68, .42, .1), (3, .98, .7, .46, .1), (52, .9, .62, .5, .08), (-100, .9, .64, .44, .1), (205, 1.05, .74, .36, .1))):
        t = math.radians(a + rng.normal(0, 5)); foglia(m2 if i % 3 else m3, C + d * np.array([math.cos(t), math.sin(t)]), t, L, W, z, .10 + .03 * rng.random(), i + 3, C)
    m1 = mat_foglia('foglia1', '#28591a', '#6f9c4a', .40); ang = math.radians(137); dr = np.array([math.cos(ang), math.sin(ang)]); no = np.array([-dr[1], dr[0]])      # la foglia della coccinella: il portale cade fra nervatura e margine
    ce = PORTALE + no * .50 * (1 if no[0] < 0 else -1); foglia(m1, ce - dr * 1.45, ang, 3.0, 2.12, .55, .05, 2, C, nu=260, nv=161)


# ================================================================ arnia di paglia (bugno) su una fetta di tronco
def arnia(rng):
    X, Y = ARNIA; k = Nodi('legno', rough=.7); p = k.pos(); q = k.n('VectorMath', {0: p, 1: (X + .03, Y - .02, 0)}, operation='SUBTRACT').outputs[0]; q = k.n('VectorMath', {0: q, 1: k.scala(k.n('TexNoise', {'Vector': p, 'Scale': 3.0}).outputs['Color'], (.06, .06, 0))}).outputs[0]
    ra = k.n('VectorMath', {0: k.scala(q, (1, 1, 0))}, operation='LENGTH').outputs['Value']; an = k.math('FRACT', k.math('MULTIPLY_ADD', ra, 30, k.math('MULTIPLY', k.noise(k.scala(k.n('CombineXYZ', {0: ra}).outputs[0], (1, 1, 1)), 7, 3), 6))); cre = k.rng(k.noise(k.scala(k.n('VectorMath', {0: q}, operation='NORMALIZE').outputs[0], (1, 1, 0)), 9, 3), .64, .70); g = k.noise(p, 30, 5, .7); c = k.mix(k.math('POWER', an, 2.2), '#c09a66', '#93693c'); c = k.mix(k.rng(ra, .655, .69), c, '#3a2818'); c = k.mix(k.rng(g, .5, .8, 0, .5), c, '#5a4028'); c = k.mix(k.math('MULTIPLY', cre, .7), c, '#3a2614'); k.bsdf(Base_Color=c, Normal=k.bump(k.math('ADD', k.math('SUBTRACT', k.math('MULTIPLY', an, -.02), k.math('MULTIPLY', cre, .8)), g), .6, .02))
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False); b = 1 + .02 * np.sin(5 * th) + .015 * np.sin(11 * th + 1) + .01 * np.sin(23 * th); rr = np.array([1.0, 1.03, 1.02, .985, .95, .8, .6, .3, .02]) * .72; z = np.array([-.02, .12, .19, .22, .225, .225, .225, .225, .225]); V = np.stack([X + rr[:, None] * b * np.cos(th), Y + rr[:, None] * b * np.sin(th), z[:, None] * np.ones(180)], -1).reshape(-1, 3); mesh('tronco', V, griglia(9, 180), k.m)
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
    q.obj('rovo', k.m); a, b = tubo(np.stack([.028 * np.cos(th[::6]) + X, .028 * np.sin(th[::6]) + Y, .295 + H + 0 * th[::6]], 1), .016, 8); mesh('cima', a, b, k.m)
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


def formicaio(rng):
    k = Nodi('suolo', rough=1); p = k.pos(); g = k.noise(p, 14, 6, .75); rn = k.n('ObjectInfo').outputs['Random']; c = k.ramp(k.math('ADD', k.math('MULTIPLY', g, .55), k.math('MULTIPLY', rn, .5)), [(.2, '#442b19'), (.5, '#6b4a30'), (.75, '#8c6846'), (.95, '#b09070')]); k.bsdf(Base_Color=c, Normal=k.bump(k.noise(p, 55, 5, .75), .9, .02)); su = k.m
    n = 190; g = np.linspace(-.9, .9, n); P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + FORMICAIO; h = alt_formicaio(P); r = np.hypot(*(P - FORMICAIO).T); mesh('mucchio', np.c_[P, h - .02 * (r > .5) - .03 * (r > .66)], griglia(n, n, False), su)
    gr = []
    for i in range(7): V, F = ellissoide((0, 0, 0), (1, .85, .75), 14, 18); V = V * (1 + .22 * fbm(V, 50 + i, 2.0, 3)[:, None]); gr.append(sorgente(mesh('grumo', V, F, su)))
    m = 17000; a = rng.uniform(0, 6.3, m); r = np.abs(rng.normal(0, .40, m)) + .03; P = FORMICAIO + np.stack([r * np.cos(a), r * np.sin(a)], 1); ok = r < .95; P, r = P[ok], r[ok]; m = len(P); s = np.clip(rng.lognormal(-4.55, .42, m), .005, .034) * (1 - .35 * (r > .62)); sparpaglia('Grumi', np.c_[P, alt_formicaio(P) + s * .3], rng.uniform(0, 6.3, (m, 3)), s, rng.integers(0, 7, m), gr)
    # aghi e fuscelli
    k = Nodi('fuscelli', rough=.7); k.bsdf(Base_Color=k.ramp(k.attr('tinta'), [(0, '#4a3018'), (.6, '#8a6a3c'), (1, '#b8a06a')])); P = FORMICAIO + rng.normal(0, .3, (150, 2)); D = rng.normal(0, 1, (150, 3)) * [1, 1, .15]; peli('aghi', np.c_[P, alt_formicaio(P) + .022], D, .13, .0042, k.m, rng, ricci=.05, punta=.7)
    k = Nodi('formica', rough=.28, coat=.3); k.bsdf(Base_Color=k.attr('Col', 'Color')); ff = [formica(rng, k.m) for _ in range(5)]; P = [], []
    a = rng.uniform(0, 6.3, 62); r = .06 + .55 * rng.random(62) ** .8; P = FORMICAIO + np.stack([r * np.cos(a), r * np.sin(a)], 1); e = .02; z = alt_formicaio(P); gx = (alt_formicaio(P + [e, 0]) - z) / e; gy = (alt_formicaio(P + [0, e]) - z) / e; w = a + np.where(rng.random(62) < .5, np.pi, 0) + rng.normal(0, .7, 62); gr = gx * np.cos(w) + gy * np.sin(w); sg = -gx * np.sin(w) + gy * np.cos(w)
    sparpaglia('Formiche', np.c_[P, z + .022], np.stack([np.arctan(np.clip(sg, -1, 1)), -np.arctan(np.clip(gr, -1, 1)), w], 1), rng.uniform(.115, .145, 62), rng.integers(0, 5, 62), ff)


# ================================================================ fiori
def fiori(rng):
    k = Nodi('margherita', rough=.6, emit='#fff6e8', emit_strength=.10); t = k.attr('t'); k.bsdf(Base_Color=k.mix(k.rng(t, .75, 1, 0, .22), k.mix(k.rng(t, 0, .3), '#e8e8bc', '#ffffff'), '#eab4c4')); mm = k.m
    k = Nodi('disco', rough=.8, sss=.2, sss_scale=.01); v = k.voro(k.obj(), 95); k.bsdf(Base_Color=k.mix(k.rng(v, 0, .6), '#f4bd1a', '#b36a08'), Normal=k.bump(v, -.8, .01)); gi = k.m; stelo = mat_erba('steli', ('#3f6422', '#5f8a34', '#86a84a'))
    k = Nodi('ranuncolo', rough=.18, coat=.4); k.bsdf(Base_Color=k.mix(k.attr('t'), '#f0b000', '#ffe020')); ran = k.m
    def assembla(parti):                                     # unisce più pezzi (con materiali diversi) in un solo oggetto
        bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in parti]; bpy.context.view_layer.objects.active = parti[0]; bpy.ops.object.join(); return sorgente(parti[0])
    marg = []
    for i in range(5):                                       # margherite: 24-32 petali su due giri, R = 1
        q, d, s = Pezzi(), Pezzi(), Pezzi(); n = rng.integers(22, 30); ap = rng.uniform(.05, .28)
        for j in range(n): V, F, t = petalo(rng.uniform(.70, .80), .085, ap + .1 * (j % 2) + rng.normal(0, .06), rng.uniform(-.25, .0), 9, 5, .6); a = j * 2 * np.pi / n + rng.normal(0, .05); q.add(rz(V + [.23, 0, 0], a, (0, 0, 1.5)), F, t=t)
        V, F = ellissoide((0, 0, 1.5), (.27, .27, .16), 24, 24, [[0, 0, -1], [0, 1, 0], [1, 0, 0]]); V[:, 2] = 1.5 + (V[:, 2] - 1.5) * .6; d.add(V, F); V, F = tubo(curva([(rng.normal(0, .3), rng.normal(0, .3), 0), (0, 0, .8), (0, 0, 1.45)], 8), .05, 6); s.add(V, F, t=.6, tinta=.3); marg.append(assembla([q.obj('petali', mm), d.obj('disco', gi), s.obj('stelo', stelo)]))
    P = rng.uniform(-4.9, 4.9, (2600, 2)); f = fbm(P, 21, .9, 2); ok = (rng.random(2600) < np.clip((f - .05) * .55, .012, .42)) & (distanza(P) > .10) & (np.hypot(*(P - FORMICAIO).T) > .72) & (np.hypot(*(P - CESPO).T) > .5); P = P[ok]; tieni = np.ones(len(P), bool)
    for i in range(len(P)): tieni[i] = not np.any(np.hypot(*(P[:i][tieni[:i]] - P[i]).T) < .15)
    P = P[tieni]; n = len(P); print('[zl] margherite', n); sparpaglia('Margherite', np.c_[P, np.full(n, .035)], np.c_[rng.normal(0, .22, n) - .08, rng.normal(0, .22, n) - .08, rng.uniform(0, 6.3, n)], np.clip(rng.normal(.118, .018, n), .07, .16), rng.integers(0, 5, n), marg)
    ra = []
    for i in range(3):
        q, d = Pezzi(), Pezzi()
        for j in range(5): V, F, t = petalo(.95, .52, .20, .25, 10, 9, 1.35); q.add(rz(V, j * 1.2566 + rng.normal(0, .06), (0, 0, 2.6)), F, t=t)
        for j in range(26): a, l = rng.uniform(0, 6.3), rng.uniform(.05, .32); V, F = ellissoide((l * math.cos(a), l * math.sin(a), 2.72 + rng.uniform(0, .12)), (.045, .045, .045), 6, 8); d.add(V, F)
        ra.append(assembla([q.obj('petali', ran), d.obj('stami', gi)]))
    P = rng.uniform(-4.6, 4.6, (900, 2)); ok = (fbm(P, 33, 1.1, 2) > .62) & (distanza(P) > .08) & (np.hypot(*(P - FORMICAIO).T) > .75) & (np.hypot(*(P - CESPO).T) > .6); P = P[ok]; n = len(P); sparpaglia('Ranuncoli', np.c_[P, np.zeros(n)], np.c_[rng.normal(0, .25, n), rng.normal(0, .25, n), rng.uniform(0, 6, n)], rng.uniform(.062, .09, n), rng.integers(0, 3, n), ra)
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
        pp.append(assembla([q.obj('petali', pap), d.obj('capsula', cap), e.obj('antere', ant)]))
    P = np.array([(690, 212), (722, 236), (668, 244), (752, 206), (706, 262), (640, 214), (778, 372), (812, 398), (790, 428), (836, 372), (828, 440), (610, 268), (560, 196), (848, 418), (98, 420), (128, 452), (112, 396), (486, 872), (516, 846), (540, 884)], float) + rng.normal(0, 4, (20, 2)); P = B(P[:, 0], P[:, 1]).T if P.ndim == 1 else np.c_[(P[:, 0] - 500) / 100, (500 - P[:, 1]) / 100]; n = len(P)
    sparpaglia('Papaveri', np.c_[P, np.zeros(n)], np.c_[rng.normal(-.1, .22, n), rng.normal(-.1, .22, n), rng.uniform(0, 6, n)], rng.uniform(.17, .275, n), np.arange(n) % 6, pp)
    # lavanda: cespugli di steli a raggiera con la spiga
    k = Nodi('lavanda', rough=.7, sss=.1, sss_scale=.01); k.bsdf(Base_Color=k.ramp(k.attr('t'), [(0, '#5a3f7c'), (.5, '#8d6fae'), (1, '#c8b2da')])); lv = k.m; fo = mat_erba('lavfoglie', ('#4a5a3c', '#75875c', '#9aaa80')); sp = []
    for i in range(6):
        q, s = Pezzi(), Pezzi(); pg = curva([(0, 0, 0), (.0, .02, .5), (.06 * rng.normal(), .05 * rng.normal(), 1.0)], 24); V, F = tubo(pg, .012, 5); s.add(V, F, t=.55, tinta=.4)
        for j in range(88): h = rng.uniform(.62, 1.02); c0 = pg[min(int(h * 23), 23)] + [0, 0, max(0, h - 1)]; a = rng.uniform(0, 6.3); r = .046 * (1.15 - (h - .62) * 1.5) + .008; V, F = ellissoide((r, 0, 0), (.034, .014, .014), 6, 7); V[:, 2] += V[:, 0] * .8; q.add(rz(V, a, c0), F, t=rng.random())
        sp.append(assembla([q.obj('spiga', lv), s.obj('stelo', fo)]))
    cu = [ciuffo(rng, 70, .20, (.18, .34), (.010, .016), (.1, 1.2), fo) for _ in range(3)]; P, Q, S, G, H = [], [], [], [], []
    for x, y, R in LAVANDE:
        n = int(230 * R / .6); a = rng.uniform(0, 6.3, n); q = np.sqrt(rng.random(n)); c = B(x, y); P.append(np.c_[c[0] + .30 * R * q * np.cos(a), c[1] + .30 * R * q * np.sin(a), np.full(n, .10)]); Q.append(np.c_[np.zeros(n), q * 1.12 + rng.normal(0, .10, n), a + rng.normal(0, .15, n)]); S.append(R * rng.uniform(.95, 1.3, n)); n = int(60 * R / .6); a = rng.uniform(0, 6.3, n); q = R * .62 * np.sqrt(rng.random(n)); G.append(np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a), .02 + .16 * (1 - (q / R) ** 2)]); H.append(np.c_[np.zeros((n, 2)), a])
    P, Q, S, G, H = map(np.concatenate, (P, Q, S, G, H)); sparpaglia('Lavanda', P, Q, S, rng.integers(0, 6, len(P)), sp); sparpaglia('LavFoglie', G, H, rng.uniform(.8, 1.2, len(G)), rng.integers(0, 3, len(G)), cu)


# ================================================================ farfalle e ombra degli alberi
def farfalla(x, y, z, yaw, S, tipo, inc=.12):
    """Farfalla ad ali aperte; tipo 0 = vanessa arancio, 1 = cavolaia bianca."""
    ant = [(.0, .03), (.30, .30), (.72, .60), (.92, .66), (.98, .56), (.90, .34), (.80, .16), (.55, .02), (.25, -.05), (0, -.02)]; pos = [(0, .03), (.35, .06), (.66, .02), (.78, -.16), (.72, -.40), (.56, -.60), (.40, -.66), (.24, -.60), (.10, -.35), (0, -.06)]
    q = Pezzi(); ar, ne, gi, bl, bi = (np.array(lin(c)) for c in ('#c24606', '#120a06', '#e8b040', '#5c86c8', '#f4f2e6'))
    for l in (1, -1):
        for k, (c, h) in enumerate(((pos, 0), (ant, .012))):
            c = curva(c, 110); o = np.array([.02, .0]); r = np.linspace(0, 1, 30)[:, None, None]; V = o + r * (c - o)[None]; a = np.linspace(0, 1, 110)[None] * np.ones((30, 1)); r = r[..., 0] * np.ones((1, 110)); X, Y = V[..., 0], V[..., 1]
            ven = .02 * np.abs(np.sin(a * 24)) ** .5 * r; z0 = h + inc * X + ven * .6 + .03 * np.sin(X * 5 + k); m = lambda e0, e1, v: zl.smooth(e0, e1, v)[..., None]; sp = lambda u, v, R: 1 - m(R * .8, R * 1.25, np.hypot(X - u, Y - v))
            if tipo == 0:
                col = ar * (1 - .2 * r[..., None]) + gi * .10 * m(.45, .8, r); bor = m(.76, .81, r) * (np.clip((a - .30) * 8, 0, 1) * np.clip((.85 - a) * 8, 0, 1))[..., None]; col = col * (1 - bor) + ne * bor
                pu = bor * (1 - m(.10, .22, np.abs(np.sin(a * 40)))) * m(.84, .87, r) * (1 - m(.93, .95, r)); col = col * (1 - pu) + bl * pu
                for u, v, R in (((.36, .30, .055), (.52, .42, .06), (.70, .50, .055), (.50, .16, .04), (.62, .20, .035)) if k else ((.22, -.12, .13),)): p = sp(u, v, R); col = col * (1 - p) + ne * p
                if k: p = sp(.80, .55, .04); col = col * (1 - p) + bi * p
            else:
                col = bi * (1 - .10 * (np.abs(np.sin(a * 24)) < .12))[..., None]
                if k: p = np.clip(m(.80, .95, X) + sp(.60, .30, .05) + sp(.58, .14, .04), 0, 1); col = col * (1 - p) + ne * 1.8 * p
            q.add(np.stack([Y, l * X + 0 * Y, z0], -1).reshape(-1, 3), griglia(30, 110, False), Col=np.clip(col, 0, 1).reshape(-1, 4))
    for c, r in (((.05, 0, .03), (.13, .045, .045)), ((-.22, 0, .015), (.24, .032, .032)), ((.20, 0, .03), (.045, .04, .04))): V, F = ellissoide(c, r, 14, 16); q.add(V, F, Col=np.tile(ne * 1.5, (len(V), 1)))
    for l in (1, -1): V, F = tubo(curva([(.23, .02 * l, .04), (.42, .10 * l, .09), (.60, .20 * l, .11)], 14), np.append(np.full(12, .006), [.014, .016]), 5); q.add(V, F, Col=np.tile(ne, (len(V), 1)))
    k = Nodi('farfalla', rough=.7); k.bsdf(Base_Color=k.attr('Col', 'Color')); ca, sa = math.cos(yaw), math.sin(yaw); (X, Y) = B(x, y); q.obj('farfalla', k.m, lambda p: np.stack([X + S * (ca * p[:, 0] - sa * p[:, 1]), Y + S * (sa * p[:, 0] + ca * p[:, 1]), z + S * p[:, 2]], 1))


def fronde(rng, sole):
    """Un albero fuori campo, in alto a sinistra: le sue foglie proiettano ombre screziate sul prato."""
    d = np.array(sole, float); d /= np.linalg.norm(d); P = rng.uniform(-5.4, 5.4, (5200, 2)); f = fbm(P, 77, 1.5, 4) + .5 * zl.smooth(-1, 5, -P[:, 0] + P[:, 1]) - .35; P = P[rng.random(len(P)) < np.clip(f * .6, 0, .34) * (np.hypot(*P.T) < 4.3) * (np.hypot(*(P - PORTALE).T) > 2.7)]; n = len(P); L = rng.uniform(13, 17, n)[:, None]
    fo, F, _ = petalo(.52, .15, .0, .1); m, _ = zl.material('fronda', '#3a6a20', .5); o = sorgente(mesh('fronda', fo, F, m)); sparpaglia('Fronde', np.c_[P, np.zeros(n)] + d * L, np.c_[rng.normal(0, .5, (n, 2)), rng.uniform(0, 6, n)], rng.uniform(.5, 1.0, n), np.zeros(n), [o]).visible_camera = False; print('[zl] fronde', n)


def build():
    s = zl.reset(5); rng = np.random.default_rng(5); s.cycles.transparent_max_bounces = 8; s.cycles.max_bounces = 5; s.cycles.transmission_bounces = 4; s.cycles.diffuse_bounces = 2; s.cycles.debug_use_spatial_splits = True; s.cycles.adaptive_threshold = .05
    s.cycles.use_fast_gi = True; s.cycles.fast_gi_method = 'REPLACE'; s.cycles.ao_bounces_render = 1; s.world.light_settings.distance = .6; s.world.light_settings.ao_factor = .7
    prato(rng); sassi = pietre(rng, mat_pietra('sasso', ('#4e4a44', '#7f7a72', '#a39a8a', '#8f7f68'))); stagno(rng, sassi)
    la = pietre(rng, mat_pietra('lastra', ('#6e6250', '#9a8a70', '#b8a888', '#a48a68'), .05), 8, True); P = np.array([[*B(x, y), .085] for x, y, r in PASSI]); n = len(P); sparpaglia('Passi', P, np.c_[rng.normal(0, .03, (n, 2)), rng.uniform(0, 6, n)], np.array([[r * 1.2, r * rng.uniform(.9, 1.08), 34] for *_, r in PASSI]) / 100, np.arange(n) % 8, la)
    cespo(rng); arnia(rng); formicaio(rng); fiori(rng)
    farfalla(738, 292, .23, 2.2, .24, 0); farfalla(366, 604, .24, .4, .17, 1, .5); farfalla(236, 548, .98, 1.1, .20, 0, .35); fronde(rng, (-1, 1, 1.35))
    s.view_settings.exposure = .10; zl.sun((-1, 1, 1.35), 6.2, 1.0, (1, .94, .84)); ambiente('forest', .37, (0, 0, 40)); zl.camera(22)


if __name__ == '__main__':
    zl.main(5, build, spp=(14, 16, 36), details=[(660, 620, 240), (480, 470, 240), (430, 800, 240)])
