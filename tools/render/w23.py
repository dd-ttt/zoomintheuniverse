"""23 — Formicaio: sezione di un nido di formiche tagliafoglie, camere e gallerie scavate in terra vera, radici, sassi, regina, larve."""
import bpy, math, os
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
import zl
from zl import P, lin
from w6 import E, Geo, mesh, grid_faces, spline, hairs, noise, hdri, node, mixc, save_maps, map_nodes, map_size

# camere: (x, y, rx, ry, profondità, rotazione°) — gallerie: ([(x, y)…], raggi, profondità); in unità di scena
ROOMS = [(520, 480, 146, 118, .95, -4), (283, 300, 112, 72, 1.05, 8), (296, 668, 122, 66, 1.05, -6), (738, 628, 108, 80, 1.0, 5), (716, 322, 80, 55, .95, -8), (545, 800, 78, 44, .95, 4)]
TUNNELS = [([(400, 408), (365, 372), (345, 335)], 25, .62), ([(618, 412), (655, 385), (690, 345)], 23, .60), ([(700, 290), (706, 235), (688, 180), (700, 128)], 23, .60), ([(440, 560), (398, 600), (360, 640)], 25, .62),
           ([(628, 535), (665, 570), (700, 600)], 25, .62), ([(370, 700), (430, 742), (500, 790)], 22, .58), ([(610, 806), (668, 822), (716, 800), (760, 812)], 20, .56), ([(215, 270), (180, 225), (190, 172)], 20, .56),
           ([(205, 690), (160, 716), (138, 765)], 20, .56), ([(828, 650), (872, 668), (886, 712)], 19, .56)]

HOLES = [(392, 492, 17), (640, 455, 13), (598, 655, 15), (425, 205, 13), (822, 392, 16), (182, 560, 14), (455, 855, 13), (742, 748, 14), (606, 300, 11)]


def terrain(n, win):
    """Superficie della terra: taglio irregolare, grumi, camere e gallerie con pareti ruvide. Ritorna altezza e colore."""
    x0, x1, y0, y1 = win; X, Y = np.meshgrid(np.linspace(x0, x1, n, dtype=np.float32), np.linspace(y0, y1, n, dtype=np.float32)); noi = lambda *a: noise(n, *a, win=win); w1, w2 = noi(16, 1, 4), noi(16, 2, 4); Xw, Yw = X + .11 * w1, Y + .11 * w2
    ins = np.full((n, n), -9.0, np.float32); dep = np.zeros((n, n), np.float32); wt = np.zeros((n, n), np.float32)                     # ins = distanza dal bordo (positiva dentro)
    def put(d, D):
        nonlocal ins, dep, wt; d = d.astype(np.float32)
        k = np.exp(np.clip(d, -1, .6) * 9); dep += D * k; wt += k; ins = np.maximum(ins, d)
    for x, y, rx, ry, D, a in ROOMS:
        cx, cy = P(x, y)[:2]; c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); u, v = (Xw - cx) * c - (Yw - cy) * s, (Xw - cx) * s + (Yw - cy) * c
        v = v + .10 * (u / rx * 100) ** 2 * (v < 0)                                              # pavimento più piatto della volta
        r = (np.abs(u / rx * 100) ** 2.3 + np.abs(v / ry * 100) ** 2.3) ** (1 / 2.3); put((1 - r) * min(rx, ry) / 100, D)
    for pts, rad, D in TUNNELS:
        q, _ = spline(np.array([P(x, y) for x, y in pts]), np.ones(len(pts)), 40); d, i = cKDTree(q[:, :2]).query(np.stack([Xw.ravel(), Yw.ravel()], 1), workers=-1)
        put(rad / 100 * (1 + .12 * np.sin(i.reshape(n, n) * .13 + rad)) - d.reshape(n, n), D)
    for x, y, rad in HOLES:                                                                    # gallerie che spariscono nel buio
        cx, cy = P(x, y)[:2]; put(rad / 100 - np.hypot((Xw - cx) * 1.1, Yw - cy), 1.5)
    dep /= wt + 1e-9; wall = zl.smooth(-.03, .20, ins); cav = dep * np.where(ins > 0, np.sqrt(np.clip(1 - (1 - np.clip(ins / .30, 0, 1)) ** 2, 0, 1)), 0)
    def lumps(step, seed, jit=.45):                                                              # grumi: calotte sferiche attorno a semi casuali
        rng = np.random.default_rng(seed); a = np.arange(-E - .5, E + .5, step); gx, gy = np.meshgrid(a, a); q = np.stack([gx, gy], -1).reshape(-1, 2) + rng.uniform(-jit, jit, (gx.size, 2)) * step
        d, i = cKDTree(q).query(np.stack([Xw.ravel(), Yw.ravel()], 1), workers=-1); R = rng.uniform(.45, .8, len(q))[i] * step; A = rng.uniform(.1, 1, len(q))[i]
        return (np.sqrt(np.clip(1 - (d / R) ** 2, 0, 1)) * R * A).reshape(n, n).astype(np.float32), rng.uniform(-1, 1, len(q))[i].reshape(n, n).astype(np.float32)
    l1, c1 = lumps(.30, 3); l2, c2 = lumps(.13, 4); l3, c3 = lumps(.060, 5); l4, c4 = lumps(.030, 6); m = np.clip(.55 + .8 * noi(7, 7, 3), 0, 1)
    rough = (1 - .20 * wall) * (.20 * noi(5, 8, 6) + .55 * l1 * m + .75 * l2 * np.clip(1.2 - m, .3, 1) + .8 * l3 + .7 * l4 + .02 * noi(200, 9, 2))
    rim = np.exp(-((ins + .02) / .07) ** 2); H = rough * (1 - .35 * wall) - cav + .05 * rim * noi(40, 10, 2)
    # --- colore: strati, umidità, grumi chiari e scuri
    c = lambda s: np.array(lin(s)[:3], np.float32); k = np.clip(.5 + .55 * noi(4, 21, 5), 0, 1)[..., None]; col = c('#46301f') * (1 - k) + c('#684b35') * k
    st = noi(3, 22, 2); band = .5 + .5 * np.sin((Y + .25 * st) * 4.2 + 2 * st); t = (.45 * zl.smooth(.55, 1, band))[..., None]; col = col * (1 - t) + c('#80634a') * t
    t = (.55 * zl.smooth(1.0, 4.5, Y))[..., None]; col = col * (1 - t) + c('#362518') * t
    col *= (1 + .20 * c1 + .20 * c2 + .25 * c3 + .25 * c4)[..., None]; col = np.where((c4 > .93)[..., None], col * .4 + c('#b59a74') * .6, col)
    deep = zl.smooth(0, .75, cav) * wall; col = col * (1 - .35 * wall - .42 * deep)[..., None]; pale = (.35 * np.exp(-((ins + .035) / .035) ** 2) * np.clip(.6 + noi(30, 41, 2), 0, 1))[..., None]; col = col * (1 - pale) + c('#9a7850') * pale; return H, np.clip(col, 0, 1), ins, H + cav


class Soil:
    def __init__(s):
        s.n = map_size(); s.hs = .12; w = (-E, E, -E, E); s.H, col, s.ins, B = terrain(s.n, w); a = save_maps('w23', B, col, .0151, s.hs, w); w = (-1.25, 1.65, -1.25, 1.65); _, col, _, B = terrain(1850, w); s.files = [a, save_maps('w23p', B, col, .0151, s.hs, w)]

    def _s(s, A, x, y): u = (s.n - 1) / (2 * E); return map_coordinates(A, [np.atleast_1d((np.asarray(y) + E) * u), np.atleast_1d((np.asarray(x) + E) * u)], order=1, mode='nearest')
    def at(s, x, y): return s._s(s.H, x, y)
    def inside(s, x, y): return s._s(s.ins, x, y)

    def obj(s, m, k=940):
        g = np.linspace(-E, E, k); X, Y = np.meshgrid(g, g); H = gaussian_filter(s.H, .45 * s.n / k); u = (s.n - 1) / (2 * E); Z = map_coordinates(H, [(Y + E) * u, (X + E) * u], order=1)
        return mesh('Terra', np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(k, k), [m])


def soil_material(S):
    m, b = zl.material('terra', rough=.95); b.inputs['Specular IOR Level'].default_value = .25; nt = m.node_tree
    tc = node(nt, 'TexCoord'); col, hb = map_nodes(nt, S.files, tc.outputs['Object'])
    n1 = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 26, 'Detail': 8, 'Roughness': .72}); v = node(nt, 'TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 60})
    br = node(nt, 'MapRange', {0: n1.outputs[0], 1: .3, 2: .7, 3: .62, 4: 1.35}); nt.links.new(mixc(nt, 1, col, br.outputs[0], 'MULTIPLY'), b.inputs['Base Color'])
    v2 = node(nt, 'TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 26}); gr = node(nt, 'Math', {0: v.outputs['Distance'], 1: .5, 2: v2.outputs['Distance']}, operation='MULTIPLY_ADD')      # granelli = calotte, non buchi
    b0 = node(nt, 'Bump', {'Height': gr.outputs[0], 'Strength': .8, 'Distance': .009}); b0.invert = True; n2 = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 34, 'Detail': 4, 'Roughness': .6}); b1 = node(nt, 'Bump', {'Height': n2.outputs[0], 'Strength': .9, 'Distance': .011, 'Normal': b0.outputs[0]})
    b2 = node(nt, 'Bump', {'Height': hb, 'Strength': 1, 'Distance': S.hs, 'Normal': b1.outputs[0]}); nt.links.new(b2.outputs[0], b.inputs['Normal']); return m


# ================================================================ granelli, sassi, radici
def rock(name, rng, mat, sub=3, amp=.28, flat=.75):
    """Sasso: icosfera deformata da pochi piani di taglio e rumore."""
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1); V = np.array([v.co for v in bm.verts]); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free()
    for _ in range(9):
        d = rng.normal(0, 1, 3); d /= np.linalg.norm(d); h = rng.uniform(.62, .95); k = V @ d; V = V - np.outer(np.clip(k - h, 0, None) * .85, d)
    for f in (1.7, 3.6, 7.5): a = rng.normal(0, f, (3, 3)); q = rng.uniform(0, 6.28, 3); V = V * (1 + amp / f * .6 * np.sin(V @ a.T + q).sum(1, keepdims=True) / 1.7)
    V *= (1, rng.uniform(.65, .95), flat); return mesh(name, V, F, [mat], link=False)


def scatter(name, pts, rot, scl, idx, variants):
    """Istanze su punti con Geometry Nodes (decine di migliaia senza peso)."""
    col = bpy.data.collections.new(name + '_v')
    for o in variants: col.objects.link(o)
    me = bpy.data.meshes.new(name); me.vertices.add(len(pts)); me.vertices.foreach_set('co', np.asarray(pts, np.float32).ravel())
    for k, t, v, f in (('rot', 'FLOAT_VECTOR', rot, 'vector'), ('scl', 'FLOAT_VECTOR', scl, 'vector'), ('idx', 'INT', idx, 'value')):
        me.attributes.new(k, t, 'POINT').data.foreach_set(f, np.asarray(v, np.int32 if t == 'INT' else np.float32).ravel())
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, Lk = ng.nodes, ng.links; gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput'); ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = col; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    ip = N.new('GeometryNodeInstanceOnPoints'); ip.inputs['Pick Instance'].default_value = True; Lk.new(gi.outputs[0], ip.inputs['Points']); Lk.new(ci.outputs[0], ip.inputs['Instance'])
    for k, t, s in (('rot', 'FLOAT_VECTOR', 'Rotation'), ('scl', 'FLOAT_VECTOR', 'Scale'), ('idx', 'INT', 'Instance Index')):
        a = N.new('GeometryNodeInputNamedAttribute'); a.data_type = t; a.inputs['Name'].default_value = k; out = a.outputs[0]
        if s == 'Rotation': e = N.new('FunctionNodeEulerToRotation'); Lk.new(out, e.inputs[0]); out = e.outputs[0]
        Lk.new(out, ip.inputs[s])
    Lk.new(ip.outputs[0], go.inputs[0]); o.modifiers.new('GN', 'NODES').node_group = ng; return o


def crumb_mat():
    m, b = zl.material('granelli', rough=.92); b.inputs['Specular IOR Level'].default_value = .3; nt = m.node_tree; r = node(nt, 'ObjectInfo').outputs['Random']
    rp = node(nt, 'ValToRGB', {0: r}); e = rp.color_ramp.elements; e[0].color = lin('#3a2412'); e[1].position = 1; e[1].color = lin('#c2a57e')
    for p, c in ((.35, '#5c3c20'), (.70, '#7d5836'), (.90, '#8f6c48'), (.955, '#a98a63')): e.new(p).color = lin(c)
    n = node(nt, 'TexNoise', {'Vector': node(nt, 'TexCoord').outputs['Object'], 'Scale': 3, 'Detail': 5}); br = node(nt, 'MapRange', {0: n.outputs[0], 1: .3, 2: .7, 3: .6, 4: 1.3})
    nt.links.new(mixc(nt, 1, rp.outputs[0], br.outputs[0], 'MULTIPLY'), b.inputs['Base Color']); bp = node(nt, 'Bump', {'Height': n.outputs[0], 'Strength': .8, 'Distance': .15}); nt.links.new(bp.outputs[0], b.inputs['Normal']); return m


def stone_mat(name, c1, c2, rough=.6):
    m, b = zl.material(name, rough=rough); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 2.2, 'Detail': 8, 'Roughness': .65}); v = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 22, 'Detail': 4})
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], c1, c2); br = node(nt, 'MapRange', {0: v.outputs[0], 1: .35, 2: .65, 3: .75, 4: 1.2}); c = mixc(nt, 1, c, br.outputs[0], 'MULTIPLY')
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs['Color'], 1: .50, 2: .68, 3: 0, 4: .75}).outputs[0], c, '#5a3b20'); nt.links.new(c, b.inputs['Base Color'])     # sporco di terra
    bp = node(nt, 'Bump', {'Height': v.outputs[0], 'Strength': .35, 'Distance': .05}); nt.links.new(bp.outputs[0], b.inputs['Normal']); return m


def debris(S, rng):
    cm = crumb_mat(); va = [bpy.data.objects.new(f'gr{k}', rock(f'gr{k}', rng, cm, 2, .4, .85).data) for k in range(6)]; n = 80000
    p = rng.uniform(-5.2, 5.2, (n, 2)); d = np.array([math.sin(a * 2.1 + 3 * math.sin(b)) * .5 + math.sin(b * 2.7 + 2 * math.sin(a * 1.3)) * .5 for a, b in p]); p = p[d > rng.uniform(-1.3, .7, n)]; ins = S.inside(p[:, 0], p[:, 1])
    p = p[(ins < .02) | (rng.random(len(p)) < .35)]; ins = S.inside(p[:, 0], p[:, 1]); r = np.minimum(.0080 * rng.uniform(.004, 1, len(p)) ** -.47, .085); r = np.where(ins > 0, np.minimum(r, .03), r)
    z = S.at(p[:, 0], p[:, 1]) + r * .15; scatter('Granelli', np.column_stack([p, z]), rng.uniform(0, 6.28, (len(p), 3)), r[:, None] * rng.uniform(.8, 1.25, (len(p), 3)), rng.integers(0, 6, len(p)), va)
    ms = [stone_mat('quarzo', '#74695a', '#a3967f', .5), stone_mat('arenaria', '#76583c', '#97775a', .8), stone_mat('ardesia', '#3f3d3b', '#625e58', .6), stone_mat('selce', '#5d4b3b', '#83705a', .5)]
    st = [(170, 420, 30, 0), (205, 520, 15, 2), (640, 215, 17, 0), (440, 205, 15, 2), (838, 452, 27, 3), (806, 545, 14, 1), (455, 665, 19, 0), (580, 690, 26, 1), (655, 745, 15, 2), (170, 610, 17, 3), (395, 845, 24, 3), (250, 805, 18, 0), (845, 260, 21, 1), (770, 200, 13, 2), (520, 885, 15, 0), (330, 480, 13, 1), (300, 165, 17, 1), (560, 250, 12, 3),
          (690, 890, 19, 2), (110, 330, 15, 2), (905, 560, 13, 0), (420, 480 - 330, 11, 1), (590, 120, 14, 0), (800, 790, 24, 1), (365, 770, 12, 2), (240, 420, 12, 0)]
    for i, (x, y, r, k) in enumerate(st):
        o = rock(f'sasso{i}', rng, ms[k], 4, .22, .7); bpy.context.collection.objects.link(o); r /= 100; bx, by, _ = P(x, y); o.location = (bx, by, float(S.at(bx, by)[0]) - r * .12); o.scale = (r * 1.2, r * 1.1, r); o.rotation_euler = (rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(0, 6.28))


def roots(S, rng):
    """Radici: rami principali mezzo affondati nella terra, radichette sempre più sottili, che pendono nelle camere."""
    m, b = zl.material('radice', rough=.75, sss=.15, sss_scale=.03); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 7, 'Detail': 6, 'Roughness': .7}); w = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 45, 'Detail': 3})
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .36, 2: .62}).outputs[0], '#6b4526', '#c9a878'); nt.links.new(c, b.inputs['Base Color']); bp = node(nt, 'Bump', {'Height': w.outputs[0], 'Strength': .6, 'Distance': .02}); nt.links.new(bp.outputs[0], b.inputs['Normal'])
    g = Geo(); hr = []
    def grow(p, a, r, L, lev):
        n = max(int(L / .11), 4); pts, rad = [], []; x, y = p; z = None; w = rng.uniform(0, 6.28)
        for i in range(n):
            f = i / (n - 1); h = float(S.at(x, y)[0]); h = max(h, -.32) + r * (.25 if lev else .1); z = h if z is None else z * .55 + h * .45; pts.append((x, y, z)); rad.append(r * (1 - .72 * f) * rng.uniform(.9, 1.12))
            a += rng.normal(0, .20) + .10 * math.sin(i * .8 + w) - .05 * (a + math.pi / 2); x += math.cos(a) * .11; y += math.sin(a) * .11
            if lev < 3 and i > 1 and rng.random() < (.30, .24, .16)[lev]: grow((x, y), a + rng.choice([-1, 1]) * rng.uniform(.5, 1.15), max(rad[-1] * rng.uniform(.35, .62), .005), L * (1 - f * .6) * rng.uniform(.25, .55), lev + 1)
        g.tube(pts, rad, (14, 10, 7, 6)[lev], 0, 4)
        if r < .03:
            q = np.array(pts); k = rng.integers(0, len(q) - 1, 7 * len(q)); f = rng.random((len(k), 1)); hr.append(q[k] * (1 - f) + q[k + 1] * f)
    for x, y, a, r, L in ((440, -30, -1.40, .088, 4.3), (600, -20, -1.72, .062, 3.4), (372, 20, -1.85, .040, 2.7), (785, -10, -1.45, .050, 3.3), (520, 30, -1.6, .026, 2.4), (180, 60, -1.2, .026, 1.8), (850, 320, -1.9, .045, 2.0), (120, 470, -.6, .04, 1.8), (640, 860, -1.2, .03, 1.3)): grow(P(x, y)[:2], a, r, L, 0)
    g.obj('Radici', [m]); h = np.vstack(hr); d = rng.normal(0, 1, h.shape); d[:, 2] = np.abs(d[:, 2]) * .5; d /= np.linalg.norm(d, axis=1, keepdims=True); hm, _ = zl.material('capillari', '#d8c2a0', rough=.6)
    hairs('Capillari', h, h + d * rng.uniform(.03, .15, (len(h), 1)), rng.normal(0, .022, h.shape), .0010, hm, 4)


# ================================================================ formiche
def chitin(name, c1, c2, scale=6.0):
    m, b = zl.material(name, rough=.30, coat=.55, sss=.15, sss_radius=(1, .3, .1), sss_scale=.02); I = b.inputs; I['Coat Roughness'].default_value = .16; nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']
    n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': scale, 'Detail': 4}); a = node(nt, 'Attribute', attribute_name='a').outputs['Factor']; r = node(nt, 'ObjectInfo').outputs['Random']
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .3, 2: .7}).outputs[0], c1, c2); c = mixc(nt, a, c, '#2a0f07'); c = mixc(nt, 1, c, node(nt, 'MapRange', {0: r, 3: .55, 4: 1.25}).outputs[0], 'MULTIPLY'); nt.links.new(c, I['Base Color'])
    f = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 70, 'Detail': 3}); bp = node(nt, 'Bump', {'Height': f.outputs[0], 'Strength': .4, 'Distance': .006}); nt.links.new(bp.outputs[0], I['Normal']); return m


def ant(name, rng, mats, queen=False, carry=False):
    """Formica lunga ~1 (testa verso +y, dorso verso +z). mats = [chitina, occhi, peli]. Ritorna (mesh, peli)."""
    g = Geo(); R = lambda a, ax: Matrix.Rotation(a, 3, ax); hy = rng.uniform(-.16, .16); hp = (.10 if carry else -.12) + rng.uniform(-.08, .08); q = 1.35 if queen else 1
    # testa a cuore + mandibole + antenne a gomito
    HM = np.array(R(hy, 'Z') @ R(hp, 'X')); hc = np.array([0, .275, .012]); H = lambda v: np.asarray(v, float) @ HM.T + hc
    def heart(v): v = v.copy(); y = v[:, 1]; v[:, 0] *= 1 + .16 * -y; v[:, 1] += .20 * np.exp(-(v[:, 0] / .34) ** 2) * (y < 0) * -y; return v
    g.ell(H((0, .075, 0)), (.108, .108, .078), HM, seg=44, fn=heart); g.ell(H((0, .175, -.018)), (.050, .028, .030), HM, a=.35, seg=20)
    for s in (-1, 1):
        o = rng.uniform(.0, .03); g.tube([H((s * .052, .160, -.022)), H((s * (.078 + o), .200, -.026)), H((s * (.058 + o), .245, -.030)), H((s * (.012 + o), .268, -.032))], [.020, .022, .017, .005], 10, 0, 4, a=.75, flat=.6)
        for t in (.215, .235, .250): g.tube([H((s * (.060 + o), t, -.029)), H((s * (.034 + o), t + .006, -.031))], [.008, .002], 6, 0, 2, a=.8)
        g.ell(H((s * .096, .105, .022)), (.017, .021, .020), HM, mat=1, seg=18)
        a1 = rng.uniform(.3, 1.0); k = np.array((s * .040, .155, .030)); e = k + np.array([s * math.cos(a1) * .16, math.sin(a1) * .15, .045]); f = e + np.array([s * rng.uniform(-.05, .09), rng.uniform(.15, .20), rng.uniform(-.03, .03)])
        g.tube([H(k), H((k + e) / 2 + (0, 0, .014)), H(e)], [.0085, .0085, .0100], 8, 0, 4, a=.15); sg, _ = spline(np.array([H(e), H((e + f) / 2 + (s * .014, 0, .010)), H(f)]), np.ones(3), 4)
        for i in range(8): g.tube([sg[i], (sg[i] + sg[i + 1]) / 2, sg[i + 1]], [.0068, .0088 + .0004 * i, .0082 + .0004 * i], 8, 0, 2, a=.25)
    # torace con spine, peziolo a due nodi, gastro segmentato
    g.ell((0, .195, -.005), (.034 * q, .045, .034 * q), seg=20)
    for y, z, r in ((.130, .012, (.064, .078, .062)), (.048, .010, (.054, .066, .055)), (-.040, -.004, (.048, .078, .048))): g.ell((0, y, z), np.array(r) * (q if y > .04 else q * .92, 1, q), seg=36)
    if not queen:
        for y, x, z, l in ((.150, .040, .052, .045), (.055, .032, .050, .035), (-.070, .030, .030, .055)):
            for s in (-1, 1): g.tube([(s * x, y, z - .01), (s * (x + l * .35), y - l * .15, z + l * .4), (s * (x + l * .8), y - l * .45, z + l * .75)], [.011, .007, .0015], 7, 0, 3, a=.4)
    else:
        for s in (-1, 1): g.ell((s * .070, .085, .045), (.018, .022, .012), seg=16, a=.6)           # cicatrici delle ali
    g.tube([(0, -.10, -.012), (0, -.135, -.010), (0, -.225, -.010)], [.018, .014, .016], 10); g.ell((0, -.150, .010), (.027 * q, .024, .032 * q), seg=22); g.ell((0, -.198, .006), (.037 * q, .027, .034 * q), seg=22)
    ga = rng.uniform(-.12, .12); GM = np.array(R(ga, 'Z') @ R(rng.uniform(.0, .22), 'X')); gl = .165 if not queen else .37; gw = .112 if not queen else .185; gc = np.array([0, -.215, .0]) + GM @ np.array([0, -gl * .97, 0])
    def seg(v):
        v = v.copy(); y = v[:, 1]; r = np.hypot(v[:, 0], v[:, 2]); 
        for e, k in ((.52, .055), (-.08, .05), (-.48, .05), (-.76, .04)): st = zl.smooth(-.03, .03, y - e) * np.exp(-np.clip(y - e, 0, None) / .30); v[:, 0] *= 1 - k * st; v[:, 2] *= 1 - k * st
        v[:, 0] *= 1 + .10 * y; v[:, 2] *= 1 + .10 * y; return v
    n0 = g.n; g.ell(gc, (gw, gl, gw * .94), GM, seg=72, fn=seg); V = g.V[-1]; ly = ((V - gc) @ GM)[:, 1] / gl; g.A[-1] = np.clip(.18 + sum(.55 * np.exp(-((ly - e) / .035) ** 2) for e in (.52, -.08, -.48, -.76)) + .25 * (ly < -.76), 0, 1)
    # zampe: coxa, femore, tibia, tarso
    ph = rng.uniform(0, 6.28); feet = []; hz = -.105
    for i, (hp_, kn, an, to) in enumerate((((.040, .165, -.03), (.165, .300, .085), (.275, .400, -.055), (.325, .485, hz)), ((.042, .060, -.03), (.215, .095, .100), (.330, .030, -.055), (.405, -.005, hz)), ((.038, -.030, -.03), (.205, -.125, .100), (.300, -.300, -.055), (.345, -.420, hz)))):
        for s in (-1, 1):
            sw = .055 * math.sin(ph + (i % 2 == (s > 0)) * math.pi) + rng.uniform(-.02, .02); S = lambda v, k: np.array([v[0] * s * (1 + rng.uniform(-.05, .05)), v[1] + sw * k, v[2]]); a, b, c, d = S(hp_, 0), S(kn, .5), S(an, 1), S(to, 1.2)
            g.ell(a * (1.1, 1, 1), (.022, .026, .026), seg=16); g.tube([a, a * .55 + b * .45 + (0, 0, .012), b], [.0125, .0175, .0105], 10, 0, 5); g.tube([b, b * .5 + c * .5 + (0, 0, .004), c], [.0095, .0125, .0080], 9, 0, 4, a=.1)
            u = d - c
            for k in range(4): g.tube([c + u * (k / 4 + .02), c + u * (k + .6) / 4, c + u * (k + .96) / 4], [.0050, .0060, .0068], 7, 0, 2, a=.2)
            t = u / np.linalg.norm(u); nn = np.array([-t[1], t[0], 0])
            for e in (-1, 1): g.tube([d, d + t * .012 + nn * e * .010, d + t * .022 + nn * e * .011 - (0, 0, .006)], [.0035, .003, .001], 5, 0, 2, a=.5)
            feet.append(np.vstack([a + (b - a) * rng.uniform(.2, 1, (14, 1)), b + (c - b) * rng.uniform(0, 1, (22, 1)), c + (d - c) * rng.uniform(0, 1, (14, 1))]))
    o = g.obj(name, [mats[0], mats[1]], link=False); f = np.vstack(feet); v = rng.normal(0, 1, f.shape); v /= np.linalg.norm(v, axis=1, keepdims=True); A = f + v * .009; Bv = f + v * .034 + (0, 0, -.004)
    k = rng.integers(0, len(V), 260); k = k[V[k, 2] > gc[2] - .02]; nrm = V[k] - gc; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); A = np.vstack([A, V[k]]); Bv = np.vstack([Bv, V[k] + nrm * .030 - np.array(GM)[:, 1] * .022])
    h = hairs(name + '_p', A, Bv, np.zeros_like(A), .0014, mats[2], 3); bpy.context.collection.objects.unlink(h); return o.data, h.data


def place(data, x, y, z, yaw, size, tilt=(0, 0), extra=()):
    """yaw in gradi: 0 = testa verso l'alto dell'immagine, positivo = antiorario; tilt = (beccheggio, rollio)."""
    M = Matrix.LocRotScale(Vector(P(x, y, z)), (Matrix.Rotation(math.radians(yaw), 3, 'Z') @ Matrix.Rotation(math.radians(tilt[0]), 3, 'X') @ Matrix.Rotation(math.radians(tilt[1]), 3, 'Y')).to_quaternion(), Vector((size,) * 3))
    for d in tuple(data) + tuple(extra): o = bpy.data.objects.new('formica', d); bpy.context.collection.objects.link(o); o.matrix_world = M
    return M


# ================================================================ foglie, uova, larve, fungo
def leaf_mat():
    m, b = zl.material('foglia', rough=.42, sss=.15, sss_radius=(.35, 1, .12), sss_scale=.03); nt = m.node_tree; I = b.inputs; tc = node(nt, 'TexCoord').outputs['Object']; vn = node(nt, 'Attribute', attribute_name='vein').outputs['Factor']; ed = node(nt, 'Attribute', attribute_name='edge').outputs['Factor']
    n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 4, 'Detail': 5}); v = node(nt, 'TexVoronoi', {'Vector': tc, 'Scale': 17}, feature='DISTANCE_TO_EDGE'); v2 = node(nt, 'TexVoronoi', {'Vector': tc, 'Scale': 60}, feature='DISTANCE_TO_EDGE')
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], '#1b4313', '#2f641f'); nv = node(nt, 'MapRange', {0: v.outputs[0], 1: 0, 2: .05, 3: .45, 4: 0}); c = mixc(nt, nv.outputs[0], c, '#5a8637'); c = mixc(nt, node(nt, 'MapRange', {0: v2.outputs[0], 1: 0, 2: .08, 3: .22, 4: 0}).outputs[0], c, '#4d7a30')
    c = mixc(nt, vn, c, '#8bad58'); c = mixc(nt, node(nt, 'MapRange', {0: ed, 1: .0, 2: .035, 3: .7, 4: 0}).outputs[0], c, '#7c9a40'); nt.links.new(c, I['Base Color'])
    b0 = node(nt, 'Bump', {'Height': v2.outputs[0], 'Strength': .4, 'Distance': .01}); hh = node(nt, 'MapRange', {0: v.outputs[0], 1: 0, 2: .12}); b1 = node(nt, 'Bump', {'Height': hh.outputs[0], 'Strength': .6, 'Distance': .014, 'Normal': b0.outputs[0]}); nt.links.new(b1.outputs[0], I['Normal']); return m


def leaf_piece(name, mat, outline, rng, res=130, curl=.10, axis=None, thick=.012):
    """Pezzo di foglia: outline(θ) → raggio. Griglia polare con nervature vere in rilievo e bordo spesso."""
    nt = 360; th = np.arange(nt) / nt * 2 * np.pi; R = np.array([outline(t) for t in th]); rho = np.linspace(0, 1, res) ** .8; x, y = rho[:, None] * R * np.cos(th), rho[:, None] * R * np.sin(th)
    ax = axis if axis is not None else (0, 0, .5 * math.pi); px, py, an = ax; c, s = math.cos(an), math.sin(an); u, v = (x - px) * c + (y - py) * s, -(x - px) * s + (y - py) * c      # u lungo la nervatura centrale
    v = v + .04 * np.sin(u * 2.2); sp = .19; a = np.abs(v); q = (u - a * .85 + .12 * a ** 2 + np.where(v > 0, sp * .5, 0) + .03 * np.sin(v * 9)) / sp; d2 = np.abs(q - np.round(q)) * sp * .76
    v1 = np.exp(-(v / .018) ** 2); v2 = np.exp(-(d2 / .0085) ** 2) * (a > .012); z = .035 * (1 - np.exp(-(d2 / .06) ** 2)) - .03 * np.exp(-(v / .05) ** 2) + .035 * v1 + .010 * v2 + curl * ((x / R.max()) ** 2 * .8 - (y / R.max()) ** 2 * .5) + .03 * np.sin(x * 5 + 1) * np.sin(y * 4)
    ed = (1 - rho)[:, None] * R * np.ones_like(x); V = np.stack([x, y, z], -1).reshape(-1, 3); B = V.copy(); B[:, 2] -= thick; F = grid_faces(res, nt, True); k = len(V); j = np.arange(nt); r = (res - 1) * nt; side = np.stack([r + j, r + (j + 1) % nt, k + r + (j + 1) % nt, k + r + j], 1)[:, ::-1]
    A = np.concatenate([np.clip(.85 * v1 + .60 * v2, 0, 1).ravel()] * 2); return mesh(name, np.vstack([V, B]), np.vstack([F, F[:, ::-1] + k, side]), [mat], {'vein': A, 'edge': np.concatenate([ed.ravel()] * 2)}, link=False).data


def egg_mats():
    a, b = zl.material('uova', '#f4dc9c', rough=.28, sss=.8, sss_radius=(1, .75, .5), sss_scale=.05, coat=.4); c, d = zl.material('larve', '#f6d794', rough=.36, sss=.8, sss_radius=(1, .6, .35), sss_scale=.07, coat=.35); return a, c


def grub(mat, rng, name, k=0):
    """Larva: corpo a pera segmentato, capo sottile ripiegato, translucida."""
    g = Geo(); a = np.linspace(-.95, 1.25 + .15 * k, 10); p = np.stack([np.sin(a) * .52, np.cos(a) * .34 - .20, np.zeros(10)], 1); r = np.array([.10, .185, .235, .25, .245, .225, .19, .145, .105, .070]); q, rr = spline(p, r, 12); s = np.linspace(0, 12, len(q))
    rr = rr * (1.03 - .085 * np.abs(np.cos(s * np.pi)) ** 5); g.tube(q, rr, 30, 0, 1, a=0); g.ell(q[-1] + (q[-1] - q[-4]) * .6, (.062, .062, .058), seg=18, a=.6); return g.obj(name, [mat], link=False).data


def heap(S, datas, cx, cy, w, n, size, rng, rise=1.0):
    """Mucchio sul pavimento della camera (il basso dell'immagine), più alto al centro."""
    for i in range(n):
        u = rng.normal(0, .42); u = np.clip(u, -1, 1); x = cx + u * w; y = cy - abs(rng.normal(0, 1)) * 13 * rise * (1 - u * u) + rng.uniform(-3, 3); bx, by, _ = P(x, y); z = float(S.at(bx, by)[0]) + size * rng.uniform(.2, 1.3)
        o = bpy.data.objects.new('covata', datas[i % len(datas)]); bpy.context.collection.objects.link(o); o.location = (bx, by, z); o.rotation_euler = (rng.uniform(-.7, .7), rng.uniform(-.7, .7), rng.uniform(0, 6.28)); o.scale = (size * rng.uniform(.85, 1.15),) * 3


def fungus(S, cx, cy, rx, ry, rng):
    """Giardino del fungo: massa spugnosa grigio-crema con cavità, polverosa."""
    n = 420; g = np.linspace(-1, 1, n); X, Y = np.meshgrid(g, g); w1, w2 = noise(n, 6, 31, 3) * .08, noise(n, 6, 32, 3) * .08; r = np.hypot(X, Y * (1 + .1 * X)) + .12 * noise(n, 5, 33, 3); ar = ry / rx; q = rng.uniform(-1.1, 1.1, (120, 2)) * (1, ar); d, _ = cKDTree(q).query(np.stack([(X + w1).ravel(), (Y * ar + w2).ravel()], 1), k=2); f = (d[:, 1] - d[:, 0]).reshape(n, n)
    body = np.sqrt(np.clip(1 - np.clip(r / .93, 0, 1) ** 3, 0, 1)); hole = zl.smooth(.035, .13, f); lob = noise(n, 5, 35, 2); z = (.50 + .22 * lob) * body - .42 * hole * body + .05 * noise(n, 26, 34, 4) * body - .25 * (r > .93); k = (r < .97); bx, by, _ = P(cx, cy); V = np.stack([bx + X * rx / 100, by + Y * ry / 100, z], -1); V[..., 2] += gaussian_filter(S.at(V[..., 0].ravel(), V[..., 1].ravel()).reshape(n, n), 12)
    F = grid_faces(n, n); F = F[k.ravel()[F].all(1)]; m, b = zl.material('fungo', rough=.95, sss=.3, sss_scale=.03); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; a = node(nt, 'Attribute', attribute_name='hole').outputs['Factor']; t = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 30, 'Detail': 6, 'Roughness': .7})
    c = mixc(nt, node(nt, 'MapRange', {0: t.outputs[0], 1: .35, 2: .65}).outputs[0], '#857a5c', '#c9bd98'); c = mixc(nt, a, c, '#4a3f26'); nt.links.new(c, b.inputs['Base Color']); bp = node(nt, 'Bump', {'Height': t.outputs[0], 'Strength': 1, 'Distance': .02}); nt.links.new(bp.outputs[0], b.inputs['Normal']); mesh('Fungo', V.reshape(-1, 3), F, [m], {'hole': (hole * .85).ravel()})
    # ife bianche, corte e fittissime
    v = V.reshape(-1, 3)[(k & (hole < .5)).ravel()]; p = v[rng.integers(0, len(v), 5000)]; d = rng.normal(0, 1, p.shape); d[:, 2] = np.abs(d[:, 2]); hm, _ = zl.material('ife', '#d9cfae', rough=.7); hairs('Ife', p, p + d * .022, rng.normal(0, .008, p.shape), .0009, hm, 3)


def worm(S):
    """Lombrico umido che affiora dalla terra."""
    p = np.array([(214, 868), (236, 846), (268, 838), (300, 852), (330, 866), (362, 858), (384, 838), (398, 822)]); b = np.array([P(x, y)[:2] for x, y in p]); z = S.at(b[:, 0], b[:, 1]) + np.array([-.22, .0, .05, .05, .04, .05, .0, -.22]); q, r = spline(np.column_stack([b, z]), np.array([.040, .064, .074, .078, .074, .068, .052, .026]), 40)
    t = np.linspace(0, 1, len(q)); r = r * (1 - .07 * np.abs(np.sin(t * np.pi * 46)) ** 6) * (1 + .13 * np.exp(-((t - .30) / .045) ** 4)); g = Geo(); g.tube(q, r, 26, 0, 1); m, bs = zl.material('lombrico', '#8a4a3c', rough=.28, sss=.5, sss_radius=(1, .35, .2), sss_scale=.05, coat=.7)
    nt = m.node_tree; n = node(nt, 'TexNoise', {'Vector': node(nt, 'TexCoord').outputs['Object'], 'Scale': 5, 'Detail': 4}); nt.links.new(mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], '#6e3a30', '#b0705c'), bs.inputs['Base Color']); g.obj('Lombrico', [m])


def build():
    zl.reset(23); rng = np.random.default_rng(2323); hdri('forest', .40, (0, 0, 120)); S = Soil(); S.obj(soil_material(S)); debris(S, rng); roots(S, rng); worm(S)
    ch = chitin('chitina', '#64260e', '#9a4719'); eye, _ = zl.material('occhi', '#050404', rough=.15, coat=1); hm, _ = zl.material('peli', '#c08a55', rough=.4); mats = [ch, eye, hm]
    A = [ant(f'formica{k}', rng, mats) for k in range(6)]; C = [ant(f'porta{k}', rng, mats, carry=True) for k in range(3)]; Q = ant('regina', rng, mats, queen=True); lm = leaf_mat(); z = lambda x, y: float(S.at(*P(x, y)[:2])[0])
    # --- la grande foglia, tagliata ad archi dalle mandibole
    cuts = [(.35, .20, .16), (.95, .15, .12), (2.35, .22, .17), (3.75, .19, .15), (5.2, .24, .18)]
    def big(t):
        r = .82 + .05 * math.cos(2 * t + .6) + .012 * math.sin(t * 23) + .010 * math.sin(t * 37 + 1)
        for c, w, d in cuts: k = ((t - c + math.pi) % (2 * math.pi) - math.pi) / w; r -= d * math.sqrt(max(0, 1 - k * k)) if abs(k) < 1 else 0
        return r
    o = bpy.data.objects.new('GrandeFoglia', leaf_piece('grandefoglia', lm, big, rng, 200, .12, (-.1, -.62, math.radians(62)))); bpy.context.collection.objects.link(o); o.location = P(520, 480, -.42); o.rotation_euler = (math.radians(-6), math.radians(5), 0)
    bits = []
    for k in range(4):
        e = rng.uniform(.5, .95); f = rng.uniform(0, 6.28, 3); bits.append(leaf_piece(f'pezzo{k}', lm, lambda t, e=e, f=f: .26 * (1 - .22 * e * math.cos(t) - .10 * math.cos(2 * t + f[0]) + .025 * math.sin(5 * t + f[1])), rng, 60, .05, (rng.uniform(-.1, .1), -.3, rng.uniform(.6, 2.3)), .010))
    # --- operaie
    W = [(598, 452, 112, 0), (582, 530, 52, 1), (452, 522, -62, 2), (462, 438, -128, 3), (541, 398, 176, 4), (330, 322, 70, 5), (250, 268, -140, 0), (345, 285, 95, 1), (222, 318, -80, 2), (262, 655, 200, 3), (345, 640, 150, 4), (228, 660, -130, 5), (398, 602, -45, 1),
         (660, 566, 40, 2), (700, 592, -150, 3), (790, 600, 100, 4), (722, 318, 60, 5), (690, 188, 5, 0), (540, 790, 80, 1), (575, 806, -110, 2), (430, 742, 58, 3), (668, 820, 84, 4), (178, 706, 120, 0)]
    for x, y, a, k in W: place(A[k], x, y, z(x, y) + .14, a + rng.uniform(-8, 8), .76 * rng.uniform(.9, 1.08), (rng.uniform(-10, 10), rng.uniform(-14, 14)))
    for x, y, a, k in ((372, 380, 142, 0), (705, 240, 172, 1), (655, 387, 118, 2), (408, 590, 140, 0)):         # trasportatrici con il pezzo di foglia sopra la testa
        M = place(C[k], x, y, z(x, y) + .15, a, .76); o = bpy.data.objects.new('carico', bits[k]); bpy.context.collection.objects.link(o); o.matrix_world = M @ Matrix.LocRotScale(Vector((.02, .56, .16)), (Matrix.Rotation(rng.uniform(0, 6), 3, 'Z') @ Matrix.Rotation(.7, 3, 'X') @ Matrix.Rotation(.5, 3, 'Y')).to_quaternion(), Vector((1.15,) * 3))
    for x, y, a, k in ((560, 416, 158, 1), (610, 690, 75, 2), (206, 462, -60, 5), (470, 905 - 40, 100, 3), (858, 340, 20, 4)): place(A[k], x, y, max(z(x, y), z(x + 12, y), z(x, y + 12)) + (.40 if k == 1 else .11), a, .72, (rng.uniform(-6, 6), rng.uniform(-8, 8)))
    place(Q, 283, 300, z(283, 300) + .22, -72, 1.12, (0, 8))
    for x, y, k in ((690, 345, 0), (745, 340, 1), (730, 300, 2), (755, 318, 3), (560, 566, 1)): o = bpy.data.objects.new('ritaglio', bits[k]); bpy.context.collection.objects.link(o); o.location = P(x, y, z(x, y) + .08); o.rotation_euler = (rng.uniform(-.5, .5), rng.uniform(-.5, .5), rng.uniform(0, 6)); o.scale = (.8,) * 3
    em, gm = egg_mats(); eg = [];
    for k in range(3): g = Geo(); g.ell((0, 0, 0), (.62, 1, .60), seg=28, fn=lambda v, k=k: v * np.stack([1 + .12 * v[:, 1] * (k - 1)] * 3, 1)); eg.append(g.obj(f'uovo{k}', [em], link=False).data)
    gr = [grub(gm, rng, f'larva{k}', k) for k in range(3)]; heap(S, gr, 302, 702, 82, 38, .195, rng, 1.5); heap(S, eg, 232, 700, 34, 44, .060, rng); heap(S, eg, 352, 350, 36, 50, .058, rng); fungus(S, 742, 640, 84, 58, rng)
    zl.sun((-1, .95, 2.3), 2.9, 5, (1, .93, .82)); zl.area(P(420, 380, 7), P(520, 480, 0), 3.0, 330, (1, .93, .84)); zl.camera(persp=24)


if __name__ == '__main__':
    zl.main(23, build, details=[(520, 480, 240)])
