"""23 — Formicaio: sezione di un nido di formiche tagliafoglie, camere e gallerie scavate in terra vera, radici, sassi, regina, larve."""
import bpy, math, os
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
import zl
from zl import P, lin
import w6
from w6 import E, Geo, mesh, grid_faces, spline, hairs, noise, hdri, node, mixc, save_maps, map_nodes, map_size

# camere: (x, y, rx, ry, profondità, rotazione°) — gallerie: ([(x, y)…], raggi, profondità); in unità di scena
ROOMS = [(520, 480, 146, 118, .95, -4), (283, 300, 112, 72, 1.05, 8), (296, 668, 122, 66, 1.05, -6), (738, 628, 108, 80, 1.0, 5), (716, 322, 80, 55, .95, -8), (545, 800, 78, 44, .95, 4)]
TUNNELS = [([(400, 408), (365, 372), (345, 335)], 25, .62), ([(618, 412), (655, 385), (690, 345)], 23, .60), ([(700, 290), (706, 235), (688, 180), (700, 128)], 23, .60), ([(440, 560), (398, 600), (360, 640)], 25, .62),
           ([(628, 535), (665, 570), (700, 600)], 25, .62), ([(370, 700), (430, 742), (500, 790)], 22, .58), ([(610, 806), (668, 822), (716, 800), (760, 812)], 20, .56), ([(215, 270), (180, 225), (190, 172)], 20, .56),
           ([(205, 690), (160, 716), (138, 765)], 20, .56), ([(828, 650), (872, 668), (886, 712)], 19, .56)]

# sassi: (x, y, raggio, tipo)
STONES = [(170, 420, 30, 0), (205, 520, 15, 2), (640, 215, 17, 0), (440, 205, 15, 2), (838, 452, 27, 3), (806, 545, 14, 1), (455, 665, 19, 0), (580, 690, 26, 1), (655, 745, 15, 2), (170, 610, 17, 3), (395, 845, 24, 3), (250, 805, 18, 0), (845, 260, 21, 1), (770, 200, 13, 2), (520, 885, 15, 0), (330, 480, 13, 1), (300, 165, 17, 1), (560, 250, 12, 3),
          (690, 890, 19, 2), (110, 330, 15, 2), (905, 560, 13, 0), (420, 150, 11, 1), (590, 120, 14, 0), (800, 790, 24, 1), (365, 770, 12, 2), (254, 392, 12, 0)]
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
    for x, y, r, _ in STONES:                                                                  # attorno ai sassi la terra è pressata e un po' più bassa: il contorno è quello del sasso, senza strappi
        cx, cy = P(x, y)[:2]; r /= 100; u = n / (x1 - x0); q = int(r * 2.4 * u) + 2; i, j = int((cy - y0) * u), int((cx - x0) * u); a, b = slice(max(i - q, 0), max(i + q, 0)), slice(max(j - q, 0), max(j + q, 0))
        if H[a, b].size == 0: continue
        d = np.hypot(X[a, b] - cx, Y[a, b] - cy) / r; k = (1 - zl.smooth(1.05, 1.7, d)) * (1 - zl.smooth(-.12, .0, ins[a, b])); h = H[a, b]; o = (d < 2.2) & (ins[a, b] < -.03); base = float(h[o].mean()) if o.any() else 0
        H[a, b] = h * (1 - k) + k * (base - .05 * r + .50 * (h - base))
    # --- colore: strati, umidità, grumi chiari e scuri
    c = lambda s: np.array(lin(s)[:3], np.float32); k = np.clip(.5 + .55 * noi(4, 21, 5), 0, 1)[..., None]; col = c('#46301f') * (1 - k) + c('#684b35') * k
    st = noi(3, 22, 2); band = .5 + .5 * np.sin((Y + .25 * st) * 4.2 + 2 * st); t = (.45 * zl.smooth(.55, 1, band))[..., None]; col = col * (1 - t) + c('#80634a') * t
    t = (.55 * zl.smooth(1.0, 4.5, Y))[..., None]; col = col * (1 - t) + c('#362518') * t
    col *= (1 + .20 * c1 + .20 * c2 + .25 * c3 + .25 * c4)[..., None]; col = np.where((c4 > .93)[..., None], col * .78 + c('#b59a74') * .22, col)
    deep = zl.smooth(0, .75, cav) * wall; col = col * (1 - .35 * wall - .42 * deep)[..., None]; pale = (.35 * np.exp(-((ins + .035) / .035) ** 2) * np.clip(.6 + noi(30, 41, 2), 0, 1))[..., None]; col = col * (1 - pale) + c('#9a7850') * pale; return H, np.clip(col, 0, 1), ins, H + cav


class Soil:
    def __init__(s):
        s.n = map_size(); s.hs = .12; w = (-E, E, -E, E); s.H, col, s.ins, B = terrain(s.n, w); a = save_maps('w23', B, col, .0151, s.hs, w); w = (-1.25, 1.65, -1.25, 1.65); _, col, _, B = terrain(1850, w); s.files = [a, save_maps('w23p', B, col, .0151, s.hs, w)]

    def _s(s, A, x, y): u = (s.n - 1) / (2 * E); return map_coordinates(A, [np.atleast_1d((np.asarray(y) + E) * u), np.atleast_1d((np.asarray(x) + E) * u)], order=1, mode='nearest')
    def at(s, x, y): return s._s(s.H, x, y)
    def inside(s, x, y): return s._s(s.ins, x, y)

    def obj(s, m, k=940):
        g = np.linspace(-E, E, k); X, Y = np.meshgrid(g, g); H = gaussian_filter(s.H, .45 * s.n / k); u = (s.n - 1) / (2 * E); Z = map_coordinates(H, [(Y + E) * u, (X + E) * u], order=1)
        gy, gx = np.gradient(Z, g[1] - g[0]); st = zl.smooth(.5, 1.6, np.hypot(gx, gy)); V = np.stack([X, Y, Z], -1).reshape(-1, 3); r = np.random.default_rng(238); D = 0      # pareti scavate: zolle vere, spinte in fuori con un rumore 3D (una mappa vista dall'alto lì si stira)
        for f, a in ((6, .045), (13, .030), (27, .017)): G = r.uniform(-1, 1, (3, 48, 48, 48)).astype(np.float32); c = V.T * f + 500; D = D + a * np.stack([map_coordinates(G[i], c, order=1, mode='grid-wrap') for i in range(3)], 1)
        V = V + D * st.reshape(-1, 1); return mesh('Terra', V, grid_faces(k, k), [m])


def soil_material(S):
    m, b = zl.material('terra', rough=.95); b.inputs['Specular IOR Level'].default_value = .25; nt = m.node_tree
    tc = node(nt, 'TexCoord'); col, hb = map_nodes(nt, S.files, tc.outputs['Object'])
    n1 = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 26, 'Detail': 8, 'Roughness': .72}); v = node(nt, 'TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 60})
    br = node(nt, 'MapRange', {0: n1.outputs[0], 1: .3, 2: .7, 3: .62, 4: 1.35}); co = mixc(nt, 1, col, br.outputs[0], 'MULTIPLY')
    v2 = node(nt, 'TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 26}); gr = node(nt, 'Math', {0: v.outputs['Distance'], 1: .5, 2: v2.outputs['Distance']}, operation='MULTIPLY_ADD')      # granelli = calotte, non buchi
    n3 = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 95, 'Detail': 7, 'Roughness': .78}); bq = node(nt, 'Bump', {'Height': n3.outputs[0], 'Strength': .9, 'Distance': .0075})
    b0 = node(nt, 'Bump', {'Height': gr.outputs[0], 'Strength': .8, 'Distance': .009, 'Normal': bq.outputs[0]}); b0.invert = True; n2 = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 34, 'Detail': 4, 'Roughness': .6}); b1 = node(nt, 'Bump', {'Height': n2.outputs[0], 'Strength': .9, 'Distance': .011, 'Normal': b0.outputs[0]})
    b2 = node(nt, 'Bump', {'Height': hb, 'Strength': 1, 'Distance': S.hs, 'Normal': b1.outputs[0]}); nt.links.new(b2.outputs[0], b.inputs['Normal'])
    nz = node(nt, 'SeparateXYZ', {0: node(nt, 'NewGeometry').outputs['True Normal']}); st = node(nt, 'MapRange', {0: nz.outputs[2], 1: .80, 2: .42, 3: 0, 4: 1}).outputs[0]; nw = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 9, 'Detail': 10, 'Roughness': .70}); vw = node(nt, 'TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 22})
    s1 = node(nt, 'MapRange', {0: st, 3: 1, 4: .12}); nt.links.new(s1.outputs[0], b2.inputs['Strength']); hw = node(nt, 'Math', {0: nw.outputs[0], 1: node(nt, 'Math', {0: vw.outputs['Distance'], 1: -.45}, operation='MULTIPLY').outputs[0]}, operation='ADD'); b3 = node(nt, 'Bump', {'Height': hw.outputs[0], 'Strength': st, 'Distance': .15, 'Normal': b2.outputs[0]}); nt.links.new(b3.outputs[0], b.inputs['Normal'])
    wc = mixc(nt, node(nt, 'MapRange', {0: nw.outputs[0], 1: .36, 2: .66}).outputs[0], '#24160c', '#6a4c32'); co = mixc(nt, node(nt, 'Math', {0: st, 1: .80}, operation='MULTIPLY').outputs[0], co, wc)
    vc = node(nt, 'SeparateColor', {0: v.outputs['Color']}); co = mixc(nt, 1, co, node(nt, 'MapRange', {0: vc.outputs[0], 3: .72, 4: 1.24}).outputs[0], 'MULTIPLY'); nt.links.new(mixc(nt, 1, co, node(nt, 'MapRange', {0: n3.outputs[0], 1: .32, 2: .68, 3: .74, 4: 1.24}).outputs[0], 'MULTIPLY'), b.inputs['Base Color']); return m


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


def stone_mat(name, c1, c2, rough=.6, grain=13, spots=.5):
    """Pietra: cristalli di tinta diversa (celle), venature larghe, faccette lucide sparse, terra nelle conche."""
    m, b = zl.material(name, rough=rough); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 1.8, 'Detail': 6, 'Roughness': .6}); w = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 9, 'Detail': 3})
    jt = node(nt, 'VectorMath', {0: tc, 1: node(nt, 'VectorMath', {0: w.outputs['Color'], 'Scale': .10}, operation='SCALE').outputs[0]}, operation='ADD').outputs[0]; c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], c1, c2)
    v = node(nt, 'TexVoronoi', {'Vector': jt, 'Scale': grain}); v2 = node(nt, 'TexVoronoi', {'Vector': jt, 'Scale': grain * 2.7}); g1, g2 = node(nt, 'SeparateColor', {0: v.outputs['Color']}), node(nt, 'SeparateColor', {0: v2.outputs['Color']})
    c = mixc(nt, 1, c, node(nt, 'MapRange', {0: g1.outputs[0], 3: 1 - .35 * spots, 4: 1 + .30 * spots}).outputs[0], 'MULTIPLY'); c = mixc(nt, 1, c, node(nt, 'MapRange', {0: g2.outputs[0], 3: .80, 4: 1.18}).outputs[0], 'MULTIPLY')
    c = mixc(nt, node(nt, 'MapRange', {0: g2.outputs[1], 1: .90, 2: .92, 3: 0, 4: spots}).outputs[0], c, '#2a2521'); c = mixc(nt, node(nt, 'MapRange', {0: g1.outputs[1], 1: .80, 2: .90, 3: 0, 4: .38 * spots}).outputs[0], c, '#b8ae9c')       # mica scura, quarzo chiaro
    ge = node(nt, 'NewGeometry'); up = node(nt, 'SeparateXYZ', {0: ge.outputs['Normal']}); lo = node(nt, 'MapRange', {0: up.outputs[2], 1: .75, 2: .15, 3: 0, 4: .75}); di = node(nt, 'Math', {0: node(nt, 'MapRange', {0: w.outputs[0], 1: .40, 2: .62}).outputs[0], 1: lo.outputs[0]}, operation='MULTIPLY')
    c = mixc(nt, di.outputs[0], c, '#563a22'); nt.links.new(c, b.inputs['Base Color'])                                             # terra attaccata verso il bordo basso
    nt.links.new(node(nt, 'MapRange', {0: g1.outputs[2], 3: rough - .15, 4: min(rough + .2, 1)}).outputs[0], b.inputs['Roughness'])
    b0 = node(nt, 'Bump', {'Height': g2.outputs[2], 'Strength': .35, 'Distance': .010}); b1 = node(nt, 'Bump', {'Height': w.outputs[0], 'Strength': .5, 'Distance': .05, 'Normal': b0.outputs[0]}); nt.links.new(b1.outputs[0], b.inputs['Normal']); return m


def debris(S, rng):
    cm = crumb_mat(); va = [bpy.data.objects.new(f'gr{k}', rock(f'gr{k}', rng, cm, 2, .4, .85).data) for k in range(6)]; n = 80000
    p = rng.uniform(-5.2, 5.2, (n, 2)); d = np.array([math.sin(a * 2.1 + 3 * math.sin(b)) * .5 + math.sin(b * 2.7 + 2 * math.sin(a * 1.3)) * .5 for a, b in p]); p = p[d > rng.uniform(-1.3, .7, n)]; ins = S.inside(p[:, 0], p[:, 1])
    p = p[(ins < .02) | (rng.random(len(p)) < .35)]; ins = S.inside(p[:, 0], p[:, 1]); r = np.minimum(.0080 * rng.uniform(.004, 1, len(p)) ** -.47, .085); r = np.where(ins > 0, np.minimum(r, .03), r)
    z = S.at(p[:, 0], p[:, 1]) + r * .15; scatter('Granelli', np.column_stack([p, z]), rng.uniform(0, 6.28, (len(p), 3)), r[:, None] * rng.uniform(.8, 1.25, (len(p), 3)), rng.integers(0, 6, len(p)), va)
    ms = [stone_mat('granito', '#665d51', '#8d8270', .55, 11, .8), stone_mat('arenaria', '#7a5c40', '#96785c', .85, 26, .55), stone_mat('ardesia', '#403e3c', '#5d5a55', .6, 20, .35), stone_mat('selce', '#5f4e3e', '#80705c', .5, 14, .4)]
    for i, (x, y, r, k) in enumerate(STONES):
        o = rock(f'sasso{i}', rng, ms[k], 5, .22, .7); bpy.context.collection.objects.link(o); r /= 100; bx, by, _ = P(x, y); o.location = (bx, by, float(S.at(bx, by)[0]) + r * .06); o.scale = (r * 1.2, r * 1.1, r); o.rotation_euler = (rng.uniform(-.4, .4), rng.uniform(-.4, .4), rng.uniform(0, 6.28))


def grit(S):
    r2 = np.random.default_rng(231); cm = bpy.data.materials['granelli']; va = [bpy.data.objects.new(f'br{k}', rock(f'br{k}', r2, cm, 2, .4, .85).data) for k in range(5)]; p, r = [], []
    for x, y, R, _ in STONES:
        k = int(60 + R * 5); a = r2.uniform(0, 6.28, k); d = R / 100 * r2.triangular(.92, 1.12, 1.75, k); p.append(np.stack([P(x, y)[0] + d * np.cos(a), P(x, y)[1] + d * np.sin(a)], 1)); r.append(np.minimum(.0050 * r2.uniform(.01, 1, k) ** -.42, .022))
    k = 26000; q = np.stack([r2.uniform(-1.35, 1.75, k), r2.uniform(-1.30, 1.70, k)], 1); q = q[S.inside(q[:, 0], q[:, 1]) > -.05]; m = noise2(q[:, 0] * 3, q[:, 1] * 3); q = q[m > r2.uniform(-1.4, .9, len(q))]; p.append(q); r.append(np.minimum(.0036 * r2.uniform(.004, 1, len(q)) ** -.45, .034))
    k = 70000; q = r2.uniform(-4.1, 4.1, (k, 2)); q = q[(S.inside(q[:, 0], q[:, 1]) > -.03) & (np.hypot(q[:, 0] - .2, q[:, 1] - .2) > 1.45)]; m = noise2(q[:, 0] * 3, q[:, 1] * 3); q = q[m > r2.uniform(-1.4, .9, len(q))]; p.append(q); r.append(np.minimum(.0042 * r2.uniform(.004, 1, len(q)) ** -.45, .034))
    p, r = np.vstack(p), np.concatenate(r); z = S.at(p[:, 0], p[:, 1]) + r * .3; scatter('Briciole', np.column_stack([p, z]), r2.uniform(0, 6.28, (len(p), 3)), r[:, None] * r2.uniform(.75, 1.25, (len(p), 3)), r2.integers(0, 5, len(p)), va)


def noise2(x, y): return np.sin(x * 1.3 + 1.7 * np.sin(y * .9)) * .5 + np.sin(y * 1.7 + 1.3 * np.sin(x * 1.1 + 2)) * .5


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
def chitin(name, c1, c2, c3):
    """Cuticola: ruggine con sfumature, scultura fitta (puntini, rughe nel senso della lunghezza), polvere di terra. Attributo a: >0 più scuro, <0 ambra translucida."""
    m, b = zl.material(name, rough=.40, coat=.30, sss=.12, sss_radius=(1, .32, .1), sss_scale=.018); I = b.inputs; I['Coat Roughness'].default_value = .20; I['Specular IOR Level'].default_value = .42; nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']
    n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 7, 'Detail': 5, 'Roughness': .6}); a = node(nt, 'Attribute', attribute_name='a').outputs['Factor']; r = node(nt, 'ObjectInfo').outputs['Random']
    c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .36, 2: .64}).outputs[0], c1, c2); c = mixc(nt, node(nt, 'MapRange', {0: a, 1: 0, 2: -1, 3: 0, 4: 1}).outputs[0], c, c3); c = mixc(nt, node(nt, 'MapRange', {0: a, 1: 0, 2: 1, 3: 0, 4: .90}).outputs[0], c, '#260d04')
    c = mixc(nt, 1, c, node(nt, 'MapRange', {0: r, 3: .74, 4: 1.20}).outputs[0], 'MULTIPLY')
    st = node(nt, 'TexNoise', {'Vector': node(nt, 'VectorMath', {0: tc, 1: (120, 16, 120)}, operation='MULTIPLY').outputs[0], 'Scale': 1, 'Detail': 3, 'Roughness': .6}); v = node(nt, 'TexVoronoi', {'Vector': tc, 'Scale': 190}); f = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 60, 'Detail': 5, 'Roughness': .7})
    c = mixc(nt, 1, c, node(nt, 'MapRange', {0: v.outputs['Distance'], 1: .1, 2: .7, 3: .80, 4: 1.16}).outputs[0], 'MULTIPLY'); c = mixc(nt, 1, c, node(nt, 'MapRange', {0: st.outputs[0], 1: .3, 2: .7, 3: .82, 4: 1.15}).outputs[0], 'MULTIPLY')
    up = node(nt, 'SeparateXYZ', {0: node(nt, 'NewGeometry').outputs['Normal']}); d = node(nt, 'Math', {0: node(nt, 'MapRange', {0: node(nt, 'TexNoise', {'Vector': tc, 'Scale': 16, 'Detail': 7, 'Roughness': .75}).outputs[0], 1: .53, 2: .70}).outputs[0], 1: node(nt, 'MapRange', {0: up.outputs[2], 1: .1, 2: .8}).outputs[0]}, operation='MULTIPLY').outputs[0]
    d = node(nt, 'Math', {0: d, 1: node(nt, 'MapRange', {0: f.outputs[0], 1: .42, 2: .58, 3: .1, 4: .75}).outputs[0]}, operation='MULTIPLY').outputs[0]; c = mixc(nt, d, c, '#8a6a48'); nt.links.new(c, I['Base Color'])                     # polvere
    ro = node(nt, 'MapRange', {0: f.outputs[0], 1: .3, 2: .7, 3: .29, 4: .47}); nt.links.new(node(nt, 'Mix', {0: d, 2: ro.outputs[0], 3: .95}).outputs[0], I['Roughness'])
    b0 = node(nt, 'Bump', {'Height': v.outputs['Distance'], 'Strength': .55, 'Distance': .0016}); b1 = node(nt, 'Bump', {'Height': st.outputs[0], 'Strength': .38, 'Distance': .0032, 'Normal': b0.outputs[0]}); b2 = node(nt, 'Bump', {'Height': f.outputs[0], 'Strength': .3, 'Distance': .003, 'Normal': b1.outputs[0]})
    nt.links.new(b2.outputs[0], I['Normal']); nt.links.new(b2.outputs[0], I['Coat Normal']); return m


def loft(g, rows, seg=56, sub=8, a=0.0, e=2.15, fn=None):
    """Corpo affusolato lungo y (dalla testa verso la coda): righe (y, mezza larghezza, mezza altezza, z del centro), sezione superellittica."""
    q = np.asarray(rows, float); p, z = spline(q[:, :3], q[:, 3] + 1, sub); z = (z - 1)[:, None]; th = np.arange(seg) / seg * 2 * np.pi; c, s = np.cos(th), np.sin(th); cx, cz = np.sign(c) * np.abs(c) ** (2 / e), np.sign(s) * np.abs(s) ** (2 / e)
    V = np.stack([p[:, 1:2] * cx, np.broadcast_to(p[:, :1], (len(p), seg)), z + p[:, 2:3] * cz], -1).reshape(-1, 3); g.add(fn(V) if fn else V, grid_faces(len(p), seg, True), 0, a(V) if callable(a) else a)


def bez(a, b, c, d, t): t = t[:, None]; return (1 - t) ** 3 * np.array(a) + 3 * t * (1 - t) ** 2 * np.array(b) + 3 * t * t * (1 - t) * np.array(c) + t ** 3 * np.array(d)


def mandible(g, H, s, op):
    """Mandibola a lama triangolare con otto denti sul margine interno, più scura verso la punta; op = apertura in radianti."""
    u = np.linspace(0, 1, 64); O, I = bez((.074, .148), (.112, .205), (.074, .268), (.002, .290), u), bez((.022, .156), (.052, .190), (.044, .232), (-.002, .282), u); f = np.clip((u - .28) / .70, 0, 1); w = (f * 8) % 1; I[:, 0] -= np.where(f > 0, (.0035 + .0065 * f) * np.where(w < .7, w / .7, (1 - w) / .3), 0)
    th = np.arange(14) / 14 * 2 * np.pi; C, h = (O + I) / 2, (O - I) / 2; xy = C[:, None] + h[:, None] * np.cos(th)[None, :, None]; z = (-.020 - .014 * u)[:, None] + (.019 * (1 - .72 * u))[:, None] * np.sin(th); b = np.array((.060, .152)); c, k = math.cos(-op), math.sin(-op); q = xy - b; x, y = b[0] + q[..., 0] * c - q[..., 1] * k, b[1] + q[..., 0] * k + q[..., 1] * c
    F = grid_faces(64, 14, True); g.add(H(np.stack([s * x, y, z + .004 * s * u[:, None]], -1).reshape(-1, 3)), F[:, ::-1] if s > 0 else F, 0, np.clip(.24 + .62 * u[:, None] ** 1.5 + .35 * (np.cos(th) < -.6) * (u[:, None] > .3), 0, 1).ravel())


def fur(o, rng, mat):
    """Peluria: corta e coricata ovunque, setole lunghe e rade ritte su testa, torace e gastro; tutte sottili e piegate all'indietro."""
    me = o.data; n = len(me.polygons); g = lambda k, d: (lambda a: (me.polygons.foreach_get(k, a), a.reshape(-1, d) if d > 1 else a)[1])(np.empty(n * d, np.int32 if k == 'material_index' else np.float32)); c, nr, ar, mi = g('center', 3), g('normal', 3), g('area', 1), g('material_index', 1); ar = ar * (mi == 0)
    limb = (np.abs(c[:, 0]) > .125) & (c[:, 1] > -.24) | (c[:, 1] > .47); mandib = (c[:, 1] > .44) & ~limb; pick = lambda w, k: rng.choice(n, k, p=w / w.sum()); bk = np.array((0, -1.0, 0)); R0, R1, W = [], [], []
    for w, k, l0, l1, up, back, rad in ((ar * ~limb * ~mandib, 2100, .009, .019, .42, .85, .00042), (ar * ~limb * ~mandib * (nr[:, 2] > -.1), 210, .020, .042, .95, .45, .00075), (ar * limb, 1900, .006, .013, .60, .30, .00042), (ar * limb, 170, .014, .024, .85, .30, .00070)):
        i = pick(w, k); t = bk - (nr[i] @ bk)[:, None] * nr[i]; d = up * nr[i] + back * t + rng.normal(0, .22, (k, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); R0.append(c[i] - nr[i] * .001); R1.append(c[i] + d * rng.uniform(l0, l1, (k, 1))); W.append(np.full(k, rad))
    a, b = np.vstack(R0), np.vstack(R1); h = hairs(o.name + '_p', a, b, np.random.default_rng(len(a)).normal(0, .0016, a.shape) + (0, .0015, .0012), np.concatenate(W), mat, 4); bpy.context.collection.objects.unlink(h); return h.data


def ant(name, rng, mats, queen=False, carry=False):
    """Formica tagliafoglie (Atta) lunga ~1 (testa verso +y, dorso verso +z). mats = [chitina, occhi, peli]. Ritorna (mesh, peli)."""
    g = Geo(); R = lambda a, ax: Matrix.Rotation(a, 3, ax); hy = rng.uniform(-.20, .20); hp = (.10 if carry else -.12) + rng.uniform(-.08, .08); q = 1.35 if queen else 1
    # --- testa a cuore: lobi occipitali, solco mediano, creste frontali, clipeo, mandibole dentate, antenne a gomito
    HM = np.array(R(hy, 'Z') @ R(hp, 'X')); hc = np.array([0, .268, .012]); H = lambda v: np.asarray(v, float) @ HM.T + hc
    def heart(v):
        v = v.copy(); x, y, z = v.T; k = np.clip(-y, 0, 1); v[:, 0] = x * (1 + .15 * -y + .05 * np.sin(np.clip(-y, 0, 1) * np.pi)); v[:, 1] = y + .36 * np.exp(-(x / .30) ** 2) * k ** 1.3 + .04 * k
        v[:, 2] = z - np.where(z > 0, .075 * np.exp(-(x / .055) ** 2) * zl.smooth(.45, -.2, y) + .05 * np.exp(-((np.abs(x) - .22) / .10) ** 2) * np.exp(-((y - .55) / .22) ** 2), 0); return v
    g.ell(H((0, .072, 0)), (.113, .112, .080), HM, seg=88, fn=heart, a=lambda v: np.clip(.10 + .22 * zl.smooth(.1, -.9, v[:, 1]) + .30 * np.exp(-(v[:, 0] / .05) ** 2) * (v[:, 2] > 0) * (v[:, 1] < .4), 0, 1)); g.ell(H((0, .168, -.014)), (.050, .030, .032), HM, a=.22, seg=36)
    op = rng.uniform(.10, .42)
    for s in (-1, 1):
        mandible(g, H, s, op); g.ell(H((s * .031, .134, .046)), (.014, .034, .014), np.array(R(-s * .25, 'Z')) @ HM, a=.10, seg=28); g.ell(H((s * .0955, .098, .026)), (.0130, .0175, .0160), HM, mat=1, seg=28)
        for x, y, z, dx, dy, dz in ((.082, -.052, .030, .016, -.030, .014), (.050, -.022, .064, .008, -.016, .022)): g.tube([H((s * x, y, z)), H((s * (x + dx * .5), y + dy * .55, z + dz * .5)), H((s * (x + dx), y + dy, z + dz))], [.011, .006, .0012], 10, 0, 4, a=.45)
        a1 = rng.uniform(.25, 1.0); k = np.array((s * .043, .152, .036)); e = k + np.array([s * math.cos(a1) * .17, math.sin(a1) * .16, .045]); f = e + np.array([s * rng.uniform(-.07, .10), rng.uniform(.17, .22), rng.uniform(-.05, .01)])
        g.ell(H(k), (.0125, .0125, .010), HM, a=.35, seg=16); g.tube([H(k), H(k * .72 + e * .28 + (0, 0, .010)), H(k * .3 + e * .7 + (0, 0, .012)), H(e)], [.0052, .0066, .0080, .0070], 14, 0, 6, a=-.10)
        sg, _ = spline(np.array([H(e), H((e + f) / 2 + (s * .016, 0, .012)), H(f)]), np.ones(3), 30); le = np.array([1.35, .8, .8, .85, .9, .95, 1, 1.05, 1.15, 1.9]); cu = np.r_[0, np.cumsum(le)] / le.sum(); pt = lambda t: np.array([np.interp(t, np.linspace(0, 1, len(sg)), sg[:, j]) for j in range(3)])
        for i in range(10):
            t0, t1 = cu[i], cu[i + 1]; r = .0062 + .00026 * i; g.tube([pt(t0 + .08 * (t1 - t0)), pt(t0 * .7 + t1 * .3), pt(t0 * .25 + t1 * .75), pt(t1 - .04 * (t1 - t0))], [r * .72, r * .96, r * 1.12, r * (.86 if i < 9 else .45)], 12, 0, 3, a=-.15 if i < 9 else -.35)
    # --- torace fuso in un solo pezzo (pronoto, mesonoto, solco, propodeo) con spine; peziolo e postpeziolo; gastro
    T = np.array([(.275, .013, .013, -.004), (.245, .012, .012, -.006), (.216, .013, .013, -.009), (.196, .022, .022, -.008), (.178, .036, .036, .000), (.156, .055, .053, .009), (.130, .064, .062, .014), (.104, .060, .060, .015), (.080, .049, .050, .010), (.056, .049, .051, .012), (.030, .047, .048, .008), (.008, .038, .037, -.002), (-.010, .037, .035, -.005), (-.035, .043, .043, -.003), (-.062, .044, .044, -.004), (-.088, .034, .036, -.010), (-.106, .020, .023, -.014), (-.122, .013, .014, -.014)]); T[:, 1:3] *= q if queen else 1
    crease = lambda V: np.clip(.06 + .45 * sum(np.exp(-((V[:, 1] - y) / .0065) ** 2) for y in (.081, -.001)) + .5 * np.exp(-((V[:, 1] - .195) / .014) ** 2) + .35 * zl.smooth(-.07, -.12, V[:, 1]), 0, 1); loft(g, T, 72, 9, crease, 2.1)
    if not queen:
        for y, x, z, l in ((.146, .044, .050, .046), (.054, .033, .050, .034), (-.072, .025, .028, .058)):
            for s in (-1, 1): g.tube([(s * (x - .004), y + .004, z - .014), (s * (x + l * .28), y - l * .18, z + l * .34), (s * (x + l * .62), y - l * .46, z + l * .66)], [.0125, .0062, .0011], 12, 0, 5, a=.40)
    else:
        for s in (-1, 1): g.ell((s * .070, .085, .045), (.018, .022, .012), seg=16, a=.6)           # cicatrici delle ali
    w = q * .96; loft(g, [(-.104, .015, .016, -.014), (-.118, .0125, .013, -.012), (-.130, .014, .015, -.010), (-.142, .024 * w, .028 * w, .004), (-.153, .025 * w, .031 * w, .008), (-.164, .017, .022, .000), (-.173, .0135, .015, -.006), (-.184, .029 * w, .028 * w, .001), (-.197, .037 * w, .034 * w, .004), (-.210, .032 * w, .029 * w, .000), (-.221, .019, .019, -.006), (-.236, .022, .022, -.006)], 40, 7, lambda V: np.clip(.10 + .5 * np.exp(-((V[:, 1] + .173) / .006) ** 2) + .5 * np.exp(-((V[:, 1] + .224) / .007) ** 2), 0, 1))
    ga = rng.uniform(-.14, .14); GM = np.array(R(ga, 'Z') @ R(rng.uniform(.0, .22), 'X')); gl = .160 if not queen else .37; gw = .116 if not queen else .185; gc = np.array([0, -.218, .0]) + GM @ np.array([0, -gl * .97, 0]); ed = (-.44, -.66, -.83) if not queen else (.42, .02, -.38, -.70)      # il primo tergite copre quasi tutto il gastro
    def seg(v):
        v = v.copy(); y = v[:, 1].copy(); v[:, 0] *= 1 + .07 * y; v[:, 2] *= 1 + .05 * y
        for e in ed: k = 1 - .034 * zl.smooth(.012, -.012, y - e) * np.exp(np.clip(y - e, None, 0) / .20); v[:, 0] *= k; v[:, 2] *= k
        return v * (1 + .010 * np.sin(v[:, 0:1] * 5 + 1) * np.sin(v[:, 1:2] * 4))
    dark = lambda v: np.clip(.20 + .20 * zl.smooth(.7, -.6, v[:, 1]) + .10 * np.sin(v[:, 0] * 3 + v[:, 1] * 2) + sum(.45 * np.exp(-((v[:, 1] - e + .022) / .020) ** 2) - .55 * np.exp(-((v[:, 1] - e - .014) / .010) ** 2) for e in ed), -.4, 1); g.ell(gc, (gw, gl, gw * .92), GM, seg=110, fn=seg, a=dark)
    # --- zampe: coxa, trocantere, femore rigonfio, tibia con sperone, cinque tarsi, unghie
    ph = rng.uniform(0, 6.28); hz = -.105
    for i, (hp_, kn, an, to) in enumerate((((.040, .165, -.03), (.165, .300, .085), (.275, .400, -.055), (.325, .485, hz)), ((.042, .060, -.03), (.215, .095, .100), (.330, .030, -.055), (.405, -.005, hz)), ((.038, -.030, -.03), (.205, -.125, .100), (.300, -.300, -.055), (.345, -.420, hz)))):
        for s in (-1, 1):
            sw = .055 * math.sin(ph + (i % 2 == (s > 0)) * math.pi) + rng.uniform(-.025, .025); S = lambda v, k: np.array([v[0] * s * (1 + rng.uniform(-.07, .07)), v[1] + sw * k, v[2] + rng.uniform(-.008, .008) * (k > 0)]); a, b, c, d = S(hp_, 0), S(kn, .5), S(an, 1), S(to, 1.2); m = lambda p, q, t, z=0: p * (1 - t) + q * t + (0, 0, z)
            g.ell(a * (1.05, 1, 1), (.021, .025, .025), seg=24, a=.12); g.ell(m(a, b, .10), (.0135, .0135, .0135), seg=16, a=.30)
            g.tube([m(a, b, .10), m(a, b, .22, .005), m(a, b, .42, .010), m(a, b, .68, .009), m(a, b, .92, .003), b], [.0075, .0125, .0162, .0135, .0088, .0092], 18, 0, 6, a=-.06); g.ell(b, (.0098, .0098, .0098), seg=14, a=.22)
            g.tube([m(b, c, .03), m(b, c, .25, .004), m(b, c, .62, .005), m(b, c, .93, .001), c], [.0066, .0094, .0116, .0098, .0076], 16, 0, 6, a=-.12); t = (d - c) / np.linalg.norm(d - c); nn = np.array([-t[1], t[0], 0]); g.tube([c - (0, 0, .004), c + t * .012 - (0, 0, .010), c + t * .024 - (0, 0, .013)], [.0022, .0015, .0006], 6, 0, 2, a=.1)
            u = np.array([0, .46, .62, .75, .86, 1.0])
            for k in range(5): p0, p1 = u[k] + .01, u[k + 1] - .008; g.tube([m(c, d, p0), m(c, d, p0 * .6 + p1 * .4, .002), m(c, d, p1)], [.0038, .0050, .0066 - .0004 * k], 10, 0, 3, a=-.25)
            for e in (-1, 1): g.tube([d - t * .003, d + t * .008 + nn * e * .007 + (0, 0, .002), d + t * .018 + nn * e * .009 - (0, 0, .007)], [.0030, .0022, .0006], 7, 0, 3, a=.45)
    o = g.obj(name, [mats[0], mats[1]], link=False); return o.data, fur(o, np.random.default_rng(len(name) * 7 + ord(name[-1])), mats[2])


def ant_mats():
    ch = chitin('chitina', '#45190b', '#7e3d1e', '#a26230'); eye, eb = zl.material('occhi', '#0a0605', rough=.22, coat=.6); hm, _ = zl.material('peli', '#b98a58', rough=.45); en = eye.node_tree      # occhio composto: faccette
    nt_ = node(en, 'Bump', {'Height': node(en, 'TexVoronoi', {'Vector': node(en, 'TexCoord').outputs['Object'], 'Scale': 330}).outputs['Distance'], 'Strength': .6, 'Distance': .002}); nt_.invert = True; en.links.new(nt_.outputs[0], eb.inputs['Normal'])
    return [ch, eye, hm]


def settle(S, x, y, yaw, size):
    """Appoggia una formica sul terreno vero: piano medio sotto zampe e corpo, poi la alza finché testa, torace e gastro stanno fuori dalla terra. Ritorna (altezza, (beccheggio, rollio), alzata)."""
    c, q = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); bx, by, _ = P(x, y)
    B = np.array([(u, v, b) for v, w, b in ((.44, .03, -.07), (.36, .09, -.07), (.26, .10, -.07), (.10, .05, -.05), (-.05, .04, -.05), (-.24, .07, -.09), (-.36, .11, -.11), (-.48, .07, -.09)) for u in (-w, 0, w)])
    F = np.array([(s * u, v, -.105) for u, v in ((.32, .48), (.40, .0), (.33, -.38), (.24, .28), (.24, -.22)) for s in (-1, 1)]); A = np.vstack([B, F]); u, v = A[:, 0] * size, A[:, 1] * size
    H = S.at(bx + u * c - v * q, by + u * q + v * c); W = np.r_[np.ones(len(B)), np.full(len(F), .6)]; k = np.linalg.lstsq(np.stack([np.ones(len(A)), v, u], 1) * W[:, None], H * W, rcond=None)[0]
    tp, tr = np.clip(k[1], -.75, .75), np.clip(k[2], -.45, .45); h0 = float(np.average(H - v * tp - u * tr, weights=W)) + .105 * size; n = len(B); h = max(h0, float((H[:n] - v[:n] * tp - u[:n] * tr - A[:n, 2] * size).max()) + .035)
    return h, (math.degrees(math.atan(tp)), -math.degrees(math.atan(tr))), h - h0


def place(data, x, y, z, yaw, size, tilt=(0, 0), extra=()):
    """yaw in gradi: 0 = testa verso l'alto dell'immagine, positivo = antiorario; tilt = (beccheggio, rollio)."""
    M = Matrix.LocRotScale(Vector(P(x, y, z)), (Matrix.Rotation(math.radians(yaw), 3, 'Z') @ Matrix.Rotation(math.radians(tilt[0]), 3, 'X') @ Matrix.Rotation(math.radians(tilt[1]), 3, 'Y')).to_quaternion(), Vector((size,) * 3))
    for d in tuple(data) + tuple(extra): o = bpy.data.objects.new('formica', d); bpy.context.collection.objects.link(o); o.matrix_world = M
    return M


# ================================================================ foglie, uova, larve, fungo
class Lamina:
    """Lembo di foglia vera, 2,1×2,1 unità: nervature, scaletta e areole di w6 (w6.Leaf.maps) in scala K, con il rilievo dimezzato. I pezzi tagliati ne prendono ognuno un punto diverso."""
    K, W = .30, 1.05

    def __init__(s):
        rng = np.random.default_rng(67); k = s.K; a = math.radians(62); t = np.linspace(-1.5, 2.6, 9); u = np.array((math.cos(a), math.sin(a))); mid = (np.array((-.1, -.62)) + t[:, None] * u + .030 * np.sin(t * 2.1 + .6)[:, None] * np.array((-u[1], u[0]))) / k
        L = w6.Leaf.__new__(w6.Leaf); L.veins = w6.pinnate(mid, 1.02, 54, 26, 15, rng); L.spots = np.column_stack([rng.uniform(-3.4, 3.4, (110, 2)), .012 + .055 * rng.power(.35, 110), rng.uniform(.3, .9, 110)])
        s.n = n = 2100 if map_size() > 2000 else 1300; w = s.W / k; H, col, vein = L.maps(n, (-w, w, -w, w)); H = (H * k * .62).astype(np.float32); win = (-s.W, s.W, -s.W, s.W); s.files = [save_maps('w23f', H, col, .0070, .012, win)]; s.hs = .012; s.H = gaussian_filter(H, .0028 * n / (2 * s.W)); s.vein = vein.astype(np.float32)

    def at(s, A, u, v): q = (s.n - 1) / (2 * s.W); return map_coordinates(A, [(np.asarray(v) + s.W) * q, (np.asarray(u) + s.W) * q], order=1, mode='reflect')


def leaf_mats(T):
    m, b = zl.material('foglia', rough=.42); nt = m.node_tree; I = b.inputs; I['Specular IOR Level'].default_value = .40; at = lambda k: node(nt, 'Attribute', attribute_name=k); uv = at('luv').outputs['Vector']; ed = at('edge').outputs['Factor']; mr = lambda x, a, b, c, d: node(nt, 'MapRange', {0: x, 1: a, 2: b, 3: c, 4: d}).outputs[0]; mu = lambda a, b, op='MULTIPLY': node(nt, 'Math', {0: a, 1: b}, operation=op).outputs[0]
    col, hb = map_nodes(nt, T.files, uv); no = lambda s, d, r=.6: node(nt, 'TexNoise', {'Vector': uv, 'Scale': s, 'Detail': d, 'Roughness': r}).outputs[0]
    c = mixc(nt, mr(no(2.6, 4), .35, .68, 0, .55), col, mixc(nt, 1, col, '#d8c98a', 'MULTIPLY')); c = mixc(nt, 1, c, mr(no(9, 5), .3, .7, .82, 1.16), 'MULTIPLY'); c = mixc(nt, 1, c, mr(no(230, 2), .3, .7, .88, 1.13), 'MULTIPLY')      # zone più gialle, grana della clorofilla
    br = mu(mr(no(4.2, 7, .68), .53, .64, 0, 1), mr(ed, .02, .26, .80, .06)); c = mixc(nt, br, c, mixc(nt, mr(no(26, 4), .35, .65, 0, 1), '#26300d', '#4a4218'))                               # lividi: tessuto schiacciato, bruno
    e2 = mu(mu(no(34, 5, .7), .5, 'SUBTRACT'), .060, 'MULTIPLY'); e2 = mu(ed, e2, 'ADD'); c = mixc(nt, mr(e2, .004, .030, .62, 0), c, '#7d8a35'); c = mixc(nt, mr(e2, .001, .011, .90, 0), c, '#4a2f12')                                      # taglio ossidato
    du = mu(mr(no(3.1, 6, .7), .50, .66, 0, 1), mr(no(75, 4, .75), .50, .66, 0, .62)); c = mixc(nt, du, c, '#8a6c49'); c = mixc(nt, node(nt, 'NewGeometry').outputs['Backfacing'], c, mixc(nt, .6, c, '#8fa86c')); nt.links.new(c, I['Base Color'])    # polvere di terra; pagina inferiore più pallida
    nt.links.new(node(nt, 'Mix', {0: mu(du, br, 'MAXIMUM'), 2: mr(no(14, 5), .3, .7, .33, .54), 3: .85}).outputs[0], I['Roughness'])
    b0 = node(nt, 'Bump', {'Height': node(nt, 'TexVoronoi', {'Vector': uv, 'Scale': 150}).outputs['Distance'], 'Strength': .35, 'Distance': .0011}); b0.invert = True; b1 = node(nt, 'Bump', {'Height': no(22, 6, .65), 'Strength': mr(br, 0, 1, .10, .55), 'Distance': .009, 'Normal': b0.outputs[0]}); b2 = node(nt, 'Bump', {'Height': hb, 'Strength': 1, 'Distance': T.hs, 'Normal': b1.outputs[0]}); nt.links.new(b2.outputs[0], I['Normal'])
    o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); t = node(nt, 'BsdfTranslucent', {'Color': mixc(nt, 1, mixc(nt, .5, c, '#8fb02c'), '#ffffff', 'MULTIPLY'), 'Normal': b2.outputs[0]}); nt.links.new(node(nt, 'MixShader', {0: .26, 1: b.outputs[0], 2: t.outputs[0]}).outputs[0], o.inputs[0])       # lamina sottile: la luce passa
    r, rb = zl.material('taglio', rough=.8); q = r.node_tree; nt = q; uv = node(nt, 'Attribute', attribute_name='luv').outputs['Vector']; nt.links.new(mixc(nt, mr(node(nt, 'TexNoise', {'Vector': uv, 'Scale': 60, 'Detail': 4}).outputs[0], .35, .62, 0, 1), '#3c240e', '#8b8a45'), rb.inputs['Base Color']); return [m, r]


def gnawed(R, th, rng, lo=.014, hi=.050):
    """Margine tagliato dalle mandibole: tanti morsi piccoli e diseguali, dentini fra l'uno e l'altro, sfilacciature."""
    p = np.stack([R * np.cos(th), R * np.sin(th)], 1); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; L = s[-1] + np.hypot(*(p[0] - p[-1])); l = rng.uniform(lo, hi, int(L / lo) + 2) * rng.choice([1, 1, 1, 1.7], int(L / lo) + 2); b = np.r_[0, np.cumsum(l)]; b = b[:np.searchsorted(b, L)]; b *= L / b[-1]
    i = np.clip(np.searchsorted(b, s, 'right') - 1, 0, len(b) - 2); u = (s - b[i]) / (b[i + 1] - b[i]); return R - (b[i + 1] - b[i]) * rng.uniform(.03, .20, len(b))[i] * 4 * u * (1 - u) + np.interp(s, np.linspace(0, L, 900), rng.normal(0, .0014, 900)) + np.interp(s, np.linspace(0, L, 90), np.r_[0, rng.normal(0, .004, 88), 0])


def leaf_piece(name, mats, T, outline, rng, res=(260, 1300), curl=.10, off=(0, 0), rot=0.0, bend=0.0, wave=.018):
    """Pezzo di foglia: outline(θ) → raggio. Foglio sottile con il rilievo della lamina (spostata di off, girata di rot), margine rosicchiato, spessore del taglio."""
    nr, nt = res; th = np.arange(nt) / nt * 2 * np.pi; R = gnawed(outline(th), th, rng); rho = np.linspace(0, 1, nr) ** .85; x, y = rho[:, None] * R * np.cos(th), rho[:, None] * R * np.sin(th); m = R.max(); c, s = math.cos(rot), math.sin(rot); u, v = x * c - y * s + off[0], x * s + y * c + off[1]
    ed = cKDTree(np.stack([x[-1], y[-1]], 1)).query(np.stack([x.ravel(), y.ravel()], 1))[0].reshape(x.shape); f = rng.uniform(0, 6.28, 4); h = T.at(T.H, u, v); z = h - h.mean() + curl * ((x / m) ** 2 * .8 - (y / m) ** 2 * .5) + .022 * np.sin(x * 5 + 1) * np.sin(y * 4)
    z += np.exp(-ed / .10) * wave * (np.sin(3 * th + f[0]) + .8 * np.sin(7 * th + f[1]) + .5 * np.sin(13 * th + f[2])); q = x * math.cos(f[3]) + y * math.sin(f[3]); z += bend * (q / m) ** 2
    V = np.stack([x, y, z], -1).reshape(-1, 3); k = len(V); j = np.arange(nt); top = V[-nt:]; bot = top - (0, 0, .0085); bot[:, :2] *= .998; F = grid_faces(nr, nt, True)[:, ::-1]; side = np.stack([k + j, k + (j + 1) % nt, k + nt + (j + 1) % nt, k + nt + j], 1)[:, ::-1]; ring = lambda a: np.concatenate([a.ravel(), a[-1], a[-1]])
    o = mesh(name, np.vstack([V, top, bot]), np.vstack([F, side]), mats, {'vein': ring(T.at(T.vein, u, v)), 'edge': np.minimum(ring(ed), .4)}, np.r_[np.zeros(len(F)), np.ones(len(side))], link=False).data; l = o.attributes.new('luv', 'FLOAT_VECTOR', 'POINT'); l.data.foreach_set('vector', np.stack([ring(u), ring(v), ring(u) * 0], 1).astype(np.float32).ravel()); return o


# archi già tagliati nella grande foglia: (angolo, mezza ampiezza, profondità); i primi cinque sono i bocconi grandi, gli altri tagli quasi dritti
CUTS = [(.35, .20, .16), (.95, .15, .12), (2.35, .22, .17), (3.75, .19, .15), (5.2, .24, .18), (-.12, .26, .035), (.66, .13, .03), (1.32, .24, .045), (1.82, .28, .05), (2.86, .27, .04), (3.32, .22, .045), (4.18, .24, .05), (4.66, .27, .035), (5.72, .28, .05)]


def big_outline(t):
    r = .815 + .045 * np.cos(2 * t + .6)
    for c, w, d in CUTS: k = ((t - c + math.pi) % (2 * math.pi) - math.pi) / w; r = r - d * np.sqrt(np.clip(1 - k * k, 0, None)) ** (1 if d > .1 else 1.6)
    return r


def leaves(rng, z):
    """La grande foglia (oggetto) e quattro ritagli (mesh). Ritorna i ritagli e l'altezza della foglia in un punto della scena."""
    r2 = np.random.default_rng(239); T = Lamina(); lm = leaf_mats(T); o = bpy.data.objects.new('GrandeFoglia', leaf_piece('grandefoglia', lm, T, big_outline, r2, (280, 1500), .10)); bpy.context.collection.objects.link(o); o.location = P(520, 480, -.42); o.rotation_euler = (math.radians(-6), math.radians(5), 0); bpy.context.view_layer.update()
    V = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', V); V = V.reshape(-1, 3); W = V @ np.array(o.matrix_world.to_3x3()).T + np.array(o.location); tr = cKDTree(W[:, :2]); hz = lambda x, y: float(W[tr.query(P(x, y)[:2])[1], 2]); bits = []
    for k in range(4):
        e = rng.uniform(.5, .95); f = rng.uniform(0, 6.28, 3); an = rng.uniform(0, 6.28); ro = rng.uniform(.35, .68); fn = lambda t, e=e, f=f: .26 * (1 - .22 * e * np.cos(t) - .10 * np.cos(2 * t + f[0]) + .025 * np.sin(3 * t + f[1])); bits.append(leaf_piece(f'pezzo{k}', lm, T, fn, r2, (90, 520), .05, (ro * math.cos(an), ro * math.sin(an)), rng.uniform(0, 6.28), .07, .008))
    # granelli di terra portati dalle zampe
    if 'granelli' in bpy.data.materials:
        cm = bpy.data.materials['granelli']; va = [bpy.data.objects.new(f'tf{k}', rock(f'tf{k}', r2, cm, 2, .4, .85).data) for k in range(4)]; n = 420; i = r2.integers(0, 280 * 1500, n * 4); q = W[i]; g = noise2(q[:, 0] * 4 + 3, q[:, 1] * 4 + 1); rr = np.hypot(V[i, 0], V[i, 1]); i = i[(g > r2.uniform(-.2, 1.1, len(g))) & (r2.random(len(g)) < rr / .8)][:n]; q = W[i]; r = np.minimum(.0026 * r2.uniform(.004, 1, len(q)) ** -.42, .015)
        scatter('TerraFoglia', q + np.column_stack([r * 0, r * 0, r * .45]), r2.uniform(0, 6.28, (len(q), 3)), r[:, None] * r2.uniform(.75, 1.25, (len(q), 3)), r2.integers(0, 4, len(q)), va)
    return bits, hz


def egg_mats():
    a, b = zl.material('uova', '#eccb9c', rough=.30, sss=.8, sss_radius=(1, .70, .42), sss_scale=.016, coat=.4); c, d = zl.material('larve', '#f2cda4', rough=.36, sss=.75, sss_radius=(1, .55, .30), sss_scale=.055, coat=.30); nt = c.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 5, 'Detail': 4}); w = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 38, 'Detail': 4})
    k = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .40, 2: .72, 3: 0, 4: .60}).outputs[0], '#efc894', '#b98a58'); nt.links.new(mixc(nt, node(nt, 'MapRange', {0: w.outputs[0], 1: .62, 2: .72, 3: 0, 4: .5}).outputs[0], k, '#8a6a48'), d.inputs['Base Color']); nt.links.new(node(nt, 'Bump', {'Height': w.outputs[0], 'Strength': .30, 'Distance': .02}).outputs[0], d.inputs['Normal']); return a, c      # intestino che traspare, un po' di terra addosso


def grub(mat, rng, name, k=0):
    """Larva: corpo a pera segmentato, capo sottile ripiegato, translucida."""
    g = Geo(); a = np.linspace(-.95, 1.25 + .15 * k, 10); p = np.stack([np.sin(a) * .52, np.cos(a) * .34 - .20, np.zeros(10)], 1); r = np.array([.10, .185, .235, .25, .245, .225, .19, .145, .105, .070]); q, rr = spline(p, r, 12); s = np.linspace(0, 12, len(q))
    rr = rr * (1.03 - .060 * np.abs(np.cos(s * np.pi)) ** 3); g.tube(q, rr, 30, 0, 1, a=0); g.ell(q[-1] + (q[-1] - q[-4]) * .6, (.062, .062, .058), seg=18, a=.6); return g.obj(name, [mat], link=False).data


def heap(S, datas, cx, cy, w, n, size, rng, rise=1.0):
    """Mucchio sul pavimento della camera (il basso dell'immagine), più alto al centro."""
    for i in range(n):
        u = rng.normal(0, .42); u = np.clip(u, -1, 1); x = cx + u * w; y = cy - abs(rng.normal(0, 1)) * 13 * rise * (1 - u * u) + rng.uniform(-3, 3); bx, by, _ = P(x, y); z = float(S.at(bx, by)[0]) + size * rng.uniform(.2, 1.3)
        o = bpy.data.objects.new('covata', datas[i % len(datas)]); bpy.context.collection.objects.link(o); o.location = (bx, by, z); o.rotation_euler = (rng.uniform(-.7, .7), rng.uniform(-.7, .7), rng.uniform(0, 6.28)); o.scale = (size * rng.uniform(.85, 1.15),) * 3


def fungus(S, cx, cy, rx, ry, rng):
    """Giardino del fungo: massa spugnosa grigio-crema con cavità, polverosa."""
    n = 640; g = np.linspace(-1, 1, n); X, Y = np.meshgrid(g, g); w1, w2 = noise(n, 6, 31, 3) * .08, noise(n, 6, 32, 3) * .08; r = np.hypot(X, Y * (1 + .1 * X)) + .12 * noise(n, 5, 33, 3); ar = ry / rx; q = rng.uniform(-1.1, 1.1, (120, 2)) * (1, ar); d, _ = cKDTree(q).query(np.stack([(X + w1).ravel(), (Y * ar + w2).ravel()], 1), k=2); f = (d[:, 1] - d[:, 0]).reshape(n, n)
    body = np.sqrt(np.clip(1 - np.clip(r / .93, 0, 1) ** 3, 0, 1)); hole = zl.smooth(.035, .13, f); lob = noise(n, 5, 35, 2); z = (.50 + .22 * lob) * body - .42 * hole * body + .05 * noise(n, 26, 34, 4) * body - .25 * (r > .93); q = np.random.default_rng(35).uniform(-1.05, 1.05, (2600, 2)) * (1, ar); d, i = cKDTree(q).query(np.stack([(X + .3 * w1).ravel(), (Y * ar + .3 * w2).ravel()], 1)); gz = np.random.default_rng(36).uniform(.4, 1, len(q)); z += (.030 * np.sqrt(np.clip(1 - (d / .026) ** 2, 0, 1)) * gz[i]).reshape(n, n) * body; tint = gz[i]; k = (r < .97); bx, by, _ = P(cx, cy); V = np.stack([bx + X * rx / 100, by + Y * ry / 100, z], -1); V[..., 2] += gaussian_filter(S.at(V[..., 0].ravel(), V[..., 1].ravel()).reshape(n, n), 18)
    F = grid_faces(n, n); F = F[k.ravel()[F].all(1)]; m, b = zl.material('fungo', rough=.95, sss=.3, sss_scale=.03); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; a = node(nt, 'Attribute', attribute_name='hole').outputs['Factor']; t = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 30, 'Detail': 6, 'Roughness': .7})
    c = mixc(nt, node(nt, 'MapRange', {0: t.outputs[0], 1: .35, 2: .65}).outputs[0], '#8d8166', '#cfc4a4'); c = mixc(nt, node(nt, 'MapRange', {0: node(nt, 'Attribute', attribute_name='tinta').outputs['Factor'], 1: .4, 2: .62, 3: .75, 4: 0}).outputs[0], c, '#6f6238'); c = mixc(nt, a, c, '#3f3520'); nt.links.new(c, b.inputs['Base Color']); bp = node(nt, 'Bump', {'Height': t.outputs[0], 'Strength': 1, 'Distance': .02}); nt.links.new(bp.outputs[0], b.inputs['Normal']); mesh('Fungo', V.reshape(-1, 3), F, [m], {'hole': (hole * .85).ravel(), 'tinta': tint})
    # ife bianche, corte e fittissime
    v = V.reshape(-1, 3)[(k & (hole < .5)).ravel()]; r2 = np.random.default_rng(37); p = v[r2.integers(0, len(v), 34000)]; d = r2.normal(0, 1, p.shape); d[:, 2] = np.abs(d[:, 2]); d /= np.linalg.norm(d, axis=1, keepdims=True); hm, _ = zl.material('ife', '#ddd5bd', rough=.7); hairs('Ife', p, p + d * r2.uniform(.012, .042, (len(p), 1)), r2.normal(0, .007, p.shape), .00055, hm, 4)
    return cKDTree(v[:, :2]), v


def worm(S):
    """Lombrico umido che affiora dalla terra."""
    p = np.array([(214, 868), (236, 846), (268, 838), (300, 852), (330, 866), (362, 858), (384, 838), (398, 822)]); b = np.array([P(x, y)[:2] for x, y in p]); z = S.at(b[:, 0], b[:, 1]) + np.array([-.22, .0, .05, .05, .04, .05, .0, -.22]); q, r = spline(np.column_stack([b, z]), np.array([.040, .064, .074, .078, .074, .068, .052, .026]), 40)
    t = np.linspace(0, 1, len(q)); r = r * (1 - .07 * np.abs(np.sin(t * np.pi * 46)) ** 6) * (1 + .13 * np.exp(-((t - .30) / .045) ** 4)); g = Geo(); g.tube(q, r, 26, 0, 1); m, bs = zl.material('lombrico', '#8a4a3c', rough=.28, sss=.5, sss_radius=(1, .35, .2), sss_scale=.05, coat=.7)
    nt = m.node_tree; n = node(nt, 'TexNoise', {'Vector': node(nt, 'TexCoord').outputs['Object'], 'Scale': 5, 'Detail': 4}); nt.links.new(mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], '#6e3a30', '#b0705c'), bs.inputs['Base Color']); g.obj('Lombrico', [m])


def build():
    zl.reset(23); rng = np.random.default_rng(2323); hdri('forest', .40, (0, 0, 120)); S = Soil(); S.obj(soil_material(S)); debris(S, rng); grit(S); roots(S, rng); worm(S)
    mats = ant_mats()
    A = [ant(f'formica{k}', rng, mats) for k in range(6)]; C = [ant(f'porta{k}', rng, mats, carry=True) for k in range(3)]; Q = ant('regina', rng, mats, queen=True); z = lambda x, y: float(S.at(*P(x, y)[:2])[0])
    bits, lz = leaves(rng, z)                                                                    # la grande foglia, tagliata ad archi dalle mandibole
    # --- operaie
    W = [(598, 452, 112, 0), (582, 530, 52, 1), (452, 522, -62, 2), (462, 438, -128, 3), (541, 398, 176, 4), (330, 322, 70, 5), (250, 268, -140, 0), (368, 287, 95, 1), (510, 680, 150, 2), (262, 655, 200, 3), (345, 640, 150, 4), (228, 660, -130, 5), (322, 548, -50, 1),
         (660, 566, 40, 2), (700, 592, -150, 3), (790, 600, 100, 4), (722, 318, 60, 5), (690, 188, 5, 0), (506, 788, 80, 1), (588, 812, -110, 2), (430, 742, 58, 3), (677, 821, 84, 4), (178, 706, 120, 0)]
    climb = {(598, 452), (462, 438), (452, 522)}                                                # queste tagliano: testa e zampe davanti sopra il margine della foglia
    late = []                                                                                   # queste due salgono sul fungo: si appoggiano dopo averlo creato
    for x, y, a, k in W:
        a += rng.uniform(-8, 8); sz = .76 * rng.uniform(.9, 1.08); ti = (rng.uniform(-10, 10), rng.uniform(-14, 14))
        if (x, y) in ((700, 592), (790, 600)): late.append((x, y, a, k, sz)); continue
        h, t, up = settle(S, x, y, a, sz); ti = (t[0] + .3 * ti[0], t[1] + .3 * ti[1])
        if (x, y) in climb: ti = (13, ti[1] * .4); c, q = math.cos(math.radians(a)), math.sin(math.radians(a)); h = max(lz(x - q * 30 * f, y - c * 30 * f) for f in (.7, 1, 1.25)) + .025
        place(A[k], x, y, h, a, sz, ti)
    for x, y, a, k in ((511, 539, 22, 3), (571, 512, 128, 5)): place(A[k], x, y, lz(x, y) + .042, a, .34)      # operaie minime sulla foglia
    for x, y, a, k in ((372, 380, 142, 0), (705, 240, 172, 1), (655, 387, 118, 2), (408, 590, 140, 0)):         # trasportatrici con il pezzo di foglia sopra la testa
        h, t, up = settle(S, x, y, a, .76); M = place(C[k], x, y, h, a, .76, t); o = bpy.data.objects.new('carico', bits[k]); bpy.context.collection.objects.link(o); o.matrix_world = M @ Matrix.LocRotScale(Vector((.02, .56, .16)), (Matrix.Rotation(rng.uniform(0, 6), 3, 'Z') @ Matrix.Rotation(.7, 3, 'X') @ Matrix.Rotation(.5, 3, 'Y')).to_quaternion(), Vector((1.15,) * 3))
    for x, y, a, k in ((560, 416, 158, 1), (610, 690, 75, 2), (206, 462, -60, 5), (470, 905 - 40, 100, 3), (858, 340, 20, 4)): place(A[k], x, y, lz(x, y) + .092 if k == 1 else max(z(x, y), z(x + 12, y), z(x, y + 12)) + (.21 if k == 2 else .11), a, .72, (rng.uniform(-6, 6), rng.uniform(-8, 8)))
    place(Q, 283, 300, z(283, 300) + .22, -72, 1.12, (0, 8))
    for x, y, k in ((690, 345, 0), (745, 340, 1), (730, 300, 2), (755, 318, 3), (560, 566, 1)): o = bpy.data.objects.new('ritaglio', bits[k]); bpy.context.collection.objects.link(o); o.location = P(x, y, z(x, y) + .08); o.rotation_euler = (rng.uniform(-.5, .5), rng.uniform(-.5, .5), rng.uniform(0, 6)); o.scale = (.8,) * 3
    em, gm = egg_mats(); eg = [];
    for k in range(3): g = Geo(); g.ell((0, 0, 0), (.62, 1, .60), seg=28, fn=lambda v, k=k: v * np.stack([1 + .12 * v[:, 1] * (k - 1)] * 3, 1)); eg.append(g.obj(f'uovo{k}', [em], link=False).data)
    gr = [grub(gm, rng, f'larva{k}', k) for k in range(3)]; heap(S, gr, 302, 702, 82, 38, .195, rng, 1.5); heap(S, eg, 232, 700, 34, 44, .060, rng); heap(S, eg, 343, 350, 31, 50, .058, rng); ft, fv = fungus(S, 742, 640, 84, 58, rng)
    class Over:                                                                                 # terreno e fungo insieme
        def at(s, x, y): d, i = ft.query(np.stack([x, y], 1)); g = S.at(x, y); return np.where(d < .05, np.maximum(fv[i, 2], g), g)
    for x, y, a, k, sz in late: h, t, up = settle(Over(), x, y, a, sz); place(A[k], x, y, h, a, sz, t)
    for x, y, a, k in ((722, 634, 70, 1), (764, 655, -30, 4), (742, 668, 160, 0), (770, 622, 210, 2)): i = ft.query(P(x, y)[:2], k=60)[1]; place(A[k], x, y, float(np.percentile(fv[i, 2], 85)) + .036, a, .30)      # minime che curano il fungo
    zl.sun((-1, .95, 2.3), 2.9, 5, (1, .93, .82)); zl.area(P(420, 380, 7), P(520, 480, 0), 3.0, 330, (1, .93, .84)); zl.camera(persp=24)


if __name__ == '__main__':
    zl.main(23, build, details=[(520, 480, 240)], spp=(28, 28, 36))       # scena pesante: con meno campioni l'intero giro resta sotto l'ora
