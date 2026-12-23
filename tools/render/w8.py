"""8 — DNA: vera doppia elica B (destrorsa, 10.5 coppie/giro) costruita da coordinate atomiche: coordinate cilindriche
di Arnott per lo scheletro zucchero-fosfato e geometria standard (Olson 2001) per le basi. Atomi come sfere con SSS."""
import bpy, math
import numpy as np
from mathutils import Vector
import zl
from zl import lin

D = 15.0            # distanza della camera prospettica
S = .20             # unità Blender per ångström
TW, RISE = 360 / 10.5, 3.38
BG = (.0263, .01115, .0615, 1)      # → #1c1238 dopo AgX

# --------------------------------------------------------------- chimica
BASE = {
    'A': 'N9 -1.291 4.498 C8 .024 4.897 N7 .877 3.902 C5 .071 2.771 C6 .369 1.398 N6 1.611 .909 N1 -.668 .532 C2 -1.912 1.023 N3 -2.320 2.290 C4 -1.267 3.124',
    'G': 'N9 -1.289 4.551 C8 .023 4.962 N7 .870 3.969 C5 .071 2.833 C6 .424 1.460 O6 1.554 .955 N1 -.700 .641 C2 -1.999 1.087 N2 -2.949 .139 N3 -2.342 2.364 C4 -1.265 3.177',
    'C': 'N1 -1.285 4.542 C2 -1.472 3.158 O2 -2.628 2.709 N3 -.391 2.344 C4 .837 2.868 N4 1.875 2.027 C5 1.056 4.275 C6 -.023 5.068',
    'T': 'N1 -1.284 4.500 C2 -1.462 3.135 O2 -2.562 2.608 N3 -.298 2.407 C4 .994 2.897 O4 1.944 2.119 C5 1.106 4.338 C7 2.466 4.961 C6 -.024 5.057',
}
PAIR = dict(A='T', T='A', G='C', C='G')
RAD = dict(P=2.45, C=1.70, N=1.55, O=1.30, H=1.05)


def _cyl(r, ph, z): a = math.radians(180 - ph); return np.array([r * math.cos(a), r * math.sin(a), -z])


def _rot(v, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); v = np.asarray(v, float)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def nucleotide():
    """Scheletro di un nucleotide (filamento I, 5'→3' verso +z), con ossigeni del fosfato e idrogeni ricavati dalla geometria tetraedrica."""
    b = {"P": _cyl(8.91, 95.2, 2.08), "O5'": _cyl(7.73, 88.0, 1.83), "C5'": _cyl(7.70, 79.8, 2.77), "C4'": _cyl(7.59, 69.9, 2.04), "O4'": _cyl(6.22, 66.0, 1.83),
         "C3'": _cyl(8.20, 69.9, .64), "C2'": _cyl(7.04, 73.2, -.24), "C1'": _cyl(5.86, 67.4, .47), "O3'": np.array([-4.188, 7.687, -.263])}
    n = lambda v: v / np.linalg.norm(v)
    o3prev = _rot(b["O3'"], -TW) - [0, 0, RISE]
    def two(c, p, q, L):           # due sostituenti che completano il tetraedro
        u, v = n(p - c), n(q - c); m = -n(u + v); k = n(np.cross(u, v)); return [c + L * (.58 * m + .815 * k), c + L * (.58 * m - .815 * k)]
    def one(c, *nb): return c - 1.09 * n(sum(n(q - c) for q in nb))
    b['O1P'], b['O2P'] = two(b['P'], o3prev, b["O5'"], 1.48)
    b['H51'], b['H52'] = two(b["C5'"], b["O5'"], b["C4'"], 1.09); b['H21'], b['H22'] = two(b["C2'"], b["C3'"], b["C1'"], 1.09)
    b['H4'] = one(b["C4'"], b["C5'"], b["O4'"], b["C3'"]); b['H3'] = one(b["C3'"], b["C4'"], b["O3'"], b["C2'"])
    return b


def strandpair(seq):
    """→ pos (Å, asse = z), elemento, classe (0/1 = scheletro I/II, 'A'..'T' = base), indice coppia."""
    pos, el, cl, idx = [], [], [], []
    bb = nucleotide()
    for i, s in enumerate(seq):
        for st in (0, 1):
            t = s if st == 0 else PAIR[s]
            tok = BASE[t].split(); names = tok[0::3]; p = np.array([[float(tok[j + 1]), float(tok[j + 2]), 0] for j in range(0, len(tok), 3)])
            q = np.array(list(bb.values())); allp = np.vstack([q, p])
            allp[:, 2] += (allp[:, 1] - 0) * math.tan(math.radians(4)) * (np.arange(len(allp)) >= len(q))      # leggero "propeller twist"
            if st: allp = allp * [1, -1, -1]
            allp = _rot(allp, i * TW) + [0, 0, (i - len(seq) / 2) * RISE]
            pos.append(allp); el += [k[0] for k in bb] + [k[0] for k in names]; cl += [st] * len(q) + [t] * len(p); idx += [i] * len(allp)
    return np.vstack(pos), el, cl, np.array(idx)


# --------------------------------------------------------------- materiali
def _screen(nt):
    """Coordinate dello schermo (prospettiva centrale) di un punto qualsiasi: servono a sfondo e foschia identici."""
    N, L = nt.nodes, nt.links
    g = N.new('ShaderNodeNewGeometry'); sp = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Position'], sp.inputs[0])
    a = N.new('ShaderNodeMath'); a.operation = 'SUBTRACT'; a.inputs[0].default_value = D; L.new(sp.outputs[2], a.inputs[1])
    q = N.new('ShaderNodeMath'); q.operation = 'DIVIDE'; q.inputs[0].default_value = D; L.new(a.outputs[0], q.inputs[1])
    v = N.new('ShaderNodeVectorMath'); v.operation = 'SCALE'; L.new(g.outputs['Position'], v.inputs[0]); L.new(q.outputs[0], v.inputs['Scale'])
    m = N.new('ShaderNodeVectorMath'); m.operation = 'MULTIPLY'; m.inputs[1].default_value = (1, 1, 0); L.new(v.outputs[0], m.inputs[0])
    return m.outputs[0], sp.outputs[2]


def haze(nt):
    """Emissione dello sfondo: viola profondo con nubi di luce morbide."""
    N, L = nt.nodes, nt.links; scr, z = _screen(nt)
    n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = .33; n.inputs['Detail'].default_value = 1.5; n.inputs['Roughness'].default_value = .45; n.inputs['Distortion'].default_value = .5; L.new(scr, n.inputs['Vector'])
    ln = N.new('ShaderNodeVectorMath'); ln.operation = 'DISTANCE'; ln.inputs[1].default_value = (-.6, 1.0, 0); L.new(scr, ln.inputs[0])
    fall = N.new('ShaderNodeMapRange'); fall.interpolation_type = 'SMOOTHERSTEP'; fall.inputs[1].default_value = 0; fall.inputs[2].default_value = 4.4; fall.inputs[3].default_value = 1; fall.inputs[4].default_value = 0; L.new(ln.outputs['Value'], fall.inputs[0])
    nr = N.new('ShaderNodeMapRange'); nr.inputs[1].default_value = .3; nr.inputs[2].default_value = .75; L.new(n.outputs[0], nr.inputs[0])
    mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L.new(fall.outputs[0], mu.inputs[0]); L.new(nr.outputs[0], mu.inputs[1])
    mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.inputs[6].default_value = BG; mx.inputs[7].default_value = (.17, .075, .50, 1); L.new(mu.outputs[0], mx.inputs[0])
    e = N.new('ShaderNodeEmission'); L.new(mx.outputs[2], e.inputs[0]); return e, z


def with_haze(m, b, z0, z1, top=.97):
    """Foschia che cresce con la profondità (z0 → z1) mescolando il materiale allo sfondo."""
    nt = m.node_tree; N, L = nt.nodes, nt.links; e, z = haze(nt)
    r = N.new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; r.inputs[1].default_value = z0; r.inputs[2].default_value = z1; r.inputs[4].default_value = top; L.new(z, r.inputs[0])
    lp = N.new('ShaderNodeLightPath'); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; L.new(r.outputs[0], mu.inputs[0]); L.new(lp.outputs['Is Camera Ray'], mu.inputs[1])
    scr = _screen(nt)[0]; ln = N.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; L.new(scr, ln.inputs[0])       # si dissolve anche verso il bordo del mondo
    rr = N.new('ShaderNodeMapRange'); rr.interpolation_type = 'SMOOTHSTEP'; rr.inputs[1].default_value = 3.2; rr.inputs[2].default_value = 5.0; rr.inputs[4].default_value = .93; L.new(ln.outputs['Value'], rr.inputs[0])
    sc = N.new('ShaderNodeMath'); sc.operation = 'MAXIMUM'; L.new(r.outputs[0], sc.inputs[0]); L.new(rr.outputs[0], sc.inputs[1]); L.new(sc.outputs[0], mu.inputs[0])
    mx = N.new('ShaderNodeMixShader'); L.new(mu.outputs[0], mx.inputs[0]); L.new(b.outputs[0], mx.inputs[1]); L.new(e.outputs[0], mx.inputs[2])
    o = next(n for n in N if n.type == 'OUTPUT_MATERIAL'); L.new(mx.outputs[0], o.inputs[0]); return m


def mat_atom(z0, z1):
    m, b = zl.material('atomo', rough=.36, sss=.6, sss_radius=(1, .68, .74), sss_scale=.14, coat=.25); nt = m.node_tree; N, L = nt.nodes, nt.links
    b.subsurface_method = 'BURLEY'        # stesso aspetto della passeggiata casuale su queste sfere, a metà del costo
    oi = N.new('ShaderNodeObjectInfo'); tc = N.new('ShaderNodeTexCoord')
    n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 2.2; n.inputs['Detail'].default_value = 3; L.new(tc.outputs['Object'], n.inputs['Vector'])
    h = N.new('ShaderNodeHueSaturation'); L.new(oi.outputs['Color'], h.inputs['Color'])
    v = N.new('ShaderNodeMapRange'); v.inputs[1].default_value = .3; v.inputs[2].default_value = .7; v.inputs[3].default_value = .86; v.inputs[4].default_value = 1.12; L.new(n.outputs[0], v.inputs[0]); L.new(v.outputs[0], h.inputs['Value'])
    L.new(h.outputs[0], b.inputs['Base Color'])
    f = N.new('ShaderNodeTexNoise'); f.inputs['Scale'].default_value = 26; f.inputs['Detail'].default_value = 2; L.new(tc.outputs['Object'], f.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .035; bp.inputs['Distance'].default_value = .02; L.new(f.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Normal'])
    b.inputs['Coat Roughness'].default_value = .2
    return with_haze(m, b, z0, z1)


def mat_phos(z0, z1):
    """Fosforo: vetro blu notte lucidato, quasi nero al centro, con bordo che cattura la luce. Sotto la lacca liscia la base è
    ruvida e senza rilievo: attorno al riflesso resta un alone morbido, non un anello di stagnola."""
    m, b = zl.material('fosforo', '#060a1c', rough=.40, coat=1, emit='#3a62ff', emit_strength=1); nt = m.node_tree; N, L = nt.nodes, nt.links
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5
    pw = N.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3.2; L.new(lw.outputs['Facing'], pw.inputs[0])
    tc = N.new('ShaderNodeTexCoord'); n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.6; n.inputs['Detail'].default_value = 7; n.inputs['Distortion'].default_value = 1.1; L.new(tc.outputs['Object'], n.inputs['Vector'])
    nr = N.new('ShaderNodeMapRange'); nr.inputs[1].default_value = .35; nr.inputs[2].default_value = .8; nr.inputs[4].default_value = 1; L.new(n.outputs[0], nr.inputs[0])
    s = N.new('ShaderNodeMath'); s.operation = 'MULTIPLY_ADD'; s.inputs[1].default_value = .55; L.new(pw.outputs[0], s.inputs[0])
    k = N.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = .055; L.new(nr.outputs[0], k.inputs[0]); L.new(k.outputs[0], s.inputs[2]); L.new(s.outputs[0], b.inputs['Emission Strength'])
    # pulviscolo: pochi granelli chiari posati sulla lacca, visibili solo da vicino
    vo = N.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 13; L.new(tc.outputs['Object'], vo.inputs['Vector'])
    sc = N.new('ShaderNodeSeparateColor'); L.new(vo.outputs['Color'], sc.inputs[0])
    sz = N.new('ShaderNodeMapRange'); sz.inputs[1].default_value = .35; sz.inputs[2].default_value = 1; sz.inputs[4].default_value = .06; L.new(sc.outputs[0], sz.inputs[0])
    gr = N.new('ShaderNodeMath'); gr.operation = 'LESS_THAN'; L.new(vo.outputs['Distance'], gr.inputs[0]); L.new(sz.outputs[0], gr.inputs[1])
    bc = N.new('ShaderNodeMix'); bc.data_type = 'RGBA'; bc.inputs[6].default_value = lin('#060a1c'); bc.inputs[7].default_value = (.16, .15, .17, 1); L.new(gr.outputs[0], bc.inputs[0]); L.new(bc.outputs[2], b.inputs['Base Color'])
    b.inputs['Specular IOR Level'].default_value = .22
    # lacca: ondulazione appena percettibile e velo irregolare, come una biglia vera maneggiata
    f = N.new('ShaderNodeTexNoise'); f.inputs['Scale'].default_value = 3.2; f.inputs['Detail'].default_value = 1; L.new(tc.outputs['Object'], f.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 1; bp.inputs['Distance'].default_value = .0025; L.new(f.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Coat Normal'])
    cr = N.new('ShaderNodeMapRange'); cr.inputs[1].default_value = .35; cr.inputs[2].default_value = .75; cr.inputs[3].default_value = .035; cr.inputs[4].default_value = .11; L.new(n.outputs[0], cr.inputs[0]); L.new(cr.outputs[0], b.inputs['Coat Roughness'])
    return with_haze(m, b, z0, z1)


def softbox(l):
    """Diffusore tondo più luminoso al centro: nei riflessi il bordo sfuma, invece di un disco bianco ritagliato."""
    l.shape = 'DISK'; l.use_nodes = True; nt = l.node_tree; N, L = nt.nodes, nt.links; e = next(n for n in N if n.type == 'EMISSION')
    tc = N.new('ShaderNodeTexCoord'); d = N.new('ShaderNodeVectorMath'); d.operation = 'DISTANCE'; d.inputs[1].default_value = (.5, .5, 0); L.new(tc.outputs['UV'], d.inputs[0])
    r = N.new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; r.inputs[1].default_value = .12; r.inputs[2].default_value = .5; r.inputs[3].default_value = 2.1; r.inputs[4].default_value = .12
    L.new(d.outputs['Value'], r.inputs[0]); L.new(r.outputs[0], e.inputs['Strength'])


# --------------------------------------------------------------- scena
CARB = {0: '#e6bd8c', 1: '#e9c79c', 'A': '#4f9be0', 'T': '#6fcdcd', 'G': '#ac84ea', 'C': '#6cb2f0'}
OXY = {0: '#cf5a45', 1: '#cf5a45'}


def colour(e, c):
    if e == 'P': return '#060a1c'
    if c in (0, 1): return dict(C=CARB[c], O=OXY[c], H='#efe7da')[e]
    return dict(C=CARB[c], N='#4463d6', O='#d9806f', H='#dfe9ff')[e]


def curve(h, bend):
    """Asse della molecola: arco di cerchio che si allontana dalla camera alle due estremità."""
    if not bend: return np.stack([0 * h, h, 0 * h], -1), 0 * h
    a = h / bend; return np.stack([0 * h, bend * np.sin(a), bend * (np.cos(a) - 1)], -1), a


def place(pos, phase, shift, tilt, bend, scale):
    """Å → Blender: elica attorno a y, piegata e inclinata (solo rotazioni proprie: resta destrorsa)."""
    p = _rot(pos, phase) * scale; h = p[:, 2] + shift; c, a = curve(h, bend)
    # base locale: e1 = x, e2 = -z ruotato (così x, e2, asse è destrorsa)
    e2 = np.stack([0 * a, -np.sin(a), -np.cos(a)], -1)
    w = c + p[:, :1] * np.array([1., 0, 0]) + p[:, 1:2] * e2; w = np.stack([w[:, 0], w[:, 1], w[:, 2]], -1)
    t = math.radians(tilt); R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    return w @ R.T


def mesh_sphere(name, sub):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1); o = bpy.context.object; me = o.data; me.name = name
    for p in me.polygons: p.use_smooth = True
    bpy.data.objects.remove(o); return me


def build():
    s = zl.reset(8); rng = np.random.default_rng(8); col = s.collection
    zl.world_color((.10, .08, .30, 1), .55)
    s.cycles.adaptive_threshold = .06; s.cycles.max_bounces = 4; s.cycles.diffuse_bounces = 2; s.cycles.glossy_bounces = 2
    seq = ''.join(rng.choice(list('ACGT'), 46))
    pos, el, cl, idx = strandpair(seq); el = np.array(el)
    # --- fase e scorrimento: un fosforo deve cadere esattamente sul portale (330, 500), rivolto verso la camera
    iP = [i for i in range(len(el)) if el[i] == 'P' and cl[i] == 1]; k = iP[len(iP) // 2]; tilt, bend = -14, 8.5
    from scipy.optimize import least_squares
    def err(v):
        w = place(pos[k:k + 1], v[0] * 50, v[1], tilt, bend, S)[0]; q = D / (D - w[2]); return [w[0] * q + 1.70, w[1] * q]
    best = min((least_squares(err, [a, 0]) for a in np.linspace(0, 7, 15)), key=lambda r: (r.cost > 1e-8, -place(pos[k:k + 1], r.x[0] * 50, r.x[1], tilt, bend, S)[0][2]))
    W = place(pos, best.x[0] * 50, best.x[1], tilt, bend, S); print('[zl] P portale', W[k], best.cost)
    hi, lo = mesh_sphere('atomo', 5), mesh_sphere('atomoP', 6)
    hi.materials.append(mat_atom(-.2, -4.6)); lo.materials.append(mat_phos(-.2, -4.6))
    for i in range(len(el)):
        if abs(W[i, 1]) > 6.2: continue
        me = lo if el[i] == 'P' else hi
        o = bpy.data.objects.new('a', me); col.objects.link(o); o.location = W[i]; r = RAD[el[i]] * S * (.86 if cl[i] in (0, 1) else .76) * (1.12 if i == k else 1)
        o.scale = (r,) * 3; o.rotation_euler = rng.uniform(0, 6, 3); o.color = lin(colour(el[i], cl[i]))
    # --- molecole lontane, sfocate dalla profondità di campo
    far = mesh_sphere('lontano', 3); far.materials.append(mat_atom(-3, -21)); farP = mesh_sphere('lontanoP', 3); farP.materials.append(mat_phos(-3, -21))
    c2 = bpy.data.collections.new('elica'); keep = [i for i in range(len(el)) if el[i] != 'H']
    W2 = place(pos, 0, 0, 0, 0, S)
    for i in keep:
        o = bpy.data.objects.new('b', farP if el[i] == 'P' else far); c2.objects.link(o); o.location = W2[i]; o.scale = (RAD[el[i]] * S * .95,) * 3; o.color = lin(colour(el[i], cl[i]))
    for loc, rot, sc, tint in (((-7.0, 2.6, -12), (.35, .5, .55), .85, lin('#8f7fe6')), ((7.6, -1.6, -14), (-.4, 2.1, -.35), .85, lin('#6f8fe0')), ((-1.5, -9.0, -17), (.3, 3.2, -1.25), .9, lin('#7f7fe8'))):
        e = bpy.data.objects.new('i', None); e.instance_type = 'COLLECTION'; e.instance_collection = c2; col.objects.link(e); e.location = loc; e.rotation_euler = rot; e.scale = (sc,) * 3; e.color = tint
    # --- acqua: molecole H2O sparse nel mezzo, alcune fuori fuoco vicino alla camera
    for _ in range(34):
        c = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-8, .5)]); q = Vector(rng.normal(size=3)).to_track_quat('Z', 'Y')
        if math.hypot(c[0], c[1]) < 2.2 or math.hypot(c[0] + 1.7, c[1]) < 1.1: continue
        for d, rr, h in (((0, 0, 0), 1.35, '#6f78d8'), ((.76, .59, 0), .9, '#9aa2ee'), ((-.76, .59, 0), .9, '#9aa2ee')):
            o = bpy.data.objects.new('w', far); col.objects.link(o); o.location = Vector(c) + q @ Vector(d) * S; o.scale = (rr * S * .6,) * 3; o.color = lin(h)
    # --- fondale
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -24)); o = bpy.context.object; m = bpy.data.materials.new('fondo'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    e, _ = haze(nt); out = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], out.inputs[0]); o.data.materials.append(m)
    # --- luci
    softbox(zl.area((-7, 7, 8), (0, 0, 0), 4, 1850, (1, .93, .84)).data)
    softbox(zl.area((8, -3, -1), (0, 0, 0), 5.6, 959, (.45, .35, 1)).data)                                                      # tondi e sfumati anche questi: nei riflessi non si vede più un quadrato
    softbox(zl.area((-7, -5, -4), (0, 0, -1), 5.6, 746, (1, .35, .7)).data)
    cam = zl.camera(D); cam.data.dof.use_dof = True; cam.data.dof.focus_distance = D - 1.15
    # diaframma largo e costante in unità di scena: l'f-stop segue la focale, che cambia con lo zoom
    aim0 = zl._aim
    def aim(x, y, w): aim0(x, y, w); cam.data.dof.aperture_fstop = cam.data.lens / 260
    zl._aim = aim


def post(a, x, y, w): return zl.bloom(a, w, .10, .7)


if __name__ == '__main__':
    zl.main(8, build, details=[(330, 500, 240)], spp=(28, 40, 56), persp=D, post=post)
