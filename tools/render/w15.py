"""15 — Sangue: dentro un vaso, globuli rossi biconcavi a varie profondità, piastrine e un globulo bianco."""
import bpy, math
import numpy as np
import zl
from zl import P, lin
from w7 import G, mesh, grid, ico, noise3, fbm, quiet, inst, scatter, tube, join
D = 14.                                   # distanza della camera
WC = np.array(P(520, 500, 0.))            # centro del globulo bianco


def bg(g):
    """Colore del plasma in funzione della posizione sullo schermo (uguale per sfondo e foschia)."""
    p = g.sep(g.pos()); k = g.math('DIVIDE', D, g.math('SUBTRACT', D, p[2])); x, y = g.math('MULTIPLY', p[0], k), g.math('MULTIPLY', p[1], k)
    c = g.n('CombineXYZ'); g.put(c.inputs[0], x); g.put(c.inputs[1], y); v = c.outputs[0]
    r = g.vec('LENGTH', g.vec('SUBTRACT', v, (-.9, 1.0, 0)))
    n = g.noise(v, .55, 2.)
    col = g.mix(g.rng(g.math('ADD', r, g.math('MULTIPLY', n, 1.2)), .5, 5.2), '#8e2220', '#4c171a')
    return col, g.vec('LENGTH', v)


def haze(g, sh, z0=-1.5, z1=-10.):
    col, r = bg(g); z = g.sep(g.pos())[2]
    f = g.math('MAXIMUM', g.math('MULTIPLY', g.rng(z, z0, z1, 0, 1, False), .93), g.rng(r, 3.7, 4.9, 0, .92))
    g.out(g.mixs(f, sh, g.emit(col, 1.)))


def rbc_mesh(k, rng):
    """Profilo biconcavo di Evans-Fung, con leggere deformazioni individuali."""
    nr, nt = 60, 128; t = np.linspace(0, math.pi, 2 * nr); rho = np.sin(t); th = np.arange(nt) * 2 * math.pi / nt
    z = np.sign(np.cos(t)) * .5 * np.sqrt(np.clip(1 - rho ** 2, 0, 1)) * (.2072 + 2.0026 * rho ** 2 - 1.1228 * rho ** 4)
    R, T = np.meshgrid(rho, th, indexing='ij'); Z = np.repeat(z[:, None], nt, 1); X, Y = R * np.cos(T), R * np.sin(T)
    p = np.stack([X, Y, Z], -1).reshape(-1, 3); e = 1 + .05 * rng.normal() * np.cos(2 * T + rng.uniform(0, 6)).ravel()
    p[:, 0] *= e; p[:, 1] /= e
    bend = rng.normal(0, .16); p[:, 2] += bend * (p[:, 0] ** 2 - .4) + rng.normal(0, .07) * p[:, 1] * p[:, 0]
    if k % 4 == 3: p[:, 2] += .22 * (1 - R.ravel() ** 2) - .1                        # stomatocita, a coppa
    p += .035 * np.stack([noise3(p * 1.7 + 9 * k, s) for s in (1, 2, 3)], 1)
    return p, grid(2 * nr, nt, False, True)[:, ::-1]


def rbc_mat():
    m, b = zl.material('rbc', '#a01014', rough=.36, sss=.55, sss_radius=(1, .13, .07), sss_scale=.16, coat=.32); g = G(m); o = g.obj(); r = g.rand()
    ox = g.sep(o); rad = g.math('SQRT', g.math('ADD', g.math('MULTIPLY', ox[0], ox[0]), g.math('MULTIPLY', ox[1], ox[1])))
    c = g.mix(r, '#8e0c10', '#b8181a'); c = g.mix(g.rng(rad, .15, .62), g.mix(.45, c, '#d8483a'), c)
    c = g.mix(g.math('MULTIPLY', g.noise(o, 5, 5), .35), c, '#5a0508'); g.put(b.inputs['Base Color'], c)
    # membrana liscia e bagnata: ondulazioni larghe appena accennate, grana finissima solo nello strato sotto, velo d'acqua lucido sopra
    wave = g.noise(o, 2.6, 2, .5); skin = g.bump(g.noise(o, 75, 3, .6), .13, .006, g.bump(wave, .22, .06)); g.put(b.inputs['Normal'], skin)
    g.put(b.inputs['Coat Normal'], g.bump(g.noise(o, 6, 3, .5), .10, .03, g.bump(wave, .22, .06)))
    g.put(b.inputs['Roughness'], g.rng(g.noise(o, 9, 3), .3, .7, .38, .5)); g.put(b.inputs['Coat Roughness'], g.rng(g.noise(o, 4, 3), .3, .7, .14, .24))
    rim = g.math('POWER', g.facing(), 3.2); g.put(b.inputs['Emission Color'], g.mix(rim, '#a80c06', '#ff4a38')); g.put(b.inputs['Emission Strength'], g.math('ADD', .05, g.math('MULTIPLY', rim, .17)))
    next(n for n in g.N if n.type == 'BSDF_PRINCIPLED').subsurface_method = 'BURLEY'; haze(g, b.outputs[0]); return m


def white_cell(rng):
    R = 1.1; V, F = ico(8); warp = V * 2.1 + .55 * np.stack([noise3(V * 2.3, s) for s in (11, 12, 13)], 1)
    ridge = lambda q, s, p, e=.05: np.clip(1 - (np.sqrt(noise3(q, s) ** 2 + e * e) - e) * 1.9, 0, 1) ** p
    h1 = ridge(warp * 1.25, 21, 5); h2 = ridge(warp * 2.5 + 3, 22, 4, .08); h3 = ridge(warp * 4.6 + 7, 23, 3, .12); lump = noise3(V * 1.6, 24)
    h = .62 * h1 + .34 * h2 * (.4 + h1) + .07 * h3; front = np.clip(V[:, 2], 0, 1); calm = 1 - .8 * zl.smooth(.70, .93, front)
    r = R * (1 + .045 * lump + .20 * h * calm - .06); skin = V * r[:, None] + .07 * h1[:, None] * np.stack([noise3(V * 4, s) for s in (31, 32, 33)], 1)
    # membrana: sottile e trasparente di fronte, lattiginosa ai bordi e sulle creste
    m, b = zl.material('wbc', '#e6d8ea', rough=.42); g = G(m); o = g.pos(); hh = g.attr('h'); fr = g.attr('front')
    g.put(b.inputs['Base Color'], g.mix(g.rng(hh, .05, .8), '#c4a6cf', '#fbf0f4')); g.put(b.inputs['Normal'], g.bump(g.noise(o, 22, 5, .6), .3, .03))
    b.inputs['Emission Color'].default_value = lin('#d8b0e0'); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', g.math('POWER', g.facing(), 2.5), .35))
    a = g.math('ADD', g.rng(fr, .84, .22, .03, .97), g.math('MULTIPLY', g.rng(hh, .15, .85), g.rng(fr, .97, .72, .045, .5)), clamp=True)
    a = g.math('MULTIPLY', a, g.rng(g.n('LightPath').outputs['Is Shadow Ray'], 0, 1, 1, .3))                 # la membrana fa poca ombra
    tl = g.n('BsdfTranslucent'); g.put(tl.inputs[0], '#f0c8dc'); haze(g, g.mixs(a, g.clear(), g.mixs(.3, b.outputs[0], tl.outputs[0]))); o = mesh('wbc', skin, F, m, {'h': h, 'front': front}); o.location = WC; md = o.modifiers.new('s', 'SMOOTH'); md.iterations = 18; md.factor = .5
    # citoplasma: coppa interna, rosa come nella colorazione di Wright
    V, F = ico(7); q = V[:, 2] < .35; idx = np.cumsum(q) - 1; f = F[q[F].all(1)]
    m, b = zl.material('cyto', '#b890b8', rough=.6, emit='#c890c0', emit_strength=.18); g = G(m)
    g.put(b.inputs['Base Color'], g.mix(g.rng(g.noise(g.pos(), 4, 8, .72), .3, .7), '#8c5a98', '#f0d2e4')); g.put(b.inputs['Normal'], g.bump(g.noise(g.pos(), 14, 8, .68), .8, .06)); g.out(b.outputs[0])
    o = mesh('cyto', V[q] * (R * .93), idx[f][:, ::-1], m); o.location = WC
    # nucleo a lobi
    lobes = [((0, 0, .1), .56), ((-.42, .40, .0), .36), ((.10, .58, -.1), .30), ((.50, -.30, -.02), .34), ((.20, -.58, -.08), .28), ((-.46, -.26, -.12), .30)]
    p = []
    for (c, s) in lobes: v, f = ico(4); p.append((v * s + np.array(c), f))
    v, f = join(p); o = mesh('nuc', v, f); o.location = WC
    md = o.modifiers.new('r', 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = .022; md.use_smooth_shade = True; md = o.modifiers.new('s', 'SMOOTH'); md.iterations = 14; md.factor = .6
    tx = bpy.data.textures.new('c', 'CLOUDS'); tx.noise_scale = .16; md = o.modifiers.new('d', 'DISPLACE'); md.texture = tx; md.strength = .075
    md = o.modifiers.new('f', 'SUBSURF'); md.levels = md.render_levels = 2
    # rilievo vero della cromatina: zolle grandi, grumi, e i solchi fra un grumo e l'altro
    dg = bpy.context.evaluated_depsgraph_get(); me = o.evaluated_get(dg).to_mesh(); n = len(me.vertices)
    v = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3).astype(float); nn = np.empty(n * 3, np.float32); me.vertices.foreach_get('normal', nn); nn = nn.reshape(-1, 3)
    f = np.empty(len(me.polygons) * 4, np.int32); me.loops.foreach_get('vertex_index', f); f = f.reshape(-1, 4); o.to_mesh_clear(); bpy.data.objects.remove(o)
    q = v + .05 * np.stack([noise3(v * 6, s_) for s_ in (41, 42, 43)], 1); big = fbm(q * 4.2, 3, 44); fine = 1 - 2.2 * np.abs(fbm(q * 11, 3, 48)); het = zl.smooth(-.25, .45, big + .35 * fbm(q * 15, 2, 52))
    f = f[(v[f][:, :, 2] > -.32).any(1)]                                              # la metà nascosta non serve
    o = mesh('nuc', v + nn * (.016 * big + .0075 * np.clip(fine, -.6, 1) - .004)[:, None], f, None, {'het': het, 'fine': np.clip(fine, -1, 1), 'piega': 1 - zl.smooth(0, .13, np.diff(np.sort(np.stack([np.linalg.norm(v - np.array(c_), axis=1) - s_ for c_, s_ in lobes], 1), 1)[:, :2], axis=1)[:, 0])}); o.location = WC
    m, b = zl.material('nuc', '#5a34a0', rough=.5, sss=.28, sss_radius=(.45, .28, 1), sss_scale=.05); b.subsurface_method = 'BURLEY'; g = G(m); o_ = g.obj(); ht = g.attr('het'); fn = g.attr('fine')
    c = g.mix(g.math('ADD', g.math('MULTIPLY', ht, .75), g.math('MULTIPLY', g.noise(o_, 30, 5, .65), .35), clamp=True), '#8258d0', '#2c1364'); c = g.mix(g.rng(fn, .1, -.7, 0, .6), c, '#1a0a44'); c = g.mix(g.math('MULTIPLY', g.attr('piega'), .7), c, '#14072e')
    g.put(b.inputs['Base Color'], c); nb = g.bump(g.noise(o_, 60, 5, .7), .60, .010, g.bump(g.noise(o_, 22, 3, .6), .35, .02)); g.put(b.inputs['Normal'], nb); g.put(b.inputs['Specular Tint'], '#b494f4'); g.put(b.inputs['Specular IOR Level'], .35)   # niente velo lucido: rifletteva la lampada a schegge
    g.put(b.inputs['Emission Color'], g.mix(ht, '#8e62e0', '#4a269a')); g.put(b.inputs['Emission Strength'], g.math('ADD', .03, g.math('MULTIPLY', g.math('POWER', g.facing(), 2.6), .34))); g.out(b.outputs[0]); o.data.materials.append(m)
    # pori nucleari: anelli a otto lobi con il foro scuro, sparsi a gruppi sull'involucro
    r4 = np.random.default_rng(153); vv = v + nn * (.016 * big + .0075 * np.clip(fine, -.6, 1) - .004)[:, None]; ok = np.flatnonzero((nn[:, 2] > -.1) & (r4.uniform(size=n) < zl.smooth(-.75, .3, noise3(v * 3.2, 71) + .5 * noise3(v * 9, 72)))); ok = r4.permutation(ok)
    from scipy.spatial import cKDTree
    pr = cKDTree(vv[ok]).query_pairs(.0205, output_type='ndarray'); pr = pr[np.argsort(pr.min(1), kind='stable')]; lo, hi = pr.min(1), pr.max(1); keep = np.ones(len(ok), bool)
    for a_, b_ in zip(lo.tolist(), hi.tolist()):
        if keep[a_]: keep[b_] = False
    ok = ok[keep]; nd = np.empty(n * 3, np.float32); o.data.vertices.foreach_get('normal', nd); nd = nd.reshape(-1, 3); rr = np.linspace(0, 1.5, 13); th = np.arange(32) * math.pi / 16; Rr, Th = np.meshgrid(rr, th, indexing='ij'); ring = np.exp(-((Rr - .82) / .26) ** 2)
    Z = ring * (.17 + .06 * np.cos(8 * Th)) - .20 * np.exp(-(Rr / .42) ** 2) - .26 * zl.smooth(1.0, 1.5, Rr) + .05
    m, b = zl.material('poro', '#8f70d0', rough=.48); g = G(m); g.put(b.inputs['Specular Tint'], '#b494f4'); g.put(b.inputs['Base Color'], g.mix(g.attr('orlo'), '#1e0c48', g.mix(g.rand(), '#5834a4', '#7a56c4'))); g.out(b.outputs[0])
    scatter(mesh('poro', np.stack([Rr * np.cos(Th), Rr * np.sin(Th), Z], -1).reshape(-1, 3), grid(13, 32, False, True), m, {'orlo': zl.smooth(.22, .72, Rr).ravel()}), vv[ok] + .0012 * nd[ok] + WC, r4.uniform(.0056, .0076, len(ok)), nd[ok], r4); print('[zl] pori', len(ok))
    # citoscheletro: una rete di filamenti sottilissimi fra nucleo e membrana
    r5 = np.random.default_rng(154); p = []
    for _ in range(2600):
        d_ = r5.normal(size=3) * (1, 1, .55); d_ /= np.linalg.norm(d_); t_ = np.cross(d_, r5.normal(size=3)); t_ /= np.linalg.norm(t_); a_ = np.linspace(-.5, .5, 26)[:, None] * r5.uniform(.7, 1.7)
        q = np.cos(a_) * d_ + np.sin(a_) * t_; q = q * R * (r5.uniform(.56, .74) + .07 * np.sin(a_ * 3 + r5.uniform(0, 6))); q = q + .10 * np.stack([noise3(q * 2.6 + r5.uniform(0, 9), s_) for s_ in (81, 82, 83)], 1) + .025 * np.stack([noise3(q * 9 + r5.uniform(0, 9), s_) for s_ in (84, 85, 86)], 1)
        if q[:, 2].max() < .55 and np.hypot(q[:, 0], q[:, 1]).min() > .45: p.append(tube(q, r5.uniform(.0006, .0016) * np.sin(np.linspace(.15, math.pi - .15, 26)) ** .4, 6))
    m, b = zl.material('fili', '#e0b4cc', rough=.45); g = G(m); g.put(b.inputs['Base Color'], g.mix(g.noise(g.pos(), 5, 2), '#a070a4', '#ecc8dc')); g.out(b.outputs[0]); mesh('fili', *join(p), m).location = WC; print('[zl] filamenti', len(p))
    # granuli nel citoplasma
    pt = rng.normal(size=(1500, 3)); pt /= np.linalg.norm(pt, axis=1, keepdims=True); pt *= R * rng.uniform(.72, .9, (1500, 1)); pt = pt[(pt[:, 2] > -.6) & (np.hypot(pt[:, 0], pt[:, 1]) > .5)]
    sz = rng.uniform(.008, .02, len(pt)); r2 = np.random.default_rng(151); v, f = ico(4)
    more = r2.normal(size=(9000, 3)); more /= np.linalg.norm(more, axis=1, keepdims=True); more *= R * r2.uniform(.6, .92, (9000, 1)); more = more[(more[:, 2] > -.75) & (np.hypot(more[:, 0], more[:, 1]) > .42)]
    kind = r2.integers(0, 3, len(pt))
    for k, (a, c, p_, s_) in enumerate((('#6a2f7e', '#a45a9e', pt[kind == 0], sz[kind == 0] * 1.1), ('#b8709c', '#ecc2d2', pt[kind == 1], sz[kind == 1]), ('#a886b8', '#e6d8ee', pt[kind == 2], sz[kind == 2] * .85), ('#7c4a92', '#dcb4d4', more, r2.lognormal(math.log(.0045), .35, len(more))))):
        m, b = zl.material(f'gran{k}', a, rough=.38, sss=.6, sss_radius=(1, .6, .9), sss_scale=.012, coat=.15); b.subsurface_method = 'BURLEY'; g = G(m); o_ = g.obj(); b.inputs['Coat Roughness'].default_value = .2
        g.put(b.inputs['Base Color'], g.mix(g.rng(g.math('ADD', g.math('MULTIPLY', g.rand(), .7), g.math('MULTIPLY', g.noise(o_, 2.4, 3), .5)), .2, .95), a, c)); g.put(b.inputs['Normal'], g.bump(g.noise(o_, 4, 3), .15, .08)); g.out(b.outputs[0])
        scatter(mesh(f'gran{k}', v * np.array([1, .9, .82]) * (1 + .10 * noise3(v * 1.1 + 5 * k, 60 + k))[:, None], f, m), p_ + WC, s_)


def build():
    s = zl.reset(15); s.render.use_persistent_data = False; c = s.cycles; c.max_bounces = 4; c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 1; c.adaptive_threshold = .05; s.view_settings.exposure = .42; s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'; rng = np.random.default_rng(15)
    s.cycles.transparent_max_bounces = 12; zl.world_color('#7a1a1c', .55)
    cam = zl.camera(D); c = cam.data; c.dof.use_dof = True; c.dof.focus_distance = D - .55
    d = c.dof.driver_add('aperture_fstop').driver; v = d.variables.new(); v.name = 'l'; v.targets[0].id_type = 'CAMERA'; v.targets[0].id = c; v.targets[0].data_path = 'lens'; d.expression = 'l/1000/(2*.072)'
    # sfondo
    m, b = zl.material('bg'); g = G(m); g.out(g.emit(bg(g)[0])); mesh('bg', [(-30, -30, -14), (30, -30, -14), (30, 30, -14), (-30, 30, -14)], [(0, 1, 2, 3)], m)
    # globuli rossi
    mat = rbc_mat(); protos = [mesh(f'rbc{k}', *rbc_mesh(k, rng), mat, link=False) for k in range(9)]; pts = []; R = .66
    for i in range(9000):
        z = rng.uniform(-10.5, 2.6); k = (D - z) / D; a, r = rng.uniform(0, 2 * math.pi), 4.75 * math.sqrt(rng.uniform()); x, y = r * math.cos(a), r * math.sin(a); X = np.array([x * k, y * k, z])
        w = math.hypot(x - WC[0], y - WC[1])
        if z > -1.2 and w < 1.1 + R / k * 1.05: continue
        if z > .8 and (r > 3.6 or w < 2.2 or rng.uniform() < .55): continue
        if r > 3.9 and z > -4: continue
        if np.linalg.norm(X - WC) < 1.95 or any(np.linalg.norm(X - q) < 1.02 for q in pts): continue
        pts.append(X)
        if len(pts) >= 190: break
    for X in pts:
        q = rng.normal(size=3); q[2] *= 1.25; from_ = __import__('mathutils').Vector(q).to_track_quat('Z', 'Y').to_euler()
        inst(protos[rng.integers(9)], X, from_, R * rng.uniform(.93, 1.07))
    print('[zl] globuli', len(pts)); white_cell(rng)
    # piastrine
    m, b = zl.material('plt', '#d9b48c', rough=.4, sss=.7, sss_radius=(1, .45, .5), sss_scale=.05, coat=.25, emit='#c06a70', emit_strength=.10); b.subsurface_method = 'BURLEY'; g = G(m); o = g.obj(); b.inputs['Coat Roughness'].default_value = .22
    g.put(b.inputs['Base Color'], g.mix(g.math('MULTIPLY', g.rng(g.vor(o, 7), .30, .12), .45), g.mix(g.rng(g.noise(o, 3, 4), .3, .7), '#b88aa4', '#ecc8c8'), '#7c4668')); g.put(b.inputs['Normal'], g.bump(g.noise(o, 16, 4, .6), .12, .03, g.bump(g.noise(o, 3, 2), .14, .08))); haze(g, b.outputs[0]); r3 = np.random.default_rng(152)
    for i in range(30):
        if i < 6:
            # disco liscio a riposo, oppure attivata con le dita (pseudopodi) sottili
            v, f = ico(6 - i % 2); n = noise3(v * 1.5 + 7 * i, 5); v = v * (1 + .10 * n)[:, None]; w = v / np.linalg.norm(v, axis=1, keepdims=True); add = np.zeros(len(v))
            if i % 2 == 0:
                for _ in range(7): d_ = r3.normal(size=3) * (1, 1, .35); d_ /= np.linalg.norm(d_); sp = r3.uniform(.004, .012); add = add + r3.uniform(.35, 1.) * np.exp((w @ d_ - 1) / sp) + .16 * np.exp((w @ d_ - 1) / (sp * 7))
            v = v * np.array([1, .9, .40]) * (1 + .05 * noise3(v * 4, 6))[:, None] + w * np.array([1, 1, .6]) * np.minimum(add, 1.1)[:, None]
            proto = [mesh(f'plt{i}', v, f, m, link=False)] + (proto if i else [])
        for _ in range(60):
            z = rng.uniform(-7, 2); k = (D - z) / D; a, r = rng.uniform(0, 6.28), 4.3 * math.sqrt(rng.uniform()); X = np.array([r * math.cos(a) * k, r * math.sin(a) * k, z])
            if min(np.linalg.norm(X - q) for q in pts) > .85 and np.hypot(*(X / k - WC)[:2]) > 1.5: break
        else: continue
        inst(proto[rng.integers(len(proto))], X, rng.uniform(0, 6, 3), rng.uniform(.13, .19))
    # polvere di proteine in sospensione
    v, f = ico(3); m, b = zl.material('dust', '#e88a70', rough=.5, emit='#e0604a', emit_strength=.25); g = G(m); haze(g, b.outputs[0], -2, -12)
    z = rng.uniform(-9, 3, 1400); a, r = rng.uniform(0, 6.28, 1400), 4.5 * np.sqrt(rng.uniform(size=1400)); k = (D - z) / D; X = np.stack([r * np.cos(a) * k, r * np.sin(a) * k, z], 1); X = X[np.linalg.norm(X - WC, axis=1) > 1.4]
    X = X[~((X[:, 2] > 0) & (np.hypot(X[:, 0] - WC[0], X[:, 1] - WC[1]) < 1.5))]; scatter(mesh('dust', v, f, m), X, rng.uniform(.006, .022, len(X)))
    quiet()
    for a in (((-7, 7.5, 9), (0, 0, -1), 5, 1500, (1, .93, .88)), ((8, -7, -5), (0, 0, -2), 6, 900, (1, .35, .25)), ((-3, 9, -7), (0, 0, -3), 5, 700, (1, .5, .4))): zl.area(*a).data.shape = 'DISK'


def post(a, x, y, w, k=.10, th=.7 ** 2.2, radii=(6, 18, 50)):
    """Stesso alone di zl.bloom, ma calcolato su una copia ridotta e applicato a strisce: a 5200 px risparmia qualche GB."""
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    px = a.shape[0]; n = max(1, px // 1300); m = px // n; hi = np.zeros((m, m, 3), np.float32)
    for i in range(m):
        l = np.clip(a[i * n:(i + 1) * n, :m * n], 0, 1) ** 2.2; l *= np.clip((l.max(2, keepdims=True) - th) / (1 - th), 0, 1); hi[i] = l.reshape(n, m, n, 3).mean((0, 2))
    for c in range(3):
        add = sum(gaussian_filter(hi[..., c], r * m / w, truncate=3) for r in radii) / len(radii); add = np.asarray(Image.fromarray(add).resize((px, px), Image.BILINEAR))
        for i in range(0, px, 256): a[i:i + 256, :, c] = np.clip(np.clip(a[i:i + 256, :, c], 0, 1) ** 2.2 + k * 4 * add[i:i + 256], 0, 1) ** (1 / 2.2)
    return a


if __name__ == '__main__':
    zl.main(15, build, post=post, details=[(520, 500, 240)])
