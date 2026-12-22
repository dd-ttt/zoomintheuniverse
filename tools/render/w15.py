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
    nr, nt = 34, 72; t = np.linspace(0, math.pi, 2 * nr); rho = np.sin(t); th = np.arange(nt) * 2 * math.pi / nt
    z = np.sign(np.cos(t)) * .5 * np.sqrt(np.clip(1 - rho ** 2, 0, 1)) * (.2072 + 2.0026 * rho ** 2 - 1.1228 * rho ** 4)
    R, T = np.meshgrid(rho, th, indexing='ij'); Z = np.repeat(z[:, None], nt, 1); X, Y = R * np.cos(T), R * np.sin(T)
    p = np.stack([X, Y, Z], -1).reshape(-1, 3); e = 1 + .05 * rng.normal() * np.cos(2 * T + rng.uniform(0, 6)).ravel()
    p[:, 0] *= e; p[:, 1] /= e
    bend = rng.normal(0, .16); p[:, 2] += bend * (p[:, 0] ** 2 - .4) + rng.normal(0, .07) * p[:, 1] * p[:, 0]
    if k % 4 == 3: p[:, 2] += .22 * (1 - R.ravel() ** 2) - .1                        # stomatocita, a coppa
    p += .035 * np.stack([noise3(p * 1.7 + 9 * k, s) for s in (1, 2, 3)], 1)
    return p, grid(2 * nr, nt, False, True)[:, ::-1]


def rbc_mat():
    m, b = zl.material('rbc', '#a01014', rough=.36, sss=.55, sss_radius=(1, .13, .07), sss_scale=.16, coat=.18); g = G(m); o = g.obj(); r = g.rand()
    ox = g.sep(o); rad = g.math('SQRT', g.math('ADD', g.math('MULTIPLY', ox[0], ox[0]), g.math('MULTIPLY', ox[1], ox[1])))
    c = g.mix(r, '#8e0c10', '#b8181a'); c = g.mix(g.rng(rad, .15, .62), g.mix(.45, c, '#d8483a'), c)
    c = g.mix(g.math('MULTIPLY', g.noise(o, 5, 5), .35), c, '#5a0508'); g.put(b.inputs['Base Color'], c)
    h = g.math('ADD', g.noise(o, 7, 6, .62), g.math('MULTIPLY', g.vor(o, 26), .22)); g.put(b.inputs['Normal'], g.bump(h, .30, .06))
    g.put(b.inputs['Roughness'], g.rng(g.noise(o, 12), .3, .7, .3, .5)); b.inputs['Coat Roughness'].default_value = .25
    rim = g.math('POWER', g.facing(), 3.2); g.put(b.inputs['Emission Color'], '#ff4a38'); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', rim, .33))
    next(n for n in g.N if n.type == 'BSDF_PRINCIPLED').subsurface_method = 'BURLEY'; haze(g, b.outputs[0]); return m


def white_cell(rng):
    R = 1.1; V, F = ico(7); warp = V * 2.1 + .55 * np.stack([noise3(V * 2.3, s) for s in (11, 12, 13)], 1)
    ridge = lambda q, s, p, e=.05: np.clip(1 - (np.sqrt(noise3(q, s) ** 2 + e * e) - e) * 1.9, 0, 1) ** p
    h1 = ridge(warp * 1.25, 21, 5); h2 = ridge(warp * 2.5 + 3, 22, 4, .08); h3 = ridge(warp * 4.6 + 7, 23, 3, .12); lump = noise3(V * 1.6, 24)
    h = .62 * h1 + .34 * h2 * (.4 + h1) + .07 * h3; front = np.clip(V[:, 2], 0, 1); calm = 1 - .8 * zl.smooth(.70, .93, front)
    r = R * (1 + .045 * lump + .20 * h * calm - .06); skin = V * r[:, None] + .07 * h1[:, None] * np.stack([noise3(V * 4, s) for s in (31, 32, 33)], 1)
    # membrana: sottile e trasparente di fronte, lattiginosa ai bordi e sulle creste
    m, b = zl.material('wbc', '#e6d8ea', rough=.42); g = G(m); o = g.pos(); hh = g.attr('h'); fr = g.attr('front')
    g.put(b.inputs['Base Color'], g.mix(g.rng(hh, .05, .8), '#c4a6cf', '#fbf0f4')); g.put(b.inputs['Normal'], g.bump(g.noise(o, 22, 5, .6), .3, .03))
    b.inputs['Emission Color'].default_value = lin('#d8b0e0'); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', g.math('POWER', g.facing(), 2.5), .35))
    a = g.math('ADD', g.rng(fr, .84, .22, .05, .97), g.math('MULTIPLY', g.rng(hh, .15, .85), g.rng(fr, .97, .72, .07, .5)), clamp=True)
    a = g.math('MULTIPLY', a, g.rng(g.n('LightPath').outputs['Is Shadow Ray'], 0, 1, 1, .3))                 # la membrana fa poca ombra
    tl = g.n('BsdfTranslucent'); g.put(tl.inputs[0], '#f0c8dc'); haze(g, g.mixs(a, g.clear(), g.mixs(.3, b.outputs[0], tl.outputs[0]))); o = mesh('wbc', skin, F, m, {'h': h, 'front': front}); o.location = WC; md = o.modifiers.new('s', 'SMOOTH'); md.iterations = 4; md.factor = .5
    # citoplasma: coppa interna
    q = V[:, 2] < .35; idx = np.cumsum(q) - 1; f = F[q[F].all(1)]
    m, b = zl.material('cyto', '#a98ab8', rough=.6, emit='#b48ac8', emit_strength=.22); g = G(m)
    g.put(b.inputs['Base Color'], g.mix(g.noise(g.pos(), 3.5, 6, .65), '#8a62a4', '#e6cdea')); g.put(b.inputs['Normal'], g.bump(g.noise(g.pos(), 14, 5), .5, .05)); g.out(b.outputs[0])
    o = mesh('cyto', V[q] * (R * .93), idx[f][:, ::-1], m); o.location = WC
    # nucleo a lobi
    lobes = [((0, 0, .1), .56), ((-.42, .40, .0), .36), ((.10, .58, -.1), .30), ((.50, -.30, -.02), .34), ((.20, -.58, -.08), .28), ((-.46, -.26, -.12), .30)]
    p = []
    for (c, s) in lobes: v, f = ico(4); p.append((v * s + np.array(c), f))
    v, f = join(p); o = mesh('nuc', v, f); o.location = WC
    md = o.modifiers.new('r', 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = .022; md.use_smooth_shade = True; md = o.modifiers.new('s', 'SMOOTH'); md.iterations = 14; md.factor = .6
    tx = bpy.data.textures.new('c', 'CLOUDS'); tx.noise_scale = .16; md = o.modifiers.new('d', 'DISPLACE'); md.texture = tx; md.strength = .075
    m, b = zl.material('nuc', '#3a1a66', rough=.6, sss=.5, sss_radius=(.7, .3, 1), sss_scale=.08, coat=.1); g = G(m); o_ = g.pos()
    dc = g.vec('LENGTH', g.vec('MULTIPLY', g.vec('SUBTRACT', o_, tuple(WC)), (1, 1, 0))); n = g.noise(o_, 5.5, 6, .62, .6); n2 = g.noise(o_, 24, 4, .6)
    c = g.mix(g.rng(n, .35, .68), '#3a1c70', '#8250c0'); c = g.mix(g.rng(dc, .55, .2), c, g.mix(g.rng(n, .3, .7), '#1e1150', '#3c2488')); g.put(b.inputs['Base Color'], c)
    g.put(b.inputs['Normal'], g.bump(g.math('ADD', n, g.math('MULTIPLY', n2, .5)), .6, .05)); g.put(b.inputs['Emission Color'], '#7a48c8'); g.put(b.inputs['Emission Strength'], g.math('MULTIPLY', g.math('POWER', g.facing(), 2.), .5)); g.out(b.outputs[0]); o.data.materials.append(m)
    # granuli nel citoplasma
    v, f = ico(2); m, b = zl.material('gran', '#c890c8', rough=.35, sss=.4, sss_scale=.02); g = G(m); g.put(b.inputs['Base Color'], g.mix(g.rand(), '#8a4a9c', '#f0c8dc')); g.out(b.outputs[0])
    pt = rng.normal(size=(1500, 3)); pt /= np.linalg.norm(pt, axis=1, keepdims=True); pt *= R * rng.uniform(.72, .9, (1500, 1)); pt = pt[(pt[:, 2] > -.6) & (np.hypot(pt[:, 0], pt[:, 1]) > .5)]
    scatter(mesh('gran', v, f, m), pt + WC, rng.uniform(.008, .02, len(pt)))


def build():
    s = zl.reset(15); c = s.cycles; c.max_bounces = 5; c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 2; s.view_settings.exposure = .42; s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'; rng = np.random.default_rng(15)
    s.cycles.transparent_max_bounces = 12; zl.world_color('#7a1a1c', .55)
    cam = zl.camera(D); c = cam.data; c.dof.use_dof = True; c.dof.focus_distance = D - .55
    d = c.dof.driver_add('aperture_fstop').driver; v = d.variables.new(); v.name = 'l'; v.targets[0].id_type = 'CAMERA'; v.targets[0].id = c; v.targets[0].data_path = 'lens'; d.expression = 'l/1000/(2*.085)'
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
    m, b = zl.material('plt', '#d9b48c', rough=.45, emit='#c06a70', emit_strength=.12); g = G(m); o = g.obj()
    g.put(b.inputs['Base Color'], g.mix(g.noise(o, 4), '#8c5878', '#d8a4a0')); g.put(b.inputs['Normal'], g.bump(g.noise(o, 9, 4), .5, .1)); haze(g, b.outputs[0])
    for i in range(30):
        if i < 6:
            v, f = ico(4); v = v * np.array([1, .88, .46]); n = noise3(v * 1.6 + 7 * i, 5); sp = (i % 3 == 0) * np.clip(noise3(v * np.array([2, 2, 1.2]) + 5 * i, 6) - .1, 0, 1) ** 1.3; proto = [mesh(f'plt{i}', v * (1 + .24 * n + .9 * sp)[:, None], f, m, link=False)] + (proto if i else [])
        for _ in range(60):
            z = rng.uniform(-7, 2); k = (D - z) / D; a, r = rng.uniform(0, 6.28), 4.3 * math.sqrt(rng.uniform()); X = np.array([r * math.cos(a) * k, r * math.sin(a) * k, z])
            if min(np.linalg.norm(X - q) for q in pts) > .85 and np.hypot(*(X / k - WC)[:2]) > 1.5: break
        else: continue
        inst(proto[rng.integers(len(proto))], X, rng.uniform(0, 6, 3), rng.uniform(.13, .19))
    # polvere di proteine in sospensione
    v, f = ico(1); m, b = zl.material('dust', '#e88a70', rough=.5, emit='#e0604a', emit_strength=.25); g = G(m); haze(g, b.outputs[0], -2, -12)
    z = rng.uniform(-9, 3, 1400); a, r = rng.uniform(0, 6.28, 1400), 4.5 * np.sqrt(rng.uniform(size=1400)); k = (D - z) / D; X = np.stack([r * np.cos(a) * k, r * np.sin(a) * k, z], 1); X = X[np.linalg.norm(X - WC, axis=1) > 1.4]
    X = X[~((X[:, 2] > 0) & (np.hypot(X[:, 0] - WC[0], X[:, 1] - WC[1]) < 1.5))]; scatter(mesh('dust', v, f, m), X, rng.uniform(.006, .022, len(X)))
    quiet(); zl.area((-7, 7.5, 9), (0, 0, -1), 5, 1500, (1, .93, .88)); zl.area((8, -7, -5), (0, 0, -2), 6, 900, (1, .35, .25)); zl.area((-3, 9, -7), (0, 0, -3), 5, 700, (1, .5, .4))


def post(a, x, y, w): return zl.bloom(a, w, .10, .7)


if __name__ == '__main__':
    zl.main(15, build, post=post, details=[(520, 500, 240)])
