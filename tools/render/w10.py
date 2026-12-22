"""10 — Nucleo: 44 nucleoni impacchettati (rilassamento), protoni rossi e neutroni blu come sfere di vetro piene di campo in fermento;
negli interstizi la luce dello scambio di pioni. L'interno è un finto volume: rumore campionato lungo il raggio rifratto."""
import bpy, math
import numpy as np
from scipy.ndimage import map_coordinates, zoom
from mathutils import Vector
import zl
from zl import lin

D, RN = 14.0, .575
NP, NT = 20, 44
BGC = (np.array([7, 10, 24]) / 255) ** 2.2


def pack():
    rng = np.random.default_rng(1010); z = 1.98; q = (D - z) / D
    T = np.array([.60 * q, .30 * q, z]); x = rng.normal(size=(NT, 3)); x *= (2.1 * rng.uniform(.2, 1, NT) ** (1 / 3) / np.linalg.norm(x, axis=1))[:, None]; x[0] = T
    for it in range(1500):
        x *= 1 - .012 * (1 - it / 1500) - .002; x[:, :] += rng.normal(size=x.shape) * .02 * (1 - it / 1500) ** 2; d = x[:, None] - x[None]; r = np.linalg.norm(d, axis=2) + np.eye(NT) * 9
        ov = np.clip(2 * RN * .955 - r, 0, None); x += .5 * (d / r[..., None] * ov[..., None]).sum(1) * .9; x[0] = T
    # protoni e neutroni alternati il più possibile
    r = np.linalg.norm(x[:, None] - x[None], axis=2) + np.eye(NT) * 9; A = r < 2 * RN * 1.12; c = np.ones(NT); c[rng.permutation(NT)[:NT - NP]] = -1; c[0] = 1
    if (c > 0).sum() > NP: c[np.flatnonzero(c > 0)[1]] = -1
    e = lambda c: (c[:, None] * c[None] * A).sum()
    for _ in range(4000):
        i, j = rng.integers(1, NT, 2)
        if c[i] != c[j]:
            c2 = c.copy(); c2[i], c2[j] = c[j], c[i]
            if e(c2) <= e(c): c = c2
    return x, c, A


def glass(name, cols, rim, amp=1.0):
    """Sfera di vetro con interno finto-volumetrico. cols = [profondo, filamenti, cuore] in lineare."""
    m, b = zl.material(name, '#000000', rough=.10, coat=1); nt = m.node_tree; N, L = nt.nodes, nt.links
    b.inputs['Coat Roughness'].default_value = .06; b.inputs['Specular IOR Level'].default_value = .2; b.inputs['Coat IOR'].default_value = 1.38
    def math_(op, a, c=None, d=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, c, d)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L.new(v, n.inputs[i])
        return n.outputs[0]
    def vec(op, a, c=None, s=None):
        n = N.new('ShaderNodeVectorMath'); n.operation = op
        for i, v in enumerate((a, c)):
            if v is None: continue
            if isinstance(v, tuple): n.inputs[i].default_value = v
            else: L.new(v, n.inputs[i])
        if s is not None:
            if isinstance(s, (int, float)): n.inputs['Scale'].default_value = s
            else: L.new(s, n.inputs['Scale'])
        return n
    g = N.new('ShaderNodeNewGeometry'); oi = N.new('ShaderNodeObjectInfo')
    p = vec('SCALE', vec('SUBTRACT', g.outputs['Position'], oi.outputs['Location']).outputs[0], s=1 / RN).outputs[0]
    inc = vec('SCALE', g.outputs['Incoming'], s=-1).outputs[0]; rf = vec('REFRACT', inc, g.outputs['Normal']); rf.inputs['Scale'].default_value = 1 / 1.33; d = rf.outputs[0]
    sd = N.new('ShaderNodeCombineXYZ'); r = oi.outputs['Random']
    for i, k in enumerate((31.0, 77.0, 53.0)): L.new(math_('MULTIPLY', r, k), sd.inputs[i])
    acc = None
    for i, (t, wt, fr, ph) in enumerate(((.08, .55, 1.7, .0), (.30, .9, 1.25, 3.1), (.58, 1.0, 1.0, 6.7), (.95, .9, .85, 9.9))):
        q = vec('ADD', p, vec('SCALE', d, s=t).outputs[0]).outputs[0]
        tx = N.new('ShaderNodeTexNoise'); tx.inputs['Scale'].default_value = fr; tx.inputs['Detail'].default_value = 3; tx.inputs['Roughness'].default_value = .5; tx.inputs['Distortion'].default_value = 1.1
        L.new(vec('ADD', vec('ADD', q, sd.outputs[0]).outputs[0], (ph, ph * .7, -ph)).outputs[0], tx.inputs['Vector'])
        ridge = math_('SUBTRACT', 1, math_('ABSOLUTE', math_('MULTIPLY_ADD', tx.outputs[0], 2.0, -1.0)))           # creste → filamenti
        rd = vec('LENGTH', q).outputs['Value']; core = math_('MAXIMUM', math_('SUBTRACT', 1.0, rd), 0)              # più denso verso il centro
        s = math_('MULTIPLY', math_('MULTIPLY', math_('POWER', ridge, 20.0), math_('MULTIPLY_ADD', core, .9, .45)), wt)
        acc = s if acc is None else math_('ADD', acc, s)
    fil = math_('MULTIPLY', acc, .62)
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; fac = lw.outputs['Facing']
    # colore: fondo scuro → filamenti; al centro del disco resta profondo, verso il bordo si accende
    e1 = N.new('ShaderNodeMix'); e1.data_type = 'RGBA'; e1.inputs[6].default_value = (*cols[0], 1); e1.inputs[7].default_value = (*cols[1], 1); L.new(fil, e1.inputs[0]); e1.clamp_factor = False
    e1s = vec('SCALE', e1.outputs[2], s=math_('MULTIPLY_ADD', math_('POWER', fac, 2.2), 1.25, .42)).outputs[0]
    rm = vec('SCALE', rim, s=math_('MULTIPLY', math_('POWER', fac, 3.4), 1.0)).outputs[0]
    # interstizi: l'occlusione ambientale misura quanto è vicino un altro nucleone
    ao = N.new('ShaderNodeAmbientOcclusion'); ao.samples = 8; ao.inputs['Distance'].default_value = .26
    gl = math_('POWER', math_('SUBTRACT', 1, ao.outputs['AO']), 2.6); gv = vec('SCALE', (1.0, .24, .08), s=math_('MULTIPLY', gl, .55)).outputs[0]
    tot = vec('ADD', vec('ADD', e1s, rm).outputs[0], gv).outputs[0]
    sz = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Position'], sz.inputs[0]); dp = N.new('ShaderNodeMapRange'); dp.inputs[1].default_value = -1.6; dp.inputs[2].default_value = 1.9; dp.inputs[3].default_value = .28; dp.inputs[4].default_value = 1.12; L.new(sz.outputs[2], dp.inputs[0])
    tot = vec('SCALE', tot, s=dp.outputs[0]).outputs[0]
    L.new(tot, b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = amp
    bt = N.new('ShaderNodeTexNoise'); bt.inputs['Scale'].default_value = 5; bt.inputs['Detail'].default_value = 3; L.new(p, bt.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .06; bp.inputs['Distance'].default_value = .05; L.new(bt.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Coat Normal'])
    return m


def glow_mat():
    m = bpy.data.materials.new('pioni'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; a = N.new('ShaderNodeMath'); a.operation = 'SUBTRACT'; a.inputs[0].default_value = 1; L.new(lw.outputs['Facing'], a.inputs[1])
    pw = N.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 4.5; L.new(a.outputs[0], pw.inputs[0]); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; mu.inputs[1].default_value = .26; L.new(pw.outputs[0], mu.inputs[0])
    oi = N.new('ShaderNodeObjectInfo'); e = N.new('ShaderNodeEmission'); L.new(oi.outputs['Color'], e.inputs[0]); L.new(mu.outputs[0], e.inputs[1])
    t = N.new('ShaderNodeBsdfTransparent'); ad = N.new('ShaderNodeAddShader'); L.new(e.outputs[0], ad.inputs[0]); L.new(t.outputs[0], ad.inputs[1]); o = N.new('ShaderNodeOutputMaterial'); L.new(ad.outputs[0], o.inputs[0]); return m


def build():
    s = zl.reset(10); s.cycles.max_bounces = 3; s.cycles.adaptive_threshold = .05; zl.world_color((.01, .015, .05, 1), .4); col = s.collection
    x, c, A = pack(); rng = np.random.default_rng(3)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1); o = bpy.context.object; me = o.data; bpy.data.objects.remove(o)
    for p in me.polygons: p.use_smooth = True
    prot = me.copy(); neut = me.copy()
    prot.materials.append(glass('protone', [(.10, .0030, .0040), (1.15, .070, .022)], (.80, .055, .030)))
    neut.materials.append(glass('neutrone', [(.0030, .014, .085), (.022, .22, 1.15)], (.035, .20, .95)))
    for i in range(NT):
        o = bpy.data.objects.new('n', prot if c[i] > 0 else neut); col.objects.link(o); o.location = x[i]; o.scale = (RN,) * 3
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1); o = bpy.context.object; gm = o.data; bpy.data.objects.remove(o); gm.materials.append(glow_mat())
    for p in gm.polygons: p.use_smooth = True
    for i in range(NT):
        for j in range(i):
            if A[i, j]:
                mid = (x[i] + x[j]) / 2
                if mid[2] < -.4: continue
                o = bpy.data.objects.new('g', gm); col.objects.link(o); o.location = mid; o.scale = (rng.uniform(.26, .36),) * 3
                o.color = (1.0, .20, .045, 1) if c[i] == c[j] else (.90, .13, .20, 1)
                o.visible_shadow = False; o.visible_diffuse = False
    k = zl.area((-6, 7, 8), (0, 0, 0), 6.5, 800, (1, .95, .9)); k.visible_glossy = False        # il riflesso lo dà la finestra sfumata qui sotto
    # ambiente sfumato: riflessi larghi e morbidi (blu in basso a destra, ambra da sinistra)
    nt = s.world.node_tree; N, L = nt.nodes, nt.links; bg = N['Background']; tc = N.new('ShaderNodeTexCoord'); n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.1; n.inputs['Detail'].default_value = 2; L.new(tc.outputs['Generated'], n.inputs[0])
    cr = N.new('ShaderNodeValToRGB'); e = cr.color_ramp; e.elements[0].position = .38; e.elements[0].color = (.004, .006, .02, 1); e.elements[1].position = .70; e.elements[1].color = (.30, .38, .75, 1); k = e.elements.new(.56); k.color = (.05, .06, .20, 1)
    L.new(n.outputs[0], cr.inputs[0]); 
    v = Vector((-.64, .68, .36)).normalized(); dt = N.new('ShaderNodeVectorMath'); dt.operation = 'DOT_PRODUCT'; dt.inputs[1].default_value = v; L.new(tc.outputs['Generated'], dt.inputs[0])
    mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHERSTEP'; mr.inputs[1].default_value = .86; mr.inputs[2].default_value = 1.0; mr.inputs[4].default_value = 17; L.new(dt.outputs['Value'], mr.inputs[0])
    mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'ADD'; mx.inputs[0].default_value = 1; wc = N.new('ShaderNodeVectorMath'); wc.operation = 'SCALE'; wc.inputs[0].default_value = (1, .95, .92); L.new(mr.outputs[0], wc.inputs['Scale'])
    d2 = N.new('ShaderNodeVectorMath'); d2.operation = 'DOT_PRODUCT'; d2.inputs[1].default_value = Vector((.80, -.60, -.05)).normalized(); L.new(tc.outputs['Generated'], d2.inputs[0])
    m2 = N.new('ShaderNodeMapRange'); m2.interpolation_type = 'SMOOTHERSTEP'; m2.inputs[1].default_value = .55; m2.inputs[2].default_value = 1; m2.inputs[4].default_value = 2.6; L.new(d2.outputs['Value'], m2.inputs[0])
    c2 = N.new('ShaderNodeVectorMath'); c2.operation = 'SCALE'; c2.inputs[0].default_value = (.45, .6, 1.0); L.new(m2.outputs[0], c2.inputs['Scale']); ad = N.new('ShaderNodeVectorMath'); L.new(wc.outputs[0], ad.inputs[0]); L.new(c2.outputs[0], ad.inputs[1])
    L.new(cr.outputs[0], mx.inputs[6]); L.new(ad.outputs[0], mx.inputs[7]); L.new(mx.outputs[2], bg.inputs[0])
    lp = N.new('ShaderNodeLightPath'); m = N.new('ShaderNodeMath'); m.operation = 'MULTIPLY_ADD'; m.inputs[1].default_value = -1.2; m.inputs[2].default_value = 1.2; L.new(lp.outputs['Is Camera Ray'], m.inputs[0]); L.new(m.outputs[0], bg.inputs[1])


_v = None
def tex3(p, scale, off):
    """Rumore 3D periodico a legge di potenza."""
    global _v
    n = 96
    if _v is None:
        f = np.fft.fftfreq(n); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2); k[0, 0, 0] = 1
        s = np.fft.rfftn(np.random.default_rng(12).normal(size=(n, n, n))) * k ** -2.4 * (k > 1.5 / n); a = np.fft.irfftn(s, (n, n, n), axes=(0, 1, 2)); _v = (a / a.std()).astype(np.float32)
    return map_coordinates(_v, [np.mod((np.asarray(c, np.float32) * scale + off * (i + 1.7)) * n, n).ravel() for i, c in enumerate(p)], order=1, mode='grid-wrap').reshape(np.shape(p[0]))


def post(a, x, y, w):
    """Campo di pioni attorno al nucleo: veli luminosi e particelle virtuali, dietro la sagoma dei nucleoni."""
    px = a.shape[0]; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid((x + g * w - 500) / 100, -(y + g * w - 500) / 100); R = np.hypot(X, Y); u = px / w * 100
    P, _, _ = pack(); q = D / (D - P[:, 2]); inside = np.zeros((px, px)); near = np.full((px, px), 9.)
    for i in range(NT):
        dd = np.hypot(X - P[i, 0] * q[i], Y - P[i, 1] * q[i]) - RN * q[i]; near = np.minimum(near, dd)
    inside = 1 - zl.smooth(-.012, .012, near)
    env = np.exp(-np.clip(near, 0, None) / .55) * (1 - zl.smooth(3.0, 4.0, R))
    n = min(px, 700); gn = (np.arange(n) + .5) / n - .5; Xn, Yn = np.meshgrid((x + gn * w - 500) / 100, -(y + gn * w - 500) / 100); veil = np.zeros((n, n)); hue = np.zeros((n, n))       # veli morbidi: bastano 700 px
    for z in np.linspace(.4, -2.4, 26):
        Z = np.full_like(Xn, z); a1 = tex3((Xn, Yn, Z), .13, .1); a2 = tex3((Xn, Yn, Z), .13, .47); p3 = (Xn + .55 * a1, Yn + .55 * a2, Z + .4 * (a1 - a2))
        big = tex3(p3, .24, .23); mid = tex3((p3[0] + .12 * big, p3[1] - .12 * big, p3[2]), .62, .61); fin = tex3((p3[0] + .05 * mid, p3[1] + .05 * mid, p3[2]), 1.7, .9)
        d = zl.smooth(.0, 1.7, .60 * big + .34 * mid + .16 * fin) ** 1.3 + .10 * np.exp(-np.abs(mid + .5 * big) * 7); veil += d / 8; hue += d / 8 * zl.smooth(-.5, .7, a2 + .4 * a1)
    if n < px: veil, hue = zoom(veil, px / n, order=2), zoom(hue, px / n, order=2)
    l = np.clip(zl.bloom(a, w, .13, .60, (4, 14, 44)), 0, 1) ** 2.2; h = (hue / (veil + 1e-6))[..., None]
    out = (veil * env * (1 - inside))[..., None] * (np.array([.07, .17, 1.0]) * h + np.array([.70, .09, .30]) * (1 - h)) * .42
    rng = np.random.default_rng(77); m = 2600; an = rng.uniform(0, 2 * np.pi, m); ra = 1.9 + rng.gamma(1.6, .42, m); br = rng.power(.22, m); tn = rng.uniform(size=m); lay = np.zeros_like(l)
    for cx, cy, b, t in zip((ra * np.cos(an) - X[0, 0]) * u, (Y[0, 0] - ra * np.sin(an)) * u, br, tn):
        s = max(.5, (.0035 + .008 * b + (.02 if t > .985 else 0)) * u); r = int(3 * s + 2); x0, x1, y0, y1 = int(max(cx - r, 0)), int(min(cx + r, px)), int(max(cy - r, 0)), int(min(cy + r, px))
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + .5; lay[y0:y1, x0:x1] += ((.03 + .8 * b ** 3) * (.35 if t > .985 else 1) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))[..., None] * (np.array([.35, .55, 1.2]) if t < .55 or t > .985 else np.array([1.2, .38, .25]))
    l += out + lay * ((1 - inside) * (1 - zl.smooth(3.2, 4.1, R)))[..., None] + BGC * (1 - inside * .7)[..., None]
    return np.clip(l, 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(10, build, details=[(560, 470, 240)], persp=D, post=post)
