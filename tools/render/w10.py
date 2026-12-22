"""10 — Nucleo: 44 nucleoni impacchettati (rilassamento), protoni rossi e neutroni blu come sfere di vetro piene di campo in fermento;
negli interstizi la luce dello scambio di pioni. L'interno è un finto volume: rumore campionato lungo il raggio rifratto."""
import bpy, math
import numpy as np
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
    b.inputs['Coat Roughness'].default_value = .04; b.inputs['Specular IOR Level'].default_value = .35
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
    for i, (t, wt, fr, ph) in enumerate(((.10, .85, 2.5, .0), (.34, 1.0, 1.9, 3.1), (.62, .85, 1.6, 6.7), (.95, .7, 1.35, 9.9))):
        q = vec('ADD', p, vec('SCALE', d, s=t).outputs[0]).outputs[0]
        tx = N.new('ShaderNodeTexNoise'); tx.inputs['Scale'].default_value = fr; tx.inputs['Detail'].default_value = 4; tx.inputs['Roughness'].default_value = .55; tx.inputs['Distortion'].default_value = .9
        L.new(vec('ADD', vec('ADD', q, sd.outputs[0]).outputs[0], (ph, ph * .7, -ph)).outputs[0], tx.inputs['Vector'])
        ridge = math_('SUBTRACT', 1, math_('ABSOLUTE', math_('MULTIPLY_ADD', tx.outputs[0], 2.0, -1.0)))           # creste → filamenti
        rd = vec('LENGTH', q).outputs['Value']; core = math_('MAXIMUM', math_('SUBTRACT', 1.0, rd), 0)              # più denso verso il centro
        s = math_('MULTIPLY', math_('POWER', ridge, 13.0), wt)
        acc = s if acc is None else math_('ADD', acc, s)
    fil = math_('MULTIPLY', acc, .34)
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; fac = lw.outputs['Facing']
    # colore: fondo scuro → filamenti; al centro del disco resta profondo, verso il bordo si accende
    e1 = N.new('ShaderNodeMix'); e1.data_type = 'RGBA'; e1.inputs[6].default_value = (*cols[0], 1); e1.inputs[7].default_value = (*cols[1], 1); L.new(fil, e1.inputs[0]); e1.clamp_factor = False
    e1s = vec('SCALE', e1.outputs[2], s=math_('MULTIPLY_ADD', math_('POWER', fac, 1.8), 1.3, .30)).outputs[0]
    rm = vec('SCALE', rim, s=math_('MULTIPLY', math_('POWER', fac, 3.4), 1.0)).outputs[0]
    # interstizi: l'occlusione ambientale misura quanto è vicino un altro nucleone
    ao = N.new('ShaderNodeAmbientOcclusion'); ao.samples = 8; ao.inputs['Distance'].default_value = .26
    gl = math_('POWER', math_('SUBTRACT', 1, ao.outputs['AO']), 2.6); gv = vec('SCALE', (1.0, .34, .16), s=math_('MULTIPLY', gl, .55)).outputs[0]
    tot = vec('ADD', vec('ADD', e1s, rm).outputs[0], gv).outputs[0]
    L.new(tot, b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = amp
    bt = N.new('ShaderNodeTexNoise'); bt.inputs['Scale'].default_value = 5; bt.inputs['Detail'].default_value = 3; L.new(p, bt.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .06; bp.inputs['Distance'].default_value = .05; L.new(bt.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Coat Normal'])
    return m


def glow_mat():
    m = bpy.data.materials.new('pioni'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes, nt.links
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; a = N.new('ShaderNodeMath'); a.operation = 'SUBTRACT'; a.inputs[0].default_value = 1; L.new(lw.outputs['Facing'], a.inputs[1])
    pw = N.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3; L.new(a.outputs[0], pw.inputs[0]); mu = N.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; mu.inputs[1].default_value = .30; L.new(pw.outputs[0], mu.inputs[0])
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
                o.color = (1.0, .30, .10, 1) if c[i] == c[j] else (.95, .26, .34, 1)
                o.visible_shadow = False; o.visible_diffuse = False
    for a in (zl.area((-6, 7, 8), (0, 0, 0), 5, 620, (1, .95, .9)), zl.area((7, -4, 0), (0, 0, 0), 6, 420, (.35, .5, 1)), zl.area((-7, -5, -2), (0, 0, 0), 5, 260, (1, .4, .3)), zl.area((3, 9, -1), (0, 0, 0), 5, 300, (.6, .7, 1))):
        a.data.shape = 'DISK'


def post(a, x, y, w):
    px = a.shape[0]; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(x + g * w - 500, y + g * w - 500); R = np.hypot(X, Y)
    l = np.clip(zl.bloom(a, w, .14, .60, (4, 14, 44)), 0, 1) ** 2.2
    l += BGC + (.05 * np.exp(-(R / 190) ** 2))[..., None] * np.array([.25, .3, 1.]) * (1 - l.max(2, keepdims=True))
    return np.clip(l, 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(10, build, details=[(560, 470, 240)], persp=D, post=post)
