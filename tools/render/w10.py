"""10 — Nucleo: 44 nucleoni impacchettati (rilassamento), protoni rossi e neutroni blu come sfere di vetro piene di campo in fermento;
negli interstizi la luce dello scambio di pioni. L'interno è un finto volume: rumore campionato lungo il raggio rifratto."""
import bpy
import numpy as np
from scipy.ndimage import map_coordinates
from mathutils import Vector
import zl
from zl import lin

D, RN = 14.0, .575
NP, NT = 20, 44
BGC = (np.array([7, 10, 24]) / 255) ** 2.2
LV = np.array([-.64, .68, .36]) / np.linalg.norm([-.64, .68, .36])      # direzione della luce principale (in alto a sinistra)


def blockers(x, n=3):
    """Per ogni nucleone, i vicini che possono coprire la luce vista riflessa sulla sua superficie (lontanissimi se non ce ne sono)."""
    out = np.full((NT, n, 3), 90.); vis = np.ones(NT)
    for i in range(NT):
        h = LV + (np.array([0, 0, D]) - x[i]) / np.linalg.norm(np.array([0, 0, D]) - x[i]); p = x[i] + RN * h / np.linalg.norm(h)
        t = (x - p) @ LV; d = np.linalg.norm(x - p - np.clip(t, 0, None)[:, None] * LV, axis=1); d[i] = 9; k = [j for j in np.argsort(d)[:n] if d[j] < RN * 1.9 and t[j] > 0]
        out[i, :len(k)] = x[k]; m = [(d[j] - RN + .25) / .5 for j in k]; vis[i] = .02 + .98 * np.prod([v * v * (3 - 2 * v) for v in np.clip(m, 0, 1)]) ** 2
    return out, vis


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


def glass(name, cols, rim, tint, amp=1.0):
    """Sfera di vetro con interno finto-volumetrico. cols = [profondo, filamenti, nodi caldi] in lineare.
    Il riflesso della luce è calcolato qui (nocciolo caldo + lunga sfumatura, coperto dolcemente dai vicini), senza rumore."""
    m, b = zl.material(name, '#000000', rough=.16, coat=1); nt = m.node_tree; N, L = nt.nodes, nt.links
    b.inputs['Coat Roughness'].default_value = .14; b.inputs['Specular IOR Level'].default_value = .2; b.inputs['Coat IOR'].default_value = 1.38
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
    for t, wt, fr, ph, pw in ((.08, .55, 1.7, .0, 20.0), (.20, .30, 3.6, 5.3, 26.0), (.30, .9, 1.25, 3.1, 22.0), (.58, 1.0, 1.0, 6.7, 22.0), (.80, .34, 2.9, 8.1, 24.0), (.95, .85, .85, 9.9, 18.0)):
        q = vec('ADD', p, vec('SCALE', d, s=t).outputs[0]).outputs[0]
        tx = N.new('ShaderNodeTexNoise'); tx.inputs['Scale'].default_value = fr; tx.inputs['Detail'].default_value = 3; tx.inputs['Roughness'].default_value = .5; tx.inputs['Distortion'].default_value = 1.1
        L.new(vec('ADD', vec('ADD', q, sd.outputs[0]).outputs[0], (ph, ph * .7, -ph)).outputs[0], tx.inputs['Vector'])
        ridge = math_('SUBTRACT', 1, math_('ABSOLUTE', math_('MULTIPLY_ADD', tx.outputs[0], 2.0, -1.0)))           # creste → filamenti
        rd = vec('LENGTH', q).outputs['Value']; core = math_('MAXIMUM', math_('SUBTRACT', 1.0, rd), 0)              # più denso verso il centro
        s = math_('MULTIPLY', math_('MULTIPLY', math_('ADD', math_('MULTIPLY', math_('POWER', ridge, pw), .82), math_('MULTIPLY', math_('POWER', ridge, pw * 6), .55)), math_('MULTIPLY_ADD', core, .9, .45)), wt)
        acc = s if acc is None else math_('ADD', acc, s)
    fil = math_('MULTIPLY', acc, .62)
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; fac = lw.outputs['Facing']
    # colore: fondo scuro → filamenti; al centro del disco resta profondo, verso il bordo si accende
    e1 = N.new('ShaderNodeMix'); e1.data_type = 'RGBA'; e1.inputs[6].default_value = (*cols[0], 1); e1.inputs[7].default_value = (*cols[1], 1); L.new(fil, e1.inputs[0]); e1.clamp_factor = False
    e1s = vec('SCALE', e1.outputs[2], s=math_('MULTIPLY_ADD', math_('POWER', fac, 2.2), 1.25, .42)).outputs[0]
    rm = vec('SCALE', rim, s=math_('MULTIPLY', math_('POWER', fac, 3.4), 1.0)).outputs[0]
    # interstizi: l'occlusione ambientale misura quanto è vicino un altro nucleone
    ao = N.new('ShaderNodeAmbientOcclusion'); ao.samples = 4; ao.inputs['Distance'].default_value = .26
    gl = math_('POWER', math_('SUBTRACT', 1, ao.outputs['AO']), 2.6); gv = vec('SCALE', (1.0, .24, .08), s=math_('MULTIPLY', gl, math_('MULTIPLY_ADD', fil, .75, .16))).outputs[0]
    hot = vec('SCALE', cols[2], s=math_('MULTIPLY', math_('POWER', math_('MINIMUM', fil, 1.4), 4.0), .13)).outputs[0]                    # dove i filamenti si incrociano la luce è più calda
    # luce raccolta sul fondo della sfera, dal lato opposto alla lampada (come in una biglia di vetro)
    tb = math_('MULTIPLY', vec('DOT_PRODUCT', p, d).outputs['Value'], -2.0); ex = vec('ADD', p, vec('SCALE', d, s=tb).outputs[0]).outputs[0]
    ca = math_('MAXIMUM', vec('DOT_PRODUCT', ex, tuple(-LV)).outputs['Value'], 0); cau = math_('MULTIPLY_ADD', math_('POWER', ca, 9.0), .40, math_('MULTIPLY', math_('POWER', ca, 60.0), .7))
    cg = vec('SCALE', cols[1], s=math_('MULTIPLY', cau, math_('MULTIPLY_ADD', fil, .8, .25))).outputs[0]
    tot = vec('ADD', vec('ADD', vec('ADD', e1s, rm).outputs[0], gv).outputs[0], vec('ADD', hot, cg).outputs[0]).outputs[0]
    sz = N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Position'], sz.inputs[0]); dp = N.new('ShaderNodeMapRange'); dp.inputs[1].default_value = -1.6; dp.inputs[2].default_value = 1.9; dp.inputs[3].default_value = .28; dp.inputs[4].default_value = 1.12; L.new(sz.outputs[2], dp.inputs[0])
    tot = vec('SCALE', tot, s=dp.outputs[0]).outputs[0]
    bt = N.new('ShaderNodeTexNoise'); bt.inputs['Scale'].default_value = 2.2; bt.inputs['Detail'].default_value = 1; L.new(p, bt.inputs['Vector'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .03; bp.inputs['Distance'].default_value = .05; L.new(bt.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Coat Normal'])
    # riflesso della lampada: direzione riflessa · direzione della luce
    r1 = math_('FRACT', math_('MULTIPLY', r, 17.3)); r2 = math_('FRACT', math_('MULTIPLY', r, 41.7))                    # ogni sfera ha il suo lucido e la sua intensità
    rl = vec('NORMALIZE', vec('REFLECT', inc, bp.outputs[0]).outputs[0]).outputs[0]; c1 = math_('SUBTRACT', 1.0, vec('DOT_PRODUCT', rl, tuple(LV)).outputs['Value'])
    ga = lambda k, a: math_('MULTIPLY', math_('EXPONENT', math_('MULTIPLY', c1, k)), a)
    kc = math_('MULTIPLY_ADD', r1, -90.0, -110.0)
    hl = math_('ADD', math_('MULTIPLY', math_('EXPONENT', math_('MULTIPLY', c1, kc)), 9.0), math_('ADD', ga(-45.0, .90), math_('ADD', ga(-15.0, .16), ga(-5.0, .03))))
    for i in range(3):                                                                                                                       # vicini davanti alla luce: penombra larga
        at = N.new('ShaderNodeAttribute'); at.attribute_type = 'OBJECT'; at.attribute_name = f'b{i}'; v = vec('SUBTRACT', at.outputs['Vector'], g.outputs['Position']).outputs[0]
        t = math_('MAXIMUM', vec('DOT_PRODUCT', v, rl).outputs['Value'], 0); ds = vec('LENGTH', vec('SUBTRACT', v, vec('SCALE', rl, s=t).outputs[0]).outputs[0]).outputs['Value']
        w = math_('MULTIPLY_ADD', t, .22, .08); q = N.new('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHERSTEP'; L.new(ds, q.inputs[0]); L.new(math_('SUBTRACT', RN, w), q.inputs[1]); L.new(math_('ADD', w, RN), q.inputs[2])
        hl = math_('MULTIPLY', hl, q.outputs[0])
    hl = math_('MULTIPLY', hl, math_('MULTIPLY_ADD', r2, .9, .45))
    at = N.new('ShaderNodeAttribute'); at.attribute_type = 'OBJECT'; at.attribute_name = 'vis'; hl = math_('MULTIPLY', hl, at.outputs['Fac'])
    hc = N.new('ShaderNodeMix'); hc.data_type = 'RGBA'; hc.inputs[6].default_value = (*tint, 1); hc.inputs[7].default_value = (1.0, .955, .90, 1); L.new(math_('MULTIPLY', hl, .30), hc.inputs[0])       # la sfumatura prende il colore del vetro, il nocciolo resta bianco
    tot = vec('ADD', tot, vec('SCALE', hc.outputs[2], s=hl).outputs[0]).outputs[0]
    L.new(tot, b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = amp
    return m


def build():
    s = zl.reset(10); s.cycles.max_bounces = 2; s.render.use_persistent_data = False; s.cycles.adaptive_threshold = .05; zl.world_color((.01, .015, .05, 1), .4); col = s.collection
    x, c, A = pack(); B, vis = blockers(x)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1); o = bpy.context.object; me = o.data; bpy.data.objects.remove(o)
    for p in me.polygons: p.use_smooth = True
    prot = me.copy(); neut = me.copy()
    prot.materials.append(glass('protone', [(.10, .0030, .0040), (1.15, .070, .022), (1.0, .42, .10)], (.80, .055, .030), (1.0, .42, .30)))
    neut.materials.append(glass('neutrone', [(.0030, .014, .085), (.022, .22, 1.15), (.16, .62, 1.0)], (.035, .20, .95), (.36, .64, 1.0)))
    for i in range(NT):
        o = bpy.data.objects.new('n', prot if c[i] > 0 else neut); col.objects.link(o); o.location = x[i]; o.scale = (RN,) * 3
        for k in range(3): o[f'b{k}'] = [float(v) for v in B[i, k]]
        o['vis'] = float(vis[i])
    # ambiente sfumato: riflessi larghi e morbidi (blu in basso a destra, ambra da sinistra)
    nt = s.world.node_tree; N, L = nt.nodes, nt.links; bg = N['Background']; tc = N.new('ShaderNodeTexCoord'); n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.1; n.inputs['Detail'].default_value = 2; L.new(tc.outputs['Generated'], n.inputs[0])
    cr = N.new('ShaderNodeValToRGB'); e = cr.color_ramp; e.elements[0].position = .38; e.elements[0].color = (.004, .006, .02, 1); e.elements[1].position = .70; e.elements[1].color = (.18, .24, .50, 1); k = e.elements.new(.56); k.color = (.05, .06, .20, 1)
    L.new(n.outputs[0], cr.inputs[0]); 
    mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'ADD'; mx.inputs[0].default_value = 1
    d2 = N.new('ShaderNodeVectorMath'); d2.operation = 'DOT_PRODUCT'; d2.inputs[1].default_value = Vector((.80, -.60, -.05)).normalized(); L.new(tc.outputs['Generated'], d2.inputs[0])
    m2 = N.new('ShaderNodeMapRange'); m2.interpolation_type = 'SMOOTHERSTEP'; m2.inputs[1].default_value = .35; m2.inputs[2].default_value = 1; m2.inputs[4].default_value = .5; L.new(d2.outputs['Value'], m2.inputs[0])
    c2 = N.new('ShaderNodeVectorMath'); c2.operation = 'SCALE'; c2.inputs[0].default_value = (.45, .6, 1.0); L.new(m2.outputs[0], c2.inputs['Scale'])
    L.new(cr.outputs[0], mx.inputs[6]); L.new(c2.outputs[0], mx.inputs[7]); L.new(mx.outputs[2], bg.inputs[0])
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


def pions(px, x, y, w, r0, r1):
    """Luce dello scambio di pioni nei punti di contatto: nuvolette gaussiane integrate lungo lo sguardo fino alla prima superficie (nessun taglio).
    Righe r0..r1 dell'immagine di px pixel."""
    from scipy.special import erf
    X, c, A = _P; rng = np.random.default_rng(3); ss = 2; n = px * ss; u = n / w * 100; ox, oy = (x - w / 2 - 500) / 100, -(y - w / 2 - 500) / 100; T = 640 * ss; y0, y1 = r0 * ss, r1 * ss; out = np.zeros((r1 - r0, px, 3), np.float32)
    pr = [((X[i] + X[j]) / 2, rng.uniform(.10, .16), rng.uniform(.8, 1.7), (1.0, .17, .03) if c[i] == c[j] else (.95, .11, .13)) for i in range(NT) for j in range(i) if A[i, j]]
    for x0 in range(0, n, T):
        x1 = min(x0 + T, n); f32 = lambda v: np.asarray(v, np.float32)
        def cut(cn, r):
            q = D / (D - cn[2]); b = [v * u for v in (cn[0] * q - r - ox, cn[0] * q + r - ox, oy - cn[1] * q - r, oy - cn[1] * q + r)]; s = slice(max(int(b[2]), y0), min(int(b[3]) + 2, y1)), slice(max(int(b[0]), x0), min(int(b[1]) + 2, x1))
            if s[0].stop <= s[0].start or s[1].stop <= s[1].start: return None
            dx, dy = f32((np.arange(s[1].start, s[1].stop) + .5) / u + ox)[None], f32(oy - (np.arange(s[0].start, s[0].stop) + .5) / u)[:, None]; ln = np.sqrt(dx * dx + dy * dy + np.float32(D * D))
            tc = (np.float32(cn[0]) * dx + np.float32(cn[1]) * dy + np.float32((D - cn[2]) * D)) / ln                              # distanza² dalla retta: calcolata sul piano del centro (precisa anche in float32)
            t = np.float32(1 - cn[2] / D); ex, ey = dx * t - np.float32(cn[0]), dy * t - np.float32(cn[1]); al = (ex * dx + ey * dy) / ln
            return (slice(s[0].start - y0, s[0].stop - y0), slice(s[1].start - x0, s[1].stop - x0)), tc, ex * ex + ey * ey - al * al
        th = np.full((y1 - y0, x1 - x0), 99., np.float32); g = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        for cn in X:
            k = cut(cn, RN * 1.25)
            if k: th[k[0]] = np.minimum(th[k[0]], np.where(k[2] < RN * RN, k[1] - np.sqrt(np.clip(RN * RN - k[2], 0, None)), np.float32(99)))
        for cn, s, b, cl in pr:
            k = cut(cn, s * 4.2)
            if k: g[k[0]] += f32(b * np.exp(-k[2] / (2 * s * s)) * .5 * (1 + erf((th[k[0]] - k[1]) / (1.414 * s))))[..., None] * np.float32(cl)
        h, k = r1 - r0, (x1 - x0) // ss; g = g.reshape(h, ss, k, ss, 3).mean((1, 3)); q = np.minimum(th[::ss, ::ss], D + 1) / np.float32(D)
        dx, dy = np.meshgrid(f32((np.arange(k) * ss + x0 + 1) / u + ox), f32(oy - (np.arange(h) * ss + y0 + 1) / u)); p = (dx * q, dy * q, D - D * q)            # il campo ribolle: bagliore a veli
        n1 = tex3(p, .22, .37); n2 = tex3((p[0] + .10 * n1, p[1] - .10 * n1, p[2]), .75, .81); out[:, x0 // ss:x1 // ss] = g * np.exp(.38 * n1 + .28 * n2 - .1)[..., None]
    return out


_P = None
def post(a, x, y, w):
    """Campo di pioni attorno al nucleo: veli luminosi e particelle virtuali, dietro la sagoma dei nucleoni. Lavora a strisce: a 5200 px basta poca memoria."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    global _P; _P = _P or pack(); P = _P[0]; q = D / (D - P[:, 2]); a = np.asarray(a, np.float32); px = a.shape[0]; u = px / w * 100; H = 640
    gx = (((np.arange(px) + .5) / px - .5) * w + x - 500).astype(np.float32) / 100; gy = -(((np.arange(px) + .5) / px - .5) * w + y - 500).astype(np.float32) / 100
    def up(m, r0, r1):                                                                       # righe r0..r1 di una mappa a bassa risoluzione, ingrandita a px
        k = m.shape[0] / px; return np.asarray(Image.fromarray(m.astype(np.float32), 'F').resize((px, r1 - r0), Image.BICUBIC, box=(0, r0 * k, m.shape[1], r1 * k)))
    # veli morbidi: bastano 700 px
    n = min(px, 700); gn = (np.arange(n) + .5) / n - .5; Xn, Yn = np.meshgrid((x + gn * w - 500) / 100, -(y + gn * w - 500) / 100); veil = np.zeros((n, n)); hue = np.zeros((n, n))
    for z in np.linspace(.4, -2.4, 26):
        Z = np.full_like(Xn, z); a1 = tex3((Xn, Yn, Z), .13, .1); a2 = tex3((Xn, Yn, Z), .13, .47); p3 = (Xn + .55 * a1, Yn + .55 * a2, Z + .4 * (a1 - a2))
        big = tex3(p3, .24, .23); mid = tex3((p3[0] + .12 * big, p3[1] - .12 * big, p3[2]), .62, .61); fin = tex3((p3[0] + .05 * mid, p3[1] + .05 * mid, p3[2]), 1.7, .9)
        d = zl.smooth(.0, 1.7, .60 * big + .34 * mid + .16 * fin) ** 1.3 + .10 * np.exp(-np.abs(mid + .5 * big) * 7); veil += d / 8; hue += d / 8 * zl.smooth(-.5, .7, a2 + .4 * a1)
    # alone attorno alle luci (come zl.bloom, ma calcolato a risoluzione ridotta)
    f = 4 if px % 4 == 0 and px > 2600 else 2 if px % 2 == 0 and px > 1300 else 1; hi = np.zeros((px // f, px // f, 3), np.float32); t0 = .60 ** 2.2
    for r in range(0, px, H):
        l = np.clip(a[r:r + H], 0, 1) ** 2.2; v = l * np.clip((l.max(2, keepdims=True) - t0) / (1 - t0), 0, 1); hi[r // f:(r + len(v)) // f] = v.reshape(len(v) // f, f, px // f, f, 3).mean((1, 3))
    glo = [sum(gaussian_filter(hi[..., k], s * px / w / f, truncate=3) for s in (4, 14, 44)) * (.13 * 4 / 3) for k in range(3)]; del hi
    rng = np.random.default_rng(77); m = 2600; an = rng.uniform(0, 2 * np.pi, m); ra = 1.9 + rng.gamma(1.6, .42, m); br = rng.power(.22, m); tn = rng.uniform(size=m)
    pt = list(zip((ra * np.cos(an) - gx[0]) * u, (gy[0] - ra * np.sin(an)) * u, br, tn)); res = np.zeros((px, px, 3), np.float32)
    for r0 in range(0, px, H):
        r1 = min(r0 + H, px); X, Y = np.meshgrid(gx, gy[r0:r1]); R = np.hypot(X, Y); near = np.full(X.shape, 9., np.float32)
        for i in range(NT): near = np.minimum(near, np.hypot(X - np.float32(P[i, 0] * q[i]), Y - np.float32(P[i, 1] * q[i])) - np.float32(RN * q[i]))
        out = zl.smooth(-.012, .012, near); env = np.exp(-np.clip(near, 0, None) / np.float32(.55)) * (1 - zl.smooth(3.0, 4.0, R))        # out = 1 fuori dalle sfere
        l = np.clip(a[r0:r1], 0, 1) ** 2.2 + np.stack([up(g, r0, r1) for g in glo], -1); np.clip(l, 0, 1, l); vl, hu = up(veil, r0, r1), up(hue, r0, r1); h = np.clip(hu / (vl + 1e-6), 0, 1)[..., None]
        l += (vl * env * out)[..., None] * (np.float32([.07, .17, 1.0]) * h + np.float32([.70, .09, .30]) * (1 - h)) * np.float32(.42); lay = np.zeros_like(l)
        for cx, cy, b, t in pt:
            s = max(.5, (.0035 + .008 * b + (.02 if t > .985 else 0)) * u); r = int(3 * s + 2); x0, x1, y0, y1 = int(max(cx - r, 0)), int(min(cx + r, px)), int(max(cy - r, r0)), int(min(cy + r, r1))
            if x1 <= x0 or y1 <= y0: continue
            yy, xx = np.mgrid[y0:y1, x0:x1] + .5; lay[y0 - r0:y1 - r0, x0:x1] += (((.03 + .8 * b ** 3) * (.35 if t > .985 else 1) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))[..., None] * (np.array([.35, .55, 1.2]) if t < .55 or t > .985 else np.array([1.2, .38, .25]))).astype(np.float32)
        l += lay * (out * (1 - zl.smooth(3.2, 4.1, R)))[..., None] + np.float32(BGC) * (.3 + .7 * out)[..., None]
        l = 1 - (1 - np.clip(l, 0, 1)) * np.exp(np.float32(-.48) * pions(px, x, y, w, r0, r1)); res[r0:r1] = l ** np.float32(1 / 2.2)
    return res


if __name__ == '__main__':
    zl.main(10, build, details=[(560, 470, 240)], persp=D, post=post, spp=(28, 24, 30))
