"""3 — Terra: vere immagini NASA (Blue Marble, rilievo, nuvole) su una sfera, con atmosfera."""
import bpy, math, os
import zl
from zl import P, lin
R = 2.35


def tex(nt, f, vec, color=False):
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(zl.TEX, f), check_existing=True)
    t.interpolation = 'Cubic'
    if not color: t.image.colorspace_settings.name = 'Non-Color'
    nt.links.new(vec, t.inputs[0]); return t


def sphere(r, name):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=r); o = bpy.context.object; o.name = name
    bpy.ops.object.shade_smooth(); return o


def build():
    zl.reset(3); s = bpy.context.scene; zl.world_color('#000000', 0)
    lat, lon = 31, -11     # punto della Terra rivolto verso la camera
    def orient(o): o.rotation_euler = (math.radians(lat - 90), 0, 0); o.rotation_mode = 'XYZ'
    # --- superficie
    e = sphere(R, 'Earth'); orient(e)
    m, b = zl.material('earth', rough=.75); nt = m.node_tree; N, L = nt.nodes, nt.links
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (.25 + lon / 360, 0, 0); L.new(tc.outputs['UV'], mp.inputs[0]); uv = mp.outputs[0]
    col = tex(nt, 'earth-blue-marble.jpg', uv, True); topo = tex(nt, 'earth-topology.png', uv); wat = tex(nt, 'earth-water.png', uv)
    hsv = N.new('ShaderNodeHueSaturation'); hsv.inputs['Saturation'].default_value = 1.15; hsv.inputs['Value'].default_value = 1.6
    L.new(col.outputs[0], hsv.inputs['Color']); L.new(hsv.outputs[0], b.inputs['Base Color'])
    mr = N.new('ShaderNodeMapRange'); mr.inputs[3].default_value = .8; mr.inputs[4].default_value = .42; b.inputs['Specular IOR Level'].default_value = .22; L.new(wat.outputs[0], mr.inputs[0]); L.new(mr.outputs[0], b.inputs['Roughness'])
    bp = N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .9; bp.inputs['Distance'].default_value = .05
    L.new(topo.outputs[0], bp.inputs['Height']); L.new(bp.outputs[0], b.inputs['Normal']); e.data.materials.append(m)
    # --- nuvole, con ombra vera sulla superficie
    c = sphere(R * 1.006, 'Clouds'); orient(c); m, b = zl.material('clouds', '#ffffff', rough=1); nt = m.node_tree; N, L = nt.nodes, nt.links
    tc = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping'); mp.inputs['Location'].default_value = (.12, 0, 0); L.new(tc.outputs['UV'], mp.inputs[0])
    t = tex(nt, 'clouds.png', mp.outputs[0]); mr = N.new('ShaderNodeMapRange'); mr.inputs[1].default_value = .12; mr.inputs[2].default_value = 1; mr.inputs[4].default_value = .92
    L.new(t.outputs['Alpha'], mr.inputs[0]); L.new(mr.outputs[0], b.inputs['Alpha']); c.data.materials.append(m)
    zl.sun((-1, .75, 1.15), 5.2, .5)
    zl.camera()


def post(a, x, y, w):
    """Atmosfera (scattering approssimato) + stelle, calcolate in 2D sulle stesse coordinate."""
    import numpy as np
    px = a.shape[0]; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(x + g * w, y + g * w)
    dx, dy = (X - 500) / (R * 100), (500 - Y) / (R * 100); r = np.hypot(dx, dy); l = np.clip(a, 0, 1) ** 2.2
    nz = np.sqrt(np.clip(1 - r * r, 0, 1)); L = np.array([-1, .75, 1.15]); L = L / np.linalg.norm(L)
    day = np.clip((dx * L[0] + dy * L[1] + nz * L[2]) * 1.3 + .22, 0, 1)
    inside = np.where(r < 1, .05 + .75 * (1 - nz) ** 2.6, 0); outside = np.where(r >= 1, .8 * np.exp(-(r - 1) / .012) + .07 * np.exp(-(r - 1) / .05), 0)
    k = ((inside + outside) * day)[..., None]; blue = np.array([.16, .42, 1.0])
    l = l * (1 - .55 * np.clip(k, 0, 1)) + k * blue
    rng = np.random.default_rng(33); sky = np.zeros_like(l); u = px / w
    for sx, sy, m, t in zip(rng.uniform(0, 1000, 420), rng.uniform(0, 1000, 420), rng.power(.12, 420), rng.uniform(-1, 1, 420)):
        m = .05 + m * .9; cx, cy = (sx - x + w / 2) * u, (sy - y + w / 2) * u; s = max(.55, .32 * u * (.6 + m)); q = int(4 * s + 2)
        x0, x1, y0, y1 = int(max(cx - q, 0)), int(min(cx + q, px)), int(max(cy - q, 0)), int(min(cy + q, px))
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + .5; sky[y0:y1, x0:x1] += (m * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))[..., None] * np.array([1 + .25 * t, 1, 1 - .25 * t])
    l += sky * np.clip((r - 1.0) / .03, 0, 1)[..., None] + np.array([.0006, .0007, .0016])
    return np.clip(l, 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(3, build, post=post, details=[(565, 440, 240), (430, 450, 240), (742, 262, 240), (610, 565, 240), (500, 300, 240)])
