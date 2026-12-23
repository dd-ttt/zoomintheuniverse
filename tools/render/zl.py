"""zl — libreria comune per i rendering 3D dei mondi (Blender Cycles via `bpy`, oppure numpy).

Coordinate della scena: come nel sito, quadrato 0..1000 con y verso il basso.
In Blender: 1 unità = 100 unità di scena, centro in (0,0,0), camera sull'asse +Z che guarda in giù.
    P(x, y, z)  → posizione Blender del punto di scena (x, y), con z verso la camera (in unità Blender)

Uso di un file mondo (tools/render/wN.py):
    import zl
    def build(): ...costruisce la scena...
    zl.main(N, build, details=[(x, y, larghezza), ...])
Comandi:
    python wN.py preview            → OUT/wN.png           (700 px, veloce)
    python wN.py preview K          → OUT/wN_dK.png        (dettaglio K)
    python wN.py zoom X Y W         → OUT/wN_zoom.png      (un ritaglio qualsiasi, per controllare)
    python wN.py final              → tutte le immagini del sito in img/: N.webp (intero, 2600 px), N-s.webp (miniatura),
                                      N-tRC.webp (4×4 tasselli nitidi, 5200 px in totale), N-dK.webp (primi piani dei portali)
    python wN.py medio [base|K]     → come final ma più veloce: intero a 2600 px senza tasselli, primi piani a 1400 px
    python wN.py final base|K       → solo l'intero con i tasselli, oppure solo il primo piano K
"""
import sys, os, math, fcntl, time, random, hashlib
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get('ZL_OUT', '/tmp/zl-out')
TEX = os.environ.get('ZL_TEX', os.path.join(HERE, 'tex'))
LOCK = os.path.join(OUT, '.render.lock')
QUARTI = int(os.environ.get('ZL_QUARTI', 3000))      # sopra questa misura (px) il rendering Cycles si divide in 4
os.makedirs(OUT, exist_ok=True)


def P(x, y, z=0.0):
    return ((x - 500) / 100, (500 - y) / 100, z)


def lin(hexcol, a=1.0):
    """'#rrggbb' sRGB → RGBA lineare per i nodi di Blender."""
    h = hexcol.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple((v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4) for v in c) + (a,)


# ---------------------------------------------------------------- Blender
def reset(seed=1):
    import bpy
    random.seed(seed); np.random.seed(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    c = s.cycles
    c.device = 'CPU'; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'
    c.use_adaptive_sampling = True; c.adaptive_threshold = 0.03
    c.max_bounces = 8; c.diffuse_bounces = 3; c.glossy_bounces = 4; c.transmission_bounces = 8
    c.transparent_max_bounces = 16; c.caustics_reflective = False; c.caustics_refractive = False
    c.sample_clamp_indirect = 6
    s.render.use_persistent_data = True
    s.render.film_transparent = False
    s.view_settings.view_transform = 'AgX'
    s.view_settings.look = 'AgX - Medium High Contrast'
    w = bpy.data.worlds.new('W'); s.world = w; w.use_nodes = True
    return s


def world_color(col, strength=1.0):
    import bpy
    nt = bpy.context.scene.world.node_tree
    bg = nt.nodes.get('Background') or nt.nodes.new('ShaderNodeBackground')
    bg.inputs[0].default_value = lin(col) if isinstance(col, str) else col
    bg.inputs[1].default_value = strength


def world_hdri(name='forest', strength=1.0, rot=(0, 0, 0), bg=None):
    """Luce ambiente da un HDRI CC0 incluso in Blender: forest, courtyard, city, interior, night, studio, sunrise, sunset.
    rot in gradi. bg='#hex' = colore visto dalla camera al posto dell'HDRI.
    NB: l'HDRI ha il cielo verso +Z; la camera guarda verso -Z, quindi il cielo illumina ciò che vedi dall'alto."""
    import bpy
    p = os.path.join(bpy.utils.system_resource('DATAFILES'), 'studiolights', 'world', name + '.exr')
    nt = bpy.context.scene.world.node_tree; nt.nodes.clear()
    N, L = nt.nodes, nt.links
    env = N.new('ShaderNodeTexEnvironment'); env.image = bpy.data.images.load(p, check_existing=True)
    mp = N.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = [math.radians(a) for a in rot]
    tc = N.new('ShaderNodeTexCoord'); L.new(tc.outputs['Generated'], mp.inputs['Vector']); L.new(mp.outputs[0], env.inputs[0])
    b = N.new('ShaderNodeBackground'); b.inputs[1].default_value = strength; L.new(env.outputs[0], b.inputs[0])
    out = N.new('ShaderNodeOutputWorld'); last = b
    if bg:
        b2 = N.new('ShaderNodeBackground'); b2.inputs[0].default_value = lin(bg)
        lp = N.new('ShaderNodeLightPath'); mx = N.new('ShaderNodeMixShader')
        L.new(lp.outputs['Is Camera Ray'], mx.inputs[0]); L.new(b.outputs[0], mx.inputs[1]); L.new(b2.outputs[0], mx.inputs[2]); last = mx
    L.new(last.outputs[0], out.inputs[0])


def sun(direction=(-1, 1, 1.2), strength=3.0, angle=1.0, color=(1, 1, 1)):
    """direction = da dove ARRIVA la luce (x a destra, y in alto, z verso la camera)."""
    import bpy
    from mathutils import Vector
    l = bpy.data.lights.new('Sun', 'SUN'); l.energy = strength; l.angle = math.radians(angle); l.color = color[:3]
    o = bpy.data.objects.new('Sun', l); bpy.context.collection.objects.link(o)
    o.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler()
    return o


def area(loc, target=(0, 0, 0), size=3.0, power=200.0, color=(1, 1, 1)):
    import bpy
    from mathutils import Vector
    l = bpy.data.lights.new('Area', 'AREA'); l.energy = power; l.size = size; l.color = color[:3]
    o = bpy.data.objects.new('Area', l); bpy.context.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (Vector(loc) - Vector(target)).to_track_quat('Z', 'Y').to_euler()
    return o


def material(name, color='#cccccc', rough=0.5, metal=0.0, sss=0.0, sss_radius=(1, .2, .1), sss_scale=0.05, trans=0.0, ior=1.45,
             coat=0.0, emit=None, emit_strength=1.0, alpha=1.0, sheen=0.0):
    """Principled BSDF pronto all'uso. Ritorna (materiale, nodo_principled) per aggiungere altri nodi."""
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    b = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if b is None:
        b = nt.nodes.new('ShaderNodeBsdfPrincipled'); o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(b.outputs[0], o.inputs[0])
    I = b.inputs
    I['Base Color'].default_value = lin(color) if isinstance(color, str) else color
    I['Roughness'].default_value = rough; I['Metallic'].default_value = metal
    I['Subsurface Weight'].default_value = sss; I['Subsurface Radius'].default_value = sss_radius; I['Subsurface Scale'].default_value = sss_scale
    I['Transmission Weight'].default_value = trans; I['IOR'].default_value = ior; I['Coat Weight'].default_value = coat
    I['Alpha'].default_value = alpha; I['Sheen Weight'].default_value = sheen
    if emit:
        I['Emission Color'].default_value = lin(emit) if isinstance(emit, str) else emit; I['Emission Strength'].default_value = emit_strength
    return m, b


def camera(persp=None):
    """persp=None → ortografica; persp=D → prospettica a distanza D (in unità Blender; 20-30 = leggera profondità)."""
    import bpy
    c = bpy.data.cameras.new('Cam'); o = bpy.data.objects.new('Cam', c); bpy.context.collection.objects.link(o)
    bpy.context.scene.camera = o; c.clip_end = 500; c.clip_start = 0.01
    c.sensor_width = 36
    if persp: o.location = (0, 0, persp); o['persp'] = persp
    else: c.type = 'ORTHO'; o.location = (0, 0, 60)
    return o


def _aim(x, y, w):
    """Inquadra il quadrato largo w (unità di scena) centrato in (x, y), in registro perfetto col piano z=0."""
    import bpy
    o = bpy.context.scene.camera; c = o.data; bx, by, _ = P(x, y); bw = w / 100
    if c.type == 'ORTHO': c.ortho_scale = bw; o.location.x, o.location.y = bx, by
    else:
        c.lens = o['persp'] * 36 / bw; c.shift_x = bx / bw; c.shift_y = by / bw


def _render(x, y, w, px, spp):
    """Le immagini grandi si calcolano in 4 quarti sovrapposti: metà memoria, e se il lavoro si interrompe si riparte dal quarto mancante."""
    if px <= QUARTI: return _scatto(x, y, w, px, spp)
    h, m, u = px // 2, 48, w / px; q = h + 2 * m; out = np.zeros((px, px, 3), np.float32)
    k = hashlib.md5(open(sys.argv[0], 'rb').read() + repr((x, y, w, px, spp)).encode()).hexdigest()[:10]
    f = [os.path.join(OUT, f'.quarto_{k}_{i}.png') for i in range(4)]
    t = (np.arange(2 * m) + .5) / (2 * m)                                    # dissolvenza fra i quarti
    for i in range(4):
        r, c = divmod(i, 2); y0, x0 = r * h - m, c * h - m
        a = _scatto(x - w / 2 + (x0 + q / 2) * u, y - w / 2 + (y0 + q / 2) * u, q * u, q, spp, f[i])
        gy, gx = np.ones(q, np.float32), np.ones(q, np.float32)
        gy[:2 * m] = 1 if r == 0 else t; gy[-2 * m:] = 1 if r else t[::-1]; gx[:2 * m] = 1 if c == 0 else t; gx[-2 * m:] = 1 if c else t[::-1]
        ys, xs = slice(max(0, y0), min(px, y0 + q)), slice(max(0, x0), min(px, x0 + q))
        ay, ax = slice(ys.start - y0, ys.stop - y0), slice(xs.start - x0, xs.stop - x0)
        out[ys, xs] += a[ay, ax] * (gy[ay, None] * gx[None, ax])[..., None]; del a
    for p in f: os.remove(p)
    return out


def _scatto(x, y, w, px, spp, tieni=None):
    """Un solo rendering Cycles. tieni = file in cui conservare il risultato (se c'è già, si rilegge)."""
    import bpy
    s = bpy.context.scene; f = tieni or os.path.join(OUT, f'.tmp{os.getpid()}.png')
    if not (tieni and os.path.exists(f)):
        _aim(x, y, w); tmp = f[:-4] + '.parziale.png'
        s.render.resolution_x = s.render.resolution_y = px; s.render.resolution_percentage = 100
        s.cycles.samples = spp; s.render.threads_mode = 'FIXED'; s.render.threads = os.cpu_count()
        s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGB'; s.render.image_settings.color_depth = '16'
        s.render.filepath = tmp
        with open(LOCK, 'w') as lk:                       # un solo rendering alla volta: usa tutti i core
            fcntl.flock(lk, fcntl.LOCK_EX); t = time.time()
            bpy.ops.render.render(write_still=True)
            print(f'[zl] render {px}px {spp}spp in {time.time() - t:.0f}s', flush=True)
        os.replace(tmp, f)
    img = bpy.data.images.load(f); a = np.empty(px * px * 4, np.float32); img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_get(a); bpy.data.images.remove(img)
    if not tieni: os.remove(f)
    return a.reshape(px, px, 4)[::-1, :, :3].copy()


# ---------------------------------------------------------------- post & uscita
def bloom(a, w, strength=0.25, threshold=0.75, radii=(6, 18, 50)):
    """Alone attorno alle luci. a = sRGB float HxWx3, w = larghezza in unità di scena, radii in unità di scena."""
    from scipy.ndimage import gaussian_filter
    px = a.shape[0]; l = np.clip(a, 0, 1) ** 2.2; lum = l.max(2, keepdims=True)
    hi = l * np.clip((lum - threshold ** 2.2) / (1 - threshold ** 2.2), 0, 1); add = 0
    for r in radii:
        s = r * px / w
        add = add + np.stack([gaussian_filter(hi[..., k], s, truncate=3) for k in range(3)], -1) / len(radii)
    return np.clip(l + strength * add * 4, 0, 1) ** (1 / 2.2)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def _alpha(px, r0, r1):
    g = (np.arange(px) + .5) / px - .5; r = np.hypot(*np.meshgrid(g, g)); return 1 - smooth(r0, r1, r)


def _save(a, path, r0, r1, q=84, alpha=None):
    px = a.shape[0]; n = np.random.default_rng(1).normal(0, .6, a.shape[:2] + (1,))          # grana minima: niente bande
    rgb = np.clip(a * 255 + n, 0, 255); al = (_alpha(px, r0, r1) if alpha is None else alpha) * 255
    im = np.dstack([rgb, al]).round().astype(np.uint8); im[al < .5] = 0
    tmp = path + '.tmp'; Image.fromarray(im, 'RGBA').save(tmp, 'WEBP', quality=q, method=6, alpha_quality=90); os.replace(tmp, path)
    print('[zl]', path, os.path.getsize(path) // 1024, 'KB', flush=True)


TILES, LAP = 4, 1.5      # 4×4 tasselli; ognuno sborda di 1,5 unità sui vicini (nessuna fessura fra un tassello e l'altro)


def _tiles(a, n, d, q):
    px = a.shape[0]; al = _alpha(px, .405, .495); w = 1000 / TILES; u = px / 1000
    for r in range(TILES):
        for c in range(TILES):
            b = [max(0, round((r * w - LAP) * u)), min(px, round(((r + 1) * w + LAP) * u)), max(0, round((c * w - LAP) * u)), min(px, round(((c + 1) * w + LAP) * u))]
            # quadrato pieno anche ai bordi, così nel sito ogni tassello ha la stessa geometria
            t = np.zeros((round((w + 2 * LAP) * u),) * 2 + (3,), np.float32); ta = np.zeros(t.shape[:2], np.float32)
            oy, ox = b[0] - round((r * w - LAP) * u), b[2] - round((c * w - LAP) * u); h, k = b[1] - b[0], b[3] - b[2]
            h, k = min(h, t.shape[0] - oy), min(k, t.shape[1] - ox)
            t[oy:oy + h, ox:ox + k] = a[b[0]:b[0] + h, b[2]:b[2] + k]; ta[oy:oy + h, ox:ox + k] = al[b[0]:b[0] + h, b[2]:b[2] + k]
            _save(t, f'{d}/{n}-t{r}{c}.webp', 0, 0, q, ta)


def main(n, build=None, details=(), image=None, persp=None, post=None, spp=(28, 32, 48), px=(700, 5200, 2600), q=85):
    """build() costruisce la scena Blender; in alternativa image(x, y, w, px) → array HxWx3 sRGB 0..1 (numpy puro).
    details = [(x, y, larghezza)], uno per portale e nell'ordine dei portali (larghezza 240 se r=10).
    post(a, x, y, w) → ritocco finale opzionale (es. zl.bloom)."""
    args = sys.argv[1:] or ['preview']
    if build: build()
    if build:
        import bpy
        if not bpy.context.scene.camera: camera(persp)

    def shot(x, y, w, p, s):
        a = image(x, y, w, p) if image else _render(x, y, w, p, s)
        return np.clip(post(a, x, y, w) if post else a, 0, 1)

    def png(a, name):
        f = os.path.join(OUT, name); Image.fromarray((a * 255).round().astype(np.uint8)).save(f); print('[zl]', f)

    if args[0] == 'preview' and len(args) == 1: png(shot(500, 500, 1000, px[0], spp[0]), f'w{n}.png')
    elif args[0] == 'preview': k = int(args[1]); png(shot(*details[k], 600, spp[0]), f'w{n}_d{k}.png')
    elif args[0] == 'zoom': png(shot(*map(float, args[1:4]), 600, spp[0]), f'w{n}_zoom.png')
    elif args[0] in ('final', 'medio'):
        medio = args[0] == 'medio'
        if medio: spp, px = ((28, 24, 28) if spp[1] < 20 else (28, 48, 40)), (700, 2600, 1400)   # meno campioni nelle scene pesanti (erba, peli)
        d = os.path.join(ROOT, 'img'); os.makedirs(d, exist_ok=True); only = args[1] if len(args) > 1 else ''
        if only in ('', 'base'):
            a = shot(500, 500, 1000, px[1], spp[1]).astype(np.float32)
            if not medio: _tiles(a, n, d, q - 4)
            im = Image.fromarray((a * 255).round().astype(np.uint8)); del a
            for p, name, qq in ((2600, f'{n}.webp', q), (400, f'{n}-s.webp', 80)):
                _save(np.asarray(im.resize((p, p), Image.LANCZOS), np.float32) / 255, f'{d}/{name}', .405, .495, qq)
        for k, (x, y, w) in enumerate(details):
            if only in ('', str(k)): _save(shot(x, y, w, px[2], spp[2]), f'{d}/{n}-d{k}.webp', .36, .495, q)
