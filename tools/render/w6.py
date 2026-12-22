"""6 — Coccinella: macrofotografia di una coccinella a sette punti su una foglia vera (nervature, cellule, peluria, rugiada)."""
import bpy, math, os, sys
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree
from PIL import Image
import zl
from zl import P, lin
E = 5.4                                   # la foglia copre ±E unità Blender


# ================================================================ utensili condivisi (usati anche da w23)
def hdri(*a, **k):
    """zl.world_hdri, con il percorso dei dati di bpy corretto (bpy.__file__ qui punta a scripts/modules)."""
    old = bpy.__file__; bpy.__file__ = os.path.join(os.path.dirname(bpy.utils.resource_path('LOCAL')), '__init__.py')
    try: zl.world_hdri(*a, **k)
    finally: bpy.__file__ = old


def mesh(name, V, F, mats=(), attrs=None, mat_idx=None, link=True):
    """Mesh da numpy: V (n,3), F (m,4) o (m,3) (oppure lista di array), attrs = {nome: valori per vertice}."""
    me = bpy.data.meshes.new(name); V = np.asarray(V, np.float32); Fs = [np.asarray(f, np.int32) for f in (F if isinstance(F, list) else [F]) if len(f)]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    loops = np.concatenate([f.ravel() for f in Fs]); sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in Fs])
    me.loops.add(len(loops)); me.loops.foreach_set('vertex_index', loops); me.polygons.add(len(sizes))
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    if mat_idx is not None: me.polygons.foreach_set('material_index', np.asarray(mat_idx, np.int32))
    me.update(calc_edges=True); me.shade_smooth()
    for k, v in (attrs or {}).items():
        at = me.attributes.new(k, 'FLOAT', 'POINT'); at.data.foreach_set('value', np.asarray(v, np.float32))
    for m in mats: me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    if link: bpy.context.collection.objects.link(o)
    return o


def grid_faces(nu, nv, wrap=False):
    """Quadrilateri di una griglia nu×nv (indice = i*nv+j); wrap chiude lungo j."""
    i = np.arange(nu - 1)[:, None]; j = np.arange(nv if wrap else nv - 1)[None]; k = (j + 1) % nv
    return np.stack([a.ravel() for a in np.broadcast_arrays(i * nv + j, i * nv + k, (i + 1) * nv + k, (i + 1) * nv + j)], 1)


class Geo:
    """Accumula pezzi (tubi, ellissoidi…) in un'unica mesh con materiali diversi."""
    def __init__(s): s.V, s.F, s.M, s.A, s.n = [], [], [], [], 0

    def add(s, V, F, mat=0, a=0.0):
        s.V.append(np.asarray(V, float)); s.F.append(np.asarray(F) + s.n); s.M.append(np.full(len(F), mat)); s.n += len(V)
        s.A.append(np.broadcast_to(np.asarray(a, float), (len(V),)))

    def tube(s, pts, rad, seg=10, mat=0, sub=5, a=0.0, flat=1.0):
        """Tubo liscio (Catmull-Rom) con raggio variabile e punte arrotondate."""
        p, r = spline(np.asarray(pts, float), np.asarray(rad, float), sub)
        t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        c0, c1 = p[0] - t[0] * r[0] * .6, p[-1] + t[-1] * r[-1] * .6
        p = np.vstack([c0, p, c1]); r = np.concatenate([[r[0] * .45], r, [r[-1] * .45]]); t = np.vstack([t[:1], t, t[-1:]])
        n = np.cross(t[0], [0, 0, 1.0]); n = n if np.linalg.norm(n) > 1e-3 else np.array([1.0, 0, 0]); N = []
        for k in range(len(p)): n = n - t[k] * (n @ t[k]); n /= np.linalg.norm(n) + 1e-9; N.append(n)
        N = np.array(N); B = np.cross(t, N); th = np.arange(seg) / seg * 2 * np.pi
        V = p[:, None] + r[:, None, None] * (N[:, None] * np.cos(th)[None, :, None] + flat * B[:, None] * np.sin(th)[None, :, None])
        k = len(p); V = np.vstack([V.reshape(-1, 3), p[:1] - t[:1] * r[0] * .5, p[-1:] + t[-1:] * r[-1] * .5])
        f = grid_faces(k, seg, True); j = np.arange(seg); jn = (j + 1) % seg
        caps = np.vstack([np.stack([np.full(seg, k * seg), jn, j, j], 1), np.stack([np.full(seg, k * seg + 1), (k - 1) * seg + j, (k - 1) * seg + jn, (k - 1) * seg + jn], 1)])
        s.add(V, f, mat, a); s.F.append(caps[:, :3] + s.n - len(V)); s.M.append(np.full(len(caps), mat))

    def ell(s, c, r, rot=None, mat=0, seg=32, a=0.0, fn=None):
        """Ellissoide; fn(v) può deformare i punti della sfera unitaria."""
        u = np.linspace(0, np.pi, seg // 2 + 1)[:, None]; th = (np.arange(seg) / seg * 2 * np.pi)[None]
        v = np.stack([np.sin(u) * np.cos(th), np.sin(u) * np.sin(th), np.cos(u) * np.ones_like(th)], -1).reshape(-1, 3)
        if callable(a): a = a(v)
        if fn: v = fn(v)
        v = v * np.asarray(r)
        if rot is not None: v = v @ np.array(rot).T
        s.add(v + np.asarray(c), grid_faces(seg // 2 + 1, seg, True)[:, ::-1], mat, a)

    def obj(s, name, mats, link=True, attr='a'):
        q = [f for f in s.F if f.shape[1] == 4]; t = [f for f in s.F if f.shape[1] == 3]
        mi = np.concatenate([m for f, m in zip(s.F, s.M) if f.shape[1] == 4] + [m for f, m in zip(s.F, s.M) if f.shape[1] == 3])
        return mesh(name, np.vstack(s.V), ([np.vstack(q)] if q else []) + ([np.vstack(t)] if t else []), mats, {attr: np.concatenate(s.A)}, mi, link)


def spline(p, r, sub):
    if len(p) < 3: t = np.linspace(0, 1, sub + 1)[:, None]; return p[0] + (p[-1] - p[0]) * t, r[0] + (r[-1] - r[0]) * t[:, 0]
    q = np.column_stack([p, r]); q = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]]); o = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.arange(sub) / sub: o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    o.append(q[-2]); o = np.array(o); return o[:, :3], np.maximum(o[:, 3], 1e-4)


def hairs(name, roots, tips, bend, radius, mat, k=5):
    """Peli = curve di Cycles: radice, punta, vettore di curvatura."""
    n = len(roots); t = np.linspace(0, 1, k)[None, :, None]
    p = roots[:, None] * (1 - t) + tips[:, None] * t + bend[:, None] * (4 * t * (1 - t)); h = bpy.data.hair_curves.new(name)
    h.add_curves([k] * n); h.position_data.foreach_set('vector', p.astype(np.float32).ravel())
    at = h.attributes.get('radius') or h.attributes.new('radius', 'FLOAT', 'POINT')
    r = np.broadcast_to(np.asarray(radius, float).reshape(-1, 1), (n, 1)) * (1 - .85 * t[0, :, 0])[None]; at.data.foreach_set('value', r.astype(np.float32).ravel())
    h.materials.append(mat); o = bpy.data.objects.new(name, h); bpy.context.collection.objects.link(o); return o


def noise(n, cells, seed, oct=1, gain=.5, win=None):
    """Rumore liscio n×n in circa -1..1, funzione delle coordinate: win = (x0, x1, y0, y1) in unità Blender (predefinito ±E)."""
    x0, x1, y0, y1 = win or (-E, E, -E, E); f = lambda a, b: (np.linspace(a, b, n) + E) / (2 * E); a = 0; g = 1; tot = 0; rng = np.random.default_rng(seed)
    for _ in range(oct):
        k = np.arange(int(cells) + 4.0); z = RectBivariateSpline(k, k, rng.uniform(-1, 1, (len(k),) * 2)); a = a + g * z(f(y0, y1) * cells + 1.5, f(x0, x1) * cells + 1.5).astype(np.float32); tot += g; g *= gain; cells *= 2
    return a / tot * 1.5


def save_maps(tag, H, col, sigma, hs, win):
    """Scrive colore (sRGB 8 bit) e micro-rilievo (16 bit, solo le alte frequenze: il resto è nella mesh)."""
    fc, fb = os.path.join(zl.OUT, f'.{tag}_col.png'), os.path.join(zl.OUT, f'.{tag}_bump.png'); px = len(H) / (win[1] - win[0])
    a = np.where(col < .0031308, col * 12.92, 1.055 * np.clip(col, 0, 1) ** (1 / 2.4) - .055); Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)[::-1]).save(fc)
    Image.fromarray((np.clip((H - gaussian_filter(H, sigma * px)) / hs + .5, 0, 1) * 65535).astype(np.uint16)[::-1]).save(fb); return fc, fb, win, len(H)


def map_nodes(nt, maps, vec):
    """Colore e rilievo dalla mappa intera e, dentro la finestra del portale, da quella ad alta definizione."""
    out = None
    for fc, fb, (x0, x1, y0, y1), n in maps:
        w = (x1 - x0) * n / (n - 1); mp = node(nt, 'Mapping', {'Vector': vec, 'Location': (-x0 / w + .5 / n, -y0 / w + .5 / n, 0), 'Scale': (1 / w, 1 / w, 1)}); c, h = tex_image(nt, fc, mp.outputs[0]), tex_image(nt, fb, mp.outputs[0], False)
        if out is None: out = c.outputs[0], h.outputs[0]
        else:                                                    # sfumatura morbida al bordo della finestra: 16·u(1-u)·v(1-v)
            c.extension = h.extension = 'CLIP'; q = node(nt, 'SeparateXYZ', {0: mp.outputs[0]}); e = [node(nt, 'Math', {0: node(nt, 'Math', {0: 1, 1: q.outputs[i]}, operation='SUBTRACT').outputs[0], 1: q.outputs[i]}, operation='MULTIPLY').outputs[0] for i in (0, 1)]
            f = node(nt, 'MapRange', {0: node(nt, 'Math', {0: e[0], 1: e[1]}, operation='MULTIPLY').outputs[0], 1: .002, 2: .022}, interpolation_type='SMOOTHSTEP'); k = node(nt, 'Math', {0: f.outputs[0], 1: c.outputs['Alpha']}, operation='MULTIPLY').outputs[0]
            out = mixc(nt, k, out[0], c.outputs[0]), mixc(nt, k, out[1], h.outputs[0])
    return out


def map_size(): return 2700 if {'final', 'medio'} & set(sys.argv) else 1500       # più definizione solo per le immagini finali


def curve_dist(X, Y, curves):
    """Distanza da un insieme di curve [(pts, raggi)] → (distanza, raggio del punto più vicino). La distanza è dal segmento, non dal
    campione: altrimenti lungo le nervature si vede una zigrinatura regolare."""
    p, r, g = [], [], []
    for q, w in curves:
        d = np.hypot(*np.diff(q, axis=0).T); s = np.concatenate([[0], np.cumsum(d)]); t = np.arange(0, s[-1], .012)
        a = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1); u = np.gradient(a, axis=0) if len(a) > 1 else np.ones_like(a); p.append(a); g.append(u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)); r.append(np.interp(t, s, w))
    p, g, r = np.vstack(p), np.vstack(g), np.concatenate(r); tree = cKDTree(p); x, y = X.ravel(), Y.ravel(); d = np.empty(x.size, np.float32); rr = np.empty(x.size, np.float32)
    for a in range(0, x.size, 1 << 20):
        b = slice(a, a + (1 << 20)); i = tree.query(np.stack([x[b], y[b]], 1), workers=-1)[1]; vx, vy = x[b] - p[i, 0], y[b] - p[i, 1]
        d[b] = np.hypot(vx * g[i, 1] - vy * g[i, 0], np.maximum(np.abs(vx * g[i, 0] + vy * g[i, 1]) - .0075, 0)); rr[b] = r[i]
    return d.reshape(X.shape), rr.reshape(X.shape)


def cells_dist(X, Y, step, seed, jitter=.42, near=6):
    """Voronoi: distanza esatta dal bordo della cella (minimo sulle bisettrici con i vicini: con il solo secondo punto più vicino
    la distanza salta e il rilievo si riempie di graffi dritti) + indice casuale della cella."""
    rng = np.random.default_rng(seed); g = np.arange(-E - 1, E + 1, step); gx, gy = np.meshgrid(g, g); gx = gx + (np.arange(len(g)) % 2)[:, None] * step / 2
    q = np.stack([gx, gy], -1).reshape(-1, 2) + rng.uniform(-jitter, jitter, (gx.size, 2)) * step; val = rng.uniform(0, 1, len(q)); tree = cKDTree(q)
    x, y = X.ravel(), Y.ravel(); e = np.empty(x.size, np.float32); c = np.empty(x.size, np.float32)
    for a in range(0, x.size, 1 << 20):                          # a blocchi: poca memoria
        b = slice(a, a + (1 << 20)); d, i = tree.query(np.stack([x[b], y[b]], 1), k=near, workers=-1); L = np.linalg.norm(q[i[:, 1:]] - q[i[:, :1]], axis=2)
        e[b] = ((d[:, 1:] ** 2 - d[:, :1] ** 2) / (2 * L + 1e-9)).min(1); c[b] = val[i[:, 0]]
    return e.reshape(X.shape), c.reshape(X.shape)


def tex_image(nt, path, vec, color=True):
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(path, check_existing=True); t.interpolation = 'Cubic'; t.extension = 'EXTEND'
    if not color: t.image.colorspace_settings.name = 'Non-Color'
    nt.links.new(vec, t.inputs[0]); return t


def node(nt, typ, links=None, **props):
    """Crea un nodo: props = attributi o (con _ iniziale tolto) ingressi per nome; links = {ingresso: socket}."""
    n = nt.nodes.new('ShaderNode' + typ)
    for k, v in props.items():
        if hasattr(n, k): setattr(n, k, v)
    for k, v in (links or {}).items():
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, n.inputs[k])
        else: n.inputs[k].default_value = v
    return n


def mixc(nt, fac, a, b, mode='MIX'):
    n = nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
    for i, v in ((0, fac), (6, a), (7, b)):
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, n.inputs[i])
        else: n.inputs[i].default_value = lin(v) if isinstance(v, str) else v
    return n.outputs[2]


# ================================================================ foglia
def pinnate(mid, spacing, ang0, ang1, length, rng, r0=.046):
    """Nervature: centrale, secondarie arcuate e terziarie 'a scala' tra una secondaria e l'altra."""
    m, _ = spline(np.column_stack([mid, np.zeros(len(mid))]), np.ones(len(mid)), 24); m = m[:, :2]
    d = np.hypot(*np.diff(m, axis=0).T); s = np.concatenate([[0], np.cumsum(d)]); at = lambda t: np.array([np.interp(t, s, m[:, 0]), np.interp(t, s, m[:, 1])])
    second, third = [], []
    for side in (-1, 1):
        prev = None
        for k in range(int(s[-1] / spacing)):
            t0 = (k + (.5 if side > 0 else .08) + rng.uniform(-.09, .09)) * spacing
            if t0 > s[-1] - .1: break
            p = at(t0); tg = at(min(t0 + .1, s[-1])) - p; a = math.atan2(tg[1], tg[0]); n = 130; q = [p]; w = rng.uniform(0, 6.28)
            for i in range(n):
                f = i / n; an = a + side * math.radians(ang0 + (ang1 - ang0) * f ** 1.1 + 2.5 * math.sin(f * 11 + w))
                p = p + np.array([math.cos(an), math.sin(an)]) * length / n; q.append(p)
            q = np.array(q); second.append((q, r0 * np.linspace(1, .28, len(q)) ** .8))
            if prev is not None:
                i = 3
                while i < len(q) - 4:
                    j = min(max(i + rng.integers(-5, 3), 0), len(q) - 1); a0, b0 = prev[i], q[j]; v = b0 - a0; L = np.hypot(*v); no = np.array([-v[1], v[0]]) / (L + 1e-9)
                    tt = np.linspace(0, 1, 26); wob = .10 * np.sin(tt * np.pi) * rng.uniform(-1, 1) * L + np.interp(tt, np.linspace(0, 1, 7), np.r_[0, rng.uniform(-.045, .045, 5), 0]) * L
                    c = a0 + v * tt[:, None] + no * wob[:, None]; third.append((c, .016 * (1 - .45 * np.sin(tt * np.pi))))
                    if rng.random() < .45:                     # biforcazione
                        h = rng.integers(8, 17); e = q[min(j + rng.integers(2, 5), len(q) - 1)]; u = np.linspace(0, 1, 14)[:, None]
                        third.append((c[h] * (1 - u) + e * u + no * (.05 * L * np.sin(u * np.pi)), np.full(14, .010)))
                    i += int(rng.integers(3, 7))
            prev = q
    return [(m, np.interp(s, [0, s[-1]], [1.25, .75]))], second, third


class Leaf:
    """Mappe della foglia (altezza e colore) + interrogazione dell'altezza."""
    def __init__(L):
        rng = np.random.default_rng(66); mid = np.array([P(x, y)[:2] for x, y in ((-420, 1330), (-160, 1140), (120, 905), (325, 716), (522, 516), (702, 312), (862, 100), (975, -90))])
        L.veins = pinnate(mid, 1.12, 56, 24, 15, rng); L.spots = np.column_stack([rng.uniform(-5, 5, (150, 2)), .010 + .05 * rng.power(.35, 150), rng.uniform(.25, .8, 150)]); L.hs = .05
        L.n = map_size(); L.H, col, L.vein = L.maps(L.n, (-E, E, -E, E)); a = save_maps('w6', L.H, col, .0192, L.hs, (-E, E, -E, E)); w = (.12, 2.68, -3.18, -.62); H, col, _ = L.maps(1900, w); L.files = [a, save_maps('w6p', H, col, .0192, L.hs, w)]

    def maps(L, n, win):
        x0, x1, y0, y1 = win; X, Y = np.meshgrid(np.linspace(x0, x1, n, dtype=np.float32), np.linspace(y0, y1, n, dtype=np.float32)); noi = lambda *a: noise(n, *a, win=win); m1, m2, m3 = L.veins
        wx, wy = noi(22, 1, 2) * .045, noi(22, 2, 2) * .045; ux, uy = wx + noi(95, 21, 2) * .011, wy + noi(95, 22, 2) * .011; Xw, Yw = X + wx, Y + wy
        d1, r1 = curve_dist(X, Y, m1); d2, r2 = curve_dist(X + wx * .4, Y + wy * .4, m2); d3, r3 = curve_dist(Xw, Yw, m3)
        d4, c4 = cells_dist(X + ux, Y + uy, .155, 4); d5, _ = cells_dist(X + ux * 1.4, Y + uy * 1.4, .058, 5); c4 = (c4 - .5) * zl.smooth(0, .055, d4)
        ga = lambda d, w: np.exp(-(d / w) ** 2)
        big = np.minimum(np.minimum(d1 - .05, d2), d3); core = np.maximum(np.maximum(ga(d1, .13 * r1), ga(d2, r2 * 1.5)), .7 * ga(d3, r3 * 1.5))      # sulle nervature niente cellule: fibre lisce, nel senso della lunghezza
        fib = np.cos((np.minimum(d1, d2) + .010 * noi(60, 23, 3)) * 2 * np.pi / .019) * np.maximum(ga(d1, .12 * r1), ga(d2, r2 * 1.2))
        h = .080 * (1 - ga(np.minimum(d1, d2), .42)) + .030 * zl.smooth(0, .22, big) + .0085 * zl.smooth(0, .060, np.minimum(d4, big)) + .0015 * zl.smooth(0, .019, d5) * (1 - core)
        h -= .13 * ga(d1, .30 * r1) + .045 * ga(d2, r2 * 2.0); h += .15 * ga(d1, .088 * r1) + .030 * ga(d2, r2 * .75)       # solco + cordone rilevato
        h += .003 * c4 + .0005 * noi(170, 8, 2) * (1 - .8 * core) + .0007 * fib
        R = np.hypot(X, Y); low = .20 * noi(3, 9, 2) + .05 * noi(9, 19, 2) - .035 * np.clip(R - 3.6, 0, None) ** 2
        H = h + low
        # --- colore (sRGB, poi albedo)
        v1 = ga(d1, .085 * r1); v2 = ga(d2, r2 * .8); v3 = ga(d3, r3 * .9); v4 = ga(d4, .012); v5 = ga(d5, .006)
        c = lambda s: np.array(lin(s)[:3], np.float32)
        k = np.clip(.5 + .5 * noi(5, 12, 4), 0, 1)[..., None]; col = c('#174a10') * (1 - k) + c('#286519') * k
        col = col * (1 + .16 * c4)[..., None]; halo = (.5 * ga(d1, .22) + .35 * ga(d2, .10) + .22 * ga(d3, .045))[..., None]; col = col * (1 - halo) + c('#407725') * halo
        for v, s, w in ((v5, '#4f7f2a', .25), (v4, '#5f8f35', .55), (v3, '#749f40', .80), (v2, '#87ab50', .80), (v1, '#9bb866', .88)): col = col * (1 - (v * w)[..., None]) + c(s) * (v * w)[..., None]
        vein = np.clip(ga(d1, .16) + ga(d2, .07), 0, 1); sp = np.zeros((n, n)); u = n / (x1 - x0)                 # macchioline: vita vera, non plastica
        for x, y, r, o in L.spots:
            if np.hypot(x - 1.4, y + 1.9) < .7 or not (x0 < x < x1 and y0 < y < y1): continue
            i0, j0, q = int((y - y0) * u), int((x - x0) * u), int(r * u * 1.5 + 3); a, b = slice(max(i0 - q, 0), i0 + q), slice(max(j0 - q, 0), j0 + q); sp[a, b] = np.maximum(sp[a, b], (1 - zl.smooth(.6, 1.3, np.hypot(X[a, b] - x, Y[a, b] - y) / r)) * o)
        col = col * (1 + .07 * fib)[..., None]; col = col * (1 - .7 * sp[..., None]) + c('#46350f') * .7 * sp[..., None]; return H, col * np.array([.785, .967, .885], np.float32), vein

    def at(L, x, y):
        s = (L.n - 1) / (2 * E); return map_coordinates(L.H, [np.atleast_1d((np.asarray(y) + E) * s), np.atleast_1d((np.asarray(x) + E) * s)], order=1, mode='nearest')

    def obj(L, m, k=900):
        g = np.linspace(-E, E, k); X, Y = np.meshgrid(g, g); H = gaussian_filter(L.H, .5 * L.n / k); s = (L.n - 1) / (2 * E)
        Z = map_coordinates(H, [(Y + E) * s, (X + E) * s], order=1); o = mesh('Foglia', np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(k, k), [m], {'vena': map_coordinates(L.vein, [(Y + E) * s, (X + E) * s], order=1).ravel()}); return o


def leaf_material(L):
    m, b = zl.material('foglia', rough=.42, sss=.12, sss_radius=(.35, 1, .12), sss_scale=.05); nt = m.node_tree; b.inputs['Specular IOR Level'].default_value = .38
    tc = node(nt, 'TexCoord'); col, hb = map_nodes(nt, L.files, tc.outputs['Object'])
    # epidermide: cellule ondulate e lucide (~60 µm), clorofilla granulosa; sulle nervature sfumano
    ob = tc.outputs['Object']; ve_ = node(nt, 'Attribute', attribute_name='vena').outputs['Factor']; lam = node(nt, 'MapRange', {0: ve_, 1: .08, 2: .75, 3: 1, 4: .10}).outputs[0]; fl = ob
    for sc, am in ((38, .020), (120, .0075)):
        nz = node(nt, 'TexNoise', {'Vector': ob, 'Scale': sc, 'Detail': 1}); wp = node(nt, 'VectorMath', {0: nz.outputs['Color'], 1: (.5, .5, .5)}, operation='SUBTRACT')
        ws = node(nt, 'VectorMath', {0: wp.outputs[0], 'Scale': am}, operation='SCALE'); fl = node(nt, 'VectorMath', {0: fl, 1: ws.outputs[0]}, operation='ADD').outputs[0]
    fl = node(nt, 'VectorMath', {0: fl, 1: (1, 1, 0)}, operation='MULTIPLY').outputs[0]
    ve = node(nt, 'TexVoronoi', {'Vector': fl, 'Scale': 43}, voronoi_dimensions='2D', feature='DISTANCE_TO_EDGE'); vc = node(nt, 'TexVoronoi', {'Vector': fl, 'Scale': 43}, voronoi_dimensions='2D')
    ce = node(nt, 'MapRange', {0: ve.outputs['Distance'], 1: 0, 2: .23, 3: 0, 4: 1}, interpolation_type='SMOOTHSTEP')
    dm = node(nt, 'Math', {0: node(nt, 'Math', {0: vc.outputs['Distance'], 1: 2.0}, operation='POWER').outputs[0], 1: -.9, 2: 1.0}, operation='MULTIPLY_ADD'); ce = node(nt, 'Math', {0: ce.outputs[0], 1: dm.outputs[0]}, operation='MULTIPLY')      # cupolette tonde, non sfaccettate
    hs = node(nt, 'SeparateColor', {0: vc.outputs['Color']}); br = node(nt, 'MapRange', {0: hs.outputs[0], 3: .84, 4: 1.12}); gr = node(nt, 'TexNoise', {'Vector': ob, 'Scale': 210, 'Detail': 2}); gm = node(nt, 'MapRange', {0: gr.outputs[0], 1: .32, 2: .68, 3: .86, 4: 1.14})
    tone = node(nt, 'Mix', {0: lam, 2: 1.0, 3: node(nt, 'Math', {0: br.outputs[0], 1: gm.outputs[0]}, operation='MULTIPLY').outputs[0]}).outputs[0]
    c1 = mixc(nt, 1, col, tone, 'MULTIPLY'); ed = node(nt, 'MapRange', {0: ve.outputs['Distance'], 1: 0, 2: .11, 3: .30, 4: 0})
    c2 = mixc(nt, node(nt, 'Math', {0: ed.outputs[0], 1: lam}, operation='MULTIPLY').outputs[0], c1, '#5f8f33'); nt.links.new(c2, b.inputs['Base Color'])
    b1 = node(nt, 'Bump', {'Height': ce.outputs[0], 'Strength': node(nt, 'Math', {0: lam, 1: .50}, operation='MULTIPLY').outputs[0], 'Distance': .0021}); b2 = node(nt, 'Bump', {'Height': hb, 'Normal': b1.outputs[0], 'Strength': 1, 'Distance': L.hs})
    fine = node(nt, 'TexNoise', {'Vector': tc.outputs['Object'], 'Scale': 9, 'Detail': 5}); ro = node(nt, 'MapRange', {0: fine.outputs[0], 1: .3, 2: .7, 3: .36, 4: .56})
    nt.links.new(b2.outputs[0], b.inputs['Normal']); nt.links.new(ro.outputs[0], b.inputs['Roughness']); return m


# ================================================================ rugiada
def water():
    """Acqua che rifrange; per i raggi d'ombra è trasparente e concentra la luce al centro: la caustica chiara sotto ogni goccia."""
    m, b = zl.material('acqua', '#ffffff', rough=0, trans=1, ior=1.333); nt = m.node_tree; o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    lp = node(nt, 'LightPath'); ge = node(nt, 'NewGeometry'); d = node(nt, 'VectorMath', {0: ge.outputs['Normal'], 1: ge.outputs['Incoming']}, operation='DOT_PRODUCT'); a = node(nt, 'Math', {0: d.outputs['Value']}, operation='ABSOLUTE')
    f = node(nt, 'MapRange', {0: a.outputs[0], 1: .82, 2: .99, 3: .26, 4: 1.75}, interpolation_type='SMOOTHSTEP'); q = node(nt, 'CombineColor', {0: f.outputs[0], 1: f.outputs[0], 2: f.outputs[0]}); t = node(nt, 'BsdfTransparent', {0: q.outputs[0]}); t2 = node(nt, 'BsdfTransparent')
    m1 = node(nt, 'MixShader', {0: lp.outputs['Is Diffuse Ray'], 1: b.outputs[0], 2: t2.outputs[0]}); m2 = node(nt, 'MixShader', {0: lp.outputs['Is Shadow Ray'], 1: m1.outputs[0], 2: t.outputs[0]}); nt.links.new(m2.outputs[0], o.inputs[0]); return m


def drop_meshes(rng):
    var = []; wm = water()
    for k in range(4):
        g = Geo(); a, f = rng.uniform(-.055, .055, (2, 3)), rng.uniform(0, 6.28, 3)
        def fn(v, a=a[0], f=f): th = np.arctan2(v[:, 1], v[:, 0]); w = 1 + sum(a[i] * np.cos((i + 2) * th + f[i]) for i in range(3)) * np.hypot(v[:, 0], v[:, 1]); return v * np.stack([w, w, 1 + .08 * np.clip(-v[:, 2], 0, 1)], 1)
        g.ell((0, 0, 0), (1, 1, 1), fn=fn, seg=72); o = g.obj(f'goccia{k}', [wm], link=False); var.append(o.data)
    return var


def drops(L, avoid, rng, var):
    """Gocce di rugiada appoggiate sulla foglia: poche grandi, moltissime minuscole (legge di potenza)."""
    big = [(742, 262, 47), (668, 196, 24), (815, 372, 20), (246, 640, 30), (300, 706, 15), (452, 745, 19), (812, 552, 26), (846, 602, 12), (560, 148, 16), (150, 520, 17), (512, 868, 22), (388, 640, 11), (700, 480, 10), (690, 820, 13), (196, 250, 13), (872, 480, 10)]
    pts = [(*P(x, y)[:2], r / 100) for x, y, r in big]; port = P(640, 690)
    while len(pts) < 620:
        x, y = rng.uniform(-4.9, 4.9, 2); r = min(.0135 * rng.uniform(.02, 1) ** -.62, .125)
        if noise2(x * .9 + 7, y * .9) < rng.uniform(-.5, .8): continue
        if np.hypot(x - port[0], y - port[1]) < .62 + r * 6 or any(np.hypot(x - a, y - b) < q + r for a, b, q in avoid): continue
        if any(np.hypot(x - a, y - b) < (q + r) * 1.12 for a, b, q in pts): continue
        pts.append((x, y, r))
    for i, (x, y, r) in enumerate(pts):
        o = bpy.data.objects.new('goccia', var[i % 4]); bpy.context.collection.objects.link(o); s = r * (1 if r > .1 else rng.uniform(.9, 1.1))
        o.location = (x, y, float(gaussian_at(L, x, y)) + (.62 if r < .13 else .52) * r); o.scale = (s, s, s * (.88 if r < .13 else .80 if r < .3 else .68)); o.rotation_euler.z = rng.uniform(0, 6.28)


def gaussian_at(L, x, y): return L.at(x + np.array([0, .04, -.04, 0, 0]), y + np.array([0, 0, 0, .04, -.04])).mean()


def noise2(x, y): return math.sin(x * 1.3 + 1.7 * math.sin(y * .9)) * .5 + math.sin(y * 1.7 + 1.3 * math.sin(x * 1.1 + 2)) * .5


# ================================================================ coccinella (testa verso +y, z in su, foglia a z=0)
SPOTS = [(0, .80, .27, .22), (.665, .36, .185, .205), (-.665, .36, .185, .205), (.385, -.13, .215, .235), (-.385, -.13, .215, .235), (.52, -.74, .165, .185), (-.52, -.74, .165, .185)]


def dome(a, bf, bb, nf, nb, H, pw=2.35, q=.60, nr=150, nt=720, taper=0.0):
    """Cupola su contorno superellittico, con bordino. Ritorna V (rel. al centro), F, ρ."""
    th = np.arange(nt) / nt * 2 * np.pi; c, s = np.cos(th), np.sin(th); f = zl.smooth(-.5, .5, s); n = nb + (nf - nb) * f; b = np.where(s > 0, bf, bb)
    r = (np.abs(c / a) ** n + np.abs(s / b) ** n) ** (-1 / n); t = np.linspace(0, 1, nr); rho = np.sin(t * np.pi / 2); z = H * np.clip(1 - rho ** pw, 0, 1) ** q
    rho = np.r_[rho, 1.012, 1.018, 1.010, .985]; z = np.r_[z, .004, -.012, -.030, -.040]
    x, y = rho[:, None] * r * c, rho[:, None] * r * s; x = x * (1 - taper * y / bf)
    V = np.stack([x, y, np.broadcast_to(z[:, None], x.shape)], -1).reshape(-1, 3); return V, grid_faces(len(rho), nt, True), np.repeat(rho, nt)


def arcs(V, nt):
    """Coordinate (u, v) quasi senza stiramenti sulla cupola: lunghezza d'arco dal vertice lungo il meridiano."""
    R = V.reshape(-1, nt, 3); s = np.vstack([np.zeros((1, nt)), np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2), 0)]); th = np.arange(nt) / nt * 2 * np.pi
    return {'pu': (s * np.cos(th)).ravel(), 'pv': (s * np.sin(th)).ravel()}


def punct(nt, scale, r0=.10, r1=.36):
    """Punteggiatura della cuticola (fossette fitte e minuscole) + microreticolo: altezza 0..1."""
    uv = node(nt, 'CombineXYZ', {0: node(nt, 'Attribute', attribute_name='pu').outputs['Factor'], 1: node(nt, 'Attribute', attribute_name='pv').outputs['Factor']}).outputs[0]
    v = node(nt, 'TexVoronoi', {'Vector': uv, 'Scale': scale, 'Randomness': .8}, voronoi_dimensions='2D'); return uv, node(nt, 'MapRange', {0: v.outputs['Distance'], 1: r0, 2: r1, 3: 0, 4: 1}, interpolation_type='SMOOTHSTEP').outputs[0]


def shell_mat(name):
    """Elitre: rosso-arancio lucido ma organico, punteggiatura fitta, macchie nere dal contorno morbido, sutura; verso il bordo più scure e satinate."""
    m, b = zl.material(name, rough=.40, coat=1, sss=.10, sss_radius=(1, .22, .08), sss_scale=.035); nt = m.node_tree; I = b.inputs; I['Coat IOR'].default_value = 1.5
    tc = node(nt, 'TexCoord').outputs['Object']; sd = node(nt, 'Attribute', attribute_name='spot').outputs['Factor']; su = node(nt, 'Attribute', attribute_name='sut').outputs['Factor']; wh = node(nt, 'Attribute', attribute_name='white').outputs['Factor']; rho = node(nt, 'Attribute', attribute_name='rho').outputs['Factor']
    rim = lambda a, b_, e0=.70, e1=1.0: node(nt, 'MapRange', {0: rho, 1: e0, 2: e1, 3: a, 4: b_}, interpolation_type='SMOOTHSTEP').outputs[0]
    n1 = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 2.2, 'Detail': 4}); n2 = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 4.5, 'Detail': 1}); n3 = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 60, 'Detail': 3}); uv, pit = punct(nt, 56, .06, .30)
    red = mixc(nt, node(nt, 'MapRange', {0: n1.outputs[0], 1: .35, 2: .68}).outputs[0], '#9a1003', '#c12506'); red = mixc(nt, rim(0, .50), red, '#860b04')
    red = mixc(nt, node(nt, 'MapRange', {0: n3.outputs[0], 1: .35, 2: .7, 3: 0, 4: .28}).outputs[0], red, '#7c0c02'); red = mixc(nt, node(nt, 'MapRange', {0: pit, 1: 0, 2: 1, 3: .45, 4: 0}).outputs[0], red, '#6a0901')      # pigmento irregolare, fossette più scure
    wob = node(nt, 'Math', {0: node(nt, 'Math', {0: n2.outputs[0], 1: .030, 2: sd}, operation='MULTIPLY_ADD').outputs[0], 1: node(nt, 'Math', {0: n3.outputs[0], 1: .010}, operation='MULTIPLY').outputs[0]}, operation='ADD').outputs[0]
    ring = node(nt, 'MapRange', {0: wob, 1: .014, 2: .038, 3: .6, 4: 0}, interpolation_type='SMOOTHSTEP'); sp = node(nt, 'MapRange', {0: wob, 1: .009, 2: .023, 3: 1, 4: 0}, interpolation_type='SMOOTHSTEP')
    c = mixc(nt, node(nt, 'MapRange', {0: wh, 1: -.03, 2: .03, 3: 1, 4: 0}).outputs[0], red, '#dccba2'); c = mixc(nt, ring.outputs[0], c, '#4a0602'); c = mixc(nt, sp.outputs[0], c, '#0c0908')
    c = mixc(nt, node(nt, 'MapRange', {0: su, 1: .004, 2: .016, 3: .9, 4: 0}).outputs[0], c, '#1c0402'); nt.links.new(c, I['Base Color'])
    nt.links.new(rim(.80, .08, .55, .93), I['Coat Weight']); nt.links.new(rim(.085, .30), I['Coat Roughness']); nt.links.new(rim(.40, .55), I['Roughness']); nt.links.new(rim(.40, .05, .50, .90), I['Specular IOR Level'])
    mic = node(nt, 'TexNoise', {'Vector': uv, 'Scale': 170, 'Detail': 2}); hh = node(nt, 'Math', {0: mic.outputs[0], 1: .16, 2: pit}, operation='MULTIPLY_ADD').outputs[0]
    b0 = node(nt, 'Bump', {'Height': n1.outputs[0], 'Strength': .35, 'Distance': .02}); b1 = node(nt, 'Bump', {'Height': hh, 'Strength': .24, 'Distance': .003, 'Normal': b0.outputs[0]}); nt.links.new(b1.outputs[0], I['Normal'])
    b2 = node(nt, 'Bump', {'Height': hh, 'Strength': .10, 'Distance': .003, 'Normal': b0.outputs[0]}); nt.links.new(b2.outputs[0], I['Coat Normal']); return m


def ladybug(L, cx, cy, yaw, scale):
    root = bpy.data.objects.new('Coccinella', None); bpy.context.collection.objects.link(root); bx, by, _ = P(cx, cy); z0 = float(L.at(bx, by)[0]) + .02
    root.location = (bx, by, z0); root.rotation_euler = (math.radians(3), math.radians(-2), yaw); root.scale = (scale,) * 3
    M = root.matrix_basis.copy()
    sdf = lambda x, y, X, Y, rx, ry: (np.hypot((x - X) / rx, (y - Y) / ry) - 1) * min(rx, ry)
    # --- elitre
    V, F, rho = dome(1.13, 1.10, 1.34, 2.35, 2.02, .98); uv = arcs(V, 720); x, y = V[:, 0], V[:, 1]
    V[:, 2] -= .030 * np.exp(-np.abs(x) / .022) * np.clip((1 - rho) * 30, 0, 1); V[:, 2] += .36
    gap = np.clip((-y - 1.0) / .34, 0, 1) ** 2 * .02; V[:, 0] += np.sign(x) * gap          # punta posteriore appena divaricata
    spot = np.min([sdf(x, y, *s) for s in SPOTS], 0); white = np.min([sdf(x, y, sx * .37, 1.0, .20, .10) for sx in (-1, 1)], 0)
    o = mesh('Elitre', V, F, [shell_mat('elitre')], {'spot': spot, 'sut': np.where(y > .95, 9, np.abs(x)), 'white': white, 'rho': rho, **uv}); o.parent = root; shell = V[rho < .80]
    # --- pronoto nero con macchie chiare agli angoli anteriori
    V, F, rho = dome(.80, .40, .36, 2.9, 2.5, .36, nr=70, nt=360, taper=.20); uv = arcs(V, 360); x, y = V[:, 0].copy(), V[:, 1].copy()
    V[:, 1] += -.05 * np.exp(-(x / .34) ** 2) * (y > 0) * (y / .4) ** 2 + .05 * np.abs(x / .8) ** 2 * np.clip(y / .4, -1, 1) * -1 * (y < 0)
    ps = np.min([sdf(x * .92 + sx * y * .35 * -1, y, sx * .60, .16, .20, .235) for sx in (-1, 1)], 0); V[:, 2] += .47 - .42 * V[:, 1] - .10 * np.abs(x) ** 2; V[:, 1] += 1.24
    mk, b = zl.material('pronoto', rough=.3, coat=1); nt = mk.node_tree; b.inputs['Coat Roughness'].default_value = .10; tc = node(nt, 'TexCoord').outputs['Object']
    a = node(nt, 'Attribute', attribute_name='spot').outputs['Factor']; n2 = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 7, 'Detail': 2}); w = node(nt, 'Math', {0: n2.outputs[0], 1: .05, 2: a}, operation='MULTIPLY_ADD')
    nt.links.new(mixc(nt, node(nt, 'MapRange', {0: w.outputs[0], 1: .008, 2: .046, 3: 1, 4: 0}, interpolation_type='SMOOTHSTEP').outputs[0], '#0a0909', '#e3d8b8'), b.inputs['Base Color'])
    uv_, pit = punct(nt, 64, .06, .32); mic = node(nt, 'TexNoise', {'Vector': uv_, 'Scale': 190, 'Detail': 2}); bp = node(nt, 'Bump', {'Height': node(nt, 'Math', {0: mic.outputs[0], 1: .3, 2: pit}, operation='MULTIPLY_ADD').outputs[0], 'Strength': .20, 'Distance': .003}); nt.links.new(bp.outputs[0], b.inputs['Normal']); nt.links.new(bp.outputs[0], b.inputs['Coat Normal'])
    o = mesh('Pronoto', V, F, [mk], {'spot': ps, **uv}); o.parent = root
    # --- corpo, testa, occhi, antenne, palpi, zampe
    blk, b = zl.material('chitina', '#0c0a09', rough=.32, coat=.6); b.inputs['Coat Roughness'].default_value = .12; nt = blk.node_tree
    v = node(nt, 'TexNoise', {'Vector': node(nt, 'TexCoord').outputs['Object'], 'Scale': 120, 'Detail': 3}); bp = node(nt, 'Bump', {'Height': v.outputs[0], 'Strength': .17, 'Distance': .005}); nt.links.new(bp.outputs[0], b.inputs['Normal'])
    brown, _ = zl.material('ambra', '#3a1c0a', rough=.35, coat=.5, sss=.2, sss_scale=.03); cream, b = zl.material('testa', rough=.32, coat=.7); b.inputs['Coat Roughness'].default_value = .12; nt = cream.node_tree; tc = node(nt, 'TexCoord').outputs['Object']      # testa nera con le due macchie chiare (attributo 'a')
    n2 = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 9, 'Detail': 1}); w = node(nt, 'Math', {0: n2.outputs[0], 1: .05, 2: node(nt, 'Attribute', attribute_name='a').outputs['Factor']}, operation='MULTIPLY_ADD'); nt.links.new(mixc(nt, node(nt, 'MapRange', {0: w.outputs[0], 1: .01, 2: .06, 3: 1, 4: 0}, interpolation_type='SMOOTHSTEP').outputs[0], '#0b0a09', '#e3d8b8'), b.inputs['Base Color'])
    v = node(nt, 'TexVoronoi', {'Vector': tc, 'Scale': 80}); mr = node(nt, 'MapRange', {0: v.outputs['Distance'], 1: .08, 2: .4, 3: 0, 4: 1}, interpolation_type='SMOOTHSTEP'); bp = node(nt, 'Bump', {'Height': mr.outputs[0], 'Strength': .16, 'Distance': .003}); nt.links.new(bp.outputs[0], b.inputs['Normal']); nt.links.new(bp.outputs[0], b.inputs['Coat Normal'])
    eye, b = zl.material('occhio', '#070606', rough=.2, coat=1); nt = eye.node_tree; v = node(nt, 'TexVoronoi', {'Vector': node(nt, 'TexCoord').outputs['Object'], 'Scale': 60}); bp = node(nt, 'Bump', {'Height': v.outputs['Distance'], 'Strength': .5, 'Distance': .006, }); bp.invert = True; nt.links.new(bp.outputs[0], b.inputs['Coat Normal'])
    g = Geo(); ant = []; g.ell((0, -.05, .34), (1.04, 1.16, .20)); g.ell((0, 1.15, .32), (.62, .38, .18)); g.ell((0, 1.56, .36), (.40, .31, .27), seg=128, mat=2, a=lambda v: np.min([(np.linalg.norm((v - (q * .50, .33, .80)) / (.135, .20, .20), axis=1) - 1) * .135 for q in (-1, 1)], 0)); g.ell((0, 1.80, .27), (.21, .13, .13)); g.ell((0, 1.89, .22), (.13, .07, .08), mat=1)
    for s in (-1, 1):
        g.ell((s * .315, 1.60, .42), (.115, .155, .15), mat=3, seg=32)
        an = np.array([(.27, 1.72, .32), (.38, 1.86, .36), (.53, 1.95, .38), (.66, 2.00, .37), (.76, 2.02, .35)]) * (s, 1, 1); p, _ = spline(an, np.ones(5), 3); r = [.040, .034, .030, .028, .028, .028, .029, .031, .036, .046, .056, .058, .040]
        for i in range(12): d = p[i + 1] - p[i]; ant += [(p[i] + d * f, r[i], d / np.linalg.norm(d)) for f in (.35, .75)]; g.tube([p[i] + d * .04, p[i] + d * .5, p[i] + d * .93], [r[i] * .72, r[i], r[i] * 1.06], 12, 1 if i < 8 else 0, 3)
        g.tube(np.array([(.14, 1.84, .22), (.185, 1.90, .19), (.20, 1.94, .15)]) * (s, 1, 1), [.026, .030, .034], 10, 1); g.ell((s * .205, 1.965, .13), (.045, .05, .030), mat=0, seg=20)
    Mi = M.inverted(); jr = np.random.default_rng(7); H = []; hr = np.random.default_rng(8)
    for q, w_, dr in ant:                                            # setole finissime sulle antenne
        v = hr.normal(0, 1, (9, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); H.append(np.hstack([q + v * w_ * .9, q + v * (w_ + .020) + dr * .022]))
    for (hip, knee, ank, toe) in LEGS:
        for s in (-1, 1):
            j = lambda k: np.array([jr.uniform(-k, k), jr.uniform(-k, k), 0]); S = np.array([s, 1, 1]); h0, k0, a0, t0 = np.array(hip) * S, (np.array(knee) + j(.06)) * S, (np.array(ank) + j(.09)) * S, (np.array(toe) + j(.12)) * S
            for q, dz in ((t0, .035), (a0, .10)): w = M @ Vector(q); w.z = float(L.at(w.x, w.y)[0]) + dz * scale; q[:] = Mi @ w
            g.tube([h0, h0 * .55 + k0 * .45 + (0, 0, .05), h0 * .12 + k0 * .88 + (0, 0, .02), k0], [.075, .100, .078, .054], 16)
            g.tube([k0, k0 * .6 + a0 * .4 + (0, 0, .02), a0 * .85 + k0 * .15, a0], [.048, .055, .050, .040], 14); u = (t0 - a0)
            for f0, f1, r0, r1 in ((.03, .36, .030, .052), (.36, .62, .028, .050), (.60, 1.0, .022, .034)): g.tube([a0 + u * f0, a0 + u * (f0 + f1) / 2, a0 + u * f1], [r0, (r0 + r1) / 2, r1], 10, 1 if f0 > .3 else 0, 3, flat=.7)
            d = u / np.linalg.norm(u); n = np.array([-d[1], d[0], 0])
            for e in (-1, 1): g.tube([t0 - d * .01, t0 + d * .05 + n * e * .03 + (0, 0, .018), t0 + d * .085 + n * e * .042 - (0, 0, .012)], [.014, .011, .003], 6, 1, 3)
            for A, B, cnt, rr in ((k0, a0, 46, .05), (a0, t0, 30, .035), (h0, k0, 26, .09)):       # setole
                f = jr.uniform(.08, 1, cnt)[:, None]; v = jr.normal(0, 1, (cnt, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); ax = (B - A) / np.linalg.norm(B - A); v = v - (v @ ax)[:, None] * ax * .4
                r = A + (B - A) * f + v * rr * .9; H.append(np.hstack([r, r + v * .035 + ax * .055]))
    o = g.obj('Corpo', [blk, brown, cream, eye]); o.parent = root
    H = np.vstack(H); hm, _ = zl.material('setole', '#6b5238', rough=.4); o = hairs('Setole', H[:, :3], H[:, 3:], np.zeros((len(H), 3)), np.where(np.arange(len(H)) < 9 * len(ant), .0015, .0030), hm, 3); o.parent = root
    return root, shell


LEGS = [((.52, 1.02, .30), (1.12, 1.30, .44), (1.36, 1.66, .10), (1.44, 1.94, .035)), ((.85, .30, .30), (1.42, .42, .46), (1.80, .22, .10), (2.04, .06, .035)), ((.75, -.45, .30), (1.36, -.72, .46), (1.66, -1.20, .10), (1.76, -1.50, .035))]


def aphids(L, rng):
    """Afidi (la preda): corpi a pera translucidi, sifoni, zampe sottili."""
    m, b = zl.material('afide', '#a8bd4c', rough=.34, sss=.7, sss_radius=(.8, 1, .25), sss_scale=.05, coat=.35); nt = m.node_tree; tc = node(nt, 'TexCoord').outputs['Object']; n = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 5, 'Detail': 3})
    a = node(nt, 'Attribute', attribute_name='a').outputs['Factor']; c = mixc(nt, node(nt, 'MapRange', {0: n.outputs[0], 1: .35, 2: .65}).outputs[0], '#73962a', '#aebf4c'); nt.links.new(mixc(nt, a, c, '#3a2f14'), b.inputs['Base Color'])
    f = node(nt, 'TexNoise', {'Vector': tc, 'Scale': 40, 'Detail': 2}); bp = node(nt, 'Bump', {'Height': f.outputs[0], 'Strength': .25, 'Distance': .02}); nt.links.new(bp.outputs[0], b.inputs['Normal']); ey, _ = zl.material('occhio_afide', '#2a0805', rough=.2, coat=1)
    out = []
    for k in range(3):
        g = Geo()
        def pear(v): v = v.copy(); y = v[:, 1]; w = 1 - .30 * np.clip(y, -.2, 1) ; w = w * (1 + .022 * np.sin(y * 21) * (np.abs(v[:, 2]) < 2)); v[:, 0] *= w; v[:, 2] *= w; return v
        g.ell((0, -.08, .20), (.27, .42, .23), seg=56, fn=pear); g.ell((0, .34, .19), (.15, .11, .12), seg=32); g.tube([(0, -.46, .20), (0, -.55, .19)], [.045, .018], 10)
        for q in (-1, 1):
            g.ell((q * .125, .36, .22), (.03, .032, .03), mat=1, seg=16); g.tube([(q * .15, -.30, .34), (q * .19, -.40, .42), (q * .20, -.47, .46)], [.028, .020, .022], 9, 0, 3, a=[.55]); j = rng.uniform(-.05, .05, 8)
            g.tube([(q * .07, .43, .20), (q * .16, .50, .26), (q * .30, .36 + j[0], .30), (q * .40, .08 + j[1], .30), (q * .44, -.18 + j[2], .28)], [.016, .013, .010, .008, .005], 7, 0, 4, a=.25)
            for (y0, y1, y2, x1, x2) in ((.22, .40, .52, .30, .44), (.08, .10, .04, .36, .54), (-.05, -.24, -.50, .36, .50)): e = rng.uniform(-.05, .05); g.tube([(q * .14, y0, .14), (q * x1, y1 + e, .28), (q * (x2 - .03), y2 + e, .05), (q * (x2 + .05), y2 + e * 1.3 + .05 * np.sign(y2), .012)], [.020, .017, .011, .008], 7, 0, 5, a=.18)
        out.append(g.obj(f'afide{k}', [m, ey], link=False).data)
    for i, (x, y, a, z) in enumerate(((742, 428, 40, .52), (786, 446, 150, .40), (758, 476, 85, .33), (826, 420, 20, .44), (716, 462, -30, .26), (596, 832, 70, .40), (640, 846, 10, .28))):
        o = bpy.data.objects.new('afide', out[i % 3]); bpy.context.collection.objects.link(o); bx, by, _ = P(x, y); o.location = (bx, by, float(L.at(bx, by)[0])); o.scale = (z,) * 3; o.rotation_euler = (rng.uniform(-.08, .08), rng.uniform(-.08, .08), math.radians(a))


def trichomes(L, avoid, rng, n=2600):
    """Peluria fine e curva, quasi tutta lungo le nervature."""
    p = rng.uniform(-5.2, 5.2, (60000, 2)); u = (L.n - 1) / (2 * E); v = map_coordinates(L.vein, [(p[:, 1] + E) * u, (p[:, 0] + E) * u], order=1); port = P(640, 690)
    ok = (rng.random(len(p)) < .012 + .55 * v) & (np.hypot(p[:, 0] - port[0], p[:, 1] - port[1]) > .3)
    for a, b, q in avoid[:1]: ok &= np.hypot(p[:, 0] - a, p[:, 1] - b) > q * .85
    p = p[ok][:n]; n = len(p); z = L.at(p[:, 0], p[:, 1]); root = np.column_stack([p, z - .004]); a = rng.normal(.9, 1.1, n); l = rng.uniform(.05, .15, n)
    d = np.column_stack([np.cos(a), np.sin(a), rng.uniform(.8, 2.2, n)]); d /= np.linalg.norm(d, axis=1, keepdims=True); m = bpy.data.materials.new('peluria'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    t = node(nt, 'BsdfTranslucent', {0: lin('#cfe0a8')}); g = node(nt, 'BsdfPrincipled', {'Base Color': lin('#b9cf8c'), 'Roughness': .3}); tr = node(nt, 'BsdfTransparent'); x = node(nt, 'MixShader', {0: .5, 1: t.outputs[0], 2: g.outputs[0]}); y = node(nt, 'MixShader', {0: .55, 1: x.outputs[0], 2: tr.outputs[0]}); nt.links.new(y.outputs[0], node(nt, 'OutputMaterial').inputs[0])
    hairs('Peluria', root, root + d * l[:, None], np.column_stack([-np.sin(a) * l * .25, np.cos(a) * l * .25, l * .15]), rng.uniform(.0018, .0030, n), m, 6)


def dust(L, bug, shell):
    """Granelli di polline e qualche pelucco: sulle foglie vere e sul dorso degli insetti ce n'è sempre."""
    rng = np.random.default_rng(77); m, b = zl.material('polline', rough=.6, sss=.3, sss_radius=(1, .8, .3), sss_scale=.01); nt = m.node_tree
    nt.links.new(mixc(nt, node(nt, 'ObjectInfo').outputs['Random'], '#b8892a', '#b9a467'), b.inputs['Base Color']); g = Geo(); g.ell((0, 0, 0), (1, .86, .8), seg=14); me = g.obj('granello', [m], link=False).data
    port = P(640, 690); pts = [(x, y, float(L.at(x, y)[0]), rng.uniform(.0022, .0048)) for x, y in rng.uniform(-4.9, 4.9, (600, 2)) if noise2(x * 2.1 + 3, y * 2.3) > .15 and np.hypot(x - port[0], y - port[1]) > .3]
    for p, par in [(p, None) for p in pts] + [((*v, rng.uniform(.0022, .0042)), bug) for v in shell[rng.integers(0, len(shell), 34)]]:
        o = bpy.data.objects.new('polline', me); bpy.context.collection.objects.link(o); o.parent = par; r = p[3]; o.location = (p[0], p[1], p[2] + r * .35); o.scale = (r,) * 3; o.rotation_euler = rng.uniform(0, 6.28, 3)


def dapple():
    """Ombre morbide di altre foglie fuori campo: luce di sottobosco, profondità."""
    m, b = zl.material('fronda', '#1c3a12', rough=.8, alpha=.7); d = np.array((-1, .85, 1.25)); d /= np.linalg.norm(d)
    for x, y, a, l, w, h in ((905, 905, 40, 2.6, 1.0, 7), (985, 720, 75, 2.2, .75, 8), (150, 845, -25, 2.0, .60, 7), (60, 640, 10, 1.7, .6, 9), (60, 60, 60, 1.9, .9, 8), (560, 985, -80, 1.8, .6, 8)):
        t = np.linspace(-1, 1, 41); e = w * (1 - t ** 2) ** .8 * (1 - .25 * t); u = np.vstack([np.stack([t * l, e], 1), np.stack([t * l, -e], 1)]); c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); V = np.column_stack([u[:, 0] * c - u[:, 1] * s, u[:, 0] * s + u[:, 1] * c, .15 * u[:, 0]]) + np.array(P(x, y)) + d * h
        k = np.arange(40); o = mesh('Fronda', V, np.stack([k, k + 1, 41 + k + 1, 41 + k], 1), [m]); o.visible_camera = o.visible_glossy = o.visible_transmission = False


def build():
    s = zl.reset(6); rng = np.random.default_rng(606); hdri('forest', .36, (0, 0, 120))
    L = Leaf(); L.obj(leaf_material(L))
    C = P(378, 372); var = drop_meshes(rng); bug = ladybug(L, 378, 372, math.radians(-38), .93)
    avoid = [(C[0], C[1], 1.55), (C[0] + .95, C[1] + 1.15, .85)]
    aphids(L, rng); avoid += [(*P(774, 446)[:2], .85), (*P(615, 838)[:2], .5)]; drops(L, avoid, rng, var); trichomes(L, avoid, rng); dust(L, *bug)
    zl.sun((-1, .85, 1.25), 3.6, 3.5, (1, .95, .86)); zl.area((-6.2, 6.6, 9.4), (0, 0, 0), 2.0, 950, (1, .97, .92))
    dapple(); zl.camera(persp=22)


if __name__ == '__main__':
    zl.main(6, build, details=[(640, 690, 240)])
