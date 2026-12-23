"""9 — Atomo: orbitale reale dell'idrogeno (n, l=2, m=0), densità radiale r²|ψ|² integrata lungo la linea di vista.
Nebbia luminosa a filamenti + isosuperfici traslucide + milioni di posizioni dell'elettrone estratte da |ψ|² (metodo Monte Carlo).
Al centro il nucleo: gli stessi 44 nucleoni del mondo 10, nella stessa posizione e 10 volte più piccoli, tracciati in numpy con lo stesso vetro
(stesso rumore di Blender): quando il mondo 10 appare in dissolvenza combacia. Tutto a strisce: a 5200 px bastano ~2 GB.
Prove veloci: W9_DENS (celle di nebbia per unità), W9_NZ (fette), W9_THR (processi); W9_FULL=1 disegna un ritaglio come nell'intero."""
import math, os
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from PIL import Image
import zl

NN, ANG = 5, 'dxz'                          # numero quantico principale e parte angolare reale
EUL = (62, 18, 24)
BGC = (np.array([7, 10, 24]) / 255) ** 2.2
YL = dict(pz=(1, lambda x, y, z: z), dz2=(2, lambda x, y, z: 1.5 * z * z - .5), dxy=(2, lambda x, y, z: 1.732 * x * y), dxz=(2, lambda x, y, z: 1.732 * x * z),
          fz3=(3, lambda x, y, z: 2.5 * z ** 3 - 1.5 * z), fxyz=(3, lambda x, y, z: 3.873 * x * y * z), fzx=(3, lambda x, y, z: 1.936 * z * (x * x - y * y)), fxz2=(3, lambda x, y, z: .612 * x * (5 * z * z - 1) * 1.4))
f32 = lambda v: np.asarray(v, np.float32)
CLOSE = lambda w: w < 600 and 'W9_FULL' not in os.environ       # primo piano (o ritaglio di prova): nebbia più fitta e pulviscolo in più


def setup():
    global M, LL, YF, KR, CO
    from scipy.special import genlaguerre
    M = [[float(v) for v in r] for r in Rotation.from_euler('xyz', EUL, degrees=True).as_matrix()]; LL, YF = YL[ANG]
    CO = [float(c) for c in genlaguerre(NN - LL - 1, 2 * LL + 1).coeffs[::-1]]
    rho = np.linspace(.01, 40, 4000); d = (rho ** (LL + 1) * np.exp(-rho / 2) * np.polyval(CO[::-1], rho)) ** 2
    KR = float(rho[np.flatnonzero(d > .16 * d.max())[-1]] / 3.35)             # la nube finisce a ~335 unità dal nucleo


def psi(x, y, z):
    """r·R(r)·Y(θ,φ) nel sistema dell'orbitale."""
    r = np.sqrt(x * x + y * y + z * z) + 1e-6; rho = KR * r; lag = 0
    for c in CO[::-1]: lag = lag * rho + c
    return rho ** (LL + 1) * np.exp(-rho / 2) * lag * YF(x / r, y / r, z / r)


def local(X, Y, z): return [X * M[0][k] + Y * M[1][k] + z * M[2][k] for k in range(3)]


setup()
_n = None
def norm():
    global _n
    if _n is None:
        g = np.linspace(-4, 4, 90); X, Y, Z = np.meshgrid(g, g, g); _n = float(np.percentile(psi(X, Y, Z) ** 2, 99.8))
    return _n


def noise(seed, slope, m):
    """Rumore 3D periodico a legge di potenza: 96 armoniche ricampionate (spettro con zeri) su m³ punti, così da vicino non si vedono gli spigoli della griglia."""
    n = 96; f = np.fft.fftfreq(n); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2); k[0, 0, 0] = 1
    s = (np.fft.rfftn(np.random.default_rng(seed).normal(size=(n, n, n))) * k ** -slope * (k > 1.5 / n)).astype(np.complex64)
    if m > n:
        b = np.zeros((m, m, m // 2 + 1), np.complex64); h = n // 2; i = np.r_[0:h, m - h + 1:m]; j = np.r_[0:h, h + 1:n]; b[np.ix_(i, i, np.arange(h))] = s[np.ix_(j, j, np.arange(h))]; s = b
    from scipy.fft import irfftn
    a = irfftn(s, (m, m, m), axes=(0, 1, 2), overwrite_x=True); return (a / a.std()).astype(np.float32)


_v = {}
def tex3(X, Y, Z, scale, off=0.0, kind=0):
    """Campiona il rumore in (X, Y, Z)·scale. kind 0 = increspature della nebbia, 1 = campo liscio dei veli."""
    if kind not in _v: _v[kind] = noise((99, 12)[kind], (1.75, 2.6)[kind], 384)
    v = _v[kind]; n = len(v); q = np.empty((3, np.size(X)), np.float32)
    for i, c in enumerate((X, Y, Z)): q[i] = np.mod(np.ravel(c) * (scale * n) + off * n * (i + 1.7), n)
    return map_coordinates(v, q, order=1, mode='grid-wrap').reshape(np.shape(X))


RP = f32([[.003, .016, .20], [.016, .15, .95], [.07, .50, 1.30], [.42, .92, 1.5]])          # fase +: indaco → azzurro → bianco
RN = f32([[.045, .003, .19], [.30, .018, .86], [.84, .10, 1.12], [1.15, .44, 1.40]])          # fase −: viola → magenta → bianco rosato
def ramp(t, R):
    t = np.clip(t, 0, .999) * 3; i = t.astype(int); f = (t - i)[:, None]; return R[i] * (1 - f) + R[i + 1] * f


def sheet(a, b, k):
    """Media esatta di exp(-k|v|) fra due fette consecutive (v va da a a b): veli sottilissimi senza righe di campionamento."""
    F = lambda v: np.sign(v) * (1 - np.exp(-k * np.abs(v))) / k; d = b - a; s = np.abs(d) < 2e-3
    return np.where(s, np.exp(-k * np.abs(b)), (F(b) - F(a)) / np.where(s, 1, d))


def cloud(x, y, w, n, r0, r1, nz):
    """Marcia dei raggi (righe r0..r1 di n): emissione + assorbimento, luce dall'alto a sinistra, bordi appena accennati delle isosuperfici."""
    g = f32((np.arange(n) + .5) / n - .5); gy = f32((np.arange(r0 - 1, r1 + 1) + .5) / n - .5)
    X, Y = np.meshgrid(f32((x - 500 + g * w) / 100), f32(-(y - 500 + gy * w) / 100)); h = float(w / 100 / n)
    zs = np.linspace(3.9, -3.9, nz); dz = float(zs[0] - zs[1]); nn = norm(); Lx, Ly, Lz = -.62, .55, .56
    H = r1 - r0; acc = np.zeros((H * n, 3), np.float32); T = np.ones(H * n, np.float32); XX, YY = X[1:-1].ravel(), Y[1:-1].ravel()
    PV = np.full((3, H * n), np.nan, np.float32)                                                                             # valore dei campi dei veli nella fetta precedente
    f = lambda z: psi(*local(X, Y, float(z)))
    fa, fb = f(zs[0] + dz), f(zs[0])
    for z in zs:
        z = float(z); fc = f(z - dz); s = fb[1:-1]; q = s * s / nn; m = np.flatnonzero(q > .002)
        if len(m):
            s1 = s.ravel()[m]; q = q.ravel()[m]; sg = np.sign(s1)
            gx = (np.gradient(fb[1:-1], h, axis=1).ravel()[m]) * sg; gyy = ((fb[:-2] - fb[2:]) / (2 * h)).ravel()[m] * sg; gz = ((fa - fc)[1:-1].ravel()[m]) / (2 * dz) * sg
            gn = np.sqrt(gx * gx + gyy * gyy + gz * gz) + 1e-9; nv = -gz / gn                                                       # normale uscente
            lit = np.clip(.5 + .5 * (-gx * Lx - gyy * Ly - gz * Lz) / gn, 0, 1) ** 2; rim = (1 - np.abs(nv)) ** 2
            xm, ym = XX[m], YY[m]; zm = np.full_like(xm, z)
            w1 = tex3(xm, ym, zm, .23); xa, ya, za = xm + .10 * w1, ym - .10 * w1, zm + .08 * w1; no = tex3(xa, ya, za, .62)
            w2 = tex3(xa, ya, za, .31, .43)
            xb, yb, zb = xa + .07 * no + .16 * w2, ya + .07 * w2 - .10 * no, za - .06 * no; fi = tex3(xb, yb, zb, 1.35, .37)
            pm = (xm + .30 * w2, ym + .24 * w1, zm - .22 * w2); fil = 0                                                          # veli sottili come seta: dove un campo liscio cambia segno
            for j, (sc, of, ks, wt) in enumerate(((.25, .13, 14., 1.35), (.60, .57, 11., .52), (.19, .83, 3.2, 0.))):
                v = tex3(*pm, sc, of, 1) + (.15 * fi if j == 1 else .035 * fi); v0 = PV[j][m]; v0 = np.where(np.isnan(v0), v, v0); PV[j][:] = np.nan; PV[j][m] = v; k = sheet(v0, v, ks); fil = fil + wt * k
            gap = 1 - .82 * k                                                                                                       # corsie scure
            qn = q * np.exp(.56 * w1 + .42 * no + .19 * fi - .17) * gap
            gq = 2 * np.abs(s1) * gn / nn + 1e-6; sh = np.exp(-((q - .05) / (gq * .085 + .003)) ** 2) * np.clip(.62 + .55 * w1 + .30 * no + .22 * fi, .04, 2)
            fog = qn ** 1.4 * (.31 + 6.6 * fil); t = qn * (.30 + .9 * fil) + .06 + .10 * fil
            col = np.where((s1 > 0)[:, None], ramp(t, RP), ramp(t, RN))
            em = fog * (.26 + 1.8 * lit) * 1.5 + sh * rim * (.10 + lit) * .75; k = fog * 1.6 + sh * rim * .25
            acc[m] += (T[m] * dz * em)[:, None] * col; T[m] *= np.exp(-k * dz)
        fa, fb = fb, fc
    return acc.reshape(H, n, 3)


def cloud_map(x, y, w, px):
    """La nebbia intera, calcolata a strisce su più processori: passo ~0,4 unità per l'intero, ~0,12 per i primi piani."""
    from concurrent.futures import ThreadPoolExecutor
    dens = float(os.environ.get('W9_DENS', 8.0 if CLOSE(w) else 2.6)); n = min(px, max(64, int(round(w * dens)))); nz = 170 if CLOSE(w) else 130; nz = int(os.environ.get('W9_NZ', nz))
    norm(); [tex3(*np.zeros((3, 1)), 1., 0., k) for k in (0, 1)]; B = 60; e = [(r, min(r + B, n)) for r in range(0, n, B)]
    with ThreadPoolExecutor(int(os.environ.get('W9_THR', 3))) as ex: return np.concatenate(list(ex.map(lambda b: cloud(x, y, w, n, *b, nz), e)))


# ---------------------------------------------------------------- particelle
_p = None
def particles(N=6000000):
    """Estrazione Monte Carlo da |ψ|²·r² (rigetto), con seme fisso; si addensano nei filamenti della nebbia. Colonne: x, y, z, fase."""
    global _p
    if _p is None:
        rng = np.random.default_rng(9); P = np.empty((N, 4), np.float32); tot = 0; nn = norm()
        while tot < N:
            q = rng.random((1000000, 3), dtype=np.float32) * 8.6 - 4.3; s = psi(*local(q[:, 0], q[:, 1], q[:, 2])); u = rng.random(len(q), dtype=np.float32) * 2.2
            k = np.flatnonzero(u < s * s / nn * 2.2); q, s, u = q[k], s[k], u[k]; w1 = tex3(q[:, 0], q[:, 1], q[:, 2], .23)
            no = tex3(q[:, 0] + .10 * w1, q[:, 1] - .10 * w1, q[:, 2] + .08 * w1, .62); k = u < s * s / nn * np.exp(.55 * w1 + .6 * no - .3); q, s = q[k][:N - tot], s[k][:N - tot]
            P[tot:tot + len(q), :3] = q; P[tot:tot + len(q), 3] = np.sign(s); tot += len(q)
        _p = P, f32(rng.power(.35, N)), rng.random(N, dtype=np.float32)
    return _p


def dust(x, y, w, N=1500000):
    """Pulviscolo finissimo aggiunto solo nei primi piani: stessa distribuzione, ma estratto soltanto nella colonna inquadrata."""
    rng = np.random.default_rng(19); out = []; tot = 0; nn = norm(); a = w / 100
    N = int(N * min(1, (w / 240) ** 2))
    while tot < N:
        q = rng.random((1000000, 3), dtype=np.float32); q = (q - .5) * f32([a, a, 8.6]) + f32([(x - 500) / 100, (500 - y) / 100, 0]); s = psi(*local(q[:, 0], q[:, 1], q[:, 2])); k = np.flatnonzero(rng.random(len(q), dtype=np.float32) < s * s / nn)
        q, s = q[k][:N - tot], s[k][:N - tot]; out.append(np.column_stack([q, np.sign(s)])); tot += len(q)
    return np.vstack(out)


def splat(img, cx, cy, sg, amp, col):
    """Somma macchie gaussiane (posizioni e raggi in pixel), vettorizzata per classi di raggio."""
    hh, ww = img.shape[:2]; q = np.maximum(np.ceil(sg * 3), 1).astype(int)
    for r in np.unique(q):
        o = np.arange(-r, r + 1); ox, oy = np.meshgrid(o, o); ox, oy = ox.ravel(), oy.ravel(); idx = np.flatnonzero(q == r)
        for part in np.array_split(idx, max(1, len(idx) * len(ox) // 3000000 + 1)):
            ix, iy = np.floor(cx[part]).astype(int), np.floor(cy[part]).astype(int)
            xx, yy = ix[:, None] + ox, iy[:, None] + oy; d = (xx + .5 - cx[part, None]) ** 2 + (yy + .5 - cy[part, None]) ** 2
            v = amp[part, None] * np.exp(-d / (2 * sg[part, None] ** 2)); ok = (xx >= 0) & (yy >= 0) & (xx < ww) & (yy < hh); f = (yy * ww + xx)[ok]
            for c in range(3): img[..., c] += np.bincount(f, (v * col[part, None, c])[ok], hh * ww).reshape(hh, ww).astype(np.float32)


def grains(x, y, w, px):
    """Tutte le macchie da disegnare, in pixel: (cx, cy, sigma, ampiezza, colore), ordinate per riga."""
    u = px / w; G = []; mn = .46
    def add(cx, cy, size, amp, col, cut=30):
        k = (cx > -cut) & (cy > -cut) & (cx < px + cut) & (cy < px + cut); size = size[k] * u
        G.append((f32(cx[k]), f32(cy[k]), f32(np.maximum(size, mn)), f32(amp[k] * np.minimum(1, (size / mn) ** 2) ** .62), f32(col[k])))
    def cloudpts(P, b, h, gain, lo, hi):
        cx, cy = (P[:, 0] * 100 + 500 - x + w / 2) * u, (-P[:, 1] * 100 + 500 - y + w / 2) * u; k = (cx > -20) & (cy > -20) & (cx < px + 20) & (cy < px + 20); P, b, h, cx, cy = P[k], b[k], h[k], cx[k], cy[k]
        rr = np.hypot(P[:, 0], P[:, 1]) * 100; dep = P[:, 2]; far = np.abs(dep - .6); size = (lo + hi * b ** 25) * (1 + .06 * far)
        amp = (.05 + .34 * b ** 8 + 1.9 * b ** 60) * (.60 + .16 * (dep + 1)).clip(.15, 1.3) * (1 - zl.smooth(330, 430, rr)) * gain
        base = np.where(P[:, 3:] > 0, f32([.09, .44, 1.25]), f32([.74, .16, 1.15])); hh = (.04 + .80 * (h * b ** .5) ** 4)[:, None]; col = base * (1 - hh) + np.where(P[:, 3:] > 0, f32([.72, .95, 1.2]), f32([1.05, .74, 1.2])) * hh
        add(cx, cy, size, amp, col)
        k = b > .992; add(cx[k], cy[k], size[k] * 4.5, amp[k] * .055, base[k])                                                    # le più luminose hanno un alone minimo
    P, b, h = particles(); cloudpts(P, b, h, .56 if CLOSE(w) else .46, .048, .072)
    if CLOSE(w):
        P = dust(x, y, w); r = np.random.default_rng(23); cloudpts(P, r.power(.35, len(P)) * .93, r.random(len(P)), .40, .034, .03)
    # scie degli elettroni: su archi inclinati attorno al nucleo
    rng = np.random.default_rng(91)
    for (c0, hue, q, rad, ph) in electrons():
        tint = np.array([.12, .44, 1.35]) if hue[0] < .5 else np.array([.88, .17, 1.25]); m = 16000; f = 1 - rng.power(.62, m); a = np.radians(ph - 62 * f)
        c = np.column_stack([rad * np.cos(a), rad * np.sin(a), 0 * a]) @ q.T + rng.normal(size=(m, 3)) * (.004 + .070 * f[:, None] ** 1.15); b = rng.power(.4, m)
        add((c[:, 0] * 100 + 500 - x + w / 2) * u, (-c[:, 1] * 100 + 500 - y + w / 2) * u, .040 + .10 * b ** 10, 1.15 * (1 - f) ** 2.1 * (.08 + .9 * b ** 5), tint * (1 - .35 * b[:, None] ** 8) + .35 * b[:, None] ** 8)
        k = slice(0, 1500); add((c[k, 0] * 100 + 500 - x + w / 2) * u, (-c[k, 1] * 100 + 500 - y + w / 2) * u, 1.0 + 1.5 * f[k], .042 * (1 - f[k]) ** 3, np.tile(tint, (1500, 1)), 100)         # la luce diffusa della scia
    G = [np.concatenate(k) for k in zip(*G)]; o = np.argsort(G[1]); return [k[o] for k in G]


def electrons():
    """Gli elettroni luminosi: (posizione, colore, piano dell'arco, raggio, fase)."""
    out = []
    for rad, inc, az, ph, tone in ((3.15, 38, 30, 28, 0), (2.75, 44, -70, 196, 1), (3.35, 32, 60, 158, 0), (3.0, 47, 110, 206, 0), (1.45, 36, 20, 60, 1), (1.62, 50, -30, 268, 0)):
        q = Rotation.from_euler('xyz', [inc, 0, az], degrees=True).as_matrix(); a = math.radians(ph)
        out.append(((q @ np.array([rad * math.cos(a), rad * math.sin(a), 0])) * 100, np.array([.20, .55, 1.40]) if tone == 0 else np.array([.92, .30, 1.3]), q, rad, ph))
    return out


# ---------------------------------------------------------------- nucleo (mondo 10 in miniatura)
D10, RS, NP, NT = 14.0, .575, 20, 44
LV = np.array([-.64, .68, .36]) / np.linalg.norm([-.64, .68, .36])


def pack():
    """Stessa disposizione dei nucleoni del mondo 10 (w10.pack): posizioni, protoni/neutroni, coppie a contatto, vicini che fanno ombra al riflesso."""
    rng = np.random.default_rng(1010); z = 1.98; q = (D10 - z) / D10
    T = np.array([.60 * q, .30 * q, z]); x = rng.normal(size=(NT, 3)); x *= (2.1 * rng.uniform(.2, 1, NT) ** (1 / 3) / np.linalg.norm(x, axis=1))[:, None]; x[0] = T
    for it in range(1500):
        x *= 1 - .012 * (1 - it / 1500) - .002; x[:, :] += rng.normal(size=x.shape) * .02 * (1 - it / 1500) ** 2; d = x[:, None] - x[None]; r = np.linalg.norm(d, axis=2) + np.eye(NT) * 9
        ov = np.clip(2 * RS * .955 - r, 0, None); x += .5 * (d / r[..., None] * ov[..., None]).sum(1) * .9; x[0] = T
    r = np.linalg.norm(x[:, None] - x[None], axis=2) + np.eye(NT) * 9; A = r < 2 * RS * 1.12; c = np.ones(NT); c[rng.permutation(NT)[:NT - NP]] = -1; c[0] = 1
    if (c > 0).sum() > NP: c[np.flatnonzero(c > 0)[1]] = -1
    e = lambda c: (c[:, None] * c[None] * A).sum()
    for _ in range(4000):
        i, j = rng.integers(1, NT, 2)
        if c[i] != c[j]:
            c2 = c.copy(); c2[i], c2[j] = c[j], c[i]
            if e(c2) <= e(c): c = c2
    B = np.full((NT, 3, 3), 90.); vis = np.ones(NT)
    for i in range(NT):
        h = LV + (np.array([0, 0, D10]) - x[i]) / np.linalg.norm(np.array([0, 0, D10]) - x[i]); p = x[i] + RS * h / np.linalg.norm(h)
        t = (x - p) @ LV; d = np.linalg.norm(x - p - np.clip(t, 0, None)[:, None] * LV, axis=1); d[i] = 9; k = [j for j in np.argsort(d)[:3] if d[j] < RS * 1.9 and t[j] > 0]
        B[i, :len(k)] = x[k]; m = [(d[j] - RS + .25) / .5 for j in k]; vis[i] = .02 + .98 * np.prod([v * v * (3 - 2 * v) for v in np.clip(m, 0, 1)]) ** 2
    return x, c, A, B, vis


def _hash(*k):
    """Hash di Jenkins, come in Cycles (hash_uint2 / hash_uint3)."""
    u = np.uint32; rot = lambda v, s: (v << u(s)) | (v >> u(32 - s)); s = u((0xdeadbeef + (len(k) << 2) + 13) & 0xffffffff)
    a = s + k[0].astype(u); b = s + k[1].astype(u); c = s + k[2].astype(u) if len(k) > 2 else np.full_like(a, s)
    c ^= b; c -= rot(b, 14); a ^= c; a -= rot(c, 11); b ^= a; b -= rot(a, 25); c ^= b; c -= rot(b, 16); a ^= c; a -= rot(c, 4); b ^= a; b -= rot(a, 14); c ^= b; c -= rot(b, 24)
    return c


def perlin(p):
    """Rumore di Perlin 3D identico a quello di Cycles. p = (3, m) float32."""
    i = np.floor(p); f = p - i; i = i.astype(np.int32); X, Y, Z = f; u, v, w = f * f * f * (f * (f * 6 - 15) + 10); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = _hash(i[0] + a, i[1] + b, i[2] + c) & 15; x, y, z = X - a, Y - b, Z - c
                g = np.where(h < 8, x, y); k = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z)); g = np.where(h & 1, -g, g) + np.where(h & 2, -k, k)
                out = out + g * (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w)
    return out * np.float32(.982)


def bnoise(p, scale, detail=3, distortion=1.1):
    """Nodo Noise di Blender (fBM normalizzato, ruvidità .5)."""
    fl = lambda s, c: 100 + 100 * float(_hash(np.array([s], np.float32).view(np.uint32), np.array([c], np.float32).view(np.uint32))[0]) / 4294967295.
    p = p * np.float32(scale); p = p + np.float32(distortion) * np.stack([perlin(p + f32([[fl(s, c)] for c in (0., 1., 2.)])) for s in (0., 1., 2.)])
    t = m = 0.
    for o in range(detail + 1): t = t + perlin(p * np.float32(2 ** o)) * np.float32(.5 ** o); m += .5 ** o
    return .5 * t / m + .5


_lut = 0
def agx(c):
    """Lineare di scena → sRGB con la vista AgX + 'Medium High Contrast' di Blender (legge la tabella che sta nel pacchetto bpy, senza importarlo)."""
    global _lut
    if isinstance(_lut, int):
        try:
            import importlib.util, glob
            f = glob.glob(os.path.join(os.path.dirname(importlib.util.find_spec('bpy').origin), '*', 'datafiles', 'colormanagement', 'luts', 'AgX_Base_sRGB.cube'))[0]
            _lut = f32([[float(v) for v in r.split()] for r in open(f) if r[0] in '0123456789-']).reshape(57, 57, 57, 3)
        except Exception: _lut = None
    if _lut is None: return (1 - np.exp(-1.6 * np.clip(c, 0, None) ** 1.15)) ** (1 / 2.2)                                      # senza bpy: curva simile
    R2020 = np.array([[.6274039, .3292830, .0433131], [.0690973, .9195404, .0113623], [.0163914, .0880133, .8955953]]); IN = np.array([[.856627153, .095121241, .048251606], [.137318973, .761241991, .101439036], [.111898213, .076799419, .811302368]])
    XYZ = np.array([[.4123908, .3575843, .1804808], [.2126390, .7151687, .0721923], [.0193308, .1191948, .9505322]]); EG = np.array([[1.5250528, -.3159135, -.1226583], [-.5091526, 1.3333274, .1382844], [.0957153, .0508974, .7879558]])
    s = c.shape; a = np.clip(c.reshape(-1, 3), 0, None) @ (IN @ R2020).T; a = np.clip((np.log2(np.maximum(a, 1e-9)) + 12.47393) / 25, 0, 1); a = (a - .4) * 1.2 + .4                      # il 'look' lavora nel logaritmo
    a = 2 ** (np.clip(a, 0, 1) * 25 - 12.47393) @ (EG @ XYZ @ np.linalg.inv(IN @ R2020)).T; a = np.clip((np.log2(np.maximum(a, 1e-9)) + 12.47393) / 25, 0, 1) * 56
    v = np.stack([map_coordinates(_lut[..., k], [a[:, 2], a[:, 1], a[:, 0]], order=1, mode='nearest') for k in range(3)], -1) ** 2.4                                                 # tabella → Rec.1886 → sRGB
    return np.where(v < .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055).reshape(s)


PAL = {1: ([.10, .0030, .0040], [1.15, .070, .022], [1.0, .42, .10], [.80, .055, .030], [1.0, .42, .30]), -1: ([.0030, .014, .085], [.022, .22, 1.15], [.16, .62, 1.0], [.035, .20, .95], [.36, .64, 1.0])}


def spheres(gx, gy):
    """Traccia i 44 nucleoni di vetro sulla griglia di raggi gx × gy (unità del mondo 10 / 100). → sRGB, copertura, distanza della prima superficie."""
    x, c, A, B, vis = _P10; X, Y = np.meshgrid(gx, gy); d0 = np.stack([X, Y, np.full_like(X, -D10)], -1).astype(np.float64); ln = np.linalg.norm(d0, axis=-1); d0 /= ln[..., None]; O = np.array([0, 0, D10])
    th = np.full(X.shape, 99.); who = np.full(X.shape, -1)
    for i in range(NT):
        b = d0 @ (O - x[i]); dl = b * b - ((O - x[i]) @ (O - x[i]) - RS * RS); t = np.where(dl > 0, -b - np.sqrt(np.clip(dl, 0, None)), 99); k = t < th; th[k] = t[k]; who[k] = i
    out = np.zeros(X.shape + (3,), np.float32); dot = lambda a, b: (a * b).sum(-1)
    for i in range(NT):
        k = np.nonzero(who == i)
        if not len(k[0]): continue
        nm = 'n' if i == 0 else f'n.{i:03d}'; h = 0
        for ch in nm: h = (h * 37 + ord(ch)) & 0xffffffff
        r = float(_hash(np.array([h], np.uint32), np.array([0], np.uint32))[0]) / 4294967295.; col = [np.array(v) for v in PAL[int(c[i])]]                       # numero casuale dell'oggetto, come in Cycles
        I = d0[k]; pos = O + I * th[k][:, None]; p = (pos - x[i]) / RS; ni = dot(p, I); eta = 1 / 1.33; d = eta * I - (eta * ni + np.sqrt(np.clip(1 - eta * eta * (1 - ni * ni), 0, None)))[:, None] * p; acc = 0
        for t, wt, fr, ph, pw in ((.08, .55, 1.7, .0, 20.0), (.20, .30, 3.6, 5.3, 26.0), (.30, .9, 1.25, 3.1, 22.0), (.58, 1.0, 1.0, 6.7, 22.0), (.80, .34, 2.9, 8.1, 24.0), (.95, .85, .85, 9.9, 18.0)):
            q = p + d * t; n = bnoise(f32(q + r * np.array([31., 77., 53.]) + [ph, ph * .7, -ph]).T, fr); rg = np.clip(1 - np.abs(2 * n - 1), 0, 1)
            acc = acc + (rg ** pw * .82 + rg ** (6 * pw) * .55) * (np.clip(1 - np.linalg.norm(q, axis=1), 0, None) * .9 + .45) * wt
        fil = acc * .62; fac = 1 - np.abs(ni); e = (col[0] * (1 - fil[:, None]) + col[1] * fil[:, None]) * (fac ** 2.2 * 1.25 + .42)[:, None] + col[3] * (fac ** 3.4)[:, None]
        oc = np.zeros(len(p))
        for j in np.flatnonzero(A[i]):                                                                                                                          # interstizi fra nucleoni vicini
            v = x[j] - pos; dj = np.linalg.norm(v, axis=1); oc = np.maximum(oc, np.clip(dot(v, p) / dj, 0, 1) * np.clip(1 - (dj - RS) / .26, 0, 1) ** .7)
        ca = np.clip(-dot(p + d * (-2 * dot(p, d))[:, None], LV), 0, None)
        e = e + np.array([1.0, .24, .08]) * (np.clip(oc * .9, 0, 1) ** 2.6 * (fil * .75 + .16))[:, None] + col[2] * (np.minimum(fil, 1.4) ** 4 * .13)[:, None] + col[1] * ((ca ** 9 * .40 + ca ** 60 * .7) * (fil * .8 + .25))[:, None]
        e *= (.28 + .72 * np.clip((pos[:, 2] + 1.6) / 3.5, 0, 1))[:, None]
        rl = I - 2 * ni[:, None] * p; c1 = 1 - rl @ LV; r1, r2 = (r * 17.3) % 1, (r * 41.7) % 1
        hl = np.exp(c1 * (-90 * r1 - 110)) * 9 + .90 * np.exp(-45 * c1) + .16 * np.exp(-15 * c1) + .03 * np.exp(-5 * c1)
        for b in B[i]:
            v = b - pos; t = np.clip(dot(v, rl), 0, None); ds = np.linalg.norm(v - rl * t[:, None], axis=1); w = t * .22 + .08; f = np.clip((ds - RS + w) / (2 * w), 0, 1); hl *= f * f * f * (f * (f * 6 - 15) + 10)
        hl *= (r2 * .9 + .45) * vis[i]; m = np.clip(hl * .30, 0, 1)[:, None]; e += (col[4] * (1 - m) + np.array([1.0, .955, .90]) * m) * hl[:, None]
        e += (np.array([.05, .07, .16]) * (.03 + .97 * np.clip(fac, 0, 1)[:, None] ** 5))                                                                     # riflesso tenue dell'ambiente
        out[k] = e
    return agx(out), who >= 0, th


_v10 = None
def tex10(p, scale, off):
    """Il rumore dei veli del mondo 10."""
    global _v10
    n = 96
    if _v10 is None:
        f = np.fft.fftfreq(n); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2); k[0, 0, 0] = 1
        s = np.fft.rfftn(np.random.default_rng(12).normal(size=(n, n, n))) * k ** -2.4 * (k > 1.5 / n); a = np.fft.irfftn(s, (n, n, n), axes=(0, 1, 2)); _v10 = (a / a.std()).astype(np.float32)
    return map_coordinates(_v10, [np.mod((f32(c) * scale + off * (i + 1.7)) * n, n).ravel() for i, c in enumerate(p)], order=1, mode='grid-wrap').reshape(np.shape(p[0]))


_P10 = None
def nucleus(x, y, w, px):
    """Nucleo e campo di pioni nei pixel dell'immagine: (riga0, colonna0, luce da aggiungere, colore delle sfere, copertura), già in luce di schermo."""
    from scipy.special import erf
    from scipy.ndimage import gaussian_filter
    global _P10; _P10 = _P10 or pack(); P, c, A, *_ = _P10; q = D10 / (D10 - P[:, 2]); u = px / w * 10; W = 41.                    # u = pixel per unità di Blender del mondo 10; W = raggio utile
    a0, a1 = max(0, int((500 - W - x + w / 2) / w * px)), min(px, int((500 + W - x + w / 2) / w * px) + 1); b0, b1 = max(0, int((500 - W - y + w / 2) / w * px)), min(px, int((500 + W - y + w / 2) / w * px) + 1)
    if a1 - a0 < 4 or b1 - b0 < 4: return None
    ax = lambda i0, i1, k: ((np.arange(i0 * k, i1 * k) + .5) / k / px - .5) * w; ss = 3 if u < 80 else 2; h, v = b1 - b0, a1 - a0; gx, gy = (ax(a0, a1, 1) + x - 500) / 10, -(ax(b0, b1, 1) + y - 500) / 10
    # sfere (sovracampionate)
    sx, sy = (ax(a0, a1, ss) + x - 500) / 10, -(ax(b0, b1, ss) + y - 500) / 10; inx, iny = np.flatnonzero(np.abs(sx) < 3), np.flatnonzero(np.abs(sy) < 3); sph = np.zeros((h * ss, v * ss, 3), np.float32); cov = np.zeros((h * ss, v * ss), np.float32); th = np.full((h * ss, v * ss), 99., np.float32)
    if len(inx) and len(iny):
        for r in range(iny[0], iny[-1] + 1, 300):
            k = slice(r, min(r + 300, iny[-1] + 1)), slice(inx[0], inx[-1] + 1); s, m, t = spheres(sx[k[1]], sy[k[0]]); sph[k] = s; cov[k] = m; th[k] = t
    dn = lambda m: m.reshape(h, ss, v, ss, -1).mean((1, 3)); sph = dn(np.clip(sph, 0, 1) ** 2.2 * cov[..., None]); cov = dn(cov)
    # veli del campo di pioni
    X, Y = np.meshgrid(gx, gy); X, Y = f32(X), f32(Y); R = np.hypot(X, Y); st = max(1, int(u // 60)); Xn, Yn = X[::st, ::st], Y[::st, ::st]; veil = np.zeros(Xn.shape); hue = np.zeros(Xn.shape)
    for z in np.linspace(.4, -2.4, 26):
        Z = np.full_like(Xn, z); t1 = tex10((Xn, Yn, Z), .13, .1); t2 = tex10((Xn, Yn, Z), .13, .47); p3 = (Xn + .55 * t1, Yn + .55 * t2, Z + .4 * (t1 - t2))
        big = tex10(p3, .24, .23); mid = tex10((p3[0] + .12 * big, p3[1] - .12 * big, p3[2]), .62, .61); fin = tex10((p3[0] + .05 * mid, p3[1] + .05 * mid, p3[2]), 1.7, .9)
        d = zl.smooth(.0, 1.7, .60 * big + .34 * mid + .16 * fin) ** 1.3 + .10 * np.exp(-np.abs(mid + .5 * big) * 7); veil += d / 8; hue += d / 8 * zl.smooth(-.5, .7, t2 + .4 * t1)
    up = lambda m: map_coordinates(m, np.meshgrid(np.arange(h) / st, np.arange(v) / st, indexing='ij'), order=1, mode='nearest') if st > 1 else m
    veil, hue = up(veil), up(hue); near = np.full(X.shape, 9., np.float32)
    for i in range(NT): near = np.minimum(near, np.hypot(X - np.float32(P[i, 0] * q[i]), Y - np.float32(P[i, 1] * q[i])) - np.float32(RS * q[i]))
    env = np.exp(-np.clip(near, 0, None) / .55) * (1 - zl.smooth(3.0, 4.0, R)); hh = np.clip(hue / (veil + 1e-6), 0, 1)[..., None]
    add = (veil * env)[..., None] * (np.array([.07, .17, 1.0]) * hh + np.array([.70, .09, .30]) * (1 - hh)) * .42
    rng = np.random.default_rng(77); m = 2600; an = rng.uniform(0, 2 * np.pi, m); ra = 1.9 + rng.gamma(1.6, .42, m); br = rng.power(.22, m); tn = rng.uniform(size=m)          # particelle virtuali
    lay = np.zeros((h, v, 3), np.float32); s = (.0035 + .008 * br + np.where(tn > .985, .02, 0)) * u; am = (.03 + .8 * br ** 3) * np.where(tn > .985, .35, 1) * np.minimum(1, (s / .5) ** 2) ** .5
    splat(lay, (ra * np.cos(an) - gx[0]) * u + .5, (gy[0] - ra * np.sin(an)) * u + .5, np.maximum(s, .5), am, np.where(((tn < .55) | (tn > .985))[:, None], np.array([.35, .55, 1.2]), np.array([1.2, .38, .25]))); add += lay * (1 - zl.smooth(3.2, 4.1, R))[..., None]
    # alone attorno alle luci e bagliore nei punti di contatto
    t0 = .60 ** 2.2; hi = sph * np.clip((sph.max(2, keepdims=True) - t0) / (1 - t0), 0, 1); glo = np.stack([sum(gaussian_filter(hi[..., k], s * u / 100, truncate=3) for s in (4, 14, 44)) * (.13 * 4 / 3) for k in range(3)], -1)
    rng = np.random.default_rng(3); pr = [((P[i] + P[j]) / 2, rng.uniform(.10, .16), rng.uniform(.8, 1.7), (1.0, .17, .03) if c[i] == c[j] else (.95, .11, .13)) for i in range(NT) for j in range(i) if A[i, j]]; g = np.zeros((h, v, 3))
    t = th.reshape(h, ss, v, ss)[:, ss // 2, :, ss // 2]; dr = np.stack([X, Y, np.full_like(X, -D10)], -1).astype(np.float64); dr /= np.linalg.norm(dr, axis=-1)[..., None]
    for cn, s, b, cl in pr:
        o = cn - np.array([0, 0, D10]); tc = dr @ o; g += (b * np.exp(-(o @ o - tc * tc) / (2 * s * s)) * .5 * (1 + erf((t - tc) / (1.414 * s))))[..., None] * np.array(cl)
    f = np.minimum(t, D10 + 1) / D10; p = (X * f, Y * f, D10 - D10 * f); n1 = tex10(p, .22, .37); n2 = tex10((p[0] + .10 * n1, p[1] - .10 * n1, p[2]), .75, .81); g *= np.exp(.38 * n1 + .28 * n2 - .1)[..., None]
    return b0, a0, f32(add), f32(sph), f32(cov), f32(glo), f32(np.exp(-.48 * g))


def image(x, y, w, px):
    acc = cloud_map(x, y, w, px); n = acc.shape[0]; kk = n / px; G = grains(x, y, w, px); out = np.empty((px, px, 3), np.float32); H = 400; E = electrons(); K = nucleus(x, y, w, px)
    for r0 in range(0, px, H):
        r1 = min(r0 + H, px)
        l = acc[r0:r1].copy() if n == px else np.stack([np.asarray(Image.fromarray(acc[..., c], 'F').resize((px, r1 - r0), Image.BICUBIC, box=(0, r0 * kk, n, r1 * kk))) for c in range(3)], -1)
        X, Y = np.meshgrid(f32(x - 500 + ((np.arange(px) + .5) / px - .5) * w), f32(y - 500 + ((np.arange(r0, r1) + .5) / px - .5) * w)); R = np.hypot(X, Y)
        hole = 1 - .98 * np.exp(-(R / 71) ** 6); edge = 1 - zl.smooth(330, 440, R)                                              # buio attorno al nucleo: qui il bordo del mondo 10 è blu notte
        l = np.clip(l, 0, None) * edge[..., None]
        i0, i1 = np.searchsorted(G[1], [r0 - 100, r1 + 100]); splat(l, G[0][i0:i1], G[1][i0:i1] - r0, *[g[i0:i1] for g in G[2:]])
        for c, hue, *_ in E:
            dd = np.hypot(X - c[0], Y + c[1])
            l += (5 * np.exp(-(dd / .95) ** 2))[..., None] * f32([1, 1, 1.1]) + (1.2 * np.exp(-(dd / 2.2) ** 2) + .62 / (1 + (dd / 4.4) ** 2) ** 1.4)[..., None] * f32(hue) + (.05 * np.exp(-(dd / 40) ** 2))[..., None] * f32(hue ** 2)
        l += (.030 * np.exp(-(R / 300) ** 2) * edge)[..., None] * f32([.12, .3, 1.])       # alone lontanissimo (stati s)
        l = l * hole[..., None] + f32(BGC); m = l.max(2, keepdims=True); l = l + .10 * np.clip(m - .7, 0, None)          # le alte luci tendono al bianco
        l = np.clip(1 - np.exp(-1.25 * l), 0, 1)
        if K and r1 > K[0] and r0 < K[0] + len(K[2]):                                                                              # il nucleo, con il suo campo
            s0, s1 = max(r0, K[0]), min(r1, K[0] + len(K[2])); add, sph, cov, glo, ex = [k[s0 - K[0]:s1 - K[0]] for k in K[2:]]; v = l[s0 - r0:s1 - r0, K[1]:K[1] + add.shape[1]]
            v[:] = 1 - (1 - np.clip(v * (1 - cov) + add * (1 - cov) + sph + glo + f32(BGC) * .3 * cov, 0, 1)) * ex
        out[r0:r1] = l ** (1 / 2.2)
    return out


if __name__ == '__main__':
    zl.main(9, image=image, details=[(500, 500, 240)])
