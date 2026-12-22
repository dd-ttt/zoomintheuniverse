"""9 — Atomo: orbitale reale dell'idrogeno (n, l=2, m=0), densità radiale r²|ψ|² integrata lungo la linea di vista.
Nebbia luminosa + isosuperfici traslucide + centinaia di migliaia di posizioni dell'elettrone estratte da |ψ|² (metodo Monte Carlo)."""
import math
import numpy as np
from scipy.ndimage import map_coordinates, zoom
from scipy.spatial.transform import Rotation
import zl

NN, ANG = 5, 'dxz'                          # numero quantico principale e parte angolare reale
EUL = (62, 18, 24)
BGC = (np.array([7, 10, 24]) / 255) ** 2.2
YL = dict(pz=(1, lambda x, y, z: z), dz2=(2, lambda x, y, z: 1.5 * z * z - .5), dxy=(2, lambda x, y, z: 1.732 * x * y), dxz=(2, lambda x, y, z: 1.732 * x * z),
          fz3=(3, lambda x, y, z: 2.5 * z ** 3 - 1.5 * z), fxyz=(3, lambda x, y, z: 3.873 * x * y * z), fzx=(3, lambda x, y, z: 1.936 * z * (x * x - y * y)), fxz2=(3, lambda x, y, z: .612 * x * (5 * z * z - 1) * 1.4))


def setup():
    global M, LL, YF, KR, CO
    from scipy.special import genlaguerre
    M = Rotation.from_euler('xyz', EUL, degrees=True).as_matrix(); LL, YF = YL[ANG]
    CO = genlaguerre(NN - LL - 1, 2 * LL + 1).coeffs[::-1]
    rho = np.linspace(.01, 40, 4000); d = (rho ** (LL + 1) * np.exp(-rho / 2) * np.polyval(CO[::-1], rho)) ** 2
    KR = rho[np.flatnonzero(d > .16 * d.max())[-1]] / 3.35                    # la nube finisce a ~335 unità dal nucleo


def psi(x, y, z):
    """r·R(r)·Y(θ,φ) nel sistema dell'orbitale."""
    r = np.sqrt(x * x + y * y + z * z) + 1e-6; rho = KR * r; lag = 0
    for c in CO[::-1]: lag = lag * rho + c
    return rho ** (LL + 1) * np.exp(-rho / 2) * lag * YF(x / r, y / r, z / r)


def local(X, Y, z): return [X * M[0, k] + Y * M[1, k] + z * M[2, k] for k in range(3)]


setup()
_n = None
def norm():
    global _n
    if _n is None:
        g = np.linspace(-4, 4, 90); X, Y, Z = np.meshgrid(g, g, g); _n = float(np.percentile(psi(X, Y, Z) ** 2, 99.8))
    return _n


_v = None
def tex3(X, Y, Z, scale):
    """Rumore 3D periodico (spettro a legge di potenza), interpolato: increspature della nebbia."""
    global _v
    if _v is None:
        n = 96; f = np.fft.fftfreq(n); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2); k[0, 0, 0] = 1
        rng = np.random.default_rng(99); s = np.fft.rfftn(rng.normal(size=(n, n, n))) * k ** -1.75 * (k > 1.5 / n); a = np.fft.irfftn(s, (n, n, n), axes=(0, 1, 2)); _v = (a / a.std()).astype(np.float32)
    n = 96; q = [np.mod(c * scale * n, n) for c in (X, Y, Z)]
    return map_coordinates(_v, [np.asarray(c, np.float32).ravel() for c in q], order=1, mode='grid-wrap').reshape(X.shape)


RP = np.array([[.004, .02, .22], [.02, .16, .95], [.10, .55, 1.25], [.58, .98, 1.5]])          # fase +: indaco → azzurro → bianco
RN = np.array([[.05, .004, .20], [.30, .03, .85], [.85, .22, 1.10], [1.12, .66, 1.45]])          # fase −: viola → magenta → bianco rosato
def ramp(t, R):
    t = np.clip(t, 0, .999) * 3; i = t.astype(int); f = (t - i)[..., None]; return R[i] * (1 - f) + R[i + 1] * f


def cloud(x, y, w, n, nz=120):
    """Marcia dei raggi: emissione + assorbimento, luce dall'alto a sinistra, bordi appena accennati delle isosuperfici."""
    g = (np.arange(n) + .5) / n - .5; X, Y = np.meshgrid((x - 500 + g * w) / 100, -(y - 500 + g * w) / 100)
    X, Y = X.astype(np.float32), Y.astype(np.float32); h = w / 100 / n; zs = np.linspace(4.0, -4.0, nz).astype(np.float32); dz = zs[0] - zs[1]
    acc = np.zeros((n, n, 3), np.float32); T = np.ones((n, n), np.float32); nn = norm(); Lx, Ly, Lz = -.62, .55, .56
    f = lambda z: psi(*local(X, Y, z))
    fa, fb = f(zs[0] + dz), f(zs[0])
    for z in zs:
        fc = f(z - dz); s = fb; q = s * s / nn
        gx = np.gradient(s, h, axis=1); gy = -np.gradient(s, h, axis=0); gz = (fa - fc) / (2 * dz); sg = np.sign(s)
        gn = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9; nx, ny, nv = -gx / gn * sg, -gy / gn * sg, -gz / gn * sg         # normale uscente
        lit = np.clip(.5 + .5 * (nx * Lx + ny * Ly + nv * Lz), 0, 1) ** 2
        rim = (1 - np.abs(nv)) ** 2
        w1 = tex3(X, Y, z + 0 * X, .23); no = tex3(X + .10 * w1, Y - .10 * w1, z + .08 * w1, .62)
        qn = q * np.exp(.42 * w1 + .34 * no)
        gq = 2 * np.abs(s) * gn / nn + 1e-6; sh = np.exp(-((q - .05) / (gq * .085 + .003)) ** 2) * np.clip(.62 + .55 * w1 + .25 * no, .04, 2)
        fog = qn ** 1.35 * 1.35
        col = np.where((s > 0)[..., None], ramp(qn * .55 + .08, RP), ramp(qn * .55 + .08, RN))
        em = (fog * (.26 + 1.8 * lit) * 1.5 + sh * rim * (.10 + lit) * .75)[..., None] * col
        k = fog * 1.6 + sh * rim * .25; tr = np.exp(-k * dz)
        acc += ((T * dz)[..., None] * em).astype(np.float32); T *= tr
        fa, fb = fb, fc
    return acc, T


_p = None
def particles():
    """Estrazione Monte Carlo da |ψ|²·r² (rigetto), con seme fisso."""
    global _p
    if _p is None:
        rng = np.random.default_rng(9); P = []; tot = 0; nn = norm()
        while tot < 1500000:
            q = rng.uniform(-4.3, 4.3, (1500000, 3)); s = psi(*local(q[:, 0], q[:, 1], q[:, 2])); k = rng.uniform(0, 1.0, len(q)) < s * s / nn
            P.append(np.column_stack([q[k], np.sign(s[k])])); tot += k.sum()
        P = np.vstack(P)[:1500000].astype(np.float32); _p = P, rng.power(.35, len(P)), rng.uniform(size=len(P))
    return _p


def splat(img, cx, cy, sg, amp, col):
    """Somma macchie gaussiane (posizioni e raggi in pixel), vettorizzata per classi di raggio."""
    px = img.shape[0]; q = np.maximum(np.ceil(sg * 3), 1).astype(int)
    for r in np.unique(q):
        s = q == r; o = np.arange(-r, r + 1); ox, oy = np.meshgrid(o, o); ox, oy = ox.ravel(), oy.ravel()
        idx = np.flatnonzero(s)
        for part in np.array_split(idx, max(1, len(idx) * len(ox) // 4000000 + 1)):
            ix, iy = np.floor(cx[part]).astype(int), np.floor(cy[part]).astype(int)
            xx, yy = ix[:, None] + ox, iy[:, None] + oy; d = (xx + .5 - cx[part, None]) ** 2 + (yy + .5 - cy[part, None]) ** 2
            v = amp[part, None] * np.exp(-d / (2 * sg[part, None] ** 2)); ok = (xx >= 0) & (yy >= 0) & (xx < px) & (yy < px); f = (yy * px + xx)[ok]
            for c in range(3): img[..., c] += np.bincount(f, (v * col[part, None, c])[ok], px * px).reshape(px, px)


def image(x, y, w, px):
    n = min(px, 620); acc, T = cloud(x, y, w, n)
    if n < px: acc, T = zoom(acc, (px / n, px / n, 1), order=3), zoom(T, px / n, order=1)
    g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(x + g * w - 500, y + g * w - 500); R = np.hypot(X, Y); u = px / w
    hole = 1 - .93 * np.exp(-(R / 62) ** 4)                      # buio attorno al nucleo
    edge = 1 - zl.smooth(330, 440, R)
    l = np.clip(acc, 0, None) * (hole * edge)[..., None]
    # --- particelle
    (P, br, hu) = particles(); cx, cy = (P[:, 0] * 100 + 500 - x + w / 2) * u, (-P[:, 1] * 100 + 500 - y + w / 2) * u
    s = (cx > -30) & (cy > -30) & (cx < px + 30) & (cy < px + 30); Pz, cx, cy, b, h = P[s], cx[s], cy[s], br[s], hu[s]
    rr = np.hypot(Pz[:, 0], Pz[:, 1]) * 100; dep = Pz[:, 2]
    size = (.17 + .40 * b ** 12) * (1 + .28 * np.abs(dep - 1.0)); sg = np.maximum(size * u, .42)
    amp = (.05 + .95 * b ** 9) * (.55 + .16 * (dep + 1)).clip(.15, 1.3) * (1 - .9 * np.exp(-(rr / 55) ** 4)) * (1 - zl.smooth(330, 430, rr)) * .42 * np.minimum(1, (size * u / .42) ** 2) ** .6
    base = np.where(Pz[:, 3:] > 0, np.array([.10, .46, 1.25]), np.array([.78, .20, 1.15])); hh = (.10 + .75 * (h * b ** .5) ** 5)[:, None]; col = base * (1 - hh) + np.array([.85, .95, 1.1]) * hh
    lay = np.zeros_like(l); splat(lay, cx, cy, sg, amp, col); l = l + lay
    # --- elettroni luminosi: testa intensa e scia di probabilità, su archi inclinati attorno al nucleo
    rng = np.random.default_rng(91); H, S_, A_, K_ = [], [], [], []
    for rad, inc, az, ph, tone in ((3.15, 38, 30, 28, 0), (2.75, 44, -70, 196, 1), (3.35, 32, 60, 158, 0), (3.0, 47, 110, 206, 0), (1.45, 36, 20, 60, 1), (1.62, 50, -30, 268, 0)):
        q = Rotation.from_euler('xyz', [inc, 0, az], degrees=True).as_matrix(); hue = np.array([.30, .62, 1.35]) if tone == 0 else np.array([.95, .42, 1.3])
        m = 700; f = rng.power(.55, m); f = 1 - f; f = np.sort(f); a = np.radians(ph - 62 * f)
        c = np.column_stack([rad * np.cos(a), rad * np.sin(a), 0 * a]) @ q.T + rng.normal(size=(m, 3)) * (.006 + .075 * f[:, None]); H.append(c * 100); S_.append(.42 + .75 * rng.power(.5, m)); A_.append(1.5 * (1 - f) ** 2.4 * rng.uniform(.3, 1, m)); K_.append(np.tile(hue * .8, (m, 1)))
        a = math.radians(ph); c = (np.array([[rad * math.cos(a), rad * math.sin(a), 0]]) @ q.T)[0] * 100; dd = np.hypot(X - c[0], Y + c[1])
        l += (4 * np.exp(-(dd / 2.8) ** 2))[..., None] * np.array([1, 1, 1.1]) + (.9 * np.exp(-(dd / 7) ** 2) + .34 / (1 + (dd / 9) ** 2) ** 1.5)[..., None] * hue + (.07 * np.exp(-(dd / 46) ** 2))[..., None] * hue ** 2
    c, s, am, hu_ = np.vstack(H), np.concatenate(S_), np.concatenate(A_), np.vstack(K_); cx, cy = (c[:, 0] + 500 - x + w / 2) * u, (-c[:, 1] + 500 - y + w / 2) * u
    k = (cx > -30) & (cy > -30) & (cx < px + 30) & (cy < px + 30)
    lay = np.zeros_like(l); splat(lay, cx[k], cy[k], np.maximum(s[k] * u, .42), am[k] * np.minimum(1, (s[k] * u / .42) ** 2) ** .6, hu_[k]); l = l + lay
    # --- nucleo
    r = R
    l += (1.6 * np.exp(-(r / 3.2) ** 2) + .55 * np.exp(-(r / 8) ** 2))[..., None] * np.array([1, .88, .98]) + (.085 * np.exp(-(r / 24) ** 2))[..., None] * np.array([.55, .38, 1.])
    l += (.030 * np.exp(-(r / 300) ** 2) * edge * hole)[..., None] * np.array([.12, .3, 1.])       # alone lontanissimo (stati s)
    l = l + BGC
    m = l.max(2, keepdims=True); l = l + .12 * np.clip(m - .6, 0, None)          # le alte luci tendono al bianco
    return np.clip(1 - np.exp(-1.25 * l), 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(9, image=image, details=[(500, 500, 240)])
