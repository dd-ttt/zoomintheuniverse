"""11 — Dentro il protone: tre quark (carica di colore rossa, verde, blu) legati da tubi di flusso di gluoni a forma di Y,
nel vuoto quantistico in fermento. I fili dei tre tubi confluiscono in un vortice e girano attorno a una gola buia: lì dentro
ricomincia l'universo. Volume 3D con marcia dei raggi in numpy, alla risoluzione dell'immagine: nubi e veli sono illuminati
davvero dai quark (con le ombre). Il campionamento del rumore è in C se c'è gcc, altrimenti in scipy (stesso risultato, più lento)."""
import ctypes, math, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, map_coordinates
import zl

Q = np.array([[-1.45, 1.75, .45], [1.78, 1.22, .15], [-.25, -1.95, .30]])           # unità da 100, y in alto, z verso chi guarda
J = np.array([.07, .30, .0]); RQ = .62; RG = .48                                    # giunzione; raggio dei quark e della gola
C = np.array([[1.8, .125, .075], [.07, 1.25, .20], [.06, .30, 1.9]], np.float32)
ORO = np.array([1.35, .57, .22], np.float32)
F = np.float32

# ---------------------------------------------------------------- rumore
CC = r'''
#include <math.h>
void campiona(const float*restrict v,int n,int m,const float*restrict x,const float*restrict y,const float*restrict z,float s,float a,float b,float c,float*restrict o){
  const int k=n-1,n2=n*n;
  for(int i=0;i<m;i++){
    float X=x[i]*s+a,Y=y[i]*s+b,Z=z[i]*s+c,fx=floorf(X),fy=floorf(Y),fz=floorf(Z);
    int x0=(int)fx&k,y0=((int)fy&k)*n,z0=((int)fz&k)*n2,x1=(x0+1)&k,y1=(y0+n)&(k*n),z1=(z0+n2)&(k*n2);
    X-=fx;Y-=fy;Z-=fz;
    float p=v[z0+y0+x0],q=v[z0+y1+x0],r=v[z1+y0+x0],t=v[z1+y1+x0];
    p+=X*(v[z0+y0+x1]-p);q+=X*(v[z0+y1+x1]-q);r+=X*(v[z1+y0+x1]-r);t+=X*(v[z1+y1+x1]-t);
    p+=Y*(q-p);r+=Y*(t-r);o[i]=p+Z*(r-p);
  }}
'''


def _compila():
    try:
        with tempfile.TemporaryDirectory() as t:                                                   # ogni volta da capo (mezzo secondo): il codice è su misura per questa CPU
            so = os.path.join(t, 'w11.so'); subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-x', 'c', '-', '-o', so, '-lm'], input=CC.encode(), check=True, capture_output=True); f = ctypes.CDLL(so).campiona
        P, r = ctypes.c_void_p, ctypes.c_float; f.argtypes = [P, ctypes.c_int, ctypes.c_int, P, P, P, r, r, r, r, P]; f.restype = None; return f
    except Exception as e: print('[zl] niente gcc, uso scipy:', e); return None


_f = _compila()
def leggi(v, x, y, z, s, a=0., b=0., c=0.):
    """Volume cubico periodico v letto nei punti (x, y, z)·s + (a, b, c), in voxel. x, y, z: float32 della stessa forma."""
    n = v.shape[0]
    if _f is None: return map_coordinates(v, [z * F(s) + F(c), y * F(s) + F(b), x * F(s) + F(a)], order=1, mode='grid-wrap', output=F)
    x, y, z = [np.ascontiguousarray(k, F) for k in (x, y, z)]; o = np.empty(x.shape, F); _f(v.ctypes.data, n, x.size, x.ctypes.data, y.ctypes.data, z.ctypes.data, s, a, b, c, o.ctypes.data); return o


NV = 256; _v = None
def volume_base():
    """Turbolenza alla Kolmogorov (media 0, dev. std 1) fra 1,5 e 32 cicli: le onde più corte restano larghe 8 voxel, quindi niente quadretti."""
    global _v
    if _v is None:
        f = np.fft.fftfreq(NV, 1 / NV).astype(F); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.arange(NV // 2 + 1, dtype=F)[None, None] ** 2); k[0, 0, 0] = 1
        s = fft.rfftn(np.random.default_rng(111).normal(size=(NV,) * 3).astype(F)); s *= k ** -1.9 * (k > 1.4) * np.exp(-(k / 34) ** 4)
        a = fft.irfftn(s, (NV,) * 3); _v = np.ascontiguousarray(a / a.std(), F)
    return _v


def rum(p, s, i=0):
    """Rumore con periodo 1/s (unità da 100 di scena); i = quale copia indipendente."""
    return leggi(volume_base(), *p, s * NV, 37.3 + 91.7 * i, 11.9 + 53.1 * i, 71.1 + 67.9 * i)


def cresta(v, k): return np.exp(-np.abs(v) * F(k))
def dolce(a, b, x): t = np.clip((x - F(a)) * F(1 / (b - a)), 0, 1); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- il gas
def avvolgi(X, Y):
    """Le nubi si avvolgono attorno ai quark e alla gola: coordinate ruotate di un angolo che cresce verso il centro."""
    x, y = X, Y
    for cx, cy, a, r0 in ((Q[0, 0], Q[0, 1], 2.2, .75), (Q[1, 0], Q[1, 1], -2.2, .75), (Q[2, 0], Q[2, 1], 2.2, .75), (J[0], J[1], -2.6, .62)):
        dx, dy = x - F(cx), y - F(cy); th = F(a) * np.exp(-np.sqrt(dx * dx + dy * dy) / F(r0)); c, s = np.cos(th), np.sin(th); x, y = F(cx) + c * dx - s * dy, F(cy) + s * dx + c * dy
    return x, y


def sgombra(X, Y):
    """Quanto il gas davanti va tolto: tubi, quark e gola restano in vista (1 = sul loro asse)."""
    o = 0
    for q in Q:
        dx, dy = q[0] - J[0], q[1] - J[1]; t = np.clip(((X - F(J[0])) * F(dx) + (Y - F(J[1])) * F(dy)) * F(1 / (dx * dx + dy * dy)), 0, 1); r2 = (X - F(J[0]) - t * F(dx)) ** 2 + (Y - F(J[1]) - t * F(dy)) ** 2
        o = np.maximum(o, np.maximum(np.exp(-r2 / F(.34 ** 2)), np.exp(-(((X - F(q[0])) ** 2 + (Y - F(q[1])) ** 2) / F(.68 ** 2)) ** 2)))
    return o


def gas(x, y, z, rj, sg, dl=None):
    """→ densità delle nubi, veli sottili, rumore, rilievo. (x, y) già avvolte, rj = distanza dalla giunzione, sg = sgombra(), dl = verso della luce (se c'è, calcola il dettaglio fine)."""
    p = (x, y, z); a, b = rum(p, .085, 1), rum(p, .085, 2); p = (x + F(.50) * a, y + F(.50) * b, z + F(.32) * (a - b))
    g = rum(p, .125, 3); m = rum(p, .52, 4); d = F(.78) * g + F(.36) * m; h = 0; ril = 1
    if dl is not None:                                                                             # dettaglio fine: riccioli e sfilacciature fino a mezza unità di scena
        q = (p[0] + F(.11) * m, p[1] - F(.11) * m, p[2] + F(.05) * g); h = rum(q, 1.7, 5); r = (q[0] + F(.03) * h, q[1] - F(.03) * h, q[2]); h2 = rum(r, 7.1, 18)
        v = lambda p, e: tuple(p[j] + F(e) * dl[j] for j in range(3))
        ril = np.exp(np.clip(F(.75) * (m - rum(v(p, .10), .52, 4)) + F(.40) * (h - rum(v(q, .045), 1.7, 5)) + F(.16) * (h2 - rum(v(r, .012), 7.1, 18)), -1.8, 1.1))      # la faccia verso la luce è chiara, l'altra scura
        h = h + F(.36) * h2; d += F(.17) * h
    d -= F(1.6) * np.exp(-(rj / F(.50)) ** 4) + F(1.5) * sg * dolce(-.55, .15, z)
    nubi = dolce(.34, 1.05, d)
    veli = cresta(m + F(.9) * g + F(.24) * h, 13) * dolce(-1.2, .1, d)
    return nubi, veli, h, d, ril


LG, LN = 10.24, 128; LV = np.array([-.62, .60, .50]); _luce = None
def luce():
    """Luce dei tre quark, dei tubi, della gola e del protone (debole, da in alto a sinistra) su una griglia 128³, attenuata dalle nubi incontrate lungo la strada (= ombre)."""
    global _luce
    if _luce is None:
        h = LG / LN; g = (np.arange(LN) * h - LG / 2).astype(F); Z, Y, X = np.meshgrid(g, g, g, indexing='ij'); xt, yt = avvolgi(X, Y); rj = np.hypot(X - F(J[0]), Y - F(J[1]))
        n, v, *_ = gas(xt, yt, Z, rj, sgombra(X, Y)); den = np.ascontiguousarray((n + .12 * v) * dolce(2.6, 1.2, Z) * dolce(-3.5, -3.0, Z), F); s = np.flatnonzero((g > -3.4) & (g < 2.8)); s = slice(s[0], s[-1] + 1); X, Y, Z = X[s], Y[s], Z[s]
        lampade = [(Q[i], C[i] * (.29, .46, .54)[i], .88) for i in range(3)] + [(Q[i] * .5 + J * .5 + [0, 0, .12], (C[i] * .7 + ORO * .3) * .11, .34) for i in range(3)] + [(J + [0, 0, .1], ORO * .11, .55)] + [(LV * 40, np.array([.125, .021, .014]), None)]
        out = np.zeros((3, LN, LN, LN), F); K = 24
        for c, col, r0 in lampade:
            dx, dy, dz = F(c[0]) - X, F(c[1]) - Y, F(c[2]) - Z; r = np.sqrt(dx * dx + dy * dy + dz * dz); tau = np.zeros(X.shape, F); lung = np.minimum(r * F(.9), F(3.2)); ux, uy, uz = dx / r * lung, dy / r * lung, dz / r * lung
            for k in range(K):
                t = F(((k + .7) / K) ** 1.5); peso = F(((k + 1) / K) ** 1.5 - (k / K) ** 1.5); tau += peso * leggi(den, X + ux * t, Y + uy * t, Z + uz * t, 1 / h, LN / 2, LN / 2, LN / 2)
            L = np.exp(-F(3.2) * tau * lung) + F(.10) * np.exp(-F(.7) * tau * lung)                # luce diretta + un po' di luce diffusa dentro le nubi
            if r0: L /= (1 + (r / F(r0)) ** 2) ** F(1.05)
            for j in range(3): out[j, s] += L * F(col[j])
        _luce = out
    return _luce


def striscia(X, Y, nz):
    """Marcia dei raggi, da davanti a dietro, su una striscia di pixel (float32, piatta). → luce, trasparenza a z = 0,1, trasparenza totale."""
    zs = np.linspace(2.3, -3.1, nz); dz = F(zs[0] - zs[1]); acc, a_ = np.zeros((3, X.size), F), np.zeros((3, X.size), F); T_ = np.ones(X.size, F); T = T_.copy(); T0 = None; vivi = np.arange(X.size)
    xt, yt = avvolgi(X, Y); rj = np.hypot(X - F(J[0]), Y - F(J[1])); sg = sgombra(X, Y); Lg = luce(); s = LN / LG; gola = 1 - np.exp(-(rj / F(.50)) ** 6)
    vicini = lambda: [np.flatnonzero((X - F(q[0])) ** 2 + (Y - F(q[1])) ** 2 < 1.3 ** 2) for q in Q]; qs = vicini()
    dl = np.zeros((3, X.size), F)                                                                  # verso medio della luce in ogni pixel
    for c, p in [(q, 1.) for q in Q] + [(J, .35)]:
        v = [F(c[0]) - X, F(c[1]) - Y, np.full_like(X, .5)]; r = np.sqrt(v[0] ** 2 + v[1] ** 2 + F(.25)); w = F(p) / (1 + (r / F(.6)) ** 2) / r
        for j in range(3): dl[j] += v[j] * w
    for j in range(3): dl[j] += F(.05 * LV[j])
    dl /= np.sqrt((dl ** 2).sum(0)) + F(1e-6)
    for kz, z in enumerate(zs):
        if T0 is None and z < .1: T_[vivi] = T; T0 = T_.copy()
        if kz % 6 == 5 and np.count_nonzero(T > .012) < .88 * T.size:                              # i raggi già fermati da una nube densa non si calcolano più
            ok = T > .012; T_[vivi] = T; acc[:, vivi] = a_; vivi, X, Y, xt, yt, rj, sg, gola, T = [v[ok] for v in (vivi, X, Y, xt, yt, rj, sg, gola, T)]; dl, a_ = dl[:, ok], a_[:, ok]; qs = vicini()
            if not T.size: break
        Z = np.full_like(X, z); nubi, veli, h, d, ril = gas(xt, yt, Z, rj, sg, dl); av = F(.05 + .95 * zl.smooth(1.7, .3, z)) * gola; nubi *= av; veli *= av
        k = nubi * F(7.0) + veli * F(.35); L = [leggi(Lg[j], X, Y, Z, s, LN / 2, LN / 2, LN / 2) for j in range(3)]
        em = (nubi * F(7.0) + veli * F(1.5)) * ril; caldo = veli * dolce(.2, 1.4, d)
        e = [em * (L[0] * F(.95) + F(.010)) + caldo * F(.060), em * (L[1] * F(.66) + F(.0011)) + caldo * F(.009), em * (L[2] * F(.70) + F(.0014)) + caldo * F(.006)]
        for i in range(3):                                                                         # i quark: nocciolo, filamenti, guscio e corona
            q = qs[i]; dzq = z - Q[i, 2]
            if not q.size or abs(dzq) > 1.2: continue
            x0, y0 = X[q] - F(Q[i, 0]), Y[q] - F(Q[i, 1]); r = np.sqrt(x0 * x0 + y0 * y0 + F(dzq * dzq)) + F(1e-4); u = r / F(RQ); th = F(3.0 if i != 1 else -3.0) * np.exp(-u * F(.9)); c, s_ = np.cos(th), np.sin(th)
            pr = (c * x0 - s_ * y0, s_ * x0 + c * y0, np.full_like(x0, dzq)); w = rum(pr, .30, 6 + i); a = rum((pr[0] + F(.10) * w, pr[1] - F(.10) * w, pr[2] + F(.08) * w), .62, 9 + i); b = rum((pr[0] + F(.03) * a, pr[1] + F(.03) * a, pr[2]), 2.6, 12 + i)
            fil = cresta(a + F(.25) * b, 13) + F(.35) * cresta(b + F(.6) * a, 7); body = np.exp(-(u / F(1.0)) ** 6)
            ir = F(.55) / r; ra = rum((pr[0] * ir, pr[1] * ir, pr[2] * ir + F(.10) * r), .9, 15 + i); cor = cresta(ra + F(.3) * a, 5) * np.exp(-np.clip(u - F(.9), 0, None) * F(2.6)) * dolce(.75, 1.05, u) * dolce(2.05, 1.3, u)
            g = fil * body * F(6) * np.exp(-(u / F(.55)) ** 2) + fil * body * F(1.5) + F(.05) * body + cor * F(.45); nuc = np.exp(-(u / F(.09)) ** 2) * F(30); bi = fil * body * np.exp(-(u / F(.32)) ** 2) * F(7)
            for j in range(3): e[j][q] += g * C[i, j] + nuc * (C[i, j] * F(.5) + F(.6)) + bi
            k[q] = k[q] * (1 - body) + body * (F(.4) + F(3.2) * fil)
        f = T * dz
        for j in range(3): a_[j] += f * e[j]
        T *= np.exp(-k * dz)
    T_[vivi] = T; acc[:, vivi] = a_; return acc, T_ if T0 is None else T0, T_


def volume(x, y, w, n, nz=150):
    g = (((np.arange(n) + .5) / n - .5) * w / 100).astype(F); xs, ys = F((x - 500) / 100) + g, F((500 - y) / 100) - g; R = max(8, 60000 // n); acc = np.empty((n, n, 3), F); T0, T = np.empty((n, n), F), np.empty((n, n), F); luce()
    def fai(r):
        q = ys[r:r + R]; a, t0, t = striscia(np.tile(xs, len(q)), np.repeat(q, n), nz); s = slice(r, r + len(q)); acc[s] = np.moveaxis(a.reshape(3, len(q), n), 0, -1); T0[s] = t0.reshape(-1, n); T[s] = t.reshape(-1, n)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as ex: list(ex.map(fai, range(0, n, R)))
    return acc, T0, T


# ---------------------------------------------------------------- fili e particelle
def macchie(px, cx, cy, sg, amp, col):
    """Somma macchie gaussiane (posizioni e raggi in pixel) in un'immagine nuova."""
    img = np.zeros((px * px, 3), F); q = np.clip(np.ceil(sg * 3), 1, 40).astype(int)
    for r in np.unique(q):
        o = np.arange(-r, r + 1); ox, oy = [v.ravel() for v in np.meshgrid(o, o)]; idx = np.flatnonzero(q == r)
        for part in np.array_split(idx, len(idx) * len(ox) // 2000000 + 1):
            xx, yy = np.floor(cx[part]).astype(np.int64)[:, None] + ox, np.floor(cy[part]).astype(np.int64)[:, None] + oy; d = ((xx + .5 - cx[part, None]) ** 2 + (yy + .5 - cy[part, None]) ** 2).astype(F)
            v = amp[part, None] * np.exp(-d / (2 * sg[part, None] ** 2)); ok = (xx >= 0) & (yy >= 0) & (xx < px) & (yy < px); f = (yy * px + xx)[ok]
            for c in range(3): np.add.at(img[:, c], f, (v * col[part, None, c])[ok].astype(F))
    return img.reshape(px, px, 3)


def _filo(p, rag, lum, col):
    """Curva → macchie: posizione, raggio, ampiezza (lum = luminosità al centro del filo, qualunque sia la fittezza dei punti), colore."""
    ds = np.linalg.norm(np.gradient(p[:, :2], axis=0), axis=1) * 100; return p, rag, lum * ds / (2.5066 * rag), col


SEME = 14; _s = None
def fili():
    """Fili di gluoni: escono dal quark avvolti a elica in fasci, e alla giunzione girano attorno alla gola (o ci scivolano dentro)."""
    global _s
    if _s: return _s
    rng = np.random.default_rng(SEME); out = []; sp = lambda v, t: t * np.logaddexp(0, v / t)
    for i in range(3):
        d = Q[i] - J; Ln = np.hypot(d[0], d[1]); th0 = math.atan2(d[1], d[0])
        for b in range(30):                                                                        # fasci
            ph, tw = rng.uniform(0, 6.28), rng.choice([-1, 1]) * rng.uniform(2.5, 8); rb = .150 * rng.uniform(.05, 1) ** .8; f, o = rng.uniform(1.5, 8, 5), rng.uniform(0, 6.28, 5); fb = rng.lognormal(-.35, .75)
            dentro = rng.random() < .24; Rb = rng.uniform(.10, .34) if dentro else RG * .93 + .11 * rng.exponential(.6); giri = rng.uniform(.3, .8) if dentro else rng.uniform(.25, 1.1)
            ecc, eo = rng.uniform(0, .10), rng.uniform(0, 6.28)          # orbite un po' ellittiche, mai cerchi perfetti
            for k in range(rng.integers(5, 15)):
                tau = .13 if dentro else .085; R = Rb * (1 + abs(rng.normal(0, .05))); a = Ln - R; om = min(a / R, 7) * .9; tm = 1 + 6.28 * giri * rng.uniform(.6, 1.3) / om; m = 5200; t = np.linspace(.03, tm, m)
                r = R + a * sp(1 - t, tau); wob = sum(np.sin(f[j] * t * 1.6 + o[j]) / (1 + j * .5) for j in range(5)) * .22; c = t - sp(t - 1, .10); bel = .30 + .70 * zl.smooth(0, .45, c)
                an = ph + tw * c + .8 * wob; lat = rb * bel * (1 + .35 * wob) * np.cos(an) + rng.normal(0, .012) * bel + .006 * np.sin(rng.uniform(8, 20) * t + rng.uniform(0, 6)); z = rb * bel * np.sin(an)
                th = th0 - om * sp(t - 1, tau) + lat * (1 + .8 * zl.smooth(1.15, .55, r)) / np.sqrt(r * r + .09)
                giro = zl.smooth(.75, 1.1, t); r = r * (1 + giro * (ecc * (1 + np.cos(th - eo)) + .025 * np.sin(3.3 * th + o[1]) + .012 * np.sin(rng.uniform(5, 9) * th + rng.uniform(0, 6))))
                p = np.column_stack([J[0] + r * np.cos(th), J[1] + r * np.sin(th), J[2] + d[2] * np.clip(r / Ln, 0, 1) + z])
                lum = fb * rng.lognormal(-1.25, 1.1) * np.clip(.62 + .5 * np.sin(rng.uniform(3, 9) * t + rng.uniform(0, 6)), .10, 1.2) * zl.smooth(.03, .28, t) * (1 - zl.smooth(.35, 1, (t - 1) / (tm - 1)))
                for _ in range(rng.poisson(.35)): lum *= 1 + 5 * np.exp(-((t - rng.uniform(.3, tm)) / .015) ** 2)      # addensamenti di plasma che corrono lungo il filo
                lum *= (.08 + .92 * zl.smooth(.14, .46, r) ** 1.5) * (1 - giro * (.75 - .13 * np.cos(th - 2.2)))      # in fondo alla gola la luce si perde; il vortice è più chiaro da un lato
                mix = zl.smooth(.25, 1.15, t)[:, None]; col = C[i] * (1 - mix) * .85 + (ORO * rng.uniform(.6, .85) + C[i] * rng.uniform(.06, .24)) * mix + .05
                out.append(_filo(p, np.full(m, rng.uniform(.06, .15) if rng.random() < .88 else rng.uniform(.2, .4)), lum * .85, col))
    P, S, A, K = [np.concatenate(v) for v in zip(*out)]; _s = [v.astype(F) for v in (P, S, A, K)]; return _s


_p = None
def polvere():
    """Particelle virtuali: tantissimi puntini nitidi (pochi grandi), più le tracce delle coppie che nascono e si annichilano."""
    global _p
    if _p: return _p
    rng = np.random.default_rng(12); m = 60000; p = np.column_stack([rng.uniform(-5, 5, m), rng.uniform(-5, 5, m), rng.uniform(-2.6, 2.2, m)]); dd = np.linalg.norm(p[:, None] - Q[None], axis=2); rj = np.hypot(p[:, 0] - J[0], p[:, 1] - J[1])
    b = rng.power(.22, m); col = (.7 / (1 + (dd / .8) ** 2) ** 1.1) @ C + np.array([.52, .20, .16]) + rng.uniform(0, .35, (m, 1)) * np.array([1, .8, .7]); col[rj < .40] = np.array([.75, .72, .85])
    out = [(p, .055 + .12 * b ** 6, (.16 + 6 * b ** 8) * (.25 + .75 * zl.smooth(.2, .7, rj)), col)]; k = b > .93; out.append((p[k], np.full(k.sum(), .55), .035 * (b[k] - .9) / .1, col[k] * [1.2, .7, .6]))      # i più luminosi hanno un piccolo alone
    n = 700; r, a = .43 * rng.uniform(0, 1, n) ** .5, rng.uniform(0, 6.28, n); b = rng.power(.25, n)                       # in fondo alla gola s'intravedono già le stelle
    out.append((np.column_stack([J[0] + r * np.cos(a), J[1] + r * np.sin(a), np.full(n, -1.)]), .06 + .09 * b ** 4, .08 + 1.1 * b ** 5, np.array([[1, .9, .8], [.75, .85, 1.1], [1.1, .75, .5]])[rng.integers(0, 3, n)]))
    for _ in range(34):
        c = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-.6, 2)])
        if np.hypot(c[0] - J[0], c[1] - J[1]) < .95 or np.hypot(*(Q[:, :2] - c[:2]).T).min() < .85: continue
        a0 = rng.uniform(0, 6.28); L_ = rng.uniform(.05, .17); m = 300; t = np.linspace(0, 1, m); ap = rng.uniform(.08, .35)
        for sg, co in ((1, C[rng.integers(3)] * .35 + .35), (-1, ORO * .6 + .1)):              # due tracce di goccioline che si separano curvando, come in una camera a bolle
            an = a0 + sg * (ap + rng.uniform(.8, 3.2) * t ** 1.4); k = L_ * rng.uniform(.6, 1.1) * (1 - .55 * t) / m; q = c[:2] + np.cumsum(np.column_stack([np.cos(an), np.sin(an)]) * k[:, None], 0)
            out.append(_filo(np.column_stack([q, np.full(m, c[2])]), np.full(m, .075), .8 * (1 - t) ** .7 * rng.uniform(0, 1, m) ** 1.5, np.tile(co, (m, 1))))
        out.append((c[None], np.array([.17]), np.array([1.6]), np.array([[1., .8, .7]])))
    P, S, A, K = [np.concatenate(v) for v in zip(*out)]; _p = [v.astype(F) for v in (P, S, A, K)]; return _p


def stendi(dati, x, y, w, px, sel=None):
    P, S, A, K = dati; u = px / w; cx, cy = (P[:, 0] * 100 + 500 - x + w / 2) * u, (-P[:, 1] * 100 + 500 - y + w / 2) * u; k = (cx > -30) & (cy > -30) & (cx < px + 30) & (cy < px + 30)
    if sel is not None: k &= sel(P)
    s0 = S[k] * F(u); sg = np.maximum(s0, F(.42)); return macchie(px, cx[k], cy[k], sg, A[k] * (s0 / sg) ** F(1.5), K[k])


def alone(a, raggi, px):
    """Bagliore ottico: somma di sfocature gaussiane [(raggio in pixel, peso)], calcolate su una copia ridotta."""
    out = 0
    for r, p in raggi:
        q = max(1, int(r / 4)); m = px // q * q; b = a[:m, :m].reshape(m // q, q, m // q, q, 3).mean((1, 3)) if q > 1 else a; b = np.stack([gaussian_filter(b[..., c], r / q, truncate=3) for c in range(3)], -1)
        if q > 1: g = (np.arange(px) + .5) / q - .5; g = np.clip(g, 0, b.shape[0] - 1); yy, xx = np.meshgrid(g, g, indexing='ij'); b = np.stack([map_coordinates(b[..., c], [yy, xx], order=1, output=F) for c in range(3)], -1)
        out = out + b * F(p)
    return out


CR = np.array([[.93, .04, .03], [.035, .93, .035], [.03, .05, .92]], F)                              # le luci forti scolorano verso il bianco, come su una pellicola
def pellicola(l): l = l @ CR.T * F(1.05); return np.clip(l * (F(2.51) * l + F(.03)) / (l * (F(2.43) * l + F(.59)) + F(.14)), 0, 1) ** F(1 / 2.2)


def image(x, y, w, px):
    l, T0, T = volume(x, y, w, px)
    m = l.max(2, keepdims=True); l *= F(1.27) * m / (m + F(.085)); del m                              # neri più profondi nel gas
    u = px / w; f = stendi(fili(), x, y, w, px) * (F(.25) + F(.75) * T0)[..., None]; f += alone(f, [(.6 * u, .30), (2.2 * u, .20), (8 * u, .08)], px); l += f; del f
    for a, b, t in ((.6, 9, None), (-.4, .6, T0), (-9, -.4, T)):
        s = stendi(polvere(), x, y, w, px, lambda P: (P[:, 2] >= a) & (P[:, 2] < b)); l += s if t is None else s * t[..., None]; del s
    g = (np.arange(px, dtype=F) + F(.5)) / px - F(.5); X, Y = np.meshgrid(x + g * w - 500, y + g * w - 500)
    for i in range(3): r = np.hypot(X - F(Q[i, 0] * 100), Y + F(Q[i, 1] * 100)); l += (F(.07) / (1 + (r / F(40)) ** 2) ** F(1.5) + F(.9) / (1 + (r / F(6.5)) ** 2) ** F(1.5))[..., None] * C[i]      # alone dei quark
    return pellicola(l)


if __name__ == '__main__':
    zl.main(11, image=image, details=[(507, 470, 240)])
