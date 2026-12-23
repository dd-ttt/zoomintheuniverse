"""3 — Terra: mappe NASA a 1 km (Blue Marble dicembre 2004, 21600×10800) su una sfera calcolata punto per punto in numpy.

Niente Blender e niente denoiser: ogni pixel legge direttamente la mappa, così i primi piani restano nitidi.
Luce: Sole da in alto a sinistra, atmosfera con vera diffusione di Rayleigh/Mie/ozono, ombre delle nuvole sul suolo,
riflesso del Sole sul mare increspato dal vento, banchisa artica, luci delle città sul lato in ombra.

Mappe grandi, da mettere in $ZL_TEX/terra/ (fra parentesi il nome originale e la copia usata, su raw.githubusercontent.com):
    bluemarble-200412-21600.jpg   NASA Visible Earth (world.topo.bathy.200412.3x21600x10800.jpg; stdcout1/airline3d, airports/)
    gebco-elev-21600.png          NASA Visible Earth (gebco_08_rev_elev_21600x10800.png; SolomonRFeldman/map-game, textures/)
    fair-clouds-8192.jpg          stesse nuvole di webgl-earth, versione 8k (fair_clouds_8k.jpg; KippTheKippster/TNM061-Projekt, test/mars/)
Se mancano si usano quelle piccole di three-globe (earth-blue-marble.jpg, earth-topology.png, clouds.png): stessa scena, meno dettaglio.
"""
import os, math, fcntl, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import zl
Image.MAX_IMAGE_PIXELS = None
R = 235.0                                   # raggio in unità di scena, centro in (500, 500)
LAT, LON = math.radians(31), math.radians(-11)            # punto della Terra rivolto verso la camera
CLOUD_LON = math.radians(-35.8)             # le nuvole sono ruotate rispetto alla mappa
SUN = np.array([-1, .75, 1.15]); SUN = (SUN / np.linalg.norm(SUN)).astype(np.float32)
f32 = np.float32
sm = zl.smooth


# ---------------------------------------------------------------- mappe
def _open(names, mode):
    for n in names:
        for d in (os.path.join(zl.TEX, 'terra'), zl.TEX):
            f = os.path.join(d, n)
            if os.path.exists(f):
                im = Image.open(f)
                if n == 'clouds.png': im = im.convert('RGBA').split()[3]
                return im if im.mode == mode else im.convert(mode)
    raise FileNotFoundError(names[0])


def _half(a):
    """Mappa dimezzata con media 2×2 (piramide per le inquadrature larghe)."""
    b = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2].astype(np.uint16)
    return ((b[::2, ::2] + b[1::2, ::2] + b[::2, 1::2] + b[1::2, 1::2] + 2) // 4).astype(np.uint8)


def noise_tile(n, beta, lo, hi, seed, stretch=1.0):
    """Rumore ripetibile n×n con spettro k^-beta fra lo e hi (cicli per piastrella), media 0 e varianza 1."""
    g = np.random.default_rng(seed); kx = np.fft.rfftfreq(n, 1 / n); ky = np.fft.fftfreq(n, 1 / n)[:, None] * stretch
    k = np.hypot(kx, ky); k[0, 0] = 1
    a = k ** -beta * np.exp(-(k / hi) ** 2) * (1 - np.exp(-(k / lo) ** 4)); a[0, 0] = 0
    t = np.fft.irfft2(a * np.exp(2j * np.pi * g.random(a.shape)), s=(n, n)); return (t / t.std()).astype(f32)


M = {}


def load():
    if M: return
    from scipy.ndimage import gaussian_filter
    t = time.time()
    M['col'] = [np.asarray(_open(('bluemarble-200412-21600.jpg', 'earth-blue-marble.jpg'), 'RGB'))]
    for _ in range(3): M['col'].append(_half(M['col'][-1]))
    # rilievo: a metà risoluzione, lisciato quanto basta a togliere i gradini degli 8 bit
    e = _open(('gebco-elev-21600.png', 'earth-topology.png'), 'L'); e = e.resize((min(10800, e.width), min(5400, e.height)), Image.BOX, reducing_gap=None)
    e = gaussian_filter(np.asarray(e, f32), 1.1, mode=('nearest', 'wrap')); h, w = e.shape
    M['gx'] = np.gradient(e, axis=1).astype(np.float16); M['gy'] = np.gradient(e, axis=0).astype(np.float16); M['gk'] = w / 10800; del e
    # nuvole: livelli veri della foto + una versione morbida per le ombre
    c = np.asarray(_open(('fair-clouds-8192.jpg', 'clouds.png'), 'L'), f32) / 255; k = c.shape[1] / 8192
    M['cl'] = c; M['cs'] = gaussian_filter(c, 2.0 * k, mode=('nearest', 'wrap'))
    n = np.asarray(_open(('earth-night.jpg',), 'RGB'), f32) / 255
    M['night'] = n
    # rumori: n1 fine (nuvole), n2 indipendente, n3 largo (vento), n4 striato (scia del vento)
    M['n1'] = noise_tile(2048, 1.35, 6, 700, 1); M['n2'] = noise_tile(2048, 1.35, 6, 700, 2)
    M['n3'] = noise_tile(1024, 2.0, 1.5, 300, 3); M['n4'] = noise_tile(2048, 1.2, 8, 600, 4, stretch=.22)
    M['n5'] = noise_tile(1024, 2.0, 2, 60, 5, stretch=.28)                       # liscio e allungato: crepe della banchisa
    atmosphere()
    print(f'[zl] mappe pronte in {time.time() - t:.0f}s, {M["col"][0].shape[1]} px', flush=True)


def samp(a, fx, fy, wrap_y=False):
    """Lettura bilineare; fx, fy in pixel dell'immagine, ripetuta in orizzontale."""
    h, w = a.shape[:2]; fx = fx - .5; fy = fy - .5
    x0 = np.floor(fx).astype(np.int32); y0 = np.floor(fy).astype(np.int32); tx = (fx - x0).astype(f32); ty = (fy - y0).astype(f32)
    x1 = (x0 + 1) % w; x0 %= w
    if wrap_y: y1 = (y0 + 1) % h; y0 %= h
    else: y1 = np.clip(y0 + 1, 0, h - 1); y0 = np.clip(y0, 0, h - 1)
    if a.ndim == 3: tx = tx[:, None]; ty = ty[:, None]
    return (a[y0, x0] * (1 - tx) + a[y0, x1] * tx) * (1 - ty) + (a[y1, x0] * (1 - tx) + a[y1, x1] * tx) * ty


def tile(a, u, v, size, rot=0.0, off=0.0):
    """Rumore ripetibile sul piano (u, v) in unità di scena; size = lato della piastrella."""
    c, s = math.cos(rot), math.sin(rot); n = a.shape[0] / size
    return samp(a, ((u * c - v * s) + off) * n, ((u * s + v * c) + off * 1.7) * n, True)


# ---------------------------------------------------------------- atmosfera
RT = 6371.0; THICK = 2.2                    # spessore appena esagerato, come nelle foto da lontano
HR, HM = 8.0 * THICK / RT, 1.3 * THICK / RT; TOP = 1 + 75 * THICK / RT
BR = np.array([5.8e-3, 13.5e-3, 33.1e-3]) * RT / THICK; BM = 4.0e-3 * RT / THICK; BO = np.array([.65e-3, 1.881e-3, .085e-3]) * RT / THICK


def _dens(h):
    h = np.maximum(h, 0); z = h * RT / THICK
    return np.exp(-h / HR), np.exp(-h / HM), np.clip(1 - np.abs(z - 25) / 15, 0, 1)


def _tau(d): return d[0][..., None] * BR + d[1][..., None] * BM * 1.1 + d[2][..., None] * BO


def atmosphere():
    """Tabelle: trasmittanza verso il Sole (quota, coseno) e luce diffusa verso la camera (raggio nel disco, componente solare)."""
    hs = np.linspace(0, 1, 64) ** 2 * (TOP - 1); mu = np.linspace(-.35, 1, 400); Hh, Mu = np.meshgrid(hs, mu, indexing='ij'); r = 1 + Hh
    b = r * Mu; L = -b + np.sqrt(np.maximum(b * b - r * r + TOP * TOP, 0)); tau = 0; n = 160
    for i in range(n):
        s = L * (i + .5) / n; tau = tau + _tau(_dens(np.sqrt(r * r + s * s + 2 * s * b) - 1)) * (L / n)[..., None]
    p = np.where(Mu < 0, r * np.sqrt(np.maximum(1 - Mu * Mu, 0)), 9)                # raggio che passa dietro la Terra: buio, con bordo morbido
    T = np.exp(-np.minimum(tau, 60)) * sm(1 - .004, 1 + .004, p)[..., None]; M['T'] = T.astype(f32)

    def sunT(h, m):
        i = np.sqrt(np.clip(h / (TOP - 1), 0, 1)) * 63; j = (np.clip(m, -.35, 1) + .35) / 1.35 * 399
        i0 = np.minimum(i.astype(int), 62); j0 = np.minimum(j.astype(int), 398); ti = (i - i0)[..., None]; tj = (j - j0)[..., None]
        return (T[i0, j0] * (1 - tj) + T[i0, j0 + 1] * tj) * (1 - ti) + (T[i0 + 1, j0] * (1 - tj) + T[i0 + 1, j0 + 1] * tj) * ti
    # raggi paralleli (camera ortografica): basta il raggio nel disco e l'angolo rispetto al Sole
    ins = 1 - np.linspace(1, 0, 260) ** 2.2; out = 1 + np.linspace(0, 1, 121)[1:] ** 1.6 * (TOP - 1); rr = np.r_[ins * (1 - 1e-5), out]; M['rr'] = rr
    ca = np.linspace(-1, 1, 181); Rr, Ca = np.meshgrid(rr, ca, indexing='ij'); lxy = math.hypot(SUN[0], SUN[1])
    z1 = np.sqrt(np.maximum(TOP ** 2 - Rr ** 2, 0)); z0 = np.where(Rr < 1, np.sqrt(np.maximum(1 - Rr ** 2, 0)), -z1); n = 90
    od = 0; I = 0; mu0 = float(SUN[2]); g = .76
    pr = 3 / (16 * np.pi) * (1 + mu0 ** 2); pm = 3 / (8 * np.pi) * ((1 - g * g) * (1 + mu0 ** 2)) / ((2 + g * g) * (1 + g * g + 2 * g * mu0) ** 1.5)
    e = np.linspace(0, 1, n + 1)
    for i in range(n):
        s = z1 + (z0 - z1) * (e[i] + e[i + 1]) / 2; ds = (z1 - z0) / n; q = np.sqrt(Rr ** 2 + s ** 2); d = _dens(q - 1)
        dt = _tau(d) * ds[..., None]; m = (Rr * Ca * lxy + s * SUN[2]) / q; S = sunT(q - 1, m)
        amb = .022 * sm(-.12, .3, m)[..., None] * np.array([.55, .8, 1.0])                           # diffusione multipla, approssimata
        I = I + np.exp(-(od + dt / 2)) * (S * (d[0][..., None] * BR * pr + d[1][..., None] * BM * pm) + amb * d[0][..., None] * BR) * ds[..., None]
        od = od + dt
    M['I'] = (I * np.pi).astype(f32); M['V'] = np.exp(-od).astype(f32)              # in unità di "bianco lambertiano al Sole"
    lu = M['I'] @ np.array([.3, .5, .2], f32); M['I'] = M['I'] * .82 + .18 * lu[..., None] * np.array([.7, 1.05, 1.3], f32)      # bordo un po' meno saturo
    M['wb'] = (.80 / (sunT(np.zeros(1), np.full(1, .85))[0] * M['V'][0, 90])).astype(f32)      # la neve al suolo, con il Sole alto, deve restare bianca


def air(r, q):
    """r = raggio nel disco (1 = bordo), q = seno del raggio lungo la direzione del Sole → (luce diffusa, trasmittanza)."""
    i = np.interp(r, M['rr'], np.arange(len(M['rr']))); j = (np.clip(q, -1, 1) + 1) * 90
    i0 = np.minimum(i.astype(np.int32), len(M['rr']) - 2); j0 = np.minimum(j.astype(np.int32), 179); ti = (i - i0).astype(f32)[:, None]; tj = (j - j0).astype(f32)[:, None]
    I, V = M['I'], M['V']
    return ((I[i0, j0] * (1 - tj) + I[i0, j0 + 1] * tj) * (1 - ti) + (I[i0 + 1, j0] * (1 - tj) + I[i0 + 1, j0 + 1] * tj) * ti,
            V[i0, 90] * (1 - ti) + V[i0 + 1, 90] * ti)


# ---------------------------------------------------------------- superficie
S_, C_ = math.sin(math.radians(90) - LAT), math.cos(math.radians(90) - LAT)       # rotazione attorno all'asse X


def geo(x, y, z):
    """Direzione nella scena → (longitudine, latitudine) e coseno della latitudine."""
    py = y * C_ - z * S_; pz = y * S_ + z * C_
    return LON + np.arctan2(x, -py), np.arcsin(np.clip(pz, -1, 1))


ICE_LON = np.radians([-180, -140, -100, -80, -62, -50, -38, -20, 0, 20, 45, 60, 80, 120, 180]); ICE_LAT = np.radians([68, 66, 60, 58, 71, 75, 76, 80.5, 81.5, 80.5, 77, 71, 67, 66, 68])


def shade(X, Y, u):
    """Colore lineare dei punti (X, Y) dentro il disco. u = campioni per unità di scena."""
    dx = ((X - 500) / R).astype(f32); dy = ((500 - Y) / R).astype(f32); r2 = dx * dx + dy * dy; nz = np.sqrt(np.maximum(1 - r2, 0)); r = np.sqrt(r2)
    lon, lat = geo(dx, dy, nz); cl = np.cos(lat); k = np.sqrt(2 / (1 + nz)) * R; U, V = dx * k, dy * k             # (U, V): piano per i rumori, poco deformato
    mus = dx * SUN[0] + dy * SUN[1] + nz * SUN[2]
    # --- colore vero, dal livello della piramide adatto all'inquadratura
    lv = int(np.clip(math.floor(math.log2(max(M['col'][0].shape[1] / 21600 * 14.6 / u, 1)) + .3), 0, 3)); c = M['col'][lv]; h, w = c.shape[:2]
    fx = (lon / (2 * np.pi) + .5); fy = .5 - lat / np.pi
    a = samp(c, fx * w, fy * h) / 255
    water = sm(.012, .06, a[:, 2] - a[:, 0] * 1.22 - .004) * sm(-.005, .02, a[:, 2] - a[:, 1] * 1.02) * (1 - sm(.62, .75, a[:, 1]))
    water = np.maximum(water, 1 - sm(.045, .095, a.max(1)))                    # laghi e fosse: quasi neri nella mappa
    depth = np.clip((a[:, 2] - .16) / .36, 0, 1); trop = sm(.62, .78, a[:, 1] / np.maximum(a[:, 2], .02)) * sm(.3, .45, a[:, 1])
    land = a ** 2.2; lum = land @ np.array([.3, .6, .1], f32); land = np.maximum(lum[:, None] + (land - lum[:, None]) * .93, 0) * np.array([1.0, .97, .98], f32)
    land = land * (1.60 - .60 * sm(.12, .5, lum) - .22 * sm(.35, .85, lum))[:, None]   # foreste un po' più chiare della mappa, neve meno bianca delle nuvole
    # --- mare: blu notte quasi uniforme, appena più chiaro e verde sui bassi fondali, turchese solo ai tropici
    n3 = tile(M['n3'], U, V, 420, .5); n3b = tile(M['n3'], U + 3 * n3, V, 130, 1.9, 40)
    sea = np.array([.0032, .0105, .030], f32) * (1 + .10 * n3 + .05 * n3b)[:, None]
    sea = sea + (depth ** 1.5 * (1 + .25 * n3b))[:, None] * np.array([.0035, .018, .026], f32) + (trop * .75)[:, None] * np.array([.010, .085, .095], f32)
    # --- banchisa artica: lastre bianche con crepe scure, bordo sfrangiato
    n1 = tile(M['n1'], U, V, 170, .3); n2 = tile(M['n2'], U, V, 170, 1.1, 20); n1f = tile(M['n1'], U, V, 47, 2.2, 9); n2f = tile(M['n2'], U, V, 47, .7, 31)
    ie = np.interp(lon, ICE_LON, ICE_LAT).astype(f32); edge = (lat - ie) * 57.3 + 1.7 * n3b + .9 * n1 + .5 * n1f
    ice = sm(-1.2, 2.2, edge) * water
    if ice.max() > 0:
        wx, wy = U + .35 * n1 + .05 * n1f, V + .35 * n2 + .05 * n2f
        l1 = np.abs(tile(M['n5'], wx, wy, 120, .5, 7)); l2 = np.abs(tile(M['n5'], wx, wy, 47, 2.0, 3)); l3 = np.abs(tile(M['n5'], wx, wy, 19, 1.2, 13)); solid = sm(0, 9, edge); pat = sm(-.6, 1.2, n3); seg = 1 - solid * (1 - sm(-.1, 1.1, n3b + .5 * n1))      # crepe a tratti, non linee chiuse
        lead = seg * np.maximum(np.maximum((1 - sm(.0, .05 + .07 * pat + .30 * (1 - solid), l1)) * .85, (1 - sm(.0, .06 + .08 * pat + .35 * (1 - solid), l2)) * (.25 + .5 * pat)), (1 - sm(.0, .10 + .30 * (1 - solid), l3)) * (.10 + .30 * pat))
        alb = (.47 + .07 * n3b + .045 * n2 + .02 * n1f)[:, None] * np.array([.86, .955, 1.0], f32); ice = np.clip(ice * (1 - lead * (.62 + .3 * (1 - solid))), 0, 1)
        sea = sea * (1 - ice[:, None]) + alb * ice[:, None]
    # --- rilievo
    gw = M['gx'].shape[1]; gh = M['gx'].shape[0]; ex = 1.5 * M['gk']
    sx = samp(M['gx'], fx * gw, fy * gh) / np.maximum(cl, .25) * ex; sy = samp(M['gy'], fx * gw, fy * gh) * ex; sc = .55 / np.sqrt(1 + .05 * (sx * sx + sy * sy)); sx *= sc; sy *= sc
    # assi est e nord nella scena
    slo, clo = np.sin(lon - LON), np.cos(lon - LON)
    ex_, ey_, ez_ = clo, slo * C_, -slo * S_                                     # est  = d/dlon
    sl = np.sin(lat); nx_, ny_, nz_ = -sl * slo, sl * clo * C_ + cl * S_, -sl * clo * S_ + cl * C_   # nord = d/dlat
    dl = -(sx * (ex_ * SUN[0] + ey_ * SUN[1] + ez_ * SUN[2]) - sy * (nx_ * SUN[0] + ny_ * SUN[1] + nz_ * SUN[2]))
    mul = (mus + dl * .17 * (1 - water)) / np.sqrt(1 + .03 * (sx * sx + sy * sy) * (1 - water))
    snow = sm(.42, .75, lum) * sm(.86, .96, a[:, 2] / np.maximum(a[:, 0], .02)) * (1 - water)       # calotta e neve: ondulazioni e riflesso appena azzurro
    land = land * (1 + snow * (.050 * n3b + .035 * n2 + .02 * n1f))[:, None] * (1 - snow[:, None] * np.array([.045, .012, 0], f32))
    alb = land * (1 - water)[:, None] + sea * water[:, None]
    # --- nuvole: foto vera, bordi sfilacciati da un rumore fine, volume dato dalla pendenza
    cw = M['cl'].shape[1]; ch = M['cl'].shape[0]; pole = sm(1.40, 1.50, np.abs(lat))        # vicino al polo la mappa è stirata: si passa al rumore
    wa = .20 * (1 - pole); de = (wa * (n1f + .5 * n1) / R) / np.maximum(cl, .15); dn = wa * (n2f + .5 * n2) / R
    cx = ((lon + CLOUD_LON + de) / (2 * np.pi) + .5) * cw; cy = (.5 - (lat + dn) / np.pi) * ch
    c0 = samp(M['cl'], cx, cy); c1 = samp(M['cs'], cx, cy)
    fib = tile(M['n1'], U, V, 21, 1.4, 5) if u > 2.5 else 0
    c = np.clip(c0 + .55 * (c0 - c1), 0, 1); c = c + (.075 * n1f + .04 * n2 + .05 * fib) * (.75 + .35 * n3b) * np.sqrt(np.clip(c1, 0, 1)) * (1 - .6 * c1) * sm(.02, .16, c1)
    c = c * (1 - pole) + pole * np.clip(.15 * n1 + .06 * n1f + .10 * n3b - .06, 0, .5); c = np.clip(c, 0, 1) * (1 - .55 * np.exp(-((X - 565) ** 2 + (Y - 440) ** 2) / 15 ** 2)).astype(f32)      # schiarita sopra il portale della città
    cov = sm(.20, .90, c) ** .95 * .95
    # pendenza della nube nella direzione del Sole (est, nord)
    sE = ex_ * SUN[0] + ey_ * SUN[1] + ez_ * SUN[2]; sN = nx_ * SUN[0] + ny_ * SUN[1] + nz_ * SUN[2]; st = .0032
    c2 = samp(M['cl'], cx + st * sE / np.maximum(cl, .15) / (2 * np.pi) * cw, cy - st * sN / np.pi * ch); rel = np.clip((c0 - c2) * 1.5 + .06 * n2f * c1, -.45, .45) * (1 - pole)
    # ombra al suolo: si guarda la nube lungo il raggio verso il Sole
    hc = .0028; ts = -mus + np.sqrt(np.maximum(mus * mus + 2 * hc + hc * hc, 0)); ts = np.minimum(ts, .035); qx, qy, qz = dx + SUN[0] * ts, dy + SUN[1] * ts, nz + SUN[2] * ts
    qn = 1 / np.sqrt(qx * qx + qy * qy + qz * qz); lo2, la2 = geo(qx * qn, qy * qn, qz * qn)
    cs = samp(M['cs'], ((lo2 + CLOUD_LON) / (2 * np.pi) + .5) * cw, (.5 - la2 / np.pi) * ch); shadow = 1 - .72 * sm(.10, .75, cs) * (1 - pole)
    # --- luce: Sole filtrato dall'aria, cielo azzurro, crepuscolo che si spegne piano
    j = (np.clip(mus, -.35, 1) + .35) / 1.35 * 399; T0 = np.stack([np.interp(j, np.arange(400), M['T'][0, :, i]) for i in range(3)], -1).astype(f32)
    jc = (np.clip(mus + .012, -.35, 1) + .35) / 1.35 * 399; Tc = np.stack([np.interp(jc, np.arange(400), M['T'][24, :, i]) for i in range(3)], -1).astype(f32)
    sky = (.012 * sm(-.20, .05, mus) + .085 * sm(-.06, .45, mus))[:, None] * np.array([.55, .80, 1.15], f32)
    L = alb * (T0 * (np.clip(mul, 0, None) * shadow)[:, None] + sky)
    # --- riflesso del Sole: pendenze delle onde (Cox-Munk), con chiazze di vento e scie lisce
    H = SUN + np.array([0, 0, 1], f32); H = H / np.linalg.norm(H); ch_ = dx * H[0] + dy * H[1] + nz * H[2]; tan2 = 1 / np.maximum(ch_, .2) ** 2 - 1
    near = (tan2 < .5) & (water > .02)
    if near.any():
        uu, vv = U[near], V[near]; w3, w1, w2 = n3b[near], n1[near], n2[near]
        st4 = tile(M['n4'], uu + 1.6 * w3, vv + 1.6 * w1, 150, .55, 11); wind = np.clip(.5 + .22 * w3 + .16 * st4 + .10 * w1, .05, 1.2)
        s2 = .006 + .030 * wind; gl = .0014 / s2 * np.exp(-tan2[near] / s2) * (1 + .20 * st4 + .05 * n1f[near])
        L[near] += (np.maximum(gl, 0) * water[near] * (1 - ice[near]) * shadow[near] ** 1.5)[:, None] * T0[near] * np.array([.80, .97, 1.0], f32) * .55
    # --- luci delle città
    dark = 1 - sm(-.10, .06, mus)
    if dark.max() > 0:
        N_ = M['night']; g = samp(N_, fx * N_.shape[1], fy * N_.shape[0]); gl = np.clip(g[:, 0] - .12, 0, 1) ** 1.4 * (1 + .55 * np.clip(n1f, -1.5, 2.5))
        L = L + (np.maximum(gl, 0) * dark * (1 - cov) * (1 - water))[:, None] * np.array([1.0, .66, .32], f32) * 1.7
    # --- nuvole sopra a tutto
    lit = np.clip(mus * (1 + rel * .8) + rel * .40 * sm(-.05, .25, mus), 0, None); cc = Tc * (lit * .94 * (1 + (.035 * n2 + .030 * n1f + .05 * n3b) * sm(.3, .9, c1)))[:, None] + sky * 1.1
    q = (dx * SUN[0] + dy * SUN[1]) / np.maximum(r, 1e-6) / math.hypot(SUN[0], SUN[1]); I_, V_ = air(r, q)
    cov = cov[:, None]                                                            # le nuvole alte stanno sopra a buona parte dell'aria: meno velo azzurro
    return (L * M['wb'] * V_ + I_ * HAZE) * (1 - cov) + (cc * (.82 + .16 * c)[:, None] * V_ ** .45 + I_ * HAZE * .5) * cov


HAZE = .62
WB = np.array([.955, 1.0, 1.10], f32)       # bianco tarato sulla neve al Sole


def tone(l):
    """Curva da pellicola: ombre profonde, bianchi morbidi."""
    x = np.maximum(l, 0) * WB * 1.35; return x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14)


def image(x, y, w, px):
    load(); ss = 2 if px > 3000 else 3; u = px * ss / w; pos = lambda n, c: c + ((np.arange(n) + .5) / n - .5) * w
    out = np.zeros((px, px, 3), f32); xs = pos(px * ss, x); ys = pos(px * ss, y); rows = 16 if px > 1500 else 32

    def strip(a):
        b = min(a + rows, px); Y, X = np.meshgrid(ys[a * ss:b * ss], xs, indexing='ij'); r = np.hypot(X - 500, Y - 500) / R; l = np.zeros(X.shape + (3,), f32)
        m = r < 1
        if m.any(): l[m] = shade(X[m], Y[m], u)
        h = (r >= 1) & (r < 1.35)
        if h.any():
            rh = r[h]; q = ((X[h] - 500) * SUN[0] + (500 - Y[h]) * SUN[1]) / (rh * R) / math.hypot(SUN[0], SUN[1]); I_, _ = air(np.minimum(rh, TOP), q)
            glow = (.030 * np.exp(-(rh - 1) / .016) + .010 * np.exp(-(rh - 1) / .06)) * sm(-.55, .75, q)          # alone dell'obiettivo
            l[h] = I_ * HAZE * (rh < TOP)[:, None] + glow[:, None].astype(f32) * np.array([.30, .56, 1.0], f32)
        out[a:b] = tone(l).reshape(b - a, ss, px, ss, 3).mean((1, 3))
    with open(zl.LOCK, 'w') as lk:                     # stesso semaforo dei rendering Blender
        fcntl.flock(lk, fcntl.LOCK_EX); t = time.time()
        with ThreadPoolExecutor(4) as ex: list(ex.map(strip, range(0, px, rows)))
        print(f'[zl] calcolo {px}px in {time.time() - t:.0f}s', flush=True)
    return np.clip(out, 0, 1) ** (1 / 2.2)


def post(a, x, y, w):
    """Stelle, solo fuori dal disco."""
    px = a.shape[0]; g = (np.arange(px) + .5) / px - .5; r = np.hypot(*np.meshgrid(x - 500 + g * w, y - 500 + g * w)) / R; l = np.clip(a, 0, 1) ** 2.2
    rng = np.random.default_rng(33); sky = np.zeros_like(l); u = px / w
    for sx, sy, m, t in zip(rng.uniform(0, 1000, 420), rng.uniform(0, 1000, 420), rng.power(.12, 420), rng.uniform(-1, 1, 420)):
        m = .05 + m * .9; cx, cy = (sx - x + w / 2) * u, (sy - y + w / 2) * u; s = max(.55, .32 * u * (.6 + m)); q = int(4 * s + 2)
        x0, x1, y0, y1 = int(max(cx - q, 0)), int(min(cx + q, px)), int(max(cy - q, 0)), int(min(cy + q, px))
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + .5; sky[y0:y1, x0:x1] += (m * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))[..., None] * np.array([1 + .25 * t, 1, 1 - .25 * t])
    l += sky * np.clip((r - 1.0) / .03, 0, 1)[..., None] + np.array([.0006, .0007, .0016])
    return np.clip(l, 0, 1) ** (1 / 2.2)


if __name__ == '__main__':
    zl.main(3, image=image, post=post, details=[(565, 440, 240), (430, 450, 240), (742, 262, 240), (610, 565, 240), (500, 300, 240)])
