"""17 — Marte: stesso motore della Luna (w16.py): rilievo vero, ombre portate, albedo di polvere, nubi e atmosfera sottile."""
import math
import numpy as np
import zl
from w16 import F, View, fbm, polar, stamp, small_craters, surface, stars, tone, sstep, unit
L = unit((-.69, .47, .55))                                       # Sole da in alto a sinistra
RM = 300.


def at(x, y):
    """Punto di scena → vettore sulla sfera (vista ortografica)."""
    a, b = (x - 500) / RM, (500 - y) / RM; return np.array([a, b, math.sqrt(max(1 - a * a - b * b, 0))])


def frame(c):
    e = unit(np.cross((0, 1, 0), c)); return e, np.cross(c, e)


OLY = at(450, 520); CA = .148; SH = .40                           # vulcano gigante: caldera (portale) e scudo, in raggi
POLE = unit((-.13, .915, .38))
MONTES = [(604, 497, .100, .024), (584, 566, .095, .021), (553, 634, .110, .034), (372, 352, .085, .018), (560, 330, .055, .012)]      # altri vulcani: x, y, raggio scudo, raggio caldera
# canyon: segmenti (x0, y0, x1, y1, semilarghezza in unità, profondità relativa)
CANYON = [(534, 412, 616, 397, 7.5, .9), (545, 398, 614, 384, 5.5, .85), (602, 394, 644, 381, 15, 1.1), (608, 376, 642, 366, 11.5, 1.), (618, 360, 648, 350, 8.5, .95), (630, 354, 632, 388, 7, .95), (634, 386, 708, 362, 9, 1.1), (640, 396, 690, 381, 3.4, .55), (696, 364, 740, 342, 15, .8),
          (592, 364, 610, 358, 6.5, .8), (674, 340, 682, 328, 6, .7), (560, 420, 606, 412, 2.4, .4)]
DARK = [(300, 585, .26, .11, -30, 1.), (365, 655, .30, .12, -16, 1.1), (470, 710, .40, .12, 3, 1.1), (590, 690, .28, .12, 22, .9), (262, 500, .12, .09, 40, .6), (640, 268, .30, .13, -26, 1.25), (545, 262, .24, .06, -8, .7), (385, 272, .22, .05, 14, .7), (695, 450, .18, .09, 50, .8), (655, 640, .20, .11, 30, .8), (238, 420, .10, .17, 8, .6), (330, 318, .16, .045, 24, .4)]


def mars(vw):
    U, V, ppr = vw.U, vw.V, vw.ppr; p = (vw.px_, vw.py_, vw.pz); X, Y = 500 + vw.px_ * RM, 500 - vw.py_ * RM
    def dots(c): return p[0] * F(c[0]) + p[1] * F(c[1]) + p[2] * F(c[2])
    def dist(c): return np.sqrt((p[0] - F(c[0])) ** 2 + (p[1] - F(c[1])) ** 2 + (p[2] - F(c[2])) ** 2)
    wu = fbm(U, V, 2.8, 8, 111, .85, ppr=ppr); wv = fbm(U, V, 2.8, 8, 112, .85, ppr=ppr); warp = fbm(U, V, 15, 5, 113, .75, ppr=ppr)
    dO = dist(OLY); e, n = frame(OLY); ang = np.arctan2(dots(n), dots(e)).astype(F)
    # --- altipiani craterizzati a sud, pianure lisce a nord e attorno ai vulcani
    south = sstep(-.02, .30, -V - .10 + .22 * wu - .12 * U)
    h = fbm(U, V, 2.0, 5, 121, .85, ppr=ppr) * F(.0016) + south * F(.0012); alb = np.zeros(vw.shape, F)
    def low(c):
        i = np.clip(np.searchsorted(-vw.sy, -c[:, 1]), 0, vw.shape[0] - 1); j = np.clip(np.searchsorted(vw.sx, c[:, 0]), 0, vw.shape[1] - 1); return .05 + .95 * south[i, j] * (1 - .9 * (dO[i, j] < SH))
    small_craters(vw, h, None, .105, .060, 15, keep=low, warp=warp, age=(.25, 1), ve=1.25, km=3390)
    h += fbm(U, V, 20, 9, 122, .95, ppr=ppr) * F(.0010) * (.25 + .75 * south) + fbm(U, V, 9, 7, 123, .9, mode='ridge', ppr=ppr) * F(.0007) * (1 - south)
    # --- vulcani minori
    for i, (vx, vy, r, rc) in enumerate(MONTES):
        c = at(vx, vy); d = dist(c); ee, nn = frame(c); an = np.arctan2(dots(nn), dots(ee)).astype(F); x = d / F(r) * (1 + .22 * wu + .05 * warp)
        fl = polar(an + .1 * wu, np.minimum(d / F(r), 4), 4, 2.2, 5, 130 + i, .8)
        up = np.clip(1 - x, 0, 1); h += (up ** 1.15 * .017 * (r / .1) + (1 - sstep(.6, 1.5, x)) * .0009 * fl).astype(F)
        stamp(vw, h, c + ee * rc * .12, rc, 0, warp=warp, depth=.0125 * rc / .024, floor=.62, peak=0, ext=1.6, terr=0, k_flat=1)
        stamp(vw, h, unit(c + ee * rc * .35 - nn * rc * .30), rc * .45, 0, warp=warp, depth=.005, floor=.5, peak=0, ext=1.4, terr=0, k_flat=.6)
    # --- il vulcano gigante: scudo con colate radiali e scarpata alla base
    xo = dO / F(SH) * (1 + .13 * wu + .035 * warp); up = np.clip(1 - xo, 0, 1)
    ab = ang + .10 * wu + .02 * warp; flows = polar(ab, dO, 5, 13, 7, 141, .68); rills = polar(ab, dO, 19, 16, 4, 142, .7, 'ridge') * sstep(-.1, .5, fbm(U, V, 9, 3, 145, ppr=ppr))
    shield = 1 - sstep(.96, 1.05, xo)
    h = h * (1 - .8 * shield) + (up * .046 + .0062 * (1 - sstep(.955, 1.02, xo + .03 * flows))).astype(F) + shield * (.0021 * flows + .00045 * rills + .0010 * fbm(U, V, 30, 7, 146, .9, ppr=ppr)).astype(F)
    aure = sstep(1.0, 1.06, xo) * np.exp(-np.maximum(xo - 1.02, 0) / .22) * sstep(-.35, .25, polar(ang, dO * 0 + 1, 1.2, 1, 3, 143, .7) + .15)
    h += aure * (polar(ang + .3 * wu, dO, 5, 34, 5, 144, .8, 'ridge') - .35).astype(F) * F(.0034)
    # caldera a pozzi annidati, profonda e in ombra
    rimh = .004
    def pit(c, r, dep, fl, sd):
        x = dist(c) / F(r) * (1 + .035 * warp + .10 * wu * .5); t = np.clip((x - fl) / (1 - fl), 0, 1); sl = np.abs(polar(ang + .2 * warp, x, 2.2, 5, 4, sd, .9)) * 2
        w = t ** 1.3 * (3 - 2 * t ** 1.3); w = w - .16 * sl * t * (1 - t) * 4 * .8
        return (-dep * (1 - np.clip(w, 0, 1.02))).astype(F), x
    a1, xc = pit(OLY, CA, .085, .66, 151); a2, _ = pit(unit(OLY + e * CA * .10 + n * CA * .02), CA * .70, .075, .60, 152); a3, _ = pit(unit(OLY - e * CA * .42 - n * CA * .34), CA * .42, .03, .6, 153); a4, _ = pit(unit(OLY + e * CA * .52 - n * CA * .62), CA * .30, .035, .55, 154)
    h += np.exp(-((xc - 1.05) / .10) ** 2) * F(rimh) + np.minimum(a1 + a2 + a3, a4 + (1 - sstep(.9, 1.0, xc)) * a1)
    del a1, a2, a3, a4, rills, xo, ab, x, an, fl, d
    # --- canyon: pareti a speroni, frane, labirinto di fosse all'estremità ovest
    k = 1 / RM; gul = fbm(U, V, 38, 6, 161, .9, mode='ridge', ppr=ppr); cx, cy = X + 9 * wu + 1.6 * warp, Y + 9 * wv + 1.6 * warp; can = np.full(vw.shape, 99, F); dep = np.zeros(vw.shape, F)
    for x0, y0, x1, y1, hw, dp in CANYON:
        ux, uy = x1 - x0, y1 - y0; t = np.clip(((cx - x0) * ux + (cy - y0) * uy) / (ux * ux + uy * uy), 0, 1); q = np.hypot(cx - x0 - t * ux, cy - y0 - t * uy) - hw * (.55 + .45 * np.sin(np.pi * np.clip(t * .86 + .07, 0, 1)) ** .6); s = q < can; can = np.where(s, q, can); dep = np.where(s, dp, dep).astype(F)
    cav = 1 - sstep(-4.6, 1.2, can + 2.6 * (gul - .45) + 1.6 * warp)
    lab = fbm(U + .03 * wv, V, 15, 2, 162, 1.2, mode='ridge', ppr=ppr); lm = np.exp(-(((X - 522) / 30) ** 2 + ((Y - 414) / 19) ** 2) ** 1.5); lb = sstep(.80, .97, lab) * sstep(.1, .5, lm)
    h -= (cav * (.0092 * dep) * (1 - .22 * fbm(U, V, 26, 7, 163, .75, ppr=ppr)) + lb * .0060 * (1 - cav)).astype(F)
    del gul, cx, cy, can, dep, lab, lm, lb, t, q, s
    # fratture tettoniche sottili
    fr = fbm(U * 2.2 + V * 7 + .5 * wu, V * .6 - U * .5, 3.2, 2, 165, 1.0, mode='ridge', ppr=ppr / 7); h -= sstep(.93, .995, fr) * F(.0006) * (1 - south) * (1 - shield)
    small_craters(vw, h, alb, .0065, .013, 16, warp=warp, age=(0, .8), bright=.0, ve=1.3, keep=lambda c: np.where(np.linalg.norm(c - OLY, axis=1) < CA * 1.1, 0, np.where(np.linalg.norm(c - OLY, axis=1) < SH, .25, 1.)), km=3390)
    del fr, south
    # --- albedo: polvere chiara, regioni scure di basalto, strie del vento
    dk = np.zeros(vw.shape, F)
    for dx, dy, ra, rb, rot, st in DARK:
        c = at(dx, dy); ee, nn = frame(c); a, b = dots(ee) + .09 * wu, dots(nn) + .07 * wv; r = math.radians(rot); a, b = a * F(math.cos(r)) + b * F(math.sin(r)), b * F(math.cos(r)) - a * F(math.sin(r)); q = np.exp(-.75 * ((a / F(ra)) ** 2 + (b / F(rb)) ** 2)); dk = dk + np.where(dots(c) > .05, q, 0) * F(st)
    fine = fbm(U, V, 6, 9, 171, .55, ppr=ppr); wind = fbm(U * 1.2 + V * .55 + .16 * wu, V * 5 - U * 2.2 + .16 * wv, 3.4, 7, 172, .55, ppr=ppr / 5)
    dk = np.minimum(dk, 1.2); dk = sstep(.22, 1.12, dk + (.34 * fine + .55 * wind) * (.35 + .65 * sstep(.05, .5, dk)) + .30 * fbm(U, V, 2.2, 5, 176, .7, ppr=ppr)); dk *= 1 - .8 * shield
    mott = fbm(U, V, 2.4, 9, 173, .55, ppr=ppr)
    bright = np.array([.43, .222, .115], F); dusty = np.array([.52, .335, .205], F); basalt = np.array([.105, .066, .048], F); red = np.array([.33, .130, .058], F)
    t1 = np.clip(.42 + .75 * mott + .30 * wind, 0, 1)[..., None]; C = red * (1 - t1) + bright * t1; t2 = np.clip(.9 * fbm(U, V, 1.7, 8, 174, .6, ppr=ppr) + .18, 0, 1)[..., None]; C = C + (dusty - C) * t2 * .8
    C = C + (basalt * (1 + .5 * fine[..., None]) - C) * (dk * .9)[..., None]
    C *= (1 + .10 * fbm(U, V, 27, 7, 175, .35, ppr=ppr) + .16 * shield * flows + .13 * shield * sstep(.0, .5, up) - .10 * aure)[..., None]
    fl_ = cav[..., None]; C = C + (np.array([.21, .095, .055], F) - C) * fl_ * .62                      # fondo e pareti del canyon più scuri
    C += alb[..., None] * np.array([.5, .28, .15], F)
    pit_ = (1 - sstep(.55, .97, xc))[..., None]; C = C * (1 - pit_ * .55)
    del t1, t2, dk, mott, wind, up, aure, flows, alb, shield, fl_, cav
    # --- calotta polare con solchi a spirale e anello di dune scure
    e2, n2 = frame(POLE); a, b = dots(e2), dots(n2); rp = np.arctan2(np.sqrt(a * a + b * b), dots(POLE)); th = np.arctan2(b, a)
    rr = rp + .034 * wu + .008 * warp; spiral = np.sin(th * 2 + rp * 88 + 3.0 * wu + .8 * warp); tro = sstep(.45, 1., spiral) * sstep(.03, .08, rp) * np.clip(.6 + 1.2 * fbm(U, V, 7, 3, 191, ppr=ppr), 0, 1)
    ice = (1 - sstep(.225, .262, rr + .012 * fine)) * (1 - .62 * tro); ice = np.maximum(ice, .85 * (1 - sstep(.005, .035, np.abs(rr - .300) + .04 * fine)) * sstep(.05, .3, fine))
    dunes = np.exp(-((rr - .315) / .05) ** 2) * .55 * (1 - ice); C = C * (1 - dunes[..., None]) + basalt * dunes[..., None]; C = C + (np.array([.50, .475, .455], F) - C) * ice[..., None]
    h += (1 - sstep(.12, .27, rr)) * F(.006) - tro * (rr < .24) * F(.0013)
    del e2, n2, a, b, rp, th, rr, spiral, tro, ice, dunes, fine
    # --- luce: Minnaert, ombre ammorbidite dal pulviscolo
    mu0, mu, lit, cov = surface(vw, h, L); del h; sd = dots(L); day = np.clip(sd * .85 + .15, 0, 1) * sstep(-.20, .24, sd); m0 = np.clip(mu0, 0, 1)
    I = (m0 ** .86 * mu ** -.10 * lit)[..., None]
    sky = (.055 * day ** .6 * (1 - pit_[..., 0]))[..., None] * np.array([1.0, .82, .70], F)
    col = C * (I * np.array([1.62, 1.56, 1.50], F) + sky) + np.array([.0006, .0008, .0022], F) + C * (F(.004) + F(.010) * vw.pz)[..., None] * np.array([.85, .92, 1.1], F); del C, I, sky                # la notte resta appena leggibile
    # --- nubi di ghiaccio d'acqua: sui fianchi dei vulcani, verso il polo e al lembo
    cl = fbm(U * 1.2 + .22 * wu, V * 2.0 + .22 * wv, 3.2, 8, 181, .62, ppr=ppr)
    oro = np.zeros(vw.shape, F)
    for vx, vy, r in [(604, 497, .10), (584, 566, .10), (553, 634, .11), (372, 352, .09)]:
        d = np.sqrt((X - vx + 10) ** 2 / 1.5 + (Y - vy + 3) ** 2) / (RM * r); oro = np.maximum(oro, np.exp(-(d / .95) ** 2) * .9 * (1 - np.exp(-(((X - vx) ** 2 + (Y - vy) ** 2) / (RM * r * .42) ** 2) ** 2)))
    far = np.sqrt((X - 372) ** 2 / 2.2 + (Y - 470) ** 2) / 26; oro = np.maximum(oro, np.exp(-far ** 2) * .4)
    belt = sstep(.50, .86, V + .10 * wu) * .55 + sstep(.85, 1.35, np.sqrt(U * U + V * V)) * .6
    fil = np.clip(.5 + 1.5 * cl, 0, 1.3) * (.65 + .5 * fbm(U + V * .4, V * 3.2, 16, 5, 182, .5, ppr=ppr / 3))
    cloud = np.clip(oro * .62 * fil + belt * np.clip(cl * 1.6 - .12, 0, 1) * fil, 0, .75) * sstep(1.0, 1.6, xc); lum = np.clip(dots(L), 0, 1) ** .8
    col = col * (1 - .55 * cloud[..., None]) + (cloud * lum * .62)[..., None] * np.array([.90, .93, 1.0], F)
    # --- foschia al lembo
    lz = np.sqrt(np.clip(1 - vw.r2, 0, 1)); hz = np.clip(.62 * (1 - lz) ** 3.4, 0, .6) * day ** .7
    col = col * (1 - .75 * hz[..., None]) + hz[..., None] * np.array([.62, .55, .52], F)
    return col.astype(F), cov


def image(x, y, w, px):
    sky = stars(x, y, w, px, 17); g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid((x + g * w - 500) / RM, (500 - y - g * w) / RM); r = np.hypot(X, Y)
    day = np.clip((X * L[0] + Y * L[1]) / np.maximum(r, 1e-3) + .12, 0, 1); out = np.exp(-np.maximum(r - 1, 0) / .0065) * .20 + np.exp(-np.maximum(r - 1, 0) / .022) * .022
    sky = sky + (out * day * (r > .96))[..., None] * np.array([.60, .62, .74])
    vw = View(x, y, w, px, 2, pad=.12)
    if vw.ok: sky = vw.compose(*mars(vw), sky)
    return tone(sky, 1.08) ** 1.05


if __name__ == '__main__':
    zl.main(17, image=image, details=[(450, 520, 240)])
