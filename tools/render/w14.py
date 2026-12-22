"""14 — Corpo umano: un bambino sdraiato sul prato, visto da sopra (stile film d'animazione: SDF scolpite in numpy, stoffa simulata, capelli ed erba veri)."""
import bpy, math, os
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import zl
from zl import lin
from w22 import Nodi, mesh, griglia, peli, immagine, curva, fbm, ss, esa, hermite, memo, iride, TAU

F32 = np.float32


def B(L, z=None):
    """Punti di scena (x, y[, z in unità Blender]) → unità Blender."""
    p = np.atleast_2d(np.asarray(L, float)); q = np.stack([(p[:, 0] - 500) / 100, (500 - p[:, 1]) / 100, p[:, 2] if p.shape[1] > 2 else np.full(len(p), z or 0.0)], 1); return q


# ================================================================ scultura con campi di distanza
def unisci(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def togli(a, b, k): return -unisci(-a, b, k)
def sfera(p, c, r): return np.sqrt(((p - np.asarray(c, F32)) ** 2).sum(-1)) - F32(r)


def ell(p, c, r, R=None):
    q = p - np.asarray(c, F32); q = q @ np.asarray(R, F32) if R is not None else q; r = np.asarray(r, F32); a = np.sqrt(((q / r) ** 2).sum(-1)); b = np.sqrt(((q / (r * r)) ** 2).sum(-1)); return a * (a - 1) / np.maximum(b, 1e-6)


def cono(p, a, b, ra, rb):
    """Capsula con raggi diversi alle due estremità."""
    a, b = np.asarray(a, F32), np.asarray(b, F32); d = b - a; t = np.clip(((p - a) @ d) / F32(d @ d), 0, 1); return np.sqrt(((p - a - t[..., None] * d) ** 2).sum(-1)) - (F32(ra) + F32(rb - ra) * t)


def filo(p, pts, r, k=0.0):
    """Catena di capsule lungo una polilinea; r scalare o per punto."""
    r = np.broadcast_to(r, len(pts)); d = np.full(p.shape[:-1], 9, F32)
    for i in range(len(pts) - 1): e = cono(p, pts[i], pts[i + 1], r[i], r[i + 1]); d = unisci(d, e, k) if k else np.minimum(d, e)
    return d


def rot(ax, ay, az):
    a = np.radians([ax, ay, az]); c, s = np.cos(a), np.sin(a); X = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]]); Y = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]]); Z = np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]]); return Z @ Y @ X


class Creta:
    """Un blocchetto di punti vicini da scolpire: le forme troppo lontane vengono saltate."""
    def __init__(s, p, dentro=None): s.p = p; s.q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); s.cp, s.cq = p.mean(0), s.q.mean(0); s.rp, s.rq = (np.sqrt(((a - c) ** 2).sum(1)).max() for a, c in ((s.p, s.cp), (s.q, s.cq))); s.d = np.full(len(p), 9, F32) if dentro is None else dentro
    def lungi(s, c, r, k, sp): return np.linalg.norm((s.cq if sp else s.cp) - np.asarray(c)) - (s.rq if sp else s.rp) - r - k
    def piu(s, c, r, f, k, sp=False):
        """Aggiunge la forma f(punti), contenuta nella sfera (c, r), con raccordo k. sp = simmetrica rispetto a x."""
        if s.lungi(c, r, k, sp) < s.d.max(): s.d = unisci(s.d, f(s.q if sp else s.p), k).astype(F32)
    def meno(s, c, r, f, k, sp=False):
        if s.lungi(c, r, k, sp) < -s.d.min(): s.d = -unisci(-s.d, f(s.q if sp else s.p), k).astype(F32)


def superficie(f, lo, hi, h, lip=1.25):
    """Estrae la superficie f=0 (surface nets) valutando f solo vicino al bordo. Ritorna V, F (quadrilateri)."""
    lo = np.asarray(lo, float); m = 5; nb = np.ceil((np.asarray(hi, float) - lo) / (h * m)).astype(int); n = nb * m + 1; G = np.empty(n, F32)
    def gruppi(i, lato):          # indici raggruppati per blocchi vicini
        k = i // lato; k = (k[:, 0] * 4096 + k[:, 1]) * 4096 + k[:, 2]; o = np.argsort(k, kind='stable'); return np.split(o, np.where(np.diff(k[o]))[0] + 1)
    def valuta(P, lato): out = np.empty(len(P), F32); [out.__setitem__(g, f(P[g].astype(F32))) for g in gruppi(((P - lo) / lato).astype(int), 1)]; return out
    ib = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing='ij'), -1).reshape(-1, 3); cb = valuta(lo + (ib + .5) * h * m, h * m * 9); vicino = np.abs(cb) < h * m * .87 * lip
    segno = np.where(cb < 0, -1.0, 1.0).reshape(nb); G[:-1, :-1, :-1] = segno.repeat(m, 0).repeat(m, 1).repeat(m, 2); G[-1], G[:, -1], G[:, :, -1] = 1, 1, 1
    g = np.stack(np.meshgrid(*[np.arange(m + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); ib = ib[vicino]
    for o in gruppi(ib, 5): i = (ib[o, None] * m + g[None]).reshape(-1, 3); G[i[:, 0], i[:, 1], i[:, 2]] = f((lo + i * h).astype(F32))
    D = G < 0; c = np.zeros(n - 1, np.int8)
    for a in (0, 1):
        for b in (0, 1):
            for d in (0, 1): c += D[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d]
    att = np.argwhere((c > 0) & (c < 8)); idx = np.full(n - 1, -1, np.int32); idx[tuple(att.T)] = np.arange(len(att)); S = np.zeros((len(att), 3)); W = np.zeros(len(att))
    for ax in range(3):
        o = [q for q in range(3) if q != ax]
        for a in (0, 1):
            for b in (0, 1):
                p0 = att.copy(); p0[:, o[0]] += a; p0[:, o[1]] += b; p1 = p0.copy(); p1[:, ax] += 1; v0, v1 = G[tuple(p0.T)], G[tuple(p1.T)]; x = (v0 < 0) != (v1 < 0); t = np.where(x, v0 / np.where(x, v0 - v1, 1), 0); q = p0.astype(float); q[:, ax] += t; S += q * x[:, None]; W += x
    V = lo + h * S / W[:, None]; F = []
    for ax in range(3):
        o = [(1, 2), (2, 0), (0, 1)][ax]; s0 = [slice(1, -1)] * 3; s0[ax] = slice(0, -1); s1 = list(s0); s1[ax] = slice(1, None); a, b = D[tuple(s0)], D[tuple(s1)]; e = np.argwhere(a != b); e[:, o[0]] += 1; e[:, o[1]] += 1; su = D[tuple(e.T)]
        def q(da, db): k = e.copy(); k[:, o[0]] -= da; k[:, o[1]] -= db; return idx[tuple(k.T)]
        Q = np.stack([q(1, 1), q(0, 1), q(0, 0), q(1, 0)], 1); Q[~su] = Q[~su][:, ::-1]; F.append(Q)
    F = np.concatenate(F); F = F[(F >= 0).all(1)]; V = V.astype(F32); e = h * .6; T = np.array([(1, -1, -1), (-1, 1, -1), (-1, -1, 1), (1, 1, 1)], F32); g = sum(t * valuta(V + F32(e) * t, h * 25)[:, None] for t in T) / (4 * e)          # aggancia i vertici alla superficie vera
    q = np.clip(valuta(V, h * 25), -h, h) / np.maximum((g * g).sum(1), .3); return V - (g * q[:, None]).astype(F32), F


def normali(V, F): N = np.zeros_like(V); n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); [np.add.at(N, F[:, i], n) for i in range(4)]; return N / np.maximum(np.linalg.norm(N, axis=1)[:, None], 1e-9)


# ================================================================ testa: origine fra gli occhi, y su, z verso la camera
OC = .28; TESTA = np.array([0, 2.545, 1.06]); RO = .200; ZO = .492          # semidistanza occhi, posizione, raggio e profondità del bulbo
# apertura dell'occhio destro nell'immagine (x>0), relativa al centro del bulbo: canto interno → esterno
SU = np.array([(-.150, -.026), (-.120, .024), (-.068, .070), (.0, .090), (.068, .081), (.122, .044), (.153, .002)]); GIU = np.array([(-.150, -.026), (-.104, -.056), (-.040, -.080), (.028, -.083), (.092, -.062), (.132, -.030), (.153, .002)])
BOCCA = np.array([(-.215, -.418, .545), (-.170, -.458, .606), (-.095, -.488, .655), (0, -.498, .672), (.095, -.488, .655), (.170, -.458, .606), (.215, -.418, .545)])


def palp(x, y):
    """Distanza 2D (circa) dall'apertura a mandorla: negativa dentro."""
    su, gi = np.interp(x, *curva(SU, 80).T, left=-.012, right=0), np.interp(x, *curva(GIU, 80).T, left=-.012, right=0); return np.maximum(np.maximum(y - su, gi - y) * .82, np.abs(x) - .157)


def f_testa(p):
    s = Creta(p); s.piu((0, .30, -.10), .84, lambda p: ell(p, (0, .30, -.10), (.715, .74, .84)), .1); s.piu((0, -.17, .1), .6, lambda p: ell(p, (0, -.17, .10), (.60, .60, .60)), .22); s.piu((.30, -.28, .33), .30, lambda q: sfera(q, (.30, -.28, .33), .30), .17, True)      # cranio, viso, guance
    s.piu((0, -.60, .36), .2, lambda p: sfera(p, (0, -.60, .36), .20), .20); s.piu((0, -.44, .45), .26, lambda p: ell(p, (0, -.44, .45), (.26, .16, .185)), .15); s.piu((.18, .17, .6), .24, lambda q: cono(q, (0, .175, .62), (.36, .19, .53), .06, .05), .18, True)          # mento, muso, arcate
    s.meno((OC, -.01, .9), .17, lambda q: sfera(q, (OC, -.01, .90), .17), .19, True)          # orbite
    s.piu((0, -.05, .7), .2, lambda p: cono(p, (0, .05, .605), (0, -.16, .715), .045, .062), .13); s.piu((0, -.200, .752), .082, lambda p: sfera(p, (0, -.200, .752), .082), .06); s.piu((.066, -.220, .690), .045, lambda q: sfera(q, (.066, -.220, .690), .045), .045, True)          # naso
    s.meno((.036, -.270, .740), .05, lambda q: ell(q, (.036, -.270, .740), (.020, .015, .045)), .020, True)          # narici
    # palpebre: guscio attorno al bulbo, poi si apre la fessura e si incide la piega
    O = np.array([OC, 0, ZO], F32)
    def guscio(q): l = q - O; return np.maximum(np.sqrt((l ** 2).sum(-1)) - F32(RO + .024), -.05 - l[..., 2])
    def fessura(q): l = q - O; return np.maximum(palp(l[..., 0], l[..., 1]), .02 - l[..., 2])
    def piega(q): l = q - O; a = palp(l[..., 0], l[..., 1]); d = np.sqrt((a - .042) ** 2 + (np.sqrt((l ** 2).sum(-1)) - RO - .034) ** 2) - .006; return np.where((l[..., 1] > .01) & (l[..., 2] > 0), d, 9)
    s.piu(O, RO + .024, guscio, .055, True); s.meno(O + [0, 0, .15], .17, fessura, .012, True); s.meno(O + [0, .05, .15], .24, piega, .016, True)
    # labbra
    c = curva(BOCCA, 41); u = np.linspace(-1, 1, 41); lab = (.006 + .030 * (1 - u * u) ** .7).astype(F32); arco = np.exp(-(c[:, 0] / .030) ** 2) * -.009 + np.exp(-((np.abs(c[:, 0]) - .045) / .03) ** 2) * .005; m = (0, -.47, .62)
    s.piu(m, .26, lambda p: filo(p, c + np.stack([0 * arco, .024 + arco, 0 * arco - .010], 1), lab * .80), .030); s.piu(m, .27, lambda p: filo(p, c + np.array([0, -.034, -.010]), lab * 1.06), .032)
    s.meno(m, .26, lambda p: filo(p, c + np.array([0, -.002, .027]), .004), .016); s.meno((.238, -.40, .575), .02, lambda q: sfera(q, (.238, -.400, .575), .018), .065, True); s.meno((0, -.35, .75), .07, lambda p: cono(p, (0, -.315, .765), (0, -.395, .725), .010, .018), .05)          # taglio, fossette, filtro
    # orecchie
    R = (rot(0, 62, 0) @ rot(0, 0, 8)).astype(F32)
    def orecchio(q):
        o = (q - np.array([.735, -.04, -.10], F32)) @ R; e = ell(o, (0, 0, 0), (.115, .185, .040)); an = np.sqrt((np.sqrt((o[..., 0] / .72) ** 2 + (o[..., 1] / 1.12) ** 2) - .135) ** 2 + (o[..., 2] - .025) ** 2) - .024
        return -unisci(-unisci(e, an, .02), ell(o, (-.02, -.02, .045), (.052, .085, .035)), .02)
    s.piu((.735, -.04, -.1), .20, orecchio, .035, True)
    s.piu((0, -.7, -.33), .65, lambda p: cono(p, (0, -.42, -.25), (0, -1.0, -.42), .30, .33), .12); s.piu((0, -1.25, -.52), .62, lambda p: ell(p, (0, -1.25, -.52), (.62, .36, .30)), .16); return s.d          # collo e spalle
