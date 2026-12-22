/* Zoom nell'Universo — motore dello zoom infinito.
 * Telecamera: (cx, cy) nel sistema 0..1000 del livello corrente, z = zoom.
 * Quando z ≥ R e il centro è dentro un portale si "scende" in quel mondo figlio;
 * quando z < 1 si "sale" al padre. Alcuni mondi hanno più portali (bivi): il "percorso"
 * (trail) ricorda da dove sei arrivato, così zoomando indietro torni sulla stessa strada.
 * La catena principale è circolare → zoom infinito. */
(() => {
  'use strict';
  const N = SCENES.length, N_MAIN = 12, R = 10, HALF = 500 / R, SPEED = 0.5;
  const $ = id => document.getElementById(id);
  const svg = $('world'), root = $('root');
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* niente */ } },
  };
  const mod = i => ((i % N) + N) % N;
  I18N.init();
  const t = I18N.t;

  // ---------- suoni (sintetizzati, nessun file audio) ----------
  const Sound = (() => {
    let ctx, muted = store.get('ziu-mute', false);
    const ac = () => {
      if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
      if (ctx.state === 'suspended') ctx.resume();
      return ctx;
    };
    function tone(freq, dur, type = 'sine', vol = 0.2, when = 0, slide) {
      if (muted) return;
      try {
        const c = ac(), t0 = c.currentTime + when, o = c.createOscillator(), g = c.createGain();
        o.type = type; o.frequency.setValueAtTime(freq, t0);
        if (slide) o.frequency.exponentialRampToValueAtTime(slide, t0 + dur);
        g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(vol, t0 + 0.015); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
        o.connect(g).connect(c.destination); o.start(t0); o.stop(t0 + dur + 0.05);
      } catch { /* audio non disponibile */ }
    }
    return {
      get muted() { return muted; },
      toggle() { muted = !muted; store.set('ziu-mute', muted); if (!muted) tone(660, 0.1, 'triangle', 0.12); return muted; },
      tap() { tone(600, 0.06, 'triangle', 0.07); },
      found() { [523, 659, 784, 1047].forEach((f, i) => tone(f, 0.18, 'triangle', 0.16, i * 0.09)); },
      secret() { [523, 659, 784, 1047, 1319].forEach((f, i) => tone(f, 0.22, 'square', 0.06, i * 0.1)); tone(1568, 0.7, 'triangle', 0.14, 0.5); },
      level(down) { tone(down ? 260 : 1040, 0.55, 'sine', 0.12, 0, down ? 1040 : 260); },
      hide() { tone(880, 0.1, 'sine', 0.1); tone(1320, 0.14, 'sine', 0.1, 0.1); },
      tick() { tone(1200, 0.04, 'square', 0.05); },
      fail() { tone(220, 0.35, 'sawtooth', 0.08, 0, 110); },
      win() { [523, 659, 784, 1047, 784, 1047, 1319].forEach((f, i) => tone(f, 0.2, 'triangle', 0.16, i * 0.11)); },
    };
  })();
  // ogni portale può avere il suo rapporto di zoom (p.r, di solito 10): più è alto, più il mondo figlio è piccolo
  const rOf = p => p.r || R, hOf = p => 500 / rOf(p);
  const origin = (i, k = 0) => { const p = SCENES[i].portals[k]; return [p.x - hOf(p), p.y - hOf(p)]; };
  const fixedPt = (i, k = 0) => { const o = origin(i, k), r = rOf(SCENES[i].portals[k]); return [o[0] * r / (r - 1), o[1] * r / (r - 1)]; };
  // padre "di default" di ogni mondo: il primo mondo che ha un portale verso di lui
  const DEFAULT_PARENT = SCENES.map((_, i) => {
    for (let s = 0; s < SCENES.length; s++) {
      const k = SCENES[s].portals.findIndex(p => p.to === i);
      if (k >= 0) return { s, k };
    }
    return null;
  });
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  // ---------- stato ----------
  let W = 0, H = 0, base = 1;
  let idx = 0, cx = 500, cy = 500, z = 1, depth = 0, loops = 0;
  let trail = [], autoK = 0;
  const parentOf = () => trail.length ? trail[trail.length - 1] : DEFAULT_PARENT[idx];
  const shownBranch = new Set();
  let auto = false, pendingZoom = 0, anchor = null, dirty = true;
  let challenge = null;
  let level = store.get('ziu-level', 'fun');
  let hideMode = false, chosenEmoji = '🦄';
  const found = new Set(store.get('ziu-found', []));
  let visitor = null; const visitorFound = new Set();
  let mine = [];

  const ALL = [];
  SCENES.forEach((sc, i) => sc.items.forEach((it, j) => { it.id = i + '-' + j; it.scene = i; ALL.push(it); }));
  const ITEM = Object.fromEntries(ALL.map(it => [it.id, it]));

  // ---------- immagini 3D dei mondi (img/N.webp, dettagli in js/photos.js) ----------
  // Per ogni mondo: N-s (miniatura), N (intero) e N-dK (primi piani ad alta definizione attorno ai portali).
  // I bordi delle immagini sono già sfumati nel canale alfa: niente maschere SVG, zoom fluido.
  const DPR = Math.min(devicePixelRatio || 1, 3);
  const url = (i, v = '') => `img/${i}${v}.webp?v=${IMG_V}`;
  const img = (href, x, y, w) => `<image href="${href}" x="${x}" y="${y}" width="${w}" height="${w}"/>`;
  const cache = new Map();
  function preload(href) {
    if (cache.has(href)) return;
    const im = new Image(); im.decoding = 'async'; im.src = href; cache.set(href, im);
    im.onerror = () => cache.delete(href);
  }
  const ready = href => { const im = cache.get(href); return !!im && im.complete && im.naturalWidth > 0; };

  // ---------- costruzione della pila di livelli ----------
  const glyph = (x, y, s, e) =>
    `<circle cx="${x}" cy="${y}" r="${s * 0.8}" fill="transparent"/><text transform="translate(${x} ${y}) scale(${s / 100})" font-size="100">${esc(e)}</text>`;

  // Disegna solo ciò che si vede (LOD): miniature per i mondi lontani, immagine intera per quello attuale,
  // primo piano solo attorno al portale a cui ci si avvicina, padre solo se spunta ai bordi.
  // dk = portale di cui mostrare il primo piano (-1 = nessuno)
  // tiles = tasselli nitidi visibili adesso, es. ['12', '13'] (riga, colonna)
  function sceneMarkup(i, full, dk, kidFn, tiles) {
    const sc = SCENES[i];
    let pics = '';
    if (!full || !ready(url(i))) pics += img(url(i, '-s'), 0, 0, 1000);
    if (full) {
      pics += img(url(i), 0, 0, 1000);
      if (tiles) tiles.forEach(n => { pics += img(url(i, '-t' + n), n[1] * TW - LAP, n[0] * TW - LAP, TW + 2 * LAP); });
      if (dk >= 0) detailsOf(i, dk).forEach(d => { const [x, y, w] = PHOTOS[i][d]; pics += img(url(i, '-d' + d), x - w / 2, y - w / 2, w); });
    }
    let kids = '';
    sc.portals.forEach((p, k) => {
      const inner = kidFn ? kidFn(p, k) : '';
      if (inner) kids += `<g data-kid="${i}:${k}" transform="translate(${p.x - hOf(p)} ${p.y - hOf(p)}) scale(${1 / rOf(p)})">${inner}</g>`;
    });
    const items = sc.items.map(it =>
      `<g class="item${found.has(it.id) ? ' found' : ''}" data-item="${it.id}">${glyph(it.x, it.y, it.s, it.e)}</g>`).join('');
    const secrets = (list, kind) => list.map((s, j) => s.l === i ?
      `<g class="secret" data-secret="${kind}:${j}">${glyph(s.x, s.y, s.s, s.e)}</g>` : '').join('');
    return `<g>${pics}${items}${visitor ? secrets(visitor.s, 'v') : ''}${secrets(mine, 'm')}${kids}</g>`;
  }
  const TW = 250, LAP = 1.5;   // 4×4 tasselli da 250 unità, sovrapposti di 1,5 (come in tools/render/zl.py)
  function visibleTiles() {
    if (!HD.has(idx) || 1000 * z * base * DPR < 2900) return [];              // l'immagine intera (2600 px) basta ancora
    const hw = W / 2 / (z * base), hh = H / 2 / (z * base), out = [], q = v => clamp(Math.floor(v / TW), 0, 3);
    for (let r = q(cy - hh); r <= q(cy + hh); r++) for (let c = q(cx - hw); c <= q(cx + hw); c++) out.push(`${r}${c}`);
    return out;
  }
  const detailsOf = (i, k) => { const p = SCENES[i].portals[k]; return PHOTOS[i].map((d, j) => j).filter(j => Math.hypot(PHOTOS[i][j][0] - p.x, PHOTOS[i][j][1] - p.y) < 2); };
  const smooth = (a, b, v) => { const u = clamp((v - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };
  // Quanto si vede il mondo figlio dietro il portale k: invisibile da lontano (il padre disegna lì qualcosa di naturale),
  // pieno quando ci si arriva sopra. I portali "solid" (pianeti, coccinella, bambino) si vedono sempre.
  function kidOpacity(k) {
    const p = SCENES[idx].portals[k]; if (p.solid) return 1;
    const r = rOf(p), d = Math.hypot(p.x - cx, p.y - cy) * z;
    return smooth(Math.log(0.28 * r), Math.log(0.66 * r), Math.log(z)) * (1 - smooth(300, 600, d));
  }
  let kidEls = [], lodKey = '';
  function computeLod() {
    const cover = Math.hypot(cx - 500, cy - 500) + Math.hypot(W, H) / 2 / (z * base);   // quanto lontano dal centro arriva lo schermo
    const kids = SCENES[idx].portals.map((p, k) => kidOpacity(k) < 0.004 ? 0 : 1000 * z * base * DPR / rOf(p) < 420 ? 1 : 2);
    return { parent: cover > 400, det: z >= 1.35 ? nearestPortal() : -1, kids, tiles: visibleTiles() };
  }
  const keyOf = l => `${l.parent}|${l.det}|${l.kids}|${l.tiles}`;
  function build() {
    const lod = computeLod(); lodKey = keyOf(lod);
    const par = parentOf(), solidLeaf = p => p.solid ? sceneMarkup(p.to, false, -1) : '';
    const cur = sceneMarkup(idx, true, lod.det, (p, k) => lod.kids[k] ? sceneMarkup(p.to, lod.kids[k] > 1, -1, solidLeaf) : '', lod.tiles);
    const html = lod.parent
      ? sceneMarkup(par.s, true, par.k, (p, k) => k === par.k ? cur : solidLeaf(p))
      : `<g><g transform="translate(${origin(par.s, par.k).join(' ')}) scale(${1 / rOf(SCENES[par.s].portals[par.k])})">${cur}</g></g>`;
    // riusa gli <image> già caricati: nessuno sfarfallio quando si ricostruisce
    const pool = new Map(); root.querySelectorAll('image').forEach(n => pool.set(n.getAttribute('href'), n));
    root.innerHTML = html;
    root.querySelectorAll('image').forEach(n => {
      const h = n.getAttribute('href'), o = pool.get(h); if (!o) return;
      pool.delete(h); for (const a of ['x', 'y', 'width', 'height']) o.setAttribute(a, n.getAttribute(a)); n.replaceWith(o);
    });
    kidEls = SCENES[idx].portals.map((p, k) => p.solid ? null : root.querySelector(`[data-kid="${idx}:${k}"]`));
    // prepara in anticipo ciò che servirà tra poco
    preload(url(idx)); preload(url(par.s));
    const near = SCENES[idx].portals[nearestPortal()];
    if (z > 1.2) { preload(url(near.to)); detailsOf(idx, nearestPortal()).forEach(d => preload(url(idx, '-d' + d))); }
    dirty = true;
  }
  function checkLod() { if (keyOf(computeLod()) !== lodKey) build(); }
  function render() {
    const par = parentOf(), k = z * base, o = origin(par.s, par.k);
    const pr = rOf(SCENES[par.s].portals[par.k]), px = o[0] + cx / pr, py = o[1] + cy / pr;
    root.setAttribute('transform', `translate(${W / 2} ${H / 2}) scale(${k * pr}) translate(${-px} ${-py})`);
    kidEls.forEach((el, i) => { if (el) el.setAttribute('opacity', kidOpacity(i).toFixed(3)); });
    renderMarks();
  }

  // ---------- segnalini dei passaggi: un tocco e si vola dentro ----------
  const marks = $('marks'); let markFor = -1, fly = -1;
  const flyTo = k => { setAuto(false); pendingZoom = 0; Sound.tap(); fly = k; };
  function renderMarks() {
    const ps = SCENES[idx].portals;
    if (markFor !== idx) {
      markFor = idx; marks.innerHTML = '';
      ps.forEach((p, k) => {
        const b = document.createElement('button'); b.className = 'mark-btn'; b.textContent = SCENES[p.to].emoji;
        b.title = SCENES[p.to].name; b.setAttribute('aria-label', t('goTo', SCENES[p.to].name));
        b.dataset.mark = k;
        b.onclick = e => { if (!e.detail) flyTo(k); };                        // da tastiera; mouse e dita passano da tap()
        marks.appendChild(b);
      });
    }
    ps.forEach((p, k) => {
      const b = marks.children[k], s = z * base, o = 1 - smooth(Math.log(0.24 * rOf(p)), Math.log(0.46 * rOf(p)), Math.log(z));
      b.style.opacity = o; b.style.visibility = o < 0.05 || hideMode ? 'hidden' : 'visible';
      b.style.transform = `translate(${(W / 2 + (p.x - cx) * s).toFixed(1)}px, ${(H / 2 + (p.y - cy) * s).toFixed(1)}px)`;
    });
  }

  // ---------- passaggi di livello ----------
  function normalize() {
    let changed = false, looped = false;
    for (let g = 0; g < 8; g++) {
      {
        const k = SCENES[idx].portals.findIndex(p => z >= rOf(p) && Math.abs(cx - p.x) <= hOf(p) && Math.abs(cy - p.y) <= hOf(p));
        if (k >= 0) {
          const o = origin(idx, k), to = SCENES[idx].portals[k].to;
          trail.push({ s: idx, k }); if (trail.length > 80) trail.shift();
          if (to === 0 && idx === N_MAIN - 1) { loops++; looped = true; }
          const r = rOf(SCENES[idx].portals[k]);
          cx = (cx - o[0]) * r; cy = (cy - o[1]) * r; z /= r; idx = to; depth++; changed = true; continue;
        }
      }
      if (z < 1) {
        const p = trail.pop() || DEFAULT_PARENT[idx];
        if (idx === 0 && p.s === N_MAIN - 1) loops--;
        const o = origin(p.s, p.k);
        const r = rOf(SCENES[p.s].portals[p.k]);
        cx = o[0] + cx / r; cy = o[1] + cy / r; z *= r; idx = p.s; depth--; changed = true; continue;
      }
      break;
    }
    cx = clamp(cx, 0, 1000); cy = clamp(cy, 0, 1000);
    const lim = SCENES[idx].portals[nearestPortal()], free = hideMode || mine.concat(visitor ? visitor.s : []).some(s => s.l === idx);
    z = Math.min(z, rOf(lim) * (free ? 4 : 1.3));
    dirty = true;
    if (changed) {
      fly = -1;
      const n = SCENES[idx].portals.length;
      autoK = n > 1 ? Math.floor(Math.random() * n) : 0;   // ai bivi il viaggio automatico sceglie a caso
      build(); updateHUD(true);
      if (looped && loops === 1) toast(t('loopToast'));
      else if (n > 1 && !shownBranch.has(idx)) { shownBranch.add(idx); toast(t('branch' + idx) || t('branchGeneric')); }
    }
  }
  function nearestPortal() {
    let best = 0, bd = Infinity;
    SCENES[idx].portals.forEach((p, k) => { const d = Math.hypot(p.x - cx, p.y - cy); if (d < bd) { bd = d; best = k; } });
    return best;
  }
  function zoomAt(sx, sy, factor) {
    const k = z * base, wx = cx + (sx - W / 2) / k, wy = cy + (sy - H / 2) / k;
    z *= factor;
    const k2 = z * base;
    cx = wx - (sx - W / 2) / k2; cy = wy - (sy - H / 2) / k2;
    if (factor > 1 && !hideMode) magnet(Math.log(factor));
    normalize();
  }
  // zoomando forte, la vista scivola da sola verso il passaggio più vicino: non si resta mai bloccati
  function magnet(step) {
    const p = SCENES[idx].portals[nearestPortal()], r = rOf(p), k = smooth(0.45, 0.85, z / r) * 3.5;
    const a = 1 - Math.exp(-step * k); cx += (p.x - cx) * a; cy += (p.y - cy) * a;
  }
  function pan(dx, dy) { const k = z * base; cx -= dx / k; cy -= dy / k; normalize(); }

  // ---------- loop di animazione ----------
  let last = performance.now();
  function frame(t) {
    const dt = Math.min(0.05, (t - last) / 1000); last = t;
    if (pendingZoom) {
      const step = pendingZoom * Math.min(1, dt * 8);
      pendingZoom -= step; if (Math.abs(pendingZoom) < 1e-4) pendingZoom = 0;
      const a = anchor || [W / 2, H / 2];
      zoomAt(a[0], a[1], Math.exp(step));
    }
    if (auto || fly >= 0) {
      const fp = fixedPt(idx, fly >= 0 ? fly : autoK), zo = z;
      z *= Math.exp((fly >= 0 ? 1.5 : SPEED) * dt);
      const ratio = zo / z;
      cx = fp[0] + (cx - fp[0]) * ratio; cy = fp[1] + (cy - fp[1]) * ratio;
      const ix = fp[0] + (500 - fp[0]) / z, iy = fp[1] + (500 - fp[1]) / z, a = Math.min(1, dt * (fly >= 0 ? 4 : 1.5));
      cx += (ix - cx) * a; cy += (iy - cy) * a;
      normalize();
    }
    if (dirty) { checkLod(); render(); updateLadder(); dirty = false; }
    Fx.frame(dt);
    requestAnimationFrame(frame);
  }

  // ---------- particelle in profondità (stelle, bollicine, neve, polline, scintille) ----------
  // Un solo canvas leggero sopra il mondo: quando zoomi ti passano accanto, e si capisce quanto vai veloce.
  const Fx = (() => {
    const cv = $('fx'), g = cv.getContext('2d'), rm = matchMedia('(prefers-reduced-motion: reduce)');
    // [colore, quantità, raggio, velocità x, velocità y, tremolio, bollicina]
    const KIND = {
      star: ['210,225,255', 26, 1.1, 0, 0, .6], dust: ['255,240,200', 16, 1.6, 6, -3, .5], pollen: ['255,246,190', 18, 2, 9, -5, .4],
      bubble: ['200,235,255', 22, 3.2, 2, -26, .2, 1], snow: ['255,255,255', 34, 2.2, 8, 22, .2], ember: ['255,140,50', 24, 1.7, 7, -34, .8],
      plasma: ['255,170,150', 16, 2.4, 16, 3, .2], glow: ['150,190,255', 24, 1.8, 3, -3, .8], hot: ['255,170,110', 24, 1.9, 4, -4, .9], none: ['0,0,0', 0, 0, 0, 0, 0],
    };
    const OF = ['star', 'star', 'star', 'star', 'none', 'pollen', 'dust', 'dust', 'glow', 'glow', 'glow', 'hot', 'bubble', 'bubble', 'pollen', 'plasma', 'star', 'star', 'star', 'ember', 'pollen', 'snow', 'none', 'dust'];
    let ps = [], sprite = null, kind = null, lastPos = null, time = 0, blank = true;
    const spawn = () => ({ x: Math.random() * W, y: Math.random() * H, d: .35 + Math.random() * .9, p: Math.random() * 6.3 });
    function setKind(name) {
      kind = KIND[name]; kind.name = name; ps = Array.from({ length: kind[1] }, spawn);
      sprite = document.createElement('canvas'); sprite.width = sprite.height = 64; const c = sprite.getContext('2d'), rgb = kind[0];
      const gr = c.createRadialGradient(32, 32, 0, 32, 32, 31);
      (kind[6] ? [[0, .06], [.72, .1], [.86, .75], [.96, .12], [1, 0]] : [[0, 1], [.18, .8], [.45, .2], [1, 0]]).forEach(([o, a]) => gr.addColorStop(o, `rgba(${rgb},${a})`));
      c.fillStyle = gr; c.fillRect(0, 0, 64, 64);
      if (kind[6]) { c.fillStyle = 'rgba(255,255,255,.8)'; c.beginPath(); c.arc(22, 21, 4, 0, 7); c.fill(); }
    }
    return {
      resize() { cv.width = W; cv.height = H; ps.forEach(p => Object.assign(p, spawn())); },
      frame(dt) {
        if (rm.matches || document.hidden) { if (!blank) { g.clearRect(0, 0, W, H); blank = true; } return; }
        const name = OF[idx] || 'none';
        if (!kind || kind.name !== name) setKind(name);
        // posizione assoluta della telecamera: il cambio di livello non deve far saltare le particelle
        const now = { idx, z, cx, cy, depth }, l = lastPos; lastPos = now;
        let f = 1, mx = 0, my = 0;
        if (l && l.idx === idx && l.depth === depth) { f = clamp(z / l.z, .6, 1.7); mx = (l.cx - cx) * z * base; my = (l.cy - cy) * z * base; }
        g.clearRect(0, 0, W, H); if (!ps.length) { blank = true; return; }
        blank = false; time += dt;
        for (const p of ps) {
          const e = Math.pow(f, p.d * 1.3);
          p.x = W / 2 + (p.x - W / 2) * e + mx * p.d * .5 + kind[3] * p.d * dt + Math.sin(time * .7 + p.p) * 5 * dt;
          p.y = H / 2 + (p.y - H / 2) * e + my * p.d * .5 + kind[4] * p.d * dt;
          if (p.x < -40 || p.x > W + 40 || p.y < -40 || p.y > H + 40) {
            Object.assign(p, spawn());
            if (f < .999) { if (Math.random() < .5) p.x = Math.random() < .5 ? -30 : W + 30; else p.y = Math.random() < .5 ? -30 : H + 30; }
            else if (f < 1.001) { if (Math.abs(kind[4]) > Math.abs(kind[3])) p.y = kind[4] < 0 ? H + 30 : -30; else p.x = -30; }
            p.a = 0;
          }
          p.a = Math.min(1, (p.a === undefined ? 1 : p.a) + dt * 1.5);
          const s = kind[2] * p.d * p.d * 6;
          g.globalAlpha = p.a * .55 * (1 - kind[5] * (.5 + .5 * Math.sin(time * 1.7 + p.p * 5)));
          g.drawImage(sprite, p.x - s, p.y - s, s * 2, s * 2);
        }
      },
    };
  })();

  function resize() { W = innerWidth; H = innerHeight; base = Math.min(W, H) / 1000; dirty = true; Fx.resize(); }
  addEventListener('resize', resize);

  // ---------- input ----------
  const ptrs = new Map(); let down = null, pinch = null;
  const pinchState = () => {
    const [a, b] = [...ptrs.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) || 1 };
  };
  // i segnalini stanno sopra al mondo ma non lo bloccano: anche da lì si trascina, si pizzica e si zooma
  const onDown = e => {
    fly = -1;
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try { svg.setPointerCapture(e.pointerId); } catch { /* niente */ }
    if (ptrs.size === 1) down = { x: e.clientX, y: e.clientY, target: e.target, moved: false };
    else { if (down) down.moved = true; pinch = pinchState(); }
  };
  svg.addEventListener('pointerdown', onDown); marks.addEventListener('pointerdown', onDown);
  svg.addEventListener('pointermove', e => {
    const p = ptrs.get(e.pointerId); if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (ptrs.size === 1 && down) {
      if (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 7) { down.moved = true; setAuto(false); }
      if (down.moved) pan(dx, dy);
    } else if (ptrs.size >= 2 && pinch) {
      const n = pinchState();
      setAuto(false);
      zoomAt(n.x, n.y, n.d / pinch.d);
      pan(n.x - pinch.x, n.y - pinch.y);
      pinch = n;
    }
  });
  function endPtr(e) {
    if (!ptrs.has(e.pointerId)) return;
    if (ptrs.size === 1 && down && !down.moved && e.type === 'pointerup') tap(down.target, e.clientX, e.clientY);
    ptrs.delete(e.pointerId);
    if (ptrs.size < 2) pinch = null;
    if (ptrs.size === 0) down = null;
  }
  svg.addEventListener('pointerup', endPtr);
  svg.addEventListener('pointercancel', endPtr);
  addEventListener('wheel', e => {
    if (e.target.closest && e.target.closest('.overlay, .panel, .ladder, input, textarea')) return;   // qui la rotella scorre la lista
    e.preventDefault(); setAuto(false); fly = -1;
    const unit = e.deltaMode === 1 ? 0.05 : e.deltaMode === 2 ? 1 : 0.0018;
    anchor = [e.clientX, e.clientY];
    pendingZoom = clamp(pendingZoom - e.deltaY * unit, -Math.log(12), Math.log(12));
  }, { passive: false });
  addEventListener('keydown', e => {
    if (e.target.closest('input, textarea')) return;
    const step = 60;
    if (e.key === '+' || e.key === '=') { anchor = null; pendingZoom += Math.log(2); }
    else if (e.key === '-' || e.key === '_') { anchor = null; pendingZoom -= Math.log(2); }
    else if (e.key === ' ') { e.preventDefault(); setAuto(!auto); }
    else if (e.key === 'ArrowLeft') pan(step, 0);
    else if (e.key === 'ArrowRight') pan(-step, 0);
    else if (e.key === 'ArrowUp') pan(0, step);
    else if (e.key === 'ArrowDown') pan(0, -step);
    else if (e.key === 'Escape') closeModal();
  });

  function tap(target, x, y) {
    const mk = target && target.closest && target.closest('[data-mark]');
    if (mk) return flyTo(+mk.dataset.mark);
    const it = target && target.closest && target.closest('[data-item]');
    if (it) return collect(it.dataset.item, x, y);
    const sc = target && target.closest && target.closest('[data-secret]');
    if (sc) return openSecret(sc.dataset.secret, x, y);
    if (hideMode) placeSecret(x, y);
  }

  // ---------- oggetti nascosti ----------
  function collect(id, x, y) {
    const it = ITEM[id];
    if (challenge && challenge.targets.includes(id) && !challenge.found.has(id)) {
      challenge.found.add(id); confetti(x, y); Sound.found(); updateChallenge();
      if (challenge.found.size === challenge.targets.length) return endChallenge(true);
      toast(t('chFound', `${it.e} ${it.name}`, challenge.targets.length - challenge.found.size));
      if (!found.has(id)) { found.add(id); store.set('ziu-found', [...found]); build(); updateHUD(false); }
      return;
    }
    if (found.has(id)) { toast(t('alreadyFound', `${it.e} ${it.name}`)); Sound.tap(); return; }
    found.add(id); store.set('ziu-found', [...found]);
    confetti(x, y); Sound.found();
    const world = SCENES[it.scene].items.every(i => found.has(i.id));
    toast(t('youFound', `${it.e} ${it.name}`) + (world ? '<br>' + t('worldDone', SCENES[it.scene].name) : ''));
    build(); updateHUD(false);
    if (found.size === ALL.length) setTimeout(() => Sound.win() || showModal(t('allFound')), 900);
  }
  function hintFor(it) {
    const dx = it.x - 500, dy = it.y - 500;
    const where = t('where', dy < -120 ? -1 : dy > 120 ? 1 : 0, dx < -120 ? -1 : dx > 120 ? 1 : 0);
    return t('hintItem', `${it.e} <b>${esc(it.name)}</b>`, where, esc(SCENES[it.scene].name), it.s < 9);
  }

  // ---------- segreti (nascondi & condividi) ----------
  function b64e(obj) {
    const bytes = new TextEncoder().encode(JSON.stringify(obj)); let bin = '';
    bytes.forEach(b => bin += String.fromCharCode(b));
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }
  function b64d(str) {
    const bin = atob(str.replace(/-/g, '+').replace(/_/g, '/'));
    return JSON.parse(new TextDecoder().decode(Uint8Array.from(bin, c => c.charCodeAt(0))));
  }
  function readHash() {
    const m = location.hash.match(/[#&]s=([A-Za-z0-9_-]+)/);
    if (!m) return null;
    try {
      const d = b64d(m[1]), num = (v, a, b) => Number.isFinite(+v) ? clamp(+v, a, b) : null;
      const s = (Array.isArray(d.s) ? d.s : []).slice(0, 20).map(x => ({
        l: num(x.l, 0, N - 1) | 0, x: num(x.x, 0, 1000), y: num(x.y, 0, 1000), s: num(x.s, 0.05, 120),
        e: String(x.e || '🎁').slice(0, 16), m: String(x.m || '').slice(0, 300),
      })).filter(x => x.x !== null && x.y !== null && x.s !== null);
      return s.length ? { n: String(d.n || '').slice(0, 40), s } : null;
    } catch { return null; }
  }
  function locate(sx, sy) {
    const k = z * base;
    let x = cx + (sx - W / 2) / k, y = cy + (sy - H / 2) / k, l = idx, px = k;
    if (Math.hypot(x - 500, y - 500) > 450) {
      const par = parentOf(); l = par.s; const o = origin(par.s, par.k), r = rOf(SCENES[par.s].portals[par.k]); x = o[0] + x / r; y = o[1] + y / r; px = k * r;
    } else {
      for (let d = 0; d < 2; d++) {
        const kk = SCENES[l].portals.findIndex((p, j) => Math.hypot(x - p.x, y - p.y) < hOf(p) * 0.85 && (p.solid || (d === 0 && kidOpacity(j) > 0.5)));
        if (kk < 0) break;
        const o = origin(l, kk), r = rOf(SCENES[l].portals[kk]); x = (x - o[0]) * r; y = (y - o[1]) * r; l = SCENES[l].portals[kk].to; px /= r;
      }
    }
    return { l, x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100, px };
  }
  function placeSecret(sx, sy) {
    const p = locate(sx, sy);
    const s = Math.round(clamp(28 / p.px, 0.05, 120) * 1000) / 1000;
    mine.push({ l: p.l, x: p.x, y: p.y, s, e: chosenEmoji, m: $('hideMsg').value.trim().slice(0, 300) });
    build(); updateHideCount(); confetti(sx, sy, 10); Sound.hide();
    toast(t('hiddenIn', chosenEmoji, SCENES[p.l].name));
  }
  function openSecret(key, x, y) {
    const [kind, j] = key.split(':'), list = kind === 'v' ? visitor && visitor.s : mine, s = list && list[+j];
    if (!s) return;
    confetti(x, y, 40); Sound.secret();
    const who = kind === 'v' ? (visitor.n || t('someone')) : '';
    if (kind === 'v') { visitorFound.add(+j); updateBanner(); }
    const card = document.createElement('div');
    card.innerHTML = `<div class="big"></div><h2></h2><p class="msg"></p>`;
    card.querySelector('.big').textContent = s.e;
    card.querySelector('h2').textContent = kind === 'v' ? t('foundSecretOf', who) : t('yourSecret');
    card.querySelector('.msg').textContent = s.m ? `“${s.m}”` : t('noMessage');
    if (kind === 'v' && visitorFound.size === visitor.s.length) card.insertAdjacentHTML('beforeend', `<p>${t('allSecrets')}</p>`);
    showModal(card);
  }

  // ---------- sfida a tempo ----------
  const CH_N = 5, CH_TIME = 180;
  function startChallenge() {
    setHide(false); setAuto(false); closeModal();
    const pool = ALL.filter(it => it.scene !== idx), targets = [];
    const bySc = new Map();
    pool.forEach(it => { if (!bySc.has(it.scene)) bySc.set(it.scene, []); bySc.get(it.scene).push(it); });
    const scs = [...bySc.keys()].sort(() => Math.random() - 0.5).slice(0, CH_N);
    scs.forEach(sc => { const l = bySc.get(sc); targets.push(l[Math.floor(Math.random() * l.length)].id); });
    challenge = { targets, found: new Set(), end: Date.now() + CH_TIME * 1000, timer: setInterval(tickChallenge, 250), warned: false };
    document.body.classList.add('challenge');
    $('chBar').hidden = false; updateChallenge();
    toast(t('chStart', CH_N, CH_TIME / 60));
    Sound.win();
  }
  function tickChallenge() {
    if (!challenge) return;
    const left = Math.max(0, Math.ceil((challenge.end - Date.now()) / 1000));
    $('chTime').textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
    $('chTime').classList.toggle('low', left <= 20);
    if (left <= 10 && left > 0 && left !== challenge.lastTick) { challenge.lastTick = left; Sound.tick(); }
    if (left === 0) endChallenge(false);
  }
  function updateChallenge() {
    const box = $('chItems'); box.innerHTML = '';
    challenge.targets.forEach(id => {
      const it = ITEM[id], b = document.createElement('button');
      b.textContent = it.e; b.className = challenge.found.has(id) ? 'ok' : 'sil';
      b.title = challenge.found.has(id) ? it.name : t('hintTitle');
      b.onclick = () => toast(challenge.found.has(id) ? `✅ ${it.e} ${it.name}` : hintFor(it));
      box.appendChild(b);
    });
  }
  function endChallenge(won) {
    if (!challenge) return;
    clearInterval(challenge.timer);
    const n = challenge.found.size, took = CH_TIME - Math.max(0, Math.ceil((challenge.end - Date.now()) / 1000));
    challenge = null; document.body.classList.remove('challenge'); $('chBar').hidden = true;
    if (won === null) return toast(t('chCancelled'));
    const best = store.get('ziu-best', null);
    const fmt = sec => `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;
    let h;
    if (won) {
      Sound.win();
      const record = best === null || took < best;
      if (record) store.set('ziu-best', took);
      h = t('chWon', CH_N, fmt(took), record, record ? '' : fmt(best));
    } else {
      Sound.fail();
      h = t('chLost', n, CH_N, best !== null ? fmt(best) : '');
    }
    h += `<div class="row center"><button class="primary big-btn" id="chAgain">${t('chAgain')}</button></div>`;
    showModal(h); $('chAgain').onclick = startChallenge;
  }
  $('btnChallenge').onclick = () => challenge ? endChallenge(null) : startChallenge();
  $('chStop').onclick = () => endChallenge(null);

  // ---------- scala laterale ----------
  const ladder = $('ladder');
  SCENES.forEach((sc, i) => {
    if (i === N_MAIN) { const sep = document.createElement('span'); sep.className = 'sep'; ladder.appendChild(sep); }
    const b = document.createElement('button'); b.textContent = sc.emoji;
    b.onclick = () => { setAuto(false); Sound.tap(); window.ziu.go(i); toast(`${sc.emoji} ${sc.name}`); };
    ladder.appendChild(b);
  });
  const ladderMark = document.createElement('span'); ladderMark.className = 'mark'; ladder.appendChild(ladderMark);
  function labelLadder() {
    ladder.querySelectorAll('button').forEach((b, i) => { b.title = SCENES[i].name; b.setAttribute('aria-label', t('goTo', SCENES[i].name)); });
  }
  function updateLadder() {
    const frac = clamp(Math.log(z) / Math.log(R), 0, 1), btns = ladder.querySelectorAll('button'), b = btns[idx];
    if (b) ladderMark.style.top = (b.offsetTop + b.offsetHeight * (0.15 + 0.7 * frac)) + 'px';
    btns.forEach((x, i) => x.classList.toggle('on', i === idx));
  }

  // ---------- HUD ----------
  let lastShown = -1;
  function updateHUD(levelChanged) {
    const sc = SCENES[idx];
    $('placeEmoji').textContent = sc.emoji;
    $('placeName').textContent = sc.name;
    $('placeScale').textContent = sc.scale;
    const lt = typeof LEVEL_TEXT !== 'undefined' && LEVEL_TEXT[idx] && LEVEL_TEXT[idx][level];
    $('factText').textContent = (level !== 'fun' && lt && (lt[I18N.lang] || lt.en)) || sc.fact;
    document.querySelectorAll('#levels button').forEach(b => b.classList.toggle('on', b.dataset.level === level));
    $('foundCount').textContent = found.size;
    $('depth').textContent = t('level', depth) + (loops > 0 ? t('loops', loops) : '');
    const tray = $('trayItems'); tray.innerHTML = '';
    sc.items.forEach(it => {
      const b = document.createElement('button');
      b.className = 'tray-item' + (found.has(it.id) ? '' : ' sil');
      b.textContent = it.e; b.title = found.has(it.id) ? it.name : t('hintTitle');
      b.setAttribute('aria-label', found.has(it.id) ? t('foundTag', it.name) : t('toFind'));
      b.onclick = () => toast(found.has(it.id) ? `✅ ${it.e} ${it.name}` : hintFor(it));
      tray.appendChild(b);
    });
    if (levelChanged && idx !== lastShown) {
      lastShown = idx;
      const bt = $('bigTitle');
      bt.textContent = `${sc.emoji} ${sc.name}`;
      bt.classList.remove('show'); void bt.offsetWidth; bt.classList.add('show');
    }
  }
  function updateBanner() {
    const b = $('secretBanner');
    if (!visitor) { b.hidden = true; return; }
    b.hidden = false;
    const k = visitor.s.length;
    $('bannerText').textContent = t('banner', visitor.n || t('someone'), k, visitorFound.size);
  }
  $('bannerHint').onclick = () => {
    const j = visitor.s.findIndex((_, i) => !visitorFound.has(i));
    if (j < 0) return toast(t('bannerAll'));
    const s = visitor.s[j], sc = SCENES[s.l];
    toast(t('secretHint', `${sc.emoji} <b>${esc(sc.name)}</b>`, s.s < 1 ? 2 : s.s < 6 ? 1 : 0));
  };

  // ---------- pulsanti ----------
  function setAuto(on) { if (on && !auto) autoK = nearestPortal(); auto = on; $('btnAuto').textContent = on ? '⏸️' : '▶️'; $('btnAuto').setAttribute('aria-label', t(on ? 'stopAutoAria' : 'autoAria')); }
  $('btnAuto').onclick = () => setAuto(!auto);
  $('btnIn').onclick = () => { setAuto(false); anchor = null; pendingZoom += Math.log(2.5); };
  $('btnOut').onclick = () => { setAuto(false); anchor = null; pendingZoom -= Math.log(2.5); };
  $('btnSound').onclick = () => { const m = Sound.toggle(); $('btnSound').textContent = m ? '🔇' : '🔊'; toast(t(m ? 'soundOff' : 'soundOn')); };
  $('btnSound').textContent = Sound.muted ? '🔇' : '🔊';
  // tre livelli di spiegazione: bambini, curiosità, scienza
  $('place').onclick = () => { const o = $('place').classList.toggle('open'); $('levels').hidden = !o; };
  document.querySelectorAll('#levels button').forEach(b => b.onclick = () => { level = b.dataset.level; store.set('ziu-level', level); Sound.tap(); updateHUD(false); });
  $('btnCollection').onclick = () => {
    let h = `<h2>${t('collTitle')}</h2><p>${t('collCount', found.size, ALL.length)}</p><div class="coll">`;
    SCENES.forEach(sc => {
      h += `<div class="coll-row"><span class="coll-world">${sc.emoji} ${esc(sc.name)}</span><span>` +
        sc.items.map(it => found.has(it.id) ? `<span title="${esc(it.name)}">${it.e}</span>` : `<span class="sil" title="${esc(t('toFindShort'))}">${it.e}</span>`).join('') + `</span></div>`;
    });
    h += `</div>`;
    if (found.size) h += `<button class="ghost" id="resetFound">${t('reset')}</button>`;
    showModal(h);
    const rb = $('resetFound');
    if (rb) rb.onclick = () => { found.clear(); store.set('ziu-found', []); build(); updateHUD(false); closeModal(); toast(t('resetDone')); };
  };

  // modalità nascondi
  const EMOJIS = ['🦄', '💌', '🍕', '🐶', '👑', '🎁', '🍦', '🐸', '💎', '🦖', '🌈', '🍀', '❤️', '⭐', '🐼', '🎂'];
  const pickEl = $('emojiPick');
  EMOJIS.forEach(e => {
    const b = document.createElement('button'); b.textContent = e; b.className = e === chosenEmoji ? 'on' : '';
    b.onclick = () => { chosenEmoji = e; pickEl.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); };
    pickEl.appendChild(b);
  });
  function setHide(on) {
    hideMode = on; document.body.classList.toggle('hiding', on);
    $('hidePanel').hidden = !on; $('btnHide').classList.toggle('on', on);
    if (on) { setAuto(false); toast(t('hideOn')); }
  }
  $('btnHide').onclick = () => setHide(!hideMode);
  $('hideClose').onclick = () => setHide(false);
  function updateHideCount() {
    $('hideCount').textContent = mine.length ? t('hiddenCount', mine.length, mine.map(s => s.e).join(' ')) : t('noneHidden');
    $('shareOut').hidden = true;
  }
  $('hideUndo').onclick = () => { mine.pop(); build(); updateHideCount(); };
  $('hideShare').onclick = async () => {
    if (!mine.length) return toast(t('hideFirst'));
    const url = location.origin + location.pathname + '#s=' + b64e({ n: $('hideName').value.trim().slice(0, 40), s: mine });
    $('shareUrl').value = url; $('shareOut').hidden = false;
    if (navigator.share) { try { await navigator.share({ title: t('title'), text: t('shareText'), url }); return; } catch { /* annullato */ } }
    copy(url);
  };
  $('copyBtn').onclick = () => copy($('shareUrl').value);
  function copy(text) {
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject())
      .then(() => toast(t('copied')))
      .catch(() => { $('shareUrl').select(); toast(t('copyBelow')); });
  }

  // ---------- modale, toast, coriandoli ----------
  function showModal(content) {
    const body = $('modalBody'); body.innerHTML = '';
    if (typeof content === 'string') body.innerHTML = content; else body.appendChild(content);
    $('modal').hidden = false;
  }
  function closeModal() { $('modal').hidden = true; }
  $('modalClose').onclick = closeModal;
  $('modal').onclick = e => { if (e.target === $('modal')) closeModal(); };
  let toastT;
  function toast(html) {
    const t = $('toast'); t.innerHTML = html; t.classList.add('show');
    clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 3600);
  }
  function confetti(x, y, n = 26) {
    const cols = ['#ffd93d', '#ff6b9d', '#4cc9f0', '#6bcb77', '#c77dff', '#ff8c42'];
    for (let i = 0; i < n; i++) {
      const c = document.createElement('span'); c.className = 'confetto';
      const a = Math.random() * Math.PI * 2, d = 60 + Math.random() * 120;
      c.style.cssText = `left:${x}px;top:${y}px;background:${cols[i % cols.length]};--dx:${Math.cos(a) * d}px;--dy:${Math.sin(a) * d - 40}px;--r:${Math.random() * 720}deg`;
      document.body.appendChild(c); setTimeout(() => c.remove(), 1300);
    }
  }

  // ---------- avvio ----------
  function loadVisitor() {
    visitor = readHash(); visitorFound.clear();
    introTexts(); updateBanner(); build();
  }
  function introTexts() {
    if (!visitor) return;
    $('introTitle').textContent = t('huntTitle');
    $('introText').textContent = t('huntText', visitor.n || t('someone'), visitor.s.length);
  }
  addEventListener('hashchange', loadVisitor);

  // ---------- lingua ----------
  function applyLang() {
    I18N.applyDom(); langLabel(); introTexts(); labelLadder(); updateBanner(); updateHideCount();
    setAuto(auto); lastShown = -1; updateHUD(false);
    if (challenge) updateChallenge();
  }
  const langLabel = () => { const m = I18N.META[I18N.lang]; ['btnLang', 'introLang'].forEach(id => $(id).textContent = `${m.flag} ${I18N.lang.toUpperCase()}`); };
  function pickLang() {
    const box = document.createElement('div');
    box.innerHTML = `<h2>${t('langTitle')}</h2><div class="lang-grid"></div>`;
    I18N.LANGS.forEach(code => {
      const b = document.createElement('button'), m = I18N.META[code];
      b.className = 'ghost' + (code === I18N.lang ? ' on' : ''); b.textContent = `${m.flag} ${m.name}`; b.lang = code;
      b.onclick = () => { I18N.setLang(code); applyLang(); closeModal(); Sound.tap(); toast(t('langChanged')); };
      box.querySelector('.lang-grid').appendChild(b);
    });
    showModal(box);
  }
  $('btnLang').onclick = pickLang;
  $('introLang').onclick = pickLang;
  $('startAuto').onclick = () => { $('intro').hidden = true; setAuto(true); };
  $('startFree').onclick = () => { $('intro').hidden = true; toast(t('freeToast')); };

  $('totalCount').textContent = ALL.length;
  SCENES.forEach((_, i) => preload(url(i, '-s')));
  resize(); loadVisitor(); applyLang(); updateHUD(true);
  requestAnimationFrame(frame);

  // piccola API per test/debug
  window.ziu = {
    get state() { return { idx, cx, cy, z, depth }; },
    go(i, x = 500, y = 500, zz = 1) { idx = mod(i); trail = []; cx = x; cy = y; z = zz; build(); normalize(); updateHUD(true); },
  };
})();
