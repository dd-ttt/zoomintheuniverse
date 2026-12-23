# 🌌 Zoom nell'Universo

Un sito con **zoom infinito** e 24 mondi in **3D fotorealistico**, per bambini e adulti.
Parti dall'Universo e zoomi sempre più dentro:

🌌 Universo → 🌀 Galassia → ☀️ Sistema solare → 🌍 Terra → 🏘️ Città → 🌻 Giardino → 🐞 Coccinella → 🟢 Cellula → 🧬 DNA → ⚛️ Atomo → 🔴 Nucleo → ✨ Quark → … e dentro il quark c'è **di nuovo l'Universo**. Lo zoom non finisce mai.

Ci sono anche dei **bivi** 🔀:
- dalla 🌍 Terra puoi tuffarti nel 🌊 **Oceano** → 🦠 **Plancton** → e arrivi alla 🟢 Cellula;
- dalla 🏘️ Città puoi zoomare su una persona sdraiata nel parco: 🧍 **Corpo umano** → 🩸 **Sangue** → e arrivi al 🧬 DNA.

Altri mondi nascosti, da scoprire zoomando (oppure dalla barra a sinistra): 🌕 Luna, 🌋 Vulcano e ❄️ Fiocco di neve sulla Terra, 🪐 Marte nel Sistema solare, ⚫ Buco nero al centro della Galassia, 🐝 Alveare e 🐜 Formicaio nel Giardino, 👁️ Occhio sul Corpo umano.

Zoomando indietro torni sempre sulla strada da cui sei arrivato. Il viaggio automatico ▶️ ai bivi sceglie una strada a caso.

## Cosa si può fare
- **Zoomare all'infinito**: rotellina del mouse, pizzico con due dita, pulsanti ➕/➖ o il viaggio automatico ▶️.
- **Trovare gli oggetti nascosti**: 3 in ogni mondo (72 in tutto), alcuni minuscoli. In basso ci sono le sagome: toccale per un indizio. I progressi restano salvati nel browser.
- **Imparare a tre livelli**: tocca il nome del mondo in alto e scegli 🧒 **Bambini** (una frase semplicissima), 💡 **Curiosità** oppure 🧮 **Scienza** (numeri, unità di misura e formule). I testi sono in `js/levels.js`.
- **Mondi fotorealistici**: ogni mondo è un rendering 3D con luce, ombre e materiali veri, più dei primi piani ad alta definizione attorno a ogni passaggio, così resta nitido anche zoomando. Stelle, bollicine, neve e scintille ti passano accanto mentre zoomi.
- **Sfida a tempo** ⏱️: 5 oggetti a caso in 3 minuti, con record salvato. Ogni sfida è diversa.
- **Scala laterale**: mostra in quale mondo sei e a che punto dello zoom; toccando un'icona ci salti direttamente.
- **Suoni** 🔊 sintetizzati al volo (nessun file audio), con pulsante per spegnerli.
- **Italiano e inglese** 🇮🇹 🇬🇧: la lingua si sceglie da sola in base al browser e si cambia col pulsante in alto. Si può forzare con `?lang=it` o `?lang=en` nell'indirizzo.
- **Nascondere segreti** 🙈 (come i video su TikTok): scegli un'emoji e un messaggio, zooma dove vuoi e tocca per nasconderlo. Più zoomi, più sarà piccolo. Poi crea il link e mandalo agli amici: chi lo apre deve trovarlo!
  Il segreto è tutto dentro il link: nessun server, nessun account.

## Come avviarlo
È un sito statico, senza build. Apri `index.html` nel browser, oppure:

```bash
python3 -m http.server 8000
```

e vai su http://localhost:8000.

Per pubblicarlo gratis: GitHub → Settings → Pages → "Deploy from a branch" → `main` / root.

## Struttura
- `index.html` — pagina e interfaccia
- `style.css` — stile
- `js/scenes.js` — i 24 mondi: nomi, curiosità, oggetti nascosti e "portali" verso i mondi successivi (10× più piccoli)
- `img/` — le immagini dei mondi: `N.webp` (intero), `N-s.webp` (miniatura), `N-dK.webp` (primo piano del portale K)
- `js/photos.js` — dove si trovano i primi piani
- `tools/render/` — gli script che creano le immagini (Blender Cycles e numpy)
- `js/levels.js` — spiegazioni per bambini e scientifiche
- `js/i18n.js` — traduzioni italiano/inglese (interfaccia, nomi dei mondi, curiosità, oggetti)
- `js/app.js` — motore dello zoom infinito, oggetti nascosti, segreti condivisibili

### Rifare le immagini
Servono Python 3.13 e i pacchetti `bpy` (Blender), `numpy`, `scipy`, `pillow`:

```bash
pip install bpy==5.2.6 numpy scipy pillow
```

```bash
python tools/render/w3.py preview   # prova veloce
```

```bash
python tools/render/w3.py final     # crea img/3*.webp
```

Le texture della Terra vanno messe in `tools/render/tex/`: arrivano dal pacchetto npm `three-globe` (cartelle `example/img` e `example/clouds`). Per la massima nitidezza, mettere in `tools/render/tex/terra/` le tre mappe grandi elencate all'inizio di `tools/render/w3.py`; se mancano, si usano quelle piccole.

**Crediti**: superficie e rilievo della Terra da immagini NASA (Visible Earth / Blue Marble), nuvole dalla mappa `fair_clouds` del progetto `webgl-earth` di turban (versione 8k; dal nome sembra la mappa di Tom Patterson, shadedrelief.com); luci ambientali CC0 di Poly Haven, incluse in Blender; anatomia di base e pelle della persona da asset CC0 di MakeHuman. Tutto il resto è generato dagli script di questo progetto.

Per aggiungere un mondo: aggiungi una scena **in fondo** a `js/scenes.js` (così i link dei segreti già condivisi restano validi) con `portals` e `items`, crea la sua immagine con `tools/render/wN.py`, aggiungi i primi piani in `js/photos.js`, aggiungi un portale verso di lei in un mondo esistente, poi la sua traduzione inglese in `SCENES_EN` dentro `js/i18n.js`.

---

## 🇬🇧 English

**Zoom into the Universe** is an endless-zoom website with 24 photorealistic 3D worlds, for kids and grown-ups.
Universe → Galaxy → Solar System → Earth → City → Garden → Ladybug → Cell → DNA → Atom → Nucleus → Quark → … and inside the quark, the Universe again. With forks: from Earth dive into the Ocean → Plankton → Cell, or from the City zoom onto a person lying in the park → Human body → Blood → DNA.

Find the 72 hidden objects, read a fun fact for every world, try the timed challenge, and hide your own secrets: pick an emoji and a message, zoom anywhere, tap to hide it, then send the link to a friend.

The language follows your browser; switch it with the button at the top, or add `?lang=en` / `?lang=it` to the address. Open `index.html` to run it — no build step.
