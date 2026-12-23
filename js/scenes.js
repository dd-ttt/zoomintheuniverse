/* Zoom nell'Universo — i 24 mondi (solo dati: i disegni sono immagini 3D in img/, create da tools/render/wN.py).
 * Ogni mondo è un quadrato 1000×1000 con la y verso il basso. Un "portale" è il punto in cui si trova il mondo
 * successivo, disegnato r volte più piccolo (di solito 10). L'ultimo (Quark) contiene di nuovo l'Universo: zoom infinito.
 *   portals: { x, y, to, r?, solid? } — solid = il mondo figlio si vede sempre; altrimenti compare in dissolvenza avvicinandosi
 *   items:   [emoji, x, y, grandezza, nome]
 * Mondi 0–11 = catena principale; i bivi stanno in fondo, così i link dei segreti già condivisi restano validi. */
const SCENES = [
  { // 0
    name: 'Universo', emoji: '🌌', scale: '~10²⁶ m', bg: '#070316',
    fact: 'L\'universo osservabile contiene circa 2.000 miliardi di galassie. Ognuna ha miliardi di stelle!',
    items: [['🛸', 230, 690, 10, 'Disco volante'], ['🐋', 760, 270, 9, 'Balena spaziale'], ['🧑‍🚀', 340, 300, 6, 'Astronauta perso']],
    portals: [{ x: 620, y: 420, to: 1, solid: true }],
  },
  { // 1
    name: 'Galassia', emoji: '🌀', scale: '~10²¹ m', bg: '#06041a',
    fact: 'La Via Lattea ha tra 100 e 400 miliardi di stelle. La luce impiega 100.000 anni per attraversarla!',
    items: [['🚀', 300, 360, 8, 'Razzo'], ['☄️', 740, 780, 10, 'Cometa'], ['🐙', 190, 560, 7, 'Polpo alieno']],
    portals: [{ x: 680, y: 600, to: 2 }, { x: 500, y: 500, to: 18 }],
  },
  { // 2
    name: 'Sistema solare', emoji: '☀️', scale: '~10¹³ m', bg: '#03030c',
    fact: 'Il Sole contiene il 99,8% di tutta la massa del Sistema solare. Ci starebbero dentro 1 milione di Terre!',
    items: [['🛰️', 420, 720, 8, 'Satellite'], ['👽', 236, 806, 6, 'Alieno tra gli asteroidi'], ['🍕', 790, 220, 7, 'Pizza spaziale']],
    portals: [{ x: 706.9, y: 574.9, to: 3, solid: true }, { x: 668.3, y: 701.4, to: 17, solid: true }],
  },
  { // 3
    name: 'Terra', emoji: '🌍', scale: '~10⁷ m', bg: '#02020a',
    fact: 'La Terra gira su sé stessa a circa 1.670 km/h all\'equatore… e noi non ce ne accorgiamo!',
    items: [['🐳', 300, 470, 14, 'Balena nell\'oceano'], ['🐧', 500, 726, 10, 'Pinguino al Polo Sud'], ['🏝️', 700, 560, 11, 'Isola tropicale']],
    portals: [{ x: 565, y: 440, to: 4 }, { x: 430, y: 450, to: 12 }, { x: 742, y: 262, to: 16, solid: true }, { x: 610, y: 565, to: 19 }, { x: 500, y: 300, to: 21 }],
  },
  { // 4
    name: 'Città', emoji: '🏘️', scale: '~10³ m', bg: '#6dbb5c',
    fact: 'Più della metà delle persone nel mondo vive in una città. Nel 2050 saranno quasi 7 su 10!',
    items: [['🐈', 337, 200, 13, 'Gatto sul tetto'], ['🚒', 640, 770, 15, 'Camion dei pompieri'], ['🎈', 700, 400, 11, 'Palloncino volante']],
    portals: [{ x: 250, y: 520, to: 5 }, { x: 600, y: 395, to: 14, solid: true }],
  },
  { // 5
    name: 'Giardino', emoji: '🌻', scale: '~10¹ m', bg: '#5fae4f',
    fact: 'In un solo cucchiaino di terra vivono più microbi di quante persone ci sono sulla Terra!',
    items: [['🐌', 240, 720, 12, 'Lumaca'], ['🐸', 300, 326, 13, 'Rana sulla ninfea'], ['🍄', 760, 290, 11, 'Fungo']],
    portals: [{ x: 660, y: 620, to: 6, solid: true }, { x: 480, y: 470, to: 20 }, { x: 430, y: 800, to: 23 }],
  },
  { // 6
    name: 'Coccinella', emoji: '🐞', scale: '~10⁻² m', bg: '#3f8f35',
    fact: 'Una coccinella può mangiare fino a 5.000 afidi nella sua vita. È la migliore amica dei giardinieri!',
    items: [['🐜', 800, 520, 14, 'Formica'], ['🐛', 170, 600, 14, 'Bruco'], ['💎', 330, 780, 7, 'Diamante minuscolo']],
    portals: [{ x: 640, y: 690, to: 7 }],
  },
  { // 7
    name: 'Cellula', emoji: '🟢', scale: '~10⁻⁵ m', bg: '#3a8a32',
    fact: 'Il tuo corpo è fatto di circa 37.000 miliardi di cellule. Le foglie usano i cloroplasti (quelli verdi!) per mangiare la luce.',
    items: [['🦠', 300, 330, 14, 'Virus intruso'], ['🔑', 690, 690, 10, 'Chiave segreta'], ['🧩', 400, 600, 12, 'Pezzo di puzzle']],
    portals: [{ x: 560, y: 450, to: 8 }],
  },
  { // 8
    name: 'DNA', emoji: '🧬', scale: '~10⁻⁸ m', bg: '#5a2f8f',
    fact: 'Se srotolassi il DNA di una sola cellula sarebbe lungo circa 2 metri! È il "libro di istruzioni" di ogni essere vivente.',
    items: [['🧶', 230, 250, 12, 'Gomitolo (non è DNA!)'], ['🐍', 760, 760, 12, 'Serpente'], ['🎵', 770, 260, 10, 'Nota musicale']],
    portals: [{ x: 330, y: 500, to: 9 }],
  },
  { // 9
    name: 'Atomo', emoji: '⚛️', scale: '~10⁻¹⁰ m', bg: '#14183f',
    fact: 'Un atomo è quasi tutto vuoto: se il nucleo fosse una formica, l\'atomo sarebbe grande come uno stadio!',
    items: [['⚡', 230, 250, 12, 'Fulmine'], ['📦', 760, 760, 12, 'Scatola di Schrödinger'], ['🐱', 240, 740, 10, 'Gatto di Schrödinger (vivo!)']],
    portals: [{ x: 500, y: 500, to: 10 }],
  },
  { // 10
    name: 'Nucleo', emoji: '🔴', scale: '~10⁻¹⁴ m', bg: '#14183f',
    fact: 'Protoni (rossi) e neutroni (blu) stanno incollati grazie alla forza più potente che esista: la forza nucleare forte.',
    items: [['🍩', 230, 250, 12, 'Ciambella'], ['🎯', 760, 760, 12, 'Bersaglio'], ['🍒', 770, 260, 10, 'Ciliegie']],
    portals: [{ x: 560, y: 470, to: 11 }],
  },
  { // 11
    name: 'Quark', emoji: '✨', scale: '~10⁻¹⁸ m', bg: '#c8372f',
    fact: 'Nessuno ha mai visto un quark da solo: stanno sempre in gruppi di tre, legati dai gluoni. E dentro? Forse… un altro universo! 🤯',
    items: [['🎲', 740, 760, 12, 'Dado ("Dio non gioca a dadi!")'], ['🦄', 240, 230, 12, 'Unicorno quantistico'], ['🌀', 770, 240, 10, 'Vortice']],
    portals: [{ x: 507, y: 470, to: 0 }],
  },
  { // 12
    name: 'Oceano', emoji: '🌊', scale: '~10² m', bg: '#2f80d0',
    fact: 'L\'oceano copre il 71% della Terra, e più dell\'80% dei suoi fondali non è mai stato esplorato da nessuno!',
    items: [['🦀', 330, 790, 12, 'Granchio'], ['⚓', 720, 775, 12, 'Àncora perduta'], ['🧜‍♀️', 250, 420, 10, 'Sirena']],
    portals: [{ x: 600, y: 380, to: 13 }],
  },
  { // 13
    name: 'Plancton', emoji: '🦠', scale: '~10⁻⁴ m', bg: '#2b8a8a',
    fact: 'Il plancton è minuscolo, ma produce circa metà dell\'ossigeno che respiriamo! Le diatomee hanno un guscio di vetro.',
    items: [['🦐', 760, 300, 11, 'Krill'], ['🔬', 240, 740, 10, 'Microscopio'], ['🥚', 750, 760, 9, 'Uovo di pesce']],
    portals: [{ x: 480, y: 520, to: 7 }],
  },
  { // 14
    name: 'Corpo umano', emoji: '🧍', scale: '~10⁰ m', bg: '#5aa64c',
    fact: 'Il tuo cuore batte circa 100.000 volte al giorno e spinge il sangue in 100.000 km di vasi: due volte e mezza il giro della Terra!',
    items: [['🦋', 240, 400, 11, 'Farfalla sulla mano'], ['🍦', 770, 690, 12, 'Gelato caduto'], ['🐜', 600, 760, 8, 'Formica sul ginocchio']],
    portals: [{ x: 530, y: 425, to: 15 }, { x: 528, y: 245.5, to: 22, r: 48 }],
  },
  { // 15
    name: 'Sangue', emoji: '🩸', scale: '~10⁻⁵ m', bg: '#8b1e2b',
    fact: 'In una sola goccia di sangue ci sono circa 5 milioni di globuli rossi! I globuli bianchi sono i soldati che ti difendono dai microbi.',
    items: [['🚑', 240, 300, 10, 'Ambulanza minuscola'], ['🛡️', 760, 720, 11, 'Scudo degli anticorpi'], ['🧦', 270, 720, 9, 'Calzino perduto (ma come?!)']],
    portals: [{ x: 520, y: 500, to: 8 }],
  },
  { // 16
    name: 'Luna', emoji: '🌕', scale: '~10⁶ m', bg: '#02020a',
    fact: 'Sulla Luna non c\'è vento: le impronte degli astronauti resteranno lì per milioni di anni!',
    items: [['🚩', 380, 330, 10, 'Bandiera'], ['👣', 620, 640, 9, 'Impronta'], ['🧀', 350, 620, 9, 'Formaggio lunare']],
    portals: [{ x: 560, y: 440, to: 9 }],
  },
  { // 17
    name: 'Marte', emoji: '🪐', scale: '~10⁷ m', bg: '#02020a',
    fact: 'Su Marte c\'è il vulcano più alto del Sistema solare: il Monte Olimpo, alto quasi tre volte l\'Everest!',
    items: [['🤖', 600, 380, 10, 'Rover'], ['🥔', 560, 660, 8, 'Patata marziana'], ['🛸', 330, 400, 9, 'UFO parcheggiato']],
    portals: [{ x: 450, y: 520, to: 9 }],
  },
  { // 18
    name: 'Buco nero', emoji: '⚫', scale: '~10¹⁰ m', bg: '#06041a',
    fact: 'Al centro della nostra galassia c\'è un buco nero che pesa come 4 milioni di Soli. Nemmeno la luce riesce a scappare!',
    items: [['🧦', 250, 330, 10, 'Calzino risucchiato'], ['⏰', 730, 660, 10, 'Orologio rallentato'], ['🍝', 700, 300, 10, 'Spaghetti (spaghettificazione!)']],
    portals: [{ x: 500, y: 500, to: 0 }],
  },
  { // 19
    name: 'Vulcano', emoji: '🌋', scale: '~10³ m', bg: '#3b2a22',
    fact: 'La lava può superare i 1.200 °C: è roccia fusa che arriva da decine di chilometri sotto i nostri piedi!',
    items: [['🦖', 280, 620, 11, 'Dinosauro curioso'], ['🌡️', 700, 330, 10, 'Termometro fuso'], ['🍳', 680, 680, 10, 'Uovo fritto sulla roccia']],
    portals: [{ x: 500, y: 500, to: 9 }],
  },
  { // 20
    name: 'Alveare', emoji: '🐝', scale: '~10⁻² m', bg: '#e0a021',
    fact: 'Per fare un solo cucchiaino di miele, un\'ape deve visitare circa 5.000 fiori. Le celle sono esagoni perfetti!',
    items: [['👑', 300, 300, 10, 'Corona dell\'ape regina'], ['🍯', 720, 640, 11, 'Vasetto di miele'], ['🧸', 290, 650, 10, 'Orsetto goloso']],
    portals: [{ x: 500, y: 500, to: 8 }],
  },
  { // 21
    name: 'Fiocco di neve', emoji: '❄️', scale: '~10⁻³ m', bg: '#8ec5ee',
    fact: 'Ogni fiocco di neve ha sei punte, ma non ne esistono due identici. Sono cristalli di ghiaccio cresciuti attorno a un granello di polvere!',
    items: [['⛄', 260, 280, 11, 'Pupazzo di neve'], ['🧤', 740, 300, 10, 'Guanto perso'], ['🐻‍❄️', 720, 720, 11, 'Orso polare']],
    portals: [{ x: 500, y: 500, to: 9 }],
  },
  { // 22
    name: 'Occhio', emoji: '👁️', scale: '~10⁻² m', bg: '#f1c27d',
    fact: 'Il tuo occhio distingue circa 10 milioni di colori, e l\'iride è unica come un\'impronta digitale!',
    items: [['👓', 250, 300, 11, 'Occhiali'], ['💧', 700, 660, 10, 'Lacrima'], ['🪞', 740, 330, 10, 'Specchietto']],
    portals: [{ x: 500, y: 500, to: 15 }],
  },
  { // 23
    name: 'Formicaio', emoji: '🐜', scale: '~10⁻¹ m', bg: '#7a5230',
    fact: 'Le formiche possono sollevare fino a 50 volte il loro peso. In un formicaio ne vivono anche milioni, tutte figlie della stessa regina!',
    items: [['👑', 260, 300, 10, 'Corona della regina'], ['🍬', 700, 600, 10, 'Caramella rubata'], ['🍃', 690, 380, 10, 'Pezzetto di foglia']],
    portals: [{ x: 520, y: 480, to: 7 }],
  },
];
SCENES.forEach(sc => { sc.items = sc.items.map(([e, x, y, s, name]) => ({ e, x, y, s, name })); });
