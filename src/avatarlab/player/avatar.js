/* avatar.js: brings one avatar to life on a <canvas>. No dependencies.

   const a = await Avatar.load(canvas, 'rig/soft-flat.json');   // blinks by itself
   a.say('voice.mp3');            // plays the sound and moves the mouth to it
   a.speak('Hello there!');       // moves the mouth to text, silently
   a.setMouth('A');               // drive it yourself: rest M S E A O U
   a.point('right');              // left, upleft, up, upright, right
   a.rest();                      // lower the arm
   a.blink();                                                                     */
(function (root) {
'use strict';
const RATE = 16000, WIN = 512, HOP = 160, SHAPES = 'MSEAOU';
/* the same numbers as lipsync.py */
const VOWELS = {
  A: [0.09, 0.21, -0.57, -0.61, -0.09, 0.1, 0.18, 0.28, 0.21, -0.3, -0.25, -0.24, -0.1, 0.89],
  E: [0.23, -0.05, -0.09, 0.04, 0.2, 0.04, -0.1, -0.67, 0.14, 0.17, 0.47, 0.53, -0.22, -0.12],
  O: [-0.1, -0.24, 0.14, 0.35, 0.2, 0.02, 0.02, 0.19, -0.19, 0.03, -0.17, 0.0, 0.0, -0.57],
  U: [-0.22, 0.07, 0.52, 0.22, -0.31, -0.16, -0.1, 0.19, -0.15, 0.11, -0.04, -0.3, 0.32, -0.19]
};
const LETTERS = {};
for (const [k, v] of [['mbp', 'M'], ['szxcjtdnlrkghvfß', 'S'], ['eiy', 'E'], ['a', 'A'], ['oq', 'O'], ['uw', 'U']]) for (const c of k) LETTERS[c] = v;
const HANGUL = 'AEAEOEOEOAEOOUOEOUUEE';

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const h = len >> 1;
    for (let k = 0; k < h; k++) {
      const a = -2 * Math.PI * k / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let i = k; i < n; i += len) {
        const j = i + h, xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
        re[j] = re[i] - xr; im[j] = im[i] - xi; re[i] += xr; im[i] += xi;
      }
    }
  }
}

/* Mouth shapes from sound: [[seconds, shape], ...]. x = mono samples at 16 kHz. */
function cues(x) {
  let peak = 0;
  for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
  if (x.length < WIN || peak < 1e-3) return [[0, 'rest']];
  const nf = WIN / 2 + 1, hz = i => i * RATE / WIN, edges = [], bank = [], n = Math.floor(x.length / HOP) + 1;
  for (let i = 0; i < 15; i++) edges.push(180 * Math.pow(5200 / 180, i / 14));
  for (let b = 0; b < 13; b++) {
    const [p, q, r] = edges.slice(b, b + 3), w = [];
    let s = 0;
    for (let i = 0; i < nf; i++) { const v = Math.max(0, Math.min((hz(i) - p) / (q - p), (r - hz(i)) / (r - q))); w.push(v); s += v; }
    bank.push(w.map(v => v / s));
  }
  const nb = bank.length, rows = [], hann = Float64Array.from({ length: WIN }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (WIN - 1)));
  for (let k = 0; k < n; k++) {
    const re = new Float64Array(WIN), im = new Float64Array(WIN);
    for (let i = 0; i < WIN; i++) re[i] = (x[k * HOP + i] || 0) * hann[i];
    fft(re, im);
    let tot = 1e-9, hiss = 0;
    const P = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      P[i] = re[i] * re[i] + im[i] * im[i];
      if (hz(i) > 90) tot += P[i];
      if (hz(i) > 3400) hiss += P[i];
    }
    const B = bank.map(w => { let s = 1e-9; for (let i = 0; i < nf; i++) s += w[i] * P[i]; return Math.log(s); });
    const m = B.reduce((a, b) => a + b) / nb;
    rows.push([10 * Math.log10(tot), hiss / tot, ...B.map(v => v - m)]);
  }
  const q = rows.map((r, i) => r.map((v, j) => (rows[Math.max(i - 1, 0)][j] + v + rows[Math.min(i + 1, n - 1)][j]) / 3));
  const db = q.map(r => r[0]).sort((a, b) => a - b), at = .95 * (n - 1), lo = Math.floor(at);
  const top = db[lo] + (db[Math.min(lo + 1, n - 1)] - db[lo]) * (at - lo);
  const v = q.map(r => {
    let best = -1e9, s = 'E';
    for (const k in VOWELS) {
      const w = VOWELS[k];
      let t = w[nb];
      for (let j = 0; j < nb; j++) t += w[j] * r[j + 2];
      if (t > best) { best = t; s = k; }
    }
    if (s === 'A' && r[0] < top - 13) s = 'E';
    if (r[1] > .42) s = 'S';
    if (r[0] < top - 21 && (r[1] < .42 || r[0] < top - 32)) s = 'M';
    return s;
  });
  const out = [], step = 7, end = x.length / RATE;
  for (let i = 0; i < n; i += step) {
    const w = v.slice(i, i + step), cnt = [...SHAPES].map(c => w.filter(z => z === c).length);
    const s = cnt[0] * 2 >= w.length ? 'M' : SHAPES[cnt.indexOf(Math.max(...cnt))];
    if (!out.length || out[out.length - 1][1] !== s) out.push([i * HOP / RATE, s]);
  }
  const res = out.map(([t, s], j) => [t, s === 'M' && ((j + 1 < out.length ? out[j + 1][0] : end + 1) - t > .38 || t === 0) ? 'rest' : s]);
  if (res[res.length - 1][1] !== 'rest') res.push([end, 'rest']);
  return res;
}

/* A plausible mouth for written text. */
function textCues(text, rate = .078) {
  const out = [];
  let t = 0;
  const put = (s, d) => { if (!out.length || out[out.length - 1][1] !== s) out.push([t, s]); t += d; };
  for (const ch of text.toLowerCase()) {
    const o = ch.codePointAt(0);
    if (o >= 0xAC00 && o <= 0xD7A3) {
      const i = o - 0xAC00;
      if ([6, 7, 8, 17].includes(Math.floor(i / 588))) put('M', rate * .6);
      put(HANGUL[Math.floor(i / 28) % 21], rate * 1.7);
      if ([16, 17, 18].includes(i % 28)) put('M', rate * .7);
      continue;
    }
    const b = ch.normalize('NFD')[0];
    if (LETTERS[b]) put(LETTERS[b], rate);
    else if ('.!?\n。！？'.includes(ch)) put('rest', rate * 5);
    else if (',;:–—、，'.includes(ch)) put('M', rate * 3);
    else if (/\s/.test(ch)) t += rate * .4;
    else if (/\p{L}/u.test(ch)) put('AEOEAU'[o % 6], rate * 1.6);
    else if (/\d/.test(ch)) { put('E', rate * 1.5); put('A', rate * 1.5); }
  }
  out.push([t, 'rest']);
  return out;
}

let ac = null;
const audio = () => ac || (ac = new (root.AudioContext || root.webkitAudioContext)());
async function decode(src) {                               // URL, File/Blob or ArrayBuffer -> AudioBuffer
  const raw = src instanceof ArrayBuffer ? src.slice(0) : src instanceof Blob ? await src.arrayBuffer() : await (await fetch(src)).arrayBuffer();
  return audio().decodeAudioData(raw);
}
async function mono(buf) {                                 // -> 16 kHz mono samples
  const off = new (root.OfflineAudioContext || root.webkitOfflineAudioContext)(1, Math.max(Math.ceil(buf.duration * RATE), 1), RATE);
  const s = off.createBufferSource();
  s.buffer = buf; s.connect(off.destination); s.start();
  return (await off.startRendering()).getChannelData(0);
}
const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error('cannot load ' + src)); i.src = src; });
const ease = t => { t = Math.min(Math.max(t, 0), 1); return 1 + 2.2 * Math.pow(t - 1, 3) + 1.2 * Math.pow(t - 1, 2); };

class Avatar {
  static async load(canvas, src, opt) {
    let meta = src, dir = (opt && opt.base) || '';
    if (typeof src === 'string') {
      meta = await (await fetch(src)).json();
      if (!dir) dir = src.replace(/[^/]*$/, '');
    }
    const [base, parts] = await Promise.all([image(dir + meta.base), image(dir + meta.parts)]);
    return new Avatar(canvas, meta, base, parts, opt);
  }

  constructor(canvas, meta, base, parts, opt = {}) {
    Object.assign(this, { canvas, meta, base, parts, mouth: 'rest', prev: 'rest', mouthAt: -1e9, blinkAt: -1e9, way: null, arm: 0, armAt: 0, up: false, track: null, playing: null, frame: 0, dead: false });
    this.auto = opt.blink !== false;
    this.still = !!opt.still;                              // reduced motion: poses change, nothing slides
    this.nextBlink = performance.now() + 900 + Math.random() * 2500;
    this.g = canvas.getContext('2d');
    canvas.width = canvas.height = opt.size || meta.size;
    this.draw(performance.now());
    this.wake();
  }

  /* ---- the three motions ---- */
  blink() { this.blinkAt = performance.now(); this.wake(); }
  setMouth(s) { if (s !== this.mouth) { this.prev = this.mouth; this.mouth = s; this.mouthAt = performance.now(); this.wake(); } }
  point(way) {
    if (!this.meta.arm.ways[way]) return;
    if (way !== this.way) { this.way = way; this.arm = 0; }
    this.up = true; this.armAt = performance.now(); this.last = 0; this.wake();
  }
  rest() { this.up = false; this.last = 0; this.wake(); }

  /* ---- talking ---- */
  play(track, clock) { this.track = track; this.clock = clock; this.wake(); }
  speak(text) {
    this.hush();
    const t0 = performance.now(), c = textCues(text);
    this.play(c, () => (performance.now() - t0) / 1000);
    return new Promise(ok => { this.done = ok; });
  }
  async say(src) {                                         // call from a click: browsers only allow sound then
    const ctx = audio();
    if (ctx.state === 'suspended') ctx.resume();
    const buf = src.buf || await decode(src), track = src.cues || cues(await mono(buf));
    this.hush();
    const s = ctx.createBufferSource();
    s.buffer = buf; s.connect(ctx.destination);
    const t0 = ctx.currentTime + .06, lag = ctx.outputLatency || 0;
    s.start(t0);
    this.playing = s;
    this.play(track, () => ctx.currentTime - t0 - lag);
    return new Promise(ok => { this.done = ok; });
  }
  hush() {
    if (this.playing) { try { this.playing.stop(); } catch (e) { /* already over */ } this.playing = null; }
    this.track = null; this.setMouth('rest');
    if (this.done) { const d = this.done; this.done = null; d(); }
  }
  destroy() { this.hush(); this.dead = true; cancelAnimationFrame(this.frame); clearTimeout(this.timer); }

  /* ---- drawing: only while something moves ---- */
  wake() {
    if (this.dead) return;
    clearTimeout(this.timer);
    if (!this.frame) this.frame = requestAnimationFrame(t => { this.frame = 0; this.tick(performance.now()); });
  }
  tick(now) {
    if (this.dead) return;
    if (this.track) {
      const t = this.clock();
      let i = this.track.length - 1;
      while (i > 0 && this.track[i][0] > t) i--;
      this.setMouth(t < 0 ? 'rest' : this.track[i][1]);
      if (t > this.track[this.track.length - 1][0] + .05) { this.playing = null; this.hush(); }
    }
    if (this.auto && !this.still && now > this.nextBlink) {
      this.blinkAt = now;
      this.nextBlink = now + (Math.random() < .18 ? 330 : 2400 + Math.random() * 3200);
    }
    const dt = this.last ? Math.min(now - this.last, 60) : 16, goal = this.up ? 1 : 0;
    this.last = now;
    if (this.arm !== goal) this.arm = this.still ? goal : goal ? Math.min(1, this.arm + dt / 520) : Math.max(0, this.arm - dt / 330);
    this.draw(now);
    const busy = this.track || now - this.mouthAt < 90 || now - this.blinkAt < 170 || this.arm !== goal || (this.up && now - this.armAt < 1500);
    if (busy) this.wake();
    else { this.last = 0; if (this.auto && !this.still) this.timer = setTimeout(() => this.wake(), Math.max(this.nextBlink - now, 0) + 1); }
  }
  put(name, at, a) {
    const c = this.meta.cells[name];
    if (!c || a <= 0) return;
    this.g.globalAlpha = Math.min(a, 1);
    this.g.drawImage(this.parts, c[0], c[1], c[2], c[3], at[0], at[1], c[2], c[3]);
    this.g.globalAlpha = 1;
  }
  draw(now) {
    const { g, meta: m } = this, n = m.size, k = this.canvas.width / n, arm = this.way && this.arm > 0 ? m.arm.ways[this.way] : null;
    g.setTransform(k, 0, 0, k, 0, 0);
    g.imageSmoothingQuality = 'high';
    g.drawImage(this.base, 0, 0, n, n);
    if (arm && arm[5] && m.hide && m.hide[arm[5]]) this.put('hide' + arm[5], m.hide[arm[5]], this.arm * 5);
    if (m.mouth) {
      const mix = Math.min((now - this.mouthAt) / 55, 1);
      if (mix < 1 && this.prev !== 'rest') this.put(this.prev, m.mouth, 1);
      if (this.mouth !== 'rest' || mix < 1) this.put(this.mouth, m.mouth, mix);
    }
    const b = now - this.blinkAt;
    if (b < 150 && m.blink) this.put('blink', m.blink, b < 30 ? b / 30 : b > 120 ? (150 - b) / 30 : 1);
    if (arm) this.limb(arm, now);
  }
  limb([name, x, y, deg, flip], now) {
    const { g, meta: m } = this, n = m.size, c = m.cells[name], [ax, ay] = m.arm.at[name], e = ease(this.arm), D = Math.PI / 180, s = now - this.armAt;
    const poke = !this.still && this.up && s > 520 && s < 1420 ? Math.sin((s - 520) / 900 * 4 * Math.PI) : 0;
    let a = 1;
    if (m.arm.kind === 'pixel') { y += Math.round((1 - e) * 16) * n / 32; x += (flip ? -1 : 1) * Math.round(poke * .6) * n / 32; deg = 0; }
    else if (m.arm.kind === 'below') { const d = (1 - e) * n * .75 - poke * n * .012; x -= Math.cos(deg * D) * d * (flip ? -1 : 1); y -= Math.sin(deg * D) * d; }
    else { deg += (1 - e) * (78 - deg); a = Math.min(this.arm * 5, 1); x += Math.cos(deg * D) * poke * n * .008 * (flip ? -1 : 1); y += Math.sin(deg * D) * poke * n * .008; }
    g.save();
    if (m.clip) {
      const q = m.clip;
      g.beginPath();
      if (q[0] === 'circle') g.arc(q[1], q[2], q[3], 0, 7);
      else if (g.roundRect) g.roundRect(q[1], q[2], q[3] - q[1], q[4] - q[2], q[5]);
      else g.rect(q[1], q[2], q[3] - q[1], q[4] - q[2]);
      g.clip();
    }
    g.translate(x, y);
    if (flip) g.scale(-1, 1);
    g.rotate(deg * D);
    if (m.arm.kind === 'pixel') g.imageSmoothingEnabled = false;
    g.globalAlpha = a;
    g.drawImage(this.parts, c[0], c[1], c[2], c[3], -ax, -ay, c[2], c[3]);
    g.restore();
  }
}
Object.assign(Avatar, { cues, textCues, decode, mono, WAYS: ['left', 'upleft', 'up', 'upright', 'right'], MOUTHS: ['rest', ...SHAPES] });
root.Avatar = Avatar;
if (typeof module !== 'undefined') module.exports = Avatar;
})(typeof window !== 'undefined' ? window : globalThis);
