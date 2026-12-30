/*
 * Films the page that avatarlab wrote, with real mouse clicks, one video frame at a time: the page only ever sees
 * this clock, so a dozen moving avatars stay smooth on any machine. Writes raw.mp4 and timeline.jsonl for compose.py.
 *
 *   PRODUCT_DEMO=<checkout of product-demo> node demos/live-page/record.mjs [seconds]
 */
import { execFileSync, spawn } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const HERE = dirname(fileURLToPath(import.meta.url)), FPS = 30, BEAT_S = 0.06, GLIDE_S = 0.6;
const scenes = JSON.parse(readFileSync(join(HERE, "clicks.json"))), only = +process.argv[2] || Infinity;
const voice = join(HERE, "my-voice.wav");

/** The page's clock. Promises, pictures and sound decoding still take real time; `busy` counts the ones we wait for. */
function clock(epoch) {
  let now = 0, id = 1, frames = new Map(), timers = new Map(), busy = 0;
  const real = window.setTimeout.bind(window), sleep = (ms) => new Promise((r) => real(r, ms));
  performance.now = () => now;
  Date.now = () => epoch + Math.round(now);
  window.requestAnimationFrame = (f) => (frames.set(id, f), id++);
  window.cancelAnimationFrame = (n) => frames.delete(n);
  window.setTimeout = (f, ms = 0, ...a) => (timers.set(id, { at: now + (ms || 0), run: () => f(...a) }), id++);
  window.clearTimeout = (n) => timers.delete(n);
  const wait = (o, k) => { const f = o[k]; o[k] = function (...a) { busy++; const p = f.apply(this, a); p.then(() => busy--, () => busy--); return p; }; };
  wait(BaseAudioContext.prototype, "decodeAudioData");
  wait(OfflineAudioContext.prototype, "startRendering");
  wait(HTMLImageElement.prototype, "decode");
  Object.defineProperty(AudioContext.prototype, "currentTime", { get: () => now / 1000 });
  Object.defineProperty(AudioContext.prototype, "outputLatency", { get: () => 0 });
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (at = 0) {
    if (this.context instanceof OfflineAudioContext) return start.call(this, at);
    __film.sound = at; // the film gets its sound later, from the narration
    window.setTimeout(() => this.onended?.(), this.buffer.duration * 1000 + 60);
  };
  AudioBufferSourceNode.prototype.stop = () => {};
  const born = new WeakMap();
  window.__film = {
    async to(ms) {
      now = ms;
      for (let due; (due = [...timers].filter(([, t]) => t.at <= now).sort(([, a], [, b]) => a.at - b.at)[0]);) { timers.delete(due[0]); due[1].run(); await null; }
      const run = [...frames.values()];
      frames.clear();
      for (const f of run) f(now);
      do await sleep(busy ? 10 : 0); while (busy);
      for (const a of document.getAnimations()) {
        if (!born.has(a)) { born.set(a, now); a.pause(); }
        const t = now - born.get(a);
        if (t >= a.effect.getComputedTiming().endTime) a.finish(); else a.currentTime = t;
      }
    },
  };
}

// The page, a strip below it for the subtitles, and a progress bar. The bar also makes every frame different: compose.py
// drops frames that stand still, and the lips would then run ahead of the voice. The strip joins in the sync flash.
const TAKE_S = 2.2 + scenes.reduce((sum, s) => sum + s.seconds + 0.3, 0);
const FRAME = `[0]scale=1920:920:out_range=tv,pad=1920:1080:0:0:0x172022[page];color=0xcfe58a:s=1920x8:r=${FPS}[bar];`
  + `[page][bar]overlay=x='-1920+1920*t/${TAKE_S}':y=920:shortest=1:format=yuv444,drawbox=y=920:h=160:color=0xff00ff:t=fill:enable='lt(t,1.6)',format=yuv420p`;

const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required", "--allow-file-access-from-files"] });
const page = await browser.newPage({ viewport: { width: 1860, height: 891 }, deviceScaleFactor: 1920 / 1860, colorScheme: "light" });
page.on("pageerror", (e) => console.error("page:", e.message));
const EPOCH = 1.8e12;
await page.addInitScript(clock, EPOCH);
await page.goto(`file://${HERE}/me/index.html#storybook`, { waitUntil: "load" });
await page.waitForTimeout(1500);
await page.addScriptTag({ path: join(process.env.PRODUCT_DEMO, "assets/overlay.js") });

const cdp = await page.context().newCDPSession(page);
const ff = spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-",
  "-filter_complex", FRAME, "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", join(HERE, "raw.mp4")], { stdio: ["pipe", "inherit", "inherit"] });
let frame = 0;
const t = () => frame / FPS;
/** Runs what is given and films until `until` (seconds). */
async function film(until) {
  while (t() < until - 1e-6 && t() < only) {
    frame++;
    await page.evaluate((ms) => __film.to(ms), (frame * 1000) / FPS);
    const { data } = await cdp.send("Page.captureScreenshot", { format: "jpeg", quality: 93 });
    if (!ff.stdin.write(Buffer.from(data, "base64"))) await new Promise((r) => ff.stdin.once("drain", r));
  }
}
const demo = (code, arg) => page.evaluate(code, arg);

await demo(() => { __demo.device("desktop"); });
for (let i = 0; i < 30; i++) await demo((ms) => __film.to(ms), 0);
await film(0.5);
await demo(() => { __demo.sync().then((v) => { window.__sync = v; }); });
await film(1.6);
const sync = await demo(() => window.__sync);
for (const s of scenes) {
  if (t() >= only) break;
  await demo((id) => { __demo.start(id); }, s.id);
  await film(t() + 0.1);
  const zero = t() - 0.1 + BEAT_S;
  for (const step of s.steps) {
    const at = zero + step.at;
    if (at > t()) await film(at - 1 / FPS);
    await demo(([id, q]) => { __demo.beat(id, q); }, [s.id, step.find]);
    await film(t() + BEAT_S + GLIDE_S + 0.1);
    if (step.type === "point") continue;
    const box = await page.locator(step.find).first().boundingBox(), xy = [box.x + box.width / 2, box.y + box.height / 2];
    if (!(await page.evaluate(([q, x, y]) => document.elementFromPoint(x, y)?.closest(q), [step.find, ...xy]))) throw new Error(`${step.find} is not in view, so nobody would see it clicked`);
    if (step.type === "upload") { // the file dialog of the system can't be filmed: a tap, and the name of the file
      await demo((q) => { __demo.tap(q); }, step.find);
      await film(t() + 0.35);
      const from = t() + 0.06 - zero; // when the page will start to play it
      execFileSync("ffmpeg", ["-v", "error", "-y", "-ss", from.toFixed(3), "-i", join(HERE, "audio", `${s.id}.wav`), voice]);
      await demo(() => { __demo.upload(["my-voice.wav"]); });
      await page.setInputFiles("#file", voice);
      await page.waitForTimeout(400);
      await film(t() + 0.2);
      console.log("sound starts", (await demo(() => __film.sound)) - zero, "s into the scene, cut at", from.toFixed(3));
    } else {
      await page.mouse.move(...xy);
      await page.mouse.down();
      await film(t() + 0.07);
      await page.mouse.up();
      await page.waitForTimeout(150); // a new avatar is loading
    }
  }
  await film(zero + s.seconds);
  await demo((id) => { __demo.end(id); }, s.id);
  await film(t() + 0.2);
}
const marks = await demo(() => __demo.marks());
ff.stdin.end();
await new Promise((r) => ff.on("close", r));
await browser.close();
writeFileSync(join(HERE, "timeline.jsonl"), [{ event: "rec_start", t_ms: sync, sync_ms: sync }, ...marks].map((m) => JSON.stringify(m) + "\n").join(""));
console.log(`${frame} frames, ${marks.length} marks`);
