/*
 * The presenter of this page is an avatarlab avatar. This file stands in for the plugin's assets/character.js and
 * listens to the same events (tour:speaking, tour:voice, tour:aim), so the plugin films it like its own person.
 * The mouth follows cues.js: avatarlab's lipsync.py run over this very narration.
 */
(() => {
  const meta = {"mouth": [444, 575], "blink": [399, 477], "arm": {"kind": "below", "ways": {"right": ["arm", 215.0, 1130.0, -24, 0, null], "left": ["arm", 809.0, 1130.0, -24, 1, null], "upright": ["arm", 640.0, 1150.0, -58, 0, null], "upleft": ["arm", 384.0, 1150.0, -58, 1, null], "up": ["arm", 835.0, 1160.0, -91, 0, null]}, "at": {"arm": [47.0, 65.0]}}, "cells": {"arm": [2, 2, 649, 144], "rest": [653, 2, 135, 96], "M": [790, 2, 135, 96], "S": [2, 148, 135, 96], "E": [139, 148, 135, 96], "A": [276, 148, 135, 96], "O": [413, 148, 135, 96], "U": [550, 148, 135, 96], "blink": [687, 148, 226, 62]}};
  const box = document.createElement("div"), canvas = document.createElement("canvas"), g = canvas.getContext("2d");
  box.className = "demo-character";
  box.setAttribute("aria-hidden", "true");
  box.dataset.demoOverlay = ""; // the presenter may stand beside the subtitles
  box.append(canvas);
  document.body.append(box);
  const base = document.getElementById("h-base"), parts = document.getElementById("h-parts");
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), D = Math.PI / 180;
  const film = document.getElementById("film-data") && JSON.parse(document.getElementById("film-data").textContent);
  const LEAD_MS = 5000; // film.js starts the video this long after the page's clock

  let speaking = false, loud = 0, aim = null, target = null, frame = 0, last = null, arm = 0, deg = 40;
  /** The mouth now: from the cues of the scene that is being spoken, else from loudness alone. */
  function mouth(now) {
    if (!speaking) return "rest";
    if (film && window.HOST) {
      const t = (now - LEAD_MS) / 1000, scene = film.scenes.findLast((s) => t >= s.start), cues = scene && HOST.cues[scene.id];
      if (cues) return cues.findLast((c) => t - scene.start >= c[0])?.[1] ?? "rest";
    }
    return loud < 0.12 ? "rest" : loud < 0.3 ? "S" : loud < 0.55 ? "E" : "A";
  }
  const BLINKS = [1.4, 5.3, 8.1, 8.45, 12.6, 16.2, 20.3, 23.1];
  const shut = (t) => (speaking ? BLINKS.some((b) => { const d = (t % 25) - b; return d >= 0 && d < 0.14; }) : false);

  const put = (name, [x, y]) => { const [sx, sy, w, h] = meta.cells[name]; g.drawImage(parts, sx, sy, w, h, x, y, w, h); };
  function draw(now) {
    const t = now / 1000, W = canvas.width, H = canvas.height;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!base.naturalWidth || !parts.naturalWidth) return;
    const k = Math.min(H / 900, (W / 2.3) / 540); // the figure is about 510 wide and 820 tall in its 1024 px picture
    const cx = W - (W / 2.3) / 2, sway = speaking ? Math.sin(t * 1.3) : 0;
    g.imageSmoothingQuality = "high";
    g.setTransform(k, 0, 0, k, cx, H);
    g.rotate(sway * 0.012);
    g.translate(-512, -1024 + 6 + (speaking ? Math.sin(t * 2.1) * 3 : 0));
    g.drawImage(base, 0, 0);
    const m = mouth(now);
    if (m !== "rest") put(m, meta.mouth);
    if (shut(t)) put("blink", meta.blink);
    if (arm > 0.01) { // it comes up from below the picture, like in avatar.js, and turns to what is named
      const [sx, sy, w, h] = meta.cells.arm, [ax, ay] = meta.arm.at.arm, e = 1 + 2.2 * (arm - 1) ** 3 + 1.2 * (arm - 1) ** 2;
      const a = deg * D, back = (1 - e) * 760 - (aim ? Math.sin(t * 7) * 5 * Math.exp(-(t - aim.since) * 1.2) : 0);
      g.save();
      g.translate(470 + Math.cos(a) * back, 1090 + Math.sin(a) * back);
      g.scale(-1, 1);
      g.rotate(-a);
      g.drawImage(parts, sx, sy, w, h, -ax, -ay, w, h);
      g.restore();
    }
  }
  /** The arm points at the pin the voice names, wherever the camera has taken it. */
  function follow() {
    if (!aim) return;
    const { part, state, target: words = "" } = aim.move, seen = (q) => [...document.querySelectorAll(q)].filter((el) => !el.hidden);
    const found = (state ? seen(`.pin[data-go="${state}"]`) : []).concat(part ? seen(`.pin[data-part="${part}"]`) : []);
    const el = found.find((b) => words.includes(b.textContent)) ?? found[0];
    if (el !== target) { target?.classList.remove("aimed"); target = el; el?.classList.add("aimed"); }
    if (!el) return;
    const r = el.getBoundingClientRect(), c = canvas.getBoundingClientRect(), k = Math.min(c.height / 900, (c.width / 2.3) / 540);
    const x = c.right - (c.width / 2.3) / 2 + (470 - 512) * k, y = c.bottom + 66 * k;
    aim.deg = clamp(Math.atan2(y - r.top - r.height / 2, x - r.left - r.width / 2) / D, 22, 64); // steeper, and the hand would cover the face
  }
  function tick() {
    frame = 0;
    const now = performance.now(), dt = last === null ? 0.016 : Math.min((now - last) / 1000, 0.1);
    last = now;
    follow();
    const up = aim && target && now / 1000 - aim.since < 3.2;
    if (aim && !up && now / 1000 - aim.since >= 3.2) { target?.classList.remove("aimed"); target = null; aim = null; }
    if (up) deg = arm < 0.05 ? aim.deg : deg + (aim.deg - deg) * (1 - Math.exp(-dt * 11));
    arm = clamp(arm + (up ? dt / 0.5 : -dt / 0.33), 0, 1);
    draw(now);
    if (speaking || aim || arm > 0) wake(); else last = null;
  }
  const wake = () => { frame ||= requestAnimationFrame(tick); };
  document.addEventListener("tour:speaking", ({ detail }) => { speaking = detail; if (!detail) loud = 0; wake(); });
  document.addEventListener("tour:voice", ({ detail }) => { if (speaking) loud = detail; });
  document.addEventListener("tour:aim", ({ detail }) => {
    target?.classList.remove("aimed"); target = null;
    aim = detail ? { move: detail, since: performance.now() / 1000 } : null;
    wake();
  });
  const fit = () => { const r = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio, 2); canvas.width = r.width * d; canvas.height = r.height * d; draw(performance.now()); };
  new ResizeObserver(fit).observe(canvas);
  for (const i of [base, parts]) i.decode?.().then(fit, () => {});
  fit();
})();
