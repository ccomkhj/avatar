/* The paper avatar and where its parts stand in each view. Units: the picture is 4 x 4. */
(() => {
  const W = 4, U = W / 1024, FLOOR = -2.06;
  const at = (x, y) => [(x - 512) * U, (512 - y) * U]; // a point of the 1024 px drawing

  stage3d({
    floor: FLOOR,
    parts: (kit) => {
      const T = kit.THREE;
      /** A cut-out: the picture, with a few darker copies behind it as the thickness of the paper. */
      function cut(id, w = W, h = w, thick = 0.05, rows = 5) {
        const g = kit.group();
        for (let i = rows; i >= 0; i--) {
          const m = kit.picture(`#${id}`, w, h, { radius: 0 });
          m.material.alphaTest = i ? 0.9 : 0.04; // the shadow follows the shape, and a lens has no thickness
          if (i) m.material.color.set("#a89f92");
          m.position.z = rows ? (-i * thick) / rows : 0;
          m.renderOrder = -i;
          g.add(m);
        }
        return g;
      }
      /** A white card: its face is flat colour, because the light of the scene makes white look grey. */
      const blank = (w, h, radius) => {
        const c = document.createElement("canvas"), x = c.getContext("2d"), k = 200;
        Object.assign(c, { width: w * k, height: h * k });
        x.fillStyle = "#fffefa"; x.beginPath(); x.roundRect(0, 0, w * k, h * k, radius * k); x.fill();
        const front = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ map: kit.texture(c), transparent: true }));
        front.position.z = 0.012;
        return kit.group(kit.board(w, h, { radius, depth: 0.08, color: "#e9e3d6" }), front);
      };
      const card = (id, s) => {
        const p = kit.picture(`#${id}`, s, s, { radius: 0.12 });
        p.position.z = 0.024;
        return kit.group(blank(s + 0.12, s + 0.12, 0.17), p);
      };
      const paper = kit.group(kit.board(W, W, { depth: 0.1, radius: 0.16, color: "#e9dfca" }), kit.picture("#paper", W, W, { radius: 0.16 }));

      // what is measured: outlines with their points
      const c = document.createElement("canvas"), x = c.getContext("2d");
      c.width = c.height = 1536;
      x.scale(1.5, 1.5);
      const line = (pts, color) => {
        x.beginPath();
        pts.forEach((p, i) => (i ? x.lineTo(...p) : x.moveTo(...p)));
        x.closePath();
        Object.assign(x, { strokeStyle: color, lineWidth: 4 }); x.stroke();
        for (const p of pts.filter((_, i) => i % 2 === 0)) { x.beginPath(); x.arc(...p, 7, 0, 7); x.fillStyle = "#fff"; x.fill(); x.lineWidth = 3.5; x.stroke(); }
      };
      line(SHAPE.head, "#2456d6");
      for (const h of SHAPE.hair) line(h, "#2456d6");
      const measure = kit.group(new T.Mesh(new T.PlaneGeometry(W, W), new T.MeshBasicMaterial({ map: kit.texture(c), transparent: true, side: T.DoubleSide, depthWrite: false })));

      // the measured colours, each on the part it belongs to
      const swatch = (hex) => {
        const dot = new T.Mesh(new T.CircleGeometry(0.42, 48), new T.MeshBasicMaterial({ color: hex }));
        dot.position.z = 0.024;
        return kit.group(blank(1, 1, 0.5), dot);
      };
      const mouths = Object.fromEntries([..."MSEAOU"].map((k) => {
        const p = cut(`m-${k}`, 1.36, 0.96, 0, 0);
        p.position.z = 0.03;
        return [`mouth${k}`, kit.group(blank(1.62, 1.22, 0.16), p)];
      }));
      const lids = cut("lids", 1.75, 0.453, 0, 0);
      lids.position.z = 0.03;
      const shut = kit.group(blank(2.05, 1.0, 0.16), lids);
      const other = cut("arm", 649 * U, 144 * U, 0.05, 5); // the same arm for the other side
      for (const m of other.children) m.scale.x = -1;
      const loud = window.HOST?.bars ?? Array.from({ length: 46 }, (_, i) => 0.25 + 0.7 * Math.abs(Math.sin(i * 0.9) * Math.sin(i * 0.23)));
      const sound = kit.blocks(loud.map((v, i) => ({ x: (i - (loud.length - 1) / 2) * 0.135, y: 0, w: 0.085, h: 0.05 + v * 0.95, d: 0.16 })), { color: "--teal" });
      const wall = Object.fromEntries(Array.from({ length: 5 }, (_, i) => {
        const g = kit.group();
        for (let r = 0; r < 3; r++) { const p = card(`s${i + r * 5}`, 1.26); p.position.y = (1 - r) * 1.5; g.add(p); }
        return [`wall${i}`, g];
      }));
      return {
        paper, plants: cut("plants"), body: cut("body"), head: cut("head"), hair: cut("hair"), face: cut("face", W, W, 0.02, 2), glasses: cut("glasses", W, W, 0.04, 4),
        measure, skin: swatch(SHAPE.skin), tone: swatch(SHAPE.hairColor), cloth: swatch(SHAPE.cloth),
        ann: card("p1", 2.1), ben: card("p2", 2.1), cho: card("p5", 2.1), dan: card("p6", 2.1),
        ...mouths, sound, lids: cut("lids", 224 * U, 58 * U, 0, 0), shut, arm: cut("arm", 649 * U, 144 * U, 0.05, 5), other, ...wall,
      };
    },
    pin: {
      paper: { text: "Paper", at: [-1.7, 2, 0], hue: "#8f7a4e" }, plants: { text: "Plants", at: [-1.32, 1.62, 0], hue: "#4f7a4a" },
      body: { text: "Body", at: [0, -0.45, 0], hue: "#b17c12" }, head: { text: "Head", at: [0, 0.98, 0], hue: "#c17f52" }, hair: { text: "Hair", at: [0.35, 1.32, 0], hue: "#b5562a" },
      face: { text: "Face", at: [0, 0.35, 0], hue: "#7a3f22" }, glasses: { text: "Glasses", at: [0, 0.1, 0], hue: "#4a2a1c" },
      skin: { text: "Skin", at: [0, 0.5, 0], hue: "#c17f52" }, tone: { text: "Hair", at: [0, 0.5, 0], hue: "#b5562a" }, cloth: { text: "Clothes", at: [0, 0.5, 0], hue: "#b17c12" },
      measure: { text: "Outline", at: [-0.1, 1.2, 0], hue: "#2456d6" }, ann: { text: "Another person", at: [0, 1.1, 0], hue: "#2456d6" },
      mouthA: { text: "Six mouths", at: [0, 0.62, 0], hue: "#7a3ff2" }, sound: { text: "This voice", at: [2.2, 0.5, 0], hue: "var(--teal)" },
      shut: { text: "Closed eyes", at: [0, 0.5, 0], hue: "#7a3ff2" }, arm: { text: "Arm", at: [0.9, 0.1, 0], hue: "#b17c12" },
      wall2: { text: "Fifteen of 45 styles", at: [0, 2.2, 0], hue: "#2456d6" },
    },
    states: (() => {
      const LAYERS = ["paper", "plants", "body", "head", "hair", "face", "glasses"], ALL = {};
      const gone = (names, p = {}) => names.forEach((n) => { ALL[n] = { fade: 0, ...p }; });
      gone(["measure"], { at: [0, 0, 0.3] });
      gone(["skin", "tone", "cloth"], { at: [0, 0, 0.2], size: 0.3 });
      gone(["ann", "ben", "cho", "dan"], { at: [0, 0, -1], size: 0.4 });
      gone([..."MSEAOU"].map((k) => `mouth${k}`), { at: [0, -0.25, 0.4], size: 0.3 });
      gone(["sound"], { at: [0, -1.4, 1], size: 0.4 });
      gone(["lids"], { at: [...at(512, 508), 0.12] });
      gone(["shut"], { at: [-1, 0, 0], size: 0.3 });
      gone(["arm"], { at: [-1.7, -2.9, 0.6], turn: [0, 0, 0.6] });
      gone(["other"], { at: [1.7, -2.9, 0.6], turn: [0, 0, -0.6] });
      for (let i = 0; i < 5; i++) ALL[`wall${i}`] = { fade: 0, at: [(i - 2) * 0.4, 0, -1.5], size: 0.5 };
      /** The avatar as one picture, or its layers `gap` apart. */
      const stack = (gap, more = {}, shift = [0, 0, 0]) => Object.fromEntries(LAYERS.map((n, i) => [n, { at: [shift[0], shift[1], shift[2] + i * gap], ...more }]));
      const place = (...sets) => Object.assign({}, ALL, ...sets);
      const whole = stack(0.05, {}, [0, 0, -0.15]);

      const apart = Object.fromEntries(LAYERS.map((n, i) => [n, { at: [(i - 3) * 0.98, 0, (i - 3) * 1.0] }]));
      const mouthAt = Object.fromEntries([..."MSEAOU"].map((k, i) => [`mouth${k}`, { at: [1.15 + (i % 3) * 1.82, 1.15 - Math.floor(i / 3) * 1.45, 0.6], turn: [0, -0.12, 0] }]));
      const wall = Object.fromEntries(Array.from({ length: 5 }, (_, i) => [`wall${i}`, { at: [(i - 2) * 1.5, 0.1, Math.abs(i - 2) * 0.32], turn: [0, (2 - i) * 0.13, 0] }]));
      const small = (n, x, y, z, turn) => ({ [n]: { at: [x, y, z], turn: [0, turn, 0] } });
      const tiny = (s, x, y, z) => Object.fromEntries(LAYERS.map((n, i) => [n, { at: [x, y, z + i * 0.03], size: s }]));
      return {
        "step=0": { eye: [-2.9, 0.9, 8.2], look: [0, 0, 0], place: place(whole), pins: { paper: { go: "step=1", text: "Take it apart", at: [0, 2, 0] } } },
        "step=1": {
          eye: [-7.2, 2.6, 11.0], look: [-0.45, 0, 0], place: place(apart),
          pins: { paper: "step=0", plants: "step=0", body: "step=0", head: "step=0", hair: "step=2", face: "step=0", glasses: "step=0" },
        },
        "step=2": {
          eye: [-2.6, 0.7, 8.4], look: [0.45, 0.05, 0.2],
          place: place(whole, { paper: { at: [0, 0, -1.6], fade: 0.35 }, plants: { at: [0, 0, -1.3], fade: 0.2 }, face: { at: [0, 0, 0.05], fade: 0.25 }, glasses: { at: [0, 0, 0.1], fade: 0.25 },
            measure: { at: [0, 0, 0.6] }, tone: { at: [2.55, 1.3, 0.3] }, skin: { at: [2.55, -0.1, 0.3] }, cloth: { at: [2.55, -1.5, 0.3] } }),
          pins: { measure: "step=2", tone: "step=2", skin: "step=2", cloth: "step=2", paper: { go: "step=3", text: "Another person", at: [-1.5, 2, 0] } },
        },
        "step=3": {
          eye: [-1.3, 0.7, 10.4], look: [0, 0, 0],
          place: place(tiny(0.72, 0, 0.1, 0.5), small("ann", -2.85, 1.42, 0, 0.2), small("ben", -2.85, -0.86, 0, 0.2), small("cho", 2.85, 1.42, 0, -0.2), small("dan", 2.85, -0.86, 0, -0.2)),
          pins: { ann: { go: "step=3", text: "Other people", at: [0, 1.1, 0] }, paper: { go: "step=4", text: "Let it talk", at: [0, 2, 0] } },
        },
        "step=4": {
          eye: [-1.3, 0.6, 10.4], look: [0.55, 0, 0],
          place: place(tiny(0.74, -1.9, 0.35, 0), mouthAt, { sound: { at: [0.95, -1.62, 1.2] } }),
          pins: { mouthA: "step=4", sound: "step=4", paper: { go: "step=5", text: "Let it move", at: [0, 2, 0] } },
        },
        "step=5": {
          eye: [2.4, 0.7, 9.4], look: [-0.35, 0, 0.1],
          place: place(whole, { lids: { at: [...at(512, 508), 0.12] }, shut: { at: [-3.35, 0.35, 0.5], turn: [0, 0.22, 0] }, arm: { at: [1.75, -1.0, 0.75], turn: [0, 0, 0.45] } }),
          pins: { shut: "step=5", arm: "step=5", paper: { go: "step=6", text: "Other styles", at: [-0.6, 2, 0] } },
        },
        "step=6": { eye: [-1.0, 0.6, 9.9], look: [0, 0.1, 0], place: place(tiny(0.3, 0, 0.1, -1.4), Object.fromEntries(LAYERS.map((n) => [n, { at: [0, 0.1, -1.4], size: 0.3, fade: 0 }])), wall), pins: { wall2: { go: "step=7", text: "Back to paper" } } },
        "step=7": { eye: [-2.7, 0.8, 8.6], look: [0.1, 0, 0], place: place(whole, { arm: { at: [1.55, -1.3, 0.7], turn: [0, 0, 0.62] } }), pins: { paper: { go: "step=8", text: "Try it", at: [0, 2, 0] } } },
        "step=8": { eye: [1.6, 0.6, 8.8], look: [-0.15, 0, 0], place: place(whole, { other: { at: [-1.6, -1.2, 0.7], turn: [0, 0, -0.5] } }), pins: { paper: { go: "step=0", text: "The finished avatar", at: [0, 2, 0] } } },
      };
    })(),
  });
})();
