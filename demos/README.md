# The two videos

Both are made with [product-demo](https://github.com/ccomkhj/product-demo) from the files in this folder, so a changed sentence does not need a new recording. Everyone in them is invented.

| Folder | Video | What it is |
|---|---|---|
| `avatar-3d/` | [avatar-3d.mp4](../docs/media/avatar-3d.mp4) | A 3D page that explains how an avatar is made. The presenter is an avatarlab avatar |
| `live-page/` | [live-page.mp4](../docs/media/live-page.mp4) | The page `avatarlab` writes, clicked with a real mouse |

## Make them again

You need this repository installed (`pip install -e '.[dev]'`), Node with Playwright, `ffmpeg`, `uv`, and a checkout of product-demo:

```bash
export PRODUCT_DEMO=/path/to/product-demo
pd() { uv run --project "$PRODUCT_DEMO" python "$PRODUCT_DEMO/scripts/$1.py" "${@:2}"; }
```

**The 3D page.** The words are in `avatar-3d/demo.json`, the views in `avatar-3d/page/src/scene.js`.

```bash
python demos/avatar-3d/make_assets.py          # draws the layers, people, styles and the presenter
pd tts demos/avatar-3d/demo.json               # the voice
python demos/avatar-3d/make_cues.py            # avatarlab listens to it: the presenter's mouth
sh demos/avatar-3d/check.sh                    # folds the page and checks every view
pd compose demos/avatar-3d/demo.json           # films it, about 15 minutes on 4 cores
```

**The live page.** Words and clicks are in `live-page/plan.py`.

```bash
python demos/live-page/make_page.py            # what `avatarlab` writes for a photo
python demos/live-page/plan.py
pd tts demos/live-page/demo.json
python demos/live-page/plan.py                 # again: now it knows when each word is spoken
node demos/live-page/record.mjs
pd compose demos/live-page/demo.json
```

`demo.json` holds the absolute path of the page. If your checkout is elsewhere, run `plan.py`, or replace the path in `avatar-3d/demo.json`.

**Into the README.** `CRF=27 FPS=8 Q=42 sh demos/publish.sh avatar-3d` (and `sh demos/publish.sh live-page`) writes the smaller video, its subtitles and the moving preview to `docs/media/`.

**Another presenter,** for example you. Make your avatar, then a copy of the video with it:

```bash
avatarlab portrait.jpg -o out/me
python demos/avatar-3d/make_assets.py --presenter out/me/spec.json --out out/avatar-3d-me
sh demos/avatar-3d/check.sh "$PWD/out/avatar-3d-me"
pd compose out/avatar-3d-me/demo.json
```

It uses the voice that is already in `demos/avatar-3d/audio/`. Git ignores `out/`, so your avatar stays on your computer.

**Another voice.** Change `voice` in `demo.json` (product-demo can also use your own), then make the voice, the mouth cues and the page again.
