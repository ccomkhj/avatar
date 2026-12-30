# How it works

1. **Measure** (`analyze.py`). MediaPipe finds 478 face points and separates hair, skin and clothes. From these come face shape, hairline, brow angle, eye spacing, nose, smile, colours and neckline.
2. **Describe** (`FaceSpec`). About twenty numbers and outlines, saved as `spec.json`. This is the only thing most styles see.
3. **Restage** (`figure.py`). The measured face is moved onto each style's own head shape, so your fringe and smile survive on a doll, a robot or a potted plant.
4. **Draw** (`styles/`). Vector shapes, a small 3D renderer (`sdf.py`), or simulated materials such as thread, glass, enamel and ink.
5. **Move** (`rig.py`). Each style is drawn again with closed eyes and six mouth shapes; only the parts that changed are kept. The pointing arm (`arms.py`) is made in the same material. `play.py` and `player/avatar.js` put the pieces together.

## Glasses and beards

Two tiny linear models (`extras.npz`, 10 KB) look for them. Measured on photos by photographers they had not seen:

| | Found | Wrongly added |
|---|---|---|
| Glasses and sunglasses | 93 % of 166 | 2.5 % of 278 |
| Beards and moustaches | 87 % of 367 | 3.5 % of 371 |

- The kind of beard (moustache, goatee, full) is right in 78 % of cases.
- Stubble is a coin toss: 45 % of such faces get a light beard.
- More is missed on dark faces and in dark photos: in the darkest quarter, 87 % of glasses and 78 % of beards are found.
- These were everyday photos with odd light and faces. The limits were chosen on the same photos, so expect slightly worse.

When the result is wrong, say what you want with `--glasses` and `--beard`, or edit `glasses` and `beard` in `spec.json`.

The models were fitted on about 4,000 photos from [Open Images](https://storage.googleapis.com/openimages/web/), which lists them as CC BY 2.0, a licence that allows commercial use. Google does not guarantee the licence of each photo. No photo is part of this project; `scripts/extras_sources.csv` names each one with its author, and `scripts/fit_extras.py` repeats the fitting and the numbers above.

## Lip sync

The mouth follows the loudness and colour of the sound, not the words. It has six shapes: closed (`M`), teeth (`S`), wide (`E`), open (`A`), round (`O`) and small round (`U`). On voices it was not tuned on, it picks the right vowel shape 77 % of the time, measured on synthetic speech. Python (`lipsync.py`) and the browser (`player/avatar.js`) give the same result, and a test keeps it that way.

## Files of a moving avatar

| File | Content |
|---|---|
| `rig/<style>.webp` | The resting picture, 768 px |
| `rig/<style>-parts.webp` | Closed eyes, six mouths and the arm |
| `rig/<style>.json` | Where each part goes |
