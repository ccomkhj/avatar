# How it works

1. **Measure** (`analyze.py`). MediaPipe finds 478 face points and separates hair, skin and clothes. From these come face shape, hairline, brow angle, eye spacing, nose, smile, colours and neckline.
2. **Describe** (`FaceSpec`). About twenty numbers and outlines, saved as `spec.json`. This is the only thing most styles see.
3. **Restage** (`figure.py`). The measured face is moved onto each style's own head shape, so your fringe and smile survive on a doll, a robot or a potted plant.
4. **Draw** (`styles/`). Vector shapes, a small 3D renderer (`sdf.py`), or simulated materials such as thread, glass, enamel and ink.
5. **Move** (`rig.py`). Each style is drawn again with closed eyes and six mouth shapes; only the parts that changed are kept. The pointing arm (`arms.py`) is made in the same material. `play.py` and `player/avatar.js` put the pieces together.

## Glasses and beards

Glasses and beards are found by two tiny linear models (`extras.npz`, 10 KB) fitted on the public research photo set *Labeled Faces in the Wild*. On people they were not fitted on, they find 91 % of glasses (1 % false alarms) and 91 % of beards (5 % false alarms, mostly stubble). When they are wrong, use `--no-glasses` or `--no-beard`, or edit `glasses` and `beard` in `spec.json`. The photo set was made for research, so check its terms before commercial use.

The beard model mistakes shadows on dark skin for hair more easily, so it asks for stronger evidence there. After that change the false alarms on the darkest faces were level with those on medium skin (7 % and 6 %), but still above the lightest faces (2 %). These groups were small, so read the numbers as rough.

## Lip sync

The mouth follows the loudness and colour of the sound, not the words. It has six shapes: closed (`M`), teeth (`S`), wide (`E`), open (`A`), round (`O`) and small round (`U`). On voices it was not tuned on, it picks the right vowel shape 77 % of the time, measured on synthetic speech. Python (`lipsync.py`) and the browser (`player/avatar.js`) give the same result, and a test keeps it that way.

## Files of a moving avatar

| File | Content |
|---|---|
| `rig/<style>.webp` | The resting picture, 768 px |
| `rig/<style>-parts.webp` | Closed eyes, six mouths and the arm |
| `rig/<style>.json` | Where each part goes |
