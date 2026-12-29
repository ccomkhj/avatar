# avatarlab

Turns one portrait photo into 45 different 2D avatars, on your own machine. Every one of them blinks, talks and points. No LLM, no image generator, no API.

```bash
pip install -e .
python3 -m avatarlab portrait.jpg -o out/me --circle
open out/me/index.html
```

The page shows every avatar alive. Press **Talk** to hear a sample voice, use your own recording, aim the arm, and shortlist the ones you like.

## Make one speak

```bash
python3 -m avatarlab dub out/me soft-flat voice.mp3 -o talk.mp4 --point right@1.5-3
```

This needs `ffmpeg`. Any audio or video file works as the voice, in any language. `--point` can be repeated; the ways are `left`, `upleft`, `up`, `upright` and `right`. Use `.webm` for a WebM file.

The mouth follows the loudness and colour of the sound, not the words. It has six shapes (closed, teeth, wide, open, round, small round). On voices it was not tuned on, it picks the right vowel shape 77 % of the time, measured on synthetic speech.

On your own web page, copy `out/me/avatar.js` and the avatar's three files from `out/me/rig/`:

```html
<canvas id="me"></canvas>
<script src="avatar.js"></script>
<script>
Avatar.load(document.getElementById('me'), 'rig/soft-flat.json').then(a => {   // blinks by itself
  a.canvas.onclick = () => a.say('voice.mp3');   // sound and lips; browsers need a click first
  a.point('right');                              // a.rest() lowers the arm
  // a.speak('Hello!') moves the lips to text without sound
  // a.setMouth('A') lets you drive it: rest M S E A O U
});
</script>
```

## Install

Python 3.10 or newer. On Linux, MediaPipe also needs two system libraries: `apt-get install libegl1 libgles2`.

The first run downloads two small face models from Google's MediaPipe model store. After that it works offline. Your photo is never uploaded.

## Use

| Option | Meaning |
|---|---|
| `-o DIR` | Where to write the results |
| `--styles soft-flat,vinyl` | Only these styles |
| `--size 1024` | Image size in pixels |
| `--animate` | Also write a looping `.webp` that blinks, talks and points |
| `--still` | Pictures only: no moving parts, no page (faster) |
| `--circle` | Also write a transparent circular crop |
| `--draft` | Faster, rougher 3D |
| `-j N` | Number of parallel jobs |
| `--list` | List the styles |

Every style gives a PNG; the pure vector styles also give an SVG. The moving version is 768 px. A full build takes roughly ten minutes on four cores, nearly all of it in the 3D styles; `--still` or `--draft` is much quicker.

From Python:

```python
from avatarlab import analyze, load
from avatarlab.styles import Ctx

spec, photo = analyze('portrait.jpg')
image, svg = load()['soft-flat'].render(Ctx(spec, photo), 1024)
```

## Photos that work

One person, facing the camera, hair visible, even light. The tool warns when something covers the hair or face, or when the head is turned.

**Made from each person's photo:** head shape, hairstyle and hairline, ears, eyebrows, colours of skin, hair, lips and clothes, collar type. Nordic Storybook goes furthest: it also follows eye size, nose, smile, **glasses** (frame colour, thin or bold, sunglasses) and **facial hair** (moustache, goatee, full beard, stubble), and the plant beside the head comes from the main colour behind the person.

Glasses and beards are found by two tiny linear models (`extras.npz`, 10 KB) fitted on the public research photo set *Labeled Faces in the Wild*. On people they were not fitted on, they find 91 % of glasses (1 % false alarms) and 91 % of beards (5 % false alarms, mostly stubble). When they are wrong, use `--no-glasses` or `--no-beard`, or edit `glasses` and `beard` in `spec.json`. The photo set was made for research, so check its terms before commercial use.

Not drawn yet: hats, jewellery, curls (only the outline of curly hair), and glasses or beards in styles other than Nordic Storybook. Clothes are simplified to a collar, crew neck or V-neck in the measured colour.

## Styles

† Uses the photo's own light and shade, so these sit closest to the real face. Their moving eyes and mouth are drawn.

| # | Style | id | What it is |
|---|---|---|---|
| 1 | Soft Flat | `soft-flat` | Calm flat shapes, one light source. The safe everyday avatar. |
| 2 | Glossy Toy | `toy-gloss` | Rounded 3D-emoji feel: soft gradients, big friendly eyes. |
| 3 | Quiet Silhouette | `faceless` | Barely-there features, tone on tone: hair, ears and collar do the talking. |
| 4 | Nordic Storybook | `storybook` | Dot eyes, rosy cheeks and printed grain, like a picture-book page. |
| 5 | Ink Doodle | `ink-doodle` | Loose black pen on white with one spot colour. Great in documents. |
| 6 | Bauhaus Blocks | `bauhaus` | You, reduced to circles, quarters and bars. Reads like a logo. |
| 7 | Layered Paper | `paper-cut` | Stacked card with real drop shadows and a leafy frame. |
| 8 | Chibi Sticker | `chibi` | Big head, tiny body, die-cut border. Holds something from your photo. |
| 9 | Icon Buddy | `app-icon` | Your face is the tile. Extreme close-up, unmistakable at 24 px. |
| 10 | Little Walker | `walker` | Full-body editorial character out for a stroll. |
| 11 | Summer Anime Film | `anime-film` | Cel shading over a painted sky. Warm, nostalgic, a little cinematic. |
| 12 | Manga Ink | `manga` | Black, white and screentone with focus lines. |
| 13 | 1930s Cartoon | `rubber-hose` | Pie-cut eyes, white gloves and film grain. |
| 14 | Pop Art Halftone | `pop-art` | Sixties comic print: Ben-Day dots, primaries and a burst. |
| 15 | Saturday Morning | `saturday` | Bouncy TV-cartoon shapes: bulging eyes, bean nose, giant grin. |
| 16 | Clay Bust | `clay` | Modelled in soft clay under studio light, thumbprints included. |
| 17 | Vinyl Figure | `vinyl` | Collectible designer toy: oversized head, glossy paint, tiny shoes. |
| 18 | Crochet Doll | `amigurumi` | Amigurumi: yarn stitches wrap the whole form, with safety-button eyes. |
| 19 | Wooden Peg Doll | `peg-doll` | Turned beech, hand-painted hair and shirt, visible grain. |
| 20 | Foil Balloon | `foil-balloon` | Every part is an inflated mylar balloon with studio reflections. |
| 21 | Papercraft Cube | `paper-cube` | Fold-up cube head in three-quarter view. Pixel-crisp, desk-toy charm. |
| 22 | Embroidered Patch | `embroidery` | Thousands of satin stitches on twill, with a merrowed edge. |
| 23 | Felt Applique | `felt` | Wool felt cut-outs, blanket-stitched by hand. |
| 24 | Stained Glass | `stained-glass` | Leaded panes with light pouring through a radiating window. |
| 25 | Roman Mosaic | `mosaic` | Hand-set stone tiles that follow the contours of your face. |
| 26 | Iced Biscuit | `icing` | Royal icing flooded onto a baked biscuit. Looks edible. |
| 27 | Enamel Pin | `enamel-pin` | Hard enamel in polished gold cloisons. The one people ask about. |
| 28 | Watercolour | `watercolour` | Loose washes, blooms and darkened edges over a pencil sketch. |
| 29 | Painted Portrait | `gouache` | A drawn portrait repainted stroke by stroke, coarse brush first. |
| 30 | Risograph | `riso` | Two spot inks, slightly misregistered, on uncoated stock. † |
| 31 | Woodblock Print | `woodblock` | Bokashi sky, rolling waves and brush-weight outlines on washi. |
| 32 | Coloured Pencil | `pencil` | Layered hatching on toothy paper, warm and unhurried. |
| 33 | Linocut | `linocut` | One dark ink, chunky gouge marks radiating behind you. |
| 34 | Screenprint Poster | `screenprint` | Your photo cut into five flat inks with smooth stencil edges. † |
| 35 | Banknote Engraving | `engraving` | Swelling guilloche lines carry all the shading, like currency. † |
| 36 | Pixel Hero | `pixel` | 32 x 32 game portrait with a limited palette and hand-placed features. |
| 37 | Low-Poly Facets | `low-poly` | The 478-point face mesh, folded into soft triangular facets. † |
| 38 | Neon Sign | `neon` | Bent-glass tubing glowing on a brick wall. |
| 39 | Single Line | `one-line` | One continuous stroke, never lifting the pen. |
| 40 | Topographic | `topographic` | Your facial relief as stacked elevation contours. |
| 41 | Confetti Dots | `confetti` | Packed circles, small where detail matters. Stand back and it smiles. |
| 42 | Cosy Bear Hood | `bear-hood` | You in a plush bear onesie. Peak comfort. |
| 43 | Garden Sprite | `leaf-sprite` | Grown from the plants in your background: leafy hair in your own hairstyle. |
| 44 | Cat You | `cat-self` | A cat with your hair as its markings, your brows and your grin. |
| 45 | Friendly Robot | `robot` | Screen-faced helper bot with your fringe as a head plate. |

## How it works

1. **Measure** (`analyze.py`). MediaPipe finds 478 face points and separates hair, skin and clothes. From these come face shape, hairline, brow angle, eye spacing, nose, smile, colours and neckline.
2. **Describe** (`FaceSpec`). About twenty numbers and outlines, saved as `spec.json`. This is the only thing most styles see.
3. **Restage** (`figure.py`). The measured face is moved onto each style's own head shape, so your fringe and smile survive on a doll, a robot or a potted plant.
4. **Draw** (`styles/`). Vector shapes, a small 3D renderer (`sdf.py`), or simulated materials such as thread, glass, enamel and ink.
5. **Move** (`rig.py`). Each style is drawn again with closed eyes and six mouth shapes; only the parts that changed are kept. The pointing arm (`arms.py`) is made in the same material. `play.py` and `player/avatar.js` put the pieces together.

## Add a style

```python
from avatarlab.styles import style
from avatarlab.figure import Fig, draw_grin
from avatarlab.svg import SVG

@style('my-style', 'My Style', 'Clean characters', 'One line about it.')
def my_style(c):
    f, s = Fig(c.spec, pose=c), SVG()
    s.rect(0, 0, 1024, 1024, f.pal.tint(.9, .05))
    s.path(f.face(), f.pal.skin)
    for lock in f.hair():
        s.path(lock, f.pal.hair)
    for k in 'LR':
        x, y, *_ = f.eye(k)
        s.ell(x, y, 16, 3 if c.blink else 20, f.pal.ink)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y, w, 40)                  # follows c.mouth by itself
    return s
```

Then give it an arm in `sprite()` in `arms.py`; `flat(p)` is a plain one.

Put it in one of the files in `avatarlab/styles/` (a new file also needs its name in `load()` there). The tests pick it up automatically.

## Test

```bash
pip install -e '.[test]'
pytest -n auto
```

The tests use an invented face (`demo.py`), so no real person's photo is in this repository. `input/`, `out/` and photo files are git-ignored for the same reason.
