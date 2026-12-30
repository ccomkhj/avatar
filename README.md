# avatarlab

Turns one portrait photo into a personal 2D avatar that blinks, talks and points. It runs on your own machine: no LLM, no image generator, no API.

![Eight different people in the same storybook style](docs/people.webp)

*Invented people. Hair, skin, glasses, beard and clothes come from each photo, and the plant from the colours behind the person.*

## Quick start

```bash
pip install git+https://github.com/ccomkhj/avatar
avatarlab portrait.jpg -o me --circle
```

Open `me/index.html` to see the avatar live: press **Talk**, use your own recording, or aim the arm.

| File | What it is |
|---|---|
| `storybook.png` | The avatar, 1024 px |
| `storybook-circle.png` | Round and transparent, for a profile picture (`--circle`) |
| `rig/` and `avatar.js` | The moving avatar for your own page |
| `spec.json` | What was measured in the photo |

**Needs** Python 3.10 or newer, and `ffmpeg` for videos. On Linux, MediaPipe also needs `apt-get install libegl1 libgles2`. The first run downloads two small face models from Google's MediaPipe store into `~/.cache/avatarlab`; after that it works offline. Your photo is never uploaded.

## Make it speak

<img src="docs/motion.webp" width="256" alt="The avatar talks, blinks and points">

```bash
avatarlab dub me storybook voice.mp3 -o talk.mp4 --point right@1.5-3
```

Any audio or video file works as the voice, in any language. `--point` can be repeated; the ways are `left`, `upleft`, `up`, `upright` and `right`.

On your own web page, copy `me/avatar.js` and `me/rig/`:

```html
<canvas id="me"></canvas>
<script src="avatar.js"></script>
<script>
Avatar.load(document.getElementById('me'), 'rig/storybook.json').then(a => {   // blinks by itself
  a.canvas.onclick = () => a.say('voice.mp3');   // sound and lips; browsers need a click first
  a.point('right');                              // a.rest() lowers the arm
  // a.speak('Hello!') moves the lips to text without sound
  // a.setMouth('A') lets you drive it: rest M S E A O U
});
</script>
```

## Options

| Option | Meaning |
|---|---|
| `-o DIR` | Where to write the results |
| `--styles a,b` or `all` | Other looks: there are [45 styles](docs/styles.md) |
| `--glasses KIND` | `none`, `thin`, `bold` or `sun`, instead of what the photo seems to show |
| `--beard KIND` | `none`, `stubble`, `moustache`, `goatee` or `full`, likewise |
| `--circle` | Also write a transparent circular crop |
| `--animate` | Also write a looping `.webp` that blinks, talks and points |
| `--still` | Picture only, no moving parts |
| `--size N` | Picture size in pixels |
| `--draft` | Faster, rougher 3D styles |
| `-j N` | Number of parallel jobs |
| `--list` | List the styles |

From Python:

```python
from avatarlab import render

image, svg = render('portrait.jpg', 'storybook')      # image: numpy array, 0..1
```

## Photos that work

One person facing the camera, hair visible, bright and even light. Skin colour is taken from the photo as it is, so a dim photo gives an avatar with darker skin than the person has. The tool warns when something covers the hair or face, or when the head is turned.

It does not draw hats, jewellery or curls (curly hair keeps its outline). Glasses and beards are sometimes missed or wrongly added ([how often](docs/how-it-works.md#glasses-and-beards)). For an avatar you will present, look once and set `--glasses` or `--beard` yourself if needed.

## More

- [All 45 styles](docs/styles.md)
- [How it works](docs/how-it-works.md)
- [Contributing](CONTRIBUTING.md): set-up, tests, adding a style
- [Changelog](CHANGELOG.md)

## License

[Apache 2.0](LICENSE): free to use, change and share, also at work. [NOTICE](NOTICE) lists the parts that come from others.
