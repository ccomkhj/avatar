# avatarlab

**One photo in. An avatar that talks out.**

Give it one portrait photo and get a **drawn avatar that blinks, speaks with your voice and points** at what you explain.
It runs on your own computer: no image generator, no chatbot, no API key. Free and open source.

[![CI](https://github.com/ccomkhj/avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/ccomkhj/avatar/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[![A paper avatar comes apart in 3D into its seven layers. A second avatar explains how the photo decides them, how sound picks the mouth, and how the arm points.](docs/media/avatar-3d.webp)](docs/media/avatar-3d.mp4?raw=true)

**Nobody stood in front of a camera.** The presenter is an avatarlab avatar too, and avatarlab moves the lips to the voice.
[Download it with sound](docs/media/avatar-3d.mp4?raw=true) (1:19).

## Install

```bash
pip install git+https://github.com/ccomkhj/avatar
```

You need Python 3.10 or newer, and `ffmpeg` for videos. On Linux, also run `apt-get install libegl1 libgles2`.

## Make your avatar

```bash
avatarlab portrait.jpg -o me --circle
```

Open `me/index.html` and press **Talk**.

| You get | Use it for |
|---|---|
| `storybook.png` | A slide or a document, 1024 px |
| `storybook-circle.png` | A profile picture, round and transparent |
| `index.html` | Trying it out: talk, blink, point |
| `rig/` and `avatar.js` | A moving avatar on your own web page |

[![The page avatarlab writes: a click makes the avatar talk, then it follows a recording, points in three directions, and changes into clay and crochet.](docs/media/live-page.webp)](docs/media/live-page.mp4?raw=true)

This is the real page being clicked: [download it with sound](docs/media/live-page.mp4?raw=true) (0:49).

## Make it present for you

Record what you want to say, then:

```bash
avatarlab dub me storybook voice.mp3 -o talk.mp4 --point right@1.5-3
```

<img src="docs/motion.webp" width="256" alt="The avatar talks, blinks and points">

The lips follow the sound and not the words, so any language works. Here the arm points right from second 1.5 to 3.
Repeat `--point` as often as you like, with `left`, `upleft`, `up`, `upright` or `right`.

<details>
<summary><b>Put it on your own web page</b></summary>

Copy `me/avatar.js` and `me/rig/` next to your page:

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

</details>

<details>
<summary><b>Use it from Python</b></summary>

```python
from avatarlab import render

image, svg = render('portrait.jpg', 'storybook')      # image: numpy array, 0..1
```

</details>

## Everybody looks different

![Eight different people in the same storybook style](docs/people.webp)

Head, hair, skin, glasses, beard and clothes come from the photo, and the plant takes the colours behind the person.
These eight people are invented, like everyone in the videos.

**Not your style?** There are [45 styles](docs/styles.md), from clay to neon. Try `--styles clay,neon,pixel` or `--styles all`.

## How it works

1. **Measure:** small face models find the outline of head and hair, the eyes, the mouth, glasses and beard, and the colours.
2. **Draw:** those numbers become a drawing, layer by layer. Nothing is generated from a prompt.
3. **Move:** six mouths, closed eyes and an arm are drawn as extra parts, ready to be swapped in.
4. **Speak:** loudness and tone of a recording pick the mouth, again and again.

The details, and how often it is right, are in [How it works](docs/how-it-works.md).

## Questions people ask first

- **Is my photo uploaded?** No. The first run downloads two small face models from Google. After that it works offline.
- **May I use it at work?** Yes, also in commercial work. Make avatars only of people who agreed to it.
- **Which photo works best?** One person facing the camera, hair visible, in bright and even light. A dim photo gives an avatar with darker skin than the person has.
- **What can't it draw?** Hats, jewellery and curls (curly hair keeps its outline).
- **The glasses or the beard are wrong?** That happens [sometimes](docs/how-it-works.md#glasses-and-beards). Set them yourself, for example `--glasses thin` or `--beard none`.

## All options

| Option | Meaning |
|---|---|
| `-o DIR` | Where to write the results |
| `--styles a,b` or `all` | Other looks than storybook |
| `--glasses KIND` | `none`, `thin`, `bold` or `sun`, instead of what the photo seems to show |
| `--beard KIND` | `none`, `stubble`, `moustache`, `goatee` or `full`, likewise |
| `--circle` | Also write a transparent circular picture |
| `--animate` | Also write a looping `.webp` that blinks, talks and points |
| `--still` | Picture only, no moving parts |
| `--size N` | Picture size in pixels |
| `--draft` | Faster, rougher 3D styles |
| `-j N` | Number of parallel jobs |
| `--list` | List the styles |

## More

- [All 45 styles](docs/styles.md), [How it works](docs/how-it-works.md), [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md): set-up, tests, adding a style
- [How the two videos were made](demos/README.md), with [product-demo](https://github.com/ccomkhj/product-demo). Change a sentence or the presenter, and make them again.

## License

[Apache 2.0](LICENSE): free to use, change and share. [NOTICE](NOTICE) lists the parts that come from others.
