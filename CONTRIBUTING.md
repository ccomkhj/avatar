# Contributing

## Set up

```bash
git clone https://github.com/ccomkhj/avatar && cd avatar
pip install -e '.[dev]'
```

## Check your change

```bash
ruff check
pytest -n auto -m "not slow"     # quick
pytest -n auto                   # everything, several minutes: 3D and simulated materials are slow
```

GitHub runs the same checks on every push.

## Never commit photos of people

The tests and the pictures in `docs/` use invented faces (`avatarlab.demo`). `input/`, `out/` and photo files are git-ignored. Avatars made from a real person's photo do not belong in the repository either.

## Layout

| Path | Content |
|---|---|
| `src/avatarlab/analyze.py`, `extras.py` | Photo to measurements (`FaceSpec`) |
| `src/avatarlab/figure.py` | Measurements to drawable anatomy |
| `src/avatarlab/styles/` | The styles, one function each |
| `src/avatarlab/arms.py`, `rig.py` | The pointing arm, and the moving parts of each style |
| `src/avatarlab/play.py`, `player/avatar.js` | Players for Python and the browser |
| `src/avatarlab/lipsync.py`, `dub.py` | Sound to mouth shapes, and to video |
| `src/avatarlab/gallery.py`, `gallery.html` | The page written next to the results |
| `scripts/make_docs_images.py` | Redraws the pictures in `docs/` |
| `demos/` | [Sources of the two videos](demos/README.md) in the README |
| `scripts/fit_extras.py` | Fits the glasses and beard models again, and measures them |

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

## Release

Change `__version__` in `src/avatarlab/__init__.py`, add an entry to `CHANGELOG.md`, then `python -m build`.

## License

Contributions are accepted under the project's [Apache 2.0 licence](LICENSE). Data used to fit a model must allow commercial use, and its sources belong in `scripts/` and [NOTICE](NOTICE).
