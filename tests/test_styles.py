"""Every style draws a sound picture, for all kinds of people."""
import numpy as np
import pytest
from conftest import STYLES, drawn_styles

from avatarlab import color as K
from avatarlab.demo import demo_spec
from avatarlab.styles import Ctx


def test_catalogue():
    assert len(STYLES) >= 30
    assert len({s.name for s in STYLES.values()}) == len(STYLES)


@pytest.mark.parametrize('sid', drawn_styles())
def test_style_renders_a_visible_figure(sid):
    im, svg = STYLES[sid].render(Ctx(demo_spec()), 256)
    assert im.shape[:2] == (256, 256) and np.isfinite(im).all()
    assert 0 <= im.min() and im.max() <= 1
    centre, corner = im[60:200, 60:200, :3], im[:12, :12, :3]
    assert centre.std() > .05                              # something is drawn ...
    assert np.abs(centre.mean((0, 1)) - corner.mean((0, 1))).max() > .01   # ... on top of the background
    if svg:
        assert 'nan' not in svg and svg.startswith('<svg')


@pytest.mark.parametrize('kw', [dict(hair='none'), dict(hair='long'), dict(outfit='crew'), dict(outfit='vneck'), dict(smile=0.0)],
                         ids=lambda k: '-'.join(map(str, *k.items())))
@pytest.mark.parametrize('sid', ['soft-flat', 'toy-gloss', 'bauhaus', 'chibi', 'app-icon', 'manga', 'anime-film', 'pop-art', 'pixel', 'neon', 'one-line',
                                 'confetti', 'stained-glass', 'enamel-pin', 'woodblock', 'pencil', 'linocut', 'watercolour', 'vinyl', 'peg-doll',
                                 'paper-cube', 'foil-balloon', 'leaf-sprite', 'cat-self', 'robot', 'bear-hood'])
def test_other_people(sid, kw):
    im, _ = STYLES[sid].render(Ctx(demo_spec(**kw)), 128)
    assert np.isfinite(im).all() and im[..., :3].std() > .03


def test_rendering_is_deterministic():
    a, b = (STYLES['storybook'].render(Ctx(demo_spec()), 128)[0] for _ in range(2))
    assert np.array_equal(a, b)


def test_skin_tone_is_respected():
    """The rendered face must keep the measured tone, for light and dark skin alike."""
    for tone in ('#5a3825', '#8d5a3b', '#c68a63', '#f0cdb0'):
        im, _ = STYLES['faceless'].render(Ctx(demo_spec(skin=tone)), 256)
        got = K.rgb2lab(im[150, 140, :3])
        assert abs(got[0] - K.lch(tone)[0]) < .03
