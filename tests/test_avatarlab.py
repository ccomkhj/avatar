import json
import numpy as np
import pytest
from PIL import Image

from avatarlab import FaceSpec, NoFace, color as K, geom as G, load, sdf
from avatarlab.cli import main
from avatarlab.demo import demo_spec
from avatarlab.styles import Ctx

sdf.DRAFT = True
REG = load()
DRAWN = [s for s in REG if REG[s].source == 'spec']


def test_catalogue():
    assert len(REG) >= 30
    assert len({s.name for s in REG.values()}) == len(REG)


@pytest.mark.parametrize('sid', DRAWN)
def test_style_renders_a_visible_figure(sid):
    im, svg = REG[sid].render(Ctx(demo_spec()), 256)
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
    im, _ = REG[sid].render(Ctx(demo_spec(**kw)), 128)
    assert np.isfinite(im).all() and im[..., :3].std() > .03


@pytest.mark.parametrize('sid', ['soft-flat', 'chibi', 'vinyl', 'robot'])
def test_blink_only_changes_the_eyes(sid):
    a, b = (REG[sid].render(Ctx(demo_spec(), None, v), 256)[0][..., :3] for v in (False, True))
    changed = (np.abs(a - b).max(-1) > .05).mean()
    assert 0 < changed < .08


def test_rendering_is_deterministic():
    a, b = (REG['storybook'].render(Ctx(demo_spec()), 128)[0] for _ in range(2))
    assert np.array_equal(a, b)


def test_skin_tone_is_respected():
    """The rendered face must keep the measured tone, for light and dark skin alike."""
    for tone in ('#5a3825', '#8d5a3b', '#c68a63', '#f0cdb0'):
        im, _ = REG['faceless'].render(Ctx(demo_spec(skin=tone)), 256)
        got = K.rgb2lab(im[150, 140, :3])
        assert abs(got[0] - K.lch(tone)[0]) < .03


def test_spec_round_trip(tmp_path):
    s = demo_spec()
    s.save(tmp_path / 's.json')
    assert json.dumps(FaceSpec.load(tmp_path / 's.json').hair) == json.dumps(s.hair)


def test_colour_round_trip():
    for h in ('#000000', '#ffffff', '#d39672', '#be1144', '#2c2c39'):
        assert K.from_lch(*K.lch(h)) == h


def test_geometry():
    c = G.ellipse(0, 0, 10, n=200)
    assert abs(abs(G.area(c)) - np.pi * 100) < 1
    assert len(G.resample(c, 50, True)) == 50


def test_raymarcher_sphere():
    im = sdf.render(lambda p: (sdf.sphere(p, (0, 0, 0), 1.0), np.zeros(len(p), np.int16)), [dict(color='#ff0000')], 64, bg=('#0000ff', '#0000ff'), threads=1)
    assert im[32, 32, 0] > .5 > im[32, 32, 2] and im[2, 2, 2] > .9


def test_cli_errors(tmp_path, capsys):
    assert main(['--list']) == 0
    assert 'enamel-pin' in capsys.readouterr().out
    assert main([str(tmp_path / 'missing.jpg'), '-o', str(tmp_path)]) == 1


def test_photo_without_face(tmp_path):
    from avatarlab import analyze
    Image.new('RGB', (320, 320), '#88aacc').save(tmp_path / 'sky.png')
    try:
        with pytest.raises(NoFace):
            analyze(tmp_path / 'sky.png')
    except OSError:
        pytest.skip('face models not available offline')
