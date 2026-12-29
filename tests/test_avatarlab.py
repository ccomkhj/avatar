import json
import numpy as np
import pytest
from PIL import Image

from avatarlab import FaceSpec, NoFace, color as K, geom as G, load, sdf
from avatarlab.cli import main
from avatarlab.demo import demo_spec
from avatarlab.styles import Ctx
from avatarlab import lipsync, rig
from avatarlab.arms import sprite
from avatarlab.dub import blinks, parse_point
from avatarlab.figure import VISEMES
from avatarlab.play import Puppet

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


@pytest.mark.parametrize('sid', DRAWN)
def test_blinks_talks_and_points(sid, tmp_path):
    """The promise: every avatar does all three, and the puppet matches the real drawing."""
    ctx = Ctx(demo_spec())
    rig.save(rig.build(REG[sid], ctx, 384), tmp_path)
    p = Puppet(tmp_path, sid)
    rest = p.frame()
    shut = p.frame(blink=1)
    d = np.abs(shut - rest).max(-1) > .05
    assert 0 < d.mean() < .10 and p.cells['blink'].shape[0] < 200
    said = {v: p.frame(v) for v in VISEMES}
    for v, im in said.items():
        assert (np.abs(im - rest).max(-1) > .05).any(), f'{v} looks like the resting mouth'
    assert (np.abs(said['A'] - said['M']).max(-1) > .05).sum() > 60    # open and closed differ clearly
    both = np.abs(p.frame('A', blink=1) - rest).max(-1)                # and they do not overwrite each other
    assert np.allclose(both, np.maximum(np.abs(said['A'] - rest).max(-1), np.abs(shut - rest).max(-1)), atol=1e-4)
    true = rig._flat(rig._fit(REG[sid].render(Ctx(ctx.spec, blink=True))[0], 384))
    left = np.abs(shut - true).max(-1) * (np.abs(true - rest).max(-1) > .3)
    if sid not in ('mosaic', 'gouache', 'watercolour'):                # there every tile or stroke shifts a little
        assert (left > .3).mean() < .0004, 'part of the open eye shows during a blink'
    assert set(p.m['arm']['ways']) == set(rig.WAYS)
    y, x = np.mgrid[0:384, 0:384]
    for way in rig.WAYS:
        moved = np.abs(p.frame(way=way) - rest).max(-1) > .08
        assert .01 < moved.mean() < .40, way
        arm = np.zeros_like(rest)
        p._arm(arm, p.m['arm']['ways'][way], 1, 0)
        arm = arm.max(-1) > .02
        cx = x[arm & (y <= np.percentile(y[arm], 12))].mean()          # the fingertip is the highest part
        assert cx < 192 if 'left' in way else cx > 192 if 'right' in way else True


@pytest.mark.parametrize('sid', [s for s in REG if REG[s].source == 'photo'])
def test_photo_styles_have_an_arm(sid):
    a = sprite(Ctx(demo_spec()), sid)[..., 3]
    assert .03 < (a > .5).mean() < .2


def tone(f0, bands, sec=.4):
    """A crude voice: harmonics of f0, loud near the given resonances."""
    t = np.arange(int(sec * lipsync.RATE)) / lipsync.RATE
    return sum(np.sin(2 * np.pi * f0 * k * t) * sum(np.exp(-((f0 * k - b) / 110) ** 2) * g for b, g in bands) for k in range(1, 40)).astype(np.float32) * .1


def test_lip_sync():
    r, gap = np.random.default_rng(0), np.zeros(8000, np.float32)
    hiss = np.diff(r.normal(size=6401)).astype(np.float32) * .1
    ah, ee = tone(130, [(760, 1), (1250, .6)]), tone(130, [(300, 1), (2300, .5), (3000, .3)])
    c = lipsync.cues(np.concatenate([gap, ah, gap, hiss, gap, ee, gap]))
    at = lambda t: [s for q, s in c if q <= t][-1]
    assert [at(.25), at(1.15)] == ['rest', 'rest'] and c[-1][1] == 'rest'
    assert at(.7) in 'AO' and at(1.6) == 'S' and at(2.5) == 'E'
    assert lipsync.cues(np.zeros(9000, np.float32)) == [(0.0, 'rest')]
    assert {s for _, s in lipsync.text_cues('Mama, so!')} >= {'M', 'A', 'S', 'O', 'rest'}
    assert {'A', 'M'} <= {s for _, s in lipsync.text_cues('감')}


def test_browser_player_agrees_with_python(tmp_path):
    import shutil, subprocess
    from pathlib import Path
    if not shutil.which('node'):
        pytest.skip('needs node')
    x = np.concatenate([tone(120, [(700, 1), (1200, .6)]), np.zeros(9000, np.float32), tone(180, [(320, 1), (2400, .5)])])
    x.tofile(tmp_path / 'x.f32')
    js = Path(lipsync.__file__).parent / 'player' / 'avatar.js'
    code = f"const A=require({str(js)!r}),b=require('fs').readFileSync({str(tmp_path / 'x.f32')!r});console.log(JSON.stringify([A.cues(new Float32Array(b.buffer,b.byteOffset,b.length/4)),A.textCues('Hello, 안녕 42!')]))"
    a, t = json.loads(subprocess.run(['node', '-e', code], capture_output=True, text=True, check=True).stdout)
    for js_c, py_c in ((a, lipsync.cues(x)), (t, lipsync.text_cues('Hello, 안녕 42!'))):
        assert [s for _, s in js_c] == [s for _, s in py_c]
        assert np.allclose([q for q, _ in js_c], [q for q, _ in py_c], atol=.002)


def test_dub_video(tmp_path, capsys):
    import shutil, subprocess, wave
    if not shutil.which('ffmpeg'):
        pytest.skip('needs ffmpeg')
    rig.save(rig.build(REG['soft-flat'], Ctx(demo_spec()), 256), tmp_path / 'rig')
    with wave.open(str(tmp_path / 'v.wav'), 'wb') as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.concatenate([tone(120, [(700, 1), (1200, .6)], .8), np.zeros(4000)]) * 20000).astype('<i2').tobytes())
    out = tmp_path / 'talk.mp4'
    assert main(['dub', str(tmp_path), 'soft-flat', str(tmp_path / 'v.wav'), '-o', str(out), '-p', 'right@0.2-1', '--fps', '12']) == 0
    info = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', str(out)], capture_output=True, text=True).stdout
    assert 'video' in info and 'audio' in info
    assert main(['dub', str(tmp_path), 'nope', str(tmp_path / 'v.wav')]) == 1 and 'soft-flat' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(['dub', str(tmp_path), 'soft-flat', 'v.wav', '-p', 'sideways@1'])


def test_timing():
    assert parse_point('up@2') == ('up', 2.0, 4.0)
    b = blinks(60)
    assert 12 < len(b) < 30 and b == blinks(60)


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


GLASSES, BEARD = dict(color='#3a2a22', thick=.6, dark=False), dict(kind='full', color='#3a2a22', strength=1.0)


def test_storybook_is_personal(tmp_path):
    draw = lambda **k: np.asarray(REG['storybook'].render(Ctx(demo_spec(**k)), 256)[0], float)[..., :3]
    base = draw()
    kinds = [dict(BEARD, kind=k) for k in ('moustache', 'goatee', 'full')]
    looks = [base, draw(glasses=GLASSES), draw(glasses=dict(GLASSES, dark=True)), *(draw(beard=b) for b in kinds),
             *(draw(accents=[a]) for a in ('#6a7fd0', '#5a9e4a', '#d0505a', '#999999'))]
    for i, a in enumerate(looks):
        for b in looks[:i]:
            assert (np.abs(a - b).max(-1) > .08).sum() > 60
    c = Ctx(demo_spec(glasses=dict(GLASSES, dark=True), beard=BEARD))          # still blinks and talks behind all that
    rig.save(rig.build(REG['storybook'], c, 384), tmp_path)
    p = Puppet(tmp_path, 'storybook')
    rest = p.frame()
    assert (np.abs(p.frame(blink=1) - rest).max(-1) > .1).sum() > 40
    assert (np.abs(p.frame('A') - rest).max(-1) > .1).sum() > 100


def test_nothing_is_invented_on_a_plain_face():
    from avatarlab import extras
    r = np.random.default_rng(0)
    lm = np.c_[r.uniform(300, 700, (478, 2)), np.zeros(478)]
    lm[[33, 133, 160, 144, 158, 153], :2], lm[[263, 362, 387, 373, 385, 380], :2] = (420, 440), (600, 440)
    assert extras.find(np.full((1024, 1024, 3), (.8, .62, .5), np.float32), lm) == ({}, {})


def test_photo_without_face(tmp_path):
    from avatarlab import analyze
    Image.new('RGB', (320, 320), '#88aacc').save(tmp_path / 'sky.png')
    try:
        with pytest.raises(NoFace):
            analyze(tmp_path / 'sky.png')
    except OSError:
        pytest.skip('face models not available offline')
