"""Every avatar blinks, talks and points."""
import json

import numpy as np
import pytest
from conftest import STYLES, drawn_styles

from avatarlab import cli, rig
from avatarlab.arms import sprite
from avatarlab.demo import demo_spec
from avatarlab.figure import VISEMES
from avatarlab.play import Puppet
from avatarlab.styles import Ctx


@pytest.mark.parametrize('sid', drawn_styles())
def test_blinks_talks_and_points(sid, tmp_path):
    """The promise: every avatar does all three, and the puppet matches the real drawing."""
    ctx = Ctx(demo_spec())
    rig.save(rig.build(STYLES[sid], ctx, 384), tmp_path)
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
    true = rig._flat(rig._fit(STYLES[sid].render(Ctx(ctx.spec, blink=True))[0], 384))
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


@pytest.mark.parametrize('sid', [s for s in STYLES if STYLES[s].source == 'photo'])
def test_photo_styles_have_an_arm(sid):
    a = sprite(Ctx(demo_spec()), sid)[..., 3]
    assert .03 < (a > .5).mean() < .2


def test_another_picture_size_still_moves(tmp_path):
    """The finished picture is only a reference for the poses if it was drawn at the same size."""
    cli._init(demo_spec(), None, False)
    cli._job('ink-doodle', tmp_path, 768, False, False, True)
    meta = json.loads((tmp_path / 'rig' / 'ink-doodle.json').read_text())
    assert 'blink' in meta and 'mouth' in meta
