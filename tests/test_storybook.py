"""Nordic Storybook, the main style, follows the individual person."""
import numpy as np
from conftest import STYLES

from avatarlab import rig
from avatarlab.demo import demo_spec
from avatarlab.play import Puppet
from avatarlab.styles import Ctx

GLASSES, BEARD = dict(color='#3a2a22', thick=.6, dark=False), dict(kind='full', color='#3a2a22', strength=1.0)


def test_storybook_is_personal(tmp_path):
    draw = lambda **k: np.asarray(STYLES['storybook'].render(Ctx(demo_spec(**k)), 256)[0], float)[..., :3]
    base = draw()
    kinds = [dict(BEARD, kind=k) for k in ('moustache', 'goatee', 'full')]
    looks = [base, draw(glasses=GLASSES), draw(glasses=dict(GLASSES, dark=True)), *(draw(beard=b) for b in kinds),
             *(draw(accents=[a]) for a in ('#6a7fd0', '#5a9e4a', '#d0505a', '#999999'))]
    for i, a in enumerate(looks):
        for b in looks[:i]:
            assert (np.abs(a - b).max(-1) > .08).sum() > 60
    c = Ctx(demo_spec(glasses=dict(GLASSES, dark=True), beard=BEARD))          # still blinks and talks behind all that
    rig.save(rig.build(STYLES['storybook'], c, 384), tmp_path)
    p = Puppet(tmp_path, 'storybook')
    rest = p.frame()
    assert (np.abs(p.frame(blink=1) - rest).max(-1) > .1).sum() > 40
    assert (np.abs(p.frame('A') - rest).max(-1) > .1).sum() > 100
