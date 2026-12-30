"""Reading a photo, and saying so when that is impossible."""
import json

import numpy as np
import pytest
from PIL import Image

from avatarlab import FaceSpec, NoFace, analyze, extras
from avatarlab.demo import demo_spec


def test_nothing_is_invented_on_a_plain_face():
    r = np.random.default_rng(0)
    lm = np.c_[r.uniform(300, 700, (478, 2)), np.zeros(478)]
    lm[[33, 133, 160, 144, 158, 153], :2], lm[[263, 362, 387, 373, 385, 380], :2] = (420, 440), (600, 440)
    assert extras.find(np.full((1024, 1024, 3), (.8, .62, .5), np.float32), lm) == ({}, {})


def test_photo_without_face(tmp_path):
    Image.new('RGB', (320, 320), '#88aacc').save(tmp_path / 'sky.png')
    try:
        with pytest.raises(NoFace):
            analyze(tmp_path / 'sky.png')
    except OSError:
        pytest.skip('face models not available offline')


def test_spec_round_trip(tmp_path):
    s = demo_spec()
    s.save(tmp_path / 's.json')
    assert json.dumps(FaceSpec.load(tmp_path / 's.json').hair) == json.dumps(s.hair)


@pytest.mark.parametrize('glasses', extras.GLASSES[1:])
@pytest.mark.parametrize('beard', extras.BEARDS[1:])
def test_choosing_glasses_and_beard_yourself(glasses, beard):
    spec = demo_spec()
    extras.choose(spec, glasses, beard)
    assert bool(spec.glasses) == (glasses != 'none') and spec.glasses.get('dark', False) == (glasses == 'sun')
    assert spec.beard.get('kind') in ((None,) if beard == 'none' else extras.KINDS[:3])
    with pytest.raises(ValueError):
        extras.choose(spec, 'monocle', 'auto')
