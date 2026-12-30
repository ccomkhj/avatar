"""The command line."""
import numpy as np
import pytest
from conftest import STYLES
from PIL import Image

import avatarlab
from avatarlab import sdf
from avatarlab.cli import main
from avatarlab.demo import demo_spec


@pytest.fixture
def invented_photo(tmp_path, monkeypatch):
    """Skips the face models: whatever photo is given, the invented person is in it."""
    import importlib
    monkeypatch.setattr(importlib.import_module('avatarlab.analyze'), 'analyze',
                        lambda p: (demo_spec(glasses=dict(color='#222222', thick=.5, dark=False)), None))
    return str(tmp_path / 'me.jpg')


def test_cli_errors(tmp_path, capsys):
    assert main(['--list']) == 0
    assert 'enamel-pin' in capsys.readouterr().out
    assert main([str(tmp_path / 'missing.jpg'), '-o', str(tmp_path)]) == 1


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(['--version'])
    assert avatarlab.__version__ in capsys.readouterr().out


def test_default_is_one_storybook_avatar(tmp_path, invented_photo):
    out = tmp_path / 'out'
    assert main([invented_photo, '-o', str(out), '--circle']) == 0
    names = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
    assert {'storybook.png', 'storybook-circle.png', 'spec.json', 'index.html', 'avatar.js', 'rig/storybook.json'} <= names
    assert not any(s in n for n in names for s in STYLES if s != 'storybook')


def test_a_single_3d_style(tmp_path, invented_photo):
    before = sdf.DRAFT, sdf.THREADS
    assert main([invented_photo, '-o', str(tmp_path / 'out'), '-s', 'paper-cube', '--still', '--draft', '--size', '128']) == 0
    assert (tmp_path / 'out' / 'paper-cube.png').exists() and (sdf.DRAFT, sdf.THREADS) == before


def test_without_options_the_photo_decides(tmp_path, invented_photo):
    assert main([invented_photo, '-o', str(tmp_path), '--still', '--size', '64']) == 0
    spec = avatarlab.FaceSpec.load(tmp_path / 'spec.json')
    assert spec.glasses['thick'] == .5 and spec.beard == demo_spec().beard


def test_old_option_names(tmp_path, invented_photo):
    assert main([invented_photo, '-o', str(tmp_path), '--still', '--size', '64', '--no-glasses', '--no-beard']) == 0
    assert avatarlab.FaceSpec.load(tmp_path / 'spec.json').glasses == {}


def test_choosing_styles_glasses_and_beard(tmp_path, invented_photo):
    out = tmp_path / 'out'
    assert main([invented_photo, '-o', str(out), '--styles', 'soft-flat, storybook', '--still', '--glasses', 'none', '--beard', 'goatee', '--size', '128']) == 0
    assert {p.name for p in out.iterdir()} == {'soft-flat.png', 'soft-flat.svg', 'storybook.png', 'spec.json'}
    spec = avatarlab.FaceSpec.load(out / 'spec.json')
    assert spec.glasses == {} and spec.beard['kind'] == 'goatee'
    assert main([invented_photo, '-o', str(out), '--styles', 'nope']) == 1
    assert np.asarray(Image.open(out / 'storybook.png')).shape == (128, 128, 3)
