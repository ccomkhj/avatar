"""Lip sync, in Python and in the browser, and the dubbed video."""
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from conftest import STYLES

from avatarlab import lipsync, rig
from avatarlab.cli import main
from avatarlab.demo import demo_spec
from avatarlab.dub import blinks, parse_point
from avatarlab.styles import Ctx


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
    if not shutil.which('ffmpeg'):
        pytest.skip('needs ffmpeg')
    rig.save(rig.build(STYLES['soft-flat'], Ctx(demo_spec()), 256), tmp_path / 'rig')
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
