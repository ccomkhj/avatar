"""Writes the mouth cues of the presenter and the sound bars of the page from the narration in audio/.

    python demos/avatar-3d/make_cues.py        (after the voice was made, before the page is folded)
"""
import json
from pathlib import Path

import numpy as np

from avatarlab import lipsync

HERE = Path(__file__).resolve().parent
cues = {}
for f in sorted((HERE / 'audio').glob('*.wav')):
    cues[f.stem] = [[round(float(t), 3), m] for t, m in lipsync.cues(lipsync.load_audio(f))]
x = np.abs(lipsync.load_audio(HERE / 'audio' / 'talk.wav'))
bars = np.array([np.sqrt((b ** 2).mean()) for b in np.array_split(x, 46)])
(HERE / 'page' / 'src' / 'cues.js').write_text(f'window.HOST = {json.dumps(dict(bars=[round(float(b), 3) for b in bars / bars.max()], cues=cues))};\n')
print({k: len(v) for k, v in cues.items()})
