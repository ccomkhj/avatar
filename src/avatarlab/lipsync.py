"""Mouth shapes from sound. No speech recognition: only loudness and colour of the
sound, so it works in any language. player/avatar.js does exactly the same."""
from __future__ import annotations

import subprocess

import numpy as np

SHAPES = 'MSEAOU'
RATE, WIN, HOP = 16000, 512, 160                          # 32 ms windows every 10 ms


def load_audio(path):
    """Any audio or video file ffmpeg can read -> mono float at 16 kHz."""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'], capture_output=True)
    if r.returncode or not r.stdout:
        raise ValueError(f'could not read audio from {path}: {r.stderr.decode(errors="replace").strip()[-200:]}')
    return np.frombuffer(r.stdout, np.float32)


# 13 overlapping bands, evenly spaced in pitch, and what each says about the vowel.
# Fitted on 18 synthetic voices in three languages (last number = bias); on a voice
# it has not heard it names 77 % of vowels right, and most misses are near misses.
EDGES = np.geomspace(180, 5200, 15)
VOWELS = dict(
    A=(0.09, 0.21, -0.57, -0.61, -0.09, 0.1, 0.18, 0.28, 0.21, -0.3, -0.25, -0.24, -0.1, 0.89),
    E=(0.23, -0.05, -0.09, 0.04, 0.2, 0.04, -0.1, -0.67, 0.14, 0.17, 0.47, 0.53, -0.22, -0.12),
    O=(-0.1, -0.24, 0.14, 0.35, 0.2, 0.02, 0.02, 0.19, -0.19, 0.03, -0.17, 0.0, 0.0, -0.57),
    U=(-0.22, 0.07, 0.52, 0.22, -0.31, -0.16, -0.1, 0.19, -0.15, 0.11, -0.04, -0.3, 0.32, -0.19))


def features(x):
    """-> level in dB, hiss (0..1) and band shape, one row per 10 ms."""
    x = np.append(np.asarray(x, np.float32), np.zeros(WIN, np.float32))
    n = (len(x) - WIN) // HOP + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
    f = np.arange(WIN // 2 + 1) * RATE / WIN
    bank = np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(EDGES, EDGES[1:], EDGES[2:])])
    bank /= bank.sum(1, keepdims=True)
    out = []
    for a in range(0, n, 4096):                           # long recordings in slices
        P = np.abs(np.fft.rfft(fr[a:a + 4096] * np.hanning(WIN), axis=1)) ** 2
        tot = P[:, f > 90].sum(1) + 1e-9
        B = np.log(P @ bank.T + 1e-9)
        out.append(np.c_[10 * np.log10(tot), P[:, f > 3400].sum(1) / tot, B - B.mean(1, keepdims=True)])
    return np.concatenate(out)


def classify(q):
    """One letter per row: M closed, S teeth, E wide, A open, O round, U small round."""
    db, hiss = q[:, 0], q[:, 1]
    w = np.array(list(VOWELS.values()))
    v = np.array(list(VOWELS))[(q[:, 2:] @ w[:, :-1].T + w[:, -1]).argmax(1)]
    top = np.percentile(db, 95)
    v[(v == 'A') & (db < top - 13)] = 'E'                 # a quiet "a" does not open wide
    v[hiss > .42] = 'S'
    v[(db < top - 21) & ((hiss < .42) | (db < top - 32))] = 'M'
    return v


def cues(x, hold=.07):
    """-> [(time, shape)], where 'rest' is the usual smile between sentences."""
    x = np.asarray(x, np.float32)
    if len(x) < WIN or np.abs(x).max() < 1e-3:
        return [(0.0, 'rest')]
    q = np.pad(features(x), ((1, 1), (0, 0)), 'edge')
    v = classify((q[:-2] + q[1:-1] + q[2:]) / 3)
    dt, step = HOP / RATE, max(int(round(hold * RATE / HOP)), 1)
    out = []
    for i in range(0, len(v), step):                      # one steady shape per beat
        w = v[i:i + step]
        cnt = [(w == q).sum() for q in SHAPES]
        s = 'M' if cnt[0] * 2 >= len(w) else SHAPES[int(np.argmax(cnt))]
        if not out or out[-1][1] != s:
            out.append((round(i * dt, 3), s))
    end = len(x) / RATE
    res = []
    for j, (t, s) in enumerate(out):                      # long silences go back to the smile
        n = out[j + 1][0] if j + 1 < len(out) else end + 1
        res.append((t, 'rest' if s == 'M' and (n - t > .38 or t == 0) else s))
    if res[-1][1] != 'rest':
        res.append((round(end, 3), 'rest'))
    return res


LETTERS = {**dict.fromkeys('mbp', 'M'), **dict.fromkeys('szxcjtdnlrkghvfß', 'S'), **dict.fromkeys('eiy', 'E'), **dict.fromkeys('a', 'A'), **dict.fromkeys('oq', 'O'), **dict.fromkeys('uw', 'U')}
HANGUL = 'AEAEOEOEOAEOOUOEOUUEE'                          # one shape per medial vowel


def text_cues(text, rate=.078):
    """A plausible mouth for written text, when there is no sound (yet)."""
    import unicodedata
    out, t = [], 0.0

    def put(s, d):
        nonlocal t
        if not out or out[-1][1] != s:
            out.append((round(t, 3), s))
        t += d
    for ch in text.lower():
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            i = o - 0xAC00
            if i // 588 in (6, 7, 8, 17):
                put('M', rate * .6)
            put(HANGUL[i // 28 % 21], rate * 1.7)
            if i % 28 in (16, 17, 18):
                put('M', rate * .7)
            continue
        b = unicodedata.normalize('NFD', ch)[0]
        if b in LETTERS:
            put(LETTERS[b], rate)
        elif ch in '.!?\n。！？':
            put('rest', rate * 5)
        elif ch in ',;:–—、，':
            put('M', rate * 3)
        elif ch.isspace():
            t += rate * .4
        elif ch.isalpha():                                # other scripts: keep the mouth lively
            put('AEOEAU'[o % 6], rate * 1.6)
        elif ch.isdigit():
            put('E', rate * 1.5)
            put('A', rate * 1.5)
    out.append((round(t, 3), 'rest'))
    return out
