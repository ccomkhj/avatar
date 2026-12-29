"""avatarlab dub: a recording + one of your avatars -> a video that speaks it."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from .lipsync import RATE, cues, load_audio, text_cues
from .play import Puppet
from .rig import WAYS


def blinks(end, seed=1):
    """Natural-looking blink times: every 2.5 to 5.5 s, now and then a double."""
    r, t, out = np.random.default_rng(seed), 1.1, []
    while t < end:
        out.append(t)
        t += .33 if r.random() < .18 else r.uniform(2.5, 5.5)
    return out


def parse_point(s):
    """'right@1.5-3' -> ('right', 1.5, 3.0); 'up@2' holds for two seconds."""
    try:
        way, at = s.split('@')
        a, _, b = at.partition('-')
        a = float(a)
        b = float(b) if b else a + 2
        if way not in WAYS or b <= a or a < 0:
            raise ValueError
        return way, a, b
    except ValueError:
        raise argparse.ArgumentTypeError(f'"{s}" should look like right@1.5-3 (one of {", ".join(WAYS)}, then seconds)') from None


def frames(pup, track, end, points=(), fps=30, seed=1):
    """Yield float RGB frames."""
    bl, i, memo = blinks(end, seed), 0, {}
    for k in range(int(np.ceil(end * fps))):
        t = k / fps
        while i + 1 < len(track) and track[i + 1][0] <= t:
            i += 1
        since, now, prev = t - track[i][0], track[i][1], track[i - 1][1] if i else 'rest'
        mix = 1 if fps < 45 else min((since + .5 / fps) / .055, 1)     # at film speed a clean cut looks better than a ghost
        d = min([t - b for b in bl if b <= t], default=9)
        blink = 0.0 if d >= .15 else min(1, d / .03 + .4, (.15 - d) / .03 + .2)
        way, up, poke = None, 0.0, 0.0
        for w, a, b in points:
            if a <= t < b + .33:
                way, up = w, min((t - a) / .52, 1) if t < b else 1 - (t - b) / .33
                s = t - a - .52
                poke = np.sin(s / .9 * 4 * np.pi) if 0 < s < .9 and t < b else 0.0
        key = (now, prev if mix < 1 else None, round(mix, 2), round(blink, 2), way, round(up, 3), round(poke, 2))
        if key not in memo:
            if len(memo) > 60:
                memo.clear()
            memo[key] = pup.frame(now, prev if mix < 1 else None, mix, blink, way, up, poke)
        yield memo[key]


def video(folder, sid, sound, dest, points=(), fps=30, seed=1):
    pup, x = Puppet(folder, sid), load_audio(sound)
    end = len(x) / RATE + .25
    n = pup.m['size']
    codec = ['-c:v', 'libvpx-vp9', '-b:v', '0', '-crf', '32', '-row-mt', '1', '-c:a', 'libopus'] if Path(dest).suffix == '.webm' else \
        ['-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart']
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{n}x{n}', '-r', str(fps), '-i', '-', '-i', str(sound),
                          '-map', '0:v', '-map', '1:a:0', *codec, '-pix_fmt', 'yuv420p', str(dest)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames(pup, cues(x), end, points, fps, seed):
            p.stdin.write((np.clip(f, 0, 1) * 255 + .5).astype(np.uint8).tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode(errors='replace')
    if p.wait():
        raise ValueError(f'ffmpeg could not write {dest}: {err.strip()[-300:]}')
    return end


def loop(folder, sid, dest, size=512, fps=16):
    """A short looping WebP that shows all three motions."""
    from PIL import Image
    pup = Puppet(folder, sid)
    fr = [Image.fromarray((np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)).resize((size, size), Image.LANCZOS)
          for f in frames(pup, [(0, 'rest')] + [(t + .5, s) for t, s in text_cues('hello, look over there!')], 4.4, [('upright', 1.5, 3.6)], fps)]
    fr[0].save(dest, save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0, quality=80, method=3)


def main(argv=None):
    ap = argparse.ArgumentParser('avatarlab dub', description='Make one of your avatars speak a recording. Any language; nothing leaves this machine.')
    ap.add_argument('folder', help='the output folder of an earlier avatarlab run')
    ap.add_argument('style', help='style id, e.g. soft-flat')
    ap.add_argument('sound', help='voice recording: any audio or video file ffmpeg can read')
    ap.add_argument('-o', '--out', help='.mp4 or .webm (default: STYLE.mp4)')
    ap.add_argument('-p', '--point', action='append', type=parse_point, default=[], metavar='WAY@FROM-TO', help=f'point while speaking, e.g. right@1.5-3; repeatable. Ways: {", ".join(WAYS)}')
    ap.add_argument('--fps', type=int, default=30)
    a = ap.parse_args(argv)
    d = Path(a.folder)
    d = d / 'rig' if (d / 'rig').is_dir() else d
    if not (d / f'{a.style}.json').exists():
        have = sorted(f.stem for f in d.glob('*.json') if (d / f'{f.stem}-parts.webp').exists())
        print(f'error: no moving avatar "{a.style}" in {a.folder}' + (f'. There are: {", ".join(have)}' if have else '. Run avatarlab photo.jpg first.'), file=sys.stderr)
        return 1
    if not Path(a.sound).exists():
        print(f'error: no such file: {a.sound}', file=sys.stderr)
        return 1
    out = Path(a.out or f'{a.style}.mp4')
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        s = video(d, a.style, a.sound, out, a.point, a.fps)
    except ValueError as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    print(f'{s:.1f} s of video -> {out}')
    return 0
