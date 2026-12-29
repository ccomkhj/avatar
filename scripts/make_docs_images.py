"""Draws the pictures in docs/ from invented people. Run: python scripts/make_docs_images.py"""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from avatarlab import load, rig
from avatarlab.demo import demo_spec
from avatarlab.dub import loop
from avatarlab.styles import Ctx

DOCS = Path(__file__).resolve().parents[1] / 'docs'


def glasses(color, thick, dark=False):
    return dict(color=color, thick=thick, dark=dark)


def beard(kind, strength, color):
    return dict(kind=kind, strength=strength, color=color)


PEOPLE = [
    dict(hair='long', skin='#e9bd9c', hair_color='#b5562a', brow_color='#7a3f22', cloth='#e0a93b', outfit='crew', accents=['#6a7fd0'], glasses=glasses('#4a2a1c', .8)),
    dict(skin='#6b432b', hair_color='#221a18', brow_color='#221a18', cloth='#d9583c', outfit='crew', accents=['#e0a030'], beard=beard('full', 1, '#2a1c18')),
    dict(hair='none', skin='#f0cdb0', brow_color='#8d8078', cloth='#53708f', accents=['#9a9a96'], glasses=glasses('#8a7440', .1), beard=beard('goatee', .9, '#a89f97')),
    dict(hair='long', skin='#54341f', hair_color='#1f1714', brow_color='#1f1714', cloth='#7a9a8c', outfit='vneck', accents=['#d0505a'], smile=1.),
    dict(skin='#d9a57e', hair_color='#8f8a84', brow_color='#6f6a66', cloth='#2f5f4a', accents=['#5a9e4a'], beard=beard('moustache', 1, '#8a847d')),
    dict(hair='long', skin='#c68a63', hair_color='#2a1f1c', cloth='#8c4a7a', outfit='crew', accents=['#c04a7a'], glasses=glasses('#1b1a1e', .8, True)),
    dict(skin='#e6b48f', hair_color='#c79a50', brow_color='#9a7640', cloth='#c9d6dc', outfit='crew', accents=['#3f8fc0'], beard=beard('full', .3, '#8a6238')),
    dict(skin='#c68a63', hair_color='#2a1f1c', cloth='#2f6f73', accents=['#5a9e4a']),
]


def main():
    DOCS.mkdir(exist_ok=True)
    story = load()['storybook']
    size, sheet = 360, Image.new('RGB', (4 * 360, 2 * 360))
    for i, who in enumerate(PEOPLE):
        im = (np.asarray(story.render(Ctx(demo_spec(**who)), 720)[0])[..., :3] * 255 + .5).astype('uint8')
        sheet.paste(Image.fromarray(im).resize((size, size), Image.LANCZOS), (i % 4 * size, i // 4 * size))
    sheet.save(DOCS / 'people.webp', quality=88, method=6)
    with tempfile.TemporaryDirectory() as tmp:
        rig.save(rig.build(story, Ctx(demo_spec(**PEOPLE[0]))), tmp)
        loop(tmp, 'storybook', DOCS / 'motion.webp')


if __name__ == '__main__':
    main()
