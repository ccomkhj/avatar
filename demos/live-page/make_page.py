"""Writes the page that `avatarlab` makes, for an invented person instead of a photo.

    python demos/live-page/make_page.py
"""
import importlib
import sys
from pathlib import Path

from avatarlab import cli
from avatarlab.demo import demo_spec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from make_docs_images import PEOPLE  # noqa: E402

STYLES = ['soft-flat', 'storybook', 'ink-doodle', 'paper-cut', 'clay', 'amigurumi', 'pop-art', 'pixel', 'neon', 'watercolour', 'stained-glass', 'robot']

if __name__ == '__main__':
    importlib.import_module('avatarlab.analyze').analyze = lambda path: (demo_spec(**PEOPLE[0]), None)
    cli.build('invented', HERE / 'me', STYLES)
