"""Shared by all tests. The face is invented (`avatarlab.demo`): no real person's photo is needed."""
import pytest

from avatarlab import load, sdf

sdf.DRAFT = True                       # rough 3D is enough to test with
STYLES = load()
SLOW = {'vinyl', 'amigurumi', 'clay', 'peg-doll', 'foil-balloon', 'paper-cube', 'icing', 'pencil', 'watercolour', 'embroidery', 'neon'}


def drawn_styles():
    """Ids of all styles that need no photo, the slow ones marked."""
    return [pytest.param(s, marks=pytest.mark.slow if s in SLOW else ()) for s in STYLES if STYLES[s].source == 'spec']


@pytest.fixture
def styles():
    return STYLES
