"""avatarlab: one photo in, a personal 2D avatar out that blinks, talks and points. Fully local."""
from .analyze import FaceSpec, NoFace, analyze
from .styles import REGISTRY, Ctx, load

__version__ = '1.0.0'
__all__ = ['FaceSpec', 'NoFace', 'analyze', 'REGISTRY', 'Ctx', 'load', 'render']


def render(photo_path, style_id, size=1024, blink=False):
    """Convenience: photo path + style id -> (RGB(A) float array, svg text or None)."""
    spec, photo = analyze(photo_path)
    return load()[style_id].render(Ctx(spec, photo, blink), size)
