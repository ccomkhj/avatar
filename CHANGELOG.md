# Changelog

## 1.1.0

- Licensed under Apache 2.0.
- New glasses and beard models, fitted on openly licensed photos instead of a research-only set. Fewer beards are wrongly added.
- `--glasses` and `--beard` let you choose the kind yourself. They replace `--no-glasses` and `--no-beard`, which still work.
- Fixed: with a `--size` larger than 768 that is not 1024, the moving parts of some styles failed.
- Two videos in the README, and their sources in `demos/`.

## 1.0.0

- **Nordic Storybook is the main style.** `avatarlab photo.jpg` now makes only that one, in seconds; use `--styles all` for all 45.
- Storybook avatars follow the person: glasses, sunglasses, beards, eye size, nose, smile, head shape, and a plant that matches the background.
- `--no-glasses`, `--no-beard` and `--version`.
- Hair of people in the background is no longer attached to the head.
- The page for a single avatar shows just that avatar, and the big picture is no longer squashed in low windows.
- Face models are kept in `~/.cache/avatarlab` instead of inside the package.
- Standard layout (`src/`), documentation, and automatic checks.

## 0.2.0

- Every avatar blinks, talks (six mouth shapes) and points.
- `avatarlab dub` makes a talking video from a recording.

## 0.1.0

- One photo to 45 avatar styles.
