# avatarlab, in 3D: how an avatar is made

**Audience:** someone who opens the repository for the first time. **Outcome:** they know what comes out, what their photo decides, how it talks and points, and how to try it.

## Claims and their proof

| Claim | Proof |
|---|---|
| One photo in, an avatar out, on your own computer, no image generator | `src/avatarlab/analyze.py` measures, `styles/` draws; README |
| The storybook avatar is seven layers | `make_assets.py` cuts the real drawing of `styles/character.py` where one part ends and the next begins |
| The photo decides the outline of head and hair and the colours | `FaceSpec`: `contour`, `hair`, `skin`, `hair_color`, `cloth` |
| Six mouth shapes, chosen from loudness and tone of the sound | `lipsync.py`; right vowel shape 77 % of the time on synthetic voices it was not tuned on |
| It blinks, and points in five directions | `rig.py`, `player/avatar.js` |
| 45 styles, storybook is the default | `docs/styles.md` |

**Against it:** a dim photo gives darker skin than the person has; no hats, no curls; glasses and beards are sometimes wrong.
Everyone in the video is invented, and so is the presenter: they are drawn with avatarlab and lip-synced with its own `lipsync.py`.

## Storyboard

| Scene | Claim | Exhibit | Reveal | Ends in |
|---|---|---|---|---|
| hello | One photo in, an avatar out | the finished avatar | | step=0 |
| layers | It is seven layers | the drawing pulled apart | Take it apart | step=1 |
| photo | Your photo decides each layer | measured outline and colours, then other people | Hair, then Another person | step=3 |
| talk | Sound picks one of six mouths | the six mouths and the sound of this very sentence | Let it talk | step=4 |
| move | It blinks and points | closed eyes and the arm | Let it move | step=5 |
| styles | 45 styles | fifteen of them | Other styles | step=6 |
| end | You get files, and it is free; use a bright photo | the finished avatar, then the commands | Back to paper, then Try it | step=8 |
