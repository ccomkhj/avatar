"""Writes demo.json: what the voice says, and what is clicked at which words."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = f'file://{HERE}/me/index.html#storybook'


def do(kind, target, at, find):
    return dict(type=kind, target=target, at=at, **(dict(files=['my-voice.wav']) if kind == 'upload' else {}), find=find)      # `find` is for record.mjs


SCENES = [
    ('page', 'The page you get', 'This is the page avatarlab writes for you. It opens in any browser. The avatar in it is already awake: it blinks by itself.',
     [do('point', 'the big avatar', 'the avatar in it', '#big')]),
    ('talk', 'Talk', 'Press Talk, and it speaks. Everybody else joins in, like a choir that never had to rehearse. Now give it your own recording, and it follows that one. This is my voice, so it is saying what I say.',
     [do('click', 'the Talk button', 'Press Talk', '#talk'), do('upload', 'the Use my recording button', 'give it your own', 'label:has(#file)')]),
    ('point', 'Point', 'The arrows move the arm. It can point to the left, at your first idea, then point up at the chart, and then to the right, at whatever people should read next.',
     [do('click', 'the Point left button', 'to the left', '[data-way=left]'), do('click', 'the Point up button', 'point up at', '[data-way=up]'),
      do('click', 'the Point right button', 'to the right', '[data-way=right]')]),
    ('style', 'Another style', 'Ask for more styles, and you choose between them here. This is clay, with thumbprints. And this is crochet, and nobody had to count the stitches. The person stays the same, and so do the moves.',
     [do('click', 'the Clay Bust tile', 'This is clay', '[data-go=clay]'), do('click', 'the Crochet Doll tile', 'this is crochet', '[data-go=amigurumi]')]),
    ('use', 'Take it with you', 'It also has to work small. On white and on black, because that is how chats show it. When you like it, copy the folder into your own page.',
     [do('click', 'the Nordic Storybook tile', 'It also has to', '[data-go=storybook]'), do('point', 'the small round pictures', 'on white and on black', '.use')]),
]
SEEN = dict(page='Use my recording', talk='Playing my-voice.wav', point='Blink', style='Crochet Doll', use='Nordic Storybook')

if __name__ == '__main__':
    spec = dict(title='avatarlab: the page you get', product='avatarlab', audience='someone who has just made an avatar', purpose='feature-announcement',
                outcome='They can talk, point and switch styles on the page, and take it with them', target_duration_s=48, viewport=dict(width=1920, height=1080),
                voice=dict(backend='kokoro', voice='af_heart', pronounce={'avatarlab': 'avatar lab'}),
                scenes=[dict(id=i, title=t, url=URL, narration=n, actions=[{k: v for k, v in a.items() if k != 'find'} for a in acts],
                             expected_outcomes=[dict(type='visible_text', text=SEEN[i])]) for i, t, n, acts in SCENES])
    (HERE / 'demo.json').write_text(json.dumps(spec, indent=1, ensure_ascii=False) + '\n')
    if (HERE / 'audio' / 'durations.json').exists():      # the voice is there: say when each step is due
        sys.path.insert(0, os.environ['PRODUCT_DEMO'] + '/scripts')
        from narration import Narration
        long = json.loads((HERE / 'audio' / 'durations.json').read_text())
        clicks = [dict(id=i, seconds=long[i], steps=[dict(find=a['find'], type=a['type'], at=round(t * long[i], 3))
                                                     for a, t in zip(acts, Narration(n).phrase_shares([a['at'] for a in acts]))]) for i, _, n, acts in SCENES]
        (HERE / 'clicks.json').write_text(json.dumps(clicks, indent=1) + '\n')
