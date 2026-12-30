"""Photo -> FaceSpec. All measurement happens here, on-device.

Everything is expressed in *face units*: the origin sits midway between the
eyes, x grows to the right of the picture, y grows downwards and 1.0 is half
the width of the face at the cheekbones. Styles never see pixels, only numbers,
so they are free to change proportions.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import color as K
from . import extras
from . import geom as G

MODELS = {
    'face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    'selfie_multiclass_256x256.tflite': 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
}
N, U, OX, OY = 1024, 190.0, 512.0, 440.0  # aligned crop: size, px per face unit, eye-mid position
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYE = {'L': dict(out=33, inn=133, top=[246, 161, 160, 159, 158, 157, 173], bot=[7, 163, 144, 145, 153, 154, 155], iris=468,
                 brow_up=[70, 63, 105, 66, 107], brow_lo=[46, 53, 52, 65, 55]),
       'R': dict(out=263, inn=362, top=[466, 388, 387, 386, 385, 384, 398], bot=[249, 390, 373, 374, 380, 381, 382], iris=473,
                 brow_up=[300, 293, 334, 296, 336], brow_lo=[276, 283, 282, 295, 285])}
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIP_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
SKULL_TOP = -1.42


class NoFace(ValueError):
    pass


@dataclass
class FaceSpec:
    contour: list        # symmetric face outline, polar radii around (0, PY), 180 samples
    chin: float
    eyes: dict           # per side: x, y, w, h, tilt
    brows: dict          # per side: centre line (5 points, outer -> inner) and thickness
    nose: dict           # y, w
    mouth: dict          # y, w, smile, open, teeth
    ears: dict           # per side: top, bottom, out (0 = hidden)
    hair: list           # list of outlines (may be empty)
    hair_tips: list      # fringe lock tips
    hair_part: list      # highest point of the hairline: where the fringe opens
    hair_long: bool
    outfit: str          # 'collar' | 'crew' | 'vneck'
    neck_v: float        # depth of the neckline opening
    skin: str
    hair_color: str
    brow_color: str
    lips: str
    eye_color: str
    cloth: str
    accents: list        # colours found in the scene behind the person
    glasses: dict = field(default_factory=dict)   # {} or {color, thick, dark}
    beard: dict = field(default_factory=dict)     # {} or {kind: moustache|goatee|full, color, strength}
    traits: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def save(self, p):
        Path(p).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, p):
        return cls(**json.loads(Path(p).read_text()))


@dataclass
class Photo:
    """Aligned, normalised pixels for the few styles that paint from the photo."""
    rgb: np.ndarray      # float N x N x 3
    hair: np.ndarray
    skin: np.ndarray     # face + ears
    body: np.ndarray     # neck
    cloth: np.ndarray
    person: np.ndarray
    lm: np.ndarray       # 478 landmarks in crop pixels
    k: tuple = (N, U, OX, OY)


PY = 0.25  # centre used for polar face coordinates


@contextmanager
def quiet():
    """MediaPipe logs from C++; silence fd 2 while it loads."""
    sys.stderr.flush()
    old, nul = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nul, 2)
    try:
        yield
    finally:
        os.dup2(old, 2), os.close(old), os.close(nul)


def model(name):
    """Path of a face model; downloaded once into the user's cache folder."""
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'avatarlab'
    d = Path(os.environ.get('AVATARLAB_MODELS') or cache)
    p = d / name
    if not p.exists():
        d.mkdir(parents=True, exist_ok=True)
        print(f'fetching {name} (once)', file=sys.stderr)
        tmp = p.with_suffix('.part')
        urllib.request.urlretrieve(MODELS[name], tmp)
        tmp.rename(p)
    return str(p)


def _landmarks(rgb):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    with quiet():
        with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model('face_landmarker.task')),
                output_face_blendshapes=True, num_faces=6, min_face_detection_confidence=0.35)) as fl:
            r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks:
        raise NoFace('No face found. Use a photo where the face is clearly visible and roughly frontal.')
    h, w = rgb.shape[:2]
    faces = [np.array([[a.x * w, a.y * h, a.z * w] for a in f]) for f in r.face_landmarks]
    i = int(np.argmax([np.prod(np.ptp(f[:, :2], axis=0)) for f in faces]))
    return faces[i], {b.category_name: b.score for b in r.face_blendshapes[i]}


def _search(full):
    """Small face in a big picture: look again through overlapping windows."""
    h, w = full.shape[:2]
    for div in (2, 3, 4):
        n = int(max(h, w) / div)
        for y in range(0, max(h - n // 2, 1), max(n // 2, 1)):
            for x in range(0, max(w - n // 2, 1), max(n // 2, 1)):
                t = full[y:y + n, x:x + n]
                s = 640 / max(t.shape[:2])
                try:
                    lm, b = _landmarks(cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
                except NoFace:
                    continue
                return lm / s + [x, y, 0], b
    raise NoFace('No face found. Use a photo where the face is clearly visible and roughly frontal.')


def _segment(rgb):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    with quiet():
        with vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=model('selfie_multiclass_256x256.tflite')),
                output_confidence_masks=True)) as sg:
            r = sg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            return np.stack([np.squeeze(m.numpy_view()).copy() for m in r.confidence_masks])


def align(full, lm):
    """Remove head roll, centre on the eyes, normalise scale. -> crop N x N, valid mask, landmarks in crop pixels."""
    eL, eR = lm[[33, 133], :2].mean(0), lm[[263, 362], :2].mean(0)
    a = np.arctan2(*(eR - eL)[::-1])
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    q = lm[:, :2] @ R.T
    xs = q[[234, 454, 93, 323, 127, 356], 0]
    half = (xs.max() - xs.min()) / 2
    o = np.array([0.5 * (q[33, 0] + q[263, 0]) * 0.5 + 0.25 * (xs.max() + xs.min()), q[[33, 133, 263, 362], 1].mean()])
    k = U / half
    A = np.c_[R * k, np.array([OX, OY]) - o * k]
    crop = cv2.warpAffine(full, A, (N, N), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(full.shape[:2], np.uint8), A, (N, N)) > 0
    px = np.c_[lm[:, :2], np.ones(len(lm))] @ A.T
    return crop, valid, px


def analyze(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    im.thumbnail((2400, 2400), Image.LANCZOS)
    full = np.asarray(im)
    s = min(1.0, 1024 / max(full.shape[:2]))
    small = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    try:
        lm, blend = _landmarks(small)
        lm = lm / s
    except NoFace:
        lm, blend = _search(full)

    crop, valid, px = align(full, lm)
    fu = (px - [OX, OY]) / U
    seg = _segment(crop)
    soft = np.stack([cv2.GaussianBlur(m, (0, 0), 1.6) for m in seg])
    lab = soft.argmax(0)
    lab[~valid] = 0
    hair, neck, face, cloth, other = (lab == i for i in (1, 2, 3, 4, 5))

    def feather(m):
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    rgbf = crop.astype(np.float32) / 255
    photo = Photo(rgbf, feather(hair), feather(face), feather(neck), feather(cloth | other), feather(lab > 0), px)

    # --- geometry
    chin = float(fu[152, 1])
    contour = _contour(fu, chin)
    eyes, brows = _eyes(fu, crop)
    mouth = _mouth(fu, blend)
    nose = dict(y=float(fu[2, 1]), w=float(abs(fu[327, 0] - fu[98, 0])), tip=float(fu[4, 1]))
    ears = _ears(face, contour)
    hairs, tips, part, long_ = _hair(hair, chin, contour)
    outfit, neck_v = _outfit(neck, cloth, chin)
    pal = _palette(rgbf, face, hair, cloth, lab == 0, valid, px)
    glasses, beard = extras.find(rgbf, px)
    tr = dict(aspect=chin, jaw=float(contour[int(np.degrees(np.arctan2(1.15 - PY, 0.75)) / 2)]),
              eye_open=float(np.mean([e['h'] / e['w'] for e in eyes.values()])), smile=mouth['smile'],
              brow=float(np.mean([b['t'] for b in brows.values()])))
    warn = []
    y0, y1, x0, x1 = (int(v) for v in (OY - 1.55 * U, OY - 1.15 * U, OX - .4 * U, OX + .4 * U))
    crown = hair[y0:y1, x0:x1].mean()
    if hair.sum() > .5 * U * U and crown < .25 and not (face[y0:y1, x0:x1].mean() > .3):
        warn.append('Something covers the top of the head, so the hairstyle is incomplete. Use a photo with nothing in front of the hair.')
    if face[int(OY - .1 * U):int(OY + 1.2 * U), int(OX - .5 * U):int(OX + .5 * U)].mean() < .75:
        warn.append('Part of the face looks covered (mask or hand). Colours and mouth may be wrong.')
    d = np.abs(fu[1, 0] - (fu[234, 0] + fu[454, 0]) / 2)
    if d > .33:
        warn.append('The head is turned to one side. A frontal photo gives a better likeness.')
    return FaceSpec(warnings=warn, contour=np.round(contour, 4).tolist(), chin=chin, eyes=eyes, brows=brows, nose=nose, mouth=mouth, ears=ears,
                    hair=hairs, hair_tips=tips, hair_part=part, hair_long=long_, outfit=outfit, neck_v=neck_v, glasses=glasses, beard=beard,
                    traits=tr, **pal), photo


def _contour(fu, chin):
    """Symmetric head outline: measured jaw below the temples, ideal skull above."""
    th = np.radians(np.arange(0, 360, 2))
    o = fu[OVAL]
    o = np.vstack([o, o * [-1, 1]])
    ang = np.arctan2(o[:, 1] - PY, o[:, 0]) % (2 * np.pi)
    r = np.hypot(o[:, 0], o[:, 1] - PY)
    i = np.argsort(ang)
    low = np.interp(th, ang[i], r[i], period=2 * np.pi)
    # skull: superellipse from the cheekbones to the crown
    b = PY - SKULL_TOP
    c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
    top = (c ** 2.25 + (s / b) ** 2.25) ** (-1 / 2.25)
    y = np.sin(th) * low
    w = np.clip((y + 0.42) / 0.35, 0, 1)            # 0 above the temples, 1 below
    rr = top * (1 - w) + low * w
    return G.smooth(np.c_[rr, rr], 2.0)[:, 0]


def _eyes(fu, crop):
    eyes, brows = {}, {}
    for k, e in EYE.items():
        a, b = fu[e['out']], fu[e['inn']]
        top, bot = fu[e['top']][:, 1].min(), fu[e['bot']][:, 1].max()
        eyes[k] = dict(x=float((a + b)[0] / 2), y=float((a + b)[1] / 2), w=float(abs(a[0] - b[0])), h=float(bot - top),
                       tilt=float(np.degrees(np.arctan2(b[1] - a[1], abs(b[0] - a[0])))))
        up, lo = fu[e['brow_up']], fu[e['brow_lo']]
        c = (up + lo) / 2
        brows[k] = dict(line=np.round(c, 4).tolist(), t=float(np.abs(lo - up)[:, 1].mean()))
    m = lambda f: 0.5 * (eyes['L'][f] + eyes['R'][f])
    for f in ('w', 'h', 'tilt'):                    # comfortable faces are even: average what perspective skews
        v = m(f)
        eyes['L'][f] = eyes['R'][f] = v
    x = 0.5 * (eyes['R']['x'] - eyes['L']['x'])
    eyes['L']['x'], eyes['R']['x'] = -x, x
    eyes['L']['y'] = eyes['R']['y'] = 0.0
    return eyes, brows


def _mouth(fu, blend):
    a, b = fu[61], fu[291]
    c = (a + b) / 2
    mid = (fu[13] + fu[14]) / 2
    smile = 0.5 * (blend.get('mouthSmileLeft', 0) + blend.get('mouthSmileRight', 0))
    op = float(fu[14, 1] - fu[13, 1])
    return dict(y=float(mid[1]), corner_y=float(c[1]), w=float(abs(b[0] - a[0])), smile=float(smile), open=op,
                full=float((fu[13, 1] - fu[0, 1] + fu[17, 1] - fu[14, 1]) / 2), teeth=bool(op > 0.05 and smile > 0.3))


def _ears(face, contour):
    th = np.arctan2(*(np.mgrid[0:N, 0:N] - np.array([OY + PY * U, OX])[:, None, None])) % (2 * np.pi)
    yy, xx = np.mgrid[0:N, 0:N]
    x, y = (xx - OX) / U, (yy - OY) / U
    r = np.hypot(x, y - PY)
    lim = np.interp(th, np.radians(np.arange(0, 360, 2)), contour, period=2 * np.pi)
    out = {}
    for k, sx in (('L', -1), ('R', 1)):
        m = face & (r > lim + 0.02) & (x * sx > 0.6) & (y > -0.35) & (y < 1.0)
        if m.sum() < 0.03 * U * U:
            out[k] = dict(top=0, bottom=0, out=0.0)
        else:
            ys = y[m]
            out[k] = dict(top=float(np.percentile(ys, 2)), bottom=float(np.percentile(ys, 98)),
                          out=float(np.percentile((r - lim)[m], 97)))
    v = [e for e in out.values() if e['out'] > 0]
    if len(v) == 2:                                 # both visible: make them a pair
        for f in ('top', 'bottom', 'out'):
            a = (v[0][f] + v[1][f]) / 2
            v[0][f] = v[1][f] = a
    return out


def _hair(m, chin, contour):
    # Only hair that belongs to this head: other people stand in the background.
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    x, y = (xx - OX) / U, (yy - OY) / U
    r = np.hypot(x, y - PY) / np.interp(np.arctan2(y - PY, x) % (2 * np.pi), np.radians(np.arange(0, 360, 2)), contour, period=2 * np.pi)
    far = np.where(y < .1, 1.62, np.where(y < chin, 2.1, 9))                   # hair stands up less than it hangs down
    m = (m & (r < far) & (np.abs(x) < 1.95)).astype(np.uint8)
    core = cv2.erode(m, np.ones((9, 9), np.uint8))                              # cut thin bridges to a neighbour
    n, l, st, _ = cv2.connectedComponentsWithStats(core)
    keep = np.zeros_like(m)
    for i in range(1, n):
        c = l == i
        touch = (c & (r < 1.22) & (y < .75)).sum()
        if st[i, 4] > 0.05 * U * U and touch > max(.012 * U * U, .10 * min(st[i, 4], U * U)):
            keep[c] = 1
    keep = cv2.dilate(keep, np.ones((13, 13), np.uint8)) & m
    g = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)
    cs, _ = cv2.findContours((g > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c.reshape(-1, 2)
        if cv2.contourArea(c) < 0.06 * U * U:
            continue
        p = (c - [OX, OY]) / U
        out.append(G.smooth(G.resample(p, 420, True), 1.5))
    if not out:
        return [], [], [0.0, -1.0], False
    out.sort(key=lambda p: -abs(G.area(p)))
    p = out[0]
    # fringe = the part of the outline that crosses the face
    r = np.hypot(p[:, 0], p[:, 1] - PY)
    th = np.arctan2(p[:, 1] - PY, p[:, 0]) % (2 * np.pi)
    lim = np.interp(th, np.radians(np.arange(0, 360, 2)), contour, period=2 * np.pi)
    f = (r < lim * 0.97) & (np.abs(p[:, 0]) < 0.8) & (p[:, 1] < 0.1)
    y = p[:, 1]
    tips = [p[i].round(3).tolist() for i in range(len(p)) if f[i] and y[i] >= y[np.arange(i - 9, i + 10) % len(p)].max()]
    part = p[f][np.argmin(y[f])].round(3).tolist() if f.any() else [0.0, -1.0]
    return [np.round(q, 4).tolist() for q in out], tips, part, bool(max(q[:, 1].max() for q in out) > chin * 0.95)


def _outfit(neck, cloth, chin):
    row = lambda y: int(np.clip(OY + y * U, 0, N - 1))
    c = np.zeros(N, int)
    for y in range(N):
        c[y] = neck[y, int(OX - .25 * U):int(OX + .25 * U)].sum()
    ys = np.flatnonzero(c > 6)
    ys = ys[ys > row(chin - 0.2)]
    bottom = (ys.max() - OY) / U if len(ys) else chin + 0.4
    v = float(bottom - chin)
    ring = cloth[row(chin - 0.25):row(chin + 0.15), int(OX - 1.25 * U):int(OX + 1.25 * U)]
    side = ring[:, :int(.7 * U)].any() and ring[:, -int(.7 * U):].any()
    return ('collar' if side else 'vneck' if v > 0.95 else 'crew'), float(np.clip(v, 0.2, 1.6))


def _median(lab, lo=0, hi=100):
    a, b = np.percentile(lab[:, 0], [lo, hi])
    return np.median(lab[(lab[:, 0] >= a) & (lab[:, 0] <= b)], 0)


def _hex(lab):
    return K.rgb2hex(K.lab2rgb(lab))


def _palette(rgb, face, hair, cloth, bg, valid, px):
    lab = K.rgb2lab(rgb)
    oval = np.zeros((N, N), np.uint8)
    cv2.fillPoly(oval, [np.int32(px[OVAL])], 1)
    for ids in (EYE['L']['top'] + EYE['L']['bot'][::-1], EYE['R']['top'] + EYE['R']['bot'][::-1], LIP_OUT,
                EYE['L']['brow_up'] + EYE['L']['brow_lo'][::-1], EYE['R']['brow_up'] + EYE['R']['brow_lo'][::-1]):
        cv2.fillPoly(oval, [cv2.convexHull(np.int32(px[ids]))], 0)
    sk = (cv2.erode(oval, np.ones((9, 9))) > 0) & face
    if sk.sum() < 500:
        sk = face if face.sum() > 500 else oval > 0
    # Skin: the typical tone, never a flattering one. The only lift allowed is to
    # undo a one-sided shadow, measured as the left/right difference on the face.
    v = lab[sk]
    xx = np.broadcast_to(np.arange(N), (N, N))[sk]
    mid = float(px[1, 0])
    l, r = v[xx < mid], v[xx >= mid]
    lift = 0.0
    if len(l) > 200 and len(r) > 200:
        gap = float(np.median(r[:, 0]) - np.median(l[:, 0]))
        lift = float(np.clip((abs(gap) - 0.03) * 0.5, 0, 0.06))
        if abs(gap) > 0.05:                               # read the colour from the lit half
            v = r if gap > 0 else l
    L, C, H = K.lch(_hex(_median(v, 20, 75)))
    skin = K.from_lch(np.clip(L + lift, 0.30, 0.90), np.clip(C, 0.055, 0.098), np.clip(H, 48, 72))
    if hair.sum() > 800:
        dark = np.median(lab[hair][:, 0]) < 0.40         # highlights mislead on dark hair, shadows on fair hair
        L, C, H = K.lch(_hex(_median(lab[hair], *((15, 65) if dark else (40, 92)))))
        lit = K.lch(_hex(_median(lab[hair], 60, 92)))    # red hair only shows its colour where light falls on it
        if dark and lit[1] > .062 and 22 < lit[2] < 62:
            L, C, H = min(L + .6 * (lit[0] - L), .46), lit[1], lit[2]
        if 76 < H < 125:                                  # blond photographs slightly green
            H = 76
        if 95 < H < 300 and C < .055:                     # coloured light, not coloured hair
            C, H = min(C, .012), 60
        hc = K.from_lch(np.clip(L, 0.265, 0.9), np.clip(C * 1.15, 0.012, 0.14), H)
    else:
        hc = K.from_lch(0.32, 0.03, 50)
    bl = np.zeros((N, N), np.uint8)
    for e in EYE.values():
        cv2.fillPoly(bl, [cv2.convexHull(np.int32(px[e['brow_up'] + e['brow_lo']]))], 1)
    bL, bC, bH = K.lch(_hex(_median(lab[bl > 0], 0, 45)))
    brow = K.from_lch(np.clip(bL, 0.24, K.lch(skin)[0] - 0.22), min(bC, 0.07), bH)
    lp = np.zeros((N, N), np.uint8)
    cv2.fillPoly(lp, [np.int32(px[LIP_OUT])], 1)
    cv2.fillPoly(lp, [np.int32(px[LIP_IN])], 0)
    lL, lC, lH = K.lch(_hex(_median(lab[lp > 0])))
    lips = K.from_lch(np.clip(lL, K.lch(skin)[0] - 0.2, K.lch(skin)[0] - 0.08), np.clip(lC, 0.08, 0.14), 24)
    ir = np.concatenate([lab[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].reshape(-1, 3) for x, y in px[[468, 473]]])
    eL, eC, eH = K.lch(_hex(_median(ir, 0, 60)))
    eye = K.from_lch(np.clip(eL, 0.26, 0.6), np.clip(eC, 0.04, 0.12), eH if eC > .035 and eL > .36 else 50)
    if cloth.sum() > 2000:
        cL, cC, cH = K.lch(_hex(_median(lab[cloth], 25, 85)))
        cl = K.from_lch(np.clip(cL, 0.3, 0.95), cC if cC > .035 else 0.022, cH if cC > .02 else 285)
    else:
        cl = K.from_lch(0.45, 0.07, 255)
    # Scene accents: the most colourful clusters behind the person.
    b = lab[bg & valid]
    acc = []
    if len(b) > 3000:
        b = b[np.random.default_rng(0).choice(len(b), 3000, False)]
        ch = np.hypot(b[:, 1], b[:, 2])
        v = b[ch > 0.07]
        if len(v) > 60:
            _, lb, ce = cv2.kmeans(np.float32(v), 3, None, (3, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
            for i in np.argsort(-np.bincount(lb.ravel(), minlength=3) * np.hypot(ce[:, 1], ce[:, 2])):
                h = _hex(ce[i])
                if all(np.hypot(*(K.rgb2lab(K.hex2rgb(h)) - K.rgb2lab(K.hex2rgb(q)))[1:]) > 0.05 for q in acc):
                    acc.append(h)
    if not acc:                                     # plain backdrop: pick a friendly complement to the clothes
        acc = [K.from_lch(0.78, 0.11, (K.lch(cl)[2] + 150) % 360)]
    return dict(skin=skin, hair_color=hc, brow_color=brow, lips=lips, eye_color=eye, cloth=cl, accents=acc)
