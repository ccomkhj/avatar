"""Fit the glasses and beard models again (src/avatarlab/extras.npz).

    pip install -e ".[dev]" scikit-learn
    python scripts/fit_extras.py work/            # downloads about 4,000 photos once, keeps small face crops in work/
    python scripts/fit_extras.py work/ --save     # also writes src/avatarlab/extras.npz

The photos come from Open Images (listed there as CC BY 2.0). `extras_sources.csv` names every
photo, its author and its page, with the labels used here: glasses yes/no from the Open Images
annotations (CC BY 4.0, Google LLC) with corrections, beard kinds sorted by eye. "slight" is
stubble: too vague to learn from. Photos themselves are never part of this repository.

Accuracy is measured on photographers the model has not seen, and for glasses only on photos
marked "checked": a random sample that was looked at one by one.
"""
import argparse
import csv
import importlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from avatarlab import extras as X

HERE = Path(__file__).parent
URL = 'https://open-images-dataset.s3.amazonaws.com/train/%s.jpg'
A = importlib.import_module('avatarlab.analyze')


def crop(name):
    """-> (name, aligned 256 px face, landmarks) or None when no single face is found."""
    try:
        raw = urllib.request.urlopen(URL % name, timeout=30).read()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)[..., ::-1].copy()
        lm, _ = A._landmarks(im)
    except (OSError, A.NoFace):
        return None
    face, _, px = A.align(im, lm)
    return name, cv2.resize(face, (256, 256), interpolation=cv2.INTER_AREA), (px / 4).astype(np.float32)


def faces(work, names):
    f = work / 'faces.npz'
    if not f.exists():
        work.mkdir(parents=True, exist_ok=True)
        with Pool(4) as p:
            got = [r for r in p.imap_unordered(crop, names, 8) if r]
        np.savez(f, ids=np.array([r[0] for r in got]), crops=np.array([r[1] for r in got]), lms=np.array([r[2] for r in got]))
    with np.load(f) as z:
        return dict(zip(z['ids'].tolist(), zip(z['crops'], z['lms'])))


def fit_glasses(E, M, y):
    from sklearn.linear_model import LogisticRegression
    mean = E.mean(0)
    m = LogisticRegression(C=.02, max_iter=400, class_weight={0: 1, 1: 1.2}).fit(np.vstack([E, M]) - mean, np.r_[y, y])
    return dict(g_mean=mean, g_w=m.coef_[0], g_b=m.intercept_)


def fit_beard(Z, y):
    from sklearn.linear_model import LogisticRegression
    mean, std = Z.mean(0), Z.std(0) + 1e-6
    m = LogisticRegression(C=.01, max_iter=3000, class_weight='balanced').fit((Z - mean) / std, y)
    assert tuple(m.classes_) == X.KINDS
    return dict(b_mean=mean, b_std=std, b_w=m.coef_, b_b=m.intercept_)


def report(name, hit, true, skin):
    print(f'{name}: found {hit[true].mean():.1%} of {true.sum()}, false alarms {hit[~true].mean():.1%} of {(~true).sum()}')
    lo, hi = np.quantile(skin, [.25, .75])
    for label, q in (('darkest quarter', skin <= lo), ('middle half', (skin > lo) & (skin < hi)), ('lightest quarter', skin >= hi)):
        print(f'    {label:17s} found {hit[q & true].mean():.1%} of {(q & true).sum()}, false alarms {hit[q & ~true].mean():.1%} of {(q & ~true).sum()}')


def main():
    from sklearn.model_selection import StratifiedGroupKFold
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('work', type=Path)
    ap.add_argument('--save', action='store_true')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(HERE / 'extras_sources.csv', encoding='utf-8')))
    F = faces(a.work, [r['image'] for r in rows])
    rows = [r for r in rows if r['image'] in F]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)

    def face(r):
        im, lm = F[r['image']]
        return X._Face(im / np.float32(255), lm)
    with ThreadPoolExecutor(4) as ex:
        fs = list(ex.map(face, rows))
        E, M = (np.array(q) for q in zip(*ex.map(X.eye_edges, fs)))
    skin, who = np.array([f.ref[0] for f in fs]), np.array([r['author'] for r in rows])

    g = np.array([r['glasses'] for r in rows])
    u = np.flatnonzero(g != '')
    s = np.zeros(len(rows))
    for tr, te in folds.split(u, g[u], who[u]):
        w = fit_glasses(E[u[tr]], M[u[tr]], (g[u[tr]] == 'yes').astype(int))
        s[u[te]] = np.mean([(Q[u[te]] - w['g_mean']) @ w['g_w'] + w['g_b'] for Q in (E, M)], 0)
    t = np.array([i for i in u if rows[i]['checked']])
    report('glasses', s[t] > X.GLASSES_LIMIT, g[t] == 'yes', skin[t])

    b = np.array([r['beard'] for r in rows])
    v = np.flatnonzero((b != '') & (b != 'slight'))
    Z = np.array([f.lower() for f in fs])
    p = np.zeros((len(rows), 4))

    def scores(w, Q):
        z = (Q - w['b_mean']) / w['b_std'] @ w['b_w'].T + w['b_b']
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    for tr, te in folds.split(v, b[v], who[v]):
        p[v[te]] = scores(fit_beard(Z[v[tr]], b[v[tr]]), Z[v[te]])
    hit = p[:, 3] < X.NONE_LIMIT
    report('beard', hit[v], b[v] != 'none', skin[v])
    k = v[hit[v] & (b[v] != 'none')]
    print(f'    right kind: {(np.array(X.KINDS)[p[k, :3].argmax(1)] == b[k]).mean():.1%}')
    final = {**fit_glasses(E[u], M[u], (g[u] == 'yes').astype(int)), **fit_beard(Z[v], b[v])}
    st = np.flatnonzero(b == 'slight')
    print(f'    stubble drawn as a (light) beard: {(scores(final, Z[st])[:, 3] < X.NONE_LIMIT).mean():.1%} of {len(st)}')
    if a.save:
        np.savez_compressed(HERE.parent / 'src/avatarlab/extras.npz', **{n: x.astype(np.float16 if x.size > 200 else np.float32) for n, x in final.items()})
        print('saved')


if __name__ == '__main__':
    main()
