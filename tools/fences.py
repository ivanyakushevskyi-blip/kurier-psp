"""Паркани ділянок приватного сектору (29.11.2026): витягує лінії парканів, які citydetail.plots малює на карті
(кеш блоків citybuild, solid 'line'), у build/fences.json — для генератора 3/4 (стінка ~1,8 м).
Повтори з перекриття блоків прибираються."""
import glob, json, numpy as np
seen, out = set(), []
for f in sorted(glob.glob('build/blocks_ss2_*/*.npz')):
    z = np.load(f, allow_pickle=True)
    for kind, pts in z['solid'].tolist():
        if kind != 'line' or len(pts) < 3: continue
        k = tuple(np.round(np.array(pts)).astype(int).ravel()[:8])
        if k in seen: continue
        seen.add(k); out.append([round(float(v), 1) for p in pts for v in p])
json.dump(out, open('build/fences.json', 'w'))
print('парканів', len(out))
