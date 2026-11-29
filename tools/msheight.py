"""Висоти будівель Microsoft Footprints за довжиною тіні на знімку (29.11.2026).

У MBF для України висот немає (-1), msbld.py ставить висоту за площею (4/6/12 м). Тут — той самий метод, що
tools/buildings.py для OSM: напрям тіні й коефіцієнт висота/тінь беруться з buildings.json (відкалібровані на
будинках з поверховістю OSM), довжина безперервної темряви від тіньового боку контуру.
Результат — окремий build/ms_heights.json ({"cx_cy" центр контуру в сітці знімка: висота, м}), щоб не чіпати входи citybuild
(інакше скидається кеш блоків). Читає генератор 3/4.
"""
import json, math, os, sys
import numpy as np

meta = json.load(open('build/sat_map.json')); sat = np.load('build/sat_map.npy', mmap_mode='r')
mpp = meta['mpp']; H, W = sat.shape[:2]
bj = json.load(open('build/buildings.json')); sang = math.radians(bj['shadow_deg']); k = bj['k']
ms = json.load(open('build/ms_buildings.json'))
dx, dy = math.cos(sang), math.sin(sang)


def dark_at(xs, ys):
    xs = np.clip(xs.astype(int), 0, W - 1); ys = np.clip(ys.astype(int), 0, H - 1)
    return np.asarray(sat[ys, xs]).max(-1) < 55


def shadow_len(q, maxm=60):
    q = np.vstack([q, q[:1]])
    pts = []
    for i in range(len(q) - 1):
        L = np.hypot(*(q[i + 1] - q[i])); n = max(1, int(L / 6))
        for j in range(n): pts.append(q[i] + (q[i + 1] - q[i]) * (j + 0.5) / n)
    pts = np.array(pts)
    if len(pts) == 0: return 0.0
    c = q[:-1].mean(0); pts = pts[((pts - c) @ [dx, dy]) > 0]
    if len(pts) == 0: return 0.0
    steps = np.arange(2, int(maxm / mpp), 2)
    X = pts[:, 0:1] + dx * steps[None]; Y = pts[:, 1:2] + dy * steps[None]
    D = dark_at(X, Y)
    run = np.argmin(np.c_[D, np.zeros(len(D), bool)], 1)
    lens = steps[np.clip(run - 1, 0, len(steps) - 1)] * (run > 0)
    return float(np.percentile(lens, 70) * mpp)


out, src = {}, {'shadow': 0, 'guess': 0}
for i, b in enumerate(ms):
    q = np.array(b['q'], float); a = b.get('area', 50); key = '%d_%d' % tuple(np.round(q.mean(0)).astype(int))
    h = k * shadow_len(q)
    lo, hi = (2.5, 9) if a < 120 else ((3, 16) if a < 400 else (3, 40))      # межі правдоподібності за площею
    if lo <= h <= hi:
        out[key] = round(h, 1); src['shadow'] += 1
    else:
        out[key] = 3.0 if a < 40 else (4.0 if a < 90 else (6.5 if a < 300 else 10.0)); src['guess'] += 1
    if i % 2000 == 0: print(i, len(ms), src, flush=True)
json.dump(dict(h=out, src='shadow k=%.3f deg=%s' % (k, bj['shadow_deg'])), open('build/ms_heights.json', 'w'))
hs = np.array([v for v in out.values()])
print('готово', src, 'медіана %.1f м, 90%% %.1f м' % (np.median(hs), np.percentile(hs, 90)))
