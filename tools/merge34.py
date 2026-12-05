"""Об'єднання дотичних контурів OSM, що разом дають один будинок (напр. розрізаний по діагоналі з двома адресами).
Правило: спільна межа ≥ 1,4 м, об'єднання — один багатокутник, заповнення мін. прямокутника ≥ 0,85, площа ≤ 3000 м²,
висоти схожі (≤ 3,5 м, якщо обидві надійні: OSM/тінь), без гаражів/сараїв/навісів. Адреси зливаються в підпис «3 + 1»."""
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

SKIP = ('garage', 'garages', 'shed', 'roof', 'carport', 'kiosk', 'service', 'greenhouse', 'hut', 'cabin')


def _rel_h(b):
    return float(b['h']) if b.get('h') and b.get('h_src') in ('osm', 'shadow') else None


def merge_buildings(B, K, MPP, log=True):
    n = len(B)
    polys = []
    for b in B:
        try: p = Polygon(np.array(b['q'], np.float64) * K).buffer(0)
        except Exception: p = Polygon()
        polys.append(p if p.geom_type == 'Polygon' else Polygon())
    ok = [(not p.is_empty) and p.area * MPP * MPP >= 12 and B[i].get('t', {}).get('building') not in SKIP for i, p in enumerate(polys)]
    tr = STRtree(polys)
    cand = []
    for i, p in enumerate(polys):
        if not ok[i]: continue
        for j in tr.query(p.buffer(1.5)):
            j = int(j)
            if j <= i or not ok[j]: continue
            sh = polys[j].intersection(p.buffer(1.2)).length if False else p.boundary.buffer(1.2).intersection(polys[j].boundary).length
            if sh * MPP < 1.4: continue
            h1, h2 = _rel_h(B[i]), _rel_h(B[j])                     # лише надійні висоти (OSM/тінь); «вгадані» не заважають
            if h1 and h2 and abs(h1 - h2) > 3.5: continue
            cand.append((sh, i, j))
    cand.sort(reverse=True)
    grp = list(range(n)); members = {i: [i] for i in range(n)}; shape = {i: polys[i] for i in range(n)}
    def find(x):
        while grp[x] != x: grp[x] = grp[grp[x]]; x = grp[x]
        return x
    for sh, i, j in cand:
        a, b = find(i), find(j)
        if a == b: continue
        if len(members[a]) + len(members[b]) > 6: continue
        u = unary_union([shape[a], shape[b]]).buffer(1.2).buffer(-1.2)
        if u.geom_type != 'Polygon' or u.is_empty: continue
        if u.area * MPP * MPP > 3000: continue
        if u.area / u.minimum_rotated_rectangle.area < 0.85: continue
        grp[b] = a; members[a] += members[b]; shape[a] = u; del members[b]
    out = []; nm = 0
    for r, ms in members.items():
        if len(ms) == 1: out.append(B[ms[0]]); continue
        nm += 1
        big = max(ms, key=lambda k: polys[k].area)
        b = dict(B[big]); t = dict(b.get('t', {}))
        nums = []
        for k in sorted(ms, key=lambda k: -polys[k].area):
            h = B[k].get('t', {}).get('addr:housenumber')
            if h and h not in nums: nums.append(h)
        if nums: t['addr:housenumber'] = ' + '.join(nums)
        b['t'] = t; b['merged'] = True
        hs = [_rel_h(B[k]) for k in ms if _rel_h(B[k])] or [float(B[k]['h']) for k in ms if B[k].get('h')]
        if hs: b['h'] = max(hs)
        u = shape[r]
        mr = u.minimum_rotated_rectangle
        u = mr if u.area / mr.area >= 0.95 else u.simplify(0.8)             # майже прямокутник — чистий прямокутник (без «складки» на даху)
        b['q'] = (np.array(u.exterior.coords[:-1], np.float64) / K).tolist()
        out.append(b)
    if log: print('  об\'єднано дотичних контурів OSM: груп %d (було %d, стало %d)' % (nm, n, len(out)))
    return out
