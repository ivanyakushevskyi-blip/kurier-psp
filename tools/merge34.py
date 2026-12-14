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


APT = ('apartments', 'residential', 'dormitory')


def tag_groups(B, K, MPP, rules=None, log=True):
    """Групи дотичних багатоповерхівок (секції одного комплексу): b['gseed'] — спільне зерно кольору/матеріалу, b['style'] — особливий стиль за правилами."""
    import json, os
    if rules is None:
        rules = json.load(open('data/style_overrides.json', encoding='utf-8')) if os.path.exists('data/style_overrides.json') else []
    n = len(B); polys = []; elig = []
    for i, b in enumerate(B):
        try: p = Polygon(np.array(b['q'], np.float64) * K).buffer(0)
        except Exception: p = Polygon()
        if p.geom_type != 'Polygon': p = Polygon()
        polys.append(p)
        t = b.get('t', {}); bt = t.get('building', 'yes')
        lv = t.get('building:levels'); lv = int(lv) if lv and str(lv).isdigit() else 0
        a = p.area * MPP * MPP if not p.is_empty else 0
        elig.append(a >= 250 and (bt in APT or (bt == 'yes' and lv >= 4)) and (lv >= 4 or (b.get('h') or 0) >= 9.5))
    tr = STRtree(polys); par = list(range(n))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, p in enumerate(polys):
        if not elig[i]: continue
        for j in tr.query(p.buffer(1.5)):
            j = int(j)
            if j <= i or not elig[j]: continue
            if p.boundary.buffer(1.2).intersection(polys[j].boundary).length * MPP < 1.4: continue
            par[find(j)] = find(i)
    groups = {}
    for i in range(n):
        if elig[i]: groups.setdefault(find(i), []).append(i)
    ng = 0
    for r, ms in groups.items():
        if len(ms) < 2: continue
        ng += 1
        root = min(ms); bb = polys[root].bounds
        seed = int(bb[0] * 7 + bb[1] * 13) + 5
        sty = None
        for rule in rules:
            for k in ms:
                t = B[k].get('t', {})
                if rule['street'] in t.get('addr:street', '') and any(str(x).strip().startswith(rule['num_prefix']) for x in str(t.get('addr:housenumber', '')).split('+')) \
                        and t.get('building') in rule.get('building', [t.get('building')]):
                    sty = rule['style']
        for k in ms:
            B[k]['gseed'] = seed
            if sty: B[k]['style'] = sty
    if log: print("  груп багатоповерхівок (спільний вигляд): %d" % ng)
    return B


def drop_listed(B, K, path='data/building_drop.json', log=True):
    """прибирає будівлі OSM, позначені Іваном «Видалити» (ключ: id або c<cx>_<cy>)"""
    import json, os
    if not os.path.exists(path): return B
    drop = set(json.load(open(path, encoding='utf-8')).get('osm', []))
    out = []
    for b in B:
        key = str(b['id']) if b.get('id') is not None else 'c%d_%d' % tuple(int(v) for v in (np.array(b['q'], np.float32) * K).mean(0))
        if key in drop: continue
        out.append(b)
    if log and len(out) != len(B): print('  видалено за позначками: %d' % (len(B) - len(out)))
    return out


def apply_overrides(B, K, path='data/building_overrides.json'):
    """ручні правки за позначками Івана: {"c15694_16372": {"floors": 13, "lm": "hotel"}} — ключ як у drop_listed; поля type, floors, lm"""
    import json, os
    if not os.path.exists(path): return B
    ov = json.load(open(path)); n = 0
    for b in B:
        key = str(b['id']) if b.get('id') is not None else 'c%d_%d' % tuple(int(v) for v in (np.array(b['q'], np.float32) * K).mean(0))
        if key in ov: b['ovr'] = ov[key]; n += 1
    print('  ручні правки (building_overrides): %d' % n, flush=True)
    return B
