"""Призначення будівель (use) з OSM: теги самого контуру + точки (amenity/office/tourism...) + ділянки (садок, школа, лікарня).
use: kinder school univ hospital clinic church gov culture hotel industrial dorm — читає style34.btype."""
import numpy as np, cv2, collections

# теги контуру building=*
BUILDING_USE = {'kindergarten': 'kinder', 'school': 'school', 'university': 'univ', 'college': 'univ', 'hospital': 'hospital',
                'church': 'church', 'chapel': 'church', 'cathedral': 'church', 'temple': 'church', 'monastery': 'church',
                'civic': 'gov', 'government': 'gov', 'public': 'gov', 'train_station': 'gov', 'hotel': 'hotel',
                'dormitory': 'dorm', 'industrial': 'industrial', 'warehouse': 'industrial', 'hangar': 'industrial',
                'factory': 'industrial', 'manufacture': 'industrial', 'stadium': 'sport', 'sports_hall': 'sport', 'sports_centre': 'sport'}
# amenity/office/... (точка або ділянка) -> use
TAG_USE = {
    ('amenity', 'kindergarten'): 'kinder', ('amenity', 'childcare'): 'kinder',
    ('amenity', 'school'): 'school', ('amenity', 'college'): 'univ', ('amenity', 'university'): 'univ',
    ('amenity', 'hospital'): 'hospital', ('healthcare', 'hospital'): 'hospital',
    ('amenity', 'clinic'): 'clinic', ('healthcare', 'clinic'): 'clinic', ('amenity', 'doctors'): 'clinic',
    ('amenity', 'place_of_worship'): 'church',
    ('amenity', 'community_centre'): 'culture', ('amenity', 'theatre'): 'culture', ('amenity', 'library'): 'culture',
    ('amenity', 'arts_centre'): 'culture', ('amenity', 'cinema'): 'culture', ('tourism', 'museum'): 'culture',
    ('amenity', 'townhall'): 'gov', ('amenity', 'courthouse'): 'gov', ('amenity', 'police'): 'gov',
    ('amenity', 'fire_station'): 'gov', ('office', 'government'): 'gov', ('amenity', 'post_office'): 'gov',
    ('tourism', 'hotel'): 'hotel', ('tourism', 'hostel'): 'hotel', ('tourism', 'guest_house'): 'hotel',
    ('amenity', 'fuel'): 'fuel', ('leisure', 'sports_centre'): 'sport', ('leisure', 'stadium'): 'sport',
}
# ділянка: що вважати «головною будівлею» й мінімальна площа, м²
AREA_USE = {'kinder': 120, 'school': 350, 'univ': 350, 'hospital': 250, 'clinic': 250, 'gov': 200, 'culture': 250}
# точка: у житловому будинку (крамниця/кабінет на 1-му поверсі) ці призначення не міняють вигляд
SOFT = {'clinic', 'gov', 'hotel', 'culture'}   # fuel: крамниця АЗС — окремий невеликий корпус (не житловий)
RESIDENTIAL = {'apartments', 'residential', 'house', 'detached', 'terrace', 'semidetached_house', 'dormitory'}
PRIO = ['fuel', 'church', 'kinder', 'school', 'univ', 'hospital', 'culture', 'gov', 'clinic', 'hotel', 'sport', 'dorm', 'industrial']


def _sets(buildings):
    return [np.array(b['q'], np.float32) for b in buildings]


def assign(D, px, log=True):
    """проставляє b['use'] у D['B'] і D['SAT']; px — перетворення (lat, lon) -> сітка"""
    Bs = [b for b in D['B'] + D['SAT']]
    Q = _sets(Bs)
    cen = np.array([q.mean(0) for q in Q])
    area = np.array([abs(cv2.contourArea(q)) * 0.2778 ** 2 for q in Q])      # орієнтовно, м² (MPP 0.2778)
    area = np.array([float(b.get('area') or a) for b, a in zip(Bs, area)])
    cand = collections.defaultdict(set)

    for k, b in enumerate(Bs):
        u = BUILDING_USE.get(b.get('t', {}).get('building'))
        if u: cand[k].add(u)
        for (tk, tv), uu in TAG_USE.items():                                # теги на самому контурі
            if b.get('t', {}).get(tk) == tv: cand[k].add(uu)

    # просторова сітка для швидкого пошуку по точці
    cell = 400.0; grid = collections.defaultdict(list)
    for k, q in enumerate(Q):
        x0, y0 = q.min(0); x1, y1 = q.max(0)
        for gx in range(int(x0 // cell), int(x1 // cell) + 1):
            for gy in range(int(y0 // cell), int(y1 // cell) + 1): grid[(gx, gy)].append(k)

    def containing(p):
        best = None
        for k in grid.get((int(p[0] // cell), int(p[1] // cell)), []):
            if cv2.pointPolygonTest(Q[k], (float(p[0]), float(p[1])), False) >= 0 and (best is None or area[k] < area[best]): best = k
        return best

    n_pt = 0
    for i, t in D['n'].items():                                            # точки
        for (tk, tv), uu in TAG_USE.items():
            if t.get(tk) != tv: continue
            if uu == 'church' and t.get('religion') not in (None, 'christian'): continue
            k = containing(px(*D['nodes'][i]))
            if k is None: continue
            bt = Bs[k].get('t', {}).get('building')
            if uu in SOFT and (bt in RESIDENTIAL or area[k] < 150): continue
            if uu in ('kinder', 'school', 'univ', 'hospital') and area[k] < 120: continue
            cand[k].add(uu); n_pt += 1

    n_ar = 0
    for w in D['w']:                                                       # ділянки (садок, школа, лікарня, ...)
        if not w.get('closed'): continue
        t = w['t']
        if 'building' in t or '_inner' in t: continue
        for (tk, tv), uu in TAG_USE.items():
            if t.get(tk) != tv or uu not in AREA_USE: continue
            poly = np.array(w['pts'], np.float32)
            x0, y0 = poly.min(0); x1, y1 = poly.max(0)
            ks = [k for k in range(len(Q)) if x0 <= cen[k][0] <= x1 and y0 <= cen[k][1] <= y1] if len(Q) < 400 else None
            if ks is None:
                ks = set()
                for gx in range(int(x0 // cell), int(x1 // cell) + 1):
                    for gy in range(int(y0 // cell), int(y1 // cell) + 1): ks.update(grid.get((gx, gy), []))
                ks = [k for k in ks if x0 <= cen[k][0] <= x1 and y0 <= cen[k][1] <= y1]
            ins = [k for k in ks if cv2.pointPolygonTest(poly, (float(cen[k][0]), float(cen[k][1])), False) >= 0
                   and area[k] >= AREA_USE[uu] and Bs[k].get('t', {}).get('building') not in ('garage', 'garages', 'shed', 'roof', 'kiosk', 'service', 'apartments', 'house', 'detached')]
            if not ins: continue
            ins.sort(key=lambda k: -area[k])
            for k in ins[:3]:                                              # головна будівля + до двох великих корпусів
                if area[k] >= 0.35 * area[ins[0]]: cand[k].add(uu); n_ar += 1

    cnt = collections.Counter()
    for k, us in cand.items():
        for p in PRIO:
            if p in us: Bs[k]['use'] = p; cnt[p] += 1; break
    if log: print('  призначення будівель: точки %d, ділянки %d ->' % (n_pt, n_ar), dict(cnt), flush=True)
    return cnt
