"""Генератор 3/4 для всього міста (29.11.2026). Плитками 1024×1024 пікс карти:
земля й крони — з готової карти (build/map_rgb.npy, crown.npy); будинки (OSM + Microsoft + ручні) — об'єми в проєкції
3/4 (tools/style34.py). Кіоски й будки < 30 м² не малюються — на їхньому місці земля домальовується з околиці.
Висоти: OSM — buildings.json (поверхи/тінь), Microsoft — build/ms_heights.json (тінь), ручні — свої.

Вихід: build/city34_rgb.npy (H×W×3) і build/city34_over.npy (H×W, 1 — малюється над машиною: будинки 3/4 і крони).
Запуск: python3 tools/city34.py [x0 y0 x1 y1]  (без меж — усе місто; з межами — лише плитки, що їх зачіпають)
"""
import os, sys, json, time, random
import numpy as np, cv2
from numpy.lib.format import open_memmap
sys.path.insert(0, os.path.dirname(__file__))
import citydraw as CD
import style34 as S
import tree34 as T34

T = 1024
ML, MR, MT, MB = 90, 16, 16, 200          # запас: тінь праворуч, фасади ростуть угору (будинки знизу плитки)
KIOSK_M2 = 30.0


ROADS, FEN = [], []
TREES = None                                   # (N,4): x, y, rr, kind-код — з build/trees.json, відсортовані за x
TKIND = 'gyco'
_TSPR = {}
TRUNK_M = 2.4                                  # висота стовбура до низу крони, м


def load_trees():
    global TREES
    t = json.load(open('build/trees.json'))
    TREES = np.array([[x, y, r, TKIND.index(k)] for x, y, r, k in t], np.float32)
    TREES = TREES[np.argsort(TREES[:, 0])]


def tree_sprite(rr, kind, var):
    """крона-спрайт (колір, покриття) тим самим малюванням, що й на карті (citydraw._tree_v3), + об'єм: низ темніший"""
    key = (int(round(rr)), kind, var)
    if key in _TSPR: return _TSPR[key]
    rr = key[0]; ss = 4
    R = int(np.ceil(rr * 1.2)) + 3; n = 2 * R + 1; c = R * ss + ss // 2
    rs = random.Random(var * 7919 + rr * 31 + kind)
    st = rs.getstate()
    lw = np.zeros((n * ss, n * ss, 3), np.uint8); CD._tree_v3(lw, c, c, rr * ss, TKIND[kind], rs, ss)
    rs.setstate(st)
    lb = np.full((n * ss, n * ss, 3), 255, np.uint8); CD._tree_v3(lb, c, c, rr * ss, TKIND[kind], rs, ss)
    a_f = 1 - (lb.astype(np.float32) - lw.astype(np.float32)).mean(-1) / 255
    a = cv2.resize(a_f, (n, n), interpolation=cv2.INTER_AREA)
    col = cv2.resize(lw.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-4)[..., None]
    yy = (np.arange(n, dtype=np.float32) - R) / max(rr, 1)
    col *= (1.0 - 0.22 * np.clip(yy, 0, 1.2))[:, None, None]          # нижня половина в тіні — крона «кругла»
    _TSPR[key] = (np.clip(col, 0, 255), np.clip(a, 0, 1), R)
    return _TSPR[key]


def draw_tree(B, x, y, rr, kind):
    """дерево в 3/4 (tools/tree34.py): спрайт з об'ємом, якір — основа стовбура (x, y)"""
    Hh, Ww = B.shape[:2]
    col, a, ox, oy = T34.sprite(rr, TKIND[int(kind)], (int(x) * 7 + int(y) * 13) % 8)
    cx, cy = int(round(x)) - ox, int(round(y)) - oy
    h, w = a.shape
    ax0, ay0, ax1, ay1 = max(0, cx), max(0, cy), min(Ww, cx + w), min(Hh, cy + h)
    if ax1 <= ax0 or ay1 <= ay0: return
    aa = a[ay0 - cy:ay1 - cy, ax0 - cx:ax1 - cx, None]
    dst = B[ay0:ay1, ax0:ax1].astype(np.float32)
    B[ay0:ay1, ax0:ax1] = (dst * (1 - aa) + col[ay0 - cy:ay1 - cy, ax0 - cx:ax1 - cx] * aa).astype(np.uint8)


def load_ground():
    """земля без дерев (tools/ground.py); якщо її немає — карта, а під кронами домальовується"""
    if os.path.exists('build/ground_rgb.npy'):
        S.GROUND_OK = True; return np.load('build/ground_rgb.npy', mmap_mode='r')
    S.GROUND_OK = False; return np.load('build/map_rgb.npy', mmap_mode='r')


def ground_without_crowns(B, crownc):
    """на карті крони намальовані «згори» — під ними земля невідома: домальовуємо з околиці (на 1/4) і притіняємо"""
    if not crownc.any(): return
    cm = cv2.dilate(crownc.astype(np.uint8), np.ones((3, 3), np.uint8))
    h, w = cm.shape
    sb = cv2.resize(B, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(cm, (sb.shape[1], sb.shape[0]), interpolation=cv2.INTER_AREA)
    sm = cv2.dilate((sm > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    fill = cv2.inpaint(sb, sm, 3, cv2.INPAINT_TELEA)
    up = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    noise = (np.random.default_rng(h * 31 + w).random((h, w)) - 0.5)[..., None] * 10
    m = cm > 0
    B[m] = np.clip(up[m] + noise[m] * 0.6, 0, 255).astype(np.uint8)


def tree_shadows(B, trees_local):
    """м'які тіні дерев на землі: коло під кроною, зсунуте за сонцем (праворуч), розмите"""
    if not trees_local: return
    h, w = B.shape[:2]
    sh = np.zeros((h, w), np.float32)
    for x, y, rr, k in trees_local:
        cv2.circle(sh, (int(round(x + rr * 0.45)), int(round(y + 1))), int(rr * 0.85), 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(np.minimum(sh, 1), (0, 0), 2.5)
    B[:] = (B.astype(np.float32) * (1 - 0.36 * sh[..., None])).astype(np.uint8)


def load_roads_fences(D):
    """дороги (для «паркан з боку вулиці» і «кіоск біля дороги») і лінії парканів ділянок (build/fences.json)"""
    for w in D['w']:
        hw_ = w['t'].get('highway')
        if hw_ not in CD.ROAD_W: continue
        P = np.array(w['pts'], np.float32) * CD.K
        ROADS.append((P, max(2, int(CD.ROAD_W[hw_] / CD.MPP)), (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())))
    if os.path.exists('build/fences.json'):
        for f in json.load(open('build/fences.json')):
            P = np.array(f, np.float32).reshape(-1, 2)
            FEN.append((P, (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())))


def load_buildings():
    D = CD.data(); K = CD.K; MPP = CD.MPP
    import merge34
    D['B'] = merge34.tag_groups(merge34.merge_buildings(merge34.drop_listed(D['B'], K), K, MPP), K, MPP)
    import poi34, citygen as _CG; poi34.assign(D, _CG.px); merge34.apply_overrides(D['B'] + D['SAT'], K)
    load_roads_fences(D); load_trees()
    msh = json.load(open('build/ms_heights.json'))['h'] if os.path.exists('build/ms_heights.json') else {}
    out = []
    for src, lst in (('osm', D['B']), ('sat', D['SAT'])):
        for b in lst:
            q = np.array(b['q'], np.float32)
            P = q * K
            a = abs(cv2.contourArea(P)) * MPP * MPP
            h = float(b.get('h') or 6)
            if src == 'sat':
                key = '%d_%d' % tuple(np.round(q.mean(0)).astype(int))
                if key in msh: h = float(msh[key])
            bb = (P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())
            out.append(dict(b=dict(b, h=h), P=P, a=a, bb=bb, src=src))
    return out


def clip_footprint(o, surff):
    """контур будинку без тротуару, бордюру й дороги (за реальною поверхнею карти); один раз на будинок, незалежно від плитки"""
    if o.get('clipped') or surff is None or os.environ.get('CLIP') != '1': return   # вимкнено за рішенням Івана (05.12): форму будинків не міняємо
    o['clipped'] = True
    P = o['P']; Hs, Ws = surff.shape
    x0, y0 = max(0, int(P[:, 0].min()) - 6), max(0, int(P[:, 1].min()) - 6)
    x1, y1 = min(Ws, int(P[:, 0].max()) + 7), min(Hs, int(P[:, 1].max()) + 7)
    if x1 - x0 < 4 or y1 - y0 < 4 or (x1 - x0) * (y1 - y0) > 4_000_000: return
    sf = np.asarray(surff[y0:y1, x0:x1])
    m = np.zeros(sf.shape, np.uint8); cv2.fillPoly(m, [np.round(P - [x0, y0]).astype(np.int32)], 1)
    a0 = int(m.sum())
    if a0 < 30: return
    bad = np.isin(sf, (3, 4)).astype(np.uint8)
    for P_, wd, bb in ROADS:
        if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1: continue
        cv2.polylines(bad, [np.round(P_ - [x0, y0]).astype(np.int32)], False, 1, max(1, wd - 1))
    keep = m & (1 - bad)
    kept = int(keep.sum())
    if a0 - kept < 0.03 * a0 or kept < 0.4 * a0: return                       # майже не зачіпає — лишаємо; майже весь на тротуарі — теж (крамниці на вулиці)
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cn, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cn: return
    c = max(cn, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.4 * a0: return
    q = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).astype(np.float32)
    if len(q) < 3: return
    o['P0'] = P; o['P'] = q + [x0, y0]


def tile_jobs(W, H, lim=None):
    js = []
    for ty in range(0, H, T):
        for tx in range(0, W, T):
            if lim and (tx + T < lim[0] or tx > lim[2] or ty + T < lim[1] or ty > lim[3]): continue
            js.append((tx, ty))
    return js


def render_tile(tx, ty, BL, mapf, crownf, shops_all, W, H, surff=None):
    cx0, cy0 = max(0, tx - ML), max(0, ty - MT)
    cx1, cy1 = min(W, tx + T + MR), min(H, ty + T + MB)
    cw, ch = cx1 - cx0, cy1 - cy0
    mapc = np.asarray(mapf[cy0:cy1, cx0:cx1]).copy()
    crownc = np.asarray(crownf[cy0:cy1, cx0:cx1]) > 0
    shops = [(x - cx0, y - cy0, n) for x, y, n in shops_all if -40 < x - cx0 < cw + 40 and -40 < y - cy0 < ch + 40]
    S.setup(cx0, cy0, cw, ch, mapc, shops)
    B = mapc.copy()
    ZB = np.full((ch, cw), -1e9, np.float32)
    if not S.GROUND_OK: ground_without_crowns(B, crownc)
    # будинки, що можуть торкнутися полотна (фасад угору до ~MB пікс, тінь праворуч до ~ML)
    sel = [o for o in BL if o['bb'][2] >= cx0 - 4 and o['bb'][0] <= cx1 + 4 and o['bb'][3] >= cy0 - 4 and o['bb'][1] <= cy1 + 4]
    for o in sel: clip_footprint(o, surff)
    # дороги -> відстань до дороги (пікс)
    rm = np.ones((ch, cw), np.uint8)
    for P_, wd, bb in ROADS:
        if bb[2] < cx0 - 40 or bb[0] > cx1 + 40 or bb[3] < cy0 - 40 or bb[1] > cy1 + 40: continue
        cv2.polylines(rm, [np.round(P_ - [cx0, cy0]).astype(np.int32)], False, 0, wd)
    rdist = cv2.distanceTransform(rm, cv2.DIST_L2, 3)
    def rd(x, y): return rdist[int(np.clip(y, 0, ch - 1)), int(np.clip(x, 0, cw - 1))]
    # кіоски/будки біля дороги: прибрати, землю під ними домалювати з околиці; дрібне у дворах — сараї
    kmask = np.zeros((ch, cw), np.uint8)
    cmask_polys = []
    bm = np.zeros((ch, cw), np.uint8)
    blist = []
    for o in sel:
        P = (o['P'] - np.array([cx0, cy0], np.float32)).astype(np.float32)
        if len(P) < 3: continue
        cv2.fillPoly(bm, [np.round(P).astype(np.int32)], 1)
        if o['a'] < KIOSK_M2 and (o['a'] < 6 or rd(*P.mean(0)) < 8 / S.MPP):
            cv2.fillPoly(kmask, [np.round(P).astype(np.int32)], 1); continue
        rb, _ = S.roof_colors(0, o['b'], P)
        if rb is None: continue
        h = o['b']['h']; floors = max(1, int(round(h / 3.0)))
        tp = S.btype(o['b'], floors, o['a'])
        if o['b'].get('style') == 'brick2' and tp in ('brick', 'old', 'khrush', 'brezh', 'store'): tp = 'brezh'   # весь комплекс — один тип
        bt_ = o['b'].get('t', {}).get('building', 'yes')
        if tp == 'shed' and o['a'] < 60 and bt_ not in ('garages', 'kiosk', 'service'): tp = 'yardshed'
        if o['a'] < KIOSK_M2: tp = 'yardshed'
        if tp in ('shed', 'yardshed'): floors = 1
        if tp in S.CIVIC_MAXFL: floors = min(floors, S.CIVIC_MAXFL[tp])
        if tp == 'univ' and floors < 3 and o['a'] > 800: floors = 3
        if tp == 'school' and floors < 3: floors = 3 if o['a'] > 500 else 2
        if tp == 'canopy':
            floors = 2
            if o['a'] >= 40: cmask_polys.append(np.round(P).astype(np.int32))   # навіс прозорий: стерти «дах» зі землі під ним
        if tp == 'house':                                              # хата: 1 поверх, 2 — лише за OSM або високою тінню
            hs_ = o['b'].get('h_src')
            two = (hs_ == 'osm' and h >= 6) or (hs_ in ('shadow', None) and 7.5 <= h <= 12) or (o['src'] == 'sat' and h >= 7.5)
            floors = 2 if two else 1
        lm = None
        for lx_, ly_, lk in S.LMK:
            if lk == 'tower': continue
            if cv2.pointPolygonTest(P, (float(lx_ - cx0), float(ly_ - cy0)), True) > -25: lm = lk
        ov_ = o['b'].get('ovr') or {}
        if ov_.get('lm'): lm = ov_['lm']
        if o['b'].get('use') == 'fuel' and tp == 'store': floors = 1
        if lm == 'cinema': floors = 4
        if lm == 'mall': floors = 6
        if lm == 'depot': floors = 4
        if ov_.get('floors'): floors = int(ov_['floors'])
        if ov_.get('type'): tp = ov_['type']
        seed = int(o['bb'][0] * 7 + o['bb'][1] * 13)                    # стабільне «випадкове» для будинку між плитками
        hp = floors * S.FLOOR
        if tp == 'house' and not lm: hp = int(S.zpx(3.2 * floors + 2.5))           # стіни + схилий дах
        if tp == 'yardshed': hp = int(S.zpx(3.2))
        blist.append(dict(i=seed, b=o['b'], P=P.astype(np.float32), rb=rb, floors=floors, tp=tp, hp=hp, lm=lm))
    for Pc_ in cmask_polys:                                            # земля під навісом: колір з околиці (асфальт/ґрунт), а не запечений дах
        mm_ = np.zeros(kmask.shape, np.uint8); cv2.fillPoly(mm_, [Pc_], 1)
        noise = np.random.RandomState(int(Pc_[:, 0].sum()) & 0xffff).randint(-4, 5, B.shape[:2])[..., None]
        sel_ = mm_.astype(bool)                                         # під навісом (АЗС, парковка) — асфальт/бетон
        B[sel_] = np.clip(np.array((112, 114, 118))[None, :] + noise[sel_], 0, 255).astype(np.uint8)
    if kmask.any():
        km = cv2.dilate(kmask, np.ones((5, 5), np.uint8))
        B = cv2.inpaint(B, km, 4, cv2.INPAINT_TELEA)
    blist = S.split_compose(blist)
    for o in blist:
        q_ = o['P']; a_ = o['b'].get('area') or o.get('a', 0)
        if len(q_) >= 40 and o['b'].get('t', {}).get('building') == 'retail':           # круглі павільйони Продовольчого ринку
            (ccx, ccy), rr_ = cv2.minEnclosingCircle(q_.astype(np.float32))
            if cv2.contourArea(q_.astype(np.float32)) / (np.pi * rr_ * rr_) > 0.9 and 1000 < a_ < 2600:
                o['rynok'] = True; o['hp'] = int(S.zpx(12)); o['rc'] = (ccx, ccy, rr_)
    rc_ = [o['rc'] for o in blist if o.get('rynok')]
    if rc_:                                                            # дублі контурів (MS, прибудови) всередині павільйону не малюємо
        for o in blist:
            if o.get('rynok'): continue
            mx_, my_ = o['P'].mean(0)
            if any(np.hypot(mx_ - a, my_ - b) < 1.15 * r for a, b, r in rc_) and abs(cv2.contourArea(o['P'].astype(np.float32))) * S.MPP ** 2 < 3000: o['skip'] = True
        blist = [o for o in blist if not o.get('skip')]
    for o in blist:
        if cv2.pointPolygonTest(o['P'], (float(S.MB_NODE[0] - cx0), float(S.MB_NODE[1] - cy0)), False) >= 0:
            o['montblanc'] = True; o['hp'] = int(S.zpx(30))
    # тіні будинків
    for o in blist:
        sh_ = np.round(o['P'] + [(S.zpx(33) if o.get('tower') else o['hp']) * 0.45, 2]).astype(np.int32)
        xa, ya, xb, yb = S._win(np.vstack([o['P'], sh_]), 2)
        if xb <= xa or yb <= ya: continue
        ms = np.zeros((yb - ya, xb - xa), np.uint8)
        cv2.fillPoly(ms, [sh_ - [xa, ya]], 1); cv2.fillPoly(ms, [np.round(o['P'] - [xa, ya]).astype(np.int32)], 1)
        w_ = B[ya:yb, xa:xb]; mm = ms.astype(bool); w_[mm] = (w_[mm] * 0.74).astype(np.uint8)
    # паркани: шматки до ~3 м, кожен зі своєю «глибиною» (низ), щоб правильно ховатися за будинками / перед ними
    bmd = cv2.dilate(bm, np.ones((9, 9), np.uint8))
    items = [(o['P'][:, 1].max(), 0, o) for o in blist]
    items += fence_items(surff, cx0, cy0, cx1, cy1, rdist, bmd, crownc, blist)
    i0, i1 = np.searchsorted(TREES[:, 0], cx0 - 40), np.searchsorted(TREES[:, 0], cx1 + 40)
    tl_ = [(x - cx0, y - cy0, rr, k) for x, y, rr, k in TREES[i0:i1] if cy0 - 40 <= y <= cy1 + 80]
    tree_shadows(B, tl_)
    items += [(t[1], 2, t) for t in tl_]
    # будинки й паркани від дальніх (північ) до ближніх
    for base_y, kind, o in order_items(items):
        if kind == 2:
            x, y, rr, k = o
            xa, ya = max(0, int(x - rr) - 6), max(0, int(y - rr * 3.4) - 12)
            xb, yb = min(cw, int(x + rr) + 6), min(ch, int(y + rr * 0.8) + 4)
            if xb <= xa or yb <= ya: continue
            B0 = B[ya:yb, xa:xb].copy()
            draw_tree(B, x, y, rr, k)
            ch_ = (B[ya:yb, xa:xb] != B0).any(2)
            ZB[ya:yb, xa:xb][ch_] = base_y
            continue
        if kind == 1:
            p0, p1, fs, street, gate = o
            P2 = np.array([p0, p1])
            xa, ya, xb, yb = S._win(P2, 3, S.zpx(2.2) + 2)
            if xb <= xa or yb <= ya: continue
            B0 = B[ya:yb, xa:xb].copy()
            S.draw_fence_piece(B, p0, p1, fs, street, gate)
            ch_ = (B[ya:yb, xa:xb] != B0).any(2)
            ZB[ya:yb, xa:xb][ch_] = base_y
            continue
        lift = S.zpx(70) if (o.get('montblanc') or o.get('tower')) else o['hp']
        xa, ya, xb, yb = S._win(o['P'], 4, lift + 20)
        if xb <= xa or yb <= ya: continue
        B0 = B[ya:yb, xa:xb].copy()
        draw_building(B, o)
        ch_ = (B[ya:yb, xa:xb] != B0).any(2)
        ZB[ya:yb, xa:xb][ch_] = base_y
    # крони з карти: поверх будинків північніше, під тими, що південніше
    over = ZB > -1e8
    oy, ox = ty - cy0, tx - cx0
    tw, th = min(T, W - tx), min(T, H - ty)
    return B[oy:oy + th, ox:ox + tw], over[oy:oy + th, ox:ox + tw]


def order_items(items):
    """порядок малювання: за низом контуру (північ → південь), а для будинків, що торкаються або перекриваються на екрані, —
    за геометрією: той, що на північ від сусіда в спільних стовпчиках, малюється раніше (інакше фасад лізе на дах сусіда)"""
    import heapq
    from shapely.geometry import Polygon, LineString, box
    from shapely.strtree import STRtree
    its = sorted(items, key=lambda z: z[0])
    bi = [k for k, it in enumerate(its) if it[1] == 0 and len(it[2]['P']) >= 3]
    if len(bi) < 2: return its
    polys, boxes = {}, []
    for k in bi:
        o = its[k][2]
        try: p = Polygon(o['P']).buffer(0)
        except Exception: p = Polygon()
        if p.is_empty or p.geom_type != 'Polygon': p = Polygon(); 
        polys[k] = p
        lift = S.zpx(70) if (o.get('montblanc') or o.get('tower')) else o['hp']
        x0, y0, x1, y1 = o['P'][:, 0].min(), o['P'][:, 1].min(), o['P'][:, 0].max(), o['P'][:, 1].max()
        boxes.append(box(x0 - 1, y0 - lift - 1, x1 + 1, y1 + 1))
    tr = STRtree(boxes)
    adj = {k: [] for k in range(len(its))}; indeg = [0] * len(its)
    def ymax(poly, x):
        g = poly.intersection(LineString([(x, -1e6), (x, 1e6)]))
        return None if g.is_empty else g.bounds[3]
    for a_, ka in enumerate(bi):
        pa = polys[ka]
        if pa.is_empty: continue
        for b_ in tr.query(boxes[a_]):
            b_ = int(b_)
            if b_ <= a_: continue
            kb = bi[b_]; pb = polys[kb]
            if pb.is_empty: continue
            lo, hi = max(pa.bounds[0], pb.bounds[0]), min(pa.bounds[2], pb.bounds[2])
            if hi - lo < 2: continue
            vote = 0
            for x in np.linspace(lo + 0.5, hi - 0.5, 9):
                ya, yb = ymax(pa, x), ymax(pb, x)
                if ya is None or yb is None or abs(ya - yb) < 1.5: continue
                vote += 1 if ya > yb else -1                           # ya > yb: A південніше → A попереду (малюється пізніше)
            if vote == 0: continue
            first, second = (kb, ka) if vote > 0 else (ka, kb)
            adj[first].append(second); indeg[second] += 1
    h = [k for k in range(len(its)) if indeg[k] == 0]; heapq.heapify(h)
    done = [False] * len(its); out = []
    while len(out) < len(its):
        if not h:                                                      # цикл — беремо найменший за низом
            k = min(i for i in range(len(its)) if not done[i])
        else:
            k = heapq.heappop(h)
            if done[k]: continue
        done[k] = True; out.append(its[k])
        for m in adj[k]:
            indeg[m] -= 1
            if indeg[m] == 0 and not done[m]: heapq.heappush(h, m)
    return out


def fence_items(surff, cx0, cy0, cx1, cy1, rdist, bmd, crownc, blist):
    """паркани приватного сектору: край тротуару з боку дворів (surf: 3 тротуар, 4 бордюр), лише біля хат.
    Кожна ділянка (найближча хата) — свій паркан; ворота — навпроти хати."""
    if surff is None: return []
    ch, cw = rdist.shape
    hs = [o for o in blist if o['tp'] == 'house']
    if not hs: return []
    sf = np.asarray(surff[cy0:cy1, cx0:cx1])
    side = np.isin(sf, (3, 4)).astype(np.uint8)
    yard = sf == 1                                                              # ґрунт/трава двору
    hm = np.zeros((ch, cw), np.uint8)
    for o in hs: cv2.fillPoly(hm, [np.round(o['P']).astype(np.int32)], 1)
    hd = cv2.distanceTransform(1 - hm, cv2.DIST_L2, 3)
    k_ = int(4 / S.MPP) | 1
    nos = cv2.dilate(side, np.ones((k_, k_), np.uint8)) == 0                     # вулиця без тротуару — паркан біля краю дороги
    d5 = cv2.dilate(side, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    d3 = cv2.dilate(side, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    near = (d5 > 0) & (d3 == 0)                                                  # смуга 2–3 пікс за краєм тротуару, з боку двору
    edge = (yard & (((near) & (rdist >= 3)) | (nos & (rdist >= 3) & (rdist < 5)))) & (rdist < 14 / S.MPP) & (hd < 22 / S.MPP) & (bmd == 0)
    if not edge.any(): return []
    edge = cv2.ximgproc.thinning(edge.astype(np.uint8) * 255) > 0               # тонка лінія: без «туди й назад»
    HC = np.array([o['P'].mean(0) for o in hs], np.float32)
    cnts, _ = cv2.findContours(edge.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pieces = []
    for cn in cnts:
        if len(cn) < 12: continue
        q = cv2.approxPolyDP(cn.astype(np.float32), 1.0, False).reshape(-1, 2).astype(np.float32)
        for k in range(len(q) - 1):
            a, c = q[k], q[k + 1]; L = np.hypot(*(c - a))
            n = max(1, int(np.ceil(L / 8)))
            for j in range(n):
                p0, p1 = a + (c - a) * j / n, a + (c - a) * (j + 1) / n
                m = (p0 + p1) / 2
                d = np.hypot(*(HC - m).T); h = int(np.argmin(d))
                if d[h] > 30 / S.MPP: continue
                pieces.append((p0, p1, h, float(d[h])))
    occ = np.zeros((ch, cw), np.uint8); kept = []                                # без накладання: шматок, що вже покритий, пропускаємо
    for pc in sorted(pieces, key=lambda z: z[3]):
        p0, p1 = pc[0], pc[1]
        pts = [p0 + (p1 - p0) * t for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
        if sum(occ[int(np.clip(p[1], 0, ch - 1)), int(np.clip(p[0], 0, cw - 1))] > 0 for p in pts) >= 3: continue
        cv2.line(occ, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), 1, 5)
        kept.append(pc)
    pieces = kept
    # ворота: шматок, найближчий до хати
    best = {}
    for i, (p0, p1, h, d) in enumerate(pieces):
        if h not in best or d < pieces[best[h]][3]: best[h] = i
    gm = {h: (pieces[i][0] + pieces[i][1]) / 2 for h, i in best.items()}
    out = []
    for p0, p1, h, d in pieces:
        rs = random.Random(hs[h]['i'] * 7 + 3); fs = S.fence_style(rs)
        gate = np.hypot(*((p0 + p1) / 2 - gm[h])) * S.MPP < 1.8
        out.append((max(p0[1], p1[1]) + 0.5, 1, (p0, p1, fs, True, gate)))
    return out


def draw_building(B, o):
    if o.get('montblanc'):
        S.draw_montblanc(B, o['P']); return
    if o.get('tower'):
        Pc = o['P']; cx_, cy_ = Pc.mean(0)
        S.draw_tower(B, cx_, cy_, 0.0, o['ang'], np.sqrt(abs(cv2.contourArea(Pc)))); return
    if o.get('rynok'):
        S.draw_rynok(B, o['P'], o['rb']); return
    P, floors, tp, hp = o['P'], o['floors'], o['tp'], o['hp']
    rs = random.Random(o['i'])
    if tp == 'house' and not o.get('lm') and os.environ.get('OLDHOUSE') != '1':
        S.draw_house(B, P, o['rb'], rs, floors); return
    if tp == 'yardshed':
        S.draw_house(B, P, o['rb'], rs, 1, shed=True); return
    rg = random.Random(o['b']['gseed']) if o['b'].get('gseed') else rs          # секції одного комплексу — спільні колір і матеріал
    sch = S.panel_scheme(rg, tp, o['b'].get('style')) if tp in ('khrush', 'brezh') else None
    wall = sch['wall'] if sch else S.jit(S.PAL[tp][rg.randrange(len(S.PAL[tp]))], rg, 6)
    n = len(P)
    area2 = sum(P[k][0] * P[(k + 1) % n][1] - P[(k + 1) % n][0] * P[k][1] for k in range(n))
    sgn = 1 if area2 > 0 else -1
    shop_here = [s for s in S.shops if cv2.pointPolygonTest(P, (float(s[0]), float(s[1])), True) > -16]
    shop_col = S.SHOP_COLS[rs.randrange(len(S.SHOP_COLS))] if shop_here else None
    walls = []
    for k in range(n):
        a, c = P[k], P[(k + 1) % n]
        dx, dy = c[0] - a[0], c[1] - a[1]
        nx, ny = dy * sgn, -dx * sgn
        L = np.hypot(dx, dy)
        if L < 1 or ny <= 0: continue
        walls.append((a, c, dx, dy, nx, ny, L))
    main_k = max(range(len(walls)), key=lambda q: abs(walls[q][2])) if walls else -1
    for q, (a, c, dx, dy, nx, ny, L) in enumerate(walls):
        w = int(round(abs(dx)))
        if w < 1: continue
        shade = 1.0 if ny / L > 0.8 else (0.8 if nx > 0 else 0.92)
        entr = None
        if q == main_k and tp in ('panel', 'brick', 'old', 'khrush', 'brezh') + S.CIVIC and (floors > 1 or tp in S.CIVIC):
            ncol = max(1, min(int(round(L * S.MPP / 3.2)), w // 5))
            entr = set(range(ncol // 4, ncol, max(3, ncol // 3))) if ncol >= 3 else {ncol // 2}
        Tx = S.lm_tex(o['lm'], max(w, 1), hp, q == main_k or (o.get('lm') == 'mall' and w > 120), rs) if o.get('lm') else None
        if Tx is None: Tx = S.wall_tex(tp, max(w, 1), floors, L * S.MPP, rs, wall, shop_col if (shop_here and q == main_k) else None, entr, sch)
        if dx < 0 and (not o.get('lm') or o.get('lm') in ('hotel', 'glassmall')): Tx = Tx[:, ::-1]
        aa, cc = (a, c) if dx > 0 else (c, a)
        S.blit_wall(B, aa, cc, Tx, shade)
        for p_ in ((aa, cc) if tp != 'canopy' else ()):                    # навіс: прозорий, без вертикальних ребер
            X, Y = int(round(p_[0])), int(round(p_[1]))
            if 0 <= X < S.W: B[max(0, Y - hp):max(0, min(S.H, Y)), X] = S.dark(wall, 0.5)
    S.draw_roof_flat(B, o['b'], P, (84, 130, 104) if tp == 'church' else (70, 120, 176) if o.get('lm') == 'glassmall' else o['rb'], dy=hp, ridge=bool(o['b'].get('merged')))


def main():
    lim = [int(v) for v in sys.argv[1:5]] if len(sys.argv) >= 5 else None
    mapf = load_ground(); H, W = mapf.shape[:2]
    crownf = np.load('build/crown.npy', mmap_mode='r')
    md = json.load(open('build/mapdata.json', encoding='utf-8'))
    surff = np.load('build/surf.npy', mmap_mode='r')
    shops_all = [(s['x'], s['y'], s['name']) for s in md['shops']]
    t0 = time.time()
    BL = load_buildings()
    print('будівель %d (кіосків < %d м²: %d), %.0f с' % (len(BL), KIOSK_M2, sum(o['a'] < KIOSK_M2 for o in BL), time.time() - t0), flush=True)
    mode = 'r+' if os.path.exists('build/city34_rgb.npy') else 'w+'
    out = open_memmap('build/city34_rgb.npy', mode, np.uint8, (H, W, 3)) if mode == 'w+' else np.load('build/city34_rgb.npy', mmap_mode='r+')
    ov = open_memmap('build/city34_over.npy', mode, np.uint8, (H, W)) if mode == 'w+' else np.load('build/city34_over.npy', mmap_mode='r+')
    if mode == 'w+':
        for r0 in range(0, H, 1024): out[r0:r0 + 1024] = mapf[r0:r0 + 1024]
    jobs = tile_jobs(W, H, lim)
    for k, (tx, ty) in enumerate(jobs):
        t1 = time.time()
        rgb, over = render_tile(tx, ty, BL, mapf, crownf, shops_all, W, H, surff)
        out[ty:ty + rgb.shape[0], tx:tx + rgb.shape[1]] = rgb
        ov[ty:ty + rgb.shape[0], tx:tx + rgb.shape[1]] = over
        print('  плитка %d/%d (%d,%d) %.1f с' % (k + 1, len(jobs), tx, ty, time.time() - t1), flush=True)
    out.flush(); ov.flush()
    print('готово за %.0f хв' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
