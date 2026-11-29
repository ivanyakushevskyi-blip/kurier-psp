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

T = 1024
ML, MR, MT, MB = 90, 16, 16, 200          # запас: тінь праворуч, фасади ростуть угору (будинки знизу плитки)
KIOSK_M2 = 30.0


def load_buildings():
    D = CD.data(); K = CD.K; MPP = CD.MPP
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


def tile_jobs(W, H, lim=None):
    js = []
    for ty in range(0, H, T):
        for tx in range(0, W, T):
            if lim and (tx + T < lim[0] or tx > lim[2] or ty + T < lim[1] or ty > lim[3]): continue
            js.append((tx, ty))
    return js


def render_tile(tx, ty, BL, mapf, crownf, shops_all, W, H):
    cx0, cy0 = max(0, tx - ML), max(0, ty - MT)
    cx1, cy1 = min(W, tx + T + MR), min(H, ty + T + MB)
    cw, ch = cx1 - cx0, cy1 - cy0
    mapc = np.asarray(mapf[cy0:cy1, cx0:cx1]).copy()
    crownc = np.asarray(crownf[cy0:cy1, cx0:cx1]) > 0
    shops = [(x - cx0, y - cy0, n) for x, y, n in shops_all if -40 < x - cx0 < cw + 40 and -40 < y - cy0 < ch + 40]
    S.setup(cx0, cy0, cw, ch, mapc, shops)
    B = mapc.copy()
    ZB = np.full((ch, cw), -1e9, np.float32)
    # будинки, що можуть торкнутися полотна (фасад угору до ~MB пікс, тінь праворуч до ~ML)
    sel = [o for o in BL if o['bb'][2] >= cx0 - 4 and o['bb'][0] <= cx1 + 4 and o['bb'][3] >= cy0 - 4 and o['bb'][1] <= cy1 + 4]
    # кіоски/будки: прибрати, землю під ними домалювати з околиці
    kmask = np.zeros((ch, cw), np.uint8)
    blist = []
    for o in sel:
        P = (o['P'] - np.array([cx0, cy0], np.float32)).astype(np.float32)
        if len(P) < 3: continue
        if o['a'] < KIOSK_M2:
            cv2.fillPoly(kmask, [np.round(P).astype(np.int32)], 1); continue
        rb, _ = S.roof_colors(0, o['b'], P)
        if rb is None: continue
        h = o['b']['h']; floors = max(1, int(round(h / 3.0)))
        tp = S.btype(o['b'], floors, o['a'])
        if tp == 'shed': floors = 1
        if tp == 'canopy': floors = 2
        if tp == 'house':                                              # хата: 1 поверх, 2 — лише за OSM або високою тінню
            hs_ = o['b'].get('h_src')
            two = (hs_ == 'osm' and h >= 6) or (hs_ in ('shadow', None) and 7.5 <= h <= 12) or (o['src'] == 'sat' and h >= 7.5)
            floors = 2 if two else 1
        lm = None
        for lx_, ly_, lk in S.LMK:
            if lk == 'tower': continue
            if cv2.pointPolygonTest(P, (float(lx_ - cx0), float(ly_ - cy0)), True) > -25: lm = lk
        if lm == 'cinema': floors = 4
        if lm == 'mall': floors = 6
        if lm == 'depot': floors = 4
        seed = int(o['bb'][0] * 7 + o['bb'][1] * 13)                    # стабільне «випадкове» для будинку між плитками
        hp = floors * S.FLOOR
        if tp == 'house' and not lm: hp = int(S.zpx(3.2 * floors + 2.5))           # стіни + схилий дах
        blist.append(dict(i=seed, b=o['b'], P=P.astype(np.float32), rb=rb, floors=floors, tp=tp, hp=hp, lm=lm))
    if kmask.any():
        km = cv2.dilate(kmask, np.ones((5, 5), np.uint8))
        B = cv2.inpaint(B, km, 4, cv2.INPAINT_TELEA)
    blist = S.split_compose(blist)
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
    # будинки від дальніх (північ) до ближніх
    for o in sorted(blist, key=lambda z: z['P'][:, 1].max()):
        base_y = o['P'][:, 1].max()
        lift = S.zpx(70) if (o.get('montblanc') or o.get('tower')) else o['hp']
        xa, ya, xb, yb = S._win(o['P'], 4, lift + 20)
        if xb <= xa or yb <= ya: continue
        B0 = B[ya:yb, xa:xb].copy()
        draw_building(B, o)
        ch_ = (B[ya:yb, xa:xb] != B0).any(2)
        ZB[ya:yb, xa:xb][ch_] = base_y
    # крони з карти: поверх будинків північніше, під тими, що південніше
    yy = np.arange(ch, dtype=np.float32)[:, None] + 4
    cm = crownc & (ZB < yy)
    B[cm] = mapc[cm]
    over = (ZB > -1e8) | cm
    oy, ox = ty - cy0, tx - cx0
    tw, th = min(T, W - tx), min(T, H - ty)
    return B[oy:oy + th, ox:ox + tw], over[oy:oy + th, ox:ox + tw]


def draw_building(B, o):
    if o.get('montblanc'):
        S.draw_montblanc(B, o['P']); return
    if o.get('tower'):
        Pc = o['P']; cx_, cy_ = Pc.mean(0)
        S.draw_tower(B, cx_, cy_, 0.0, o['ang'], np.sqrt(abs(cv2.contourArea(Pc)))); return
    P, floors, tp, hp = o['P'], o['floors'], o['tp'], o['hp']
    rs = random.Random(o['i'])
    if tp == 'house' and not o.get('lm') and os.environ.get('OLDHOUSE') != '1':
        S.draw_house(B, P, o['rb'], rs, floors); return
    wall = S.jit(S.PAL[tp][rs.randrange(len(S.PAL[tp]))], rs, 6)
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
        if q == main_k and tp in ('panel', 'brick', 'old') and floors > 1:
            ncol = max(1, min(int(round(L * S.MPP / 3.2)), w // 5))
            entr = set(range(ncol // 4, ncol, max(3, ncol // 3))) if ncol >= 3 else {ncol // 2}
        Tx = S.lm_tex(o['lm'], max(w, 1), hp, q == main_k or (o.get('lm') == 'mall' and w > 120), rs) if o.get('lm') else None
        if Tx is None: Tx = S.wall_tex(tp, max(w, 1), floors, L * S.MPP, rs, wall, shop_col if (shop_here and q == main_k) else None, entr)
        if dx < 0 and not o.get('lm'): Tx = Tx[:, ::-1]
        aa, cc = (a, c) if dx > 0 else (c, a)
        S.blit_wall(B, aa, cc, Tx, shade)
        for p_ in (aa, cc):
            X, Y = int(round(p_[0])), int(round(p_[1]))
            if 0 <= X < S.W: B[max(0, Y - hp):max(0, min(S.H, Y)), X] = S.dark(wall, 0.5)
    S.draw_roof_flat(B, o['b'], P, o['rb'], dy=hp)


def main():
    lim = [int(v) for v in sys.argv[1:5]] if len(sys.argv) >= 5 else None
    mapf = np.load('build/map_rgb.npy', mmap_mode='r'); H, W = mapf.shape[:2]
    crownf = np.load('build/crown.npy', mmap_mode='r')
    md = json.load(open('build/mapdata.json', encoding='utf-8'))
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
        rgb, over = render_tile(tx, ty, BL, mapf, crownf, shops_all, W, H)
        out[ty:ty + rgb.shape[0], tx:tx + rgb.shape[1]] = rgb
        ov[ty:ty + rgb.shape[0], tx:tx + rgb.shape[1]] = over
        print('  плитка %d/%d (%d,%d) %.1f с' % (k + 1, len(jobs), tx, ty, time.time() - t1), flush=True)
    out.flush(); ov.flush()
    print('готово за %.0f хв' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
