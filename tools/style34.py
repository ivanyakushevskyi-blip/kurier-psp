"""Бібліотека стилю 3/4 (29.11.2026) — функції з прототипу tools/proto_style.py (витягнуті автоматично, далі правити ТУТ).
Глобальні змінні ділянки (W, H, x0, y0, img, shops) задає setup() перед малюванням; city34.py малює все місто плитками.
"""
import os, sys, json, random
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import citydraw as CD
MPP = CD.MPP
W = H = x0 = y0 = 0
img = None          # джерело кольорів дахів (готова карта)
shops = []          # заклади в локальних координатах (x, y, назва)


def setup(x0_, y0_, W_, H_, img_, shops_):
    global x0, y0, W, H, img, shops, LUM
    x0, y0, W, H, img, shops = x0_, y0_, W_, H_, img_, shops_
    LUM = img.astype(np.float32).mean(2)

G = dict(zip('YARD GRASS WATER SIDE ROAD PATH PED RAIL DIRT PITCH TRACK PARK PAVED WOOD SAND'.split(), range(1, 16)))

def dark(c, k): return tuple(int(max(0, min(255, v * k))) for v in c)

LUM = None          # яскравість img (рахується раз на ділянку в setup)


def _win(pts, pad=2, dy=0):
    a = np.array(pts, np.float32)
    xa, ya = int(np.floor(a[:, 0].min())) - pad, int(np.floor(a[:, 1].min() - dy)) - pad
    xb, yb = int(np.ceil(a[:, 0].max())) + pad + 1, int(np.ceil(a[:, 1].max())) + pad + 1
    return max(0, xa), max(0, ya), min(W, xb), min(H, yb)


def roof_colors(i, b, pts):
    """медіанний колір даху з карти в межах контуру (лише вікно навколо будинку)"""
    xa, ya, xb, yb = _win(pts)
    if xb - xa < 2 or yb - ya < 2: return None, None
    m = np.zeros((yb - ya, xb - xa), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) - [xa, ya]).astype(np.int32)], 1); m = m.astype(bool)
    if m.sum() < 4: return None, None
    return np.median(img[ya:yb, xa:xb][m].reshape(-1, 3), 0), True


def draw_roof_flat(canvas, b, pts, base, dy=0, ridge=False):
    """дах на висоті dy: 3 тони з оригінального світлотіньового малюнка карти + обведення (у вікні навколо будинку)"""
    xa, ya, xb, yb = _win(pts, 3, dy)
    if xb - xa < 2 or yb - ya < 2: return
    P = np.round(np.array(pts) - [xa, ya + dy]).astype(np.int32)
    m = np.zeros((yb - ya, xb - xa), np.uint8); cv2.fillPoly(m, [P], 1); m = m.astype(bool)
    if not m.any(): return
    m0 = np.zeros_like(m, np.uint8); cv2.fillPoly(m0, [np.round(np.array(pts) - [xa, ya]).astype(np.int32)], 1); m0 = m0.astype(bool)
    idy = int(round(dy))
    lw = LUM[ya:min(H, yb + idy), xa:xb]                                # дах зсунуто вгору: тон беремо з місця на землі
    sh = np.zeros(m.shape, np.float32); hh = min(m.shape[0], lw.shape[0] - idy) if lw.shape[0] > idy else 0
    if hh > 0: sh[:hh] = lw[idy:idy + hh]
    l0 = LUM[ya:yb, xa:xb][m0] if m0.any() else sh[m]
    lo, hi = np.percentile(l0, 30), np.percentile(l0, 70)
    t = np.where(sh < lo, 0.84, np.where(sh > hi, 1.1, 1.0))
    if ridge:                                                          # об'єднаний будинок: старий малюнок карти має сліди розрізу — дах за гребенем уздовж довшої сторони
        (rcx, rcy), (rw_, rh_), ang_ = cv2.minAreaRect(P.astype(np.float32))
        if rw_ < rh_: ang_ += 90.0; rw_, rh_ = rh_, rw_
        ux, uy = np.cos(np.radians(ang_)), np.sin(np.radians(ang_))
        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
        side = (xx - rcx) * (-uy) + (yy - rcy) * ux                    # знак — з якого боку від гребеня
        t = np.where(side > 0, 0.9, 1.08).astype(np.float32)
        t = np.where(np.abs(side) < 1.2, 1.18, t)
    col = np.array(base, np.float32)
    cw = canvas[ya:yb, xa:xb]
    cw[m] = np.clip(col * t[m][:, None], 0, 255).astype(np.uint8)
    ed = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    cw[ed] = dark(base, 0.5)

KV = 0.62

FLOOR = int(round(3.0 / MPP * KV))                                     # 7 пікс на поверх

def jit(c, rs, a=8): return tuple(int(np.clip(v + rs.randint(-a, a), 0, 255)) for v in c)

def btype(b, floors, area_m2):
    bt = b.get('t', {}).get('building', 'yes')
    if bt in ('roof', 'carport'): return 'canopy'
    u = b.get('use')                                                   # призначення з OSM (poi34): має пріоритет над площею й поверхами
    if u in USE_TYPE and area_m2 >= 25: return USE_TYPE[u]
    if bt in ('garage', 'garages', 'shed', 'kiosk', 'service') or area_m2 < 25: return 'shed'
    if bt in ('retail', 'commercial', 'supermarket', 'mall') or area_m2 > 3000: return 'store'
    if bt in ('house', 'detached', 'semidetached_house', 'terrace') or (floors <= 2 and area_m2 < 220): return 'house'
    if floors >= 6 and bt in ('commercial', 'retail', 'office', 'yes') and area_m2 > 1500: return 'glass'
    asp, long_m = _shape(b, area_m2)
    short_m = long_m / asp if asp > 0 else 0
    if floors >= 9: return 'brezh'                                     # брежнівка/висотка: секції зі смугами сходових клітин
    if floors >= 7 and asp >= 2.2 and short_m >= 9: return 'brezh'
    if 4 <= floors <= 6 and asp >= 2.2 and long_m >= 25 and 9 <= short_m <= 16: return 'khrush'   # хрущовка: довга смуга з під'їздами
    if floors >= 4: return 'brick'
    return 'old'

USE_TYPE = {'kinder': 'kinder', 'school': 'school', 'univ': 'univ', 'hospital': 'hospital', 'clinic': 'hospital', 'church': 'church',
            'gov': 'gov', 'culture': 'culture', 'hotel': 'hotel', 'industrial': 'shed', 'sport': 'sport', 'fuel': 'store'}
CIVIC = ('kinder', 'school', 'univ', 'hospital', 'church', 'gov', 'culture', 'hotel', 'sport')
CIVIC_MAXFL = {'kinder': 2, 'school': 4, 'univ': 5, 'hospital': 5, 'church': 3, 'gov': 4, 'culture': 3, 'hotel': 6, 'sport': 2}
KINDER_WALLS = [(246, 224, 150), (190, 224, 170), (170, 206, 232), (244, 196, 160), (238, 178, 178), (252, 238, 190)]
KINDER_ACC = [(214, 70, 60), (60, 140, 200), (80, 170, 90), (240, 160, 40)]

def _shape(b, area_m2):
    """(подовженість, довша сторона в м) за мінімальним прямокутником контуру"""
    q = b.get('q')
    if q is None or len(q) < 3: return 1.0, 0.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(np.array(q, np.float32).reshape(-1, 2))
    lo, hi = max(1e-3, min(rw, rh)), max(rw, rh)
    asp = hi / lo
    return asp, (area_m2 / asp) ** 0.5 * asp if area_m2 > 0 else 0.0

PAL = {
    'panel': [(208, 210, 204), (198, 204, 206), (214, 210, 198)],
    'brezh': [(204, 204, 198)], 'khrush': [(206, 204, 194)],           # колір задає panel_scheme
    'brick': [(186, 116, 92), (210, 190, 152), (196, 178, 150), (178, 122, 98)],
    'old':   [(226, 196, 170), (232, 214, 160), (196, 214, 196), (226, 204, 196), (214, 206, 186)],
    'house': [(236, 226, 200), (230, 214, 178), (214, 224, 206), (240, 236, 226), (222, 204, 184)],
    'shed':  [(150, 156, 160), (168, 160, 146), (132, 140, 146)],
    'glass': [(120, 150, 172), (110, 140, 160), (140, 160, 170)],
    'store': [(222, 224, 222), (210, 214, 216), (226, 220, 206)],
    'canopy': [(236, 236, 232)],
    'kinder': KINDER_WALLS, 'school': [(236, 222, 176), (226, 206, 160), (232, 232, 220), (214, 190, 150)],
    'univ': [(222, 204, 170), (206, 176, 150), (232, 226, 210), (190, 160, 130)],
    'hospital': [(236, 238, 236), (226, 232, 238), (238, 232, 218)],
    'church': [(244, 242, 234), (238, 232, 214), (228, 236, 244)],
    'gov': [(236, 226, 196), (222, 214, 196), (232, 236, 240), (210, 204, 190)],
    'culture': [(240, 232, 208), (232, 226, 214), (236, 220, 190)],
    'hotel': [(226, 214, 190), (210, 206, 200), (236, 228, 208)],
    'sport': [(206, 212, 218), (222, 224, 220)],
}

GLASS, GLASS_HI, LIT = (62, 88, 118), (146, 178, 202), (236, 210, 132)

PAN_GREY = [(206, 206, 200), (198, 200, 198), (212, 208, 196), (190, 192, 190), (214, 212, 206)]
PAN_PAINT = [(232, 208, 132), (226, 214, 150), (184, 214, 168), (170, 200, 226), (210, 142, 108), (238, 226, 190), (226, 176, 150), (200, 222, 214)]
PAN_ACC_OLD = [(168, 72, 58), (150, 70, 56), (128, 92, 70), (186, 138, 84)]         # цегляно-червоний, коричневий, охра
PAN_ACC_NEW = [(150, 84, 70), (96, 104, 118), (118, 128, 90), (174, 112, 84), (92, 96, 100)]

def panel_scheme(rs, tp, style=None):
    """схема кольорів будинку-панельки: один набір на весь будинок; style='brick2' — бежева цегла з темно-коричневими смугами сходів і лоджіями"""
    if style == 'brick2':
        wall = jit((222, 176, 122), rs, 4)
        return dict(wall=wall, acc=(84, 60, 50), plinth=(92, 68, 56), painted=False, secL=15.0, stripe=4.4, loggia=True,
                    frame=(236, 232, 224), cap=(80, 58, 48), stripe_loggia=True)
    painted = rs.random() < 0.38
    if painted:
        wall = jit(PAN_PAINT[rs.randrange(len(PAN_PAINT))], rs, 5)
        acc = PAN_ACC_NEW[rs.randrange(len(PAN_ACC_NEW))] if rs.random() < 0.65 else None
        plinth = dark(acc, 0.8) if acc and rs.random() < 0.6 else dark(wall, 0.72)
    else:
        wall = jit(PAN_GREY[rs.randrange(len(PAN_GREY))], rs, 5)
        acc = PAN_ACC_OLD[rs.randrange(len(PAN_ACC_OLD))] if (tp == 'brezh' and rs.random() < 0.55) else None
        plinth = dark(wall, 0.78)
    return dict(wall=wall, acc=acc, plinth=plinth, painted=painted,
                secL=12.0 if tp == 'khrush' else 17.0, stripe=3.0 if tp == 'brezh' else 0.0,
                loggia=rs.random() < 0.6, frame=(238, 236, 228) if painted or rs.random() < 0.5 else dark(wall, 0.7))

def panel_tex(tp, w, floors, Lm, rs, sch, shop, entr):
    """панельний фасад із секціями (під'їзд = секція), смугою сходових клітин, лоджіями й швами плит"""
    hp = floors * FLOOR
    wall, acc = sch['wall'], sch['acc']
    PAD = 8; Wp = w + 2 * PAD
    T = np.zeros((hp, Wp, 3), np.uint8); T[:] = wall
    dk, lt = dark(wall, 0.84), dark(wall, 1.07)
    ppm = w / max(Lm, 1.0)
    nsec = max(1, int(round(Lm / sch['secL']))); secW = w / nsec
    sw = int(round(sch['stripe'] * ppm)) if sch['stripe'] else 0
    for s in range(nsec + 1):                                          # вертикальні шви на межах секцій
        x = PAD + min(w - 1, int(round(s * secW))); T[:, x] = dk
    for f in range(floors):                                            # горизонтальні шви плит
        T[hp - 1 - f * FLOOR, :] = dk
    pitch = 3.1 * ppm
    for s in range(nsec):
        x0 = PAD + int(round(s * secW)); x1 = PAD + int(round((s + 1) * secW))
        if sw >= 2:                                                    # смуга сходової клітки
            xs = x0 + sw // 2
            T[:, x0:x0 + sw] = acc if acc else dark(wall, 0.9)
            if acc:
                for f in range(floors):
                    yb = hp - f * FLOOR
                    if sch.get('stripe_loggia'):                       # засклені лоджії в темній смузі
                        if 0 < f < floors:
                            T[yb - 6:yb - 2, x0 + 1:x0 + sw - 1] = (150, 172, 184); T[yb - 4, x0 + 1:x0 + sw - 1] = (182, 200, 208)
                            T[yb - 2, x0:x0 + sw] = dark(acc, 0.8)
                    elif 0 < f < floors:                               # візерунок: світлі крапки між вікнами
                        T[yb - 4, x0:x0 + sw:2] = dark(acc, 1.25)
        else:
            xs = (x0 + x1) // 2
        for f in range(floors):                                        # вікна сходів: по одному на пів-поверх
            yb = hp - f * FLOOR
            if f == 0 or sch.get('stripe_loggia'): continue
            T[yb - 4:yb - 2, xs - 1:xs + 1] = GLASS
            T[yb - 4, xs - 1] = GLASS_HI
        a0 = x0 + sw; k = max(1, int((x1 - a0) / pitch))
        cw = (x1 - a0) / k
        for j in range(k):
            xc = int(a0 + (j + 0.5) * cw)
            if tp == 'khrush' and abs(xc - xs) < cw * 0.55: continue    # місце під'їзду
            ww = int(np.clip(round(cw * 0.42), 2, 4)); xw = xc - ww // 2
            for f in range(floors):
                yb = hp - f * FLOOR
                if f == 0 and (shop or entr is not None): continue
                wy0, wy1 = yb - FLOOR + 2, yb - 2
                lit = rs.random() < 0.10
                T[wy0 - 1:wy1 + 1, xw - 1:xw + ww + 1] = sch['frame']
                T[wy0:wy1, xw:xw + ww] = LIT if lit else GLASS
                if not lit: T[wy0, xw] = GLASS_HI
                if f > 0 and j % 3 == 1 and sch['loggia'] and tp == 'brezh':   # засклена лоджія стовпчиком
                    T[wy0 - 1:yb, xw - 2:xw + ww + 2] = (168, 190, 200)
                    T[wy0 - 1:wy1, xw - 2] = dark(wall, 0.6); T[wy0 - 1:wy1, xw + ww + 1] = dark(wall, 0.6)
                    T[yb - 1, xw - 2:xw + ww + 2] = dark(wall, 0.55)
                elif f > 0 and tp == 'khrush' and j % 2 == 0:                  # відкритий балкон
                    T[yb - 2, xw - 2:xw + ww + 2] = dark(wall, 1.1); T[yb - 1, xw - 2:xw + ww + 2] = (88, 92, 96)
                else:
                    T[wy1, xw - 1:xw + ww + 1] = dark(wall, 1.12)
        if entr is not None and floors > 1:                           # під'їзд: двері з козирком
            d0 = xs - 2
            T[hp - 5:hp, d0:d0 + 4] = (88, 72, 62); T[hp - 5:hp, d0 + 1:d0 + 3] = (120, 96, 76)
            T[hp - 6, d0 - 2:d0 + 6] = dark(wall, 0.5)
    T[hp - FLOOR + 1:hp, :] = np.where((T[hp - FLOOR + 1:hp, :] == np.array(wall)).all(2)[..., None], np.array(sch['plinth'], np.uint8), T[hp - FLOOR + 1:hp, :])
    if shop:                                                           # перший поверх — вітрини й вивіска
        T[hp - FLOOR + 1:hp, PAD + 1:PAD + w - 1] = GLASS
        for q in range(PAD + 2, PAD + w - 2, 7): T[hp - FLOOR + 1:hp, q] = (200, 204, 206)
        T[hp - FLOOR - 2:hp - FLOOR + 1, PAD:PAD + w] = shop
    if sch.get('cap'): T[0:3, :] = sch['cap']                          # темний парапет
    else: T[0, :] = lt; T[1, :] = dark(wall, 0.72)                     # парапет
    T[hp - 1, :] = dark(wall, 0.55)                                    # цоколь
    return T[:, PAD:PAD + w]

def civic_tex(tp, w, floors, Lm, rs, wall, entr):
    """громадські будівлі: садок, школа, університет, лікарня, церква, адміністрація, будинок культури, готель, спортзал"""
    hp = floors * FLOOR
    T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
    dk, lt = dark(wall, 0.84), dark(wall, 1.08)
    sp = {'kinder': 3.0, 'school': 2.4, 'univ': 3.0, 'hospital': 2.8, 'church': 4.5, 'gov': 3.4, 'culture': 4.2, 'hotel': 3.0, 'sport': 6.0}[tp]
    ncol = max(1, min(int(round(Lm / sp)), w // 5)) if w >= 6 else 0
    cw = w / max(ncol, 1)
    wwmax = {'kinder': 6, 'school': 6, 'hospital': 5, 'church': 2, 'culture': 4, 'sport': 7}.get(tp, 4)
    ww = int(np.clip(round(cw * (0.7 if tp in ('school', 'kinder') else 0.5)), 2, wwmax))
    fh = FLOOR - 2 if tp in ('school', 'kinder', 'sport') else FLOOR - 3                  # висота вікна
    door = None
    if tp == 'kinder': acc = KINDER_ACC[rs.randrange(len(KINDER_ACC))]
    for f in range(floors):
        yb = hp - f * FLOOR
        for j in range(ncol):
            xc = int((j + 0.5) * cw); x0_ = xc - ww // 2
            if f == 0 and entr is not None and j == ncol // 2:                              # вхід — по центру головного фасаду
                d0 = max(0, xc - 2); T[yb - 6:yb, d0:d0 + 5] = (96, 70, 54); T[yb - 7, max(0, d0 - 2):d0 + 7] = dark(wall, 0.5)
                door = xc; continue
            if tp == 'church':
                yb0 = yb - FLOOR + 1 if floors == 1 else yb - FLOOR + 2
                T[yb0:yb - 2, x0_:x0_ + ww] = (84, 108, 140); T[yb0 - 1, x0_:x0_ + ww] = (84, 108, 140); continue
            if tp == 'sport' and f == 0: continue
            wy0 = yb - FLOOR + 2; wy1 = wy0 + fh
            T[wy0 - 1:wy1 + 1, x0_ - 1:x0_ + ww + 1] = (238, 236, 228) if tp != 'hospital' else (228, 232, 236)
            T[wy0:wy1, x0_:x0_ + ww] = LIT if rs.random() < 0.1 else GLASS
            T[wy0, x0_:x0_ + ww] = GLASS_HI if tp != 'hospital' else (176, 200, 220)
            if tp in ('school', 'kinder', 'hospital') and ww >= 4: T[wy0:wy1, x0_ + ww // 2] = (230, 230, 226)   # рама
            if tp in ('gov', 'culture', 'univ') and f > 0 or (tp in ('gov', 'culture', 'univ') and f == 0): T[wy0 - 2, x0_ - 1:x0_ + ww + 1] = dark(wall, 0.72)   # перемичка
            if tp == 'hotel' and f > 0 and j % 2 == 1:                                          # балкон
                T[yb - 2, x0_ - 2:x0_ + ww + 2] = dark(wall, 1.12); T[yb - 1, x0_ - 2:x0_ + ww + 2] = (88, 92, 96)
    if tp == 'kinder':                                                                          # кольорова смуга й козирок над входом
        T[0:2, :] = acc
        if door is not None: T[hp - 8:hp - 6, max(0, door - 4):door + 5] = acc
    if tp in ('gov', 'culture', 'univ', 'school') and ncol >= 3:                              # пілястри між вікнами
        for j in range(ncol + 1):
            x = int(j * cw)
            if 0 <= x < w: T[2:hp - 2, x:x + 1] = lt
    if tp in ('culture', 'gov') and entr is not None and w >= 24:                              # портик: колони по центру + фронтон
        c0, c1 = w // 2 - int(w * 0.22), w // 2 + int(w * 0.22)
        T[hp - FLOOR * min(floors, 2):hp - 1, c0:c1] = dark(wall, 1.04)
        for x in range(c0, c1 + 1, max(3, (c1 - c0) // 6)): T[hp - FLOOR * min(floors, 2) + 2:hp - 1, x:x + 2] = (246, 244, 238)
        T[hp - FLOOR * min(floors, 2):hp - FLOOR * min(floors, 2) + 2, c0 - 1:c1 + 1] = (240, 238, 232)
    if tp == 'hospital' and entr is not None and w >= 14:                                       # червоний хрест над входом
        cx_ = w // 2; y_ = max(1, hp // 2 - 4)
        if hp >= 12: T[y_:y_ + 5, cx_:cx_ + 1] = (200, 40, 40); T[y_ + 2, cx_ - 2:cx_ + 3] = (200, 40, 40)
    if tp == 'church' and w >= 10 and entr is not None:                                         # портал і золотий хрестик
        T[hp - 8:hp - 1, w // 2 - 2:w // 2 + 3] = (110, 78, 56)
    T[0, :] = lt; T[1, :] = dk                                                                  # карниз
    T[hp - 1, :] = dark(wall, 0.58)                                                             # цоколь
    return T

def wall_tex(tp, w, floors, Lm, rs, wall, shop, entr, sch=None):
    """текстура стіни w×hp пікс (без перспективи); w — ширина на екрані, Lm — справжня довжина, м"""
    hp = floors * FLOOR
    if tp in ('khrush', 'brezh') and sch is not None and w >= 8:
        return panel_tex(tp, w, floors, Lm, rs, sch, shop, entr)
    if tp in CIVIC: return civic_tex(tp, w, floors, Lm, rs, wall, entr)
    T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
    dk, lt = dark(wall, 0.82), dark(wall, 1.08)
    yy = np.arange(hp)[:, None]
    if tp == 'brick':                                                  # цегла: рядки по 2 пікс зі зсувом
        xx = np.arange(w)[None, :]
        mortar = ((yy % 2) == 0) & (((xx + 2 * ((yy // 2) % 2)) % 4) == 0)
        T[np.broadcast_to(mortar, (hp, w))] = dk
    if tp == 'glass':                                                  # скляний фасад: сітка імпостів, відблиски
        T[:] = wall
        for f in range(floors): T[hp - 1 - f * FLOOR, :] = (206, 212, 216)
        T[:, ::4] = (196, 204, 210)
        xx = np.arange(w)[None, :]; yy2 = np.arange(hp)[:, None]
        T[((xx + yy2) % 23) < 3] = dark(wall, 1.25)
        T[hp - 1, :] = (90, 92, 96)
        return T
    if tp == 'canopy':                                                 # навіс (АЗС, зупинка): тонкий дах на колонах, під ним видно землю
        T[:] = 0; T[0:2, :] = wall; T[2, :] = dark(wall, 0.6)
        for q in range(2, w - 2, max(36, w // 4)): T[2:hp, q:q + 2] = (120, 124, 128)
        return T
    if tp == 'store':                                                  # торговий: світлі панелі, скляна вітрина знизу, пояс-вивіска
        for y in range(3, hp, 4): T[y, :] = dark(wall, 0.93)
        T[hp - FLOOR + 1:hp - 1, 1:w - 1] = GLASS
        for q in range(2, w - 2, 6): T[hp - FLOOR + 1:hp - 1, q] = (200, 204, 206)
        for q in range(0, w - 3, 11): T[hp - FLOOR + 2, q + 1:q + 3] = GLASS_HI
        T[0:3, :] = shop if shop else (70, 110, 160); T[3, :] = dark(wall, 0.6)
        T[hp - 1, :] = dark(wall, 0.5)
        return T
    if tp == 'shed':                                                   # профнастил: вертикальні смуги
        T[:, ::2] = dk
        if w >= 8: T[hp - 5:hp, w // 2 - 3:w // 2 + 3] = dark(wall, 0.6); T[hp - 5:hp, w // 2 - 3:w // 2 + 3:2] = dark(wall, 0.5)
        return T
    # колонки вікон: за справжньою довжиною, але не густіше ніж 5 пікс на екрані
    ncol = max(1, min(int(round(Lm / 3.2)), w // 5))
    if w < 6: ncol = 0
    cw = w / max(ncol, 1); ww = int(np.clip(round(cw * 0.5), 2, 5))
    for f in range(floors):
        yb = hp - f * FLOOR                                            # низ поверху
        if tp == 'panel':
            T[yb - 1, :] = dk                                          # шов плит
        for j in range(ncol):
            xc = int((j + 0.5) * cw); x0_ = xc - ww // 2
            ground = f == 0
            if ground and shop:
                continue
            if ground and entr and j in entr:                          # під'їзд: двері + козирок
                d0 = max(0, xc - 2)
                T[yb - 5:yb, d0:d0 + 4] = (92, 66, 50); T[yb - 5:yb, d0 + 1:d0 + 3] = (120, 88, 64)
                T[yb - 6, max(0, d0 - 1):d0 + 5] = dark(wall, 0.55)
                continue
            wy0 = yb - FLOOR + 2; wy1 = yb - 2                         # 3–4 пікс заввишки
            lit = rs.random() < 0.12
            T[wy0 - 1:wy1 + 1, x0_ - 1:x0_ + ww + 1] = (236, 234, 226) if tp in ('old', 'house') else dark(wall, 0.72)
            T[wy0:wy1, x0_:x0_ + ww] = LIT if lit else GLASS
            if not lit: T[wy0, x0_] = GLASS_HI
            T[wy1, x0_ - 1:x0_ + ww + 1] = dark(wall, 1.15)            # підвіконня
            if tp == 'panel' and j % 2 == 1 and f > 0:                  # балкон
                T[yb - 2, x0_ - 2:x0_ + ww + 2] = dark(wall, 1.12); T[yb - 1, x0_ - 2:x0_ + ww + 2] = (88, 92, 96)
    if shop:                                                           # перший поверх — вітрини й вивіска
        yb = hp
        T[yb - FLOOR + 1:yb, 1:w - 1] = GLASS
        for q in range(2, w - 2, 7): T[yb - FLOOR + 1:yb, q] = (200, 204, 206)
        for q in range(0, w - 3, 9): T[yb - FLOOR + 2, q + 1:q + 3] = GLASS_HI
        sc = shop
        T[yb - FLOOR - 2:yb - FLOOR + 1, 0:w] = sc
        for q in range(2, w - 2, 2):
            if rs.random() < 0.75: T[yb - FLOOR - 1, q] = (250, 246, 236)
    if tp in ('old', 'brick') and hp > 3: T[0, :] = lt; T[1, :] = dark(wall, 0.7)   # карниз
    T[hp - 1, :] = dark(wall, 0.55)                                    # цоколь
    return T

def blit_wall(canvas, a, c, T, shade):
    """перенести текстуру на стіну a->c: стовпчики з вертикальним зсувом"""
    hp, w = T.shape[:2]
    dx, dy = c[0] - a[0], c[1] - a[1]
    xs = range(int(round(min(a[0], c[0]))), int(round(max(a[0], c[0]))))
    for X in xs:
        if not (0 <= X < W): continue
        t = (X + 0.5 - a[0]) / dx
        if not (0 <= t <= 1): continue
        yb = int(round(a[1] + dy * t))
        u = min(w - 1, max(0, int(t * w)))
        col = (T[:, u].astype(np.float32) * shade).clip(0, 255).astype(np.uint8)
        y0_ = yb - hp
        s0, s1 = max(0, y0_), min(H, yb)
        if s1 > s0:
            seg = col[s0 - y0_:s1 - y0_]; op = T[s0 - y0_:s1 - y0_, u].any(1)        # чорне (0,0,0) — прозоре (навіси)
            canvas[s0:s1, X][op] = seg[op]

F35 = {
 'А': ['010', '101', '111', '101', '101'], 'В': ['110', '101', '110', '101', '110'], 'Е': ['111', '100', '110', '100', '111'],
 'І': ['111', '010', '010', '010', '111'], 'К': ['101', '110', '100', '110', '101'], 'Л': ['010', '101', '101', '101', '101'],
 'М': ['101', '111', '111', '101', '101'], 'Н': ['101', '101', '111', '101', '101'], 'О': ['010', '101', '101', '101', '010'],
 'П': ['111', '101', '101', '101', '101'], 'Р': ['110', '101', '110', '100', '100'], 'Т': ['111', '010', '010', '010', '010'],
 'Ц': ['101', '101', '101', '111', '001'], 'Ч': ['101', '101', '011', '001', '001'], 'Ш': ['101', '101', '111', '111', '111'],
 '.': ['000', '000', '000', '000', '010'], ' ': ['000', '000', '000', '000', '000'], 'Г': ['111', '100', '100', '100', '100'], 'Д': ['011', '101', '101', '111', '101'], 'Я': ['011', '101', '011', '101', '101'],
}

def text_w(t, sc=1): return (len(t) * 4 - 1) * sc

def draw_text(T, x, y, t, col, sc=1):
    for ch in t:
        g = F35.get(ch, F35[' '])
        for r in range(5):
            for c_ in range(3):
                if g[r][c_] == '1':
                    yy_, xx_ = y + r * sc, x + c_ * sc
                    if 0 <= yy_ and yy_ + sc <= T.shape[0] and 0 <= xx_ and xx_ + sc <= T.shape[1]: T[yy_:yy_ + sc, xx_:xx_ + sc] = col
        x += 4 * sc

LMK = [(12040, 14430, 'tower'), (11979, 14409, 'depot'), (13149, 15918, 'cinema'), (13664, 12133, 'mall')]

def lm_tex(kind, w, hp, main, rs):
    if kind == 'cinema':                                               # модернізм: скляний вестибюль, глуха стіна з літерами, рама
        wall = (222, 218, 206)
        T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
        if not main:
            for q in range(3, w, 8): T[:, q] = dark(wall, 0.9)
            T[hp - 1] = dark(wall, 0.55); return T
        g0 = hp - FLOOR * 2 + 2                                        # два поверхи скла
        T[g0:hp - 1, 2:w - 2] = GLASS
        for q in range(2, w - 2, 5): T[g0:hp - 1, q] = (214, 216, 214)   # імпости
        T[g0 + FLOOR - 1, 2:w - 2] = (214, 216, 214)
        for q in range(4, w - 4, 11): T[g0 + 1, q:q + 2] = GLASS_HI; T[g0 + 2, q + 1] = GLASS_HI
        T[g0 - 2:g0, :] = dark(wall, 0.6)                               # козирок над входом
        t = 'КІНОТЕАТР ІМ. ШЕВЧЕНКА'; sc = 2 if text_w(t, 2) < w - 6 else 1
        if text_w(t, sc) > w - 4: t = 'КІНОТЕАТР'; sc = 2 if text_w(t, 2) < w - 6 else 1
        ty = max(2, (g0 - 2 - 5 * sc) // 2)
        draw_text(T, (w - text_w(t, sc)) // 2, ty, t, (178, 40, 40), sc)
        for q in range(0, w, 3): T[0, q] = dark(wall, 0.8)
        T[hp - 1] = dark(wall, 0.5); return T
    if kind == 'mall':                                                 # гіпермаркет: сендвіч-панелі, помаранчевий пояс, вивіска, вхідний портал
        wall = (240, 242, 244); BLU = (36, 70, 150)
        T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
        for q in range(0, w, 12):                                      # фірмові сині вертикальні смуги на білому
            T[:hp - FLOOR * 2 - 1, q:q + 6] = BLU
        T[hp - FLOOR * 2 - 3:hp - FLOOR * 2 - 1, :] = (250, 250, 248)  # білий карниз над вітриною
        T[hp - FLOOR * 2 - 1:hp - FLOOR + 1, :] = (232, 104, 34); T[hp - FLOOR * 2 - 1, :] = dark((232, 104, 34), 0.75)   # помаранчева смуга
        T[hp - FLOOR + 1:hp - 1, 1:w - 1] = GLASS                      # скляна вітрина першого поверху
        for q in range(3, w - 2, 7): T[hp - FLOOR + 1:hp - 1, q] = (200, 204, 206)
        if main:
            t = 'ЕПІЦЕНТР'; sc = 3 if (text_w(t, 3) < w * 0.5 and 8 + 5 * 3 + 9 < hp - FLOOR * 2) else (2 if 8 + 19 < hp - FLOOR * 2 else 1)
            bw, bh = text_w(t, sc) + 10 + 5 * sc + 6, 5 * sc + 8
            bx, by = (w - bw) // 2, 8
            T[by:by + bh, bx:bx + bw] = (250, 250, 248); T[by + bh, bx:bx + bw] = dark((250, 250, 248), 0.6)
            draw_text(T, bx + 5, by + 4, t, BLU, sc)
            kx = bx + 5 + text_w(t, sc) + 5                             # «К» у квадраті
            T[by + 3:by + 5 + 5 * sc, kx:kx + 5 * sc] = (255, 214, 40)
            draw_text(T, kx + sc, by + 4, 'К', BLU, sc)
            px_ = w // 2; T[hp - FLOOR * 2 + 1:hp - 1, px_ - 10:px_ + 10] = GLASS   # вхід
            for q in range(px_ - 10, px_ + 10, 4): T[hp - FLOOR * 2 + 1:hp - 1, q] = (200, 204, 206)
            T[hp - FLOOR * 2 - 1:hp - FLOOR * 2 + 1, px_ - 13:px_ + 13] = (232, 104, 34)
            for q in range(6, w - 6, 26):
                if abs(q - px_) > 20: T[hp - 8:hp - 1, q:q + 7] = (150, 154, 156); T[hp - 8:hp - 1, q:q + 7:2] = (132, 136, 138)   # ворота складу
        T[hp - 1] = dark(wall, 0.5); return T
    if kind == 'hotel':                                                # «Поділля»: білий бетон, сітка балконів-ніш, напис зверху
        wall = (238, 236, 230)
        T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
        nf = max(1, hp // FLOOR)
        for f in range(nf):
            yb = hp - f * FLOOR
            for q in range(2, w - 5, 6):
                T[yb - FLOOR + 2:yb - 2, q:q + 4] = (92, 96, 104)         # ніша балкона
                T[yb - 3, q:q + 4] = (214, 214, 210); T[yb - FLOOR + 3:yb - 4, q + 1:q + 3] = GLASS
        if main:
            t = 'ПОДІЛЛЯ'; sc = 2 if text_w(t, 2) < w - 6 else 1
            T[0:FLOOR - 1, :] = (84, 88, 94); draw_text(T, max(1, (w - text_w(t, sc)) // 2), 1, t, (120, 200, 236), sc)
        T[hp - 1] = dark(wall, 0.5); return T
    if kind == 'glassmall':                                            # скляний ТЦ: дзеркальне блакитне скло, пояси, темні профілі
        T = np.zeros((hp, w, 3), np.uint8)
        yy = np.arange(hp)[:, None]
        grad = (0.82 + 0.3 * (1 - yy / max(hp, 1))).astype(np.float32)
        T[:] = np.clip(np.array((58, 108, 168), np.float32)[None, None, :] * grad[:, :, None], 0, 255).astype(np.uint8)
        for f in range(max(1, hp // FLOOR)):
            T[hp - f * FLOOR - 1, :] = (160, 188, 214)                  # перекриття
            T[hp - f * FLOOR - 2, :] = (120, 156, 196)
        for q in range(0, w, 9): T[:, q] = (34, 66, 112)                # профілі
        for q in range(5, w - 6, 23): T[0:hp - 3, q:q + 3] = np.clip(T[0:hp - 3, q:q + 3].astype(np.int16) + 34, 0, 255).astype(np.uint8)   # відблиск
        if main and hp > FLOOR * 3: T[hp - FLOOR * 2:hp - 1, w // 3:2 * w // 3] = (44, 80, 130)
        T[hp - 1] = (30, 46, 70); return T
    if kind == 'annex':                                                # прибудова: 3 поверхи, вохра, вікна в білих обрамленнях з «бровами»
        OCH, WH = (230, 196, 118), (244, 240, 230)
        T = np.zeros((hp, w, 3), np.uint8); T[:] = OCH
        if w >= 8:
            nc = max(1, int(round(w / 9)))
            for j in range(nc):
                xc = int((j + 0.5) * w / nc)
                for f in range(3):
                    yb = hp - 2 - f * ((hp - 3) // 3)
                    r0 = yb - (hp - 3) // 3 + 2
                    if r0 < 2: continue
                    T[r0:yb - 1, xc - 2:xc + 2] = WH; T[r0 + 1:yb - 2, xc - 1:xc + 1] = (54, 64, 70)
                    T[r0 - 1, xc - 3:xc + 3] = WH
        T[0] = WH; T[1] = dark(OCH, 0.75); T[hp - 2:hp] = (88, 84, 80)
        return T
    if kind == 'depot':
        # За фото (Подільська, 39): вохристий фасад, білі руставані пілястри між прольотами, балюстрада з тумбами
        # на даху, фриз з червоними літерами «КІНОТЕАТР ПЛАНЕТА», 2-й поверх — пари вікон з напівциркульними
        # вікнами-люнетами над ними, 1-й — темно-червоні двері по краях і афіші в червоних рамах, темний цоколь.
        OCH, WH, RF = (230, 196, 118), (244, 240, 230), (140, 58, 48)
        T = np.zeros((hp, w, 3), np.uint8); T[:] = OCH
        if w < 14:                                                       # вузька бічна смужка: лише балюстрада, руст, цоколь
            T[0:4] = RF; T[0, :] = WH; T[3, :] = WH; T[4, :] = WH; T[5:hp - 2:2, :] = dark(OCH, 0.9); T[hp - 2:hp] = (88, 84, 80)
            return T
        # ряди згори вниз (hp = 4 поверхи «ігрових» = 28 пікс)
        bal0, bal1 = 0, 4                                              # балюстрада на тлі даху
        fr0, fr1 = bal1 + 1, bal1 + 8                                    # фриз з написом
        f2_0, f2_1 = fr1 + 1, fr1 + 10                                   # 2-й поверх
        f1_0 = f2_1 + 1                                                  # 1-й поверх до цоколя
        T[bal0:bal1] = RF
        T[bal1 - 4, :] = WH; T[bal1 - 1, :] = WH
        T[bal1 - 3:bal1 - 1, ::2] = WH                                   # балясини
        T[bal1, :] = WH; T[bal1 + 1, :] = dark(OCH, 0.75)                # карниз з тінню
        nb = max(2, int(round(w / 13)))                                  # прольоти між пілястрами
        piers = [int(round(j * (w - 3) / nb)) for j in range(nb + 1)]
        for j in range(nb):
            a_, b_ = piers[j] + 3, piers[j + 1]
            cx_ = (a_ + b_) // 2
            for xw in (cx_ - 3, cx_ + 1):                               # пара вікон 2-го поверху + люнети
                if a_ <= xw and xw + 2 < b_:
                    T[f2_0 + 4:f2_1, xw:xw + 3] = (54, 64, 70); T[f2_0 + 4:f2_1, xw + 1] = (70, 84, 92)
                    T[f2_1, xw - 1:xw + 4] = WH                          # підвіконня
                    T[f2_0 + 1:f2_0 + 3, xw:xw + 3] = (54, 64, 70); T[f2_0, xw + 1] = (54, 64, 70)   # люнет
                    T[f2_0, xw] = WH; T[f2_0, xw + 2] = WH
            T[f2_1 + 1, a_:b_] = dark(OCH, 0.85)                          # міжповерховий пояс
            if main:                                                     # 1-й поверх: двері по краях, афіші посередині
                if j in (0, nb - 1):
                    T[hp - 9:hp - 2, cx_ - 2:cx_ + 2] = (124, 40, 34); T[hp - 9:hp - 2, cx_] = (104, 32, 28)
                elif abs(j - (nb - 1) / 2) > 1.01:                      # звичайні вікна 1-го поверху
                    for xw in (cx_ - 3, cx_ + 1):
                        T[hp - 9:hp - 4, xw:xw + 3] = (54, 64, 70); T[hp - 4, xw - 1:xw + 4] = WH
                else:
                    T[hp - 10:hp - 3, cx_ - 4:cx_ + 4] = (150, 36, 36)
                    T[hp - 9:hp - 4, cx_ - 3:cx_ + 3] = [(60, 90, 140), (40, 46, 60), (120, 70, 50)][j % 3]
                    T[hp - 9, cx_ - 3:cx_ + 3] = (232, 226, 214)
        for px_ in piers:                                                # руставані пілястри + тумби над ними
            T[fr0:hp - 2, px_:px_ + 3] = WH
            T[fr0:hp - 2:2, px_:px_ + 3] = dark(WH, 0.86)
            T[bal0:bal1, px_:px_ + 3] = WH; T[bal0, px_:px_ + 3] = dark(WH, 0.8)
        T[hp - 2:hp] = (88, 84, 80)                                      # цоколь
        if main:
            for t, sc in (('КІНОТЕАТР ПЛАНЕТА', 1), ('ПЛАНЕТА', 1)):
                if text_w(t, sc) < w - 8:
                    T[fr0:fr1 - 1, 3:w - 3] = OCH
                    draw_text(T, (w - text_w(t, sc)) // 2, fr0 + 1, t, (150, 42, 36), sc); break
        return T
    return None

def zpx(m): return m / MPP * KV                                        # висота (м) -> зсув угору на екрані

def tower_tex(w, hp, z0m, z_top, main):
    """За фото: вохристий стовбур, білий руст на кутах унизу, одиночні вікна по осі в білих обрамленнях, балкон,
    вікно з фронтончиком, білий карниз-пояс; годинник — жовта «сонце»-зірка з синім циферблатом під карнизом;
    вгорі ярус-альтанка з арками в білих рамках і сильно винесений карниз; низ — вхід у крамницю."""
    OCH, WH = (230, 196, 118), (244, 240, 230)
    T = np.zeros((hp, w, 3), np.uint8); T[:] = OCH
    def ry(m): return int(round(zpx(z_top - m)))
    q0 = ry(15.0)                                                        # руст на кутах до 12 м
    for r in range(q0, hp - 2):
        if (r // 2) % 2 == 0: T[r, 0:3] = WH; T[r, w - 3:w] = WH
        else: T[r, 0:2] = WH; T[r, w - 2:w] = WH
    c = w // 2
    if w < 10:                                                           # вузька бічна грань: пояси й карнизи без деталей
        for m in (24.5, 25.5, 30.5): r = ry(m); T[max(0, r - 1):r + 1] = WH
        T[hp - 2:hp] = (88, 84, 80); return T
    for m, kind_ in ((5.0, 'win'), (10.0, 'balc'), (14.5, 'ped'), (18.0, 'win')):   # вікна по осі
        r = ry(m)
        if r < 6 or r >= hp - 2: continue
        T[r - 5:r, c - 2:c + 2] = WH; T[r - 4:r, c - 1:c + 1] = (54, 64, 70)
        if kind_ == 'balc': T[r, c - 4:c + 4] = (60, 50, 46); T[r - 2, c - 4:c + 4] = (60, 50, 46); T[r - 2:r, c - 4] = (60, 50, 46); T[r - 2:r, c + 3] = (60, 50, 46)
        if kind_ == 'ped': T[r - 6, c - 3:c + 3] = WH; T[r - 7, c - 1:c + 1] = WH
    if main:                                                             # вхід у крамницю внизу
        T[hp - 7:hp - 2, c - 3:c + 3] = (210, 216, 220); T[hp - 6:hp - 2, c - 2:c + 2] = (90, 120, 150)
        T[hp - 8, c - 4:c + 4] = (200, 40, 40)
    rc = ry(24.5); T[rc - 1:rc + 1] = WH; T[rc + 1] = dark(OCH, 0.75)    # карниз-пояс під годинником
    if main and w >= 12:                                                 # годинник-«сонце»
        cy_ = ry(22.0); r_ = min(w // 2 - 3, 5)
        yy, xx = np.ogrid[:hp, :w]; dx_, dy_ = xx - (w - 1) / 2, yy - cy_
        d = np.sqrt(dx_ ** 2 + dy_ ** 2); a = np.arctan2(dy_, dx_)
        ray = d <= r_ + 2 + (np.cos(a * 12) > 0.3)
        T[ray] = (238, 190, 40); T[d <= r_ + 1] = (200, 150, 30); T[d <= r_] = (60, 110, 190)
        T[d <= r_ - 1] = (226, 232, 240)
        T[cy_ - r_ + 2:cy_ + 1, w // 2] = (30, 40, 80); T[cy_, w // 2:w // 2 + r_ - 2] = (30, 40, 80)
    a0, a1 = ry(30.5), ry(25.5)                                          # ярус-альтанка: арки в білих рамках
    na = 3 if w >= 16 else 2; pw = w / na
    for j in range(na):
        x0_ = int(j * pw) + 2; x1_ = int((j + 1) * pw) - 1
        T[a0 + 1:a1, x0_ - 1:x1_ + 1] = WH
        T[a0 + 3:a1 - 1, x0_:x1_] = (60, 64, 70); T[a0 + 2, x0_ + 1:x1_ - 1] = (60, 64, 70)
        T[a1 - 3, x0_:x1_] = WH                                          # перемичка-підвіконня
    T[a0 - 1:a0 + 1] = WH; T[a0 - 2] = dark(WH, 0.8)                      # винесений карниз
    T[a1:a1 + 1] = WH
    T[hp - 2:hp] = (88, 84, 80)                                          # цоколь
    return T

def draw_tower(canvas, x, y, z0m=0.0, ang=0.0, side=None):
    """Стара пожежна вежа — об'єм у проєкції 3/4, ПОВЕРНУТИЙ ЯК БУДИНОК, на якому стоїть (ang — напрям його стін):
    квадрат 6,5 м на даху депо (z0m), стовбур до 24 м, шатро до 31 м. Видимі стіни (нормаль до камери) —
    текстурою в площині стіни; шатро — чотири грані піраміди від дальньої до ближньої."""
    hw = (side if side else 6.0 / MPP) / 2
    z_top, z_roof = 31.0, 33.0                                           # стовбур+альтанка до 31 м, парапет до 33 (на фото вежа ~2,5× вища за кінотеатр)
    hp = int(round(zpx(z_top - z0m)))
    c, s_ = np.cos(ang), np.sin(ang)
    loc = [(-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw)]
    G_ = [np.array([x + u * c - v * s_, y + u * s_ + v * c]) for u, v in loc]   # кути на землі (за годинниковою на екрані)
    lift = zpx(z0m)
    walls = []
    for k in range(4):
        a, b = G_[k], G_[(k + 1) % 4]
        dx, dy = b[0] - a[0], b[1] - a[1]
        nx, ny = dy, -dx                                                   # зовнішня нормаль для обходу за годинниковою (y вниз)
        if ny <= 0: continue
        walls.append((a, b, dx, dy, nx, ny))
    main = max(range(len(walls)), key=lambda q: walls[q][5]) if walls else -1
    for q, (a, b, dx, dy, nx, ny) in enumerate(walls):
        w = int(round(abs(dx)))
        if w < 1: continue
        T = tower_tex(w, hp, z0m, z_top, q == main)
        L = np.hypot(dx, dy); shade = 1.0 if ny / L > 0.8 else (0.82 if nx > 0 else 0.94)
        aa, bb = (a, b) if dx > 0 else (b, a)
        if dx < 0: T = T[:, ::-1]
        blit_wall(canvas, aa - [0, lift], bb - [0, lift], T, shade)
        for p_ in (aa, bb):
            X, Y = int(round(p_[0])), int(round(p_[1] - lift))
            if 0 <= X < W: canvas[max(0, Y - hp):max(0, Y), X] = (150, 132, 100)
    # верх (за фото): пласка покрівля, парапет-балюстрада по периметру, тумби-пінаклі на кутах
    zt, zp = zpx(z_top), zpx(z_roof)
    top = np.array([(p_[0], p_[1] - zt) for p_ in G_])
    WH = (244, 240, 230)
    cv2.fillPoly(canvas, [np.round(top).astype(np.int32)], (150, 146, 136))          # покрівля
    for k in range(4):                                                    # парапет: дальні сторони спершу
        pass
    order = sorted(range(4), key=lambda k: (top[k][1] + top[(k + 1) % 4][1]))
    for k in order:
        a, b = top[k], top[(k + 1) % 4]
        hpp = int(round(zp - zt))
        Tp = np.zeros((hpp, max(1, int(round(abs(b[0] - a[0])))), 3), np.uint8); Tp[:] = WH
        Tp[1:hpp - 1, ::2] = (150, 146, 136)                               # балясини
        aa, bb = (a, b) if b[0] > a[0] else (b, a)
        if abs(b[0] - a[0]) >= 1: blit_wall(canvas, aa, bb, Tp, 0.92 if k in order[:2] else 1.0)
    for p_ in top:                                                        # пінаклі
        X, Y = int(round(p_[0])), int(round(p_[1] - zp))
        for dy_ in range(0, 5):
            for dx_ in (-1, 0, 1):
                if 0 <= Y + dy_ < H and 0 <= X + dx_ < W: canvas[Y + dy_, X + dx_] = WH if dx_ < 1 else dark(WH, 0.8)

SHOP_COLS = [(190, 52, 48), (40, 104, 168), (228, 164, 36), (54, 132, 76), (132, 60, 140)]

from shapely.geometry import Polygon as SPoly

COMPOSE = [dict(
    name='Планета + пожежна вежа (Подільська, 39)',
    facade=((11896, 14430), (12055, 14451)),                           # південний фасад: захід -> схід (світові пікс.)
    parts=[dict(u=(0, 27.5), style='depot', h=13.5, roof=(140, 58, 48)),        # кінотеатр: 5 прольотів
           dict(u=(27.5, 38.0), style='annex', h=10.5, roof=(150, 52, 44)),     # 3-поверхова прибудова з червоним дахом
           dict(u=(38.0, 99), v=(0, 6.2), style='tower'),                       # вежа на розі, квадрат ~6 м
           dict(u=(38.0, 99), v=(6.2, 99), style='annex', h=10.5, roof=(150, 52, 44))])]

def split_compose(blist):
    out = []
    for o in blist:
        cm = None
        for c in COMPOSE:
            (ax_, ay_), (bx_, by_) = c['facade']
            mid = ((ax_ + bx_) / 2 - x0, (ay_ + by_) / 2 - y0)
            if cv2.pointPolygonTest(o['P'], mid, True) > -8: cm = c
        if cm is None: out.append(o); continue
        (ax_, ay_), (bx_, by_) = cm['facade']
        A_ = np.array([ax_ - x0, ay_ - y0], float); e = np.array([bx_ - ax_, by_ - ay_], float); L_ = np.linalg.norm(e); e /= L_
        nv = np.array([e[1], -e[0]])                                      # углиб будинку (на північ)
        if np.dot(nv, np.array(o['P']).mean(0) - A_) < 0: nv = -nv
        Ppoly = SPoly(o['P']).buffer(0)
        def rect(u, v):
            u0, u1 = u[0] / MPP, min(u[1] / MPP, L_ + 50); v0, v1 = v[0] / MPP, v[1] / MPP
            u0 = -50 if u[0] == 0 else u0
            q = [A_ + e * uu + nv * vv for uu, vv in ((u0, v0 if v0 > 0 else -50), (u1, v0 if v0 > 0 else -50), (u1, v1), (u0, v1))]
            return SPoly(q)
        for k, pt in enumerate(cm['parts']):
            g = Ppoly.intersection(rect(pt['u'], pt.get('v', (0, 999))))
            geoms = [g] if g.geom_type == 'Polygon' else [x for x in getattr(g, 'geoms', []) if x.geom_type == 'Polygon']
            for gg in geoms:
                if gg.area < 4: continue
                P_ = np.array(gg.exterior.coords[:-1], np.float32)
                q = dict(o); q.update(P=P_, i=o['i'] * 10 + k, lm=pt['style'])
                if pt['style'] == 'tower':
                    q.update(tower=True, ang=float(np.arctan2(e[1], e[0])), floors=1, hp=0)
                else:
                    fl = max(1, int(round(pt['h'] / 3.0))); q.update(floors=fl, hp=int(round(zpx(pt['h']))), rb=np.array(pt['roof'], float))
                out.append(q)
    return out

F45 = {'M': ['10001', '11011', '10101', '10001', '10001'], 'O': ['0110', '1001', '1001', '1001', '0110'],
       'N': ['1001', '1101', '1011', '1001', '1001'], 'T': ['111', '010', '010', '010', '010'],
       'B': ['1110', '1001', '1110', '1001', '1110'], 'L': ['100', '100', '100', '100', '111'],
       'A': ['0110', '1001', '1111', '1001', '1001'], 'C': ['0111', '1000', '1000', '1000', '0111'],
       'Н': ['1001', '1001', '1111', '1001', '1001'], 'А': ['0110', '1001', '1111', '1001', '1001'],
       'Й': ['1001', '1011', '1101', '1001', '1001'], '-': ['000', '000', '111', '000', '000'], ' ': ['00', '00', '00', '00', '00']}

def text_w2(t, sc): return sum((len(F45[c][0]) + 1) * sc for c in t) - sc

def draw_text2(T, x, y, t, col, sc):
    for ch in t:
        g = F45[ch]
        for r in range(5):
            for c_ in range(len(g[0])):
                if g[r][c_] == '1':
                    yy_, xx_ = y + r * sc, x + c_ * sc
                    if 0 <= yy_ and yy_ + sc <= T.shape[0] and 0 <= xx_ and xx_ + sc <= T.shape[1]: T[yy_:yy_ + sc, xx_:xx_ + sc] = col
        x += (len(g[0]) + 1) * sc

def facade_chains(P):
    """видимі стіни (нормаль до камери), згруповані в неперервні ланцюжки: фасад іде суцільною стрічкою через
    вигини й заокруглення — вікна й вивіски не рвуться на кожному відрізку контуру"""
    n = len(P); area2 = sum(P[k][0] * P[(k + 1) % n][1] - P[(k + 1) % n][0] * P[k][1] for k in range(n)); sg = 1 if area2 > 0 else -1
    vis = []
    for k in range(n):
        a, c = P[k], P[(k + 1) % n]; dx, dy = c[0] - a[0], c[1] - a[1]; L = np.hypot(dx, dy)
        nx, ny = dy * sg, -dx * sg
        vis.append(L > 0.5 and ny > 0 and abs(dx) >= 0.5)
    if all(vis): start = 0
    else: start = next(k for k in range(n) if not vis[k])
    chains, cur = [], []
    for j in range(1, n + 1):
        k = (start + j) % n
        if vis[k]: cur.append(k)
        elif cur: chains.append(cur); cur = []
    if cur: chains.append(cur)
    out = []
    for ch in chains:
        segs = []
        for k in ch:
            a, c = np.array(P[k], float), np.array(P[(k + 1) % n], float); dx, dy = c - a; L = np.hypot(dx, dy)
            segs.append(dict(a=a, c=c, w=abs(dx), nx=dy * sg / L, ny=-dx * sg / L, L=L))
        out.append(segs)
    return out

def draw_prism(canvas, P, z0m, z1m, texfn, outline=None):
    """об'єм від z0 до z1 (м): кожен ланцюжок видимих стін — одна текстура (ширина = сума |dx|), розрізана по відрізках"""
    hp = int(round(zpx(z1m - z0m))); lift = zpx(z0m)
    for segs in facade_chains(P):
        Wc = int(round(sum(sg_['w'] for sg_ in segs)))
        if Wc < 1 or hp < 1: continue
        cols = []                                                     # для кожного стовпчика текстури — нормаль його відрізка
        for sg_ in segs: cols += [(sg_['nx'], sg_['ny'])] * max(0, int(round(sg_['w'])))
        cols = (cols + [cols[-1]] * Wc)[:Wc] if cols else [(0, 1)] * Wc
        T = texfn(Wc, hp, np.array(cols))
        u0 = 0.0
        for sg_ in segs:
            a, c = sg_['a'], sg_['c']
            if c[0] < a[0]: a, c = c, a                                 # по екрану зліва направо; ланцюжок іде проти годинникової,
            w = int(round(sg_['w']))                                      # тож порядок стовпчиків для відрізків з dx<0 дзеркальний
            if w < 1: continue
            part = T[:, int(round(u0)):int(round(u0)) + w]
            if sg_['c'][0] < sg_['a'][0]: part = part[:, ::-1]
            if part.shape[1] >= 1:
                sh = 1.0 if sg_['ny'] > 0.8 else (0.86 if sg_['nx'] > 0 else 0.95)
                blit_wall(canvas, a - [0, lift], c - [0, lift], part, sh)
            u0 += sg_['w']
    return hp

MB_NODE = (12243, 11526)

MB_TOWER = [(12311, 11737), (12333, 11686), (12331, 11620), (12278, 11525), (12262, 11526), (12218, 11613), (12216, 11671), (12238, 11709)]

WHT, WHT_D, GL, GL_D, GL_H = (238, 240, 240), (206, 210, 212), (92, 132, 170), (70, 100, 134), (176, 206, 226)

def mb_podium_tex(Wc, hp, nrm):
    T = np.zeros((hp, Wc, 3), np.uint8); T[:] = WHT
    f3 = int(hp * 0.30); f2 = int(hp * 0.60)                           # межі: 3-й | 2-й | 1-й поверх
    nx = nrm[:, 0]; corner = nx < -0.35                                # стовпчики, що дивляться на захід/південний захід (ріг)
    T[f2:hp - 2] = GL                                                  # 1-й поверх — скло
    T[f3:f2 - 1] = GL                                                  # 2-й поверх — скло
    T[f2 - 1] = WHT
    for x in range(Wc):
        if corner[x]: T[2:f3, x] = GL                                  # на розі скло й на 3-му
    for x in range(0, Wc, 9): T[2:hp - 2, x:x + 2] = WHT; T[2:hp - 2, x + 1:x + 2] = WHT_D   # білі пілони
    for x in range(0, Wc, 3): T[f3:hp - 2, x][(T[f3:hp - 2, x] == GL).all(1)] = GL_D        # імпости
    for x in range(4, Wc - 2, 13): T[f2 + 1:f2 + 3, x:x + 2] = GL_H; T[f3 + 1, x + 1] = GL_H     # відблиски
    for x in range(3, Wc - 3, 7):                                      # вікна 3-го поверху на білих крилах
        if not corner[x]: T[5:f3 - 2, x:x + 3] = (90, 104, 116); T[5, x:x + 3] = (140, 150, 160)
    T[0:2] = WHT; T[2] = WHT_D; T[hp - 2:hp] = (120, 124, 128)
    # вивіски: MONTBLANC над рогом, НАЙ-НАЙ на південному крилі (праворуч)
    cidx = np.nonzero(corner)[0]
    cx_ = int(cidx.mean()) if len(cidx) else Wc // 3
    if Wc < 200: return T                                              # вивіски — лише на головному (широкому) фасаді
    t = 'MONTBLANC'; sc = 2 if text_w2(t, 2) < Wc * 0.6 else 1
    tw = text_w2(t, sc); tx = max(1, min(Wc - tw - 1, cx_ - tw // 2)); ty = max(3, f3 - 5 * sc - 3)
    T[ty - 2:ty + 5 * sc + 2, tx - 3:tx + tw + 3] = WHT
    draw_text2(T, tx, ty, t, (196, 30, 44), sc)
    mx = tx + 2 * sc; my = ty - 2                                       # гори-логотип над «M»
    for k_ in range(6 * sc):
        h_ = max(0, 3 * sc - abs(k_ - 3 * sc)) // 1
        if my - h_ >= 0 and mx + k_ < Wc: T[max(0, my - h_):my, mx + k_] = (52, 84, 140); T[max(0, my - h_), mx + k_] = WHT
    t2 = 'НАЙ-НАЙ'; tw2 = text_w2(t2, sc); x2 = int(Wc * 0.78) - tw2 // 2
    if x2 > tx + tw + 8 and x2 + tw2 < Wc - 2: draw_text2(T, x2, ty, t2, (206, 30, 44), sc)
    return T

def mb_tower_tex(Wc, hp, nrm, floors):
    T = np.zeros((hp, Wc, 3), np.uint8); T[:] = WHT
    nx = nrm[:, 0]; glass = nx < -0.25                                 # західний заокруглений бік — скляний «циліндр»
    fh = hp / floors
    for f in range(floors):
        yb = int(hp - f * fh); y0_ = int(hp - (f + 1) * fh)
        T[yb - 1:yb, :] = WHT_D
        for x in range(Wc):
            if glass[x]: T[y0_ + 1:yb - 1, x] = GL if (x % 3) else GL_D
        for x in range(3, Wc - 3, 7):                                  # квадратні вікна на білому (рідше, як на фото)
            if not glass[x] and not glass[min(Wc - 1, x + 2)]: T[y0_ + 2:yb - 2, x:x + 2] = (84, 100, 114); T[y0_ + 2, x] = (150, 170, 186)
    white = np.nonzero(~glass)[0]
    if len(white) > 12:                                                 # вертикальна смуга лоджій посередині білої частини
        mid = int(white.mean())
        T[2:hp - 1, mid - 3:mid + 3] = GL; T[2:hp - 1, mid - 3] = WHT_D; T[2:hp - 1:max(2, int(fh)), mid - 3:mid + 3] = WHT
    T[0:2] = WHT; T[2] = WHT_D
    return T

def draw_montblanc(canvas, Pp):
    z_pod, z_tw, z_cr = 13.0, 61.0, 67.0
    draw_prism(canvas, Pp, 0.0, z_pod, mb_podium_tex)
    draw_roof_flat(canvas, None, Pp, (178, 180, 182), dy=zpx(z_pod))   # дах подіуму (світлий бетон, з паркуванням із карти)
    Pt = np.array([(x - x0, y - y0) for x, y in MB_TOWER], np.float32)
    draw_prism(canvas, Pt, z_pod, z_tw, lambda Wc, hp, nrm: mb_tower_tex(Wc, hp, nrm, 16))
    cen = Pt.mean(0); Pc = cen + (Pt - cen) * 0.62                     # уступ угорі: менший об'єм ще на 2 поверхи
    Pc[:, 0] += 3
    cv2.fillPoly(canvas, [np.round(Pt - [0, zpx(z_tw)]).astype(np.int32)], (214, 216, 216))
    cv2.polylines(canvas, [np.round(Pt - [0, zpx(z_tw)]).astype(np.int32)], True, (150, 154, 156), 1)
    draw_prism(canvas, Pc, z_tw, z_cr, lambda Wc, hp, nrm: mb_tower_tex(Wc, hp, nrm, 2))
    top = np.round(Pc - [0, zpx(z_cr)]).astype(np.int32)
    cv2.fillPoly(canvas, [top], (226, 228, 228)); cv2.polylines(canvas, [top], True, (150, 154, 156), 1)
    t0 = top.mean(0).astype(int); cv2.rectangle(canvas, (t0[0] - 3, t0[1] - 6), (t0[0] + 3, t0[1]), (200, 202, 204), -1)   # машинне відділення
    cv2.rectangle(canvas, (t0[0] - 3, t0[1] - 6), (t0[0] + 3, t0[1]), (150, 154, 156), 1)


# ================================================================ приватний сектор (29.11.2026)
# Хата: 1 поверх (2 — лише якщо так у OSM або висока за тінню), справжній схилий дах (вальмовий або двосхилий)
# з колором з карти, мало вікон (одне на ~4 м стіни), різні стіни (тинк, цегла, силікат), лиштви, двері, комин.
# Прямокутні хати (більшість) — точна геометрія через minAreaRect; складні контури — стіни + плаский дах.
H_WALLS = [((238, 236, 228), 'plaster', 4), ((204, 206, 202), 'plaster', 3), ((226, 204, 150), 'plaster', 2),
           ((214, 222, 206), 'plaster', 1), ((236, 222, 196), 'plaster', 2), ((166, 94, 70), 'brick', 3),
           ((206, 168, 118), 'brick', 1), ((224, 222, 212), 'silicate', 2)]
H_TRIMS = [None, None, None, (244, 244, 240), (66, 106, 156), (58, 116, 86), (118, 78, 50)]
H_DOOR = [(110, 74, 50), (84, 88, 92), (128, 96, 66), (70, 62, 56)]
LIGHT = np.array([-0.55, -0.25, 0.8]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
VIEW = np.array([0.0, KV, 1.0]); VIEW = VIEW / np.linalg.norm(VIEW)          # напрям на камеру (південь і вгору)


def _pick(rs, items):
    tot = sum(w for *_, w in items); r = rs.random() * tot
    for it in items:
        r -= it[-1]
        if r <= 0: return it
    return items[-1]


def house_style(rs):
    col, mat, _ = _pick(rs, H_WALLS)
    return dict(wall=jit(col, rs, 6), mat=mat, trim=H_TRIMS[rs.randrange(len(H_TRIMS))] if mat == 'plaster' else None,
                door=H_DOOR[rs.randrange(len(H_DOOR))], roof='hip' if rs.random() < 0.55 else 'gable',
                pitch=np.radians(20 + rs.random() * 12), chimney=rs.random() < 0.7, wood_gable=rs.random() < 0.3,
                dish=rs.random() < 0.18)


def house_tex(w, hp, Lm, st, rs, door, floors=1):
    """стіна хати w×hp пікс: матеріал, цоколь, 1 вікно на ~4 м, лиштви, двері"""
    wall = st['wall']
    T = np.zeros((hp, w, 3), np.uint8); T[:] = wall
    yy, xx = np.mgrid[0:hp, 0:w]
    if st['mat'] in ('wood', 'prof'):                                # дошки / профнастил: вертикальні смуги
        T[:, ::2] = dark(wall, 0.86)
    if st['mat'] in ('brick', 'silicate'):
        mortar = ((yy % 2) == 0) | (((xx + 2 * ((yy // 2) % 2)) % 4) == 0)
        T[mortar] = dark(wall, 0.86 if st['mat'] == 'brick' else 0.93)
    T[hp - 1, :] = (112, 110, 104)                                     # цоколь
    if hp > 4: T[0, :] = dark(wall, 0.62)                              # тінь під стріхою
    fh = hp // floors
    nwin = int(Lm / 4.2) if Lm >= 3.5 else 0
    if w < 5 or st.get('nowin'): nwin = 0
    ww = 3
    slots = [(j + 0.5) / max(nwin, 1) for j in range(nwin)]
    dslot = None
    if door and w >= 8:                                                # двері — між вікнами або збоку
        dslot = rs.choice([0.12, 0.88]) if nwin <= 1 else rs.random() * 0.8 + 0.1
    for f in range(floors):
        yb = hp - f * fh
        for s in slots:
            xc = int(s * w + rs.randint(-1, 1)); xa = xc - ww // 2
            if dslot is not None and f == 0 and abs(xc - dslot * w) < ww + 3: continue
            if xa < 1 or xa + ww > w - 1: continue
            wy0, wy1 = yb - fh + 2, yb - 2
            if wy1 - wy0 < 1: wy0 = wy1 - 1
            fr = st['trim'] or (240, 240, 236)
            T[wy0 - 1:wy1 + 1, xa - 1:xa + ww + 1] = fr                 # рама / лиштва
            T[wy0:wy1, xa:xa + ww] = GLASS
            T[wy0, xa] = GLASS_HI
    if dslot is not None:
        xd = int(dslot * w)
        T[max(1, hp - 5):hp - 1, max(0, xd - 1):xd + 1] = st['door']
        T[max(0, hp - 6), max(0, xd - 2):xd + 2] = dark(wall, 0.6)        # козирок
    if st.get('dish') and w > 10 and hp > 5:                           # супутникова тарілка
        xs_ = int(w * 0.8); T[1:3, xs_:xs_ + 2] = (214, 214, 210)
    return T


def _proj(p):                                                         # 3D (x, y, z пікс висоти) -> екран
    return (p[0], p[1] - p[2] * KV)


def _face(canvas, pts3, col, stripes=None, edge=None):
    P = np.array([_proj(p) for p in pts3], np.float32)
    xa, ya = int(np.floor(P[:, 0].min())) - 1, int(np.floor(P[:, 1].min())) - 1
    xb, yb = int(np.ceil(P[:, 0].max())) + 2, int(np.ceil(P[:, 1].max())) + 2
    xa, ya, xb, yb = max(0, xa), max(0, ya), min(W, xb), min(H, yb)
    if xb <= xa or yb <= ya: return
    m = np.zeros((yb - ya, xb - xa), np.uint8)
    cv2.fillPoly(m, [np.round((P - [xa, ya]) * 4).astype(np.int32)], 1, shift=2)
    m = m.astype(bool)
    if not m.any(): return
    cw = canvas[ya:yb, xa:xb]
    cw[m] = col
    if stripes is not None:                                            # ряди шиферу / черепиці паралельно стрісі
        o, nrm, per, k = stripes
        yy, xx = np.mgrid[ya:yb, xa:xb]
        s = (xx - o[0]) * nrm[0] + (yy - o[1]) * nrm[1]
        st = m & ((np.floor(s) % per) == 0)
        cw[st] = dark(col, k)
    if edge is not None:
        a, b = edge
        cv2.line(canvas, tuple(np.round(_proj(a)).astype(int)), tuple(np.round(_proj(b)).astype(int)), dark(col, 0.55), 1)


def _shade(n):
    return 0.7 + 0.42 * max(0.0, float(np.dot(n, LIGHT)))


def _outward(pts3, c3):
    a, b, c = (np.array(p, np.float64) for p in pts3[:3])
    n = np.cross(b - a, c - a); n /= (np.linalg.norm(n) + 1e-9)
    if np.dot(n, np.mean(np.array(pts3, np.float64), 0) - c3) < 0: n = -n
    return n


SHED_WALLS = [((150, 120, 88), 'wood', 3), ((132, 138, 142), 'prof', 2), ((166, 94, 70), 'brick', 2), ((214, 212, 204), 'silicate', 2), ((200, 198, 190), 'plaster', 2)]


def draw_house(canvas, P, rb, rs, floors=1, roof_col=None, shed=False):
    """хата в 3/4. P — контур (локальні пікс), rb — колір даху з карти. Повертає висоту гребеня (пікс екрана).
    shed=True — сарай / літня кухня у дворі: нижчий, без вікон і комина, пологий двосхилий дах."""
    st = house_style(rs)
    if shed:
        col, mat, _ = _pick(rs, SHED_WALLS)
        st.update(wall=jit(col, rs, 6), mat=mat, trim=None, roof='gable', pitch=np.radians(12 + rs.random() * 8),
                  chimney=False, wood_gable=mat == 'wood', dish=False, nowin=True)
    area = abs(cv2.contourArea(P))
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(P)
    fill = area / max(rw * rh, 1)
    hw = (3.5 if floors == 1 else 6.4) / MPP              # стіни трохи вищі за справжні — щоб фасад читався
    if shed: hw = 2.5 / MPP                           # висота стін, пікс карти (z)
    base = np.array(rb, np.float32)
    if fill < 0.8 or min(rw, rh) * MPP < (1.5 if shed else 3):                            # складний контур — стіни + плаский дах
        hp = int(round(hw * KV))
        n = len(P); a2 = sum(P[k][0] * P[(k + 1) % n][1] - P[(k + 1) % n][0] * P[k][1] for k in range(n)); sg = 1 if a2 > 0 else -1
        for k in range(n):
            a, c = P[k], P[(k + 1) % n]; dx, dy = c[0] - a[0], c[1] - a[1]; L = np.hypot(dx, dy)
            if L < 1 or -dx * sg <= 0: continue
            w = int(round(abs(dx)))
            if w < 1: continue
            Tx = house_tex(w, hp, L * MPP, st, rs, k == 0, floors)
            if dx < 0: Tx = Tx[:, ::-1]
            aa, cc = (a, c) if dx > 0 else (c, a)
            blit_wall(canvas, aa, cc, Tx, 1.0 if abs(dy) / L < 0.6 else 0.86)
        draw_roof_flat(canvas, {}, P, rb, dy=hp)
        return hp
    box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float64)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    if np.hypot(*e0) < np.hypot(*e1): box = np.roll(box, -1, 0); e0, e1 = e1, -e0   # box[0]->box[1] — довга сторона
    L, Wd = np.hypot(*(box[1] - box[0])), np.hypot(*(box[2] - box[1]))
    u, v = (box[1] - box[0]) / L, (box[2] - box[1]) / Wd
    C = box.mean(0)
    # стіни (лише звернені до камери), текстура в площині стіни
    hp = int(round(hw * KV))
    a2 = sum(box[k][0] * box[(k + 1) % 4][1] - box[(k + 1) % 4][0] * box[k][1] for k in range(4)); sg = 1 if a2 > 0 else -1
    dk = rs.randrange(4)
    for k in range(4):
        a, c = box[k], box[(k + 1) % 4]; dx, dy = c[0] - a[0], c[1] - a[1]; Lk = np.hypot(dx, dy)
        if -dx * sg <= 0: continue
        w = int(round(abs(dx)))
        if w < 1: continue
        Tx = house_tex(w, hp, Lk * MPP, st, rs, k == dk or (dk % 2 == k % 2 and Lk > Wd), floors)
        if dx < 0: Tx = Tx[:, ::-1]
        aa, cc = (a, c) if dx > 0 else (c, a)
        blit_wall(canvas, aa, cc, Tx, 1.0 if abs(dy) / Lk < 0.6 else 0.86)
    # дах: звис 0,35 м, гребінь уздовж довшої сторони
    ov = 0.2 / MPP
    E = [C + (-L / 2 - ov) * u + (-Wd / 2 - ov) * v, C + (L / 2 + ov) * u + (-Wd / 2 - ov) * v,
         C + (L / 2 + ov) * u + (Wd / 2 + ov) * v, C + (-L / 2 - ov) * u + (Wd / 2 + ov) * v]
    rise = (Wd / 2) * np.tan(st['pitch'])
    zt = hw + rise
    rh_ = (L / 2 - Wd / 2) if st['roof'] == 'hip' else (L / 2 + ov)
    rh_ = max(0.0, rh_)
    R0, R1 = C - u * rh_, C + u * rh_
    e3 = [np.array([p[0], p[1], hw]) for p in E]
    r3 = [np.array([R0[0], R0[1], zt]), np.array([R1[0], R1[1], zt])]
    c3 = np.array([C[0], C[1], hw + rise * 0.4])
    faces = [([e3[0], e3[1], r3[1], r3[0]], 'slope', (0, 1)), ([e3[2], e3[3], r3[0], r3[1]], 'slope', (2, 3))]
    if st['roof'] == 'hip':
        faces += [([e3[1], e3[2], r3[1]], 'slope', (1, 2)), ([e3[3], e3[0], r3[0]], 'slope', (3, 0))]
    else:                                                              # фронтони — вертикальні трикутники стіни
        g1 = [np.array([*(C + u * L / 2 + s * v * Wd / 2), hw]) for s in (-1, 1)] + [np.array([*(C + u * L / 2), zt])]
        g0 = [np.array([*(C - u * L / 2 + s * v * Wd / 2), hw]) for s in (1, -1)] + [np.array([*(C - u * L / 2), zt])]
        faces += [(g1, 'gable', None), (g0, 'gable', None)]
    rcol = np.array(roof_col if roof_col is not None else base, np.float32)
    vis = []
    for pts, kind, ed in faces:
        n = _outward(pts, c3)
        if np.dot(n, VIEW) <= 0.02: continue
        vis.append((pts, kind, ed, n))
    for pts, kind, ed, n in sorted(vis, key=lambda f: f[0] is None):  # фронтони під схилами (порядок не важливий для опуклого даху)
        if kind == 'gable':
            gc = (150, 110, 74) if st['wood_gable'] else st['wall']
            _face(canvas, pts, dark(gc, _shade(n) * 0.95))
            Pp = np.array([_proj(p) for p in pts]); mx, my = Pp[:2].mean(0) * 0.5 + Pp[2] * 0.5
            canvas[int(my):int(my) + 1, int(mx):int(mx) + 1] = (60, 62, 70) if 0 <= int(my) < H and 0 <= int(mx) < W else 0   # горищне віконце
            continue
        col = tuple(int(c) for c in np.clip(rcol * _shade(n), 0, 255))
        a, b = pts[0], pts[1]
        A, B = np.array(_proj(a)), np.array(_proj(b)); t = (B - A) / (np.linalg.norm(B - A) + 1e-9)
        nr = np.array([-t[1], t[0]])
        _face(canvas, pts, col, stripes=(A, nr, 3, 0.93), edge=(a, b))
    # гребінь і ребра вальм — світла лінія
    rc = tuple(int(c) for c in np.clip(rcol * 1.18, 0, 255))
    pr0, pr1 = np.round(_proj(r3[0])).astype(int), np.round(_proj(r3[1])).astype(int)
    if rh_ > 0.5: cv2.line(canvas, tuple(pr0), tuple(pr1), rc, 1)
    if st['chimney'] and L * MPP > 6 and not shed:                                  # комин біля гребеня
        t_ = 0.3 + rs.random() * 0.4
        q = np.array(_proj(r3[0] * (1 - t_) + r3[1] * t_)) + np.array(_proj((0, 0, 0))) * 0
        qx, qy = int(round(q[0] + v[0] * 2)), int(round(q[1] + v[1] * 2))
        ch_ = (150, 84, 64) if rs.random() < 0.6 else (176, 176, 170)
        y0_, y1_ = max(0, qy - 4), max(0, min(H, qy + 1))
        if 0 <= qx < W - 2: canvas[y0_:y1_, qx:qx + 2] = ch_; canvas[y0_:y0_ + 1, qx:qx + 2] = (60, 56, 54); canvas[y0_ + 1:y1_, qx + 1] = dark(ch_, 0.8)
    return int(round(zt * KV))


# ================================================================ паркани (29.11.2026)
# Лінії ділянок з карти (build/fences.json) піднімаються стінкою: з боку вулиці — профнастил / цегляні стовпчики /
# камінь, ~2 м, з воротами й хвірткою; між сусідами — сітка-рабиця на стовпчиках, ~1,5 м.
F_STREET = [('prof', (64, 112, 76), 4), ('prof', (112, 74, 54), 4), ('prof', (146, 66, 54), 2), ('prof', (124, 130, 136), 2),
            ('brick', (112, 74, 54), 3), ('brick', (70, 72, 78), 2), ('stone', (150, 70, 56), 1), ('wood', (138, 104, 70), 2)]
FENCE_H, MESH_H = 2.2, 1.5


def fence_style(rs):
    kind, col, _ = _pick(rs, F_STREET)
    return dict(kind=kind, col=jit(col, rs, 6), pillar=jit((166, 92, 68), rs, 8) if rs.random() < 0.7 else jit((210, 200, 180), rs, 6),
                gate=(64, 66, 70) if rs.random() < 0.5 else dark(col, 0.75))


def _quad(canvas, a, c, hp, col, pattern=None):
    """вертикальна смуга від лінії a->c на землі вгору на hp пікс (екран)"""
    Q = np.array([a, c, (c[0], c[1] - hp), (a[0], a[1] - hp)], np.float32)
    xa, ya = max(0, int(np.floor(Q[:, 0].min())) - 1), max(0, int(np.floor(Q[:, 1].min())) - 1)
    xb, yb = min(W, int(np.ceil(Q[:, 0].max())) + 2), min(H, int(np.ceil(Q[:, 1].max())) + 2)
    if xb <= xa or yb <= ya: return
    m = np.zeros((yb - ya, xb - xa), np.uint8)
    cv2.fillPoly(m, [np.round((Q - [xa, ya]) * 4).astype(np.int32)], 1, shift=2)
    m = m.astype(bool)
    if not m.any(): return
    cw = canvas[ya:yb, xa:xb]
    cw[m] = col
    if pattern == 'prof':
        xx = np.arange(xa, xb)[None, :] + np.zeros((yb - ya, 1), int)
        cw[m & (xx % 2 == 0)] = dark(col, 0.82)


def draw_fence_piece(canvas, a, c, fs, street, gate=False):
    """кусок паркану a->c (локальні пікс землі)"""
    a, c = np.asarray(a, np.float32), np.asarray(c, np.float32)
    L = np.hypot(*(c - a))
    if L < 0.5: return
    if not street:                                                     # сітка: стовпчики + два дроти
        hp = int(round(zpx(MESH_H)))
        n = max(1, int(L * MPP / 2.5))
        for j in range(n + 1):
            p = a + (c - a) * j / n; X, Y = int(round(p[0])), int(round(p[1]))
            if 0 <= X < W: canvas[max(0, Y - hp):max(0, min(H, Y)), X] = (96, 100, 98)
        for dz, k in ((hp, 1.0), (hp // 2, 0.9)):
            cv2.line(canvas, (int(round(a[0])), int(round(a[1] - dz))), (int(round(c[0])), int(round(c[1] - dz))), dark((170, 176, 172), k), 1)
        return
    hp = int(round(zpx(FENCE_H)))
    kind, col = fs['kind'], fs['col']
    if abs(c[0] - a[0]) < abs(c[1] - a[1]):                            # паркан уздовж «вертикальної» вулиці: видно торець 2 пікс
        _quad(canvas, a + [1, 0], c + [1, 0], hp, dark(fs['gate'] if gate else col, 0.78))
    if gate:                                                           # ворота: темніші, з рамкою
        _quad(canvas, a, c, hp, fs['gate'], 'prof')
        cv2.line(canvas, (int(round(a[0])), int(round(a[1] - hp))), (int(round(c[0])), int(round(c[1] - hp))), dark(fs['gate'], 0.6), 1)
        return
    if kind == 'stone':
        _quad(canvas, a, c, hp, (122, 118, 110))
        _quad(canvas, a, c, hp // 2, (98, 96, 92))
    elif kind == 'wood':
        _quad(canvas, a, c, hp, col, 'prof')
    else:
        _quad(canvas, a, c, hp, col, 'prof')
    cv2.line(canvas, (int(round(a[0])), int(round(a[1] - hp))), (int(round(c[0])), int(round(c[1] - hp))), dark(col, 1.2), 1)
    if kind in ('brick', 'stone'):                                     # цегляні стовпчики через ~2,5 м
        n = max(1, int(round(L * MPP / 2.5)))
        for j in range(n + 1):
            p = a + (c - a) * j / n; X, Y = int(round(p[0])), int(round(p[1]))
            if 0 <= X < W - 1: canvas[max(0, Y - hp - 1):max(0, min(H, Y)), X:X + 2] = fs['pillar']; canvas[max(0, Y - hp - 1), X:X + 2] = dark(fs['pillar'], 1.2)


# ---------- Продовольчий ринок: круглі павільйони зі складчастим конічним дахом (ручна модель за фото Івана, 05.12.2026) ----------
def draw_rynok(canvas, P, rb=None):
    """круглий павільйон: стіна з пілонами й вікнами, складчастий конічний дах, синій восьмикутний ліхтар"""
    Pp = np.asarray(P, np.float32)
    cx, cy = Pp.mean(0)
    R = float(np.mean(np.hypot(Pp[:, 0] - cx, Pp[:, 1] - cy)))
    hw = zpx(7.8)                                                      # стіна до карниза: низ — торгові павільйони, верх — вікна й бетонний пояс
    rise = zpx(4.6)                                                    # підйом конуса
    lant = zpx(2.6)
    NB = 30                                                            # відсіків (пілон + вікно)
    sp = lambda x, y, z: (x, y - z)
    def poly(pts, col, edge=None):
        a = np.round(np.array(pts)).astype(np.int32)
        cv2.fillPoly(canvas, [a], col, cv2.LINE_8)
        if edge is not None: cv2.polylines(canvas, [a], True, edge, 1, cv2.LINE_8)
    # --- стіна: лише південна половина (видима)
    for k in range(NB * 2):
        t0 = 2 * np.pi * k / (NB * 2); t1 = 2 * np.pi * (k + 1) / (NB * 2)
        if np.sin((t0 + t1) / 2) <= -0.05: continue                    # північна половина закрита дахом
        x0_, y0_ = cx + R * np.cos(t0), cy + R * np.sin(t0); x1_, y1_ = cx + R * np.cos(t1), cy + R * np.sin(t1)
        shade = 0.72 + 0.28 * np.sin((t0 + t1) / 2) * 0.9
        pil = (k % 2 == 0)
        h1 = hw * 0.46
        if pil:
            poly([sp(x0_, y0_, 0), sp(x1_, y1_, 0), sp(x1_, y1_, hw), sp(x0_, y0_, hw)], dark((238, 238, 234), shade))
        else:
            poly([sp(x0_, y0_, 0), sp(x1_, y1_, 0), sp(x1_, y1_, h1), sp(x0_, y0_, h1)], dark((226, 228, 226), shade * 0.95))   # торговий ярус: білі ролети
            poly([sp(x0_, y0_, h1), sp(x1_, y1_, h1), sp(x1_, y1_, h1 + hw * 0.34), sp(x0_, y0_, h1 + hw * 0.34)], dark((70, 96, 124), shade))   # скління
            poly([sp(x0_, y0_, h1 + hw * 0.34), sp(x1_, y1_, h1 + hw * 0.34), sp(x1_, y1_, hw), sp(x0_, y0_, hw)], dark((150, 152, 146), shade))  # сірий бетонний пояс
    # цоколь
    for k in range(NB * 2):
        t0 = 2 * np.pi * k / (NB * 2); t1 = 2 * np.pi * (k + 1) / (NB * 2)
        if np.sin((t0 + t1) / 2) <= -0.05: continue
        cv2.line(canvas, (int(round(cx + R * np.cos(t0))), int(round(cy + R * np.sin(t0)))), (int(round(cx + R * np.cos(t1))), int(round(cy + R * np.sin(t1)))), dark((90, 92, 96), 1.0), 1)
    # --- дах: складки (чергування світлих і темних секторів), зубчастий край
    M = NB * 2
    r1 = R * 0.26; zt = hw + rise
    for k in range(M):
        t0 = 2 * np.pi * k / M; t1 = 2 * np.pi * (k + 1) / M; tm = (t0 + t1) / 2
        ridge = (k % 2 == 0)
        re = R * (1.02 if ridge else 0.95)                              # хребти виступають за карниз, западини — глибше
        ze = hw if ridge else hw - zpx(0.5)
        pts = [sp(cx + r1 * np.cos(t0), cy + r1 * np.sin(t0), zt), sp(cx + r1 * np.cos(t1), cy + r1 * np.sin(t1), zt),
               sp(cx + re * np.cos(t1), cy + re * np.sin(t1), ze), sp(cx + re * np.cos(t0), cy + re * np.sin(t0), ze)]
        lit = 0.9 + 0.22 * (-np.sin(tm)) * 0 + 0.12 * np.cos(tm - np.radians(235))   # світло з північного заходу
        base = (200, 210, 220) if ridge else (156, 170, 186)
        poly(pts, dark(base, np.clip(lit, 0.7, 1.15)), dark((110, 122, 138), 1.0) if k % 6 == 0 else None)
    # --- ліхтар: восьмикутний барабан із вікнами й синьою банею
    for k in range(8):
        t0 = 2 * np.pi * k / 8 + 0.2; t1 = 2 * np.pi * (k + 1) / 8 + 0.2
        if np.sin((t0 + t1) / 2) <= -0.1: continue
        x0_, y0_ = cx + r1 * np.cos(t0), cy + r1 * np.sin(t0); x1_, y1_ = cx + r1 * np.cos(t1), cy + r1 * np.sin(t1)
        poly([sp(x0_, y0_, zt), sp(x1_, y1_, zt), sp(x1_, y1_, zt + lant), sp(x0_, y0_, zt + lant)], (214, 218, 218) if k % 2 else (96, 120, 146))
    top = [sp(cx + r1 * 1.08 * np.cos(2 * np.pi * k / 8 + 0.2), cy + r1 * 1.08 * np.sin(2 * np.pi * k / 8 + 0.2), zt + lant + zpx(0.5)) for k in range(8)]
    poly(top, (44, 66, 168), (28, 42, 120))
    c_ = sp(cx, cy, zt + lant + zpx(0.9)); cv2.circle(canvas, (int(round(c_[0])), int(round(c_[1]))), 1, (220, 200, 90), -1)
