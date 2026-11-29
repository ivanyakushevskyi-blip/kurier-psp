"""Дерева в 3/4 (30.11.2026): спрайти малюються як об'єм у тій самій проєкції, що й будинки (x, y - KV·z),
а не вид згори. Листяне — купа «кулястих» жмутів у еліпсоїді крони, світло згори-зліва, низ і задні жмути темніші,
фактура листя шумом; хвойне — ярусний конус (світлий лівий бік). Стовбур від землі. Якір спрайта — основа стовбура."""
import math, random
import numpy as np, cv2

KV = 0.62
MPP = 0.2778
PAL = {'g': [(26, 64, 36), (44, 92, 44), (70, 124, 54), (104, 156, 70), (146, 188, 96)],
       'y': [(84, 70, 24), (140, 112, 30), (190, 152, 42), (224, 190, 78), (244, 222, 140)],
       'o': [(92, 44, 22), (150, 72, 30), (200, 106, 44), (230, 146, 76), (246, 190, 130)],
       'c': [(10, 30, 26), (20, 54, 44), (36, 88, 64), (70, 126, 90), (120, 170, 122)]}
TRUNK = [(58, 44, 32), (92, 70, 50)]
_C = {}


def _pal(kind, t, jit):
    P = np.array(PAL[kind], np.float32) * jit
    t = np.clip(t, 0, 0.999) * (len(P) - 1)
    i = t.astype(int); f = (t - i)[..., None]
    return P[i] * (1 - f) + P[np.minimum(i + 1, len(P) - 1)] * f


def _noise(h, w, rs, sc):
    n = np.array([[rs.random() for _ in range(w // sc + 3)] for _ in range(h // sc + 3)], np.float32)
    n = cv2.resize(n, ((w // sc + 3) * sc, (h // sc + 3) * sc), interpolation=cv2.INTER_CUBIC)[:h, :w]
    return (n - 0.5) * 2


def sprite(rr, kind, var, ss=3):
    """-> (колір HxWx3 float, покриття HxW, ox, oy) — ox, oy: основа стовбура в спрайті"""
    key = (int(round(rr)), kind, var)
    if key in _C: return _C[key]
    r = float(key[0]); rs = random.Random(var * 7919 + key[0] * 131 + ord(kind))
    jit = 1.0 + (rs.random() - 0.5) * 0.12
    trunk = 3.8 / MPP                                                     # висота стовбура, пікс карти
    if kind == 'c':
        hc = r * 2.6                                                      # висота конуса на екрані
        top = trunk * KV * 0.6 + hc
    else:
        zc = trunk * KV + r * 0.92                                        # центр крони над основою (екран): стовбур видно
        top = zc + r * 1.2
    Wd = int(2 * r + 8); Hd = int(top + r * 0.8 + 8)
    ox, oy = Wd // 2, Hd - 3
    W_, H_ = Wd * ss, Hd * ss
    col = np.zeros((H_, W_, 3), np.float32); al = np.zeros((H_, W_), np.float32)
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    U, V = xx / ss - ox, yy / ss - oy                                      # екран відносно основи (V < 0 — угору)
    # стовбур
    tw = 1.0 if r < 12 else 1.6
    tt = (np.abs(U) <= tw) & (V <= 0) & (V >= -(trunk * KV + (r * 0.5 if kind != 'c' else 2)))
    col[tt] = np.where((U[tt] < 0)[:, None], np.array(TRUNK[1]), np.array(TRUNK[0])); al[tt] = 1
    nz = _noise(H_, W_, rs, 2 * ss)
    if kind == 'c':
        T = 4 + int(r // 7)
        base = -trunk * KV * 0.6
        for i in range(T):                                                # знизу вгору; верхні яруси поверх нижніх
            f = i / T
            yb = base - hc * f * 0.92
            w = r * (1.0 - f * 0.85)
            th = hc / T * 1.9
            apex = yb - th
            vv = (V - apex) / max(th, 1e-3)
            saw = 0.10 * np.abs(((U / max(r * 0.22, 1.5)) % 2) - 1)          # зубчастий низ ярусу
            m = (vv >= 0) & (vv <= 1 - saw) & (np.abs(U) <= w * vv + 0.3)
            lam = 0.55 - 0.45 * U / max(w, 1) + 0.25 * (1 - vv) + 0.18 * nz
            c = _pal('c', np.clip(lam * 0.85, 0, 1) * (0.75 + 0.25 * f) + 0.05, jit)
            edge = m & ~(cv2.erode(m.astype(np.uint8), np.ones((ss + 1, ss + 1), np.uint8)) > 0) & (vv > 0.7)
            col[m] = c[m]; col[edge] = np.array(PAL['c'][0]) * jit; al[m] = 1
    else:
        zc = trunk * KV + r * 0.92
        n = 7 + int(r / 2.2)
        lobes = []
        for _ in range(n):
            while True:
                lx, ly, lz = (rs.random() * 2 - 1, rs.random() * 2 - 1, rs.random() * 2 - 1)
                if lx * lx + ly * ly + lz * lz <= 1: break
            rl = r * (0.36 + rs.random() * 0.16)
            cx, cy, cz = lx * (r - rl * 0.7), ly * (r - rl * 0.7), lz * (r * 1.1 - rl * 0.7)
            lobes.append((KV * cy + cz, cx, cy - KV * cz - zc, rl, cz))
        lobes.append((0.0, 0.0, -zc, r * 0.72, 0.0))                       # серцевина — без дірок
        for dep, cu, cv, rl, cz in sorted(lobes):
            du, dv = (U - cu) / rl, (V - cv) / rl
            d2 = du * du + dv * dv
            m = d2 <= (1 + 0.16 * nz) ** 2
            if not m.any(): continue
            nzz = np.sqrt(np.clip(1 - d2, 0, 1))
            lam = np.clip(-0.48 * du - 0.62 * dv + 0.55 * nzz, 0, 1)
            hgt = (cz / (r * 1.1) + 1) / 2                                 # вищі жмути світліші, нижні в тіні
            ao = 1 - 0.32 * np.clip((V + zc) / r, -0.3, 1)
            t = (0.18 + 0.62 * lam + 0.16 * hgt) * ao + 0.13 * nz
            c = _pal(kind, t, jit)
            rim = m & (d2 > 0.82)
            c[rim] = c[rim] * 0.78
            col[m] = c[m]; al[m] = 1
    a = cv2.resize(al, (Wd, Hd), interpolation=cv2.INTER_AREA)
    cc = cv2.resize(col * al[..., None], (Wd, Hd), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-4)[..., None]
    a = np.where(a > 0.35, np.minimum(1, a * 1.25), a * 0.5)            # чіткіший піксельний край
    _C[key] = (np.clip(cc, 0, 255), a, ox, oy)
    return _C[key]


if __name__ == '__main__':                                                # аркуш зразків
    import sys
    out = np.full((140, 560, 3), (96, 130, 72), np.uint8)
    x = 20
    for k in 'gyoc':
        for r in (9, 14, 23):
            c, a, ox, oy = sprite(r, k, 1)
            h, w = a.shape; X, Y = x - ox, 120 - oy
            d = out[Y:Y + h, X:X + w].astype(np.float32)
            out[Y:Y + h, X:X + w] = (d * (1 - a[..., None]) + c * a[..., None]).astype(np.uint8)
            x += w // 2 + 26
    cv2.imwrite(sys.argv[1], cv2.resize(out[:, :, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
