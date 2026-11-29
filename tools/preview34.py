"""Перегляд ділянки 3/4 без запису в city34_rgb.npy: python3 tools/preview34.py X Y out.png [halfw halfh scale]
(OLDHOUSE=1 — старі хати, для порівняння)"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import city34 as C
X, Y, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
hw, hh, sc = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (450, 300, 2)
mapf = np.load('build/map_rgb.npy', mmap_mode='r'); H, W = mapf.shape[:2]
crownf = np.load('build/crown.npy', mmap_mode='r')
md = json.load(open('build/mapdata.json', encoding='utf-8'))
shops = [(s['x'], s['y'], s['name']) for s in md['shops']]
BL = C.load_buildings()
surff = np.load('build/surf.npy', mmap_mode='r')
x0, y0, x1, y1 = X - hw, Y - hh, X + hw, Y + hh
res = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
for tx, ty in C.tile_jobs(W, H, (x0, y0, x1, y1)):
    rgb, _ = C.render_tile(tx, ty, BL, mapf, crownf, shops, W, H, surff)
    ax, ay = max(tx, x0), max(ty, y0); bx, by = min(tx + rgb.shape[1], x1), min(ty + rgb.shape[0], y1)
    if bx > ax and by > ay: res[ay - y0:by - y0, ax - x0:bx - x0] = rgb[ay - ty:by - ty, ax - tx:bx - tx]
cv2.imwrite(out, cv2.resize(res[:, :, ::-1], None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST))
