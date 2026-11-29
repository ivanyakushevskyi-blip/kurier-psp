"""Земля без дерев (29.11.2026) для генератора 3/4: build/ground_rgb.npy = карта, де під кронами (і їхніми тінями)
пікселі взято з кешу блоків citybuild (блоки зберігаються ДО малювання дерев і тіней дерев). Решта — як на карті."""
import glob, os, numpy as np, cv2
from numpy.lib.format import open_memmap
mapf = np.load('build/map_rgb.npy', mmap_mode='r'); H, W = mapf.shape[:2]
crown = np.load('build/crown.npy', mmap_mode='r')
out = open_memmap('build/ground_rgb.npy', 'w+', np.uint8, (H, W, 3))
for r0 in range(0, H, 2048): out[r0:r0 + 2048] = mapf[r0:r0 + 2048]
fs = sorted(glob.glob('build/blocks_ss2_*/*.npz'))
k7 = np.ones((15, 15), np.uint8)
for i, f in enumerate(fs):
    bx, by = map(int, os.path.basename(f)[:-4].split('_'))
    img = np.load(f, allow_pickle=True)['img']
    h, w = img.shape[:2]; h, w = min(h, H - by), min(w, W - bx)
    m = cv2.dilate(np.asarray(crown[by:by + h, bx:bx + w]), k7) > 0
    if m.any():
        o = out[by:by + h, bx:bx + w]; o[m] = img[:h, :w][m]
    if i % 200 == 0: print(i, len(fs), flush=True)
out.flush(); print('готово')
