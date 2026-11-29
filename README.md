# Страховка проміжних даних карти (29.11.2026)

Гілка лише з даними, без коду. Тут те, що найдовше відтворювати:
`build_v1/sat_map.npy` (стара детальна підкладка), `build/sat_map.npy` (зшиті знімки), усі `build/*.json`
(будинки, Microsoft-контури, висоти, mapdata тощо), `build/bounds.npz`, `data/ms/` (сирі контури Microsoft).

Відновлення (з кореня репозиторію kurier-psp):

    git fetch origin data-backup
    git --work-tree=/tmp/bk checkout origin/data-backup -- .       # або: git worktree add /tmp/bk origin/data-backup
    cat /tmp/bk/kurier_data.tar.xz.part* > /tmp/kurier_data.tar.xz
    sha256sum /tmp/kurier_data.tar.xz   # звірити з kurier_data.sha256
    tar -xJf /tmp/kurier_data.tar.xz    # розпакує build_v1/ і build/ у поточну теку

Далі: `python3 tools/citybuild.py` (~70 хв) → mappatch/poifix/lmbuild (див. build/repaint.sh, без bake, якщо MAP.BIN не треба).
