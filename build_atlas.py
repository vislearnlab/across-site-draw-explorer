"""Pack drawings/*.png into a few sprite sheets (atlas/) for the "Drawings" marks.

GitHub Pages rate-limits by IP, so requesting ~4,400 thumbnails one at a time
locks the visitor out of the whole site for a few minutes. The marks are drawn
at ~20 px, so 96 px cells are enough. Cells follow the order of points.id in
points.json, so the page can find a drawing by its index. Rerun after any change to
drawings/ or points.json:  python3 build_atlas.py
"""
import json, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

CELL, COLS = 96, 30            # 30 x 30 = 900 drawings per sheet (2880 px)
PER = COLS * COLS
ids = json.load(open("points.json"))["points"]["id"]
out = Path("atlas"); out.mkdir(exist_ok=True)

def sheet(k):
    part = ids[k * PER:(k + 1) * PER]
    rows = math.ceil(len(part) / COLS)
    im = Image.new("L", (COLS * CELL, rows * CELL), 0)
    for j, i in enumerate(part):           # only the ink alpha is used (page tints it)
        a = Image.open(f"drawings/{i}.png").getchannel("A").resize((CELL, CELL), Image.LANCZOS)
        im.paste(a, ((j % COLS) * CELL, (j // COLS) * CELL))
    black = Image.new("L", im.size, 0)
    Image.merge("LA", (black, im)).save(out / f"sheet{k}.png", optimize=True)

with ThreadPoolExecutor(4) as ex:
    list(ex.map(sheet, range(math.ceil(len(ids) / PER))))
print(len(ids), "drawings,", math.ceil(len(ids) / PER), "sheets")
