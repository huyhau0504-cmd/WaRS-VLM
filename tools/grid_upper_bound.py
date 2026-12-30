"""Mức trần do lưới: thu mask đúng (vd mask của mạng phân đoạn chuyên dụng) về lưới GH×GW theo đa số như nhãn huấn luyện
VLM, phóng lại kích thước cũ rồi ghi mask màu MODS. Chấm thư mục ra bằng tools/eval_mods.py: F1 đạt được là mức tối đa của
một VLM đoán đúng mọi ô ở lưới đó.

    python tools/grid_upper_bound.py --src preds/e7_int8 --out preds/e7_int8_grid12x16 --grid 12 16
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlmseg import MODS_COLORS  # noqa: E402
from vlm_seg import grid_to_mask, mask_to_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="thư mục <seq>/<khung>.png, mask màu MODS")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, nargs=2, required=True, metavar=("H", "W"))
    a = ap.parse_args()
    n = 0
    for p in sorted(Path(a.src).glob("*/*.png")):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        cls = np.full(rgb.shape[:2], 4, np.uint8)
        for c, col in enumerate(MODS_COLORS):
            cls[(rgb == col).all(-1)] = c
        g = grid_to_mask(mask_to_grid(cls, *a.grid), *cls.shape)
        q = Path(a.out) / p.parent.name / p.name
        q.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(q), cv2.cvtColor(MODS_COLORS[g], cv2.COLOR_RGB2BGR))
        n += 1
    print(f"{n} mask → {a.out} (lưới {a.grid[0]}×{a.grid[1]})")


if __name__ == "__main__":
    main()
