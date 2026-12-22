"""Hằng số dùng chung: mã lớp và màu mask theo định dạng của MODS evaluation toolkit."""
import numpy as np

OBSTACLE, WATER, SKY = 0, 1, 2
# Màu mask (RGB) mà toolkit MODS đọc: đen = vật cản, đỏ = nước, xanh lá = trời
MODS_COLORS = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0]], np.uint8)
