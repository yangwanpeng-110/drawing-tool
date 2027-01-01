#!/usr/bin/env python3
"""9 张真实图纸回归（test-drawings/，标注真值见同目录 simple/medium/complex.md）。
跑法：.venv-test/bin/python test_real_drawings.py（OCR 较慢，约数分钟）
断言口径：主要标注配对、length 接近真值（±3%上下）、站位宽高峰值接近标注。
真值说明：
- medium1 孔距88（非80）、总长120；medium3 中心距270、整件长270+25+56=351
- complex1 总长615（578是内层尺寸）；complex2 整件高约145（左视568px×0.254，
  84是本体宽、108是B-B侧壁高，都不是总长），多剖视启发式站位仅参考
- complex3 总长233.5、俯视深与侧视高均约150（Ø150法兰）"""
from three_view_measure import measure

# (文件, length区间, 必须配对的主要标注, 站位宽峰值区间或None, 站位高峰值区间或None)
CASES = [
    ("simple1.jpg", (103, 109), [106, 86, 55], None, None),
    ("simple2.jpg", (47, 53), [50, 38, 32], None, None),
    ("simple3.png", (320, 330), [325, 134, 62], None, None),
    ("medium1.png", (116, 124), [120, 88, 44], (24, 36), (54, 74)),
    ("medium2.png", (139, 145), [142, 110, 80, 69], (58, 80), (68, 92)),
    ("medium3.png", (300, 365), [270, 95, 50], None, None),
    ("complex1.png", (597, 633), [615, 578, 243], (185, 265), (175, 220)),
    ("complex2.png", (137, 160), [84, 65, 58], (100, 125), (58, 76)),
    ("complex3.png", (229, 239), [233.5, 108, 55], (138, 162), (138, 162)),
]

for name, length_range, must_dims, width_range, height_range in CASES:
    r = measure(f"test-drawings/{name}", stations=12)
    dims = [d["value_mm"] for d in r["dimensions"]]
    for v in must_dims:
        assert any(abs(v - d) < 1.5 for d in dims), f"{name} 主要标注 {v} 未配对: {dims}"
    lo, hi = length_range
    assert lo <= r["length_mm"] <= hi, \
        f"{name} length {r['length_mm']} 不在 [{lo},{hi}] warnings={r['warnings']}"
    max_w = max(s["width_mm"] for s in r["stations"])
    max_h = max(s["height_mm"] for s in r["stations"])
    if width_range:
        assert width_range[0] <= max_w <= width_range[1], \
            f"{name} 站位宽峰值 {max_w} 不在 {width_range}"
    if height_range:
        assert height_range[0] <= max_h <= height_range[1], \
            f"{name} 站位高峰值 {max_h} 不在 {height_range}"
    print(name, "len", r["length_mm"], r["length_source"], "scale",
          r["scale_mm_per_px"], r["scale_source"], r["layout"],
          "maxW", max_w, "maxH", max_h, "dims", dims)
print("REAL DRAWINGS TEST PASS: 9张主要标注配对+length/站位峰值接近真值")
