#!/usr/bin/env python3
"""合成带标注三视图实测：侧视+俯视+尺寸线+标注数字，验证 OCR 标注链路。
真值：总长1550(1000px) 比例1.55mm/px；侧视高433(279px)；俯视宽1057(682px)；
局部标注775(500px，x 0->775)。另加 Ø120 特征标注。
跑法：.venv-test/bin/python test_synthetic.py（需 rapidocr-onnxruntime）"""
import json, sys
from PIL import Image, ImageDraw, ImageFont
from three_view_measure import measure

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H = 1700, 1500
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
f = ImageFont.truetype(FONT, 34)

# 侧视：x200-1200, y171-450（高279px=432mm≈433）
side = [(200, 380), (320, 240), (600, 171), (950, 200), (1200, 300),
        (1200, 450), (700, 450), (350, 430)]
d.polygon(side, outline="black", width=3)
# 俯视：x200-1200, y600-1282（宽682px=1057mm）
top = [(200, 941), (450, 820), (700, 600), (820, 600), (900, 850),
       (1200, 880), (1200, 1002), (900, 1032), (820, 1282), (700, 1282),
       (450, 1062)]
d.polygon(top, outline="black", width=3)


def dim_h(x0, x1, y, text):
    d.line([(x0, y), (x1, y)], fill="black", width=2)
    for x, s in ((x0, 1), (x1, -1)):  # 箭头
        d.polygon([(x, y), (x + 18 * s, y - 6), (x + 18 * s, y + 6)], fill="black")
    d.text(((x0 + x1) / 2, y - 46), text, fill="black", font=f, anchor="ma")


def dim_v(x, y0, y1, text):
    d.line([(x, y0), (x, y1)], fill="black", width=2)
    for y, s in ((y0, 1), (y1, -1)):
        d.polygon([(x, y), (x - 6, y + 18 * s), (x + 6, y + 18 * s)], fill="black")
    d.text((x - 14, (y0 + y1) / 2), text, fill="black", font=f, anchor="rm")


def ext_h(x, y0, y1): d.line([(x, y0), (x, y1)], fill="black", width=1)
def ext_v(y, x0, x1): d.line([(x0, y), (x1, y)], fill="black", width=1)

# 总长标注（侧视下方）+ 延长线
ext_h(200, 460, 540); ext_h(1200, 460, 540); dim_h(200, 1200, 520, "1550")
# 局部标注（侧视上方 x200-700 = 775mm）
ext_h(200, 90, 160); ext_h(700, 90, 165); dim_h(200, 700, 110, "775")
# 高度标注（侧视左侧）
ext_v(171, 90, 190); ext_v(450, 90, 190); dim_v(120, 171, 450, "433")
# 宽度标注（俯视右侧）
ext_v(600, 1210, 1330); ext_v(1282, 1210, 1330)
d.line([(1300, 600), (1300, 1282)], fill="black", width=2)
for y, s in ((600, 1), (1282, -1)):
    d.polygon([(1300, y), (1294, y + 18 * s), (1306, y + 18 * s)], fill="black")
d.text((1320, 941), "1057", fill="black", font=f, anchor="lm")
# 特征标注
d.ellipse([560, 300, 640, 380], outline="black", width=2)
d.text((660, 320), "Ø120", fill="black", font=f)

path = "/tmp/synthetic_drawing.png"
img.save(path)
r = measure(path, stations=10)   # 不给 --length，全靠标注
print(json.dumps(r, ensure_ascii=False, indent=1))

vals = sorted(dm["value_mm"] for dm in r["dimensions"])
assert vals == [433, 775, 1057, 1550], f"标注读数不对: {vals}"
assert r["scale_source"] == "annotated", r["scale_source"]
assert abs(r["scale_mm_per_px"] - 1.55) / 1.55 < 0.01, r["scale_mm_per_px"]
assert abs(r["length_mm"] - 1550) < 16, r["length_mm"]
assert 775 in r["breakpoints_x_mm"], r["breakpoints_x_mm"]
assert any(s["height_source"] == "annotated" and s["height_mm"] == 433
           for s in r["stations"]), "高度标注未对上站位"
assert any(s["width_source"] == "annotated" and s["width_mm"] == 1057
           for s in r["stations"]), "宽度标注未对上站位"
assert any(s["height_source"] == "pixel_measured" for s in r["stations"])
assert r["feature_dimensions"] and r["feature_dimensions"][0]["value_mm"] == 120
print("SYNTHETIC TEST PASS: 标注1550/775/433/1057/Ø120 全读对，"
      f"比例{r['scale_mm_per_px']}，断点{r['breakpoints_x_mm']}")
