#!/usr/bin/env python3
"""主俯左布局 + 放宽尺寸线检测 + conf 字符串回归。
真值比例1.55：主视800x500px(1240x775) 俯视800x300(宽465) 左视300x500。
标注：总长1240、链式620+620、短尺寸93(60px)、高775(文字压线断开)。
跑法：.venv-test/bin/python test_layout_dim.py"""
import sys, types
from PIL import Image, ImageDraw, ImageFont
from three_view_measure import measure, classify_layout, ocr_numbers

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
f = ImageFont.truetype(FONT, 34)

# 1 主俯左分类：主视高500>俯视深300，旧长短启发式会认反，对齐识别不能反
boxes = [(200, 150, 1000, 650), (200, 800, 1000, 1100), (1150, 150, 1450, 650)]
c, layout = classify_layout(boxes)
assert layout == "主俯左", layout
assert c["side"] == boxes[0] and c["top"] == boxes[1] and c["front"] == boxes[2], c
print("主俯左分类 OK")

# 2 conf 是字符串也不能丢标注
fake = types.ModuleType("rapidocr_onnxruntime")
class FakeOCR:
    def __call__(self, arr):
        return ([[[[10, 10], [110, 10], [110, 50], [10, 50]], "1550", "0.99"]], None)
fake.RapidOCR = FakeOCR
sys.modules["rapidocr_onnxruntime"] = fake
Image.new("RGB", (200, 100), "white").save("/tmp/conf_str.png")
nums, warn = ocr_numbers("/tmp/conf_str.png")
assert nums and nums[0]["value"] == 1550 and nums[0]["conf"] == 0.99, (nums, warn)
del sys.modules["rapidocr_onnxruntime"]
print("conf 字符串 OK")

# 3 合成主俯左图纸 + 放宽尺寸线场景
img = Image.new("RGB", (1700, 1300), "white")
d = ImageDraw.Draw(img)
d.rectangle([200, 150, 1000, 650], outline="black", width=3)    # 主视
d.rectangle([200, 800, 1000, 1100], outline="black", width=3)   # 俯视
d.rectangle([1150, 150, 1450, 650], outline="black", width=3)   # 左视

def dim_h(x0, x1, y, text):
    d.line([(x0, y), (x1, y)], fill="black", width=2)
    for x, s in ((x0, 1), (x1, -1)):
        d.polygon([(x, y), (x + 18 * s, y - 6), (x + 18 * s, y + 6)], fill="black")
    d.text(((x0 + x1) / 2, y - 46), text, fill="black", font=f, anchor="ma")

# 链式标注：一条线 x200-1000，延长线在 200/600/1000，两格各 620
for x in (200, 600, 1000):
    d.line([(x, 70), (x, 140)], fill="black", width=1)
d.line([(200, 100), (1000, 100)], fill="black", width=2)
d.text((400, 54), "620", fill="black", font=f, anchor="ma")
d.text((800, 54), "620", fill="black", font=f, anchor="ma")
# 总长标注（主俯之间，贴近主视底边）
dim_h(200, 1000, 710, "1240")
# 短尺寸 60px（旧 min_len=80 会漏）
for x in (200, 260):
    d.line([(x, 1110), (x, 1180)], fill="black", width=1)
dim_h(200, 260, 1160, "93")
# 高度标注：文字压线，线在文字处断开 80px
for y in (150, 650):
    d.line([(90, y), (190, y)], fill="black", width=1)
d.line([(140, 150), (140, 310)], fill="black", width=2)
d.line([(140, 390), (140, 650)], fill="black", width=2)
d.text((140, 350), "775", fill="black", font=f, anchor="mm")
img.save("/tmp/layout_dim.png")

r = measure("/tmp/layout_dim.png", stations=10)
print("layout", r["layout"], "scale", r["scale_mm_per_px"], r["scale_source"])
print("dims", [(x["value_mm"], x["span_px"], x["orient"]) for x in r["dimensions"]])
print("warnings", r["warnings"])
assert r["layout"] == "主俯左", r["layout"]
vals = sorted(x["value_mm"] for x in r["dimensions"])
assert vals == [93, 620, 620, 775, 1240], vals
assert abs(r["scale_mm_per_px"] - 1.55) / 1.55 < 0.01, r["scale_mm_per_px"]
assert abs(r["length_mm"] - 1240) < 13, r["length_mm"]
assert max(s["height_mm"] for s in r["stations"]) == 775, r["stations"]
assert abs(max(s["width_mm"] for s in r["stations"]) - 465) <= 5, r["stations"]
print("LAYOUT/DIM TEST PASS: 主俯左+链式620x2+短93+压线775+总长1240")
