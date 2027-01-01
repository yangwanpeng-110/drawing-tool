#!/usr/bin/env python3
"""审计问题回归：千分位/4xØ/M8/角度/单标注/等高分类/水平标注原点/
竖版长轴/OCR缺失降级/异常友好报错/小图警告。跑法 .venv-test/bin/python test_audit.py"""
import subprocess, sys
from PIL import Image, ImageDraw, ImageFont
from three_view_measure import parse_dimension_text, classify, measure, ocr_numbers

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# 1 解析
cases = {
    "1,550": (1550, "linear"), "1,550.5": (1550.5, "linear"),
    "12,345": (12345, "linear"), "12,5": (12.5, "linear"),
    "775": (775, "linear"), "Ø120": (120, "diameter"),
    "4xØ10": (10, "diameter"), "4-Ø10": (10, "diameter"),
    "4×Ø10": (10, "diameter"), "M8": (8, "thread"),
    "M8x1.25": (8, "thread"), "45°": (45, "angle"),
    "30deg": (30, "angle"), "R5": (5, "radius"), "C2": (2, "chamfer"),
}
for text, (v, k) in cases.items():
    p = parse_dimension_text(text)
    assert p and p["value"] == v and p["kind"] == k, (text, p)
for text, (v, k) in {
    "Ra3.2": (3.2, "roughness"), "√3.2": (3.2, "roughness"),
    "⊥1.5 A": (1.5, "geometric"), "1.5 A": (1.5, "geometric"),
    "H7": (None, "fit"), "50H7/f7": (50, "fit"), "Ø50H7": (50, "diameter"),
    "+1.5": (1.5, "tolerance"), "10~20": (10, "range"), "10-20": (10, "range"),
    "50x50": (50, "rect"), "5:1": (None, "scale"), "A-A": (None, "section"),
    "50+0.1/-0.05": (50, "linear"), "50±0.1": (50, "linear"),
    "2x014": (14, "diameter"),
}.items():
    p = parse_dimension_text(text)
    assert p and p["value"] == v and p["kind"] == k, (text, p)
assert parse_dimension_text("Q235") is None
assert parse_dimension_text("10 20") is None
assert parse_dimension_text("4xØ10")["count"] == 4
assert parse_dimension_text("M8x1.25")["pitch"] == 1.25
print("解析 OK")

# 2 等高分类：上下两框同高，上=side 下=top，不选同一框
c = classify([(200, 100, 1200, 400), (200, 600, 1200, 900)])
assert c["side"] == (200, 100, 1200, 400) and c["top"] == (200, 600, 1200, 900), c
print("等高分类 OK")

f = ImageFont.truetype(FONT, 34)

def base_img(path, side_box, top_box, W=1700, H=1500):
    img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
    d.rectangle(side_box, outline="black", width=3)
    d.rectangle(top_box, outline="black", width=3)
    return img, d

def dim_h(d, x0, x1, y, text):
    d.line([(x0, y), (x1, y)], fill="black", width=2)
    for x, s in ((x0, 1), (x1, -1)):
        d.polygon([(x, y), (x + 18 * s, y - 6), (x + 18 * s, y + 6)], fill="black")
    d.text(((x0 + x1) / 2, y - 46), text, fill="black", font=f, anchor="ma")

# 3 水平标注原点：俯视 x 起点错开 200px，标注在俯视下方，x 应从俯视原点算
img, d = base_img("/tmp/a.png", (200, 171, 1200, 450), (400, 600, 1400, 1282))
dim_h(d, 400, 1400, 1360, "1,550")          # 千分位 + 俯视原点
img.save("/tmp/audit_origin.png")
r = measure("/tmp/audit_origin.png", stations=10)
assert r["dimensions"] and r["dimensions"][0]["value_mm"] == 1550, r["dimensions"]
assert r["dimensions"][0]["view"] == "top", r["dimensions"]
assert abs(r["dimensions"][0]["x_start_mm"]) <= 3, r["dimensions"]  # 不是 -310
assert abs(r["dimensions"][0]["x_end_mm"] - 1550) <= 16, r["dimensions"]
# 4 单标注未验证
assert r["scale_source"] == "annotated_unverified", r["scale_source"]
assert any("仅1个标注" in w for w in r["warnings"]), r["warnings"]
r2 = measure("/tmp/audit_origin.png", length_mm=1550, stations=10)
assert r2["scale_source"] == "annotated", r2["scale_source"]
print("水平标注原点+千分位+单标注 OK")

# 5 竖版长轴：两视图高>宽，无 OCR 给总长
img, d = base_img("/tmp/b.png", (200, 100, 480, 1100), (700, 100, 1382, 1100))
img.save("/tmp/audit_vertical.png")
r = measure("/tmp/audit_vertical.png", length_mm=1550, stations=10, use_ocr=False)
assert abs(r["length_mm"] - 1550) < 16 and len(r["stations"]) == 11, r["length_mm"]
assert any("竖版" in w for w in r["warnings"]), r["warnings"]
assert max(s["width_mm"] for s in r["stations"]) > 900  # 俯视宽 682px*1.55
print("竖版长轴 OK")

# 6 小图警告
img, d = base_img("/tmp/c.png", (50, 50, 350, 150), (50, 250, 350, 450), W=500, H=550)
img.save("/tmp/audit_small.png")
r = measure("/tmp/audit_small.png", length_mm=1550, stations=5, use_ocr=False)
assert any("偏小" in w or "长轴仅" in w for w in r["warnings"]), r["warnings"]
print("小图警告 OK")

# 7 OCR 缺失/失败降级：不存在文件不崩（返回空+警告）；use_ocr 在无 OCR 环境由 measure 降级
nums, warn = ocr_numbers("/tmp/nonexistent_xyz.png")
assert nums == [] and warn, (nums, warn)
print("OCR 降级 OK")

# 8 异常友好报错：CLI 不存在文件/坏框选/坏站位，无 traceback，退出码2
for args in (["/tmp/nonexistent_xyz.png"], ["/tmp/audit_small.png", "--length", "-5"],
             ["/tmp/audit_small.png", "--side", "1,2,3", "--top", "0,0,9,9"],
             ["/tmp/audit_small.png", "--stations", "0", "--length", "100"]):
    p = subprocess.run([sys.executable, "three_view_measure.py", *args],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "Traceback" not in p.stderr and "错误" in p.stderr, \
        (args, p.returncode, p.stderr)
print("异常友好报错 OK")
print("AUDIT TEST PASS")
