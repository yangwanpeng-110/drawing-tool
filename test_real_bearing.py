#!/usr/bin/env python3
"""真实轴承座图纸回归（718x490，标注115/60/50/36/14、2xØ14/Ø28/R22/Ø40/Ø64）。
图源：https://mfgmachined.com/a/104.html 的三视图示例图，下载到本地后跑：
  curl -o /tmp/bearing.png https://mfgmachined.com/image.szhchjm.cn/storage/6837/article/20181220/1545294699987402.png
  .venv-test/bin/python test_real_bearing.py /tmp/bearing.png
真值核对：比例约0.46mm/px；115孔距 x22->138；36槽宽 x62->98；
50中心高 z1->51；14底板厚 z1->15；60深度归左视图 y-30->31；总长约160。"""
import sys
from three_view_measure import measure

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bearing.png"
r = measure(path, stations=12)
dims = {d["value_mm"]: d for d in r["dimensions"]}
assert sorted(dims) == [14, 36, 50, 60, 115], f"配对标注不对: {sorted(dims)}"
assert r["scale_source"] == "annotated", r["scale_source"]
assert abs(r["scale_mm_per_px"] - 0.4615) < 0.01, r["scale_mm_per_px"]
assert r["layout"] == "主俯左", r["layout"]
assert abs(r["length_mm"] - 160) <= 3, r["length_mm"]
assert abs(dims[115]["x_start_mm"] - 22) <= 3 and abs(dims[115]["x_end_mm"] - 138) <= 3
assert abs(dims[36]["x_start_mm"] - 62) <= 3 and abs(dims[36]["x_end_mm"] - 98) <= 3
assert abs(dims[50]["z_top_mm"] - 51) <= 3 and abs(dims[14]["z_top_mm"] - 15) <= 3
assert dims[60]["view"] == "front" and abs(dims[60]["y_end_mm"] - 31) <= 3
feat = {(f["value_mm"], f["kind"]) for f in r["feature_dimensions"]}
assert {(14, "diameter"), (28, "diameter"), (22, "radius"),
        (40, "diameter"), (64, "diameter")} <= feat, feat
assert max(s["width_mm"] for s in r["stations"]) in range(58, 64)
assert max(s["height_mm"] for s in r["stations"]) in range(70, 84)
print("REAL BEARING TEST PASS: 5标注配对+坐标正确，比例", r["scale_mm_per_px"],
      "总长", r["length_mm"], "断点", r["breakpoints_x_mm"])
