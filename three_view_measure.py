#!/usr/bin/env python3
"""
三视图识图量测工具（自制骨架，可运行）
输入：一张含侧视+俯视(+正视)的三视图图片 + 已知总长 mm（可选总宽/总高校验）
输出：各站位 x / 宽 / 高 / z底 / z顶 / 中心偏移 尺寸表 JSON，供 NX/SW/AutoCAD 建模

准确性设计：
1. Otsu 自适应二值化，不用固定阈值 128（抗扫描灰度差异）
2. 连通域清理：去掉文字、尺寸箭头等小碎片，只留大轮廓
3. 投影法分割视图（行/列占用率找空白带），也可手动给视图框兜底
4. 比例标定：侧视长与俯视长应相等，两者标定互相校验，偏差>2% 报警
5. 站位量测：窗口内多列取中位数，抗单根天线/中心线干扰；边缘用灰度重心亚像素修正
6. 对称性：俯视宽以中心线为准左右取大者×2，防一侧翼尖被裁
7. 校验：用站位表重投影轮廓，与原图轮廓算 IoU；<0.9 提示重测/手动框选
8. 每站位标出处 measured/assumed，估算值不冒充实测

标注尺寸 OCR（有标注按标注、没有才像素估测）：
9. RapidOCR 读图上尺寸数字+位置（pip install rapidocr-onnxruntime；没装则跳过并警告）
10. 检水平/垂直尺寸线（长细线、两侧空白，区别于轮廓边），数字配最近尺寸线
11. 标注值÷尺寸线像素跨度=比例，多个标注取中位数并交叉校验；标注端点换算坐标
12. 每字段标 source：annotated=图上标注 / pixel_measured=像素量测估算，不混冒
13. 尺寸线与标注文字从轮廓掩膜剔除，不污染视图分割
14. 黑底 CAD 图自动反色（灰度中位数判底色，量测与 OCR 同步反色）
15. 整页图纸：图框四边长线剔除+框外清零（图集图框占用0.85-0.88，
    旧88%门槛剔不净会整页填实）、右下标题栏/右上参数表剔除
    （不算视图、栏内数字不配线）；投影分割认低占用谷值带
16. 总长标注优先：已配线最大标注（比例离群者除外）与像素长轴
    吻合、或视图长轴互相矛盾像素不可信时，以标注/最大直径为准；
    孔距/中心距（无内层佐证、明显小于像素长轴）不冒充总长

依赖：numpy, scipy, Pillow；OCR 可选 rapidocr-onnxruntime（无 OpenCV 也能跑）
用法：
  python three_view_measure.py drawing.png --length 1550 --width 1057 --height 433 --stations 12
  有标注时 --length 可省，比例与总长由标注算出
  手动框选兜底：--side 0,0,800,300 --top 0,320,800,700 --front 820,0,1100,300
"""
import argparse, json, re, sys
from dataclasses import dataclass, asdict
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from scipy import ndimage


# ---------- 1. 预处理 ----------
def load_gray(path: str) -> np.ndarray:
    gray, _ = load_gray_info(path)
    return gray


def load_gray_info(path: str):
    """读灰度图；黑底 CAD 图（中位数<128）自动反色成白底黑线。
    返回 (gray, 是否反色)。不反色时黑底整页会被当成一个大轮廓，
    只检出一个视图（medium1/3、complex1-3 实测）。"""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):          # 透明底合成白底
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    if np.median(gray) < 128:
        return 255.0 - gray, True
    return gray, False


def otsu(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    p = hist / hist.sum()
    omega = np.cumsum(p)                       # 前景占比
    mu = np.cumsum(p * np.arange(256))         # 前景灰度累计
    mu_t = mu[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma2 = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma2[~np.isfinite(sigma2)] = -1
    return float(np.argmax(sigma2)) + 0.5      # 阈值取两类之间，纯黑白图也成立


def saturated_mask(path: str):
    """CAD 彩色标注层掩膜：饱和像素（通道差>80）多为尺寸线/中心线/
    剖面线，轮廓是黑/白。填孔前切断它们，防尺寸框被填实撑大视图框。
    灰度图/照片饱和占比太低或太高（彩色轮廓）时返回 None 不切。"""
    try:
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img, dtype=np.int16)
    except Exception:
        return None
    sat = (arr.max(2) - arr.min(2)) > 80
    frac = sat.mean()
    if frac < 0.0005 or frac > 0.20:
        return None
    return sat


def _strip_frame(mask: np.ndarray) -> np.ndarray:
    """剔整页图框。图集整页图框占用率只有0.85-0.88（图框内缩、
    标题栏占底边一段），旧>88%门槛剔不净，图框围成的整页被
    fill_holes 填实（掩膜占比0.70）、视图分割全失效。
    新判据：外围15%内占用>70%的长线，四边中至少三边命中才认
    图框并整边剔除（裁剪图视图边最多命中一两边，不误剔）；
    命中不足三边时退回旧>88%单边剔除。"""
    h, w = mask.shape
    top = [y for y in range(int(h * 0.15)) if mask[y].mean() > 0.70]
    bot = [y for y in range(int(h * 0.85), h) if mask[y].mean() > 0.70]
    left = [x for x in range(int(w * 0.15)) if mask[:, x].mean() > 0.70]
    right = [x for x in range(int(w * 0.85), w) if mask[:, x].mean() > 0.70]
    out = mask.copy()
    if sum(bool(s) for s in (top, bot, left, right)) >= 3:
        for y in top + bot:
            out[max(0, y - 3):y + 4] = False
        for x in left + right:
            out[:, max(0, x - 3):x + 4] = False
        # 图框外（图名/页码）不算视图，整片清掉防连通
        if top: out[:max(top) + 1] = False
        if bot: out[min(bot):] = False
        if left: out[:, :max(left) + 1] = False
        if right: out[:, min(right):] = False
        return out
    for y in list(range(int(h * 0.10))) + list(range(int(h * 0.90), h)):
        if mask[y].mean() > 0.88:
            out[max(0, y - 2):y + 3] = False
    for x in list(range(int(w * 0.10))) + list(range(int(w * 0.90), w)):
        if mask[:, x].mean() > 0.88:
            out[:, max(0, x - 2):x + 3] = False
    return out


def clean_mask(gray: np.ndarray, min_area_ratio: float = 0.0005,
               exclude: np.ndarray = None,
               cut: np.ndarray = None,
               cut_trusted: bool = False) -> np.ndarray:
    """二值化 + 去小连通域（文字/箭头/噪点）+ 填内部孔洞（轮廓线围成的面）
    exclude：尺寸线/标注文字掩膜，先剔除再分割视图
    cut：标注线（尺寸线+延长线）细线掩膜，填孔前切断——延长线连着
    轮廓时会与轮廓边围出假填充区、撑大视图框。切断带保护：切后
    填充面积若骤降>30%（切到了轮廓边导致填漏）则放弃切断。"""
    mask = gray < otsu(gray)
    if exclude is not None:
        mask = mask & ~exclude
    if cut is not None and cut.any():
        # 只切细线像素：4邻域中至多2个同属掩膜（线身），交点/粗区不切
        nb = np.zeros(mask.shape, int)
        nb[1:, :] += mask[:-1, :]; nb[:-1, :] += mask[1:, :]
        nb[:, 1:] += mask[:, :-1]; nb[:, :-1] += mask[:, 1:]
        cut_mask = mask & ~(cut & (nb <= 2))
        filled_cut = ndimage.binary_fill_holes(cut_mask)
        filled_raw = ndimage.binary_fill_holes(mask)
        # 可信切断（彩色标注层）：尺寸框填实面积本就该消失，不设面积保护；
        # 不可信切断（配对线猜测）保留保护，防切到轮廓边填漏
        if cut_trusted or filled_cut.sum() >= 0.7 * max(filled_raw.sum(), 1):
            mask = cut_mask
    mask = _strip_frame(mask)   # 整页图框不连通各视图
    if cut is not None:
        # 切断标注线会在轮廓上留小缺口，填孔前闭运算封口，
        # 防轮廓填漏碎成小片、视图框塌掉（simple1/2 实测）
        mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)       # 线框图 -> 实心轮廓
    lab, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("图中没有检出线条，检查图片")
    areas = ndimage.sum_labels(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        bbox_area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
        # 视图轮廓填实后占包围盒比例高；尺寸线/延长线/文字是细长低占比，剔除
        keep[i] = areas[i - 1] >= max(30, mask.size * min_area_ratio) and \
            areas[i - 1] / bbox_area >= 0.15
    return keep[lab]


# ---------- 2. 视图分割 ----------
@dataclass
class View:
    name: str
    box: tuple          # x0,y0,x1,y1（原图坐标）
    mask: np.ndarray    # 该视图裁剪后的实心轮廓

    @property
    def w(self): return self.box[2] - self.box[0]
    @property
    def h(self): return self.box[3] - self.box[1]


def split_by_projection(mask: np.ndarray, min_gap: int = 8) -> list[tuple]:
    """行/列投影找空白带，递归切分出各视图包围盒。
    整页图纸视图间隙常被中心线/延长线/剖切符号穿过，没有全空白带，
    再认低占用谷值带（占用<=1% 且宽>=6px）切分；视图本体内部
    占用远高于此，不会被误切。"""
    def gaps(occ):
        out, start = [], None
        for i, v in enumerate(occ):
            if not v and start is None: start = i
            if v and start is not None:
                if start > 0 and i - start >= min_gap: out.append((start, i))  # 只切内部空白带
                start = None
        return out

    def valleys(counts, perp):
        thresh = max(2, int(0.01 * perp))
        out, start = [], None
        for i, v in enumerate(counts):
            if v <= thresh and start is None: start = i
            if v > thresh and start is not None:
                if start > 0 and i - start >= 6:
                    seg = counts[start:i]
                    out.append(start + int(np.argmin(seg)))
                start = None
        return out

    def recurse(x0, y0, x1, y1, depth=0):
        sub = mask[y0:y1, x0:x1]
        if sub.sum() < 200 or depth > 5:
            return [(x0, y0, x1, y1)] if sub.sum() >= 200 else []
        for axis, occ in ((1, sub.any(0)), (0, sub.any(1))):   # 先切列再切行
            for g0, g1 in gaps(occ):
                mid = (g0 + g1) // 2
                if axis == 1 and 0 < mid < x1 - x0:
                    return recurse(x0, y0, x0 + mid, y1, depth + 1) + \
                           recurse(x0 + mid, y0, x1, y1, depth + 1)
                if axis == 0 and 0 < mid < y1 - y0:
                    return recurse(x0, y0, x1, y0 + mid, depth + 1) + \
                           recurse(x0, y0 + mid, x1, y1, depth + 1)
        # 无全空白带：低占用谷值带切（中心线穿过间隙的整页图）
        for axis, counts, perp in ((1, sub.sum(0), y1 - y0),
                                   (0, sub.sum(1), x1 - x0)):
            for mid in valleys(counts, perp):
                if axis == 1 and 0 < mid < x1 - x0:
                    left = recurse(x0, y0, x0 + mid, y1, depth + 1)
                    right = recurse(x0 + mid, y0, x1, y1, depth + 1)
                    if left and right:
                        return left + right
                if axis == 0 and 0 < mid < y1 - y0:
                    up = recurse(x0, y0, x1, y0 + mid, depth + 1)
                    down = recurse(x0, y0 + mid, x1, y1, depth + 1)
                    if up and down:
                        return up + down
        return [(x0, y0, x1, y1)]

    boxes = []
    for x0, y0, x1, y1 in recurse(0, 0, mask.shape[1], mask.shape[0]):
        ys, xs = np.where(mask[y0:y1, x0:x1])
        if len(xs) < 200: continue
        boxes.append((x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1))
    return sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def filter_title_blocks(boxes: list[tuple], shape) -> tuple[list, list]:
    """剔除整页图纸右下标题栏框：贴右下图框、宽扁（宽>2.2高）、
    位于页面下部。标题栏格子填实后与视图同为大连通域，不剔会被
    当成视图（medium2 曾把标题栏当 side、总长179）。返回 (保留, 剔除)。"""
    H, W = shape
    kept, removed = [], []
    for b in boxes:
        x0, y0, x1, y1 = [int(v) for v in b]
        w, h = x1 - x0, y1 - y0
        if (x1 > 0.85 * W and y1 > 0.88 * H and y0 > 0.70 * H
                and h < 0.20 * H and w > 2.2 * h):
            removed.append((x0, y0, x1, y1))
        else:
            kept.append((x0, y0, x1, y1))
    return kept, removed


def _align_err(a0, a1, b0, b1):
    """两区间对齐误差：端点差相对长度，0=完全对齐（长对正/高平齐）"""
    length = max(a1 - a0, b1 - b0, 1)
    return (abs(a0 - b0) + abs(a1 - b1)) / length


def detect_main_top_left(boxes: list[tuple]):
    """国标主俯左布局识别：主视图左上，俯视图在主视正下方（长对正：
    x 起止对齐），左视图在主视正右方（高平齐：y 起止对齐），且
    左视宽≈俯视高（宽相等）。对齐关系比长短启发式可靠——主视高
    大于俯视深时，旧启发式会把主/俯认反。
    返回 ({"side":主视,"top":俯视,"front":左视}, "主俯左") 或 None。
    只有主+俯对齐（无左视）也认，布局名"主俯"。"""
    # 碎片/局部放大图面积远小于主视图，不能当主/俯（对齐再好也不认）
    max_area = max((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    big = [i for i, b in enumerate(boxes)
           if (b[2] - b[0]) * (b[3] - b[1]) >= 0.10 * max_area]
    best = None
    for mi, m in enumerate(boxes):
        if mi not in big:
            continue
        mw, mh = m[2] - m[0], m[3] - m[1]
        for ti, t in enumerate(boxes):
            if ti == mi or ti not in big or t[1] < m[3] - 0.05 * mh:  # 俯视须在主视下方
                continue
            err_x = _align_err(m[0], m[2], t[0], t[2])   # 长对正
            if err_x > 0.35:   # 整页图框含标注区，对齐误差放宽，靠 score 选最优
                continue
            left, err_y, err_w = None, 0.0, 0.0
            for li, l in enumerate(boxes):
                if li in (mi, ti) or l[0] < m[2] - 0.05 * mw:  # 左视在主视右方
                    continue
                e_y = _align_err(m[1], m[3], l[1], l[3])       # 高平齐
                if e_y > 0.35:
                    continue
                # 宽相等：左视宽 ≈ 俯视高
                e_w = abs((l[2] - l[0]) - (t[3] - t[1])) / max(l[2] - l[0], t[3] - t[1], 1)
                if left is None or e_y + e_w < err_y + err_w:
                    left, err_y, err_w = l, e_y, e_w
            # 有左视且三对齐都好才算完整主俯左；宽相等差太多则左视不可信，降为 主俯
            if left is not None and err_w > 0.35:
                left = None
            score = err_x + (err_y + err_w if left is not None else 0.5)
            if best is None or score < best[0]:
                out = {"side": m, "top": t}
                if left is not None:
                    out["front"] = left
                best = (score, out, "主俯左" if left is not None else "主俯")
    if best is None:
        return None
    _, out, layout = best
    rest = [b for b in boxes if b not in out.values()]
    if "front" not in out and rest:
        out["front"] = rest[0]
    return out, layout


def classify_layout(boxes: list[tuple]):
    """返回 (视图框 dict, 布局名)。先认主俯左对齐布局，认不出再走长短启发式。"""
    found = detect_main_top_left(boxes) if len(boxes) >= 2 else None
    if found:
        return found
    return classify(boxes), "启发式"


def classify(boxes: list[tuple]) -> dict[str, tuple]:
    """启发式分类：长轴最长的两个是侧视/俯视，其中短轴较小=侧视、较大=俯视；
    剩下接近方形的是正视。分类不准时用 --side/--top/--front 手动指定。
    等高（短轴相等）时按位置分：上方的为侧视、下方的为俯视（国标常用布局），
    同排则左侧为侧视。竖版（长轴垂直）同理按高度选、短轴=宽度分。"""
    if len(boxes) < 2:
        raise ValueError("只检出一个视图，请手动框选 --side/--top")
    # 长轴取宽/高大者：混合朝向（主视竖长、俯视横长，如 L 支架）也能选对；
    # 碎片/局部放大图面积太小不参与 side/top 竞选
    max_area = max((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    cand = [i for i, b in enumerate(boxes)
            if (b[2] - b[0]) * (b[3] - b[1]) >= 0.08 * max_area]
    if len(cand) < 2:
        cand = list(range(len(boxes)))
    long_len = lambda b: max(b[2] - b[0], b[3] - b[1])
    short_len = lambda b: min(b[2] - b[0], b[3] - b[1])
    idx = sorted(cand, key=lambda i: -long_len(boxes[i]))[:2]
    a, b = boxes[idx[0]], boxes[idx[1]]
    if abs(short_len(a) - short_len(b)) <= max(2, 0.02 * max(short_len(a), short_len(b))):
        # 等高/等宽：不能用 min/max（会选到同一个框），按位置分
        if abs(a[1] - b[1]) > 4:            # 上下排：上=侧视，下=俯视
            side_i, top_i = (idx[0], idx[1]) if a[1] < b[1] else (idx[1], idx[0])
        else:                               # 同排：左=侧视，右=俯视
            side_i, top_i = (idx[0], idx[1]) if a[0] < b[0] else (idx[1], idx[0])
    elif short_len(a) < short_len(b):
        side_i, top_i = idx[0], idx[1]
    else:
        side_i, top_i = idx[1], idx[0]
    rest = [boxes[i] for i in range(len(boxes)) if i not in (side_i, top_i)]
    out = {"side": boxes[side_i], "top": boxes[top_i]}
    if rest:
        out["front"] = max(rest, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return out


def is_vertical_layout(boxes: list[tuple]) -> bool:
    """两个最大视图都明显高>宽 => 长轴垂直的竖版图纸"""
    if len(boxes) < 2:
        return False
    biggest = sorted(boxes, key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))[:2]
    return all((b[3] - b[1]) > (b[2] - b[0]) * 1.2 for b in biggest)


# ---------- 3. 站位量测 ----------
def column_extents(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每列轮廓的上下边缘行号（无轮廓列为 nan）。
    只认长度足够的实心段：中心线/引出线在轮廓外只有1-2px，
    按 min/max 取包络会被中心线拉高（真图站位高误报50mm）。"""
    h, w = mask.shape
    min_run = max(3, int(h * 0.02))
    top = np.full(w, np.nan); bot = np.full(w, np.nan)
    for x in range(w):
        runs = _runs(mask[:, x], min_run)
        if runs:
            top[x] = runs[0][0]
            bot[x] = runs[-1][1] - 1
    return top, bot


def station_profile(view: View, n: int, win_ratio: float = 0.01):
    """沿长轴 n+1 个站位，窗口多列中位数抗干扰，返回 (上边缘, 下边缘) 像素坐标"""
    top, bot = column_extents(view.mask)
    win = max(1, int(view.w * win_ratio))
    tops, bots = [], []
    for i in range(n + 1):
        cx = int(round(i * (view.w - 1) / n))
        lo, hi = max(0, cx - win), min(view.w, cx + win + 1)
        t = top[lo:hi]; b = bot[lo:hi]
        # 窗口内取近极值百分位而非中位数：底座/法兰耳等窄峰值只占
        # 窗口少数列，中位数会把峰值抹掉（complex2 底座宽102量成84）；
        # 10/90 百分位仍抗单列尺寸框/引出线干扰
        tops.append(float(np.nanpercentile(t, 10)) if np.isfinite(t).any() else np.nan)
        bots.append(float(np.nanpercentile(b, 90)) if np.isfinite(b).any() else np.nan)
    return np.array(tops), np.array(bots)


def smooth(a: np.ndarray, k: int = 3) -> np.ndarray:
    """中值平滑去毛刺，保留真实台阶（不用均值，防抹平翼面突变）"""
    if len(a) < k: return a
    pad = np.pad(a, k // 2, mode="edge")
    return np.array([np.nanmedian(pad[i:i + k])
                     if np.isfinite(pad[i:i + k]).any() else np.nan
                     for i in range(len(a))])


# ---------- 4. 校验 ----------
def reprojection_iou(view: View, tops, bots, n: int) -> float:
    """站位表插值重投影轮廓 vs 原轮廓 IoU，衡量量测是否贴合原图"""
    xs = np.linspace(0, view.w - 1, n + 1)
    cols = np.arange(view.w)
    t = np.interp(cols, xs, np.nan_to_num(tops, nan=view.h))
    b = np.interp(cols, xs, np.nan_to_num(bots, nan=-1))
    yy = np.arange(view.h)[:, None]
    recon = (yy >= t[None, :]) & (yy <= b[None, :])
    inter = (recon & view.mask).sum(); union = (recon | view.mask).sum()
    return float(inter / union) if union else 0.0


# ---------- 5. 标注尺寸 OCR ----------
_NUM = r"\d[\d\s,'’]*(?:\.\d+)?|\d+(?:\.\d+)?"


def parse_number_token(tok: str):
    """数字串 -> float，处理千分位与小数逗号：
    1,550 / 1,550.5 / 12,345,678 / 1 550 / 1'550 = 千分位；
    12,5 / 12,50 = 小数逗号（逗号后1-2位）；1.550 按小数（工程图常规）。"""
    t = tok.strip().replace(" ", "").replace("’", "'")
    if not t:
        return None
    if re.fullmatch(r"\d{1,3}(?:[,' ]\d{3})+(?:\.\d+)?", tok.strip()) or \
       re.fullmatch(r"\d{1,3}(?:[,' ]\d{3})+(?:\.\d+)?", t):
        return float(t.replace(",", "").replace("'", ""))
    if re.fullmatch(r"\d+,\d{1,2}", t):            # 小数逗号
        return float(t.replace(",", "."))
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return float(t)
    m = re.search(r"\d+(?:\.\d+)?", t)
    return float(m.group()) if m else None


def parse_dimension_text(text: str):
    """标注文字 -> {value,kind,count,...} 或 None。
    kind: linear/diameter/radius/thread/angle/chamfer/roughness/geometric/
    fit/range/rect/tolerance/scale/section/label。
    只有 linear 参与尺寸线跨度标定；污染类（Ra/形位公差/配合/比例/
    剖视标记/范围/矩形）先分类为非 linear，保留信息不配线。
    4xØ10 取 Ø 后 10；M8x1.25 螺纹；50+0.1/-0.05 名义值仍是真尺寸；
    纯数字白名单兜底，残留字母/双数字串不冒充 linear。"""
    if not text:
        return None
    t = text.strip().replace("×", "x").replace("Ｘ", "x").replace("✕", "x")
    t = t.replace("：", ":").replace("～", "~").replace("〜", "~") \
         .replace("−", "-").replace("–", "-").replace("—", "-").replace("＋", "+")
    NUM = r"\d+(?:\.\d+)?"
    # ① 比例/剖视/技术要求等标签（冒号在图纸上是比例/锥度，不配跨度线）
    if re.search(rf"{NUM}\s*:\s*{NUM}", t):
        return {"value": None, "kind": "scale", "count": 1}
    if re.fullmatch(r"[A-Za-z]\d?\s*-\s*[A-Za-z]\d?", t) or \
            any(k in t for k in ("剖视", "剖面", "向视图", "技术要求", "局部放大")):
        return {"value": None, "kind": "section", "count": 1}
    if re.search(r"[\u4e00-\u9fff]", t) and not re.search(r"[ØøΦφRrMm]\s*\d", t):
        # 中文文字块（技术要求/标题栏/图名）不是尺寸；带 Ø/R/M 的复合标注除外
        if not re.fullmatch(rf"[\u4e00-\u9fff\s]*{NUM}[\u4e00-\u9fff\s]*", t):
            return {"value": None, "kind": "label", "count": 1}
    # ② 粗糙度 Ra（须在半径 R 之前）
    m = re.search(rf"(?:R[az]|√|▽|∇)\s*({NUM})|({NUM})\s*(?:μm|um)\b", t, re.I)
    if m:
        return {"value": float(m.group(1) or m.group(2)),
                "kind": "roughness", "count": 1}
    # ③ 形位公差框：符号+数值+可选基准字母；拆框只剩"1.5 A"也认
    m = re.search(rf"[⏤⏥○◎⌭⌒∥⊥∠⌖↗⌯/]\s*[ØøΦφ]?\s*({NUM})"
                  rf"(?:\s*([A-E](?:\s*-\s*[A-E])?))?", t)
    if m and re.search(r"[⏤⏥○◎⌭⌒∥⊥⌖↗⌯]", t):
        return {"value": float(m.group(1)), "kind": "geometric", "count": 1}
    m = re.fullmatch(rf"({NUM})\s+([A-E](?:\s*-\s*[A-E])?)", t)
    if m:
        return {"value": float(m.group(1)), "kind": "geometric", "count": 1}
    count = 1
    m = re.match(r"^(\d+)\s*[-xX*]\s*(?=[ØøΦφRrMmSsCc])", t)
    if m:                                          # 数量前缀 4xØ / 4-Ø
        count = int(m.group(1))
        t = t[m.end():]
    # ④ 配合代号：50H7/f7、50f7 降为 fit（无确定单跨度）；Ø50H7 保留 diameter
    FIT = r"(?:JS|js|[A-HJNPS-TV-Z]|[a-hjnps-tv-z])(?:[5-9]|1[0-2])"  # 排除 R/M/C 防抢半径/螺纹/倒角
    m = re.fullmatch(rf"([ØøΦφ])?\s*({NUM})\s*({FIT})(?:\s*/\s*({FIT}))?(?:\(.*\))?", t)
    if m:
        kind = "diameter" if m.group(1) and not m.group(4) else "fit"
        return {"value": float(m.group(2)), "kind": kind, "count": count,
                "fit": [g for g in m.groups()[2:] if g]}
    if re.fullmatch(rf"{FIT}(?:/{FIT})?|[0-9][HhGg](?:/[0-9][HhGg])?|IT\d+", t):
        return {"value": None, "kind": "fit", "count": count}
    # ⑤ 偏差：裸带符号偏差是公差；名义+偏差仍是真尺寸
    if re.fullmatch(rf"[±+\-]\s*{NUM}", t):
        v = abs(float(t.replace("±", "")))
        # 大数值带负号多半是箭头/引线误读（-55），真偏差通常<10
        return {"value": v, "kind": "tolerance" if v < 10 else "linear",
                "count": count}
    m = re.fullmatch(rf"([ØøΦφ])?\s*({NUM})\s*(?:±\s*({NUM})|"
                     rf"\+\s*({NUM})\s*(?:/\s*|\s+)(-?{NUM}|0)|"
                     rf"0\s*/\s*-\s*({NUM})|-\s*({NUM}))", t)
    if m and any(m.groups()[2:]):
        # 50-0.05 是偏差（第二数<1）；10-20 是范围，留给⑥
        if m.group(7) and float(m.group(7)) >= 1:
            pass
        else:
            return {"value": float(m.group(2)),
                    "kind": "diameter" if m.group(1) else "linear",
                    "count": count}
    # ⑥ 范围 10~20 / 10-20
    m = re.fullmatch(rf"({NUM})\s*(?:~|至)\s*({NUM})\s*(?:mm)?", t) or \
        re.fullmatch(rf"({NUM})\s*-\s*({NUM})", t)
    if m:
        return {"value": float(m.group(1)), "kind": "range", "count": count,
                "values": [float(m.group(1)), float(m.group(2))]}
    m = re.match(r"^(\d+)\s*[-xX*]\s*0(\d+(?:\.\d+)?)", t)
    if m:                       # 2x014 = 2xØ14，不是矩形
        return {"value": float(m.group(2)), "kind": "diameter",
                "count": int(m.group(1))}
    # ⑦ 矩形/数量×纯数字 50x50（M8x1.25、4xØ10 含字母不命中）
    m = re.fullmatch(rf"({NUM})\s*[xX]\s*({NUM})(?:\s*[xX]\s*({NUM}))?", t)
    if m:
        vals = [float(g) for g in m.groups() if g]
        return {"value": vals[0], "kind": "rect", "count": count, "values": vals}
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|deg|度)", t, re.I) or \
        re.search(r"∠\s*(\d+(?:\.\d+)?)", t)
    if m:
        return {"value": float(m.group(1)), "kind": "angle", "count": count}
    m = re.search(r"[Mm]\s*(\d+(?:\.\d+)?)(?:\s*[xX]\s*(\d+(?:\.\d+)?))?", t)
    if m and re.search(r"(?:^|[^A-Za-z])[Mm]\s*\d", t):
        out = {"value": float(m.group(1)), "kind": "thread", "count": count}
        if m.group(2):
            out["pitch"] = float(m.group(2))
        return out
    m = re.search(r"[ØøΦφ]\s*(" + _NUM + r")", t)
    if m:
        v = parse_number_token(m.group(1))
        return {"value": v, "kind": "diameter", "count": count} if v else None
    # OCR 常把 Ø 读成 0：2x014=2xØ14、J028V4=Ø28深4、040=Ø40、064=Ø64。
    m = re.match(r"^(\d+)\s*[-xX*]\s*0(\d+(?:\.\d+)?)", t)
    if m:
        return {"value": float(m.group(2)), "kind": "diameter",
                "count": int(m.group(1))}
    m = re.search(r"(?<![0-9.])0(\d{2,3}(?:\.\d+)?)(?![0-9])", t)
    if m:
        return {"value": float(m.group(1)), "kind": "diameter", "count": count}
    # 斜引出 Ø 常误读为 p/P/q（压盘 Ø306 读成 p306）
    m = re.fullmatch(r"[pPqQ]\s*(\d{2,3}(?:\.\d+)?)", t)
    if m:
        return {"value": float(m.group(1)), "kind": "diameter", "count": count}
    m = re.search(r"(?:SR|R)\s*(" + _NUM + r")", t, re.I)
    if m:
        v = parse_number_token(m.group(1))
        return {"value": v, "kind": "radius", "count": count} if v else None
    m = re.search(r"(?:^|[^A-Za-z])C\s*(\d+(?:\.\d+)?)", t)
    if m:
        return {"value": float(m.group(1)), "kind": "chamfer", "count": count}
    m = re.fullmatch(r"(\d{1,3})D", t)
    if m:                       # 80 尾零误读为 D（竖排小字实测）
        return {"value": float(m.group(1)) * 10, "kind": "linear", "count": count}
    # ⑧ 白名单兜底：整串纯数字（可带 mm/括号）才算 linear
    m = re.fullmatch(r"\(?\s*(\d{1,3}(?:[,' ]\d{3})+(?:\.\d+)?|\d+,\d{1,2}|"
                     r"\d+(?:\.\d+)?)\s*(?:mm)?\)?", t)
    if not m:
        return None
    v = parse_number_token(m.group(1))
    if v is None:
        return None
    if v < 1:
        return {"value": v, "kind": "tolerance", "count": count}
    return {"value": v, "kind": "linear", "count": count}

def ocr_numbers(path: str):
    """读图上尺寸数字与位置。返回 ([{value,kind,text,box,center,conf}], 警告或None)
    kind: linear/diameter/radius/thread/angle/chamfer。
    OCR 缺失或运行失败都降级为空表+警告（纯像素量测），不崩、不猜。"""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return [], "未装 rapidocr-onnxruntime，标注尺寸未读，已降级纯像素量测" \
                   "（pip install rapidocr-onnxruntime）"
    try:
        base = Image.open(path).convert("RGB")
        if np.median(np.asarray(base.convert("L"))) < 128:
            base = ImageOps.invert(base)      # 黑底 CAD：反色后 OCR 才读得出
        ocr = RapidOCR()
    except Exception as e:
        return [], f"OCR 运行失败（{type(e).__name__}: {e}），已降级纯像素量测"
    # 多遍读：原图放大（小字/R22）、增强预处理遍（浅灰标注字拉对比度+
    # 锐化，部门环境漏读115总长即浅字置信低被丢）、顺/逆时针转90
    # （竖排标注50/14/Ø40）。真图实测单遍漏读一半标注。
    # 置信分级：<0.4 丢弃；0.4-0.6 标 conf_low 保留，须配上尺寸线且
    # 比例进共识组才采信（见 pair_dimensions 全局分配），不单独定比例。
    W, H = base.size
    factor = 3 if max(W, H) < 2000 else 1
    gray_img = base.convert("L")
    enhanced = ImageOps.autocontrast(gray_img, cutoff=1).filter(
        ImageFilter.UnsharpMask(radius=2, percent=180, threshold=2)).convert("RGB")
    # 提速：必跑原图+增强+双旋转4遍；分块/5倍放大是补漏遍，
    # 前4遍已读到>=10个尺寸数字时跳过。增强遍不能省：complex1
    # 总长615/578只在增强遍读出，省掉回归即挂（实测）。
    passes = [(base, lambda x, y: (x, y), factor, False),
              (enhanced, lambda x, y: (x, y), factor, False),
              (base.rotate(-90, expand=True), lambda x, y: (y, H - 1 - x), factor, False),
              (base.rotate(90, expand=True), lambda x, y: (W - 1 - y, x), factor, False)]
    if max(W, H) < 1000:      # 小图再加一遍更大放大，字太小3倍仍糊
        passes.append((enhanced, lambda x, y: (x, y), 5, True))
    if max(W, H) >= 2000:
        # 整页大图小字整图 OCR 漏读（medium1 只读出2个），2x2 分块
        # 重叠200px 放大2倍再读，坐标映射回原图后统一去重
        for iy in range(2):
            for ix in range(2):
                x0, y0 = ix * W // 2, iy * H // 2
                tile = base.crop((x0, y0, min(W, x0 + W // 2 + 200),
                                  min(H, y0 + H // 2 + 200)))
                passes.append((tile, (lambda ox, oy: lambda x, y: (x + ox, y + oy))(x0, y0), 2, True))
    # 斜引出标注遍：Ø90/Ø306 沿引出线斜排，0/90°遍漏读。2x2分块
    # ±25°旋转放大重读（整图旋转读不出，分块3倍才读出，实测），
    # 只采信 diameter/radius（斜排多为引出特征标注），防斜读垃圾
    # 数字污染配线。坐标逆变换：旋转图点->分块->原图。
    import math as _math
    for ang in (25, -25):
        th = _math.radians(ang)
        for iy in range(2):
            for ix in range(2):
                x0, y0 = ix * W // 2, iy * H // 2
                tile = base.crop((x0, y0, min(W, x0 + W // 2 + 150),
                                  min(H, y0 + H // 2 + 150)))
                rot = tile.rotate(ang, expand=True, fillcolor=(255, 255, 255))
                tw, thh, rw, rh = tile.width, tile.height, rot.width, rot.height
                def _back(x, y, ox=x0, oy=y0, tw=tw, thh=thh, rw=rw, rh=rh,
                          th=th):
                    dx, dy = x - rw / 2, y - rh / 2
                    return (dx * _math.cos(th) - dy * _math.sin(th) + tw / 2 + ox,
                            dx * _math.sin(th) + dy * _math.cos(th) + thh / 2 + oy)
                tf = 3 if max(tw, thh) < 900 else 2 if max(tw, thh) < 1400 else 1
                passes.append((rot, _back, tf, False, True))
    out = []
    for _pass in passes:
        img, back, factor, conditional = _pass[:4]
        diag = len(_pass) > 4 and _pass[4]
        if conditional and sum(1 for o in out if o["value"] is not None) >= 10:
            continue
        try:
            big = img.resize((img.width * factor, img.height * factor),
                             Image.LANCZOS) if factor > 1 else img
            result, _ = ocr(np.asarray(big))
        except Exception:
            continue
        for item in (result or []):
            try:
                box, text, conf = item
                conf = float(conf)      # RapidOCR 不同版本 conf 可能是字符串
                if conf < 0.4:
                    continue
                parsed = parse_dimension_text(text)
                if not parsed:
                    if text.strip() in ("Ra", "Rz", "√", "▽", "⊥", "∥", "//"):
                        parsed = {"value": None, "kind": "label", "count": 1}
                    else:
                        continue
                if parsed["value"] is not None and not parsed["value"]:
                    continue
                if diag and (parsed["kind"] not in ("diameter", "radius")
                             or not parsed["value"] or parsed["value"] < 10
                             or conf < 0.65):
                    continue       # 斜向遍只补引出 Ø/R，不收斜读垃圾
                pts = np.asarray(box, float) / factor
                pts = np.array([back(x, y) for x, y in pts])
                entry = {"value": parsed["value"], "kind": parsed["kind"],
                         "count": parsed.get("count", 1), "text": text,
                         "box": [round(float(pts[:, 0].min())),
                                 round(float(pts[:, 1].min())),
                                 round(float(pts[:, 0].max())),
                                 round(float(pts[:, 1].max()))],
                         "center": [round(float(pts[:, 0].mean())),
                                    round(float(pts[:, 1].mean()))],
                         "conf": round(float(conf), 3),
                         "conf_low": conf < 0.6}
                if "pitch" in parsed:
                    entry["pitch"] = parsed["pitch"]
                # 多遍去重：中心接近或文字框重叠（旋转遍常把433读成残片3，
                # 框套在原框内）只留置信高者，同置信留文字长者
                def overlaps(o):
                    ix = max(0, min(o["box"][2], entry["box"][2])
                             - max(o["box"][0], entry["box"][0]))
                    iy = max(0, min(o["box"][3], entry["box"][3])
                             - max(o["box"][1], entry["box"][1]))
                    smaller = min((o["box"][2] - o["box"][0])
                                  * (o["box"][3] - o["box"][1]),
                                  (entry["box"][2] - entry["box"][0])
                                  * (entry["box"][3] - entry["box"][1]), 1)
                    return ix * iy > 0.3 * smaller
                dup = next((o for o in out
                            if (abs(o["center"][0] - entry["center"][0]) <= 12
                                and abs(o["center"][1] - entry["center"][1]) <= 12)
                            or overlaps(o)), None)
                if dup is None:
                    out.append(entry)
                elif ((entry["kind"] != "linear", entry["conf"],
                       len(entry["text"])) >
                      (dup["kind"] != "linear", dup["conf"],
                       len(dup["text"]))):
                    out[out.index(dup)] = entry
            except Exception:
                continue                           # 单条 OCR 结果异常不拖垮整图
    # 拆框上下文：Ra/形位符号与数值分框时，邻近裸数值改类不配线
    for lab in [o for o in out if o["kind"] == "label"]:
        for o in out:
            if o["kind"] == "linear" and o["value"] <= 25 and \
                    abs(o["center"][0] - lab["center"][0]) < 70 and \
                    abs(o["center"][1] - lab["center"][1]) < 40:
                o["kind"] = "roughness" if lab["text"].strip() in \
                    ("Ra", "Rz", "√", "▽") else "geometric"
    # 尺寸线条带重读：整页 OCR 对小字总长标注易读错（120->12、615->645），
    # 裁长尺寸线中心条带放大重读，取离线最近的数字校正/补入
    try:
        gray_arr = np.asarray(base.convert("L"), dtype=np.float64)
        cand_lines = sorted(detect_dim_lines(line_mask(gray_arr), min_len=100),
                            key=lambda ln: -ln["span_px"])
        picked = []
        for ln in cand_lines:
            if ln["y0"] > 0.78 * H and ln["x0"] > 0.45 * W:
                continue               # 标题栏格线不重读
            def _dup(q):
                if ln["orient"] != q["orient"]:
                    return False
                if ln["orient"] == "h":
                    ov = min(ln["x1"], q["x1"]) - max(ln["x0"], q["x0"])
                    return abs(ln["y0"] - q["y0"]) < 15 and \
                        ov > 0.5 * min(ln["span_px"], q["span_px"])
                ov = min(ln["y1"], q["y1"]) - max(ln["y0"], q["y0"])
                return abs(ln["x0"] - q["x0"]) < 15 and \
                    ov > 0.5 * min(ln["span_px"], q["span_px"])
            if any(_dup(q) for q in picked):
                continue
            picked.append(ln)
            if len(picked) >= 10:   # 只重读最长10条线
                break
        for ln in picked:
            if ln["orient"] == "h":
                box = (max(0, ln["x0"] - 10), max(0, ln["y0"] - 38),
                       min(W, ln["x1"] + 10), min(H, ln["y0"] + 38))
                crop = base.crop(box)
                crops = [(crop, box[0], box[1], False)]
            else:
                box = (max(0, ln["x0"] - 38), max(0, ln["y0"] - 10),
                       min(W, ln["x0"] + 38), min(H, ln["y1"] + 10))
                crop = base.crop(box)
                crops = [(crop.rotate(-90, expand=True), box[0], box[1], True),
                         (crop.rotate(90, expand=True), box[0], box[1], True)]
            cands = []
            for crop, ox, oy, rotated in crops:
                if cands and rotated:
                    break          # 竖条带一向已读到，不再反向重读
                factor = 3 if max(crop.size) < 1400 else 2
                big = crop.resize((crop.width * factor, crop.height * factor),
                                  Image.LANCZOS)
                result, _ = ocr(np.asarray(big))
                for item in (result or []):
                    try:
                        bx, text, conf = item
                        conf = float(conf)
                        if conf < 0.7:
                            continue
                        parsed = parse_dimension_text(text)
                        if not parsed or parsed["kind"] != "linear" \
                                or not parsed["value"] or parsed["value"] < 10:
                            continue
                        pts = np.asarray(bx, float) / factor
                        if rotated:
                            # 旋转裁剪坐标映射回原图（两种转法都试，取
                            # 中心落在线跨度内的那个）
                            if crop is crops[0][0]:      # rotate(-90)
                                cx = pts[:, 1].mean() + ox
                                cy = oy + (box[3] - box[1]) - pts[:, 0].mean()
                            else:                        # rotate(90)
                                cx = ox + (box[2] - box[0]) - pts[:, 1].mean()
                                cy = pts[:, 0].mean() + oy
                            if not (ln["y0"] - 30 <= cy <= ln["y1"] + 30):
                                continue
                            perp = abs(cx - ln["x0"])
                        else:
                            cx = pts[:, 0].mean() + ox
                            cy = pts[:, 1].mean() + oy
                            perp = abs(cy - ln["y0"])
                            if not (ln["x0"] - 30 <= cx <= ln["x1"] + 30):
                                continue
                        if perp > 40:
                            continue
                        cands.append((perp, -conf, parsed["value"], text,
                                      conf, [round(cx), round(cy)]))
                    except Exception:
                        continue
            # 同一条带可含多个真标注（80与66相邻竖线），逐个校正/补入，
            # 中心相近的只取离线最近的一个
            seen_centers = []
            for cand in sorted(cands):
                _, _, value, text, conf, center = cand
                if any(abs(center[0] - c[0]) <= 25 and
                       abs(center[1] - c[1]) <= 25 for c in seen_centers):
                    continue
                seen_centers.append(center)
                near = next((o for o in out if o["value"] is not None and
                             abs(o["center"][0] - center[0]) <= 12 and
                             abs(o["center"][1] - center[1]) <= 18), None)
                if near is not None:
                    # 只校正变体误读（尾零/小数点/一位数字混淆），不把邻近
                    # 的另一个真标注覆盖掉（轴承座36曾被条带115覆盖）
                    _old = near["value"]
                    _variant = _old and (abs(value / _old - 10) < 0.1 or
                                         abs(value / _old - 0.1) < 0.01 or
                                         (len(str(int(value))) == len(str(int(_old))) and
                                          sum(a != b for a, b in
                                              zip(str(int(value)), str(int(_old)))) <= 1))
                    if near["value"] != value and conf >= 0.75 and _variant:
                        near.update(value=value, kind="linear", text=text,
                                    conf=round(conf, 3), conf_low=conf < 0.6)
                else:
                    out.append({"value": value, "kind": "linear", "count": 1,
                                "text": text,
                                "box": [center[0] - 20, center[1] - 10,
                                        center[0] + 20, center[1] + 10],
                                "center": center, "conf": round(conf, 3),
                                "conf_low": conf < 0.6})
    except Exception:
        pass                       # 条带重读失败不拖垮整图 OCR
    return out, None


def _runs(line: np.ndarray, min_len: int):
    """一维布尔数组里长度>=min_len 的连续段 [(start,end)]"""
    out, start = [], None
    for i, v in enumerate(line):
        if v and start is None: start = i
        if not v and start is not None:
            if i - start >= min_len: out.append((start, i))
            start = None
    if start is not None and len(line) - start >= min_len:
        out.append((start, len(line)))
    return out


def detect_dim_lines(mask: np.ndarray, min_len: int = 80):
    """检水平/垂直尺寸线：长细直段且线两侧基本空白（轮廓边一侧是实体内部，排除）。
    返回 [{orient:'h'/'v', x0,y0,x1,y1, span_px}]，相邻行/列同跨度合并。"""
    def isolated_h(y, x0, x1):
        for yy in (y - 5, y + 5):
            if 0 <= yy < mask.shape[0] and mask[yy, x0:x1].mean() > 0.10:
                return False
        return True

    def isolated_v(x, y0, y1):
        for xx in (x - 5, x + 5):
            if 0 <= xx < mask.shape[1] and mask[y0:y1, xx].mean() > 0.10:
                return False
        return True

    lines = []
    seen = []
    for y in range(mask.shape[0]):
        for x0, x1 in _runs(mask[y], min_len):
            if not isolated_h(y, x0, x1):
                continue
            if any(abs(y - s[0]) <= 4 and abs(x0 - s[1]) <= 6 and abs(x1 - s[2]) <= 6
                   for s in seen):
                continue
            seen.append((y, x0, x1))
            lines.append({"orient": "h", "x0": x0, "y0": y, "x1": x1, "y1": y,
                          "span_px": x1 - x0})
    seen = []
    for x in range(mask.shape[1]):
        for y0, y1 in _runs(mask[:, x], min_len):
            if not isolated_v(x, y0, y1):
                continue
            if any(abs(x - s[0]) <= 4 and abs(y0 - s[1]) <= 6 and abs(y1 - s[2]) <= 6
                   for s in seen):
                continue
            seen.append((x, y0, y1))
            lines.append({"orient": "v", "x0": x, "y0": y0, "x1": x, "y1": y1,
                          "span_px": y1 - y0})
    return lines


def _cluster_segments(segs, axis_tol=3):
    """同行/同列（坐标差<=axis_tol）且区间重叠的线段合并（线宽多行去重）。
    segs: [(coord, start, end)] -> [(coord中位, min_start, max_end)]"""
    out = []
    for coord, s, e in sorted(segs):
        for i, (c, s0, e0) in enumerate(out):
            if abs(coord - c) <= axis_tol and s <= e0 + axis_tol and s0 <= e + axis_tol:
                out[i] = (c, min(s0, s), max(e0, e))
                break
        else:
            out.append((coord, s, e))
    return out


def _merge_gaps(segs, max_gap):
    """同坐标线段间小间隙合并：文字压线、箭头断线造成的缺口不算两条线"""
    out = []
    for coord, s, e in sorted(segs):
        if out and abs(coord - out[-1][0]) <= 3 and s - out[-1][2] <= max_gap:
            c, s0, e0 = out[-1]
            out[-1] = (c, s0, max(e0, e))
        else:
            out.append((coord, s, e))
    return out


def find_dimension_lines_near(raw: np.ndarray, numbers, filled=None):
    """按标注位置找最近的平行线段作尺寸线（放宽版检测）。

    旧 detect_dim_lines 要求线长>=80 且两侧空白，真实图纸上短尺寸、
    文字压线断开、尺寸线贴近轮廓都会漏检。这里以每个 linear 标注为
    锚，在其附近找水平/垂直长细段：
    - 最短 25px（短尺寸也可），同线间隙<=文字宽+30 合并（文字压线）
    - 不要求两侧空白；落在已填实轮廓内的段只加罚分不直接排除
      （内部尺寸线在轮廓内，轮廓边也可能被选中，靠距离竞争）
    - 跨度由穿过该线的延长线（垂直/水平交叉段）界定：链式标注
      共用一条线时，取文字投影所在的那一格，不是整条线
    返回 lines（格式同 detect_dim_lines，另带 for_center 标明锚定标注）。"""
    if not numbers:
        return []
    work = raw.copy()
    for num in numbers:                       # 剔文字笔画，防误当线段
        x0, y0, x1, y1 = num["box"]
        work[y0:y1 + 1, x0:x1 + 1] = False   # 不加边距：小尺寸线段会被多切掉
    # 最短段 8px：小尺寸线被文字压断后只剩两截约7px（真图14mm实测），
    # 靠 _merge_gaps 跨文字合并，15px 门槛会整条漏检
    h_segs = _cluster_segments(
        [(y, s, e) for y in range(work.shape[0]) for s, e in _runs(work[y], 8)])
    v_segs = _cluster_segments(
        [(x, s, e) for x in range(work.shape[1]) for s, e in _runs(work[:, x], 8)])

    # 交叉查询按坐标建索引：旧版每候选扫全部段，整页图段数上万时
    # 是分钟级瓶颈；只查跨度范围内的坐标
    from collections import defaultdict
    v_by_x, h_by_y = defaultdict(list), defaultdict(list)
    for x, s, e in v_segs:
        v_by_x[x].append((s, e))
    for y, s, e in h_segs:
        h_by_y[y].append((s, e))

    def crossings_h(y, x0, x1):
        """穿过水平线 y 的垂直段 x 位置（延长线），须伸出线外>=8px"""
        return [x for x in range(x0 - 2, x1 + 3)
                if any(s <= y - 8 and e >= y + 3 for s, e in v_by_x.get(x, ()))]

    def crossings_v(x, y0, y1):
        return [y for y in range(y0 - 2, y1 + 3)
                if any(s <= x - 8 and e >= x + 3 for s, e in h_by_y.get(y, ()))]

    def inside_frac(orient, coord, s, e):
        if filled is None:
            return 0.0
        seg = filled[coord, s:e] if orient == "h" else filled[s:e, coord]
        return float(seg.mean()) if seg.size else 0.0

    lines = []
    _merged_cache = {}   # tw 相同标注共用合并段，旧版每标注重合并全部段
    for num in numbers:
        if num["kind"] != "linear":
            continue
        cx, cy = num["center"]
        tw = max(num["box"][2] - num["box"][0], 20)
        th = max(num["box"][3] - num["box"][1], 12)
        max_perp = max(90, 3 * th)            # 文字到尺寸线的垂直距离上限
        cands = []
        for orient, segs in (("h", h_segs), ("v", v_segs)):
            key = (orient, tw)
            if key not in _merged_cache:
                _merged_cache[key] = _merge_gaps(segs, max_gap=tw + 30)
            merged = _merged_cache[key]
            for coord, s, e in merged:
                if e - s < 25:
                    continue
                perp = abs(coord - (cy if orient == "h" else cx))
                if perp > max_perp:
                    continue
                proj = cx if orient == "h" else cy
                along = 0 if s - 40 <= proj <= e + 40 else \
                    min(abs(proj - s), abs(proj - e))
                if along > 120:
                    continue
                # 延长线界定有效跨度（链式标注取文字所在格）
                crosses = set(crossings_h(coord, s, e) if orient == "h"
                              else crossings_v(coord, s, e))
                bounds = sorted({s, e} | crosses)
                eff_s, eff_e = s, e
                for b0, b1 in zip(bounds, bounds[1:]):
                    if b0 - 2 <= proj <= b1 + 2 and b1 - b0 >= 20:
                        eff_s, eff_e = b0, b1
                        break
                if eff_e - eff_s < 20:
                    continue
                # 跨度变体：文字所在格 + 整条线全跨度。整页图总长标注
                # 被多条延长线/中心线穿过时，所在格只是子段（complex1
                # 578 格跨389/全跨474），全跨度候选靠比例共识胜出。
                variants = [(eff_s, eff_e, 0)]
                if (s, e) != (eff_s, eff_e) and e - s >= 20:
                    variants.append((s, e, 6))
                # 跨格变体：中心线/相邻延长线误切格时真跨度不在候选里，
                # 补含文字投影的相邻界点对（罚分随跨格数），靠几何+比例选
                bi = [i for i, b in enumerate(bounds) if b <= proj + 2]
                bj = [j for j, b in enumerate(bounds) if b >= proj - 2]
                if bi and bj:
                    for i in range(max(0, bi[-1] - 2), bi[-1] + 1):
                        for j in range(bj[0], min(len(bounds), bj[0] + 3)):
                            if bounds[j] - bounds[i] >= 20:
                                variants.append((bounds[i], bounds[j],
                                                 4 * (j - i - 1)))
                for vs, ve, penalty in variants:
                    # 尺寸框证据：两端都有延长线穿过是真尺寸线的强特征，
                    # 轮廓边/隐藏线没有（文献 dimension frame 识别法）
                    frame_bonus = 12 * ((vs in crosses) + (ve in crosses))
                    score = perp + along + penalty \
                        + 60 * inside_frac(orient, coord, vs, ve) \
                        - min(ve - vs, 200) * 0.05 - frame_bonus
                    cands.append((score, orient, coord, vs, ve))
        # Top-K 候选（不再只留最近一条）：最近线未必是真尺寸线，
        # 留多条候选给 pair_dimensions 按比例共识全局分配定夺
        kept = []
        for score, orient, coord, s, e in sorted(cands):
            if any(o == orient and abs(s - s0) <= 4 and abs(e - e0) <= 4
                   for _, o, _, s0, e0 in kept):
                continue                      # 近重复跨度只留分低者
            kept.append((score, orient, coord, s, e))
            if len(kept) >= 10:
                break
        for score, orient, coord, s, e in kept:
            ln = {"orient": orient, "span_px": e - s,
                  "for_center": tuple(num["center"]), "score": round(score, 1)}
            if orient == "h":
                ln.update(x0=s, y0=coord, x1=e, y1=coord)
            else:
                ln.update(x0=coord, y0=s, x1=coord, y1=e)
            lines.append(ln)
    return lines


def pair_dimensions(numbers, lines, max_dist: int = 160):
    """数字-尺寸线全局分配：每个 linear 标注有多条 Top-K 候选线，
    按比例共识选组——以每个候选的 implied_scale 为种子，取偏差<=3.5%
    的候选组，组内一数一线（同线/重叠跨度互斥）按代价贪心分配，
    选配对数最多、总代价最低的组。最近线配错时，正确线靠与其他
    标注比例一致胜出；低置信标注代价加罚，须进共识组才采信。
    共识组只有1个时退回全贪心（单/双标注警告逻辑在 measure 处理）。
    返回 [{value_mm,kind,orient,span_px,line,text_center,implied_scale}]"""
    def dist(c, ln):
        cx = min(max(c[0], ln["x0"]), ln["x1"])
        cy = min(max(c[1], ln["y0"]), ln["y1"])
        return ((c[0] - cx) ** 2 + (c[1] - cy) ** 2) ** 0.5

    cand = []          # (cost, ni, li, implied_scale)
    for ni, num in enumerate(numbers):
        if num["kind"] != "linear":
            continue                       # Ø/R 是特征尺寸，不配跨度线
        for li, ln in enumerate(lines):
            if "for_center" in ln:         # 锚定候选只配它自己的标注
                if tuple(num["center"]) != ln["for_center"]:
                    continue
                cost = ln.get("score", 0)
            else:
                cost = dist(num["center"], ln)
                if cost > max_dist:
                    continue
            cost += (1 - num["conf"]) * 50
            if num.get("conf_low"):
                cost += 25                 # 低置信须靠共识胜出，不占便宜
            cand.append((cost, ni, li, num["value"] / ln["span_px"]))

    def line_conflict(a, b):
        la, lb = lines[a], lines[b]
        if a == b:
            return True
        if la["orient"] != lb["orient"]:
            return False
        if la["orient"] == "h":
            if abs(la["y0"] - lb["y0"]) > 4:
                return False
            ov = min(la["x1"], lb["x1"]) - max(la["x0"], lb["x0"])
            span = min(la["span_px"], lb["span_px"])
        else:
            if abs(la["x0"] - lb["x0"]) > 4:
                return False
            ov = min(la["y1"], lb["y1"]) - max(la["y0"], lb["y0"])
            span = min(la["span_px"], lb["span_px"])
        return ov > 0.8 * span             # 同一条物理线/近同跨度互斥

    def assign(pool):
        used_n, used_l, chosen = set(), [], []
        for cost, ni, li, scale in sorted(pool):
            if ni in used_n or any(line_conflict(li, u) for u in used_l):
                continue
            used_n.add(ni); used_l.append(li)
            chosen.append((cost, ni, li, scale))
        return chosen

    # 几何优先、比例软惩罚：先按几何代价分配得初步比例共识，再以
    # 代价+100*|log(比例/共识)| 重分配。图纸不按比例绘制时（如俯视
    # 水平比例偏离全局15%）真线几何分胜出，不被共识剔除；几何接近
    # 时比例一致者胜出。旧版共识组配对数优先会把578配到615的线上。
    import math
    def _scale_prior(scale):
        # mm/px 常见0.02-5；>5多半配到碎片线或小数点丢失
        return 60 * max(0.0, math.log(scale / 5)) + \
            60 * max(0.0, math.log(0.02 / scale))
    geo = assign([(cost + _scale_prior(scale), ni, li, scale)
                  for cost, ni, li, scale in cand])
    if geo:
        scales = [c[3] for c in geo]
        # 共识 = 最大一致簇中位（错配比例离群不拖偏）
        best_grp = max(([x for x in scales if abs(x - sd) / sd <= 0.10]
                        for sd in scales), key=len)
        consensus = float(np.median(best_grp))
        adjusted = [(cost + 100 * abs(math.log(scale / consensus))
                     + _scale_prior(scale), ni, li, scale)
                    for cost, ni, li, scale in cand]
        best = assign(adjusted)
        # 还原原始几何代价供输出/比较
        orig = {(ni, li): cost for cost, ni, li, scale in cand}
        best = [(orig[(ni, li)], ni, li, scale) for _, ni, li, scale in best]
    else:
        best = []
    out = []
    for cost, ni, li, scale in best:
        num, ln = numbers[ni], lines[li]
        out.append({"value_mm": num["value"], "kind": "linear",
                    "orient": ln["orient"], "span_px": ln["span_px"],
                    "line": {k: ln[k] for k in ("x0", "y0", "x1", "y1")},
                    "text_center": num["center"], "conf": num["conf"],
                    "conf_low": bool(num.get("conf_low")),
                    "implied_scale": scale,
                    "source": "annotated"})
    return out


def annotation_exclude_mask(shape, numbers, lines):
    """尺寸线+标注文字区域掩膜，从轮廓里剔除防污染分割"""
    ex = np.zeros(shape, bool)
    for ln in lines:
        ex[max(0, ln["y0"] - 3):ln["y1"] + 4, max(0, ln["x0"] - 3):ln["x1"] + 4] = True
    for num in numbers:
        x0, y0, x1, y1 = num["box"]
        ex[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4] = True
    return ex


def line_mask(gray: np.ndarray) -> np.ndarray:
    """尺寸线/延长线掩膜：真图尺寸线是浅灰细线（灰度约185），比轮廓黑线
    浅得多，Otsu 阈值会把它们整条切掉——这是真图配线失败的根因。
    阈值取 Otsu 与背景之间的 45%，只用于找线，不用于轮廓分割。"""
    th_otsu = otsu(gray)
    bg = float(np.percentile(gray, 95))
    mask = gray < th_otsu + 0.45 * max(bg - th_otsu, 0)
    return _strip_frame(mask)  # 图框不是尺寸线，剔除防抢配


def trim_sparse_edges(mask: np.ndarray, box: tuple) -> tuple:
    """裁掉包围盒边缘的尺寸框/中心线稀疏带：边缘起连续>=7列/行占用率
    <8%（其间允许<=3宽的尺寸线尖峰列）才裁，轮廓尖端几列稀疏不裁。
    防尺寸线、延长线、中心线伸出轮廓撑大视图框、坐标全错。"""
    x0, y0, x1, y1 = box

    def trim_run(occ):
        """occ: 从边缘向内的占用率数组，返回应裁长度（0=不裁）。
        尺寸框/中心线带占用率低且恒定、之后跳变到轮廓本体；
        锥形尖端占用率渐增无跳变，不能裁（合成图机头实测）。"""
        run, spike = 0, 0
        for v in occ:
            if v < 0.03:
                run += 1 + spike
                spike = 0
            elif spike < 3 and run >= 3:
                spike += 1
            else:
                return run + spike if run >= 7 and v >= 0.08 else 0
            if run > 80:
                break
        return 0

    h, w = y1 - y0, x1 - x0
    if h > 10 and w > 10:
        col_occ = mask[y0:y1, x0:x1].mean(0)
        row_occ = mask[y0:y1, x0:x1].mean(1)
        x0 += trim_run(col_occ)
        x1 -= trim_run(col_occ[::-1])
        y0 += trim_run(row_occ)
        y1 -= trim_run(row_occ[::-1])
    return (x0, y0, x1, y1)


def annotation_cut_mask(raw: np.ndarray, lines) -> np.ndarray:
    """标注线切断掩膜：尺寸线本体 + 两端延长线（穿过端点的垂直段）。
    填孔前切断，防延长线与轮廓边围出假填充、撑大视图框。"""
    cut = np.zeros(raw.shape, bool)
    for ln in lines:
        cut[ln["y0"]:ln["y1"] + 1, ln["x0"]:ln["x1"] + 1] = True
        if ln["orient"] == "h":            # 端点处垂直延长线
            for x in (ln["x0"], ln["x1"]):
                if 0 <= x < raw.shape[1]:
                    for s, e in _runs(raw[:, x], 8):
                        if s - 2 <= ln["y0"] <= e + 2:
                            cut[s:e, x] = True
        else:
            for y in (ln["y0"], ln["y1"]):
                if 0 <= y < raw.shape[0]:
                    for s, e in _runs(raw[y], 8):
                        if s - 2 <= ln["x0"] <= e + 2:
                            cut[y, s:e] = True
    return cut


def refine_box_contour(box, contour):
    """用非彩色轮廓像素收紧视图框：彩色尺寸线/延长线/引出线不算轮廓，
    框边缘的标注区被裁掉（complex1 俯视框592->474px、complex3 1043->650）。
    按行/列占用分段（间隔<=16px 的断口合并，防剖视断口切碎视图），
    取像素总量最大的段。无彩色层时不调用。"""
    x0, y0, x1, y1 = [int(v) for v in box]
    def segment(counts):
        segs, start, zeros, last = [], None, 0, None
        for i, v in enumerate(counts):
            if v > 0:
                if start is None: start = i
                zeros, last = 0, i
            elif start is not None:
                zeros += 1
                if zeros >= 17:
                    segs.append((start, last + 1)); start, zeros = None, 0
        if start is not None:
            segs.append((start, last + 1))
        if not segs:
            return None
        return max(segs, key=lambda sg: counts[sg[0]:sg[1]].sum())
    for _ in range(2):
        sub = contour[y0:y1, x0:x1]
        seg = segment(sub.sum(0))
        if seg: x0, x1 = x0 + seg[0], x0 + seg[1]
        sub = contour[y0:y1, x0:x1]
        seg = segment(sub.sum(1))
        if seg: y0, y1 = y0 + seg[0], y0 + seg[1]
    # 收紧过头（只剩碎片）则退回原框
    if x1 - x0 < 0.35 * (box[2] - box[0]) or y1 - y0 < 0.35 * (box[3] - box[1]):
        return tuple(box)
    return (x0, y0, x1, y1)


# ---------- 6. 主流程 ----------
def measure(path, length_mm=None, width_mm=None, height_mm=None, stations=12,
            manual=None, use_ocr=True):
    if not isinstance(stations, int) or stations < 1:
        raise ValueError(f"站位数须为正整数，收到 {stations!r}")
    for name, v in (("总长", length_mm), ("总宽", width_mm), ("总高", height_mm)):
        if v is not None and (not np.isfinite(v) or v <= 0):
            raise ValueError(f"{name}须为正数 mm，收到 {v!r}")
    try:
        gray, inverted = load_gray_info(path)
    except FileNotFoundError:
        raise ValueError(f"图片不存在：{path}")
    except Exception as e:
        raise ValueError(f"图片打不开（{path}）：{type(e).__name__}: {e}")
    warnings = []
    if inverted:
        warnings.append("检出黑底图纸，已自动反色量测")
    if max(gray.shape) < 800:
        warnings.append(f"图片偏小（{gray.shape[1]}x{gray.shape[0]}px），"
                        "量测精度受限，建议换长轴≥1000px 的高清图")

    sat = saturated_mask(path)          # CAD 彩色标注层（尺寸线/剖面线）
    contour = None
    if sat is not None:
        contour = _strip_frame((gray < otsu(gray)) & ~sat)
    # 标注 OCR：读数字+位置，检尺寸线，配对。有标注按标注，没有才像素估测。
    # 两遍法：先只剔文字分割视图，再剔视图轮廓外的尺寸线重分割，
    # 避免把轮廓长直边误当尺寸线切断（线框图轮廓边两侧也空白）。
    numbers, dims, cut = [], [], None
    if use_ocr:
        numbers, ocr_warn = ocr_numbers(path)
        if ocr_warn:
            warnings.append(ocr_warn)
    # 分割用掩膜不剔标注文字：文字框压在轮廓上时剔除会把视图切碎
    # （medium3 主视碎成两条、complex1 碎成15框）；文字小连通域
    # 本就会被 clean_mask 的面积/填充比过滤掉。
    mask = clean_mask(gray)
    # 整页图纸标题栏：剔除其框（不算视图），栏内数字（日期/比例/图号）
    # 不参与配线。手动框选时不自动剔。
    title_boxes = []
    if not manual:
        probe0, title_boxes = filter_title_blocks(split_by_projection(mask), gray.shape)
        if title_boxes and numbers:
            kept_nums = [n for n in numbers if not any(
                b[0] <= n["center"][0] <= b[2] and b[1] <= n["center"][1] <= b[3]
                for b in title_boxes)]
            if len(kept_nums) < len(numbers):
                warnings.append(f"已剔除标题栏内 {len(numbers)-len(kept_nums)} 个数字，"
                                "不参与尺寸配线")
                numbers = kept_nums
        if title_boxes:
            warnings.append("已剔除右下标题栏框，不当作视图")
        # 右上参数表（齿轮参数表）：格线密集的框，表内数字（齿数/
        # 中心距等）配到格线会污染比例共识（齿轮 scale 误定0.88），
        # 与标题栏同法剔除。判据：右上区+横格线>=8+竖格线>=3+表内数字>=5，
        # 普通视图横贯线远少于此
        raw0 = line_mask(gray)
        H0, W0 = gray.shape
        table_boxes = []
        for b in probe0:
            x0, y0, x1, y1 = [int(v) for v in b]
            if x0 < 0.55 * W0 or y1 > 0.65 * H0 or x1 - x0 < 200 or y1 - y0 < 80:
                continue
            sub = raw0[y0:y1, x0:x1]
            n_in = sum(1 for n in numbers
                       if x0 <= n["center"][0] <= x1
                       and y0 <= n["center"][1] <= y1)
            if (sub.mean(1) > 0.75).sum() >= 8 and \
                    (sub.mean(0) > 0.75).sum() >= 3 and n_in >= 5:
                table_boxes.append((x0, y0, x1, y1))
        if table_boxes:
            title_boxes = title_boxes + table_boxes
            before = len(numbers)
            numbers = [n for n in numbers if not any(
                b[0] <= n["center"][0] <= b[2] and b[1] <= n["center"][1] <= b[3]
                for b in table_boxes)]
            warnings.append(f"已剔除右上参数表框{len(table_boxes)}个及表内"
                            f" {before-len(numbers)} 个数字，不参与尺寸配线")
    # 技术要求文字块：其区域内数字（标准号/年份/硬度）不参与配线
    for lab in [n for n in numbers if "技术要求" in n["text"]]:
        lx, ly = lab["center"]
        before = len(numbers)
        numbers = [n for n in numbers if n is lab or n["kind"] in
                   ("label", "section", "scale") or not
                   (lx - 30 <= n["center"][0] <= lx + 520 and
                    ly - 30 <= n["center"][1] <= ly + 420)]
        if len(numbers) < before:
            warnings.append(f"已剔除技术要求区内 {before-len(numbers)} 个数字，"
                            "不参与尺寸配线")
    # 图框外页码（左下/右下角裸数字，如曲柄109/压盘84）不参与配线，
    # 否则页码配上长线冒充最大标注
    _H0, _W0 = gray.shape
    numbers = [n for n in numbers if not (
        n["kind"] == "linear" and n["center"][1] > 0.92 * _H0 and
        (n["center"][0] > 0.88 * _W0 or n["center"][0] < 0.12 * _W0))]
    section_labels = [n for n in numbers if n["kind"] == "section"]
    if len(section_labels) >= 2:
        warnings.append("检出多个剖视/向视标记（"
                        + "、".join(sorted({n["text"] for n in section_labels}))
                        + "），各视图可能不同比例，站位以标注为准、像素仅参考")
    # 竖版长轴（视图高>宽）：整图转置到横版坐标系再走同一套量测，
    # OCR 数字坐标同步交换 x/y；输出 x 仍沿机身长轴（原图竖直方向）
    probe = list(manual.values()) if manual else probe0
    if is_vertical_layout(probe):
        warnings.append("检出竖版长轴（长轴垂直），已转置坐标系量测，x 沿原图竖直长轴")
        gray = gray.T.copy()
        for num in numbers:
            x0, y0, x1, y1 = num["box"]
            num["box"] = [y0, x0, y1, x1]
            num["center"] = [num["center"][1], num["center"][0]]
        if manual:
            manual = {k: (b[1], b[0], b[3], b[2]) for k, b in manual.items()}
        title_boxes = [(b[1], b[0], b[3], b[2]) for b in title_boxes]
        if contour is not None:
            contour = contour.T.copy()
        mask = clean_mask(gray)
    def split_boxes(m):
        # 分割+剔标题栏+稀疏边裁剪
        cand, _ = filter_title_blocks(split_by_projection(m), gray.shape)
        cand = [b for b in cand if not any(
            min(b[2], t[2]) - max(b[0], t[0]) > 0.5 * (b[2] - b[0])
            and min(b[3], t[3]) - max(b[1], t[1]) > 0.5 * (b[3] - b[1])
            for t in title_boxes)]
        # 低填充条带（尺寸线/中心线带，填充<8%）不是视图，剔除防当 side
        cand = [b for b in cand
                if m[b[1]:b[3], b[0]:b[2]].mean() >= 0.08]
        cand = [trim_sparse_edges(m, b) for b in cand]
        if contour is not None:
            cand = [refine_box_contour(b, contour) for b in cand]
        return cand

    mask1 = mask
    boxes1 = [] if manual else split_boxes(mask1)
    mask2 = None
    if use_ocr and numbers:
        raw = line_mask(gray)   # 浅灰尺寸线：Otsu 会切掉，须放宽阈值找线
        filled = ndimage.binary_dilation(mask, iterations=3)
        # 主路：按标注位置找最近平行线段（短尺寸/文字压线/贴轮廓都能检）；
        # 旧全局检测作兜底。剔轮廓时只剔多数在轮廓外的线，防切断轮廓边。
        near_lines = find_dimension_lines_near(raw, numbers, filled)
        global_lines = []
        for ln in detect_dim_lines(raw):
            seg = filled[ln["y0"]:ln["y1"] + 1, ln["x0"]:ln["x1"] + 1]
            if seg.mean() < 0.5:        # 多数在轮廓外才是尺寸线，轮廓边在轮廓上
                global_lines.append(ln)
        dims = pair_dimensions(numbers, near_lines + global_lines)
        # OCR 数字变体救援：未配标注的尾零/小数点/1-4 误读变体，
        # 若变体值÷候选线跨度与已配比例共识吻合（<8%）则采信并报警
        # （120读成12、213.2读成2132、615读成645 三例真图）
        if len(dims) >= 3:
            _scales = [d["implied_scale"] for d in dims]
            _grp = max(([x for x in _scales if abs(x - sd) / sd <= 0.10]
                        for sd in _scales), key=len)
            _cons = float(np.median(_grp))
            # 已配但比例离群的标注（如12配到120的线上）也算待救援
            _paired = {tuple(d["text_center"]) for d in dims
                       if abs(d["implied_scale"] - _cons) / _cons <= 0.20}
            for num in numbers:
                if num["kind"] != "linear" or tuple(num["center"]) in _paired:
                    continue
                if num["value"] in (1.6, 3.2, 6.3, 12.5):
                    continue       # Ra 标准值裸读，不放大冒充尺寸
                v, txt = num["value"], num["text"]
                variants = set()
                if v >= 100: variants.add(round(v / 10, 3))
                if v < 50: variants.add(v * 10)
                for a, b in (("4", "1"), ("1", "4"), ("6", "5"), ("5", "6")):
                    if a in txt:
                        try: variants.add(float(txt.replace(a, b, 1)))
                        except ValueError: pass
                best = None
                for ln in near_lines:
                    if ln.get("for_center") != tuple(num["center"]):
                        continue
                    if any(ln["orient"] == d["orient"] and
                           abs(ln["x0"] - d["line"]["x0"]) <= 4 and
                           abs(ln["y0"] - d["line"]["y0"]) <= 4 and
                           abs(ln["x1"] - d["line"]["x1"]) <= 4 and
                           abs(ln["y1"] - d["line"]["y1"]) <= 4 for d in dims):
                        continue
                    for var in variants:
                        dev = abs(var / ln["span_px"] - _cons) / _cons
                        cand = (dev, ln.get("score", 0), var, ln)
                        if dev < 0.03 and (best is None or cand[:2] < best[:2]):
                            best = cand
                if best:
                    _, _, var, ln = best
                    dims[:] = [d for d in dims
                               if tuple(d["text_center"]) != tuple(num["center"])]
                    dims.append({"value_mm": var, "kind": "linear",
                                 "orient": ln["orient"], "span_px": ln["span_px"],
                                 "line": {k: ln[k] for k in ("x0", "y0", "x1", "y1")},
                                 "text_center": num["center"],
                                 "conf": num["conf"],
                                 "conf_low": bool(num.get("conf_low")),
                                 "implied_scale": var / ln["span_px"],
                                 "source": "annotated"})
                    warnings.append(f"OCR 标注 {txt} 按尺寸线跨度救援为 {var:g}，"
                                    "建议核对原图")
        # 填孔前切断已配对的标注线+延长线（带面积保护，见 clean_mask）
        paired_lines = [{"orient": d["orient"], **d["line"]} for d in dims]
        cut = annotation_cut_mask(raw, paired_lines) if paired_lines else None
        # 只擦已配对线+全局线：擦全部 Top-K 候选等于拿几百条线切轮廓
        exclude_lines = list(global_lines)
        for ln in paired_lines:
            seg = filled[ln["y0"]:ln["y1"] + 1, ln["x0"]:ln["x1"] + 1]
            if seg.mean() < 0.5:
                exclude_lines.append(ln)
        # 只剔多数在轮廓外的尺寸线；误配到轮廓边的线剔除会切断轮廓、
        # 整个视图填不上（合成图实测）。延长线靠稀疏边裁剪处理。
        mask2 = clean_mask(gray, exclude=annotation_exclude_mask(
            gray.shape, numbers, exclude_lines), cut=cut)
        mask = mask2
    if manual:
        boxes, layout = manual, "手动框选"
    else:
        # 框集二选一：剔尺寸线后的框更贴轮廓，但剔除可能把轮廓切碎
        # （simple1 side 只剩24px宽碎片、总长11）。长轴塌掉>15% 就
        # 退回原始分割框，宁可框含标注区也不能拿碎片当视图。
        def max_long(bl):
            return max((max(b[2]-b[0], b[3]-b[1]) for b in bl), default=0)
        chosen = boxes1
        if mask2 is not None:
            boxes2 = split_boxes(mask2)
            _l1 = classify_layout(boxes1)[1] if len(boxes1) >= 2 else "启发式"
            _l2 = classify_layout(boxes2)[1] if len(boxes2) >= 2 else "启发式"
            if len(boxes2) >= 2 and max_long(boxes2) >= 0.92 * max_long(boxes1) \
                    and not (_l1 != "启发式" and _l2 == "启发式"):
                chosen = boxes2
            elif len(boxes1) >= 2:
                warnings.append("剔除尺寸线后视图碎裂，已退回原始分割框量测")
        if len(chosen) < 2:
            raise ValueError("只检出一个视图，请手动框选 --side/--top")
        boxes, layout = classify_layout(chosen)
        # 主俯长轴联合修正：长对正——主/俯 x 范围应一致。一边被标注区/
        # 延长线撑大时（部门实测总长169 vs 真值160），取两框 x 交集
        # 同步修正两边；仅当两框 x 高度重叠（确属上下对齐布局）才动。
        sb, tb = boxes["side"], boxes["top"]
        ix0, ix1 = max(sb[0], tb[0]), min(sb[2], tb[2])
        sw, tw = sb[2] - sb[0], tb[2] - tb[0]
        if layout in ("主俯左", "主俯") and ix1 - ix0 >= 0.8 * max(sw, tw) and \
                min(abs(sb[0] - tb[0]), abs(sb[2] - tb[2])) <= 0.10 * max(sw, tw) and \
                abs(sw - tw) / max(sw, tw) > 0.02:
            boxes["side"] = (ix0, sb[1], ix1, sb[3])
            boxes["top"] = (ix0, tb[1], ix1, tb[3])
            warnings.append("主/俯长轴不一致，已按长对正取交集联合修正"
                            f"（{sw}/{tw}px -> {ix1-ix0}px）")
    if dims and not manual:
        # 第二遍：视图框外全部剔除再填轮廓，尺寸框围成的假填充
        # （延长线+中心线+轮廓边围出的空区）不再污染站位量测
        inside = np.zeros(gray.shape, bool)
        for b in boxes.values():
            inside[max(0, b[1] - 2):b[3] + 2, max(0, b[0] - 2):b[2] + 2] = True
        mask = clean_mask(gray, exclude=~inside
                          | annotation_exclude_mask(gray.shape, numbers, []),
                          cut=cut)
    views = {}
    for k, b in boxes.items():
        crop = mask[b[1]:b[3], b[0]:b[2]]
        crop1 = mask1[b[1]:b[3], b[0]:b[2]]
        if crop.mean() < 0.5 * crop1.mean():  # 剔线后填漏，退回原始掩膜
            if True:
                crop = crop1
                warnings.append(f"{k} 视图剔线后轮廓填漏，已用原始掩膜量测该视图")
        views[k] = View(k, b, crop)
    side, top = views["side"], views["top"]
    long_px = max(max(v.w, v.h) for v in views.values())
    if long_px < 1000:
        warnings.append(f"视图长轴仅 {long_px}px（<1000px），线宽误差占比大，"
                        "站位尺寸仅供参考，建议换高清图")

    # 比例标定：优先标注（值÷跨度多标注取中位数、一致性校验），
    # 无标注才用已知总长÷像素长估测
    scale_source = "pixel_measured"
    scale = None
    if dims:
        implied = np.array([d["implied_scale"] for d in dims])
        if len(dims) == 2 and abs(implied[0] - implied[1]) / np.median(implied) > 0.03:
            warnings.append("仅2个标注且比例互相偏差>3%，无法判定谁对，"
                            "建议给 --length 交叉校验")
        # 共识簇（RANSAC 式）：取互相偏差<=3.5% 的最大一组标注定比例，
        # 不用中位数——错配占多数时中位数会把对的剔掉、留错的（真图实测）
        best_keep = []
        for d in dims:
            grp = [o for o in dims
                   if abs(o["implied_scale"] - d["implied_scale"])
                   / d["implied_scale"] <= 0.035]
            if len(grp) > len(best_keep):
                best_keep = grp
        if len(best_keep) < len(dims):
            # 标注值本身是真值（图纸可能不按比例绘制），离群标注保留在
            # dimensions 里并报警，只不参与全局比例；偏差>35% 的多半
            # 配错线/Ra 裸值，剔除防污染断点与逐视图比例
            _cons = float(np.median([d["implied_scale"] for d in best_keep]))
            _ra = {1.6, 3.2, 6.3, 12.5}
            kept = []
            for d in dims:
                dev = abs(d["implied_scale"] - _cons) / _cons
                if d["value_mm"] in _ra and dev > 0.10:
                    continue            # Ra 粗糙度裸值误配，不进 dimensions
                if dev > 0.35:
                    continue
                kept.append(d)
            warnings.append(f"{len(dims)-len(best_keep)} 个标注比例与共识组偏差>3.5%"
                            "（图纸不按比例或配错线），标注值保留、比例以共识组为准")
            dims = kept
        if any(d.get("conf_low") for d in dims):
            warnings.append("有低置信标注（conf<0.6）经配线+比例共识采信，"
                            "建议核对原图该数字")
        if dims:
            scale = float(np.median([d["implied_scale"] for d in best_keep]))
            scale_source = "annotated"
            if len(dims) == 1:
                # 单标注无交叉校验：与已知总长/宽/高对，都没给则明确标未验证
                d = dims[0]
                checks = []
                if length_mm:
                    checks.append(abs(long_px * scale - length_mm) / length_mm)
                if width_mm:
                    checks.append(abs(min(top.w, top.h) * scale - width_mm) / width_mm)
                if height_mm:
                    checks.append(abs(min(side.w, side.h) * scale - height_mm) / height_mm)
                if checks and min(checks) <= 0.03:
                    warnings.append("仅1个标注，已与已知尺寸交叉校验通过")
                elif checks:
                    warnings.append("仅1个标注且与已知尺寸偏差>3%，标注可能读错/配错线，"
                                    "比例不可靠，建议核对原图或给 --length 重测")
                    scale_source = "annotated_unverified"
                else:
                    warnings.append("仅1个标注，无其他标注/已知尺寸交叉校验，"
                                    "比例未经验证（读错一位数即全错），建议给 --length 核对")
                    scale_source = "annotated_unverified"
    if scale is None:
        if not length_mm:
            raise ValueError("图上无可用标注且未给 --length，无法标定比例")
        scale = length_mm / long_px
    # 总长取共识长轴：各视图长轴（宽/高大者）像素*比例，不取 side 宽
    # （竖长主视 side.w 只是宽度，simple1 曾报总长11）。最大标注与
    # 像素长轴接近时以标注为准（框含标注区时像素长轴偏大）。
    # 逐视图逐方向比例：图纸各视图/轴向可能不同比例（complex1 俯视
    # 水平1.30/竖直1.00），站位宽高用所属视图方向的标注比例，
    # 无该方向标注才退回全局比例。标注归属按线与视图框距离判定。
    def dim_owner(d):
        ln = d["line"]
        def gap(b):
            return max(b[0] - ln["x1"], ln["x0"] - b[2], 0) + \
                   max(b[1] - ln["y1"], ln["y0"] - b[3], 0)
        return min(views.values(), key=lambda v: gap(v.box)).name
    view_scales = {}
    for vname in ("side", "top", "front"):
        for orient in ("h", "v"):
            grp = [d["implied_scale"] for d in dims
                   if d["orient"] == orient and dim_owner(d) == vname
                   and abs(d["implied_scale"] - scale) / scale <= 0.40]
            if grp and (len(grp) >= 2 or
                        abs(grp[0] - scale) / scale <= 0.05):
                view_scales[(vname, orient)] = float(np.median(grp))
            else:
                view_scales[(vname, orient)] = scale
    def long_scale(v):
        return view_scales[(v.name, "h" if v.w >= v.h else "v")]
    # 各视图长轴中位：单视图框含标注区撑大时 max 会高估（complex2
    # A-A框692px含标注、本体576px），中位抗单框污染
    pixel_length = float(np.median(
        [max(v.w, v.h) * long_scale(v) for v in views.values()]))
    length_source = "pixel_measured"
    if not length_mm:
        annot_max = max((d["value_mm"] for d in dims), default=None)
        # 最大标注接近像素长轴（>=85%）才当总长：孔距/中心距类最大标注
        # 明显小于整件长轴（轴承座115/160、连杆270/351），不能冒充总长；
        # 接近时以标注为准（框含标注区/图纸不按比例时像素长轴偏大）
        # 总长标注须跨度接近所属视图全宽/全高（端点落在本体边缘），
        # 孔距/中心距跨度明显小于视图全宽，不冒充总长
        def _extent(d):
            v = views[dim_owner(d)]
            return v.w if d["orient"] == "h" else v.h
        # 跨度接近视图全宽，或跨度>=65%且有同向内层标注>=75%佐证
        # （总长+内层尺寸成对出现；孔距/中心距无此佐证）
        # 比例离群标注（配错线/救援错）不参与总长判定
        dims_ok = [d for d in dims
                   if abs(d["implied_scale"] - scale) / scale <= 0.15]
        if dims_ok:
            annot_max = max(d["value_mm"] for d in dims_ok)
        overall = [d["value_mm"] for d in dims_ok
                   if d["span_px"] >= 0.90 * _extent(d) or
                   (d["span_px"] >= 0.65 * _extent(d) and any(
                       o is not d and o["orient"] == d["orient"] and
                       o["value_mm"] >= 0.75 * d["value_mm"] for o in dims_ok))]
        annot_overall = max(overall, default=None)
        # 注：跨度>=85%视图宽不能单独认总长——连杆中心距270跨度
        # 占视图92%（框已裁贴轮廓），曾误认总长。overall 须有
        # 内层标注佐证或跨度>=90%且与像素接近，见下门槛。
        # 最大已配标注与像素长轴吻合（>=94%）时它就是总长，
        # 优先于次方向的强总长（阀体168/176=95%）；连杆中心距
        # 270/295=92%不触发，孔距115/160=72%不触发
        if annot_max and annot_max >= 0.94 * pixel_length:
            annot_overall = annot_max
        if annot_overall and annot_overall >= 0.70 * pixel_length and \
                not (annot_overall < 0.94 * pixel_length and
                     annot_overall == annot_max and
                     not any(o is not max(dims_ok, key=lambda d: d["value_mm"])
                             and o["value_mm"] >= 0.75 * annot_overall
                             for o in dims_ok)):
            # 上式排除：最大标注无内层佐证且明显小于像素长轴
            # （连杆中心距270 vs 像素295）不认总长，走像素估算
            annot_max = annot_overall
            length_mm = annot_max
            length_source = "annotated"
            if abs(pixel_length - annot_max) / annot_max > 0.03:
                warnings.append(f"总长取最大标注 {annot_max:g}mm"
                                f"（像素长轴估算 {pixel_length:.0f}mm）")
        else:
            # 视图长轴互相矛盾（偏差>15%）时像素长轴不可信：框含
            # 标注区撑大（图册手轮/压盘/传动箱像素偏大20-40%），
            # 改取最大已配标注/最大直径特征。长轴一致时像素可信，
            # 孔距115/中心距270不冒充（轴承座/连杆实测）。
            feat_diam = max((n["value"] for n in numbers
                             if n["kind"] == "diameter" and n["value"]),
                            default=None)
            candidate = max(annot_max or 0, feat_diam or 0) or None
            # 扇形/曲柄类总长标注推导：大半径 R（扇面）+ 中心距 D +
            # 远端凸台半径 d/2，像素长轴被角度标注弧/引出线撑大
            # （曲柄 R100+80+Ø34/2=197，像素214）。几何对齐校验：
            # R 文字与 D 尺寸线同轴、Ø 文字长轴坐标对齐 D 远端点，
            # 推导值须在像素长轴 85%~102% 内才采信，不凭空拼数。
            _derived = None
            for _rn in numbers:
                if _rn["kind"] != "radius" or not _rn["value"] or \
                        _rn["value"] < 0.4 * pixel_length:
                    continue
                for _d in dims_ok:
                    _ln = _d["line"]
                    if _d["orient"] == "h":
                        _axis_ok = abs(_rn["center"][1] - _ln["y0"]) <= 40
                        _ends = (_ln["x0"], _ln["x1"])
                        _rpos = _rn["center"][0]
                    else:
                        _axis_ok = abs(_rn["center"][0] - _ln["x0"]) <= 40
                        _ends = (_ln["y0"], _ln["y1"])
                        _rpos = _rn["center"][1]
                    if not _axis_ok:
                        continue
                    _far = max(_ends, key=lambda e: abs(e - _rpos))
                    for _dn in numbers:
                        if _dn["kind"] != "diameter" or not _dn["value"]:
                            continue
                        _dpos = _dn["center"][0] if _d["orient"] == "h" \
                            else _dn["center"][1]
                        if abs(_dpos - _far) > 40:
                            continue
                        _tot = _rn["value"] + _d["value_mm"] + _dn["value"] / 2
                        if 0.85 * pixel_length <= _tot <= 1.02 * pixel_length \
                                and _tot > (annot_max or 0):
                            _derived = (_tot, _rn["value"], _d["value_mm"],
                                        _dn["value"])
            if _derived:
                length_mm = _derived[0]
                length_source = "annotated"
                warnings.append(
                    f"总长按标注推导 R{_derived[1]:g}+中心距{_derived[2]:g}"
                    f"+Ø{_derived[3]:g}/2={_derived[0]:g}mm"
                    f"（像素长轴估算 {pixel_length:.0f}mm 含标注弧撑大）")
                candidate = None
            _sl = max(side.w, side.h); _tl = max(top.w, top.h)
            mismatch = abs(_sl - _tl) / max(_sl, _tl)
            if _derived:
                pass
            elif candidate and (mismatch > 0.15 or
                              (feat_diam and feat_diam > (annot_max or 0)
                               and pixel_length > 1.4 * feat_diam)) and \
                    pixel_length > 1.15 * candidate and \
                    candidate >= 0.60 * pixel_length:
                length_mm = candidate
                length_source = "annotated"
                warnings.append(f"视图长轴偏差{mismatch:.0%}像素估算"
                                f" {pixel_length:.0f}mm 不可信，总长取最大"
                                f"标注/直径 {candidate:g}mm，建议核对原图")
            else:
                length_mm = pixel_length
                if annot_max:
                    warnings.append(f"最大标注 {annot_max:g}mm 小于像素长轴估算 "
                                    f"{pixel_length:.0f}mm（多为孔距/中心距），"
                                    "总长按像素长轴估算")
    else:
        length_source = "annotated"
    side_long, top_long = max(side.w, side.h), max(top.w, top.h)
    if abs(side_long - top_long) / max(side_long, top_long) > 0.02:
        warnings.append("侧视/俯视长轴像素偏差>2%，视图可能不同比例或分割错误，建议手动框选")
    if scale_source.startswith("annotated") and length_mm and \
            abs(pixel_length - length_mm) / length_mm > 0.08:
        warnings.append(f"标注比例算长轴 {pixel_length:.0f} 与总长 {length_mm:g} 偏差>8%")
    if width_mm and abs(min(top.w, top.h) * scale - width_mm) / width_mm > 0.03:
        warnings.append(f"俯视宽量测 {min(top.w, top.h)*scale:.0f} 与已知 {width_mm} 偏差>3%")
    if height_mm and abs(min(side.w, side.h) * scale - height_mm) / height_mm > 0.03:
        warnings.append(f"侧视高量测 {min(side.w, side.h)*scale:.0f} 与已知 {height_mm} 偏差>3%")

    def profile_view(v):
        # 竖长视图（高>宽）转置后沿长轴取剖面，短轴为高/宽
        if v.h > v.w * 1.2:
            return View(v.name, (0, 0, v.h, v.w), v.mask.T.copy())
        return v
    side_p, top_p = profile_view(side), profile_view(top)
    s_top, s_bot = station_profile(side_p, stations)   # 侧视：高与 z 范围
    t_top, t_bot = station_profile(top_p, stations)    # 俯视：宽与中心偏移
    s_top, s_bot, t_top, t_bot = map(smooth, (s_top, s_bot, t_top, t_bot))

    iou_side = reprojection_iou(side_p, s_top, s_bot, stations)
    iou_top = reprojection_iou(top_p, t_top, t_bot, stations)
    if min(iou_side, iou_top) < 0.90:
        warnings.append(f"重投影 IoU 侧视{iou_side:.2f}/俯视{iou_top:.2f} <0.90，"
                        "轮廓复杂或分割有误，加大站位数或手动框选")

    # 标注端点换算坐标：水平标注→x 区间；垂直标注→侧视 z 区间 / 俯视 y 区间
    dim_rows = []
    for d in dims:
        ln = d["line"]
        row = {"value_mm": d["value_mm"], "orient": d["orient"],
               "span_px": d["span_px"], "conf": d["conf"],
               "line_px": [int(ln["x0"]), int(ln["y0"]),
                           int(ln["x1"]), int(ln["y1"])],
               "conf_low": bool(d.get("conf_low")), "source": "annotated"}
        if d["orient"] == "h":
            # 原点按标注所属视图（含左视 front）：线离哪个视图框近算哪个，
            # 左视水平标注是深度方向，不能拿主视左边缘当原点算成长度坐标
            def box_gap(b):
                dx = max(b[0] - ln["x1"], ln["x0"] - b[2], 0)
                dy = max(b[1] - ln["y0"], ln["y0"] - b[3], 0)
                return dx + dy
            owner = min(views.values(), key=lambda v: box_gap(v.box))
            row["view"] = owner.name
            if owner.name == "front":      # 左视水平=深度 y 区间
                cy = (owner.box[0] + owner.box[2]) / 2
                row["y_start_mm"] = round((ln["x0"] - cy) * d["implied_scale"])
                row["y_end_mm"] = round((ln["x1"] - cy) * d["implied_scale"])
            else:
                row["x_start_mm"] = round((ln["x0"] - owner.box[0]) * d["implied_scale"])
                row["x_end_mm"] = round((ln["x1"] - owner.box[0]) * d["implied_scale"])
        else:
            # 与哪个视图 y 范围重叠多算哪个：主/左视给 z（地面=视图底），俯视给 y
            ov = lambda b: max(0, min(ln["y1"], b[3]) - max(ln["y0"], b[1]))
            owner = max(views.values(), key=lambda v: ov(v.box)
                        - max(v.box[0] - ln["x0"], ln["x0"] - v.box[2], 0))
            if owner.name in ("side", "front"):
                row["view"] = owner.name
                row["z_bottom_mm"] = round((owner.box[3] - ln["y1"]) * d["implied_scale"])
                row["z_top_mm"] = round((owner.box[3] - ln["y0"]) * d["implied_scale"])
            else:
                row["view"] = "top"
                cy = (top.box[1] + top.box[3]) / 2
                row["y_start_mm"] = round((ln["y0"] - cy) * d["implied_scale"])
                row["y_end_mm"] = round((ln["y1"] - cy) * d["implied_scale"])
        dim_rows.append(row)

    # 标注断点 x（局部标注端点）与整体宽/高标注，供站位字段对号
    breakpoints = sorted({r[k] for r in dim_rows
                          if r["orient"] == "h" and "x_start_mm" in r
                          for k in ("x_start_mm", "x_end_mm")
                          if 0 < r[k] < length_mm})
    # 高/宽标注必须是垂直标注；水平标注的 view 只是所属视图，不能当高/宽
    height_dims = [r for r in dim_rows if r["orient"] == "v" and r.get("view") == "side"]
    width_dims = [r for r in dim_rows if r["orient"] == "v" and r.get("view") == "top"]

    rows = []
    for i in range(stations + 1):
        # 宽高用所属视图竖直方向比例；不对称加倍（框中心未必是零件
        # 中心线，加倍会凭空多出宽度，complex2 曾恒定82 vs 真值65）
        height = (s_bot[i] - s_top[i]) * view_scales[("side", "v")]
        width = (t_bot[i] - t_top[i]) * view_scales[("top", "v")]
        if not np.isfinite(width):
            width = 0
        x_mm = i * length_mm / stations
        row = {
            "x_mm": round(x_mm),
            "x_source": "annotated" if any(abs(x_mm - b) <= 0.02 * length_mm
                                           for b in breakpoints)
                        else "pixel_measured",
            "width_mm": round(width), "width_source": "pixel_measured",
            "height_mm": round(height) if np.isfinite(height) else 0,
            "height_source": "pixel_measured",
            "z_bottom_mm": round((side_p.h - s_bot[i]) * view_scales[("side", "v")])
                           if np.isfinite(s_bot[i]) else 0,
            "z_top_mm": round((side_p.h - s_top[i]) * view_scales[("side", "v")])
                        if np.isfinite(s_top[i]) else 0,
        }
        # 标注值与像素量测吻合（±3%）的站位，字段改用标注值并标 annotated
        for r in height_dims:
            if height and abs(r["value_mm"] - height) / height <= 0.03:
                row["height_mm"] = round(r["value_mm"])
                row["height_source"] = "annotated"
        for r in width_dims:
            if width and abs(r["value_mm"] - width) / width <= 0.03:
                row["width_mm"] = round(r["value_mm"])
                row["width_source"] = "annotated"
        rows.append(row)

    # 整体宽/高标注（跨度≈视图全高）对到最大站位：峰值窄时像素站位会量低，
    # 以标注为准修正该站位
    for r in height_dims:
        if r["span_px"] >= 0.95 * side_p.h and rows and \
                abs(r["value_mm"] - max(s["height_mm"] for s in rows)) \
                <= 0.25 * max(r["value_mm"], 1):
            row = max(rows, key=lambda s: s["height_mm"])
            row["height_mm"] = round(r["value_mm"])
            row["height_source"] = "annotated"
            row["z_top_mm"] = row["z_bottom_mm"] + row["height_mm"]
    for r in width_dims:
        if r["span_px"] >= 0.95 * top_p.h and rows and \
                abs(r["value_mm"] - max(s["width_mm"] for s in rows)) \
                <= 0.25 * max(r["value_mm"], 1):
            row = max(rows, key=lambda s: s["width_mm"])
            row["width_mm"] = round(r["value_mm"])
            row["width_source"] = "annotated"

    # 窄峰值漏采修正：底座/法兰等窄段落在站位之间时，12站位采样
    # 会漏掉峰值（complex2 底座宽119量成84，48站位才采到）。
    # 全列包络最大值若在当前峰值1.5倍内，赋给最近站位。
    for _vp, _key, _scale in ((top_p, "width_mm", view_scales[("top", "v")]),
                              (side_p, "height_mm", view_scales[("side", "v")])):
        _t, _b = column_extents(_vp.mask)
        _ext = _b - _t
        # 中值滤波（窗宽=站距一半）：真峰值（底座）持续多列，
        # 尺寸框单列全高包络被滤掉，防峰值虚高（手轮151/压盘346）
        _win = max(5, _vp.w // (2 * stations))
        if _win % 2 == 0:
            _win += 1
        _ext = ndimage.median_filter(np.nan_to_num(_ext), size=_win,
                                     mode="nearest")
        if np.isfinite(_ext).any() and _ext.max() > 0:
            _i = int(np.nanargmax(_ext))
            _val = float(_ext[_i] * _scale)
            _cur = max(s[_key] for s in rows)
            # 只修漏采明显的窄峰（>25%），小幅虚高不修正
            # （medium2 高80被尺寸框包络抬到93）
            if 1.25 * _cur < _val <= 1.5 * _cur:
                _si = int(round(_i / max(_vp.w - 1, 1) * stations))
                rows[_si][_key] = round(_val)
                if _key == "height_mm":
                    rows[_si]["z_top_mm"] = rows[_si]["z_bottom_mm"] + rows[_si][_key]
    paired_centers = {tuple(d["text_center"]) for d in dims}
    feature_dims = []
    for n in numbers:
        if tuple(n["center"]) in paired_centers or n["value"] is None or \
                n["kind"] in ("label", "section", "scale"):
            continue
        fd = {"value_mm": n["value"], "kind": n["kind"],
              "count": n.get("count", 1),
              "text": n["text"], "center_px": n["center"],
              "conf": n["conf"], "conf_low": bool(n.get("conf_low")),
              "source": "annotated"}
        if "pitch" in n:
            fd["pitch_mm"] = n["pitch"]
        feature_dims.append(fd)  # Ø/R/M/角度/未配上线的不丢
    if length_source == "pixel_measured" and \
            (min(iou_side, iou_top) < 0.90 or
             abs(side_long - top_long) / max(side_long, top_long) > 0.15):
        warnings.append("总长为像素估算且轮廓/长轴校验未过，总长不确定，"
                        "建模前按标注核对")
        length_source = "uncertain"
    return {"scale_mm_per_px": round(scale, 4), "scale_source": scale_source,
            "layout": layout,
            "length_mm": round(length_mm), "length_source": length_source,
            "iou": {"side": round(iou_side, 3), "top": round(iou_top, 3)},
            "views": {k: [int(v) for v in view.box]
                      for k, view in views.items()},
            "warnings": warnings,
            "dimensions": dim_rows,           # 配上尺寸线的标注，带坐标区间
            "feature_dimensions": feature_dims,  # Ø/R 等特征标注
            "breakpoints_x_mm": breakpoints,  # 标注给出的 x 断点（建模分段用）
            "stations": rows}


def _parse_box(s, name):
    try:
        vals = tuple(map(int, s.split(",")))
    except ValueError:
        raise ValueError(f"--{name} 须为 x0,y0,x1,y1 整数，收到 {s!r}")
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f"--{name} 框选无效（须 x1>x0 且 y1>y0）：{s!r}")
    return vals


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--length", type=float, help="已知总长；图上有标注时可省")
    ap.add_argument("--width", type=float); ap.add_argument("--height", type=float)
    ap.add_argument("--stations", type=int, default=12)
    ap.add_argument("--no-ocr", action="store_true", help="不读标注，纯像素量测")
    for name in ("side", "top", "front"):
        ap.add_argument(f"--{name}", help="手动框选 x0,y0,x1,y1")
    a = ap.parse_args()
    try:
        if bool(a.side) != bool(a.top):
            raise ValueError("--side 与 --top 须同时给（手动框选）")
        manual = None
        if a.side and a.top:
            manual = {"side": _parse_box(a.side, "side"),
                      "top": _parse_box(a.top, "top")}
            if a.front: manual["front"] = _parse_box(a.front, "front")
        print(json.dumps(measure(a.image, a.length, a.width, a.height,
                                 a.stations, manual, use_ocr=not a.no_ocr),
                         ensure_ascii=False, indent=1))
    except ValueError as e:
        print(f"错误：{e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:                     # 不甩 traceback 给使用者
        print(f"错误：量测失败（{type(e).__name__}: {e}），"
              "检查图片是否为清晰三视图，或用 --side/--top 手动框选", file=sys.stderr)
        sys.exit(2)
