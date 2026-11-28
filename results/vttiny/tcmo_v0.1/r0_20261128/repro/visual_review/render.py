"""Render paired evidence as review cards, a PDF, and a searchable case index."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

from collect import INDEX_SHA, center, iou, size, visible


WIDTH, HEIGHT = 1840, 1282
COLUMNS = (44, 636, 1228)
PANEL = (568, 426)
COLORS = dict(ink="#14283A", muted="#4B6172", background="#EFF4F6", white="#FFFFFF",
              rule="#D0DCE0", teal="#145F69", gt="#70F598", ir="#FFB35C", mapped="#40E5F5",
              prior="#FFE663", output="#B5B9FF", rgb="#E8A0FF", preview="#FF7ABE", other="#FF5F75",
              neighbor="#A8B8BD", backing="#12252E")
NAMES = {
    "IR_mapping_loss": "IR 原生命中 · 映射跌线",
    "IR_only": "合格轨迹 · 红外独有",
    "IR_native_but_no_feasible_posterior": "IR 原生命中 · 未形成可行边",
    "all_FN_IR_only": "全漏检 · 红外覆盖",
    "all_FN_RGB_only": "全漏检 · RGB 覆盖",
    "RGB_only": "合格轨迹 · RGB 独有",
    "all_FN_both": "全漏检 · 两模态覆盖",
    "both": "合格轨迹 · 两模态可行",
    "unknown_identity": "原轨迹身份待核",
}
ROLES = {"assigned": "离线获选", "eligible_edge": "通过门控", "indexed_box": "覆盖样本", "native_context": "邻域补查"}
CLASS_NAMES = ("船", "汽车", "骑行者", "行人", "公交车", "无人机", "飞机")
OUTPUT_PDF = "TCMO_R0_逐帧复核_18例.pdf"


class Fonts:
    def __init__(self, directory):
        self.regular = directory / "msyh.ttc"
        self.bold = directory / "msyhbd.ttc"
        self.cache = {}

    def get(self, size, bold=False):
        key = size, bold
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(str(self.bold if bold else self.regular), size, index=0)
        return self.cache[key]


def words(string):
    tokens = []
    for token in re.findall(r"[-+−A-Za-z0-9_#.]+|.", string):
        if tokens and token in "，。？！、）":
            tokens[-1] += token
        else:
            tokens.append(token)
    return tokens


def wrap(draw, value, width, font):
    lines, current = [], ""
    for token in words(value):
        if current and draw.textlength(current+token, font=font) > width:
            lines.append(current)
            current = ""
        current += token
    if current:
        lines.append(current)
    return lines


def textline(draw, pos, value, font, color=COLORS["ink"]):
    draw.text(pos, value, font=font, fill=color, anchor="lt")


def wrapped(draw, pos, value, width, font, step, color=COLORS["ink"]):
    x, y = pos
    lines = wrap(draw, value, width, font)
    for line in lines:
        textline(draw, (x, y), line, font, color)
        y += step
    return y


def num(x):
    return "—" if x is None else f"{x:.3f}"


def vector(x):
    if x is None:
        return "—"
    return ", ".join(format(v, "+.1f").replace("-", "−") for v in x)


def dashed_segment(draw, begin, end, color, width, pattern):
    d = math.dist(begin, end)
    if d == 0:
        return
    if pattern is None:
        draw.line([begin, end], fill=color, width=width)
        return
    position, index = 0., 0
    while position < d:
        stop = min(d, position + pattern[index % len(pattern)])
        if index % 2 == 0:
            line = [tuple(a + (b-a)*p/d for a, b in zip(begin, end)) for p in (position, stop)]
            draw.line(line, fill=color, width=width)
        position = stop
        index += 1


def rect_lines(draw, box, color, width, pattern):
    x, y, a, b = box
    p = ((x, y), (a, y), (a, b), (x, b), (x, y))
    for left, right in zip(p[:-1], p[1:], strict=True):
        dashed_segment(draw, left, right, color, width, pattern)


def label(draw, box, value, color, font, stack, limit):
    x1, y1, x2, y2 = box
    padding = 5
    wide = math.ceil(draw.textlength(value, font=font)) + padding*2
    high = font.size + 7
    for x, y in ((x1, y1-high-4), (x1, y2+5), (x2+5, y1), (x1-wide-5, y1),
                 (x1, y1-high-29), (x1, y2+28)):
        x = min(max(3, x), limit[0]-wide-3)
        y = min(max(3, y), limit[1]-high-3)
        local = (x, y, x+wide, y+high)
        if any(visible(local, other) for other in stack):
            continue
        stack.append(local)
        draw.rounded_rectangle(local, radius=3, fill=COLORS["backing"])
        textline(draw, (x+padding, y+2), value, font, color)
        return


def marks_for(case, frame, mode, purpose, preview):
    m = "V" if mode == "V" else "T"
    gt = frame["rgb_gt" if m == "V" else "ir_gt"]
    tid, gid = (case["prior"] or {}).get("track_id"), case["gt_id"]
    ir, rgb = (case["observations"][key] for key in ("T", "V"))
    competing = case["competitor"]
    items = []

    def box(box, style, descriptor=None, emphasis=False):
        if box is not None:
            items.append((box, style, descriptor, emphasis))

    for row in frame["near_gt"][m]:
        box(row["xyxy"], "neighbor")
    if purpose in ("m0", "context") and mode == "V":
        for row in frame["near_outputs"]:
            box(row["xyxy"], "output", f"ID{row['track_id']} {row['status']}" if purpose == "m0" else None)
        for row in frame["focus_outputs"]:
            box(row["xyxy"], "output", f"ID{row['track_id']}", True)
    if purpose == "native" and ir:
        hit = ir["metrics"]["ir_hits"]
        if hit and hit[0]["gt"] != gid:
            box(hit[0]["box"], "other", f"近 GT{hit[0]['gt']}", True)
        elif len(hit) > 1 and hit[1]["iou"] >= .25:
            box(hit[1]["box"], "other", f"邻 GT{hit[1]['gt']}", True)
        box(ir["native"], "ir", f"T#{ir['row_id']}", True)
    if purpose == "mapped":
        if ir:
            hit = ir["metrics"]["rgb_hits"]
            if hit and hit[0]["gt"] != gid:
                box(hit[0]["box"], "other", f"近 GT{hit[0]['gt']}", True)
            box(ir["mapped"], "mapped", f"T#{ir['row_id']} → RGB", True)
        if rgb:
            box(rgb["native"], "rgb", f"V#{rgb['row_id']}")
        if competing and competing["modality"] == "V":
            other = competing["hits"][0]["gt"] if competing["hits"] else None
            ref = next((r for r in frame["near_gt"]["V"] if r["id"] == other), None)
            if ref:
                box(ref["xyxy"], "other", f"邻 GT{other}", True)
            box(competing["mapped"], "other", f"V#{competing['row_id']} 竞争", True)
    if purpose == "m0":
        if case["prior"] and case["prior"]["box"]:
            box(case["prior"]["box"], "prior", f"ID{tid} 先验", True)
        if preview and preview["edge"]:
            box(preview["edge"]["posterior"], "preview", f"{preview['modality']} 后验", True)
    box(gt, "gt", f"GT{gid}" if gid is not None and purpose != "context" else None, True)
    return items


def panel(root, case, frame, mode, purpose, extent, fonts, preview=None):
    if frame is None:
        out = Image.new("RGB", extent, "#E3ECEE")
        draw = ImageDraw.Draw(out)
        value = "已到序列首帧"
        font = fonts.get(19)
        textline(draw, ((extent[0]-draw.textlength(value, font=font))/2, extent[1]/2-13), value, font, COLORS["muted"])
        return out
    img = Image.open(root / frame["images"][mode]["name"]).convert("RGB")
    view = case["view"]
    expected = view[2]-view[0], view[3]-view[1]
    if img.size != expected:
        raise ValueError(f"Crop size differs for {case['card']}")
    ratio = min(extent[0]/img.width, extent[1]/img.height)
    resized = round(img.width*ratio), round(img.height*ratio)
    x0, y0 = (extent[0]-resized[0])//2, (extent[1]-resized[1])//2
    out = Image.new("RGB", extent, COLORS["backing"])
    out.paste(img.resize(resized, Image.Resampling.NEAREST), (x0, y0))
    draw = ImageDraw.Draw(out)
    sx, sy = resized[0]/img.width, resized[1]/img.height
    main = purpose != "context"
    font = fonts.get(17 if main else 13, True)
    pattern = dict(gt=(9, 5), prior=(13, 5, 2, 5), preview=(3, 5), neighbor=(3, 4), rgb=(7, 4), other=(5,3))
    marked = []
    for box, style, descriptor, focused in marks_for(case, frame, mode, purpose, preview):
        if not visible(box, view):
            continue
        target = tuple(max(1, min(limit-2, base + (v - point)*ratio)) for v, point, ratio, base, limit in zip(
            box, (view[0], view[1], view[0], view[1]), (sx,sy,sx,sy), (x0,y0,x0,y0),
            (extent[0],extent[1],extent[0],extent[1]), strict=True))
        width = 3 if main and focused else 2 if main or focused else 1
        if focused:
            rect_lines(draw, target, "#18272A", width+2, pattern.get(style))
        rect_lines(draw, target, COLORS[style], width, pattern.get(style))
        if descriptor:
            marked.append((target, style, descriptor, focused))
    stack = []
    for target, style, descriptor, focused in sorted(marked, key=lambda x: not x[3]):
        if main or focused:
            label(draw, target, descriptor, COLORS[style], font, stack, extent)
    return out


def overview(root, frame, mode, view):
    out = Image.open(root/frame["images"][mode]["overview"]).convert("RGB").resize((206,165), Image.Resampling.LANCZOS)
    x1,y1,x2,y2=view
    draw = ImageDraw.Draw(out)
    box = (x1*206/640, y1*165/512, min(x2*206/640,205), min(y2*165/512,164))
    draw.rectangle(box, outline="#164B54", width=4)
    draw.rectangle(box, outline="#40E5F5", width=2)
    return out


def caption(draw, x, y, first, second, fonts):
    y = wrapped(draw, (x,y), first, PANEL[0], fonts.get(21, True), 25)
    end = wrapped(draw, (x,y+7), second, PANEL[0], fonts.get(17), 21, COLORS["muted"])
    if end > 716:
        raise ValueError(f"Current-panel caption spills into the evidence section: {first}")


def current_captions(case, frame, preview):
    t, v = (case["observations"][m] for m in ("T","V"))
    if t:
        source = f"橙框 T#{t['row_id']}  {CLASS_NAMES[t['class_id']]}  s={num(t['score'])}  q={num(t['q'])}"
        native = "绿色虚线为官方 IR 真值" if frame["ir_gt"] is not None else "标出候选附近的官方 IR 真值"
        one = source, f"{ROLES[t['role']]}  /  {native}"
    else:
        one = ("IR 缓存未找到焦点附近的候选", "绿色虚线为该帧的官方 IR 真值") if frame["ir_gt"] else (
            "该帧缺同 ID 的 IR 真值", "IR 原生候选身份待核")
    mapping = "青框为 T 原框在 RGB 坐标的名义投影" if t else "IR 映射栏空缺"
    other = f"紫色虚线 V#{v['row_id']}  s={num(v['score'])}  {ROLES[v['role']]}" if v else "绿色虚线为官方 RGB 真值"
    if case["prior"] and case["prior"]["box"]:
        m0 = f"黄线 ID{case['prior']['track_id']} 的 M0 预测先验"
    else:
        m0 = "该案例未定位到同 ID 的 M0 预测先验"
    pieces = ["浅紫框为 M0 实际输出"]
    if preview:
        edge = preview["edge"]
        if edge is not None:
            pieces.append(f"粉点线为 {preview['modality']} 私有预演")
    return one, (mapping,other), (m0,"  /  ".join(pieces))


def gate_iou(case, obs):
    prior = (case["prior"] or {}).get("box")
    if obs is None or prior is None:
        return None
    x, y = obs["center"]
    w, h = size(prior)
    return iou([x-w/2,y-h/2,x+w/2,y+h/2], prior)


def chosen_observation(case):
    for mode in "VT":
        data = case["observations"][mode]
        if data and data["role"] == "assigned":
            return data
    return None


def card(root, case, note, fonts):
    page = Image.new("RGB", (WIDTH, HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(page)
    draw.rectangle((0,0,WIDTH,9), fill=COLORS["teal"])
    current = next(row for row in case["frames"] if row["frame"] == case["frame"])
    f, seq, gid = case["frame"], case["sequence"], case["gt_id"]
    prior = case["prior"]
    ir, rgb = (case["observations"][m] for m in ("T","V"))
    chosen = chosen_observation(case)
    preview = ir if ir and ir["edge"] is not None else chosen
    textline(draw, (44,32), f"TCMO R0  ·  {case['card']} / 18  ·  {NAMES[case['category']]}", fonts.get(23,True), COLORS["teal"])
    status="模型辅助已核  /  人工待复核"
    draw.rounded_rectangle((1437,27,1796,72), radius=7, fill="#DCEBED")
    textline(draw, (1460,38), status, fonts.get(21,True), COLORS["teal"])
    unit = f"官方 GT{gid}" if gid is not None else f"轨迹 ID{prior['track_id']} · 实体身份待核"
    textline(draw, (44,78), f"{seq}   ·   第 {f} 帧   ·   {unit}", fonts.get(43,True))
    missed = f"GT{gid} 的 M0 CLEAR 为漏检" if gid is not None else "轨迹处于失联风险集合，历史同 ID 证据不足"
    fname = current["images"]["V"]["source_filename"]
    coords = case["view"]
    geom = f"同步文件 {fname}   /   共同像素窗口 ({coords[0]}, {coords[1]})–({coords[2]}, {coords[3]})"
    textline(draw, (44,138), f"{missed}   ·   {geom}", fonts.get(20), COLORS["muted"])
    headings = ("红外原图与原框", "RGB 原图与红外映射框", "RGB 原图与冻结 M0")
    captions = current_captions(case, current, preview)
    for idx, (x,m,purpose) in enumerate(zip(COLUMNS,"TVV",("native","mapped","m0"),strict=True)):
        textline(draw, (x,183), headings[idx], fonts.get(24,True))
        page.paste(panel(root, case, current, m, purpose, PANEL, fonts, preview=preview), (x,215))
        caption(draw, x, 651, *captions[idx], fonts)
    x1,y1,x2,y2 = 44,727,1796,946
    draw.rounded_rectangle((x1,y1,x2,y2), radius=11, fill=COLORS["white"], outline=COLORS["rule"], width=2)
    draw.line((1130,y1+20,1130,y2-20), fill=COLORS["rule"], width=2)
    textline(draw, (66,748), note["topic"], fonts.get(28, True), COLORS["teal"])
    at = wrapped(draw, (66,790), note["visual"], 1032, fonts.get(22), 28)
    at = wrapped(draw, (66,at+11), note["finding"], 1032, fonts.get(22), 28)
    if at > 942:
        raise ValueError(f"Review note exceeds its card space: {case['card']}")
    g = (ir or {}).get("metrics",{})
    posterior = (ir.get("edge") or {}).get("gt_posterior_iou") if ir else None
    values = [("IR 原框对 IR GT",g.get("native_target_iou")), ("映射框对 RGB GT",g.get("mapped_target_iou")),
              ("按同 ID GT 差值平移",g.get("sensor_shift_iou")), ("对正中心，保留宽高",g.get("centered_iou")),
              ("T 对 M0 预测门",gate_iou(case,ir)), ("T 私有后验对 RGB GT",posterior)]
    for idx, (word, value) in enumerate(values):
        x = 1152 + (idx % 2)*319
        y = 748 + (idx // 2)*60
        textline(draw, (x,y), word, fonts.get(17), COLORS["muted"])
        textline(draw, (x,y+23), num(value), fonts.get(26,True), COLORS["teal"] if value is not None and value >= .5 else COLORS["ink"])
    # Adjacent RGB and IR pixels use the same review window as the main panels.
    textline(draw, (44,971), "相邻帧 · 共同像素窗口", fonts.get(23,True))
    context = {row["frame"]:row for row in case["frames"]}
    ctx_width, ctx_height = 274, 196
    for idx, (offset, mode) in enumerate(((-1,"V"),(-1,"T"),(1,"V"),(1,"T"))):
        start = 44 + 286*idx
        row = context.get(f+offset)
        mode_text = "RGB" if mode == "V" else "IR"
        source = mode_text + "  " + (f"f{row['frame']}  {row['images'][mode]['source_filename']}" if row else "f−1")
        textline(draw, (start,1008), source, fonts.get(17,True), COLORS["muted"])
        page.paste(panel(root, case, row, mode, "context", (ctx_width,ctx_height), fonts), (start,1033))
        if row is not None:
            gt = row["rgb_gt" if mode == "V" else "ir_gt"]
            if gt and not visible(gt, case["view"]):
                textline(draw, (start,1234), "同 ID 真值在窗口外", fonts.get(15), COLORS["muted"])
    textline(draw, (1228,971), "当前帧 · 全图定位", fonts.get(23,True))
    for j, mode in enumerate("VT"):
        x = 1228+j*228
        textline(draw, (x,1008), "RGB" if mode == "V" else "IR", fonts.get(17,True), COLORS["muted"])
        page.paste(overview(root,current,mode,case["view"]), (x,1033))
    textline(draw, (1228,1210), "青色窗口对应上方裁剪，局部按原像素放大。", fonts.get(16), COLORS["muted"])
    foot = "目标 GT 为绿虚线，邻近真值为灰线，红框提示邻近重叠或竞争候选。名义映射使用单位矩阵。IoU 工作点 0.50。"
    textline(draw, (44,1260), foot, fonts.get(15), COLORS["muted"])
    return page


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write_analysis(output, cases, notes, files):
    rows = []
    for case in cases:
        card_id = case["card"]
        note = notes[card_id]
        t, v = (case["observations"][m] for m in ("T","V"))
        g = (t or {}).get("metrics",{})
        edge = (t or {}).get("edge") or {}
        current = next(f for f in case["frames"] if f["frame"] == case["frame"])
        observation = chosen_observation(case)
        output_names = [*current["focus_outputs"],*current["near_outputs"]]
        rows.append(dict(card=card_id, category=case["category"], sequence=case["sequence"], frame=case["frame"],
                         source_filename=current["images"]["V"]["source_filename"], gt=case["gt_id"],
                         prior_id=(case["prior"] or {}).get("track_id"), ir_row=(t or {}).get("row_id"),
                         ir_role=ROLES[(t or {})["role"]] if t else "", ir_score=(t or {}).get("score"), ir_q=(t or {}).get("q"),
                         rgb_row=(v or {}).get("row_id"), rgb_iou=(v or {}).get("rgb_target_iou"),
                         ir_native_iou=g.get("native_target_iou"), rgb_mapped_iou=g.get("mapped_target_iou"),
                         rgb_after_gt_shift_iou=g.get("sensor_shift_iou"), rgb_center_only_iou=g.get("centered_iou"),
                         rgb_shape_only_iou=g.get("equal_shape_iou"), gt_rgb_minus_ir_px=vector(g.get("gt_shift_rgb_minus_ir")),
                         ir_gate_iou=gate_iou(case,t), ir_posterior_iou=edge.get("gt_posterior_iou"),
                         mapped_best_gt=g["rgb_hits"][0]["gt"] if g.get("rgb_hits") else None,
                         mapped_best_iou=g["rgb_hits"][0]["iou"] if g.get("rgb_hits") else None,
                         ir_best_gt=g["ir_hits"][0]["gt"] if g.get("ir_hits") else None,
                         ir_best_iou=g["ir_hits"][0]["iou"] if g.get("ir_hits") else None,
                         m0_outputs_in_window=" | ".join(f"ID{x['track_id']}:{x['status']}:{x['gt']}" for x in output_names),
                         assignment=f"{observation['modality']}#{observation['row_id']}" if observation else None,
                         review_tag=note["tag"], image_evidence=note["visual"], finding=note["finding"],
                         model_auxiliary_review="已核对图像和几何", human_review="待人工复核",
                         png=files[card_id].relative_to(output).as_posix()))
    with (output/"case_review.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = [
        "# TCMO R0 · RGB／红外逐帧复核", "",
        "18 例来自冻结 R0 优先索引，覆盖 4 段。每张保留同一像素窗口，主图区分红外原框、名义映射框、官方 RGB／红外真值、M0 预测先验与正式输出。下方为相邻帧，首帧仅有后一帧。粉色点线为私有状态预演。所有错因均为模型辅助核对，人工复核待完成。", "",
        "## 优先证据", "",
        "- **位置偏移**。C01 的同 ID 跨模态差值为 (−7.0, −10.5) px，只按该差值平移红外原宽高，RGB IoU 从 0.000 到 0.606。C06、C11 同在 DJI_0028_3 的第 168 帧，两个独立目标都需要横向移约 54–59 px。C05、C06、C11、C12 的红外观测原生命中，但名义投影偏出 M0 检索范围。相邻帧差值变化很快，现有证据只能定位到跨模态位置残差。",
        "- **框形差异**。C02 的红外框约为 7.5×10.2 px，RGB 真值为 4×8 px。即使把两框中心完全对正，IoU 也只有 0.418。M0 的 ID1 当帧输出 IoU 为 0.491，前后帧均命中 GT2。",
        "- **通过门控的红外独有**。C03、C04 对应 DJI_0061_2 的第 52 和 79 帧。三次历史原框与 CLEAR 分别支持 ID18/GT20 和 ID9/GT15。T#37 与 T#23 在离线分配中获选，预演后验 IoU 分别为 0.558 和 0.765。",
        "- **邻近目标与身份不确定**。C15 的 V#8 通过几何门，原生框与邻 GT6 的 IoU 为 0.838，对目标 GT5 为 0.336。实际离线分配选择 V#20。C17、C18 的红外原框最贴近的真值 ID 与 RGB 映射框最贴近的 ID 不同，两例的原轨迹身份均待复核。", "",
        "## 18 例索引", "",
        "| 图卡 | 序列及帧 | R0 取样类 | 复核结论 |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        header.append(f"| [{row['card']}]({row['png']}) | {row['sequence']} f{row['frame']} | {NAMES[row['category']]} | {notes[row['card']]['topic']} |")
    header += ["", "## 判读口径", "",
               "名义映射为冻结单位矩阵。按同 ID 真值差值的平移、对正中心保留宽高均为离线诊断。M0 先验来自已对账的风险快照，缺少可核验先验时，卡上保留当前画窗的 M0 实际输出和相邻帧记录。全漏检覆盖类与具备轨迹门控条件的样本分开解释。小目标外观、亮点和尾迹只能辅助核实，框间 IoU 与历史 CLEAR 证据一起判断身份。", "",
               "[逐项复核表](case_review.csv) · [证据与来源](evidence.json) · [图册](TCMO_R0_逐帧复核_18例.pdf)"]
    (output/"REVIEW.md").write_text("\n".join(header)+"\n", encoding="utf-8")


def render(source, notes_path, output, fonts):
    import pymupdf

    evidence_path = source/"evidence.json"
    evidence = json.loads(evidence_path.read_bytes())
    notes = json.loads(notes_path.read_bytes())
    cases = evidence["cases"]
    if evidence["case_index_sha256"] != INDEX_SHA or len(cases) != 18 or {x["card"] for x in cases} != set(notes):
        raise ValueError("Expected all 18 verified R0 cases and model-auxiliary review notes")
    output.mkdir(parents=True, exist_ok=False)
    (output/"cards").mkdir()
    files = {}
    doc = pymupdf.open()
    bookmarks = []
    for number, case in enumerate(cases, 1):
        uid = case["card"]
        loc = output/"cards"/f"{uid}_{case['sequence']}_f{case['frame']:04d}.png"
        canvas = card(source, case, notes[uid], fonts)
        canvas.save(loc, optimize=True)
        p = doc.new_page(width=WIDTH/2, height=HEIGHT/2)
        p.insert_image(p.rect, filename=str(loc))
        bookmarks.append([1, f"{uid} {case['sequence']} 第 {case['frame']} 帧｜{notes[uid]['topic']}", number])
        files[uid] = loc
    doc.set_toc(bookmarks)
    doc.set_metadata(dict(title="TCMO R0 · RGB／红外逐帧复核 · 18 例", subject="冻结 M0、独立红外观测与官方真值"))
    doc.save(output/OUTPUT_PDF, deflate=True, garbage=4)
    doc.close()
    write_analysis(output, cases, notes, files)
    # Copy the typed case evidence and checksums while omitting source crop bundles.
    for case in cases:
        for frame in case["frames"]:
            frame["images"] = {m:{k:v for k,v in row.items() if k in ("source_filename","decoded_sha256")}
                               for m,row in frame["images"].items()}
    evidence["review_notes"] = notes
    evidence["review_status"] = dict(model_auxiliary="COMPLETE", human="PENDING")
    (output/"evidence.json").write_text(json.dumps(evidence,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    release = dict(schema="tcmo_r0_review_release_v1", cases=len(cases), pdf_pages=len(bookmarks),
                   snapshot_index_sha256=INDEX_SHA, collection_sha256=digest(evidence_path),
                   files={p.relative_to(output).as_posix():digest(p) for p in output.rglob("*") if p.is_file()})
    (output/"manifest.json").write_text(json.dumps(release,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--notes", type=Path, default=Path(__file__).with_name("review_notes.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    render(args.input, args.notes, args.output, Fonts(args.fonts))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
