"""
合并版追踪轨迹可视化：头部（鼻尖）+ 双眼（左右瞳孔）同图叠加
─────────────────────────────────────────────────────────────────
在同一帧上同时绘制鼻尖轨迹和左右眼瞳孔轨迹，生成：
  1. 轨迹合成图（strip）：所有帧横向拼接，每帧上画出当前点和历史轨迹
  2. 轨迹 GIF：             动态展示运动过程
  3. 轨迹叠加图（overlay）：所有帧的轨迹叠加在同一张背景图上
输出目录: ./data/save/vis/
  ├── strip/     横向拼接图
  ├── gif/       GIF 动图
  └── overlay/   轨迹叠加图
─────────────────────────────────────────────────────────────────
"""

import os
import sys
import random
import argparse
import cv2
import pickle
import numpy as np
from datetime import datetime
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from frame_source import get_frame_source

# ── 配置路径 ──────────────────────────────────────────────────────
DATASET_DIRS    = ["./data/photos", "./data/vedios"]
FEATURES_BASE   = "./data/save/features"
VISUAL_BASE     = "./data/save/visualizations"

CLIPS_PER_SCC = 2
# ─────────────────────────────────────────────────────────────────

SCC_LIST = ["LA", "LL", "LP", "RA", "RL", "RP"]

SCC_COLORS_BGR = {
    "LA": (0,   80,  220),
    "LL": (0,   180, 60 ),
    "LP": (220, 60,  0  ),
    "RA": (180, 0,   220),
    "RL": (0,   220, 220),
    "RP": (60,  60,  220),
}

# 轨迹配色：鼻尖=SCC色，左眼=绿，右眼=红
TRACK_COLORS_BGR = {
    "nose":  None,          # 运行时根据 SCC 填充
    "left":  (0,   200, 0),
    "right": (0,   0,   200),
}

TRACK_LABELS = {
    "nose":  "Nose",
    "left":  "L-Eye",
    "right": "R-Eye",
}


# ── 共享工具函数 ──────────────────────────────────────────────────
def get_scc_label(clip_name):
    for key in SCC_LIST:
        if f"_{key}_" in clip_name or clip_name.startswith(key):
            return key
    return "Unknown"


def get_quality_label(clip_name):
    if "negative" in clip_name.lower():
        return "Negative"
    elif "positive" in clip_name.lower():
        return "Positive"
    return "Unknown"


def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def is_valid_point(p):
    return p is not None and len(p) >= 2


def select_clips_scc(data_dict):
    """按 SCC 分组，每类各选 negative/positive 各 1 个"""
    scc_groups = defaultdict(list)
    for clip_name in data_dict:
        scc_groups[get_scc_label(clip_name)].append(clip_name)

    selected = []
    for scc in SCC_LIST:
        clips = scc_groups.get(scc, [])
        neg = [c for c in clips if "negative" in c.lower()][:1]
        pos = [c for c in clips if "positive" in c.lower()][:1]
        selected.extend(neg + pos)

    return selected if selected else list(data_dict.keys())[:10]


def select_clips_all(data_dict):
    """选取所有可用片段"""
    return sorted(data_dict.keys())


def get_scale(source, target_W, target_H):
    """从 FrameSource 读取原始尺寸并计算缩放比"""
    return target_W / source.width, target_H / source.height


def draw_trajectory_history(img, positions, color, i, n, scale_x, scale_y):
    """在图像 img 上绘制 positions[0..i] 的历史轨迹连线"""
    for j in range(1, i + 1):
        if j >= n:
            break
        p1, p2 = positions[j-1], positions[j]
        if not (is_valid_point(p1) and is_valid_point(p2)):
            continue
        x1, y1 = int(p1[0] * scale_x), int(p1[1] * scale_y)
        x2, y2 = int(p2[0] * scale_x), int(p2[1] * scale_y)
        alpha = 0.3 + 0.7 * (j / max(i, 1))
        c = tuple(int(v * alpha) for v in color)
        cv2.line(img, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)


def draw_trajectory_history_solid(img, positions, color, i, n, scale_x, scale_y):
    """在图像 img 上绘制 positions[0..i] 的历史轨迹连线（纯色，不渐变）"""
    for j in range(1, i + 1):
        if j >= n:
            break
        p1, p2 = positions[j-1], positions[j]
        if not (is_valid_point(p1) and is_valid_point(p2)):
            continue
        x1, y1 = int(p1[0] * scale_x), int(p1[1] * scale_y)
        x2, y2 = int(p2[0] * scale_x), int(p2[1] * scale_y)
        cv2.line(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)


def draw_current_point(img, pos, color, scale_x, scale_y, radius=4):
    """当前帧位置点已禁用 —— 高帧率下标记点会遮挡轨迹"""
    pass


# ═════════════════════════════════════════════════════════════════
#  统一可视化：同一帧上叠加 鼻尖 + 左眼 + 右眼
# ═════════════════════════════════════════════════════════════════

def make_strip(source, clip_name, tracks, save_path):
    """横向拼接图：所有帧拼成一张，每帧叠加三种轨迹"""
    if source is None:
        return False

    nose_color = SCC_COLORS_BGR.get(get_scc_label(clip_name), (0, 0, 255))
    colors = {
        "nose":  nose_color,
        "left":  TRACK_COLORS_BGR["left"],
        "right": TRACK_COLORS_BGR["right"],
    }

    n = min(len(v) for v in tracks.values())
    frames = []

    for i in range(n):
        img = source.get_frame(i)
        if img is None:
            continue

        img = cv2.resize(img, (320, 240))
        scale_x, scale_y = get_scale(source, 320, 240)

        # 绘制三种轨迹的历史连线
        for key in ("nose", "left", "right"):
            draw_trajectory_history(img, tracks[key], colors[key], i, n, scale_x, scale_y)

        # 绘制当前帧三种位置点
        for key in ("nose", "left", "right"):
            draw_current_point(img, tracks[key][i], colors[key], scale_x, scale_y, radius=4)

        # 帧标签
        scc  = get_scc_label(clip_name)
        qual = get_quality_label(clip_name)
        cv2.putText(img, f"F{i} {scc} {qual[:3]}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        frames.append(img)

    if not frames:
        return False

    strip = np.hstack(frames)
    title_bar = np.zeros((50, strip.shape[1], 3), dtype=np.uint8)
    scc   = get_scc_label(clip_name)
    qual  = get_quality_label(clip_name)
    nose_c = SCC_COLORS_BGR.get(scc, (0, 0, 255))
    title = (f"{clip_name}  |  SCC: {scc}  |  {qual}  |  "
             f"Nose BGR{nose_c}  L-Eye(0,200,0)  R-Eye(0,0,200)")
    cv2.putText(title_bar, title, (10, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    result = np.vstack([title_bar, strip])
    cv2.imwrite(save_path, result)
    return True


def make_gif(source, clip_name, tracks, save_path):
    """动态 GIF：固定 5 秒播完，自动跳帧适配高帧率视频"""
    if source is None:
        return False

    nose_color = SCC_COLORS_BGR.get(get_scc_label(clip_name), (0, 0, 255))
    colors = {
        "nose":  nose_color,
        "left":  TRACK_COLORS_BGR["left"],
        "right": TRACK_COLORS_BGR["right"],
    }

    n = min(len(v) for v in tracks.values())
    pil_frames = []

    for i in range(n):
        img = source.get_frame(i)
        if img is None:
            continue

        img = cv2.resize(img, (480, 360))
        scale_x, scale_y = get_scale(source, 480, 360)

        # 历史轨迹
        for key in ("nose", "left", "right"):
            draw_trajectory_history_solid(img, tracks[key], colors[key], i, n, scale_x, scale_y)

        # 当前点
        for key in ("nose", "left", "right"):
            draw_current_point(img, tracks[key][i], colors[key], scale_x, scale_y, radius=5)

        scc  = get_scc_label(clip_name)
        qual = get_quality_label(clip_name)
        cv2.putText(img, f"Frame {i}/{n-1}  {scc} {qual}  Nose|L:green|R:red",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(img_rgb))

    if len(pil_frames) < 2:
        return False

    # 最快 20ms/帧，但总时长不低于 2 秒，避免低帧数片段一闪而过
    per_frame = max(20, 2000 // len(pil_frames))
    durations = [per_frame] * len(pil_frames)
    pil_frames[0].save(
        save_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0
    )
    return True


def make_overlay(source, clip_name, tracks, save_path):
    """轨迹叠加图：所有帧的三种轨迹叠加在第一帧背景上，渐变色表示时间"""
    if source is None:
        return False
    first_img = source.get_frame(0)
    if first_img is None:
        return False

    bg = cv2.resize(first_img, (640, 480))
    H, W = bg.shape[:2]
    scale_x, scale_y = get_scale(source, 640, 480)

    n = min(len(v) for v in tracks.values())

    # 半透明遮罩
    ov = bg.copy()
    cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
    bg = cv2.addWeighted(bg, 0.6, ov, 0.4, 0)

    # 三种轨迹的渐变色方案
    track_styles = {
        "nose":  {"g": 160, "b_offset": 0,   "label": "Nose"},
        "left":  {"g": 180, "b_offset": 0,   "label": "L-Eye"},
        "right": {"g": 100, "b_offset": 0,   "label": "R-Eye"},
    }

    # 绘制轨迹连线
    for key in ("nose", "left", "right"):
        positions = tracks[key]
        style = track_styles[key]
        for i in range(1, n):
            p1, p2 = positions[i-1], positions[i]
            if not (is_valid_point(p1) and is_valid_point(p2)):
                continue
            t = i / max(n - 1, 1)
            b = int(255 * (1 - t))
            r = int(255 * t)
            g = style["g"]
            x1, y1 = int(p1[0] * scale_x), int(p1[1] * scale_y)
            x2, y2 = int(p2[0] * scale_x), int(p2[1] * scale_y)
            cv2.line(bg, (x1, y1), (x2, y2), (b, g, r), 2, cv2.LINE_AA)

    # 起点 / 终点标记
    start_colors = {"nose": (0, 255, 0), "left": (0, 255, 0), "right": (0, 100, 255)}
    end_colors   = {"nose": (0, 0, 255), "left": (0, 255, 255), "right": (255, 0, 100)}

    if n > 0:
        for key in ("nose", "left", "right"):
            positions = tracks[key]
            if is_valid_point(positions[0]):
                sx, sy = int(positions[0][0] * scale_x), int(positions[0][1] * scale_y)
                cv2.circle(bg, (sx, sy), 5, start_colors[key], -1, cv2.LINE_AA)
                cv2.putText(bg, f"{track_styles[key]['label']} Start", (sx + 10, sy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, start_colors[key], 2)
            if is_valid_point(positions[-1]):
                ex, ey = int(positions[-1][0] * scale_x), int(positions[-1][1] * scale_y)
                cv2.circle(bg, (ex, ey), 5, end_colors[key], -1, cv2.LINE_AA)
                cv2.putText(bg, f"{track_styles[key]['label']} End", (ex + 10, ey + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, end_colors[key], 2)

    # 所有点标记
    for key in ("nose", "left", "right"):
        positions = tracks[key]
        style = track_styles[key]
        for i in range(n):
            if not is_valid_point(positions[i]):
                continue
            t = i / max(n - 1, 1)
            b, r = int(255 * (1 - t)), int(255 * t)
            px, py = int(positions[i][0] * scale_x), int(positions[i][1] * scale_y)
            cv2.circle(bg, (px, py), 2, (b, style["g"], r), -1, cv2.LINE_AA)

    # 标题
    scc  = get_scc_label(clip_name)
    qual = get_quality_label(clip_name)
    cv2.putText(bg, f"{clip_name}  SCC:{scc}  {qual}  Nose|L-Eye(Green)|R-Eye(Red)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 2)
    cv2.putText(bg, "Lighter=earlier  Darker=later",
                (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (200, 200, 200), 1)

    cv2.imwrite(save_path, bg)
    return True


# ═════════════════════════════════════════════════════════════════
#  主流程
# ═════════════════════════════════════════════════════════════════

def process_visualization(positions_dir, source_type, visual_base,
                          file_filter=None, sample_n=0, select_mode="all"):
    """为一种数据源（photos 或 videos）生成可视化。"""
    timestamp   = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir     = os.path.join(visual_base, f"{source_type}_{timestamp}")
    strip_dir   = os.path.join(out_dir, "strip")
    gif_dir     = os.path.join(out_dir, "gif")
    overlay_dir = os.path.join(out_dir, "overlay")
    for d in [strip_dir, gif_dir, overlay_dir]:
        os.makedirs(d, exist_ok=True)

    nose_path = os.path.join(positions_dir, "nose_positions.pkl")
    leye_path = os.path.join(positions_dir, "leye_positions.pkl")
    reye_path = os.path.join(positions_dir, "reye_positions.pkl")

    has_nose = os.path.exists(nose_path)
    has_eye  = os.path.exists(leye_path) and os.path.exists(reye_path)

    nose_data = load_pkl(nose_path) if has_nose else {}
    leye_data = load_pkl(leye_path) if has_eye else {}
    reye_data = load_pkl(reye_path) if has_eye else {}

    if has_nose and has_eye:
        common_clips = sorted(set(nose_data.keys()) & set(leye_data.keys()) & set(reye_data.keys()))
        mode = "full"
    elif has_nose:
        common_clips = sorted(nose_data.keys())
        mode = "nose_only"
    elif has_eye:
        common_clips = sorted(set(leye_data.keys()) & set(reye_data.keys()))
        mode = "eye_only"
    else:
        print(f"  [{source_type}] 未找到任何位置数据，跳过。")
        return

    # 筛选
    if file_filter:
        target = os.path.splitext(os.path.basename(file_filter))[0]
        common_clips = [c for c in common_clips if c == target]
        if not common_clips:
            print(f"  [{source_type}] 未找到片段: {file_filter}")
            return
    elif sample_n > 0:
        n = min(sample_n, len(common_clips))
        common_clips = random.sample(common_clips, n)

    print(f"  [{source_type}] 模式: {mode}, 共 {len(common_clips)} 个片段")

    clip_dict = dict.fromkeys(common_clips)
    if select_mode == "scc":
        selected = select_clips_scc(clip_dict)
        print(f"  [{source_type}] SCC 模式选取 {len(selected)} 个片段")
    else:
        selected = select_clips_all(clip_dict)
    print(f"  [{source_type}] 选取 {len(selected)} 个片段生成可视化\n")

    ok_strip = ok_gif = ok_overlay = 0

    for clip_name in tqdm(selected, desc=f"生成可视化 [{source_type}]"):
        source = get_frame_source(*DATASET_DIRS, clip_name=clip_name)
        if source is None:
            print(f"  [警告] 找不到数据源: {clip_name}，跳过")
            continue

        tracks = {}
        if has_nose:
            tracks["nose"] = nose_data.get(clip_name, [])
        if has_eye:
            tracks["left"]  = leye_data.get(clip_name, [])
            tracks["right"] = reye_data.get(clip_name, [])

        if not tracks or any(len(v) == 0 for v in tracks.values()):
            source.close()
            continue

        safe = clip_name.replace("/", "_").replace(" ", "_")

        if make_strip(source, clip_name, tracks,
                      os.path.join(strip_dir, f"{safe}_strip.jpg")):
            ok_strip += 1
        if make_gif(source, clip_name, tracks,
                    os.path.join(gif_dir, f"{safe}.gif")):
            ok_gif += 1
        if make_overlay(source, clip_name, tracks,
                        os.path.join(overlay_dir, f"{safe}_overlay.jpg")):
            ok_overlay += 1
        source.close()

    print(f"\n  [{source_type}] 完成")
    print(f"    |-- {source_type}/vis/strip/     {ok_strip} 张")
    print(f"    |-- {source_type}/vis/gif/       {ok_gif}  个")
    print(f"    |-- {source_type}/vis/overlay/   {ok_overlay} 张")


def main():
    parser = argparse.ArgumentParser(description="合并追踪轨迹可视化（鼻尖 + 左眼 + 右眼）")
    parser.add_argument("--source", "-s", choices=["photos", "videos", "all"],
                        default="videos", help="数据来源: photos / videos / all (默认: videos)")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="指定单个片段名称（可视化一个片段）")
    parser.add_argument("--sample", "-n", type=int, default=0,
                        help="随机抽取 N 个片段可视化 (0 = 全部)")
    parser.add_argument("--mode", "-m", choices=["all", "scc"], default="all",
                        help="选取模式: all=全部 / scc=按SCC分组各取1+1 (默认: all)")
    args = parser.parse_args()

    print("合并追踪轨迹可视化（鼻尖 + 左眼 + 右眼 同图叠加）")
    print(f"来源: {args.source}")
    print(f"特征目录: {FEATURES_BASE}")
    print(f"可视化输出: {VISUAL_BASE}/\n")

    if not os.path.isdir(FEATURES_BASE):
        print("未找到特征目录，请先运行位置提取。")
        return

    process_visualization(FEATURES_BASE, args.source, VISUAL_BASE,
                          file_filter=args.file, sample_n=args.sample,
                          select_mode=args.mode)

    print(f"\n图例: 鼻尖=SCC方向色  左眼=绿色  右眼=红色")
    print(f"推荐先看 overlay/ 目录，最直观")


if __name__ == "__main__":
    main()
