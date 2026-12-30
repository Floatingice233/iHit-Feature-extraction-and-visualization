# -*- coding: utf-8 -*-
"""
逐 head impulse 导出瞳孔-头部同步轨迹数据集
==========================================================================
把每个 head impulse（一个视频片段 / 一个图片文件夹）单独导出成一份数据集，
列包含：时间戳与帧号、瞳孔中心坐标、检测置信度、同步的头部轨迹与速度、
以及病人 / 测试方向 / 第几次 impulse 的身份字段。

两种后端
--------
  --mode extract（默认，推荐）
      重新跑 MediaPipe 检测，逐帧拿到真实的检测置信度（FaceDetection score、
      虹膜是否落在眼裂内、EAR 睁眼度），并用与主流程完全相同的检测参数与
      关键点融合权重（直接复用 positions_detection_improved 的 face_mesh /
      face_detection 实例），保证与既有 pkl 口径一致。
      代价：需要 mediapipe，约 20~40 帧/秒（CPU）。

  --mode pkl
      直接读 data/save/features/*.pkl（已有提取结果），不依赖 mediapipe，秒级完成。
      代价：pkl 未保存置信度，只能给出基于质量标记的复合置信度，且眼位是
      主流程的「虹膜+眼角+眼睑」加权融合坐标（pupil_def=fused_eye_pos），
      不是纯虹膜中心。

输出（默认 data/save/pupil_trajectory/）
----------------------------------------
  trials/<clip>.csv      每个 impulse 一份，含表头
  trials/<clip>.npz      同名数组包（列名与 CSV 一致 + meta）
  index.csv              每个 impulse 一行：身份 + 帧数 + 峰值头速 + 伪迹占比
  all_trials.csv         所有 impulse 纵向拼接的长表（便于直接喂模型）
  all_trials.xlsx        同上（需 openpyxl，缺失时自动跳过）

用法
----
  conda activate eye_detection20260516

  # 1) 秒级：把已有 pkl 里的 6 个片段导出
  python export_pupil_trajectory.py --mode pkl

  # 2) 小样本试跑真实置信度：病人 1 的视频, 只取 3 个
  python export_pupil_trajectory.py --mode extract --patient 1 --limit 3

  # 3) 全量：所有视频（465 个 / 约 28 万帧，耗时较长，建议后台跑）
  python export_pupil_trajectory.py --mode extract --source videos --skip-existing

  # 4) 按方向筛选 + 输出 Excel
  python export_pupil_trajectory.py --mode extract --filter "^(LA|RA)_" --xlsx

列定义见下方 COLUMNS 与 README「逐 impulse 数据集」一节。
==========================================================================
"""

from __future__ import annotations

import os
import re
import sys
import json
import glob
import random
import shutil
import pickle
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from frame_source import FrameSource  # noqa: E402

import run_package  # noqa: E402

# ── 配置 ──────────────────────────────────────────────────────────
FEATURE_DIR = os.path.join(_ROOT, "results", "features")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pupil_trajectory")

SOURCE_DIRS = {
    "videos": [os.path.join(_ROOT, "data", "videos")],
    "photos": [os.path.join(_ROOT, "data", "photos")],
    "all":    [os.path.join(_ROOT, "data", "photos"), os.path.join(_ROOT, "data", "videos")],
}

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mp4", ".mov", ".m4v"}


def _rel(path, start=None):
    """安全的相对路径：跨盘符 / 不同挂载点时退回绝对路径。

    os.path.relpath 在 Windows 上遇到不同盘符（如 D:\\ 项目 vs C:\\ 输出）
    会直接抛 ValueError，把已经跑完的提取工作全废掉——这里只影响打印和
    记录，不该让主流程崩。
    """
    try:
        return os.path.relpath(path, _ROOT if start is None else start)
    except ValueError:
        return os.path.abspath(path)

# ── 输出列（CSV / NPZ 共用同一顺序）────────────────────────────────
COLUMNS = [
    # 身份
    "patient_id", "patient_dir", "pid_conflict",
    "direction", "scc_side", "canal", "impulse_type",
    "trial_id", "dup", "clip_name", "source_kind", "pupil_def",
    # 时间
    "frame_id", "frame_in_trial", "timestamp_s", "timestamp_ms",
    "time_rel_s", "in_impulse", "fps",
    # 瞳孔 / 眼位
    "pupil_x", "pupil_y",
    "pupil_l_x", "pupil_l_y", "pupil_r_x", "pupil_r_y",
    "eye_l_x", "eye_l_y", "eye_r_x", "eye_r_y",
    "eye_norm_x", "eye_norm_y",
    "eye_norm_l_x", "eye_norm_l_y", "eye_norm_r_x", "eye_norm_r_y",
    # 置信度 / 质量
    "confidence", "face_score", "iris_in_eye_l", "iris_in_eye_r", "ear",
    "g_missing", "g_out_of_frame", "g_blink", "g_blur",
    # 头部轨迹
    "head_x", "head_y", "head_pitch_deg", "head_roll_deg",
    # 头部速度（头部运动主特征：鼻尖位移速度，px/s）
    "head_vel_x", "head_vel_y", "head_speed",
    "head_ang_vel_pitch", "head_ang_vel_roll",
    # 眼速度（归一化眼位速度，无量纲/s）
    "eye_vel_x", "eye_vel_y",
]

# 这些列本质是整数（帧号 / 0-1 标记），按整数写出，避免出现 115.000000 这种冗余
INT_COLUMNS = {
    "frame_id", "frame_in_trial", "in_impulse",
    "g_missing", "g_out_of_frame", "g_blink", "g_blur",
    "iris_in_eye_l", "iris_in_eye_r",
}

# 半规管方向：A=Anterior(前半规管/垂直), L=Lateral(水平), P=Posterior(后半规管/垂直)
CANAL_NAME = {"A": "anterior", "L": "lateral", "P": "posterior"}

# 片段命名：{方向}_{质量}_p{病人}_{trial}[({重复序号})]
# 方向取 LR + ALP，质量取 positive / negative
CLIP_RE = re.compile(
    r"^(?P<dir>[LR][ALP])_(?P<qual>[A-Za-z]+)_p(?P<pid>\d+)[-_](?P<tid>\d+)(?:\((?P<dup>\d+)\))?$"
)
# 图片文件夹命名：Z_{方向}_{质量}__g{序号}（见 README）
PHOTO_RE = re.compile(
    r"^Z_(?P<dir>[LR][ALP])_(?P<qual>[A-Za-z]+)__g(?P<tid>\d+)$"
)


# ══════════════════════════════════════════════════════════════════
# 1. 片段名解析
# ══════════════════════════════════════════════════════════════════
def parse_clip_name(clip_name, source_path=None):
    """从片段名解析身份字段。

    返回 dict：patient_id / patient_dir / pid_conflict / direction / scc_side /
              canal / impulse_type / trial_id / dup / parse_status
    """
    info = {
        "patient_id": None, "patient_dir": None, "pid_conflict": 0,
        "direction": None, "scc_side": None, "canal": None,
        "impulse_type": None, "trial_id": None, "dup": 0, "parse_status": "ok",
    }

    # 目录里的病人号（路径形如 .../data/videos/03/LL/xxx.avi）
    if source_path:
        parts = os.path.normpath(source_path).split(os.sep)
        for p in reversed(parts[:-1]):
            if re.fullmatch(r"\d{1,3}", p):
                info["patient_dir"] = "p%d" % int(p)
                break

    m = CLIP_RE.match(clip_name)
    if m is None:
        m = PHOTO_RE.match(clip_name)

    if m is not None:
        d = m.groupdict()
        direction = d["dir"].upper()
        info["direction"] = direction
        info["scc_side"] = direction[0]          # L / R
        info["canal"] = CANAL_NAME.get(direction[1], direction[1])
        info["impulse_type"] = d["qual"].lower()  # positive / negative
        info["trial_id"] = int(d["tid"])
        info["dup"] = int(d["dup"]) if d.get("dup") else 0
        # 视频命名 {方向}_{质量}_p{病人}_{trial} 里有病人号；
        # 图片文件夹命名 Z_{方向}_{质量}__g{序号} 没有病人号，从目录兜底
        info["patient_id"] = ("p%d" % int(d["pid"])) if d.get("pid") else info["patient_dir"]
    else:
        # 兜底：命名不合规（如 "病例2 7-14"、自定义片段）。仍导出，标记 fallback。
        info["parse_status"] = "fallback"
        m2 = re.search(r"病例\s*(\d+)", clip_name)
        info["patient_id"] = ("p%d" % int(m2.group(1))) if m2 else info["patient_dir"]

    # 命名病人号与所在目录不一致（如 data/videos/03/LL/LL_positive_p13_13.avi，
    # 目录是病人 03，名字写成 p13）→ 不擅自改写，只打标记供人工核对。
    if info["patient_id"] and info["patient_dir"] and info["patient_id"] != info["patient_dir"]:
        info["pid_conflict"] = 1
    return info


def safe_name(clip_name):
    """片段名 → 安全文件名（去掉 Windows/命令行不友好的字符）"""
    return re.sub(r"[^\w\-.]+", "_", clip_name).strip("_")


# ══════════════════════════════════════════════════════════════════
# 2. 数据源枚举
# ══════════════════════════════════════════════════════════════════
def enumerate_sources(source_dirs, keep=None, verbose=True):
    """递归枚举数据源（视频文件 / 图片文件夹），返回 [(FrameSource, path)]

    注意 data/videos 下是「病人/方向/片段.avi」多层结构，
    不能用 frame_source.iter_frame_sources（只扫一层），故自行递归。
    keep(clip_name, path) -> bool：先按名字筛掉，避免为无关片段打开视频。
    """
    found = []
    n_scanned = 0
    for data_dir in source_dirs:
        if not os.path.isdir(data_dir):
            print(f"  [警告] 目录不存在，跳过: {data_dir}")
            continue
        for dirpath, dirnames, filenames in os.walk(data_dir):
            # 图片文件夹：含编号 jpg 即为一个片段
            jpgs = [f for f in filenames if f.lower().endswith(".jpg")]
            if jpgs and not dirnames:
                clip = os.path.basename(dirpath.rstrip("/\\"))
                n_scanned += 1
                if keep and not keep(clip, dirpath):
                    continue
                src = FrameSource(dirpath)
                if src.is_valid:
                    found.append((src, dirpath))
                else:
                    print(f"  [警告] 跳过无效数据源: {dirpath}")
                continue
            for f in sorted(filenames):
                if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS:
                    clip = os.path.splitext(f)[0]
                    n_scanned += 1
                    path = os.path.join(dirpath, f)
                    if keep and not keep(clip, path):
                        continue
                    src = FrameSource(path)
                    if src.is_valid:
                        found.append((src, path))
                    else:
                        print(f"  [警告] 跳过无效数据源: {f}")
    if verbose and keep is not None:
        print(f"  （扫描 {n_scanned} 个候选，命中 {len(found)} 个）")
    found.sort(key=lambda x: x[0].clip_name)
    return found


# ══════════════════════════════════════════════════════════════════
# 3. 几何小工具
# ══════════════════════════════════════════════════════════════════
def point_in_quad(p, quad):
    """点是否在凸四边形内（quad 需按顺时针/逆时针顺序给 4 个顶点）"""
    if p is None or quad is None:
        return False
    signs = []
    n = len(quad)
    for i in range(n):
        ax, ay = quad[i]
        bx, by = quad[(i + 1) % n]
        cross = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
        signs.append(cross)
    signs = np.asarray(signs, dtype=float)
    return bool(np.all(signs >= 0) or np.all(signs <= 0))


def composite_confidence(face_score, missing, iris_ok, blink, blur):
    """复合检测置信度（0~1），各分量同时单独输出，便于自行重算。

    confidence = base × 虹膜可用性 × 睁眼 × 清晰度
      base        : FaceDetection score（extract 模式）或 1.0（pkl 模式）
      虹膜不可用  : ×0.5   （虹膜中心落在眼裂四边形外 → 关键点几何异常）
      眨眼(闭眼)  : ×0.3
      模糊        : ×0.5

    注意 1：MediaPipe FaceMesh 不输出逐点置信度，iris/眼睑来自 refine_landmarks
            关键点，故用「虹膜是否落在眼裂四边形内」作为几何校验。
    注意 2：**out_of_frame 不参与置信度**。本数据集相机贴近人脸、面部铺满画面，
            67% 的帧都会带 out_of_frame 标记（采集属性，而非检测失效），
            若计入会系统性腰斩置信度、失去区分度。出框情况请看 g_out_of_frame 列。
    """
    if missing:
        return 0.0
    base = 1.0
    if face_score is not None and np.isfinite(face_score):
        base = float(face_score)
    c = base
    if not iris_ok:
        c *= 0.5
    if blink:
        c *= 0.3
    if blur:
        c *= 0.5
    return round(float(min(max(c, 0.0), 1.0)), 4)


def _gradient_rate(arr, dt):
    """逐帧变化率 = 中心差分 / dt（与主流程 rates 计算口径一致）"""
    if arr.shape[0] < 2 or dt <= 0:
        return np.full_like(arr, np.nan, dtype=float)
    return np.gradient(arr, axis=0) / dt


# ══════════════════════════════════════════════════════════════════
# 4. 后端 A —— 从现有 pkl 读取（不需要 mediapipe）
# ══════════════════════════════════════════════════════════════════
PKL_FILES = {
    "nose": "nose_positions.pkl",
    "leye": "leye_positions.pkl",
    "reye": "reye_positions.pkl",
    "pose": "head_pose.pkl",
    "norm": "eye_norm.pkl",
    "qual": "quality.pkl",
    "rates": "rates.pkl",
    "trim": "trim_meta.pkl",
}


def load_pkl_features(feature_dir=FEATURE_DIR):
    data = {}
    for key, fname in PKL_FILES.items():
        path = os.path.join(feature_dir, fname)
        if not os.path.isfile(path):
            print(f"  [警告] 缺少 {fname}，该项置空")
            data[key] = {}
            continue
        with open(path, "rb") as f:
            data[key] = pickle.load(f)
    return data


def iter_pkl_trials(data):
    """遍历 pkl 中已提取的片段，产出 (clip_name, trial_dict)"""
    clips = set(data["nose"].keys())
    for key in ("leye", "reye", "pose", "norm", "qual"):
        clips &= set(data[key].keys())
    if not clips:
        return
    for clip in sorted(clips):
        trim = data["trim"].get(clip, {}) or {}
        yield clip, {
            "nose": data["nose"][clip],
            "leye": data["leye"][clip],
            "reye": data["reye"][clip],
            "pose": data["pose"][clip],
            "norm": data["norm"][clip],
            "qual": data["qual"][clip],
            "rates": data["rates"].get(clip),
            "trim_start": int(trim.get("start", 0)),
            "fps": (data["rates"].get(clip) or {}).get("fps"),
            "source_kind": "pkl",
        }


def build_table_from_pkl(clip_name, trial, eye_primary):
    """pkl 片段 → 等长列字典（与 COLUMNS 对齐）"""
    n = len(trial["nose"])
    fps = trial["fps"]
    trim_start = trial["trim_start"]
    rates = trial["rates"]

    def col(seq):
        """list（可能含 None）→ object 数组"""
        return np.array([np.nan] * n, dtype=object) if seq is None else np.array(seq, dtype=object)

    nose = col(trial["nose"])
    leye = col(trial["leye"])
    reye = col(trial["reye"])
    pose = col(trial["pose"])
    norm = col(trial["norm"])
    qual = col(trial["qual"])

    ts = np.arange(n, dtype=float)
    frame_id = trim_start + ts
    if fps:
        timestamp_s = frame_id / float(fps)
    else:
        timestamp_s = np.full(n, np.nan)

    def xy(seq, i, j):
        """从 (N,) object 序列里取第 i 帧的第 j 个分量，None → np.nan"""
        try:
            v = seq[i]
            if v is None:
                return np.nan
            return float(v[j])
        except (TypeError, IndexError):
            return np.nan

    def get4(seq, i, j):
        try:
            v = seq[i]
            if v is None:
                return np.nan
            return float(v[j])
        except (TypeError, IndexError):
            return np.nan

    # 主瞳孔：pkl 只有融合眼位，无纯虹膜中心
    prim = leye if eye_primary == "left" else reye
    pupil_x = np.array([xy(prim, i, 0) for i in range(n)], dtype=float)
    pupil_y = np.array([xy(prim, i, 1) for i in range(n)], dtype=float)

    rows = {
        "frame_id": frame_id,
        "frame_in_trial": ts,
        "timestamp_s": timestamp_s,
        "timestamp_ms": timestamp_s * 1000.0,
        "time_rel_s": ts / float(fps) if fps else np.full(n, np.nan),
        # pkl 里存的已经是裁剪后的脉冲窗口，故全部标记为窗口内
        "in_impulse": np.ones(n),
        "fps": np.full(n, float(fps) if fps else np.nan),
        "pupil_x": pupil_x,
        "pupil_y": pupil_y,
        "pupil_l_x": np.full(n, np.nan),   # pkl 未保存纯虹膜中心
        "pupil_l_y": np.full(n, np.nan),
        "pupil_r_x": np.full(n, np.nan),
        "pupil_r_y": np.full(n, np.nan),
        "eye_l_x": np.array([xy(leye, i, 0) for i in range(n)], dtype=float),
        "eye_l_y": np.array([xy(leye, i, 1) for i in range(n)], dtype=float),
        "eye_r_x": np.array([xy(reye, i, 0) for i in range(n)], dtype=float),
        "eye_r_y": np.array([xy(reye, i, 1) for i in range(n)], dtype=float),
        "eye_norm_l_x": np.array([get4(norm, i, 0) for i in range(n)], dtype=float),
        "eye_norm_l_y": np.array([get4(norm, i, 1) for i in range(n)], dtype=float),
        "eye_norm_r_x": np.array([get4(norm, i, 2) for i in range(n)], dtype=float),
        "eye_norm_r_y": np.array([get4(norm, i, 3) for i in range(n)], dtype=float),
        "head_x": np.array([xy(nose, i, 0) for i in range(n)], dtype=float),
        "head_y": np.array([xy(nose, i, 1) for i in range(n)], dtype=float),
        "head_pitch_deg": np.array([xy(pose, i, 0) for i in range(n)], dtype=float),
        "head_roll_deg": np.array([xy(pose, i, 1) for i in range(n)], dtype=float),
        "face_score": np.full(n, np.nan),
        "iris_in_eye_l": np.full(n, np.nan),
        "iris_in_eye_r": np.full(n, np.nan),
        "ear": np.full(n, np.nan),
    }

    # 质量标记 + 复合置信度
    missing = np.array([bool(q.get("missing", False)) if isinstance(q, dict) else True
                        for q in qual], dtype=bool)
    oof = np.array([bool(q.get("out_of_frame", False)) if isinstance(q, dict) else False
                    for q in qual], dtype=bool)
    blink = np.array([bool(q.get("blink", False)) if isinstance(q, dict) else False
                      for q in qual], dtype=bool)
    blur = np.array([bool(q.get("blur", False)) if isinstance(q, dict) else False
                     for q in qual], dtype=bool)
    rows["g_missing"] = missing
    rows["g_out_of_frame"] = oof
    rows["g_blink"] = blink
    rows["g_blur"] = blur
    rows["confidence"] = np.array([
        composite_confidence(None, missing[i], True, blink[i], blur[i])
        for i in range(n)
    ], dtype=float)

    # 头部速度：优先用主流程已算好的 rates，缺失时按 fps 现算
    if rates and "nose_vel" in rates:
        nose_vel = np.asarray(rates["nose_vel"], dtype=float)
        head_ang = np.asarray(rates.get("head_ang_vel", np.full((n, 2), np.nan)), dtype=float)
        rows["head_vel_x"] = nose_vel[:, 0]
        rows["head_vel_y"] = nose_vel[:, 1]
        rows["head_speed"] = np.linalg.norm(nose_vel, axis=1)
        rows["head_ang_vel_pitch"] = head_ang[:, 0]
        rows["head_ang_vel_roll"] = head_ang[:, 1]
    else:
        dt = 1.0 / float(fps) if fps else 0.0
        nose_interp = np.column_stack([_fill(rows["head_x"]), _fill(rows["head_y"])])
        nose_vel = _gradient_rate(nose_interp, dt)
        pose_interp = np.column_stack([_fill(rows["head_pitch_deg"]), _fill(rows["head_roll_deg"])])
        head_ang = _gradient_rate(pose_interp, dt)
        rows["head_vel_x"] = nose_vel[:, 0]
        rows["head_vel_y"] = nose_vel[:, 1]
        rows["head_speed"] = np.linalg.norm(nose_vel, axis=1)
        rows["head_ang_vel_pitch"] = head_ang[:, 0]
        rows["head_ang_vel_roll"] = head_ang[:, 1]

    # 眼速度：归一化眼位速度。rates 里 eye_vel_l/r 是分眼速度，
    # 主变量 eye_norm 取双眼平均后再求导更稳（左右归一化后同尺度）。
    dt = 1.0 / float(fps) if fps else 0.0
    norm_xy = np.column_stack([_fill(rows["eye_norm_l_x"]), _fill(rows["eye_norm_l_y"])])
    norm_xy_r = np.column_stack([_fill(rows["eye_norm_r_x"]), _fill(rows["eye_norm_r_y"])])
    eye_xy = np.nanmean(np.stack([norm_xy, norm_xy_r]), axis=0)
    rows["eye_norm_x"] = eye_xy[:, 0]
    rows["eye_norm_y"] = eye_xy[:, 1]
    eye_vel = _gradient_rate(eye_xy, dt)
    rows["eye_vel_x"] = eye_vel[:, 0]
    rows["eye_vel_y"] = eye_vel[:, 1]
    return rows, n


def _fill(arr):
    """线性插值补齐 NaN（仅用于求导，保留原始缺失由 g_missing 标记）"""
    a = np.asarray(arr, dtype=float).copy()
    nan = np.isnan(a)
    if nan.all():
        return np.zeros_like(a)
    if nan.any():
        idx = np.arange(len(a))
        a[nan] = np.interp(idx[nan], idx[~nan], a[~nan])
    return a


# ══════════════════════════════════════════════════════════════════
# 5. 后端 B —— 重新跑检测，逐帧拿真实置信度
# ══════════════════════════════════════════════════════════════════
def extract_clip_frames(source, trim=True, trim_thr=1.5, trim_pad=20, verbose=True,
                        fps_override=None):
    """对单个数据源跑一遍 MediaPipe 检测，返回 trial dict。

    直接复用主流程 positions_detection_improved 的 face_mesh / face_detection
    实例与关键点权重，保证与既有 pkl 口径完全一致。

    fps_override：图片文件夹没有帧率信息，可用它指定标称帧率，
    这样才能算出时间戳与真实速度；不指定则时间/速度列为空，只有帧号可用。
    """
    import cv2
    from positions_detection_improved import (  # 延迟导入：pkl 模式无需 mediapipe
        face_mesh, face_detection,
        NOSE_LANDMARK, FACE_DET_NOSE_IDX, _trim_indices,
        L_IRIS_IDX, L_CORNER_IDX, L_LID_IDX,
        R_IRIS_IDX, R_CORNER_IDX, R_LID_IDX,
    )
    from landmark_features import (
        interpolate_sequence, estimate_head_pose, normalize_eyes, quality_flags,
        eye_aspect_ratio, frame_sharpness, blur_threshold_from,
        L_LID, L_COR, R_LID, R_COR,
    )

    def weighted(landmarks, indices, weight, W, H):
        per = weight / len(indices)
        x = sum(landmarks[i].x * W * per for i in indices)
        y = sum(landmarks[i].y * H * per for i in indices)
        return x, y

    def lm_xy(landmarks, idx, W, H):
        return (landmarks[idx].x * W, landmarks[idx].y * H)

    total = source.frame_count
    if verbose:
        print(f"      {source.clip_name} ({total} 帧)", flush=True)

    nose_seq, left_seq, right_seq = [], [], []
    pose_seq, norm_seq, qual_seq = [], [], []
    iris_l_seq, iris_r_seq, score_seq, ear_seq = [], [], [], []
    ineye_l_seq, ineye_r_seq = [], []
    sharp_seq = []          # 逐帧清晰度，循环结束后用于求自适应的模糊阈值

    for fi, image in source.iter_frames():
        if image is None:
            for seq in (nose_seq, left_seq, right_seq, pose_seq, norm_seq,
                        iris_l_seq, iris_r_seq):
                seq.append(None)
            score_seq.append(np.nan)
            ear_seq.append(np.nan)
            ineye_l_seq.append(False)
            ineye_r_seq.append(False)
            sharp_seq.append(np.nan)
            qual_seq.append(quality_flags(None, None, 0, 0))
            continue
        if verbose and total and (fi + 1) % 100 == 0:
            print(f"\r      {fi + 1}/{total}", end="", flush=True)

        H, W = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 清晰度只算一次（Laplacian 是最贵的一步），循环结束后统一按片段自适应定阈值
        sharp = frame_sharpness(gray)
        sharp_seq.append(sharp)

        # FaceDetection：鼻尖关键点 + 检测分数（真实置信度来源之一）
        fd_nose, face_score = None, np.nan
        det = face_detection.process(rgb)
        if det.detections:
            d0 = det.detections[0]
            kps = d0.location_data.relative_keypoints
            if len(kps) > FACE_DET_NOSE_IDX:
                fd_nose = (kps[FACE_DET_NOSE_IDX].x * W, kps[FACE_DET_NOSE_IDX].y * H)
            try:
                face_score = float(d0.score[0])
            except (AttributeError, IndexError, TypeError):
                face_score = np.nan
        score_seq.append(face_score)

        result = face_mesh.process(rgb)
        landmarks = result.multi_face_landmarks[0].landmark if result.multi_face_landmarks else None
        fm_nose = lm_xy(landmarks, NOSE_LANDMARK, W, H) if landmarks else None

        if fd_nose is not None and fm_nose is not None:
            nose_seq.append([(fd_nose[0] + fm_nose[0]) / 2, (fd_nose[1] + fm_nose[1]) / 2])
        elif fd_nose is not None:
            nose_seq.append([fd_nose[0], fd_nose[1]])
        elif fm_nose is not None:
            nose_seq.append([fm_nose[0], fm_nose[1]])
        else:
            nose_seq.append(None)

        if landmarks is None:
            left_seq.append(None)
            right_seq.append(None)
            pose_seq.append(None)
            norm_seq.append(None)
            iris_l_seq.append(None)
            iris_r_seq.append(None)
            ear_seq.append(np.nan)
            ineye_l_seq.append(False)
            ineye_r_seq.append(False)
            qual_seq.append(quality_flags(None, gray, W, H, sharpness=sharp))
            continue

        # 纯虹膜中心（= 瞳孔中心估计，MediaPipe landmark 468 / 473）
        iris_l = weighted(landmarks, L_IRIS_IDX, 1.0, W, H)
        iris_r = weighted(landmarks, R_IRIS_IDX, 1.0, W, H)
        iris_l_seq.append([iris_l[0], iris_l[1]])
        iris_r_seq.append([iris_r[0], iris_r[1]])

        # 主流程融合眼位（虹膜 0.5 + 眼角 0.25 + 眼睑 0.25）
        cl = weighted(landmarks, L_CORNER_IDX, 0.25, W, H)
        ll = weighted(landmarks, L_LID_IDX, 0.25, W, H)
        l_pupil = [iris_l[0] * 0.5 + cl[0] + ll[0], iris_l[1] * 0.5 + cl[1] + ll[1]]
        cr = weighted(landmarks, R_CORNER_IDX, 0.25, W, H)
        lr = weighted(landmarks, R_LID_IDX, 0.25, W, H)
        r_pupil = [iris_r[0] * 0.5 + cr[0] + lr[0], iris_r[1] * 0.5 + cr[1] + lr[1]]
        left_seq.append(l_pupil)
        right_seq.append(r_pupil)

        # 虹膜是否落在眼裂四边形内（几何校验 → 置信度分量）
        quad_l = [lm_xy(landmarks, i, W, H) for i in (L_COR[0], L_LID[0], L_COR[1], L_LID[1])]
        quad_r = [lm_xy(landmarks, i, W, H) for i in (R_COR[0], R_LID[0], R_COR[1], R_LID[1])]
        ineye_l_seq.append(point_in_quad(iris_l, quad_l))
        ineye_r_seq.append(point_in_quad(iris_r, quad_r))

        ear = (eye_aspect_ratio(landmarks, L_LID, L_COR)
               + eye_aspect_ratio(landmarks, R_LID, R_COR)) / 2
        ear_seq.append(float(ear))

        pose_seq.append(estimate_head_pose(landmarks, W, H))
        norm_seq.append(normalize_eyes(l_pupil, r_pupil, landmarks, W, H))
        qual_seq.append(quality_flags(landmarks, gray, W, H, sharpness=sharp))

    # 模糊阈值按片段自适应：不同素材的绝对锐度差好几倍（实测 p2 中位约 24、
    # p8 只有 8），固定阈值会让整段素材 100% 命中模糊、置信度被整体腰斩。
    blur_thr = blur_threshold_from(sharp_seq)
    for q, s in zip(qual_seq, sharp_seq):
        q["blur"] = bool(np.isfinite(s) and s < blur_thr)
    if verbose:
        valid = [s for s in sharp_seq if np.isfinite(s)]
        med = float(np.median(valid)) if valid else float("nan")
        print(f"      清晰度中位 {med:.2f} → 模糊阈值(自适应) {blur_thr:.2f}", flush=True)

    # 脉冲窗口：不裁剪序列，只记录窗口边界，由下游决定是否只取窗口内帧
    nose_interp = interpolate_sequence(nose_seq)
    start, end = 0, len(nose_interp)
    if trim:
        start, end = _trim_indices(nose_interp, thr_factor=trim_thr, pad=trim_pad)
        if verbose:
            print(f"      脉冲窗口: 第 {start + 1}~{end} 帧 "
                  f"（{end - start}/{len(nose_interp)} 帧在窗口内）", flush=True)

    fps = source.fps if source.is_video else fps_override
    return {
        # 完整序列（不裁剪，保留 None）
        "nose": nose_seq, "leye": left_seq, "reye": right_seq,
        "pose": pose_seq, "norm": norm_seq, "qual": qual_seq,
        "iris_l": iris_l_seq, "iris_r": iris_r_seq,
        "face_score": score_seq, "ear": ear_seq,
        "iris_in_eye_l": ineye_l_seq, "iris_in_eye_r": ineye_r_seq,
        "rates": None, "trim_start": start, "trim_end": end, "fps": fps,
        "source_kind": "extract", "source_path": source.source_path,
    }


def iter_extract_trials(sources, trim=True, trim_thr=1.5, trim_pad=20, verbose=True,
                       fps_override=None):
    """顺序遍历数据源，产出 (clip_name, trial_dict)"""
    for si, (source, path) in enumerate(sources, 1):
        if verbose:
            print(f"  [{si}/{len(sources)}]", end=" ", flush=True)
        try:
            trial = extract_clip_frames(source, trim=trim, trim_thr=trim_thr,
                                        trim_pad=trim_pad, verbose=verbose,
                                        fps_override=fps_override)
        finally:
            source.close()
        yield source.clip_name, trial


# ── 多进程：每个进程独立持有一份检测器 ─────────────────────────────
def _init_worker():
    """进程初始化：预加载检测器，避免每个片段重复付 20s 的 import 代价。

    同时把各子进程的计算线程限制为 1：mediapipe/cv2 默认会开满线程池，
    多进程并行时反而互相抢占，实测单线程/进程的总吞吐更高。
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)
    import positions_detection_improved  # noqa: F401  触发模块级模型构建


def _worker_task(task):
    """子进程任务：跑完一个片段并落盘，只把 index 行回传主进程（省 IPC）"""
    (path, trim, trim_thr, trim_pad, out_dir, eye, skip_existing, only_impulse,
     fps_override) = task
    try:
        source = FrameSource(path)
        if not source.is_valid:
            return {"__error__": f"无效数据源: {path}"}
        clip = source.clip_name
        if skip_existing and os.path.isfile(
                os.path.join(out_dir, "trials", safe_name(clip) + ".csv")):
            source.close()
            return {"__skipped__": clip}
        try:
            trial = extract_clip_frames(source, trim=trim, trim_thr=trim_thr,
                                        trim_pad=trim_pad, verbose=False,
                                        fps_override=fps_override)
        finally:
            source.close()

        identity = parse_clip_name(clip, path)
        identity["clip_name"] = clip
        try:
            identity["source_file"] = _rel(path)
        except ValueError:
            identity["source_file"] = path
        rows, n = build_table_from_extract(clip, trial, eye, only_impulse=only_impulse)
        if n == 0:
            return {"__error__": f"无有效帧: {clip}"}
        r = write_trial(rows, n, identity, out_dir, "extract", eye,
                        extra_meta={"fps_source": "video" if trial.get("fps") else "frame_index"})
        r["__produced__"] = os.path.join(out_dir, "trials", safe_name(clip) + ".csv")
        r["__clip__"] = clip
        return r
    except Exception as exc:  # 单个片段失败不拖垮整批
        import traceback
        return {"__error__": f"{path}: {exc}", "__trace__": traceback.format_exc()}


def build_table_from_extract(clip_name, trial, eye_primary, only_impulse=False):
    """提取片段 → 等长列字典（与 COLUMNS 对齐）。

    默认输出**原视频全部帧**：不抽帧、不裁剪，每一帧都写进 CSV。
    `in_impulse`（0/1）标记该帧是否落在检测到的脉冲窗口内，下游自行筛。
    only_impulse=True 时只保留窗口内帧（等价旧行为）。
    """
    total = len(trial["nose"])
    win_start = int(trial.get("trim_start", 0))
    win_end = int(trial.get("trim_end", total))
    fps = trial["fps"]
    n = total

    def seq(v, ncol=2):
        if v is None:
            return [None] * n
        return v

    nose = seq(trial["nose"])
    leye = seq(trial["leye"])
    reye = seq(trial["reye"])
    pose = seq(trial["pose"])
    norm = seq(trial["norm"])
    qual = seq(trial["qual"])
    iris_l = seq(trial["iris_l"])
    iris_r = seq(trial["iris_r"])
    face_score = np.asarray(trial["face_score"], dtype=float)
    ear = np.asarray(trial["ear"], dtype=float)
    ineye_l = np.asarray(trial["iris_in_eye_l"], dtype=bool)
    ineye_r = np.asarray(trial["iris_in_eye_r"], dtype=bool)

    ts = np.arange(n, dtype=float)
    frame_id = ts                      # 未裁剪 → 帧号即源视频全局帧号
    timestamp_s = frame_id / float(fps) if fps else np.full(n, np.nan)
    in_impulse = ((ts >= win_start) & (ts < win_end)).astype(float)

    def val(seqs, i, j):
        try:
            v = seqs[i]
            return np.nan if v is None else float(v[j])
        except (TypeError, IndexError):
            return np.nan

    def arr(seqs, j):
        return np.array([val(seqs, i, j) for i in range(n)], dtype=float)

    ok_primary = ineye_l if eye_primary == "left" else ineye_r
    ok_both = ineye_l & ineye_r

    rows = {
        "frame_id": frame_id,
        "frame_in_trial": ts,
        "timestamp_s": timestamp_s,
        "timestamp_ms": timestamp_s * 1000.0,
        "time_rel_s": ts / float(fps) if fps else np.full(n, np.nan),
        "in_impulse": in_impulse,
        "fps": np.full(n, float(fps) if fps else np.nan),
        "pupil_x": arr(iris_l if eye_primary == "left" else iris_r, 0),
        "pupil_y": arr(iris_l if eye_primary == "left" else iris_r, 1),
        "pupil_l_x": arr(iris_l, 0),
        "pupil_l_y": arr(iris_l, 1),
        "pupil_r_x": arr(iris_r, 0),
        "pupil_r_y": arr(iris_r, 1),
        "eye_l_x": arr(leye, 0), "eye_l_y": arr(leye, 1),
        "eye_r_x": arr(reye, 0), "eye_r_y": arr(reye, 1),
        "eye_norm_l_x": arr(norm, 0), "eye_norm_l_y": arr(norm, 1),
        "eye_norm_r_x": arr(norm, 2), "eye_norm_r_y": arr(norm, 3),
        "head_x": arr(nose, 0), "head_y": arr(nose, 1),
        "head_pitch_deg": arr(pose, 0), "head_roll_deg": arr(pose, 1),
        "face_score": face_score,
        "iris_in_eye_l": ineye_l.astype(float),
        "iris_in_eye_r": ineye_r.astype(float),
        "ear": ear,
    }

    missing = np.array([bool(q.get("missing", False)) if isinstance(q, dict) else True
                        for q in qual], dtype=bool)
    oof = np.array([bool(q.get("out_of_frame", False)) if isinstance(q, dict) else False
                    for q in qual], dtype=bool)
    blink = np.array([bool(q.get("blink", False)) if isinstance(q, dict) else False
                      for q in qual], dtype=bool)
    blur = np.array([bool(q.get("blur", False)) if isinstance(q, dict) else False
                     for q in qual], dtype=bool)
    rows["g_missing"] = missing
    rows["g_out_of_frame"] = oof
    rows["g_blink"] = blink
    rows["g_blur"] = blur
    rows["confidence"] = np.array([
        composite_confidence(
            face_score[i], missing[i], bool(ok_primary[i]),
            blink[i], blur[i],
        ) for i in range(n)
    ], dtype=float)

    # 头部速度/角速度：按真实 dt 的中心差分
    dt = 1.0 / float(fps) if fps else 0.0
    nose_xy = np.column_stack([_fill(rows["head_x"]), _fill(rows["head_y"])])
    nose_vel = _gradient_rate(nose_xy, dt)
    pose_xy = np.column_stack([_fill(rows["head_pitch_deg"]), _fill(rows["head_roll_deg"])])
    head_ang = _gradient_rate(pose_xy, dt)
    rows["head_vel_x"] = nose_vel[:, 0]
    rows["head_vel_y"] = nose_vel[:, 1]
    rows["head_speed"] = np.linalg.norm(nose_vel, axis=1)
    rows["head_ang_vel_pitch"] = head_ang[:, 0]
    rows["head_ang_vel_roll"] = head_ang[:, 1]

    norm_xy = np.column_stack([_fill(rows["eye_norm_l_x"]), _fill(rows["eye_norm_l_y"])])
    norm_xy_r = np.column_stack([_fill(rows["eye_norm_r_x"]), _fill(rows["eye_norm_r_y"])])
    eye_xy = np.nanmean(np.stack([norm_xy, norm_xy_r]), axis=0)
    rows["eye_norm_x"] = eye_xy[:, 0]
    rows["eye_norm_y"] = eye_xy[:, 1]
    eye_vel = _gradient_rate(eye_xy, dt)
    rows["eye_vel_x"] = eye_vel[:, 0]
    rows["eye_vel_y"] = eye_vel[:, 1]

    rows["_iris_ok_both"] = ok_both

    if only_impulse and (win_start > 0 or win_end < total):
        sl = slice(win_start, win_end)
        rows = {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in rows.items()}
        return rows, win_end - win_start
    return rows, total


# ══════════════════════════════════════════════════════════════════
# 6. 落盘
# ══════════════════════════════════════════════════════════════════
def write_trial(rows, n, identity, out_dir, mode, eye_primary, extra_meta=None):
    """写单个 impulse：CSV + NPZ。返回 index 行 dict。"""
    clip = identity["clip_name"]
    fname = safe_name(clip)
    csv_path = os.path.join(out_dir, "trials", fname + ".csv")
    npz_path = os.path.join(out_dir, "trials", fname + ".npz")

    table = {}
    for c in COLUMNS:
        if c in ("patient_id", "direction", "scc_side", "canal", "impulse_type",
                 "clip_name", "source_kind", "pupil_def"):
            continue
        v = rows.get(c)
        if v is None:
            v = np.full(n, np.nan)
        table[c] = np.asarray(v)

    # COLUMNS 之外的附加列原样保留 —— 主要是 add_smoothed_velocity.py 追加的
    # 5 个平滑速度列（head_vel_x_s / head_vel_y_s / head_speed_s / pupil_vel_x / pupil_vel_y）。
    # 这里以前只写 COLUMNS，导致 --mode derived 重算索引时会把平滑列静默抹掉。
    extra_cols = []
    for c in rows:
        if c in COLUMNS or str(c).startswith("_"):
            continue
        v = np.asarray(rows[c])
        if v.shape[:1] == (n,):        # 只接受逐帧等长的列
            table[c] = v
            extra_cols.append(c)
    cols = list(COLUMNS) + extra_cols

    pupil_def = "iris_center" if mode == "extract" else "fused_eye_pos"
    head = {
        "patient_id": identity["patient_id"],
        "patient_dir": identity.get("patient_dir"),
        "pid_conflict": identity.get("pid_conflict", 0),
        "direction": identity["direction"],
        "scc_side": identity["scc_side"],
        "canal": identity["canal"],
        "impulse_type": identity["impulse_type"],
        "trial_id": identity["trial_id"],
        "dup": identity["dup"],
        "clip_name": clip,
        "source_kind": mode,
        "pupil_def": pupil_def,
    }

    # CSV
    written = 0
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(cols) + "\n")
        for i in range(n):
            cells = []
            for c in cols:
                if c in head:
                    cells.append("" if head[c] is None else str(head[c]))
                    continue
                v = table[c][i]
                if isinstance(v, (bool, np.bool_)):
                    cells.append("1" if v else "0")
                    continue
                try:
                    fv = float(v) if v is not None else np.nan
                except (TypeError, ValueError):
                    cells.append(str(v))
                    continue
                if not np.isfinite(fv):
                    cells.append("")
                elif c in INT_COLUMNS:
                    cells.append(str(int(round(fv))))
                else:
                    cells.append(f"{fv:.6f}")
            f.write(",".join(cells) + "\n")
            written += 1

    # NPZ
    meta = dict(head)
    meta.update({
        "n_frames": int(n),
        "eye_primary": eye_primary,
        "columns": cols,
    })
    if extra_meta:
        meta.update(extra_meta)
    np.savez_compressed(
        npz_path,
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
        **{k: v for k, v in table.items()},
    )

    # index 行
    conf = table["confidence"]
    hs = table["head_speed"]
    gam = np.asarray(table["g_missing"]).astype(bool)
    gof = np.asarray(table["g_out_of_frame"]).astype(bool)
    gbl = np.asarray(table["g_blink"]).astype(bool)
    gbr = np.asarray(table["g_blur"]).astype(bool)
    n_valid = int((~gam).sum())
    any_art = gof | gbl | gbr

    # 脉冲窗口（由 in_impulse 列反推，故 derived 模式重算后依然自洽）
    in_imp = np.asarray(table["in_impulse"]).astype(float)
    fid = np.asarray(table["frame_id"]).astype(float)
    inside = np.where(in_imp >= 0.5)[0]
    if n and inside.size:
        n_impulse = int(inside.size)
        trim_start = int(fid[inside[0]])
        trim_end = int(fid[inside[-1]]) + 1
    else:
        n_impulse, trim_start, trim_end = 0, "", ""

    row = {
        **head,
        "n_frames": n,
        "n_valid_frames": n_valid,
        "n_impulse_frames": n_impulse,
        "trim_start": trim_start,
        "trim_end": trim_end,
        "duration_s": round(n / float(table["fps"][0]), 4) if np.isfinite(table["fps"][0]) else "",
        "fps": round(float(table["fps"][0]), 3) if np.isfinite(table["fps"][0]) else "",
        "mean_confidence": round(float(np.nanmean(conf)), 4) if n else "",
        "min_confidence": round(float(np.nanmin(conf)), 4) if n else "",
        "mean_face_score": round(float(np.nanmean(table["face_score"])), 4)
                           if n and np.isfinite(table["face_score"]).any() else "",
        "peak_head_speed_px_s": round(float(np.nanmax(hs)), 2) if n else "",
        "peak_head_speed_frame": int(np.nanargmax(hs)) if n and np.isfinite(hs).any() else "",
        # 均为「帧占比」0~1（不是标记个数相加，同一帧多标记只计一次）
        "art_any_ratio": round(float(any_art.mean()), 4) if n else "",
        "oof_ratio": round(float(gof.mean()), 4) if n else "",
        "blink_ratio": round(float(gbl.mean()), 4) if n else "",
        "blur_ratio": round(float(gbr.mean()), 4) if n else "",
        "source_file": identity.get("source_file", ""),
        "csv": _rel(csv_path, os.path.dirname(out_dir)),
        "npz": _rel(npz_path, os.path.dirname(out_dir)),
    }
    return row


INDEX_COLUMNS = [
    "patient_id", "patient_dir", "pid_conflict",
    "direction", "scc_side", "canal", "impulse_type",
    "trial_id", "dup", "clip_name", "source_kind", "pupil_def",
    "n_frames", "n_valid_frames", "n_impulse_frames",
    "trim_start", "trim_end", "duration_s", "fps",
    "mean_confidence", "min_confidence", "mean_face_score",
    "peak_head_speed_px_s", "peak_head_speed_frame",
    "art_any_ratio", "oof_ratio", "blink_ratio", "blur_ratio",
    "source_file", "csv", "npz",
]


def write_run_meta(out_dir, info):
    """把本次运行的参数写进 run_meta.json，便于日后追溯「这批数据是怎么来的」"""
    from datetime import datetime
    path = os.path.join(out_dir, "run_meta.json")
    history = []
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
            history = list(old.get("history", []))
            if old.get("last"):
                history.append(old["last"])
        except (OSError, ValueError):
            history = []
    info["time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"last": info, "history": history[-20:]}, f,
                  ensure_ascii=False, indent=2)
    return path


def write_index(rows, out_dir):
    # 表头 = INDEX_COLUMNS + 行里实际出现的附加列（保序），
    # 这样 add_smoothed_velocity.py 追加的 peak_head_speed_s_px_s 不会被丢掉。
    extra = []
    for r in rows:
        for c in r:
            if c not in INDEX_COLUMNS and c not in extra:
                extra.append(c)
    cols = list(INDEX_COLUMNS) + extra
    path = os.path.join(out_dir, "index.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(
                "" if r.get(c, "") is None else str(r.get(c, "")) for c in cols
            ) + "\n")
    return path


def write_all_trials(out_dir, trial_files):
    """把所有 impulse 纵向拼成一张长表（逐文件流式读写，内存占用恒定）

    表头取**第一个 trial CSV 的实际表头**，而不是模块常量 COLUMNS ——
    `add_smoothed_velocity.py` 会在末尾追加 5 列平滑速度，
    若这里仍写 COLUMNS，会出现「表头 55 列、数据 60 列」的错位。
    """
    import csv
    out = os.path.join(out_dir, "all_trials.csv")
    n_rows = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as fo:
        for k, path in enumerate(trial_files):
            with open(path, "r", encoding="utf-8-sig", newline="") as fi:
                reader = csv.reader(fi)
                header = next(reader, None)
                if k == 0:
                    fo.write(",".join(header or COLUMNS) + "\n")
                for line in reader:
                    fo.write(",".join(line) + "\n")
                    n_rows += 1
    print(f"      （长表 {n_rows} 行）")
    return out


def write_xlsx(out_dir):
    """把 index + 各 impulse 汇总成 Excel（需 openpyxl）"""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("  [跳过] 未安装 openpyxl，未生成 xlsx。可执行: pip install openpyxl")
        return None
    import csv
    xlsx = os.path.join(out_dir, "pupil_trajectory.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "index"
    with open(os.path.join(out_dir, "index.csv"), "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            ws.append(row)
    # 每个 impulse 一个工作表（Excel 上限 256 sheet 且名字<=31字符）
    files = sorted(glob.glob(os.path.join(out_dir, "trials", "*.csv")))
    for path in files[:200]:
        name = os.path.splitext(os.path.basename(path))[0][:31]
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            continue
        # xlsx 单表行数上限 1048576，这里 impulse 一般几百帧，安全
        ws2 = wb.create_sheet(name)
        for r in rows:
            ws2.append([float(c) if _is_num(c) else c for c in r])
    wb.save(xlsx)
    return xlsx


def _is_num(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


# ══════════════════════════════════════════════════════════════════
# 6b. derived 模式 —— 从已有 CSV 重算派生列（不必重跑检测）
# ══════════════════════════════════════════════════════════════════
def build_source_map():
    """片段名 → 源文件路径（只列目录，不打开视频，很快）"""
    mapping = {}
    for data_dir in (os.path.join(_ROOT, "data", "videos"),
                     os.path.join(_ROOT, "data", "photos")):
        if not os.path.isdir(data_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(data_dir):
            jpgs = [f for f in filenames if f.lower().endswith(".jpg")]
            if jpgs and not dirnames:
                mapping.setdefault(os.path.basename(dirpath.rstrip("/\\")), dirpath)
                continue
            for f in filenames:
                if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS:
                    mapping.setdefault(os.path.splitext(f)[0], os.path.join(dirpath, f))
    return mapping


def recompute_derived(out_dir, eye_primary, verbose=True, want_xlsx=False):
    """读回 trials/*.csv，重算派生列并覆写。

    重算内容：confidence（用当前公式）、patient_dir / pid_conflict（身份核对）、
    index 里的各项比例。**不重跑检测、不重算速度**——因为速度依赖原始帧序，
    已固化在 CSV 里。
    适用场景：调整置信度权重、补身份字段、重建索引，秒级完成。
    注意：NPZ 会按 CSV 重建，而 CSV 浮点写到 6 位小数，超过 6 位的精度不再保留。
    """
    import csv
    trials_dir = os.path.join(out_dir, "trials")
    files = sorted(glob.glob(os.path.join(trials_dir, "*.csv")))
    if not files:
        print(f"  [错误] 未找到任何 CSV: {trials_dir}")
        return 1

    src_map = build_source_map()

    # 保留旧 index.csv 里 INDEX_COLUMNS 之外的附加列（如 add_smoothed_velocity.py
    # 追加的 peak_head_speed_s_px_s），按 clip_name 回填 —— 否则重算索引会丢掉它们。
    extra_index, extra_index_cols = {}, []
    old_index = os.path.join(out_dir, "index.csv")
    if os.path.isfile(old_index):
        with open(old_index, "r", encoding="utf-8-sig", newline="") as f:
            rd = list(csv.reader(f))
        if rd and rd[0]:
            oh = rd[0]
            extra_index_cols = [c for c in oh if c not in INDEX_COLUMNS]
            if extra_index_cols and "clip_name" in oh:
                jc = oh.index("clip_name")
                for r_ in rd[1:]:
                    if len(r_) <= jc:
                        continue
                    extra_index[r_[jc]] = {
                        c: (r_[oh.index(c)] if oh.index(c) < len(r_) else "")
                        for c in extra_index_cols
                    }

    index_rows, produced, changed = [], [], 0
    for path in files:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows_all = list(csv.reader(f))
        if len(rows_all) < 2:
            continue
        header, body = rows_all[0], rows_all[1:]
        ci = {c: i for i, c in enumerate(header)}
        n = len(body)

        def ident(name, cast=str, default=""):
            v = body[0][ci[name]] if name in ci else ""
            if v == "":
                return default
            try:
                return cast(v)
            except (TypeError, ValueError):
                return default

        def col(name):
            """CSV 列 → float 数组（空 → NaN）"""
            out = np.full(n, np.nan)
            if name not in ci:
                return out
            j = ci[name]
            for i, r in enumerate(body):
                v = r[j]
                if v != "":
                    try:
                        out[i] = float(v)
                    except ValueError:
                        pass
            return out

        clip = ident("clip_name")
        if not clip:
            continue
        mode = ident("source_kind", str, "extract")
        dup = ident("dup", int, 0)

        # 从 CSV 还原数值列（write_trial 只认数值列，身份列另行组装）
        _IDENT = ("patient_id", "patient_dir", "pid_conflict", "direction", "scc_side",
                  "canal", "impulse_type", "clip_name", "source_kind", "pupil_def")
        table = {}
        for c in COLUMNS:
            if c in _IDENT:
                continue
            table[c] = col(c)
        # COLUMNS 之外的附加列原样带过来 —— 主要是 add_smoothed_velocity.py 追加的
        # 5 个平滑速度列。以前这里只遍历 COLUMNS，重算索引时会把这些列静默丢掉。
        for c in header:
            if c in ci and c not in table and c not in _IDENT:
                table[c] = col(c)
        # 老版本 CSV 没有 in_impulse 列（当时是裁剪后输出，全部属于脉冲窗口）
        if "in_impulse" not in ci:
            table["in_impulse"] = np.ones(n)

        # 重算 confidence
        iris_ok_l = col("iris_in_eye_l")
        iris_ok_r = col("iris_in_eye_r")
        prim = iris_ok_l if eye_primary == "left" else iris_ok_r
        table["confidence"] = np.array([
            composite_confidence(
                None if not np.isfinite(table["face_score"][i]) else table["face_score"][i],
                bool(table["g_missing"][i] >= 0.5),
                (not np.isfinite(prim[i])) or prim[i] >= 0.5,
                bool(table["g_blink"][i] >= 0.5),
                bool(table["g_blur"][i] >= 0.5),
            ) for i in range(n)
        ], dtype=float)

        # 身份核对：以源文件路径重新判定 patient_dir / pid_conflict
        src = src_map.get(clip)
        identity = parse_clip_name(clip, src)
        identity["clip_name"] = clip
        identity["dup"] = dup
        if src:
            try:
                identity["source_file"] = _rel(src)
            except ValueError:
                identity["source_file"] = src
        for key, caster in (("direction", str), ("impulse_type", str)):
            v = ident(key, str)
            if v:
                identity[key] = v
        if identity["direction"]:
            identity["scc_side"] = identity["direction"][0]
            identity["canal"] = CANAL_NAME.get(identity["direction"][1], identity.get("canal"))
        v = ident("trial_id", int, None)
        if v is not None:
            identity["trial_id"] = v

        r = write_trial(table, n, identity, out_dir, mode, eye_primary)
        for c in extra_index_cols:
            r[c] = extra_index.get(clip, {}).get(c, "")
        index_rows.append(r)
        produced.append(path)
        changed += 1
        if verbose:
            print(f"  [重算] {clip}  {n} 帧  平均置信度 {r['mean_confidence']}", flush=True)

    print(f"\n  共重算 {changed} 个 impulse")
    return _finalize(index_rows, out_dir, produced,
                     argparse.Namespace(no_all_trials=False, xlsx=want_xlsx))


# ══════════════════════════════════════════════════════════════════
# 7. 主流程
# ══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description="逐 head impulse 导出瞳孔-头部同步轨迹数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=["extract", "pkl", "auto", "derived"], default="extract",
                    help="extract=重跑检测拿真实置信度(默认) / pkl=复用已有提取结果 / "
                         "auto=片段能对上 pkl 就用 pkl / "
                         "derived=只重算派生列(置信度/身份/索引)，不再跑检测")
    ap.add_argument("--source", "-s", choices=["videos", "photos", "all"], default="videos",
                    help="数据来源 (默认: videos)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--fps", type=float, default=None,
                    help="标称帧率：图片文件夹没有帧率信息，指定后才能算时间戳与速度")
    ap.add_argument("--eye", choices=["right", "left"], default="right",
                    help="pupil_x/pupil_y 取哪只眼的瞳孔 (默认: right)")
    ap.add_argument("--file", "-f", action="append", default=None, metavar="CLIP",
                    help="只处理指定片段名（不含扩展名）。可重复指定："
                         "-f A -f B，或用 -f A,B 逗号分隔")
    ap.add_argument("--filter", default=None, help="片段名正则筛选，如 '^(LA|RA)_'")
    ap.add_argument("--patient", default=None, help="病人筛选，如 '1,2' 或 'p1'")
    ap.add_argument("--limit", "-n", type=int, default=0, help="最多处理 N 个片段 (0=全部)")
    ap.add_argument("--sample", type=int, default=0, help="随机抽 N 个片段 (0=不抽)")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")
    ap.add_argument("--workers", "-j", type=int, default=0,
                    help="extract 模式并行进程数：0=自动(min(8,核数-1))，1=串行 (默认 0)")
    # 裁剪参数（与主流程一致）
    ap.add_argument("--no-trim", dest="trim", action="store_false",
                    help="不做脉冲窗口检测（结果里 in_impulse 全为 0）")
    ap.set_defaults(trim=True)
    ap.add_argument("--only-impulse", action="store_true",
                    help="只输出脉冲窗口内的帧；默认输出**原视频全部帧**（不抽帧、不裁剪）")
    ap.add_argument("--trim-thr", type=float, default=1.5, help="脉冲速度阈值倍数 (默认 1.5)")
    ap.add_argument("--trim-pad", type=int, default=20, help="脉冲前后缓冲帧数 (默认 20)")
    # 输出开关
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="保留 (1)/(2) 重复副本；默认跳过（实测 166 个副本与基准文件逐字节相同）")
    ap.add_argument("--skip-existing", action="store_true", help="已存在的 CSV 跳过")
    ap.add_argument("--no-all-trials", action="store_true", help="不生成 all_trials.csv")
    ap.add_argument("--xlsx", action="store_true", help="额外生成 Excel 工作簿")
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(_ROOT, args.out)
    os.makedirs(os.path.join(out_dir, "trials"), exist_ok=True)

    print("=" * 70)
    print(" 逐 head impulse 瞳孔轨迹导出")
    print(f"  模式: {args.mode}   来源: {args.source}   主眼: {args.eye}")
    print(f"  输出: {out_dir}")
    print("=" * 70)

    # ── derived 模式：只重算派生列 ──────────────────────────────
    if args.mode == "derived":
        print("  从已有 CSV 重算派生列（不改动轨迹与速度）")
        write_run_meta(out_dir, {"mode": "derived", "eye": args.eye})
        return recompute_derived(out_dir, args.eye, want_xlsx=args.xlsx)

    write_run_meta(out_dir, {
        "mode": args.mode,
        "source": args.source,
        "eye_primary": args.eye,
        "only_impulse": bool(args.only_impulse),
        "detect_impulse_window": bool(args.trim),
        "trim_thr": args.trim_thr,
        "trim_pad": args.trim_pad,
        "fps_override": args.fps,
        "filter": args.filter,
        "patient": args.patient,
        "keep_duplicates": bool(args.keep_duplicates),
    })

    # ── pkl 模式 ────────────────────────────────────────────────
    if args.mode == "pkl":
        data = load_pkl_features()
        trials = list(iter_pkl_trials(data))
        if not trials:
            print("  [错误] pkl 中没有可导出的片段。请先跑 positions_detection_improved.py，"
                  "或改用 --mode extract")
            return 1
        print(f"  pkl 中共 {len(trials)} 个片段")
        index_rows, produced = [], []
        for clip, trial in trials:
            if not _keep(clip, args):
                continue
            identity = parse_clip_name(clip)
            identity["clip_name"] = clip
            rows, n = build_table_from_pkl(clip, trial, args.eye)
            if n == 0:
                print(f"  [跳过] {clip}: 无有效帧")
                continue
            r = write_trial(rows, n, identity, out_dir, "pkl", args.eye)
            index_rows.append(r)
            produced.append(os.path.join(out_dir, "trials", safe_name(clip) + ".csv"))
            print(f"  [OK] {clip}  {n} 帧  -> trials/{safe_name(clip)}.csv")
        return _finalize(index_rows, out_dir, produced, args)

    # ── extract / auto 模式 ─────────────────────────────────────
    source_dirs = SOURCE_DIRS[args.source]
    # --file 支持多次指定（action="append"）与逗号分隔（-f A,B）
    targets = None
    if args.file:
        targets = set()
        for item in args.file:
            for part in str(item).split(","):
                part = part.strip()
                if part:
                    targets.add(os.path.splitext(os.path.basename(part))[0])
    dup = {"n": 0}

    def prefilter(clip_name, path):
        """按名字先筛，避免为无关片段打开视频文件"""
        if targets is not None and clip_name not in targets:
            return False
        # (1)/(2) 是下载产生的重复副本（已验证与基准逐字节相同），默认跳过
        if not args.keep_duplicates and re.search(r"\(\d+\)$", clip_name):
            dup["n"] += 1
            return False
        return _keep(clip_name, args)

    print("  枚举数据源...")
    sources = enumerate_sources(source_dirs, keep=prefilter)
    if dup["n"]:
        print(f"  （已跳过 {dup['n']} 个重复副本，用 --keep-duplicates 可保留）")
    if not sources:
        print("  未找到有效数据源，退出。")
        return 1
    print(f"  共命中 {len(sources)} 个数据源")
    if args.sample and args.sample < len(sources):
        random.seed(args.seed)
        sources = random.sample(sources, args.sample)
    if args.limit and args.limit < len(sources):
        sources = sources[:args.limit]
    print(f"  本次处理 {len(sources)} 个片段，"
          f"共约 {sum(s.frame_count for s, _ in sources)} 帧\n")

    # ── 逐片段处理 ──────────────────────────────────────────────
    pkl_trials = {}
    if args.mode == "auto":
        pkl_trials = dict(iter_pkl_trials(load_pkl_features()))

    state = {"index_rows": [], "produced": [], "errors": [], "skipped": 0}

    def handle(clip, trial, verbose=True):
        identity = parse_clip_name(clip, trial.get("source_path"))
        identity["clip_name"] = clip
        sp = trial.get("source_path")
        if sp:
            try:
                identity["source_file"] = _rel(sp)
            except ValueError:
                identity["source_file"] = sp
        if identity["parse_status"] == "fallback" and verbose:
            print(f"      [注意] 片段名不合规，身份字段部分为空: {clip}")

        csv_path = os.path.join(out_dir, "trials", safe_name(clip) + ".csv")
        if args.skip_existing and os.path.isfile(csv_path):
            state["skipped"] += 1
            if verbose:
                print(f"      [跳过] 已存在: {os.path.basename(csv_path)}")
            return

        if args.mode == "auto" and clip in pkl_trials:
            if verbose:
                print("      [auto] 用 pkl 既有结果替换（无 face_score）")
            rows, n = build_table_from_pkl(clip, pkl_trials[clip], args.eye)
            mode_used = "pkl"
        else:
            rows, n = build_table_from_extract(clip, trial, args.eye,
                                               only_impulse=args.only_impulse)
            mode_used = "extract"

        if n == 0:
            if verbose:
                print("      [跳过] 无有效帧")
            return
        r = write_trial(rows, n, identity, out_dir, mode_used, args.eye,
                        extra_meta={"fps_source": "video" if trial.get("fps") else "frame_index"})
        state["index_rows"].append(r)
        state["produced"].append(csv_path)
        if verbose:
            print(f"      [OK] {r['n_frames']} 帧, 平均置信度 {r['mean_confidence']}, "
                  f"峰值头速 {r['peak_head_speed_px_s']} px/s", flush=True)

    workers = args.workers if args.workers > 0 else max(1, min(8, (os.cpu_count() or 1) - 1))
    use_parallel = workers > 1 and args.mode != "auto" and len(sources) > 1

    if use_parallel:
        from multiprocessing import Pool
        print(f"  并行模式: {workers} 个进程\n")
        tasks = [(path, args.trim, args.trim_thr, args.trim_pad, out_dir, args.eye,
                  args.skip_existing, args.only_impulse, args.fps) for _, path in sources]
        done = 0
        with Pool(processes=workers, initializer=_init_worker) as pool:
            for res in pool.imap_unordered(_worker_task, tasks, chunksize=1):
                done += 1
                if "__error__" in res:
                    state["errors"].append(res["__error__"])
                    print(f"  [{done}/{len(tasks)}] [错误] {res['__error__']}", flush=True)
                    if "__trace__" in res:
                        print(res["__trace__"][-800:], flush=True)
                    continue
                if "__skipped__" in res:
                    state["skipped"] += 1
                    continue
                produced_path = res.pop("__produced__", None)
                clip = res.pop("__clip__", None)
                state["index_rows"].append(res)
                if produced_path:
                    state["produced"].append(produced_path)
                print(f"  [{done}/{len(tasks)}] [OK] {clip}  {res.get('n_frames')} 帧, "
                      f"平均置信度 {res.get('mean_confidence')}, "
                      f"峰值头速 {res.get('peak_head_speed_px_s')} px/s", flush=True)
    else:
        for clip, trial in iter_extract_trials(sources, trim=args.trim,
                                               trim_thr=args.trim_thr,
                                               trim_pad=args.trim_pad,
                                               fps_override=args.fps):
            handle(clip, trial)

    if state["skipped"]:
        print(f"  跳过已存在 {state['skipped']} 个")
    if state["errors"]:
        print(f"  [警告] {len(state['errors'])} 个片段处理失败")
    return _finalize(state["index_rows"], out_dir, state["produced"], args)


def _keep(clip_name, args):
    if args.filter and not re.search(args.filter, clip_name):
        return False
    if args.patient:
        want = {p.strip().lstrip("p") for p in args.patient.split(",") if p.strip()}
        info = parse_clip_name(clip_name)
        pid = (info["patient_id"] or "").lstrip("p")
        if pid not in want:
            return False
    return True


def _finalize(index_rows, out_dir, produced, args):
    if not index_rows:
        print("\n  [警告] 没有产出任何 impulse。")
        return 1
    idx = write_index(index_rows, out_dir)
    print(f"\n  [OK] 索引: {_rel(idx)}  ({len(index_rows)} 个 impulse)")

    if not args.no_all_trials:
        allp = write_all_trials(out_dir, sorted(set(produced)))
        print(f"  [OK] 长表: {_rel(allp)}")

    if args.xlsx:
        x = write_xlsx(out_dir)
        if x:
            print(f"  [OK] Excel: {_rel(x)}")

    n_frames = sum(int(r["n_frames"]) for r in index_rows)
    by_patient = {}
    for r in index_rows:
        by_patient.setdefault(r["patient_id"], 0)
        by_patient[r["patient_id"]] += 1
    print("\n" + "=" * 70)
    print(f" 完成：{len(index_rows)} 个 head impulse，共 {n_frames} 帧")
    print(" 按病人分布: " + ", ".join(
        f"{k or '未识别'}={v}" for k, v in sorted(by_patient.items(), key=lambda x: str(x[0]))))
    print(f" 输出目录: {out_dir}")
    print("=" * 70)

    # ── 打包快照：<时间戳>_pupil/ + info.txt ────────────────────
    _make_package(out_dir, index_rows, n_frames, by_patient, args)
    return 0


def _make_package(out_dir, index_rows, n_frames, by_patient, args):
    """把本次产物复制到 <out_dir>/<时间戳>_pupil/，并写 info.txt"""
    try:
        pkg = run_package.make_package(out_dir, "pupil")
    except Exception as exc:                                    # noqa: BLE001
        print(f"  [警告] 打包失败：{exc}")
        return None

    trials_dir = os.path.join(out_dir, "trials")
    pkg_trials = os.path.join(pkg, "trials")
    os.makedirs(pkg_trials, exist_ok=True)
    for r in index_rows:
        fname = str(r.get("csv") or "")
        src = os.path.join(trials_dir, os.path.basename(fname)) if fname else ""
        if src and os.path.isfile(src):
            shutil.copy2(src, os.path.join(pkg_trials, os.path.basename(src)))
        # npz 一并带上（若生成）
        npz = str(r.get("npz") or "")
        if npz:
            npz_src = os.path.join(trials_dir, os.path.basename(npz))
            if os.path.isfile(npz_src):
                shutil.copy2(npz_src, os.path.join(pkg_trials, os.path.basename(npz)))
    for extra in ("index.csv", "all_trials.csv", "run_meta.json"):
        src = os.path.join(out_dir, extra)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(pkg, extra))

    n_clips = len(index_rows)
    run_package.write_info(
        pkg,
        "瞳孔轨迹提取 · 逐 head impulse 数据集",
        params={
            "脚本": "export_pupil_trajectory.py",
            "模式 --mode": args.mode,
            "数据源 --source": args.source,
            "主眼 --eye": args.eye,
            "impulse 数": n_clips,
            "总帧数": n_frames,
            "只留脉冲窗口 --only-impulse": "是" if args.only_impulse else "否（输出全帧）",
            "脉冲窗口检测": "是" if args.trim else "否",
            "片段筛选 --filter": args.filter or "无",
            "病人筛选 --patient": args.patient or "无",
            "随机抽样 --sample": args.sample or "否",
            "片段上限 --limit": args.limit or "否",
            "帧率覆盖 --fps": args.fps or "自动（视频读元数据 / 图片用 190）",
            "保留重复副本": "是" if args.keep_duplicates else "否",
        },
        sections=[
            ("按病人分布", {str(k or "未识别"): f"{v} 个 impulse"
                            for k, v in sorted(by_patient.items(),
                                               key=lambda x: str(x[0]))}),
            ("文件说明", [
                "trials/*.csv  : 每个 head impulse 一个文件（逐帧一行）",
                "index.csv     : 全部 impulse 的汇总索引",
                "all_trials.csv: 合并长表（便于一次性读入分析）",
                "run_meta.json : 运行参数与历史记录",
            ]),
            ("关键列", [
                "身份  : patient_id, direction, trial_id, clip_name",
                "时间  : frame_id, frame_in_trial, timestamp_s, timestamp_ms, time_rel_s",
                "瞳孔  : pupil_x, pupil_y（--eye 指定的主眼）",
                "      : pupil_l_x/y, pupil_r_x/y（双眼分别）",
                "置信度: confidence（综合），face_score, iris_in_eye_l/r, ear",
                "质量  : g_missing, g_out_of_frame, g_blink, g_blur",
                "头部  : head_x, head_y, head_pitch_deg, head_roll_deg",
                "头速度: head_vel_x, head_vel_y, head_speed（px/s，与瞳孔时间同步）",
                "眼速度: eye_vel_x, eye_vel_y（归一化眼位速度，无量纲/s）",
            ]),
        ],
        extra=[
            f"最新数据同时存放在（供下游脚本直接读取）: {out_dir}",
            "置信度 composite_confidence = 基础分 × 虹膜可用 × 睁眼 × 清晰度",
        ],
    )
    print(f" 打包快照: {_rel(pkg)}  ({n_clips} 个 impulse)")
    return pkg


if __name__ == "__main__":
    sys.exit(main())
