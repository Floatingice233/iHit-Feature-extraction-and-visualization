# -*- coding: utf-8 -*-
"""
几何特征：把 MediaPipe 关键点换算成「度」，供诊断图使用。

为什么需要它
------------
统一特征格式（left_eye/right_eye/head 三个 CSV）只存 3 个点的像素坐标，
**不足以做临床级诊断**：算 VOR 增益需要

    gain = (眼残差px / 头转角deg) × mm_per_px / R_eye × 180/π

其中
  · 头转角(度)  ← 3D 头姿 solvePnP（18 个关键点）
  · mm_per_px   ← 多标尺自标定（虹膜直径 11.7mm 等解剖先验）

两者都需要完整面部关键点，所以单独产出一个几何文件。

复用已有实现
------------
本模块**不重复造轮子**，直接复用 `works/paper2-feature-viz/code/` 里
第一篇论文已验证过的实现：
  · `head_pose_3d.py`  —— 18 点规范人脸模型 + solvePnP（重投影中位 28px）
  · `pixel_to_angle.py`—— 多标尺自标定 + 眼在眶内转角
  · `nose_features.py` —— 标尺测量
该目录是论文工作区，路径通过 `_CODE_DIR` 注入 sys.path。

输出（每片段一行 × 每帧）
------------------------
    results/features/<source>/geometry/head_pose.csv
        clip_name, frame_id, yaw_deg, pitch_deg, roll_deg, reproj_rmse, ok
    results/features/<source>/geometry/calibration.csv
        clip_name, mm_per_px, rel_spread, n_scales, frontal_frame
"""

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
# 几何模块的搜索路径（按顺序）：
#   1. <项目>/lib/          —— 独立分发包里的位置（优先）
#   2. <项目>/works/paper2-feature-viz/code/  —— 原开发仓库里的位置
_CODE_CANDIDATES = [
    os.path.join(_ROOT, "lib"),
    os.path.join(_ROOT, "works", "paper2-feature-viz", "code"),
]
_CODE_DIR = next((p for p in _CODE_CANDIDATES if os.path.isdir(p)),
                 _CODE_CANDIDATES[0])

# 关键点最大编号（MediaPipe FaceMesh 含虹膜共 478 点）
_N_LM = 478


def _ensure_code_dir():
    """把几何模块目录加进 sys.path（幂等）"""
    if _CODE_DIR not in sys.path:
        sys.path.insert(0, _CODE_DIR)


def _ensure_model():
    """首次进入几何计算时自动启用标定人脸模型（幂等）。

    环境变量 GEOM_MODEL=manual 可强制退回手工 18 点模型，用于 A/B 对比。
    """
    if _CALIB_APPLIED is None and os.environ.get("GEOM_MODEL", "").lower() != "manual":
        use_calibrated_face_model(enabled=True)


# ── 3D 人脸模型：默认用手工 18 点，可选标定模型 ────────────────────
# 手工模型的 z 深度比例与真实人脸不符，实测重投影误差 26–28 px；
# `calibrate_face_model.py` 迭代标定后的模型重投影降到 2.5–4.6 px。
# 换模型后**姿态幅度会显著变化**（水平管 yaw 幅 61°→21°），
# 这是修正了深度尺度失真，不是数据退化。
_CALIB_MODEL_PATHS = [
    os.path.join(_ROOT, "lib", "face-model-calibrated.json"),
    os.path.join(_ROOT, "works", "paper2-feature-viz", "results",
                 "face-model-calibrated.json"),
]
_CALIB_APPLIED = None       # None=未尝试；False=未启用/未找到；dict=已启用


def use_calibrated_face_model(enabled=True, path=None, back=10.0, verbose=False):
    """启用/停用标定人脸模型。返回实际状态 dict（未启用时为空 dict）。

    enabled=False 时恢复到模块原始的 POSE_OBJ / EYE_CENTER_3D，
    便于在同一进程内做 A/B 对比。
    """
    global _CALIB_APPLIED
    _ensure_code_dir()
    import head_pose_3d as HP

    # 眼球旋转中心的 3D 位置：默认沿用「眼角中点推导」（与已验证口径一致）。
    # A/B 结论：改用解剖值 (±30,-5,-12) 后三平面幅度比极差 1.01→1.04（未改善），
    # 且把水平管斜率从 0.94 压倒 0.26，故不作为默认。
    # 环境变量 GEOM_EYE_CENTER=anat 可切到解剖值，仅供后续对比实验。
    _use_anat = os.environ.get("GEOM_EYE_CENTER", "calib").strip().lower() == "anat"

    if not enabled:
        if _CALIB_APPLIED is not None and hasattr(HP, "_ORIG_MODEL"):
            HP.POSE_OBJ, HP.EYE_CENTER_3D = HP._ORIG_MODEL
        _CALIB_APPLIED = False
        return {}

    if not hasattr(HP, "_ORIG_MODEL"):          # 首次停用/复原用的快照
        HP._ORIG_MODEL = (HP.POSE_OBJ.copy(), dict(HP.EYE_CENTER_3D))

    cand = [path] if path else _CALIB_MODEL_PATHS
    for p in cand:
        if p and os.path.exists(p):
            HP.load_calibrated_model(p, back=back)
            if _use_anat:
                HP.EYE_CENTER_3D = {"left": (-30.0, -5.0, -12.0),
                                    "right": (30.0, -5.0, -12.0)}
            info = {"path": p, "n_points": len(HP.POSE_OBJ),
                    "eye_center": dict(HP.EYE_CENTER_3D)}
            _CALIB_APPLIED = info
            if verbose:
                print(f"[geometry] 已启用标定人脸模型：{p}")
            return info
    _CALIB_APPLIED = False
    if verbose:
        print("[geometry] 未找到标定模型 JSON，继续用手工 18 点模型")
    return {}


def build_landmark_seq(det, t, W, H, ids):
    """把 {lm_id: (T,2)} 的第 t 帧还原成「按 id 索引的坐标序列」。

    `head_pose_3d._lm_xy` / `nose_features.measure_scales` 都按
    `seq[lm_id] -> [x_px, y_px]` 取值，所以这里造一个长度 478 的列表，
    只有 ids 里的点被填上，其余为 NaN（下游会做 isfinite 检查）。
    """
    seq = [[np.nan, np.nan] for _ in range(_N_LM)]
    for i in ids:
        arr = det.get(i)
        if arr is None:
            continue
        seq[i] = [float(arr[t, 0]), float(arr[t, 1])]
    return seq


def compute_head_pose(det, W, H, ids, smooth_win=9, return_rt=False):
    """逐帧 3D 头姿 -> (yaw, pitch, roll, reproj_rmse, ok)，各为 (T,) 数组。

    与 `head_pose_3d.solve_head_pose` 同口径：先对关键点做时序平滑再去解 PnP
    （逐帧独立解会抖，论文里已验证平滑后相对趋势自洽）。
    return_rt=True 时额外返回 (Rs, ts)：每帧 solvePnP 的 3x3 旋转与 3 维平移
    （失败帧为 NaN），供 3D 正脸/透视校正复用同一套头姿。
    """
    _ensure_code_dir()
    _ensure_model()
    import head_pose_3d as HP

    T = len(next(iter(det.values())))
    yaw = np.full(T, np.nan); pitch = np.full(T, np.nan)
    roll = np.full(T, np.nan); rmse = np.full(T, np.nan)
    ok = np.zeros(T, dtype=int)
    Rs = np.full((T, 3, 3), np.nan); ts = np.full((T, 3), np.nan)

    # 先平滑（仅对已知点），减少逐帧 PnP 抖动
    sm = {i: _smooth(det[i], smooth_win) for i in ids if i in det}

    for t in range(T):
        seq = build_landmark_seq(sm, t, W, H, ids)
        r = HP.solve_head_pose(seq, W, H)
        if r.get("ok"):
            yaw[t] = r["yaw"]; pitch[t] = r["pitch"]; roll[t] = r["roll"]
            rmse[t] = r["reproj_rmse"]; ok[t] = 1
            Rs[t] = r["R"]; ts[t] = r["t"]
    if return_rt:
        return yaw, pitch, roll, rmse, ok, Rs, ts
    return yaw, pitch, roll, rmse, ok


def _smooth(arr, win):
    """滑动平均（edge padding，保长度）；NaN 不参与"""
    a = np.asarray(arr, float)
    if win <= 1 or len(a) == 0:
        return a
    k = win // 2
    pad = np.pad(a, ((k, k), (0, 0)), mode="edge")
    out = np.empty_like(a)
    for c in range(a.shape[1]):
        out[:, c] = np.convolve(pad[:, c], np.ones(win) / win, mode="valid")
    return out


def compute_head_angle_lever(det, W, H, ids, smooth_win=9, depth_ratio=0.8):
    """鼻尖杠杆臂估计的头转角（度）—— **比 solvePnP 裸欧拉角稳健得多**。

    原理（`nose_features.head_frame` + `yaw_from_nose_lever`）：
      以内眼角中点为原点、内眼角距为单位长度建头固定 2D 坐标系；
      鼻尖相对眼线的归一化偏移 u 与头转角 θ 满足 Δu = (鼻深/内眼角距)·sinθ。
      归一化后**尺度不变**（photos/videos 通用），也**不需要 mm_per_px**。

    为什么不用 solvePnP 的 yaw：实测该 yaw 系统性膨胀（448 片段幅度中位 62.9°，
    而 vHIT 脉冲应 15–30°），因为单目 solvePnP 在斜视视角下 yaw 极不稳定，
    且存在解歧义（翻转）。杠杆臂估计只用 3 组稳定关键点，稳健得多。

    返回 dict：{"yaw_deg": (T,), "pitch_deg": (T,)}
    """
    _ensure_code_dir()
    _ensure_model()
    import nose_features as NF

    T = len(next(iter(det.values())))
    sm = {i: _smooth(det[i], smooth_win) for i in ids if i in det}

    yaw = np.full(T, np.nan); pitch = np.full(T, np.nan)
    for t in range(T):
        seq = build_landmark_seq(sm, t, W, H, ids)
        try:
            u = NF.nose_offset_normalized(seq, W, H)
            v = NF.nose_offset_normalized_v(seq, W, H)
        except Exception:                                    # noqa: BLE001
            continue
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        yaw[t] = NF.yaw_from_nose_lever(u, 0.0, depth_ratio)
        pitch[t] = NF.pitch_from_nose_lever(v, 0.0, depth_ratio)

    # 以中位为基准归零（绝对偏移无意义，只看相对变化）
    for arr in (yaw, pitch):
        fin = np.isfinite(arr)
        if fin.sum() > 10:
            arr -= np.nanmedian(arr)
    return {"yaw_deg": yaw, "pitch_deg": pitch}


def compute_calibration(det, W, H, ids, n_probe=0):
    """多标尺自标定 -> (mm_per_px, rel_spread, n_scales, frontal_frame)。

    按「外眼角间距最大」挑最接近正面的帧（眼角标尺会被 yaw 透视缩短）。

    n_probe=0（默认）→ 搜索**全段**；n_probe>0 → 只搜前 n_probe 帧（旧行为）。
    为什么要搜全段：vHIT 片段常从甩头起始处开始，前 15 帧（约 80 ms）正好
    处于偏转过程，实测 91% 的片段在前 15 帧里找不到 |yaw|<20° 的帧，
    标定用歪脸帧会让 mm_per_px 与 yaw 强相关（r=0.61），进而偏置增益。
    """
    _ensure_code_dir()
    _ensure_model()
    import pixel_to_angle as PA

    T = len(next(iter(det.values())))
    probe = T if n_probe <= 0 else min(n_probe, T)
    seqs = [build_landmark_seq(det, t, W, H, ids) for t in range(probe)]
    try:
        cal = PA.clip_calibration(seqs, W, H)
    except Exception:                                        # noqa: BLE001
        cal = None
    if not cal:
        return None
    return {
        "mm_per_px": float(cal.get("mm_per_px", np.nan)),
        "rel_spread": float(cal.get("rel_spread", np.nan)),
        "n_scales": int(cal.get("n_scales", 0)),
        "frontal_frame": int(cal.get("frame", -1)),
    }


# 眼球半径（旋转中心 → 瞳孔平面的等效距离，mm）
R_EYE_MM = 12.5


def compute_eye_angles(det, W, H, ids, mm_per_px, calib_rel_spread=None,
                       smooth_win=9):
    """眼在眶内转角（度）—— VOR 增益的分子。

    做法与项目已验证的 `analyze_with_3d_head_pose.py` 一致：
      1. **平滑关键点**（必须，否则残差被逐帧噪声淹没）
      2. `head_pose_3d.eye_residual` 求「实测瞳孔 − 刚性固连预期」的像素残差
         —— 该残差按构造消掉头转动耦合，是 VOR 信号的主体
      3. px → 度用**线性换算**，不用 arcsin：

             θ_eye ≈ res_px × mm_per_px / R_eye × 180/π

     ⚠️ 为什么不用 arcsin：残差峰值可达 50px，换算后远超 R_eye，
     `arcsin` 会饱和到 ±90°（实测残差被整段钉在 −90，信号完全失效）。
     线性换算对**斜率**（=增益）无偏，且不会截断，与已验证口径一致。

    返回 dict：{side: {"deg_x","deg_y","res_x","res_y","sigma_deg"}}
    """
    _ensure_code_dir()
    _ensure_model()
    import head_pose_3d as HP

    T = len(next(iter(det.values())))
    sm = {i: _smooth(det[i], smooth_win) for i in ids if i in det}
    k_lin = mm_per_px / R_EYE_MM * (180.0 / np.pi)     # px → 度

    # 参考帧：全段挑「头姿最正」的可解帧（|yaw|+|pitch| 最小）。
    # 不能取「前 30 帧第一个可用帧」—— vHIT 片段常从甩头起始处开始，
    # 首帧往往已偏转 20–75°，参考帧本身歪会导致瞳孔 3D 反投影错位，
    # 使整段残差带固定偏置、左右眼幅度不对称。
    _cand = []
    for t in range(T):
        seq = build_landmark_seq(sm, t, W, H, ids)
        _p = HP.solve_head_pose(seq, W, H)
        if _p.get("ok"):
            _cand.append((abs(_p["yaw"]) + abs(_p["pitch"]), t))
    _ref_t = sorted(_cand)[0][1] if _cand else 0

    out = {}
    for side in ("left", "right"):
        seq = build_landmark_seq(sm, _ref_t, W, H, ids)
        r = HP.build_reference(seq, W, H, side=side)
        ref = r if r.get("ok") else None
        if ref is None:
            out[side] = None
            continue

        rx = np.full(T, np.nan); ry = np.full(T, np.nan)
        for t in range(T):
            seq = build_landmark_seq(sm, t, W, H, ids)
            r = HP.eye_residual(seq, ref, W, H, side=side)
            if r.get("ok"):
                rx[t] = r["res_x"]; ry[t] = r["res_y"]

        out[side] = {
            "res_x": rx, "res_y": ry,
            "deg_x": rx * k_lin, "deg_y": ry * k_lin,
            "sigma_deg": np.full(T, np.nan),
        }
    return out
