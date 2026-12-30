"""
像素 → 毫米 → 角度：把 B5 的多标尺自标定接到眼动/头动上。

这是第一篇论文「像素-角度转换」的公共地基，眼、鼻两侧共用同一套标定。

关键先验（成人均值，均为**人群统计量**，非个体测量）：
  · 虹膜水平直径 11.7 mm      （SD ≈ 0.5 mm，人群变异最小 → 权重最高）
  · 瞳距 63.0 mm              （SD ≈ 3 mm）
  · 内眼角距 31.0 mm
  · 外眼角距 88.0 mm
  · 鼻翼距 35.0 mm
  · 眼球半径 12.0 mm          （用于像素位移 → 眼球转角）
  · 鼻尖相对眼线的前后距离 25.0 mm（用于 yaw 杠杆臂）

角度换算用小角度/球面几何：
  · 眼球转角  θ = arcsin(Δs / R_eye)，Δs = 瞳孔在眶内位移（mm）
    —— 比小角度近似 θ ≈ Δs/R 更准，且在 Δs 大时不会发散
  · 头转角由 B2 的两路 yaw 估计给出（不在这里做）
"""

import numpy as np

from nose_features import measure_scales, calibrate_mm_per_px, pick_frontal_frame

EYE_RADIUS_MM = 12.0
NOSE_DEPTH_MM = 25.0
INNER_CANTHAL_MM = 31.0


def clip_calibration(landmarks_seq, W, H, frontal_frame=None):
    """按片段算 mm/px。自动挑最接近正面的帧（眼角标尺会被 yaw 透视缩短）。

    返回 dict：mm_per_px / rel_spread / n_scales / frame / per_scale
    """
    if frontal_frame is None:
        frontal_frame = pick_frontal_frame(landmarks_seq, W, H)
    if frontal_frame is None or landmarks_seq[frontal_frame] is None:
        return None
    cal = calibrate_mm_per_px(measure_scales(landmarks_seq[frontal_frame], W, H))
    if cal is None:
        return None
    cal["frame"] = int(frontal_frame)
    return cal


def px_to_mm(d_px, mm_per_px):
    return np.asarray(d_px, dtype=float) * float(mm_per_px)


def mm_to_eye_deg(d_mm, eye_radius_mm=EYE_RADIUS_MM):
    """眼球在眶内位移（mm）→ 眼球转角（度）。θ = arcsin(Δs / R)。"""
    x = np.asarray(d_mm, dtype=float) / float(eye_radius_mm)
    return np.degrees(np.arcsin(np.clip(x, -1.0, 1.0)))


def px_to_eye_deg(d_px, mm_per_px, eye_radius_mm=EYE_RADIUS_MM):
    return mm_to_eye_deg(px_to_mm(d_px, mm_per_px), eye_radius_mm)


def deg_uncertainty_from_mm(d_mm, sigma_mm, eye_radius_mm=EYE_RADIUS_MM):
    """误差传播：σ_θ = σ_Δs / (R·cos θ)。θ→90° 时发散，故设 85° 上限。"""
    d_mm = np.asarray(d_mm, dtype=float)
    x = np.clip(d_mm / float(eye_radius_mm), -np.sin(np.radians(85)),
                np.sin(np.radians(85)))
    ct = np.sqrt(1.0 - x ** 2)
    return np.degrees(np.asarray(sigma_mm, float) / (float(eye_radius_mm) * np.maximum(ct, 1e-3)))


def eye_in_orbit_deg(eye_seq, mm_per_px, side_axis="x", eye_radius_mm=EYE_RADIUS_MM,
                     calib_rel_spread=None):
    """把 v2 的眼部序列（extract_eye_sequence 的输出）转成「眼球转角（度）+ 不确定度」。

    眼在眶内位移 = (px − fx, py − fy)，它天然扣掉了头动。
    返回 dict：deg / deg_sigma / d_px / d_mm / ok（逐帧数组）

    deg_sigma 合并三项：
      ① 检测不确定度 σ（px）经 mm/px 与 arcsin 传播
      ② 标定本身的不确定度（calib_rel_spread，来自 B5 五把标尺的离散度）
      ③ 眼球半径的人群变异（按 0.5 mm，约 4%）
    """
    d_px, sig_px, ok = [], [], []
    for r in eye_seq:
        if r.get("px") is None or r.get("fx") is None:
            d_px.append(np.nan); sig_px.append(np.nan); ok.append(False); continue
        axis = 0 if side_axis == "x" else 1
        a = r["px"] if axis == 0 else r["py"]
        b = r["fx"] if axis == 0 else r["fy"]
        d_px.append(a - b)
        sig_px.append(r.get("sigma") if r.get("sigma") else np.nan)
        ok.append(bool(r.get("ok")))
    d_px = np.array(d_px, float)
    sig_px = np.array(sig_px, float)
    d_mm = px_to_mm(d_px, mm_per_px)
    deg = mm_to_eye_deg(d_mm, eye_radius_mm)

    sigma_mm = px_to_mm(sig_px, mm_per_px)
    s1 = deg_uncertainty_from_mm(d_mm, sigma_mm, eye_radius_mm)
    rs = float(calib_rel_spread) if calib_rel_spread else 0.0
    s2 = np.abs(deg) * rs                                  # 标定的比例误差
    s3 = np.abs(deg) * (0.5 / eye_radius_mm)               # 眼球半径人群变异
    deg_sigma = np.sqrt(np.nan_to_num(s1) ** 2 + s2 ** 2 + s3 ** 2)
    return {"deg": deg, "deg_sigma": deg_sigma, "d_px": d_px, "d_mm": d_mm,
            "sigma_px": sig_px, "ok": np.array(ok, bool),
            "mm_per_px": float(mm_per_px), "eye_radius_mm": float(eye_radius_mm)}


def yaw_depth_ratio(mm_per_px=None):
    """yaw 杠杆臂的**无量纲**比例：鼻深 / 内眼角距 = 25 / 31 ≈ 0.8。

    因为两个长度用同一尺度换算，mm_per_px 约掉了 —— 所以这个比例与像素尺度无关，
    photos / videos 通用。（早期版本误把「鼻尖横向偏移」当深度，导致 yaw 完全失效。）
    """
    return NOSE_DEPTH_MM / INNER_CANTHAL_MM


def summarize_deg(res):
    """给出便于写进论文/报告的角度摘要。"""
    d = res["deg"][res["ok"]]
    s = res["deg_sigma"][res["ok"]]
    if d.size == 0:
        return {}
    return {
        "range_deg": float(np.nanmax(d) - np.nanmin(d)),
        "abs_max_deg": float(np.nanmax(np.abs(d))),
        "median_abs_deg": float(np.nanmedian(np.abs(d))),
        "median_sigma_deg": float(np.nanmedian(s)),
        "mm_per_px": res["mm_per_px"],
        "px_per_deg_at_zero": float(np.radians(1.0) * res["eye_radius_mm"] / res["mm_per_px"]),
    }
