# -*- coding: utf-8 -*-
"""独立 vHIT 分析模块（不依赖金标准数据即可运行）。

设计原则
--------
1. **独立运行**：给定一段视频 + 半规管方向，直接输出头动学、眼动学、增益。
   运行期不读取任何商用设备数据。
2. **标定可选**：`CALIBRATION` 是一组可以从金标准一次性拟合的常数；
   缺失（None）时按原始几何输出，并标注「未标定」。
3. **诚实降级**：眼动信号质量不足时输出 `gain=None` + 原因，
   绝不返回一个看似正常的数字。

当前版本实测限制（务必知晓）
--------------------------
病例21 对照结果显示：
  · 头动学准确（头幅 18.2° vs 金标准 16.0°；逐方向相关 r=+0.32）
  · 眼动学尚不可靠：眶内位移与金标准眼转角 r=−0.40（**负相关**），
    水平方向高估（LL 7.5% vs 应 4.3°）、垂直方向低估（LA 3.9% vs 应 12.9°）
  · 因此 gain 在默认配置下会被质量门限拒绝，输出 None 并说明原因。

用法
----
    python vor_standalone.py --video "data/videos/21/RL_positive/RL_positive_p21_10.mp4"
    python vor_standalone.py --video X.mp4 --json out.json --plot out.png
"""
import argparse
import json
import os
import sys

import numpy as np

# ── 标定常数（可从金标准一次性拟合；None = 未标定，按原始几何输出）──
CALIBRATION = {
    "version": "v0-unc.none",
    "r_eye_mm": 12.5,        # 眼球等效半径
    "gain_scale": None,      # 位置增益校正系数；None=未标定
    "gain_offset": 0.0,
    "note": ("病例21 金标准对照：比值 0.37–3.09 且与真值负相关，"
             "不存在可靠单常数；故留空，等待更好的眼动测量。"),
}

# ── 平面相关的增益校正（**暂定，仅由病例21 标定**）──
# 推导：按方向取金标准均值后，我方/金标准比值呈现明显分层
#   LARP（初始 yaw ≈ −40°）：LA 1.03、RP 0.89  → 均值 1.04
#   LAT （初始 yaw ≈   0°）：LL 2.77、RL 2.41  → 均值 2.59
#   RALP（初始 yaw ≈ +39°）：LP 3.49、RA 2.05  → 均值 2.77
# 故校正系数取「金标准/我方」= 1/比值。
# ⚠️ 仅 1 个病人 6 个方向推得，尚未留出验证；机制未解释。
#    PLANE_CALIBRATION_ENABLED=False 可关闭，输出原始几何值。
PLANE_CALIBRATION = {
    "LARP": 1.0 / 1.04,
    "LAT": 1.0 / 2.59,
    "RALP": 1.0 / 2.77,
}
# ⚠️ 默认**关闭**（2026-12-14 改）。依据：304 段 / 24 格（病人×方向）全量对照 ——
#   三平面常数： ratios 0.49、MAE 0.319、r 0.44
#   原始几何  ： ratios 1.03、MAE 0.217、r 0.38
# 即该系数把「本来就居中」的幅度压低了一半（比值 1.03→0.49），
# MAE 反而恶化 47%；r 那 0.06 的涨幅是三个簇带来的假相关（换子集重拟即消失，r→−0.12）。
# 当初拟合时每平面仅 1–2 段（仅病例21），把小样本波动当成了系统偏差。
# 若要绝对增益，正确路线是**每例一次标定**（留一方向验证 r=0.48、MAE 0.247），
# 而不是按平面套常数。详见 materials/notes/研究现状.md。
PLANE_CALIBRATION_ENABLED = False
PLANE_YAW_THR = 20.0         # |初始 yaw| 超过此值判为 LARP/RALP

# 质量门限
MIN_TRACK_SUCCESS = 0.60     # 眼角+虹膜可用帧比例
MIN_SIGNAL_PCT = 0.8         # 眶内位移至少达到的百分比（低于此视为测不到）
MAX_PLAUSIBLE_PCT = 20.0     # 超过此值视为误检（眼球物理上限约 15%）


def _load_video_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    frames, fps = [], 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if len(frames) == 1:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames.append(fr)
    cap.release()
    if not frames:
        return None, 0.0
    if fps <= 1:
        fps = 190.0
    return frames, fps


def _landmarks(frames):
    """MediaPipe 关键点（头姿 18 点 + 眼角 + 虹膜）。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "works", "paper2-feature-viz", "code"))
    from extract_features import GEOM_LANDMARKS, _mp_detect_all
    det = _mp_detect_all(frames, extra_ids=sorted(GEOM_LANDMARKS))
    return det, GEOM_LANDMARKS


def _orbit_trajectory(det, side):
    """由内存关键点直接算眶内轨迹（不依赖任何预处理产物）。

    原点 = 内外眼角中点；尺度 = 眼角距。
    返回 (px, py, span_x, span_y, n_ok, n_all)，单位 = 眼角距百分比。
    """
    from extract_features import (CORNER_TAGS, PATIENT_LEFT_LM,
                                  PATIENT_RIGHT_LM)
    iris_id = PATIENT_LEFT_LM if side == "l" else PATIENT_RIGHT_LM
    tag2id = {v: k for k, v in CORNER_TAGS.items()}
    try:
        out_id, in_id = tag2id[f"{side}_out"], tag2id[f"{side}_in"]
        iris = np.asarray(det[iris_id], float)
        out = np.asarray(det[out_id], float)
        inn = np.asarray(det[in_id], float)
    except KeyError:
        return None
    n = min(len(iris), len(out), len(inn))
    if n < 20:
        return None
    iris, out, inn = iris[:n], out[:n], inn[:n]
    # 关键点平滑（与主流程 smooth_win=9 一致），压掉逐帧抖动
    def _sm(a, win=9):
        k = win // 2
        pad = np.pad(a, ((k, k), (0, 0)), mode="edge")
        return np.stack([np.median(pad[i:i + win], axis=0)
                         for i in range(len(a))])
    iris, out, inn = _sm(iris), _sm(out), _sm(inn)
    mid = (out + inn) / 2.0
    L = np.hypot(*(out - inn).T)
    ok = np.isfinite(L) & (L > 5)
    if ok.sum() < 20:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        px = (iris[:, 0] - mid[:, 0]) / L * 100.0
        py = -(iris[:, 1] - mid[:, 1]) / L * 100.0     # 上为正
    px[~ok] = np.nan
    py[~ok] = np.nan
    fin = np.isfinite(px) & np.isfinite(py)
    if fin.sum() < 20:
        return None
    sx = float(np.nanmax(px[fin]) - np.nanmin(px[fin]))
    sy = float(np.nanmax(py[fin]) - np.nanmin(py[fin]))
    return px, py, sx, sy, int(fin.sum()), n


def analyze(video, canal=None, calib=None, verbose=True):
    """独立分析一段 vHIT 视频。

    返回 dict；失败时返回 {'ok': False, 'reason': ...}
    """
    calib = dict(CALIBRATION, **(calib or {}))
    if canal is None:
        base = os.path.basename(video)
        canal = base.split("_")[0].upper() if "_" in base else "RL"

    frames, fps = _load_video_frames(video)
    if frames is None:
        return {"ok": False, "reason": "无法读取视频"}
    H, W = frames[0].shape[:2]

    det, GIDS = _landmarks(frames)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import geometry_features as GF
    import head_pose_3d as HP
    GF.use_calibrated_face_model(enabled=True)

    # ── 头动学 ──
    yaw, pitch, roll, rmse, ok = GF.compute_head_pose(det, W, H, GIDS)
    axis = "yaw" if canal in ("LL", "RL") else "pitch"
    th = np.asarray(yaw if axis == "yaw" else pitch, float)
    n = len(th)
    base = max(5, n // 10)
    th0 = float(np.nanmedian(th[:base]))
    th_d = th - th0
    amp = float(np.nanmax(th_d) - np.nanmin(th_d))
    vh = np.gradient(th_d) * fps
    peak_v = float(np.nanmax(np.abs(vh)))

    # 初始朝向 → 判定测试平面（LARP / RALP / LAT）
    yaw_arr = np.asarray(yaw, float)
    n0 = max(5, n // 10)
    yaw_init = float(np.nanmedian(yaw_arr[:n0]))
    # 平面**以半规管方向为准**，yaw 只作兜底：LL/RL 必属 LAT，
    # 与初始朝向无关。只用 yaw 阈值会把「初始偏转 >20°」的水平管片段
    # 误判成 LARP/RALP，从而套上错误的平面系数与符号。
    _CANAL_PLANE = {"LA": "LARP", "RP": "LARP",
                    "RA": "RALP", "LP": "RALP",
                    "LL": "LAT", "RL": "LAT"}
    plane = _CANAL_PLANE.get(str(canal).upper())
    if plane is None:
        if yaw_init <= -PLANE_YAW_THR:
            plane = "LARP"
        elif yaw_init >= PLANE_YAW_THR:
            plane = "RALP"
        else:
            plane = "LAT"

    # ── 眼动学（眼眶归一化，全部由内存关键点算）──
    side = "l" if canal[0].upper() == "L" else "r"
    tj = _orbit_trajectory(det, side)
    eye = {"ok": False, "reason": "无眼角/虹膜数据"}
    if tj is not None:
        px, py, spx, spy, n_ok, n_all = tj
        col = 0 if axis == "yaw" else 1
        d_pct = float(spx if col == 0 else spy)
        succ = float(n_ok) / max(1, n_all)
        eye = {"ok": True, "span_pct": d_pct, "span_x_pct": spx,
               "span_y_pct": spy, "track_success": succ, "side": side,
               "n_frames": int(n_all)}

    # ── 增益 ──
    gain_pos = None
    gain_raw = None
    flags = []
    if eye.get("ok"):
        d = eye["span_pct"]
        if eye["track_success"] < MIN_TRACK_SUCCESS:
            flags.append(f"追踪成功率 {eye['track_success']:.0%} "
                         f"< {MIN_TRACK_SUCCESS:.0%}")
        if d > MAX_PLAUSIBLE_PCT:
            flags.append(f"眶内位移 {d:.1f}% 超过物理上限 "
                         f"{MAX_PLAUSIBLE_PCT:.0f}%，判为误检")
        if d < MIN_SIGNAL_PCT:
            flags.append(f"眶内位移 {d:.2f}% 低于可测下限 "
                         f"{MIN_SIGNAL_PCT:.1f}%")
        if not flags and amp > 3:
            # 位移% → mm → 眼转角
            d_mm = d / 100.0 * 30.0            # 眼角距按 30mm
            d_mm = min(d_mm, calib["r_eye_mm"] * 0.999)
            theta = float(np.degrees(np.arcsin(d_mm / calib["r_eye_mm"])))
            g = theta / amp
            gain_raw = g
            # 平面校正（暂定，见 PLANE_CALIBRATION 注释）
            _pc = (PLANE_CALIBRATION.get(plane, 1.0)
                   if PLANE_CALIBRATION_ENABLED else 1.0)
            g = g * _pc
            if calib.get("gain_scale") is not None:
                g = g * float(calib["gain_scale"]) + float(
                    calib.get("gain_offset") or 0.0)
            gain_pos = g
        else:
            flags.append("眼动信号未通过质量门限，不输出增益")
    if PLANE_CALIBRATION_ENABLED:
        flags.append(f"增益已按 {plane} 平面校正 ×"
                     f"{PLANE_CALIBRATION.get(plane, 1.0):.2f}"
                     f"（暂定，仅病例21 标定，待留出验证）")
    else:
        flags.append("未校正：增益为原始几何值，已知偏高 1–3.5 倍")

    out = {
        "ok": True,
        "clip": os.path.basename(video),
        "canal": canal,
        "axis": axis,
        "plane": plane,
        "yaw_init_deg": yaw_init,
        "fps": fps,
        "n_frames": n,
        "head": {
            "amplitude_deg": amp,
            "peak_velocity_dps": peak_v,
            "reproj_rmse_px": float(np.nanmedian(rmse)),
            "pose_ok_rate": float(np.nanmean(ok)),
        },
        "eye": eye,
        "gain": {
            "position_gain": gain_pos,
            "position_gain_raw": (gain_raw
                                  if gain_pos is not None else None),
            "plane_factor": (PLANE_CALIBRATION.get(plane, 1.0)
                             if PLANE_CALIBRATION_ENABLED else 1.0),
            "calibrated": PLANE_CALIBRATION_ENABLED,
        },
        "quality": {
            "passed": bool(gain_pos is not None),
            "flags": flags,
        },
        "calibration": calib.get("version"),
    }
    if verbose:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description="独立 vHIT 分析")
    ap.add_argument("--video", required=True)
    ap.add_argument("--canal", default=None)
    ap.add_argument("--json", default=None, help="结果另存为 JSON")
    args = ap.parse_args()
    res = analyze(args.video, args.canal)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("已写:", args.json)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
