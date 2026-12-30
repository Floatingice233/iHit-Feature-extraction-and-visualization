# -*- coding: utf-8 -*-
"""单片段处理引擎：视频 → 关键点特征 → 3D 几何 → 三视图交互信号。

本模块复用根目录下复制过来的核心管线（口径与原项目一致）：
  · extract_features.py  —— 关键点编号、MediaPipe 检测参数
  · geometry_features.py —— 3D 头姿 solvePnP / 多标尺标定 / 眼在眶内转角
  · visualize_features.py —— 诊断三联图的信号构造（build_diag_signals、
    orbit_eye_deg、saccade_velocity、_show_smooth、_unc_sigma 等）
  · lib/                 —— 几何实现 head_pose_3d / nose_features / pixel_to_angle
                            + face-model-calibrated.json（标定人脸模型）

输出（写到 job_dir）：
  frames/<i:05d>.jpg                         逐帧预览图（面板③ 用）
  results/features/videos/mediapipe/*.csv    与原管线同构的特征/几何 CSV
  signals.json                               前端绘制三视图所需的全部数组与摘要
"""
import json
import os
import shutil
import sys
import threading
import time

import numpy as np

# 在首次导入 torch 前允许 MPS 不支持的算子回退 CPU（详见 extract_features.py）。
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

DEFAULT_METHOD = "locotrack"
METHODS = ("locotrack", "mediapipe")
SRC_TAG = "videos"

# 双眼共轭性闸门（2026-12-28）：正常 VOR 双眼共轭，两眼眼位（已按平面/方向归一）同向；
# r_lr < CONJ_LR_MIN 或单眼与头动相关 < CONJ_REV_R（反向）→ 必有一眼参考系/跟踪不可靠，整段低可信。
CONJ_LR_MIN = 0.0
CONJ_REV_R = -0.5

# 两种追踪方法：
#   locotrack  —— 与验证/出图口径一致：FaceMesh 只取查询帧与几何，逐帧点位由
#                 LocoTrack（models/locotrack，CUDA/MPS/CPU）跟踪；口径同 extract_features.method_locotrack
#   mediapipe  —— 纯 CPU 逐帧 FaceMesh（原应用默认），无 GPU 时可用

# MediaPipe 初始化较慢（约 40s，TF/XNNPACK），放在单独锁里预热一次
_MP_LOCK = threading.Lock()
_MP_READY = threading.Event()


# ═══════════════════════════════════════════════════════════════════
# 预热 / 检测
# ═══════════════════════════════════════════════════════════════════
def warmup():
    """预加载 mediapipe 并试跑一次 FaceMesh 建图；顺带尝试加载 LocoTrack 模型（均幂等）。"""
    if not _MP_READY.is_set():
        with _MP_LOCK:
            if not _MP_READY.is_set():
                import cv2
                import mediapipe as mp
                fm = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
                blank = np.zeros((64, 64, 3), dtype=np.uint8)
                fm.process(cv2.cvtColor(blank, cv2.COLOR_BGR2RGB))
                fm.close()
                _MP_READY.set()
    try:
        import extract_features as EF
        EF._get_locotrack()
    except Exception:                                        # noqa: BLE001
        pass


def locotrack_available():
    """LocoTrack 是否可用：torch + 可用推理设备（CUDA/MPS/CPU）+ einops + 权重。"""
    import importlib.util
    try:
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("einops") is None:
            return False
    except Exception:                                        # noqa: BLE001
        return False
    import extract_features as EF
    ck = os.path.join(str(EF.LT_DIR), "ckpt", "locotrack_base.ckpt")
    if not os.path.isfile(ck):
        return False
    try:
        EF.locotrack_device()
    except Exception:                                        # noqa: BLE001
        return False
    return True


def _detect_and_dump(video_path, extra_ids, frames_dir, progress_cb,
                     cancel_event=None, keep_small=None, small_res=256,
                     preproc="none"):
    """流式读帧 → 写预览 JPEG → 逐帧 FaceMesh（→ 可选留存 256×256 小图供 LocoTrack）。

    与 extract_features._mp_detect_all 同参数、同取值（像素坐标 = 归一化×宽高），
    区别只是不把全部帧留在内存里，而是边读边检测并落预览图。
    preproc（2026-12-28）：追踪前预处理 none/clahe/sharp/clahe_sharp —— 在读帧后立刻施加，
    之后的预览图、LocoTrack 256 小图、FaceMesh 全部基于处理后的帧（整条识别链路同口径）。
    返回 (det {lm_id: (T,2) ndarray}, fps, W, H, n_frames, est)。
    LocoTrack 只需要 256×256 小图（原 `_run_locotrack` 内部即整帧 resize 到 res×res，
    INTER_AREA），所以 keep_small 列表里只留小图，内存开销很小。
    """
    import cv2
    import mediapipe as mp
    import extract_features as EF

    if preproc in (None, ""):
        preproc = "none"
    if preproc not in EF.PREPROC_MODES:
        raise RuntimeError(f"未知预处理：{preproc}，可选 {EF.PREPROC_MODES}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("无法打开视频文件（编码不支持或文件损坏）")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 190.0

    ids = sorted(set([EF.LM_NOSE, EF.LM_IRIS_L, EF.LM_IRIS_R,
                      EF.LM_LID_L, EF.LM_LID_R]) | set(extra_ids))
    os.makedirs(frames_dir, exist_ok=True)

    fm = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cols = {i: [] for i in ids}
    W = H = 0
    t = 0
    t_last = time.time()
    _pp_state = {}
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消")
            ok, fr = cap.read()
            if not ok:
                break
            if t == 0:
                H, W = fr.shape[:2]
            if preproc != "none":
                fr = EF.preproc_frame(fr, preproc, _pp_state)
            if keep_small is not None:
                keep_small.append(cv2.resize(fr, (small_res, small_res),
                                             interpolation=cv2.INTER_AREA))
            buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1]
            with open(os.path.join(frames_dir, f"{t:05d}.jpg"), "wb") as f:
                f.write(buf.tobytes())
            res = fm.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                for i in ids:
                    if i < len(lm):
                        cols[i].append((lm[i].x * W, lm[i].y * H))
                    else:
                        cols[i].append((np.nan, np.nan))
            else:
                for i in ids:
                    cols[i].append((np.nan, np.nan))
            t += 1
            if progress_cb and (t % 4 == 0 or time.time() - t_last > 0.4):
                t_last = time.time()
                progress_cb(t, est)
    finally:
        fm.close()
        cap.release()

    if t == 0:
        raise RuntimeError("视频中没有可用帧")
    det = {i: np.asarray(cols[i], dtype=float) for i in ids}
    return det, fps, W, H, t, est


# ═══════════════════════════════════════════════════════════════════
# 特征 / 几何 CSV（与原管线同构，供 visualize_features 读取）
# ═══════════════════════════════════════════════════════════════════
def _pack(det, lm_id, fallback=None):
    p = np.asarray(det[lm_id], float)
    if fallback is not None:
        fb = np.asarray(det[fallback], float)
        m = ~np.isfinite(p).all(axis=1)
        p = p.copy()
        p[m] = fb[m]
    ok = np.isfinite(p).all(axis=1)
    return p[:, 0], p[:, 1], ok.astype(float), ok.astype(int)


def _rows_df(clip, xs, ys, vis, ok, fps, smooth=9):
    import pandas as pd
    n = len(xs)
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    if fps and fps > 0 and n > 2:
        vx = np.gradient(_smooth_series(x, smooth)) * float(fps)
        vy = np.gradient(_smooth_series(y, smooth)) * float(fps)
    return pd.DataFrame({
        "clip_name": [clip] * n, "frame_id": np.arange(n),
        "x": x, "y": y, "vis": np.asarray(vis, dtype=float),
        "ok": np.asarray(ok, dtype=int), "vx": vx, "vy": vy,
        "speed": np.hypot(vx, vy),
    })


def _smooth_series(v, win):
    import pandas as pd
    v = np.asarray(v, dtype=float)
    if not win or win <= 1 or len(v) < 3:
        return v.copy()
    ser = pd.Series(v)
    if ser.isna().any():
        ser = ser.interpolate(limit_direction="both")
    return ser.rolling(win, center=True, min_periods=1).mean().to_numpy()


def _tracks_from_det(det):
    """MediaPipe 逐帧关键点 → tracks/cr（与原管线 method_mediapipe 的 pack 一致）。"""
    import extract_features as EF
    tracks = {
        "left": _pack(det, EF.PATIENT_LEFT_LM, EF.PATIENT_LEFT_LID),
        "right": _pack(det, EF.PATIENT_RIGHT_LM, EF.PATIENT_RIGHT_LID),
        "head": _pack(det, EF.LM_NOSE),
    }
    cr = {lm: _pack(det, lm) for lm in EF.CORNER_IDS}
    return tracks, cr


def _tracks_from_locotrack(pred, vis, keep):
    """LocoTrack 跟踪结果 → tracks/cr（与原管线 method_locotrack 的 pack 一致）。

    ok = 坐标有限 且 可见度 vis > 0.5（1.0 - occlusion 的 sigmoid）。
    """
    import extract_features as EF
    pos = {lm: j for j, lm in enumerate(keep)}

    def pk(lm):
        j = pos.get(lm)
        if j is None:
            return None
        p = pred[:, j, :]
        v = np.asarray(vis[:, j], dtype=float).reshape(-1)[:len(p)]
        ok = np.isfinite(p).all(axis=1) & (v > 0.5)
        xs = np.where(ok, p[:, 0], np.nan)
        ys = np.where(ok, p[:, 1], np.nan)
        return xs, ys, np.clip(v, 0, 1), ok.astype(int)

    tracks = {"left": pk(EF.PATIENT_LEFT_LM), "right": pk(EF.PATIENT_RIGHT_LM),
              "head": pk(EF.LM_NOSE)}
    cr = {lm: pk(lm) for lm in EF.CORNER_IDS}
    return tracks, cr


def _run_locotrack_small(small, pts, t_query, res, chunk, overlap, scale,
                         progress_cb=None, cancel_event=None,
                         anchors=None, stats=None):
    """LocoTrack 分块跟踪（CUDA/MPS/CPU）—— 与 extract_features._run_locotrack 同口径。

    输入 small  = 256×256 BGR 小图列表（读帧时顺带 cv2.resize(INTER_AREA) 得到，
                   等价于原实现里对整段 frames 做 cv2.resize）
         pts   = 查询帧上各点的**原帧像素坐标** (N,2)
         scale = [W/res, H/res]
    返回 (pred (T,N,2) 原帧坐标, vis (T,N), 耗时s, 显存/设备内存峰值MB)。
    分块 + 查询点接力：查询在块首帧，位置取上一块最后一个保留帧的预测；
    设备内存 OOM 自动退回 chunk=48/overlap=4（与 extract_features 相同）。

    锚定重定位（2026-12-27）：anchors = 与 pts 同序的 (T,2) MediaPipe 逐帧点（可 NaN）。
    某帧轨迹偏离锚 > EF.LT_ANCHOR_PX 时，用锚的位置重置查询、从该帧重跑。
    stats 若给出，会填入 {"n_anchor": 重锚定次数}。
    """
    import torch
    import extract_features as EF

    def _impl(ck, ov):
        model = EF._get_locotrack()          # 内含：权重/源码/CUDA 检查 + 缓存
        # 取模型之后再查设备：MPS 自检失败时 _get_locotrack 已把设备回退到 CPU。
        device = EF.locotrack_device()
        T = len(small)
        N = pts.shape[0]
        pred = np.full((T, N, 2), np.nan, np.float32)
        vis = np.zeros((T, N), np.float32)
        ank = None
        if anchors is not None:
            try:
                ank = np.stack([np.asarray(x, dtype=np.float32) for x in anchors], 0)
                if ank.shape[0] != N or ank.shape[1] != T:
                    ank = None
            except Exception:                                # noqa: BLE001
                ank = None
        n_anchor = 0
        EF._lt_reset_peak(device)
        EF._lt_sync(device)
        t0 = time.time()
        cur = np.asarray(pts, np.float32) / scale
        a = max(0, int(t_query))
        while a < T:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("已取消")
            b = min(T, a + ck)
            seg = small[a:b]
            n = len(seg)
            if n < 2:
                pred[a:b] = cur * scale
                vis[a:b] = 1.0
                break
            vid = np.stack(seg).astype(np.float32) / 255.0 * 2.0 - 1.0
            v = torch.from_numpy(vid).unsqueeze(0).to(device)
            q = torch.zeros((1, N, 3), dtype=torch.float32, device=device)
            q[0, :, 0] = 0.0
            q[0, :, 1] = torch.from_numpy(cur[:, 1])     # y
            q[0, :, 2] = torch.from_numpy(cur[:, 0])     # x
            with torch.no_grad():
                o = model(v, q)
            tr = o["tracks"][0].float().cpu().numpy()    # (N,n,2)
            oc = torch.sigmoid(o["occlusion"])[0].float().cpu().numpy()
            tr = np.transpose(tr, (1, 0, 2))             # (n,N,2)
            oc = np.transpose(oc, (1, 0))                # (n,N)
            keep = n if b >= T else max(1, n - ov)
            pred[a:a + keep] = tr[:keep] * scale
            vis[a:a + keep] = np.clip(1.0 - oc[:keep], 0.0, 1.0)

            # 锚定重定位（与 extract_features._run_locotrack_impl 同口径）
            if ank is not None and n_anchor < EF.LT_ANCHOR_MAX:
                tr_full = tr[:keep] * scale
                aa = np.transpose(ank[:, a:a + keep, :], (1, 0, 2))
                d = np.linalg.norm(tr_full - aa, axis=-1)
                dm = np.nanmax(d[:, :min(2, N)], axis=1)
                hit = np.where(np.nan_to_num(dm, nan=0.0) > EF.LT_ANCHOR_PX)[0]
                if hit.size:
                    f = a + int(hit[0])
                    nxt = ank[:, f, :] / scale
                    if f < T and np.isfinite(nxt).all():
                        cur = nxt.astype(np.float32).copy()
                        a = f
                        n_anchor += 1
                        continue

            if b >= T:
                break
            cur = tr[keep - 1].copy()
            a = a + keep
            if progress_cb:
                progress_cb(min(1.0, a / max(1, T - max(0, int(t_query)))))
        if stats is not None:
            stats["n_anchor"] = int(stats.get("n_anchor", 0)) + int(n_anchor)
        EF._lt_sync(device)
        dt = time.time() - t0
        peak = EF._lt_peak_mb(device)
        return pred, vis, dt, peak

    try:
        return _impl(chunk, overlap)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if not any(k in msg for k in ("out of memory", "outofmemory",
                                      "can't allocate memory")) or chunk <= 48:
            raise
        EF._lt_empty_cache()
        return _impl(48, 4)


def _quality_diag(det, pred, pred_b, vis, keep, mp_shift=None):
    """新方案 · 独立质检：FB 闸门 + MediaPipe 逐帧仲裁（只增一栏，不改原口径）。

    量：
      FB(t)  = || 正向轨迹 − 反向轨迹 ||（反向 = 帧序倒置、以正向末帧位置为查询再跑一遍）
      MPdist = || LocoTrack 正向 − MediaPipe 逐帧检测 ||
    判定（与 2026-12-27 诊断一致）：
      frac20 = ok 帧里 MPdist > 20px 的占比
      max(frac20) > 0.1 → '正向错'；> 0 → '中间态'；否则 '正常'
    """
    import extract_features as EF
    T = pred.shape[0]
    out = {"method": "fb+mp", "verdict": "正常", "frac5": 0.0, "frac20": 0.0,
           "eyes": {}, "series": {"fb_l": [], "fb_r": [], "d_l": [], "d_r": []}}
    worst20 = 0.0
    worst5 = 0.0
    for side, lm in (("l", EF.PATIENT_LEFT_LM), ("r", EF.PATIENT_RIGHT_LM)):
        if lm not in keep:
            continue
        j = keep.index(lm)
        fb = np.linalg.norm(pred[:, j, :] - pred_b[:, j, :], axis=-1).astype(float)
        v = np.asarray(vis[:, j], dtype=float)
        ok = np.isfinite(fb) & (v > 0.5)
        mp = det.get(lm)
        if mp is None:
            dist = np.full(T, np.nan)
        else:
            mpv = np.asarray(mp, float)
            sh = (mp_shift or {}).get(lm)
            if sh is not None:      # 2026-12-28：种子吸附过的虹膜点，MP 参照同步平移
                mpv = mpv + np.asarray(sh, float)[None, :]
            dist = np.hypot(pred[:, j, 0] - mpv[:, 0],
                            pred[:, j, 1] - mpv[:, 1]).astype(float)
        n_ok = int(ok.sum())
        fb_med = float(np.median(fb[ok])) if n_ok else float("nan")
        frac5 = float(np.mean(fb[ok] > 5.0)) if n_ok else float("nan")
        d_ok = ok & np.isfinite(dist)
        frac20 = float(np.mean(dist[d_ok] > 20.0)) if d_ok.any() else 0.0
        d_med = float(np.median(dist[d_ok])) if d_ok.any() else float("nan")
        # 单帧位移（仅相邻都 ok 的帧）
        dx = np.abs(np.diff(pred[:, j, 0]))
        pair_ok = ok[1:] & ok[:-1] & np.isfinite(dx)
        maxdx = float(np.max(dx[pair_ok])) if pair_ok.any() else float("nan")
        out["eyes"][side] = {"fb_med": (None if not np.isfinite(fb_med) else round(fb_med, 2)),
                             "frac5": (None if not np.isfinite(frac5) else round(frac5, 3)),
                             "d_med": (None if not np.isfinite(d_med) else round(d_med, 1)),
                             "frac20": (None if not np.isfinite(frac20) else round(frac20, 3)),
                             "maxdx": (None if not np.isfinite(maxdx) else round(maxdx, 1)),
                             "n_ok": n_ok}
        out["series"]["fb_" + side] = [None if not np.isfinite(x) else round(float(x), 2)
                                       for x in fb]
        out["series"]["d_" + side] = [None if not np.isfinite(x) else round(float(x), 1)
                                      for x in dist]
        if np.isfinite(frac20):
            worst20 = max(worst20, frac20)
        if np.isfinite(frac5):
            worst5 = max(worst5, frac5)
    out["frac20"] = round(worst20, 3)
    out["frac5"] = round(worst5, 3)
    if worst20 > 0.10:
        out["verdict"] = "正向错"
    elif worst20 > 0.0:
        out["verdict"] = "中间态"
    else:
        out["verdict"] = "正常"
    return out


def _write_features(clip, tracks, cr, fps, W, H, feat_dir):
    """按原管线格式写出 left_eye/right_eye/head/eye_corners/_meta CSV。"""
    import extract_features as EF
    import pandas as pd

    os.makedirs(feat_dir, exist_ok=True)
    for fname, key in (("left_eye.csv", "left"), ("right_eye.csv", "right"),
                       ("head.csv", "head")):
        xs, ys, vis, ok = tracks[key]
        _rows_df(clip, xs, ys, vis, ok, fps).to_csv(
            os.path.join(feat_dir, fname), index=False, encoding="utf-8")

    # 眼角（病人视角 tag：l_out / l_in / r_out / r_in）
    n = len(tracks["head"][0])
    cols = {"clip_name": [clip] * n, "frame_id": np.arange(n)}
    okall = np.ones(n, dtype=int)
    for lm in EF.CORNER_IDS:
        tag = EF.CORNER_TAGS[lm]
        xs, ys, vis, ok = cr[lm]
        cols[f"{tag}_x"] = xs
        cols[f"{tag}_y"] = ys
        okall &= ok
    cols["ok"] = okall
    pd.DataFrame(cols).to_csv(os.path.join(feat_dir, "eye_corners.csv"),
                              index=False, encoding="utf-8")
    pd.DataFrame([{"clip_name": clip, "fps": fps, "width": W, "height": H,
                   "n_frames": n}]).to_csv(
        os.path.join(feat_dir, "_meta.csv"), index=False, encoding="utf-8")
    return tracks, cr


def _write_geometry(clip, det, W, H, fps, gdir):
    """计算并写出 geometry/{head_pose,eye_in_orbit,calibration,_meta}.csv。

    返回 geo dict（与 visualize_features.load_geometry 返回同构）。
    """
    import pandas as pd
    import extract_features as EF
    import geometry_features as GF

    os.makedirs(gdir, exist_ok=True)
    ids = EF.GEOM_LANDMARKS
    GF.use_calibrated_face_model(enabled=True)
    yaw, pitch, roll, rmse, ok, _Rs, _ts = GF.compute_head_pose(
        det, W, H, ids, return_rt=True)
    lev = GF.compute_head_angle_lever(det, W, H, ids)
    cal = GF.compute_calibration(det, W, H, ids)
    n = len(yaw)

    def _rate(arr):
        if fps > 0 and n > 2:
            return np.gradient(_smooth_series(np.asarray(arr, float), 9)) * fps
        return np.full(n, np.nan)

    pose = pd.DataFrame({
        "clip_name": [clip] * n, "frame_id": np.arange(n),
        "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll,
        "reproj_rmse": rmse, "ok": np.asarray(ok, dtype=int),
        "yaw_lever_deg": lev.get("yaw_deg", np.full(n, np.nan)),
        "pitch_lever_deg": lev.get("pitch_deg", np.full(n, np.nan)),
        "yaw_rate_dps": _rate(yaw), "pitch_rate_dps": _rate(pitch),
        "roll_rate_dps": _rate(roll),
    })
    pose.to_csv(os.path.join(gdir, "head_pose.csv"), index=False,
                encoding="utf-8")

    cal_row = None
    eye = None
    if cal:
        cal_row = {"clip_name": clip, "mm_per_px": cal["mm_per_px"],
                   "rel_spread": cal["rel_spread"],
                   "n_scales": cal["n_scales"],
                   "frontal_frame": cal["frontal_frame"]}
        try:
            eye = GF.compute_eye_angles(det, W, H, ids, cal["mm_per_px"],
                                        cal.get("rel_spread"))
        except Exception:                                    # noqa: BLE001
            eye = None
    pd.DataFrame([cal_row] if cal_row else []).to_csv(
        os.path.join(gdir, "calibration.csv"), index=False, encoding="utf-8")

    # 眼在眶内转角（图像方位 → 病人视角：L=图像右, R=图像左）
    L = (eye or {}).get("right")
    R = (eye or {}).get("left")

    def _col(side, key, rate_key=None):
        if side is None:
            return np.full(n, np.nan)
        if rate_key:
            a = side[rate_key]
            out = np.full(n, np.nan)
            m = min(len(a), n)
            if fps > 0 and m > 2:
                out[:m] = np.gradient(_smooth_series(np.asarray(a, float)[:m], 9)) * fps
            return out
        a = np.asarray(side[key], float)
        out = np.full(n, np.nan)
        out[:min(len(a), n)] = a[:min(len(a), n)]
        return out

    eye_df = pd.DataFrame({
        "clip_name": [clip] * n, "frame_id": np.arange(n),
        "eye_l_deg_x": _col(L, "deg_x"), "eye_l_deg_y": _col(L, "deg_y"),
        "eye_r_deg_x": _col(R, "deg_x"), "eye_r_deg_y": _col(R, "deg_y"),
        "eye_l_res_x": _col(L, "res_x"), "eye_r_res_x": _col(R, "res_x"),
        "sigma_deg": _col(L, "sigma_deg"),
        "eye_l_deg_x_rate": _col(L, None, "deg_x"),
        "eye_l_deg_y_rate": _col(L, None, "deg_y"),
        "eye_r_deg_x_rate": _col(R, None, "deg_x"),
        "eye_r_deg_y_rate": _col(R, None, "deg_y"),
    })
    eye_df.to_csv(os.path.join(gdir, "eye_in_orbit.csv"), index=False,
                  encoding="utf-8")

    pd.DataFrame([{
        "clip_name": clip, "n_frames": n, "width": W, "height": H, "fps": fps,
        "mm_per_px": (cal or {}).get("mm_per_px"),
        "calib_rel_spread": (cal or {}).get("rel_spread"),
        "pose_ok_rate": float(np.mean(ok)),
    }]).to_csv(os.path.join(gdir, "_meta.csv"), index=False, encoding="utf-8")

    geo = {"pose": pose, "eye": eye_df, "cal": dict(cal_row) if cal_row else {},
           "rt": (_Rs, _ts, np.asarray(ok, bool))}
    return geo


# ═══════════════════════════════════════════════════════════════════
# 三视图信号（复刻 make_diagnostic 的 orbit 口径，输出 JSON 友好结构）
# ═══════════════════════════════════════════════════════════════════
def _display_vel(ve, fps, t_ms, segs, heavy_ms=110.0, guard_ms=12.0, ramp_ms=20.0,
                 t_head=None, head_ms=60.0):
    """显示用眼速（仅观感，不改检测 / 峰值统计）：

      1) 静段：整段 110 ms 时间窗零相位 SG 重平滑（压噪声）；
      2) 头动慢相段 t_head=(t_on, t_he)：改用 60 ms 轻平滑（VOR 峰形与幅度保留，
         否则 110 ms 会把慢相峰削掉 15–35%，实测全片段中位 0.85）；
      3) 代偿扫视段（covert/overt）±12 ms：保留 30 ms 数据分辨率，避免把
         20–40 ms 的扫视峰抹平；权重用 20 ms SG 揉开，接头无台阶。

    全部参数都是时间（ms）而非帧数，190/480 fps 通用；无片段名/片段特有常量。
    """
    v = np.asarray(ve, float)
    if not np.isfinite(v).any():
        return v
    heavy = _sg_smooth_ms(v, fps, heavy_ms)
    base = np.array(heavy, float)
    # ② 头动慢相段：轻平滑
    if t_head is not None:
        try:
            t_on, t_he = float(t_head[0]), float(t_head[1])
        except Exception:                                    # noqa: BLE001
            t_on, t_he = np.nan, np.nan
        t = np.asarray(t_ms, float)
        if (np.isfinite(t_on) and np.isfinite(t_he) and t_he > t_on
                and head_ms < heavy_ms):
            prot_h = (t >= t_on - 10.0) & (t <= t_he + 15.0)
            if prot_h.any():
                light = _sg_smooth_ms(v, fps, head_ms)
                wh = np.clip(_sg_smooth_ms(prot_h.astype(float), fps, 25.0), 0.0, 1.0)
                base = (1.0 - wh) * base + wh * light
    # ③ 检出事件段：数据分辨率
    segs = segs or []
    if not segs:
        return base
    t = np.asarray(t_ms, float)
    prot = np.zeros(len(t), bool)
    for s in segs:
        try:
            x0, x1 = float(s[0]), float(s[1])
        except Exception:                                    # noqa: BLE001
            continue
        prot |= (t >= x0 - guard_ms) & (t <= x1 + guard_ms)
    if not prot.any():
        return base
    w = np.clip(_sg_smooth_ms(prot.astype(float), fps, ramp_ms), 0.0, 1.0)
    return (1.0 - w) * base + w * v


def _sg_smooth_ms(x, fps, win_ms=60.0, order=2):
    """时间窗零相位 Savitzky-Golay 平滑（仅显示层用；NaN 先线性插值）。"""
    from scipy.signal import savgol_filter
    a = np.asarray(x, float).copy()
    n = len(a)
    if n < 5:
        return a
    ok = np.isfinite(a)
    if not ok.any():
        return a
    if not ok.all():
        idx = np.arange(n)
        a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    w = int(round(float(win_ms) * float(fps) / 1000.0)) | 1
    w = max(5, min(w, (n // 2) * 2 - 1))
    if w <= order or w > n:
        return a
    try:
        return savgol_filter(a, w, order, mode="interp")
    except Exception:                                        # noqa: BLE001
        return a


def _num(v, nd=4):
    try:
        f = float(v)
    except Exception:                                       # noqa: BLE001
        return None
    if not np.isfinite(f):
        return None
    return round(f, nd)


def _lst(arr, nd=4):
    a = np.asarray(arr, float)
    if a.ndim == 2:
        return [[_num(x, nd), _num(y, nd)] for x, y in a]
    return [_num(v, nd) for v in a]


def _pts(arr, nd=2):
    out = []
    for p in np.asarray(arr, float):
        if np.isfinite(p).all():
            out.append([round(float(p[0]), nd), round(float(p[1]), nd)])
        else:
            out.append(None)
    return out


def _crop_box(tracks_l, tracks_r, W, H, out_w=980, out_h=760, pad=0.60):
    """与 visualize_features.render_overlay_focus 相同的眼区裁剪框。"""
    pts = [np.asarray([p for p in tracks_l if np.isfinite(p).all()], float),
           np.asarray([p for p in tracks_r if np.isfinite(p).all()], float)]
    pts = [p for p in pts if len(p)]
    if not pts:
        return [0, 0, W, H]
    P = np.vstack(pts)
    x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
    y0, y1 = float(P[:, 1].min()), float(P[:, 1].max())
    bw = max(x1 - x0, 1e-3)
    bh = max(y1 - y0, 1e-3)
    ar = out_w / float(out_h)
    bw = max(bw, 0.34 * W)
    bh = max(bh, 0.34 * W / ar)
    box_w = max(bw, bh * ar) * (1.0 + 2.0 * pad)
    box_h = box_w / ar
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    cx0 = int(round(cx - box_w / 2)); cy0 = int(round(cy - box_h / 2))
    cx1 = int(round(cx + box_w / 2)); cy1 = int(round(cy + box_h / 2))
    if cx0 < 0:
        cx1 -= cx0; cx0 = 0
    if cy0 < 0:
        cy1 -= cy0; cy0 = 0
    if cx1 > W:
        cx0 -= (cx1 - W); cx1 = W
    if cy1 > H:
        cy0 -= (cy1 - H); cy1 = H
    cx0, cy0 = max(0, cx0), max(0, cy0)
    return [int(cx0), int(cy0), int(cx1), int(cy1)]


def build_signals(clip_name, job_dir, tracks, cr, geo, fps, W, H,
                  method=DEFAULT_METHOD, eye_override=None, eye_mode="orbit"):
    """生成三视图交互数据（dict）。

    eye_override：可选 {side: [每帧眼位角(°)]} —— 3D 正脸校正口径（来自
    ihit_eye_view 输出的 eyes/metric3d.json）。缺省 None = 原 orbit 口径
    （眶内 2D 位移归一化 + arcsin）。两者共用同一套平滑/扫视/峰值/增益逻辑，
    只替换眼位原始角序列，便于对照且不改变原口径结果。

    需先 chdir(job_dir)，因为 visualize_features.track_trajectory 内部用
    相对路径 "results/features/videos/<method>"。
    """
    import visualize_features as VF
    import vor_standalone as VS

    feat_base = os.path.join(job_dir, "results", "features")
    VF.FEATURES_BASE = feat_base
    try:
        VF._GEO_CACHE.clear()
    except Exception:                                       # noqa: BLE001
        pass
    try:
        VF._CORNERS_TABLE.clear()
    except Exception:                                       # noqa: BLE001
        pass

    canal = VF.get_canal_of(clip_name)
    if not canal:
        raise RuntimeError("无法从片段名识别半规管方向")
    axis = VF.CANAL_AXIS.get(canal, "yaw")

    # 原可视化函数内部用 load_geometry / load_corners 读盘（来自本次写出的 CSV）
    geo_loaded = VF.load_geometry(clip_name, SRC_TAG, method) or geo
    s = VF.build_diag_signals(clip_name, geo_loaded, fps)
    if s is None:
        raise RuntimeError("信号帧数不足，无法生成三视图")

    t = np.asarray(s["t_ms"], float)
    n = len(t)
    th = np.asarray(s["th"], float) - s["th0"]
    vh = np.asarray(s["vh"], float)
    if np.isfinite(th).any():
        _k = int(np.nanargmax(np.abs(th)))
        sign = 1.0 if th[_k] >= 0 else -1.0
    else:
        sign = 1.0
    th = th * sign
    vh = vh * sign
    primary = "l" if str(canal)[:1].upper() == "L" else "r"

    # ── 平面判定（与 make_diagnostic 的 orbit 分支一致）──
    _CANAL_PLANE = {"LA": "LARP", "RP": "LARP", "RA": "RALP",
                    "LP": "RALP", "LL": "LAT", "RL": "LAT"}
    plane = _CANAL_PLANE.get(canal)
    yaw_arr = (geo_loaded["pose"]["yaw_deg"].to_numpy(float)
               if "pose" in geo_loaded and "yaw_deg" in geo_loaded["pose"]
               else np.full(n, np.nan))
    n0 = max(5, min(len(yaw_arr), n) // 10)
    yaw_init = (float(np.nanmedian(yaw_arr[:n0]))
                if np.isfinite(yaw_arr[:n0]).any() else np.nan)
    if plane is None:
        if yaw_init <= -VS.PLANE_YAW_THR:
            plane = "LARP"
        elif yaw_init >= VS.PLANE_YAW_THR:
            plane = "RALP"
        else:
            plane = "LAT"
    pf = (VS.PLANE_CALIBRATION.get(plane, 1.0)
          if VS.PLANE_CALIBRATION_ENABLED else 1.0)
    psign = {"LAT": 1.0, "LARP": -1.0, "RALP": -1.0}.get(plane, 1.0)

    # ── 眼位 / 眼速（眶内口径）──
    eye_pos = {"l": np.full(n, np.nan), "r": np.full(n, np.nan)}
    eye_vel = {"l": np.full(n, np.nan), "r": np.full(n, np.nan)}
    for side in ("l", "r"):
        if eye_override is not None:
            raw = (eye_override or {}).get(side)
            if raw is None:
                continue
            a = np.array([np.nan if v is None else float(v) for v in raw], float)
            if not np.isfinite(a).any():
                continue
            if pf != 1.0:
                a = a * pf          # 与 orbit_eye_deg 返回值同口径（含平面系数）
            m = min(len(a), n)
        else:
            r = VF.orbit_eye_deg(clip_name, side, SRC_TAG, method,
                                 plane_factor=pf, axis=axis)
            if r is None:
                continue
            a, _tt = r
            a = np.asarray(a, float)
            m = min(len(a), n)
        flip = -sign * psign
        eye_pos[side][:m] = a[:m] * flip

    # 2026-12-29：速度改用**时间窗** SG 微分（30 ms / 2 阶 / 零相位，VF._sg_deriv）——
    # 与主项目 saccade_velocity/扫视检测同一口径。旧链「gradient(diag_clean(...)) +
    # 滑动均值 + _show_smooth」是**帧窗**：190 fps 下等效 37 ms，480 fps 下只有 14.6 ms，
    # 480 fps 片段的眼速噪声因此大 2–3 倍（基准 σ 24–28 vs 5–12 °/s），扫视整段漏检。
    for side in ("l", "r"):
        pos = eye_pos[side]
        if not np.isfinite(pos).any():
            continue
        p = pos.copy()
        ok = np.isfinite(p)
        if not ok.all():
            ii = np.arange(n)
            p[~ok] = np.interp(ii[~ok], ii[ok], p[ok])
        try:
            eye_vel[side] = np.asarray(VF._sg_deriv(p, float(fps)), float)
        except Exception:                                   # noqa: BLE001
            eye_vel[side] = np.gradient(VF.diag_clean(pos, 9)) * float(fps)

    eye_pos_plot = {sd: VF._show_smooth(eye_pos[sd]) for sd in ("l", "r")}
    # 显示用眼速要等扫视段检出后再算（见 saccade 块之后的 eye_vel_plot）
    th_plot = VF._show_smooth(th)
    vh_curve = VF._show_smooth(vh, 5, 15)
    vh_sig = VF._unc_sigma(vh, 15)
    th_sig = VF._unc_sigma(th, 15)
    vel_sig = {sd: VF._unc_sigma(eye_vel[sd], 15) for sd in ("l", "r")}
    pos_sig = {sd: VF._unc_sigma(eye_pos[sd], 15) for sd in ("l", "r")}

    # ── 代偿扫视段（2026-12-29：改用主项目验证口径 VF.diag_saccades）──
    #    ① 眼速 > max(60, 4σ)（σ=速度一阶差分 MAD，白噪声底） ② 时长 8–200 ms
    #    ③ 位移 ≥ 1.0°；滞回（低阈 max(30, 2σ) 定边界）+ 同向合并；四分类后只把
    #    covert / overt 计入「代偿扫视」（前脉冲=自发眼动、疑头动=落在头速高位段，
    #    两类只在明细里保留、不计入 sacc 段数）。旧判据（|v|>2|vh| 且 > 帧窗噪声底、
    #    用未平滑轨迹）在 480 fps 片段上几乎一律 0 检出。
    sacc = {"l": [], "r": []}
    sacc_events = {"l": [], "r": []}
    _t_on = VF.head_motion_onset(t, vh)
    _ke = VF.head_motion_end_idx(t, vh)
    _t_he = float(t[_ke]) if _ke is not None else np.nan
    for sd in ("l", "r"):
        ve = np.asarray(eye_vel[sd], float)
        pos_sd = np.asarray(eye_pos[sd], float)
        if not (np.isfinite(ve).any() and np.isfinite(pos_sd).any()):
            continue
        try:
            ev, _kd, _thr = VF.diag_saccades(t, ve, pos_deg=pos_sd,
                                             t_head_end=_t_he, t_head_onset=_t_on)
            if ev:
                VF.flag_head_contaminated(ev, t, vh)
        except Exception:                                   # noqa: BLE001
            ev = []
        segs = []
        for e in ev:
            kind = e.get("kind")
            rec = {"start": round(float(e["start"]), 2), "end": round(float(e["end"]), 2),
                   "dur": round(float(e.get("dur", 0.0)), 2),
                   "amp": (round(float(e["amp"]), 3)
                           if e.get("amp") is not None and np.isfinite(e["amp"]) else None),
                   "peak": round(float(e.get("peak", np.nan)), 2),
                   "kind": kind, "head_frac": round(float(e.get("head_frac", 0.0)), 2)}
            sacc_events[sd].append(rec)
            if kind not in ("covert", "overt"):
                continue
            i0 = max(0, min(int(np.searchsorted(t, e["start"])), n - 1))
            i1 = max(i0, min(int(np.searchsorted(t, e["end"], side="right")) - 1, n - 1))
            seg_v = np.abs(ve[i0:i1 + 1])
            kpk = i0 + int(np.nanargmax(seg_v)) if np.isfinite(seg_v).any() else i0
            segs.append([round(float(e["start"]), 2), round(float(e["end"]), 2),
                         round(float(t[kpk]), 2)])
        sacc[sd] = segs

    # 显示用眼速（仅观感）：静段 110 ms 重平滑；头动慢相段 60 ms 轻平滑；
    # 代偿扫视段（covert/overt）保留 30 ms 原分辨率。检测 / 峰值统计 / eye_peak_dps
    # 仍用未再平滑的 eye_vel。
    eye_vel_plot = {
        sd: _display_vel(eye_vel[sd], fps, t, sacc[sd], t_head=(_t_on, _t_he))
        for sd in ("l", "r")
    }

    # ── 峰值下标（局部极大；先排除扫视段）──
    def _local_peak_idx(curve, mask=None):
        v = np.asarray(curve, float)
        ok = np.isfinite(v)
        if mask is not None:
            ok = ok & np.asarray(mask, bool)
        cand = [i for i in range(1, len(v) - 1)
                if ok[i] and ok[i - 1] and ok[i + 1]
                and v[i] > v[i - 1] and v[i] >= v[i + 1]]
        if cand:
            return max(cand, key=lambda i: v[i])
        w = np.where(ok, np.abs(v), np.nan)
        return int(np.nanargmax(w)) if np.isfinite(w).any() else None

    def _sacc_mask(sd):
        m = np.zeros(n, bool)
        for x0, x1, _tp in sacc[sd]:
            m |= (t >= x0) & (t <= x1)
        return m

    pks = {"head": _local_peak_idx(vh_curve), "l": None, "r": None}
    for sd in ("l", "r"):
        if np.isfinite(eye_vel_plot[sd]).any():
            pks[sd] = _local_peak_idx(eye_vel_plot[sd], ~_sacc_mask(sd))
    # 头动结束（2026-12-28 改）：从峰值向后首次 |vh| < max(10%×峰值, 30°/s) 且持续 ≥15 ms；
    # 旧实现是全局 nanargmin(vh_curve)，会被脉冲前基线漂移带走（389 段中 45 段）。
    _ke = VF.head_motion_end_idx(t, vh)
    t_min_idx = int(_ke) if _ke is not None else None

    # ── 增益 / 相关 / 头部峰值 ──
    vh_ok = s.get("vh_ok")
    if vh_ok is not None and np.isfinite(vh).any():
        vhv = np.where(np.asarray(vh_ok, bool)[:len(vh)], np.abs(vh), np.nan)
        head_peak = float(np.nanmax(vhv)) if np.isfinite(vhv).any() else 0.0
    else:
        head_peak = float(np.nanmax(np.abs(vh)))
    amp_h = float(np.nanmax(th) - np.nanmin(th))

    def _amp(a):
        return (float(np.nanmax(a) - np.nanmin(a))
                if np.isfinite(a).any() else np.nan)

    ep = eye_pos[primary]
    amp_e = _amp(ep)
    gain = amp_e / amp_h if np.isfinite(amp_e) and amp_h > 1e-3 else np.nan
    msk = np.isfinite(th) & np.isfinite(ep)
    rcorr = (float(np.corrcoef(th[msk], ep[msk])[0, 1])
             if msk.sum() > 30 and np.nanstd(th[msk]) > 1e-6 else np.nan)
    _d2 = np.abs(np.diff(VF.diag_clean(ep, 9), 2))
    _jit = float(np.nanmedian(_d2)) if len(_d2) else np.nan
    _rng = _amp(ep)
    eye_snr = (_rng / _jit if np.isfinite(_jit) and _jit > 1e-9 else np.nan)

    # ── 双眼共轭性 / 方向一致性（2026-12-28 加）──
    # 正常 VOR 双眼共轭：在眶内口径下两眼眼位同向（r_lr > 0），且与头动相关 r_eye > 0
    #（sign/psign 已把方向归一到"眼位随头动为正"）。反例 RP_negative_p17_7：
    # 左眼近乎闭合 + 右眼角点距被压到 34px（3DeepVOG 拟合 53px）→ r_lr=-0.79（左 +0.88 / 右 -0.91），
    # 两眼竖直方向相反 → 必有一眼不可靠，本段眼位/增益低可信。
    eye_r = {}
    for sd_ in ("l", "r"):
        _a = eye_pos[sd_]
        _m = np.isfinite(th) & np.isfinite(_a)
        eye_r[sd_] = (float(np.corrcoef(th[_m], _a[_m])[0, 1])
                      if _m.sum() > 30 and np.nanstd(th[_m]) > 1e-6
                      and np.nanstd(_a[_m]) > 1e-6 else np.nan)
    _mlr = np.isfinite(eye_pos["l"]) & np.isfinite(eye_pos["r"])
    lr_corr = (float(np.corrcoef(eye_pos["l"][_mlr], eye_pos["r"][_mlr])[0, 1])
               if _mlr.sum() > 30 and np.nanstd(eye_pos["l"][_mlr]) > 1e-6
               and np.nanstd(eye_pos["r"][_mlr]) > 1e-6 else np.nan)
    rev_eyes = [sd_ for sd_ in ("l", "r")
                if np.isfinite(eye_r[sd_]) and eye_r[sd_] < CONJ_REV_R]
    low_conf = bool((np.isfinite(lr_corr) and lr_corr < CONJ_LR_MIN) or rev_eyes)
    low_conf_txt = ""
    if low_conf:
        _pp = []
        if np.isfinite(lr_corr):
            _pp.append(f"r_lr={lr_corr:.2f}")
        if rev_eyes:
            _pp.append("、".join(
                f"{'左' if s_ == 'l' else '右'}眼 r={eye_r[s_]:.2f}" for s_ in rev_eyes))
        low_conf_txt = ("  ⚠ 双眼眼位反向（" + "，".join(_pp) +
                        "）→ 必有一眼参考系/跟踪不可靠，本段眼位与增益低可信")
        if primary in rev_eyes:
            low_conf_txt += "；主用眼★同样反向，增益数值不可直接采用"

    amp_l, amp_r = _amp(eye_pos["l"]), _amp(eye_pos["r"])
    avals = [v for v in (amp_l, amp_r) if np.isfinite(v)]
    amp_mean = float(np.mean(avals)) if avals else np.nan
    g_mean = (amp_mean / amp_h if np.isfinite(amp_mean) and amp_h > 1e-3
              else np.nan)
    eye_peak = {}
    for sd in ("l", "r"):
        eye_peak[sd] = (float(np.nanmax(np.abs(eye_vel_plot[sd])))
                        if np.isfinite(eye_vel_plot[sd]).any() else np.nan)
    g_eye = {}
    for sd, a_ in (("l", amp_l), ("r", amp_r)):
        g_eye[sd] = (a_ / amp_h if np.isfinite(a_) and amp_h > 1e-3 else np.nan)

    # 双眼平均（画图用）
    def _mean_arr(*arrs):
        arrs = [np.asarray(a, float) for a in arrs if a is not None]
        arrs = [a for a in arrs if a.size and np.isfinite(a).any()]
        if not arrs:
            return None
        ssum = np.zeros(len(arrs[0]))
        cnt = np.zeros(len(arrs[0]), int)
        for a in arrs:
            mm = np.isfinite(a)
            ssum[mm] += a[mm]
            cnt[mm] += 1
        out = np.full(len(arrs[0]), np.nan)
        out[cnt > 0] = ssum[cnt > 0] / cnt[cnt > 0]
        return out

    mean_vel = _mean_arr(eye_vel_plot["l"], eye_vel_plot["r"])
    mean_pos = _mean_arr(eye_pos_plot["l"], eye_pos_plot["r"])

    # ── 头部估计 / 姿态质量提示（副标题用）──
    pose_jump = None
    if "pose" in geo_loaded:
        keys = (["yaw_lever_deg"] if s.get("head_est") == "lever"
                else ["yaw_deg" if axis == "yaw" else "pitch_deg"])
        js = []
        for k in keys:
            if k in geo_loaded["pose"].columns:
                a = geo_loaded["pose"][k].to_numpy(float)
                if np.isfinite(a).sum() > 2:
                    js.append(float(np.nanmax(np.abs(np.diff(a)))))
        if js:
            pose_jump = max(js)
    jump_bad = bool(pose_jump is not None and pose_jump > VF.POSE_JUMP_THR)
    rmse_med = np.nan
    if "pose" in geo_loaded and "reproj_rmse" in geo_loaded["pose"].columns:
        rr = geo_loaded["pose"]["reproj_rmse"].to_numpy(float)
        if np.isfinite(rr).any():
            rmse_med = float(np.nanmedian(rr))
    rmse_bad = bool(np.isfinite(rmse_med) and rmse_med > VF.RMSE_WARN_PX)

    dir_hint = ""
    if s.get("head_est") == "lever":
        dir_hint = "    [i] 头角取杠杆臂估计（3D 欧拉角与之差 >45%，已弃用）"
    elif jump_bad:
        dir_hint = (f"    [!] 姿态跳变 {pose_jump:.1f}°/帧"
                    f"（≈{pose_jump * float(fps):.0f}°/s，生理不可能）")
    elif rmse_bad:
        dir_hint = f"    [!] 姿态拟合偏差 RMSE {rmse_med:.0f}px，角度绝对值存疑"
    elif np.isfinite(yaw_init):
        if yaw_init > 20:
            dir_hint = "    [!] 初始右偏，幅度含系统放大（仅用回归增益）"
        elif yaw_init < -20:
            dir_hint = "    （初始左偏，幅度口径正常）"

    def _f(v, fmt):
        return fmt.format(v) if np.isfinite(v) else "—"

    _mode_lbl = "眶内位移口径" if eye_override is None else "3D 正脸校正口径"
    gain_txt = (f"增益 {_f(gain, '{:.2f}')}（{_mode_lbl}, r={_f(rcorr, '{:.2f}')}）  "
                f"平面 {plane} ×{pf:.2f}")
    sub = (f"{gain_txt}    头动峰 {_f(head_peak, '{:.0f}')} °/s"
           f"    幅 {_f(amp_h, '{:.0f}')}°{dir_hint}{low_conf_txt}")

    _lm = {sd_: ("⚠" if (sd_ in rev_eyes or (low_conf and not rev_eyes)) else "")
           for sd_ in ("l", "r")}

    n_sacc = len(sacc["l"]) + len(sacc["r"])
    summary = {
        "clip": clip_name, "canal": canal, "canal_cn": VF.CANAL_CN.get(canal, canal),
        "method": method, "track_smooth": VF.track_smooth_kind(),
        "eye_mode": ("rect3d" if eye_override is not None else eye_mode),
        "eye_primary": primary,
        "axis": axis, "plane": plane, "plane_factor": pf,
        "fps": round(float(fps), 4), "n_frames": int(n),
        "width": int(W), "height": int(H),
        "gain": _num(gain), "r": _num(rcorr), "head_peak_dps": _num(head_peak, 2),
        "head_amp_deg": _num(amp_h, 2),
        "eye_amp_deg": _num(amp_e, 3), "eye_amp_l": _num(amp_l, 3),
        "eye_amp_r": _num(amp_r, 3), "eye_amp_mean": _num(amp_mean, 3),
        "gain_both_eye": _num(g_mean, 4),
        "eye_snr": _num(eye_snr, 3),
        "eye_peak_dps": _num(float(np.nanmax(np.abs(eye_vel[primary])))
                             if np.isfinite(eye_vel[primary]).any() else np.nan, 2),
        "head_est": s.get("head_est"), "pose_jump_deg": _num(pose_jump, 3),
        "pose_reliable": (not jump_bad),
        "yaw_init_deg": _num(yaw_init, 3), "rmse_med_px": _num(rmse_med, 3),
        "n_bad_frames": int(s.get("n_bad", 0)),
        "sacc_count_l": len(sacc["l"]), "sacc_count_r": len(sacc["r"]),
        "lr_corr": _num(lr_corr, 3), "eye_r_l": _num(eye_r["l"], 3),
        "eye_r_r": _num(eye_r["r"], 3), "low_conf": low_conf,
        "low_conf_txt": low_conf_txt.strip(), "rev_eyes": rev_eyes,
        "headline": {"sub": sub, "gain_txt": gain_txt, "dir_hint": dir_hint},
        "legend": {
            "head": f"头部（峰 {_f(head_peak, '{:.0f}')}）",
            "eye_peak": {sd: f"{_lm[sd]}病人{'左' if sd == 'l' else '右'}眼"
                             f"{'★' if sd == primary else ''}"
                             f"（峰 {_f(eye_peak[sd], '{:.0f}')}）"
                         for sd in ("l", "r")},
            "eye_gain": {sd: f"{_lm[sd]}病人{'左' if sd == 'l' else '右'}眼"
                             f"{'★' if sd == primary else ''}"
                             f"（增益 {_f(g_eye[sd], '{:.2f}')}）"
                         for sd in ("l", "r")},
            "mean": (f"双眼平均（增益 {_f(g_mean, '{:.2f}')}）"
                     if np.isfinite(g_mean) else "双眼平均"),
            "band": "阴影 = 95% 测量不确定度",
            "sacc": f"代偿扫视（{n_sacc} 次）" if n_sacc else "代偿扫视（0 次）",
        },
    }
    # 扫视明细（全部事件含 kind：covert/overt 计入 sacc_count；前脉冲/疑头动不计）
    summary["sacc_events"] = sacc_events

    # ── 面板③ 实景叠加：裁剪框 + 关键点/轨迹坐标（源像素）──
    L = np.asarray(tracks["left"][0]), np.asarray(tracks["left"][1])
    R = np.asarray(tracks["right"][0]), np.asarray(tracks["right"][1])
    left_pts = np.stack([L[0], L[1]], 1)
    right_pts = np.stack([R[0], R[1]], 1)
    crop = _crop_box(left_pts, right_pts, W, H)
    nose_pts = np.stack([np.asarray(tracks["head"][0]), np.asarray(tracks["head"][1])], 1)

    def _corner_pts(lm):
        xs, ys, _, _ = cr[lm]
        return np.stack([np.asarray(xs, float), np.asarray(ys, float)], 1)

    def _spts(arr, nd=2):
        """③ 叠加层坐标同样做零相位平滑（与 track_trajectory 同一套），轨迹线不再帧间抖。"""
        try:
            arr = VF.smooth_track_xy(np.asarray(arr, float))
        except Exception:                                    # noqa: BLE001
            pass
        return _pts(arr, nd)

    import extract_features as EF
    tag2lm = {v: k for k, v in EF.CORNER_TAGS.items()}
    overlay = {
        "crop": crop, "width": int(W), "height": int(H), "primary": primary,
        "nose": _spts(nose_pts), "l_iris": _spts(left_pts), "r_iris": _spts(right_pts),
        "l_out": _spts(_corner_pts(tag2lm["l_out"])),
        "l_in": _spts(_corner_pts(tag2lm["l_in"])),
        "r_out": _spts(_corner_pts(tag2lm["r_out"])),
        "r_in": _spts(_corner_pts(tag2lm["r_in"])),
    }

    series = {
        "t_ms": _lst(t, 2),
        "th_plot": _lst(th_plot), "th_sig": _lst(th_sig),
        "vh_curve": _lst(vh_curve), "vh_sig": _lst(vh_sig),
        "eye": {
            sd: {
                "pos": _lst(eye_pos_plot[sd]), "pos_sig": _lst(pos_sig[sd]),
                "vel": _lst(eye_vel_plot[sd]), "vel_sig": _lst(vel_sig[sd]),
            } for sd in ("l", "r")
        },
        "mean_vel": _lst(mean_vel) if mean_vel is not None else None,
        "mean_pos": _lst(mean_pos) if mean_pos is not None else None,
        "peaks": pks, "t_min_idx": t_min_idx,
        "saccades": sacc,
    }
    return {"summary": summary, "series": series, "overlay": overlay}


# ═══════════════════════════════════════════════════════════════════
# 入口：单片段全流程
# ═══════════════════════════════════════════════════════════════════
def process_clip(video_path, clip_name, display_name, job_dir, progress_cb=None,
                 cancel_event=None, method=DEFAULT_METHOD, preproc="none"):
    """跑完一个片段的全部处理，返回最终 result dict（同时写 signals.json）。

    method:
      "locotrack"（默认）—— 与项目验证/诊断图口径一致：FaceMesh 逐帧检出（用于几何、
                            查询点、预览）→ LocoTrack 在 256×256 上分块跟踪全部点位；
                            产出特征与 results/features/videos/locotrack 同口径。
      "mediapipe"        —— 纯 CPU：逐帧 FaceMesh 点位直接作为特征。
    两种方法的几何（3D 头姿 / 标定 / 眼在眶内转角）都由同一趟 FaceMesh 关键点算出。
    """
    import cv2
    import extract_features as EF

    if method not in METHODS:
        raise RuntimeError(f"不支持的追踪方法：{method}")
    if preproc in (None, ""):
        preproc = "none"
    if preproc not in EF.PREPROC_MODES:
        raise RuntimeError(f"不支持的追踪前预处理：{preproc}，可选 {EF.PREPROC_MODES}")
    if method == "locotrack" and not locotrack_available():
        raise RuntimeError("LocoTrack 不可用（需要 torch + 可用设备 CUDA/MPS/CPU、einops "
                           "与 models/locotrack 权重）；"
                           "请改用 MediaPipe 方法")

    def _p(stage, frac, detail=""):
        if progress_cb:
            progress_cb(stage, float(frac), detail)

    job_dir = os.path.abspath(job_dir)
    frames_dir = os.path.join(job_dir, "frames")
    feat_dir = os.path.join(job_dir, "results", "features", SRC_TAG, method)
    gdir = os.path.join(feat_dir, "geometry")
    for d in (frames_dir, feat_dir, gdir):
        os.makedirs(d, exist_ok=True)

    # 1) 预热（首次约 40s）+ 流式检测 / 预览图（locotrack 时顺带留 256×256 小图）
    _p("加载人脸检测模型", 0.02, "首次启动需约 40 秒")
    warmup()
    extra = sorted(set(EF.CORNER_IDS) | set(EF.GEOM_LANDMARKS))
    small = [] if method == "locotrack" else None
    det_end = 0.56 if method == "locotrack" else 0.70

    def _det_prog(t, est):
        frac = 0.06 + (det_end - 0.08) * (min(1.0, t / est) if est > 0 else 0.5)
        _p("人脸关键点检测", frac, f"{t} / {est if est > 0 else '?'} 帧")

    t0 = time.time()
    det, fps, W, H, n_frames, est = _detect_and_dump(
        video_path, extra, frames_dir, _det_prog, cancel_event,
        keep_small=small, small_res=256, preproc=preproc)
    _p("人脸关键点检测", det_end, f"{n_frames} 帧 · {time.time() - t0:.1f}s")

    # 2) 得到逐帧点位：LocoTrack 跟踪 或 MediaPipe 直接取点
    quality = None
    if method == "locotrack":
        _p("LocoTrack 点跟踪", det_end + 0.02, "选择查询帧")
        ids = [EF.LM_IRIS_L, EF.LM_IRIS_R, EF.LM_NOSE] + list(EF.CORNER_IDS)
        head = min(30, n_frames)
        fid, pts, keep = EF._pick_query_all(det, range(head), ids, required=3)
        if fid is None:
            raise RuntimeError("前 30 帧未检出足够关键点（双眼虹膜 + 鼻尖），"
                               "无法初始化 LocoTrack；请改用 MediaPipe 或更换片段")
        scale = np.array([W / 256.0, H / 256.0], np.float32)

        def _tr_prog(frac):
            _p("LocoTrack 点跟踪", det_end + 0.02 + 0.26 * frac, "分块跟踪中…")

        # 2026-12-28：虹膜查询点吸附到瞳孔暗团质心（MediaPipe 虹膜点在小脸/大转角时可能偏到虹膜缘）
        _delta = {}
        try:
            _qimg = cv2.imread(os.path.join(frames_dir, f"{int(fid):05d}.jpg"))
            if _qimg is not None:
                pts, _delta = EF._snap_iris_query(_qimg, pts, keep, det, fid)
        except Exception:                                    # noqa: BLE001
            _delta = {}
        # 锚定重定位的锚 = MediaPipe 逐帧虹膜点（det 覆盖全帧时可用）；
        # 虹膜点被吸附过的，锚同步加同一 Δ（否则会把已吸附到瞳孔的轨道拽回偏的 MP 点）
        anchors = None
        try:
            if all(lm in det and np.asarray(det[lm]).shape[0] == n_frames
                   for lm in keep):
                anchors = [np.asarray(det[lm], float)
                           + np.asarray(_delta.get(lm, (0.0, 0.0)), float)[None, :]
                           for lm in keep]
        except Exception:                                    # noqa: BLE001
            anchors = None
        _st = {}
        pred, vis, dt_track, peak_mb = _run_locotrack_small(
            small, pts, fid, 256, EF.LT_CHUNK, EF.LT_OVERLAP, scale,
            progress_cb=_tr_prog, cancel_event=cancel_event,
            anchors=anchors, stats=_st)
        # 新方案 · FB 闸门：倒序帧、以正向末帧位置为查询再跑一遍（约 +1 倍跟踪耗时）
        pred_b = None
        try:
            _pts_end = pred[-1].copy()
            if np.isfinite(_pts_end).all():
                _pb_rev, _vb, _, _ = _run_locotrack_small(
                    small[::-1], _pts_end, 0, 256, EF.LT_CHUNK, EF.LT_OVERLAP, scale,
                    progress_cb=lambda f: _p("FB 反向跟踪", 0.80 + 0.06 * float(f),
                                            "反向 LocoTrack 一致性校验…"),
                    cancel_event=cancel_event)
                pred_b = _pb_rev[::-1]
        except Exception:                                    # noqa: BLE001
            pred_b = None
        del small
        tracks, cr = _tracks_from_locotrack(pred, vis, keep)
        missing = [k for k, v in tracks.items() if v is None] + \
                  [f"corner{lm}" for lm, v in cr.items() if v is None]
        if missing:
            raise RuntimeError("查询帧未检出完整关键点（缺少：" + ", ".join(missing) +
                               "），LocoTrack 无法跟踪这些点；请改用 MediaPipe 方法")
        _mem_txt = (f"显存 {peak_mb:.0f}MB" if peak_mb > 0
                    else f"{EF.locotrack_device_name().upper()} 推理")
        _p("LocoTrack 点跟踪", 0.84,
           f"查询帧 {fid} · 跟踪 {dt_track:.1f}s · {_mem_txt} · {len(keep)} 点"
           + (f" · 锚定 {int(_st.get('n_anchor', 0))} 次" if _st.get("n_anchor") else "")
           + (f" · 种子吸附 {len(_delta)} 点" if _delta else ""))
        quality = None
        if pred_b is not None:
            try:
                quality = _quality_diag(det, pred, pred_b, vis, keep, mp_shift=_delta)
                quality["anchors"] = int(_st.get("n_anchor", 0))
                quality["seed_snap"] = int(len(_delta or {}))
            except Exception:                                # noqa: BLE001
                quality = None
    else:
        tracks, cr = _tracks_from_det(det)

    # 3) 写特征 / 几何
    _p("计算 3D 头姿与标定", 0.86, "写特征表")
    _write_features(clip_name, tracks, cr, fps, W, H, feat_dir)
    _p("计算 3D 头姿与标定", 0.88, "solvePnP / 多标尺自标定 / 眼在眶内转角")
    geo = _write_geometry(clip_name, det, W, H, fps, gdir)

    # 4) 生成三视图信号（需要以 job_dir 为工作目录以兼容相对路径）
    _p("生成三视图信号", 0.92, "眶内口径 / 扫视检测 / 峰值定位")
    old_cwd = os.getcwd()
    try:
        os.chdir(job_dir)
        built = build_signals(clip_name, job_dir, tracks, cr, geo, fps, W, H,
                              method=method)
    finally:
        os.chdir(old_cwd)
    # 追踪前预处理标记（2026-12-28）：none = 原帧；其余 = 读帧后先做预处理再走识别/跟踪
    built["summary"]["preproc"] = preproc

    # 5) 双眼稳定视图（3D 正脸透视校正：6DoF 头姿 + 标定人脸模型；逐帧图由前端随进度条切换）
    _p("生成双眼稳定视图", 0.94, "6DoF 头姿 3D 正脸透视校正（去头动）")
    try:
        import ihit_eye_view
        eyes = ihit_eye_view.build_eye_views(
            job_dir, video_path, tracks, cr, n_frames,
            pose_rt=geo.get("rt"),
            progress_cb=lambda f: _p("生成双眼稳定视图",
                                     0.94 + 0.04 * float(f),
                                     f"3D 正脸校正并锐化 {int(round(float(f) * 100))}%"))
    except Exception as exc:                                 # noqa: BLE001
        eyes = {"l": {"ok": False, "reason": str(exc)},
                "r": {"ok": False, "reason": str(exc)}}
    _p("生成双眼稳定视图", 0.98,
       "左眼 " + ("已生成" if (eyes.get("l") or {}).get("ok") else "未生成") +
       " · 右眼 " + ("已生成" if (eyes.get("r") or {}).get("ok") else "未生成"))

    # 6) 3D 正脸校正眼动口径（备选，与 orbit 原口径并列；前端可切换对照）
    alt = None
    try:
        mpath = os.path.join(job_dir, "eyes", "metric3d.json")
        if os.path.exists(mpath):
            import visualize_features as VF
            with open(mpath, "r", encoding="utf-8") as f:
                met = json.load(f)
            _ax = VF.CANAL_AXIS.get(built["summary"]["canal"], "yaw")
            _key = "deg_x" if _ax == "yaw" else "deg_y"
            ov = {sd: (met.get(sd) or {}).get(_key) for sd in ("l", "r")}
            n_ok3d = sum(1 for sd in ("l", "r")
                         for v in (ov.get(sd) or []) if v is not None)
            if n_ok3d >= 20:
                old_cwd = os.getcwd()
                try:
                    os.chdir(job_dir)
                    alt = build_signals(clip_name, job_dir, tracks, cr, geo,
                                        fps, W, H, method=method,
                                        eye_override=ov, eye_mode="rect3d")
                finally:
                    os.chdir(old_cwd)
    except Exception:                                        # noqa: BLE001
        alt = None

    result = {
        "clip": clip_name, "display_name": display_name,
        "canal": built["summary"]["canal"],
        "canal_cn": built["summary"]["canal_cn"],
        "method": method, "preproc": preproc,
        "track_smooth": built["summary"].get("track_smooth"),
        "fps": round(float(fps), 4),
        "n_frames": int(n_frames), "width": int(W), "height": int(H),
        "summary": built["summary"], "series": built["series"],
        "overlay": built["overlay"], "eyes": eyes,
    }
    if quality is not None:
        quality["lr_corr"] = built["summary"].get("lr_corr")
        quality["low_conf"] = built["summary"].get("low_conf")
        quality["rev_eyes"] = built["summary"].get("rev_eyes")
        result["quality"] = quality
    if alt is not None:
        result["eye_modes"] = {
            "orbit": {"label": "眶内 2D（原口径）",
                      "summary": built["summary"], "series": built["series"]},
            "rect3d": {"label": "3D 正脸校正",
                       "summary": alt["summary"], "series": alt["series"]},
        }
    tmp = os.path.join(job_dir, "signals.json")
    with open(tmp + ".part", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    os.replace(tmp + ".part", tmp)
    _p("完成", 1.0, f"共 {n_frames} 帧")
    return result
