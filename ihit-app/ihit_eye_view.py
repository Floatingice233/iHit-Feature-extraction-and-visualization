# -*- coding: utf-8 -*-
"""双眼稳定视图：以眼角为基准对齐，并用 6DoF 头姿做 3D 正脸透视校正。

为什么不只是「2D 裁切 + 旋转缩放」
--------------------------------
旧实现把一帧里的内/外眼角做 2D 相似变换（平移 + 旋转 + 缩放），只能抵消
画面内平移、侧倾（roll）与远近。离面转头（yaw/pitch）时：
  · 眼睛所在平面与像平面不平行，出现透视缩短、近大远小；
  · 看到的瞳孔位置是倾斜视角下的投影，不是正脸投影下的轨迹。
本模块改为 3D 透视校正（透视单应 / homography）：

  1. 每帧用 18 点刚性面部关键点（不含虹膜）solvePnP 得到 6DoF 头姿 (R, t)，
     使用标定人脸模型 lib/face-model-calibrated.json（与几何特征同一套）；
  2. 在模型 3D 坐标取该眼的内/外眼角，构造刚性「眼眶平面」局部坐标：
     u 轴沿两眼角连线并指向人脸右侧，v 轴近似人脸向下，原点=两眼角中点；
  3. 以固定物理尺度（使两眼角在输出图相距 CORNER_SPAN、等高）把该平面
     经 (R, t) 与相机内参投影回原图，得到 patch 像素 → 图像像素 的单应矩阵 H；
  4. 用 H 对原始帧做 warpPerspective（Lanczos4）：输出等价于正对眼眶平面的
     相机所见 —— yaw / pitch / roll / 远近 / 平移都按 3D 几何抵消；
  5. 每帧虹膜像素经 H⁻¹ 映射回眼眶平面物理坐标 (mm)，除以等效眼球半径
     R_EYE_MM 得 3D 正脸校正后的眼位角（写入 eyes/metric3d.json，供对照）。

若某帧 solvePnP 失败或没有位姿输入，该帧回退到旧的 2D 相似变换（计入
fallback_frames），不会因个别坏帧丢掉整段。

如实说明局限
------------
  · 校正正确性取决于 6DoF 头姿与标定人脸模型；模型把眼眶视为刚体平面，
    角膜前突、眼睑遮挡、模型与个体解剖差异会留下残余误差；
  · 虹膜位置仍来自原始 2D 检测点经单应变换，并非独立角膜成像；
  · 标注由前端画在画布上（可开关），不烧进图片。

输出（job_dir）
---------------
  eyes/l/00000.jpg …  病人左眼逐帧稳定图（480×300 JPEG q95、4:4:4，已锐化）
  eyes/r/00000.jpg …  病人右眼逐帧稳定图
  eyes/metric3d.json  3D 正脸校正眼位角 deg_x（向右为正）/ deg_y（向上为正）
"""
import json
import os
import time

import numpy as np

PATCH_W = 480
PATCH_H = 300
CORNER_SPAN = 300.0      # 对齐后两眼角在 patch 中的像素距离（眼区更聚焦，减少外侧头发入镜）
IRIS_RING_R = 52.5       # 虹膜提示环半径（patch 像素；与眼角距等比缩放）
JPEG_QUALITY = 95
SHARPEN_SIGMA = 1.4
SHARPEN_AMOUNT = 0.9
SHARPEN_CLIP = 42.0
R_EYE_MM = 12.5          # 等效眼球半径（与 pixel_to_angle / geometry_features 一致）

# 内外眼角在 MediaPipe 关键点里的编号（病人视角）(out, in)
_SIDE_LM = {"l": (263, 362), "r": (33, 133)}
# 对齐后在 patch 中的固定坐标（u 向右为正、v 向下为正）
_CORNERS_PATCH = {
    "l": [[PATCH_W / 2 + CORNER_SPAN / 2, PATCH_H / 2],
          [PATCH_W / 2 - CORNER_SPAN / 2, PATCH_H / 2]],
    "r": [[PATCH_W / 2 - CORNER_SPAN / 2, PATCH_H / 2],
          [PATCH_W / 2 + CORNER_SPAN / 2, PATCH_H / 2]],
}


def _interp_nan(a):
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return None
    idx = np.arange(len(a))
    return np.interp(idx, idx[ok], a[ok])


def _interp_xy(xs, ys):
    x = _interp_nan(xs)
    y = _interp_nan(ys)
    if x is None or y is None:
        return None
    return np.stack([x, y], 1)


def eye_patch_matrix(out_xy, in_xy, w=PATCH_W, h=PATCH_H,
                     span=CORNER_SPAN):
    """旧 2D 相似变换（无头姿时的回退）：把内/外眼角映射到 patch 固定位置。

    返回 (M, L)；眼角距过小（<4 px）返回 (None, L)。
    """
    out_xy = np.asarray(out_xy, float)
    in_xy = np.asarray(in_xy, float)
    d = in_xy - out_xy
    L = float(np.hypot(d[0], d[1]))
    if not np.isfinite(L) or L < 4.0:
        return None, L
    u = d / L
    if u[0] < 0:                                             # 取接近图像向右
        u = -u
    c, s = float(u[0]), float(u[1])
    R = np.array([[c, s], [-s, c]], np.float64)
    sc = span / L
    mid = 0.5 * (out_xy + in_xy)
    ctr = np.array([w / 2.0, h / 2.0], np.float64)
    M = np.zeros((2, 3), np.float64)
    M[:, :2] = sc * R
    M[:, 2] = ctr - sc * (R @ mid)
    return M, L


def _apply(M, p):
    return (M[:, :2] @ np.asarray(p, float) + M[:, 2])


def _corner_models():
    """从（标定）人脸模型取左右眼内外眼角的 3D 坐标（mm，模型坐标系）。"""
    import geometry_features as GF
    GF.use_calibrated_face_model(enabled=True)
    import head_pose_3d as HP

    idx_map = {int(lm): i for i, lm in enumerate(HP.POSE_IDX)}
    out = {}
    for side, (lm_out, lm_in) in _SIDE_LM.items():
        try:
            o3 = np.asarray(HP.POSE_OBJ[idx_map[int(lm_out)]], float).copy()
            i3 = np.asarray(HP.POSE_OBJ[idx_map[int(lm_in)]], float).copy()
        except Exception:                                    # noqa: BLE001
            return None
        out[side] = (o3, i3)
    return out


def _eye_plane_basis(out3, in3):
    """眼眶平面局部基：u 沿眼角连线指向模型 +x（人脸右侧），v 近似 +y（向下）。"""
    d = out3 - in3
    L = float(np.linalg.norm(d))
    if not np.isfinite(L) or L < 1e-6:
        return None
    U = d / L
    if U[0] < 0:
        U = -U
    yv = np.array([0.0, 1.0, 0.0])
    V = yv - float(np.dot(yv, U)) * U
    nv = float(np.linalg.norm(V))
    if nv < 1e-6:
        return None
    V = V / nv
    return U, V, L


def eye_rectify_homography(out3, in3, R, t, W, H,
                           w=PATCH_W, h=PATCH_H, span=CORNER_SPAN):
    """3D 正脸透视校正：返回 (H, s_mm_per_patch_px)；失败返回 (None, None)。

    H（3×3）把 patch 像素 (u,v,1) 映射到原图像素：
      P_model(u,v) = mid + (u-cx)·s·U + (v-cy)·s·V
      p_img = K · (R·P_model + t)
    因此两眼角经 H⁻¹ 必落在 patch 固定坐标（_CORNERS_PATCH）。
    """
    import geometry_features as GF
    GF.use_calibrated_face_model(enabled=True)
    import head_pose_3d as HP

    R = np.asarray(R, float)
    t = np.asarray(t, float).reshape(3)
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        return None, None
    out3 = np.asarray(out3, float)
    in3 = np.asarray(in3, float)
    basis = _eye_plane_basis(out3, in3)
    if basis is None:
        return None, None
    U, V, L = basis
    mid = 0.5 * (out3 + in3)
    s = L / float(span)                                      # mm / patch px
    cx, cy = w / 2.0, h / 2.0
    cam = HP.camera_matrix(W, H)                             # f=W，与 solvePnP 一致
    h1 = cam @ (s * (R @ U))
    h2 = cam @ (s * (R @ V))
    h3 = cam @ (R @ (mid - cx * s * U - cy * s * V) + t)
    Hm = np.column_stack([h1, h2, h3])
    if not np.isfinite(Hm).all() or abs(float(np.linalg.det(Hm))) < 1e-12:
        return None, None
    return Hm, s


def _image_to_patch(Hm, p):
    """图像像素 → patch 像素（H⁻¹）。"""
    try:
        Hinv = np.linalg.inv(Hm)
    except Exception:                                        # noqa: BLE001
        return None
    q = Hinv @ np.array([float(p[0]), float(p[1]), 1.0])
    if abs(float(q[2])) < 1e-12:
        return None
    xy = np.array([q[0] / q[2], q[1] / q[2]], float)
    return xy if np.isfinite(xy).all() else None


# ── 观测眼角锚定（2026-12-28）────────────────────────────────────────────
# 为什么需要：eye_rectify_homography 的对齐基准是「模型 3D 眼角 + 头姿投影」出的眼角，
# 不是图像里真实测到的眼角。两者在大角度转头 / 小脸（模型比例与个体不符）时可差
# 10–20 px：实测 RP_negative_p17_7 左眼模型投影眼角与观测眼角差 20.5 / 11.8 px
# （眼宽 60.5 px，模型投影眼宽只有 47.3 px），导致 patch 中真实眼球整体右偏 ~120 px、
# 外眼角被裁到 480 画框之外；右眼角线还倾斜 ~10°。
# 修正：H' = Hm ∘ S（S 为 patch 平面内相似变换），把**观测**内/外眼角精确落到
# _CORNERS_PATCH；保留 Hm 由头姿给出的平面透视（yaw/pitch/roll 校正不变）。
ANCHOR_SCALE_MIN = 0.5
ANCHOR_SCALE_MAX = 2.0
ANCHOR_ANGLE_MAX_DEG = 30.0


def anchor_to_observed_corners(Hm, s_mm_per_px, side, c_out, c_in):
    """用观测（追踪）眼角重新锚定 3D 单应：返回 (Hn, s_new) 或 None（退回原 Hm）。

    c_out / c_in：该帧在**原图**里观测到的外/内眼角像素坐标（与 _SIDE_LM 同序）。
    超阈值（尺度 0.5–2.0、平面内转角 ≤30°）或数值异常 → 返回 None。
    """
    fixed = np.asarray(_CORNERS_PATCH[side], float)
    f_out, f_in = fixed[0], fixed[1]
    try:
        c_out = np.asarray(c_out, float); c_in = np.asarray(c_in, float)
        if not (np.isfinite(c_out).all() and np.isfinite(c_in).all()):
            return None
        Hinv = np.linalg.inv(Hm)
    except Exception:                                        # noqa: BLE001
        return None

    def _q(c):
        v = Hinv @ np.array([float(c[0]), float(c[1]), 1.0])
        if abs(float(v[2])) < 1e-12:
            return None
        q = v[:2] / v[2]
        return q if np.isfinite(q).all() else None

    q_o = _q(c_out); q_i = _q(c_in)
    if q_o is None or q_i is None:
        return None
    vf = f_in - f_out; vm = q_i - q_o
    lf = float(np.linalg.norm(vf)); lm = float(np.linalg.norm(vm))
    if lf < 1e-6 or lm < 1e-3:
        return None
    sc = lm / lf
    ang = np.arctan2(vm[1], vm[0]) - np.arctan2(vf[1], vf[0])
    ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
    if not (ANCHOR_SCALE_MIN <= sc <= ANCHOR_SCALE_MAX):
        return None
    if abs(ang) > np.radians(ANCHOR_ANGLE_MAX_DEG):
        return None
    c, sn = np.cos(ang) * sc, np.sin(ang) * sc
    tx = q_o[0] - (c * f_out[0] - sn * f_out[1])
    ty = q_o[1] - (sn * f_out[0] + c * f_out[1])
    S3 = np.array([[c, -sn, tx], [sn, c, ty], [0.0, 0.0, 1.0]])
    Hn = Hm @ S3
    if not np.isfinite(Hn).all() or abs(float(np.linalg.det(Hn))) < 1e-12:
        return None
    return Hn, float(s_mm_per_px) * float(sc)


def _side_spec(side, tracks, cr):
    """取一眼的轨迹数组：iris / out / in，缺数据返回 None。"""
    import extract_features as EF
    tag2lm = {v: k for k, v in EF.CORNER_TAGS.items()}
    iris_key = "left" if side == "l" else "right"
    t_iris = tracks.get(iris_key)
    out_lm = tag2lm[f"{side}_out"]
    in_lm = tag2lm[f"{side}_in"]
    if t_iris is None or cr.get(out_lm) is None or cr.get(in_lm) is None:
        return None
    iris = _interp_xy(t_iris[0], t_iris[1])
    out_xy = _interp_xy(cr[out_lm][0], cr[out_lm][1])
    in_xy = _interp_xy(cr[in_lm][0], cr[in_lm][1])
    if iris is None or out_xy is None or in_xy is None:
        return None
    iris_ok = np.asarray(t_iris[3], bool) & np.isfinite(np.asarray(t_iris[0], float)) \
        & np.isfinite(np.asarray(t_iris[1], float))
    # 2026-12-28：观测轨迹零相位平滑（与 visualize_features.track_trajectory 同一套 SG 7 帧/3 阶）：
    # 稳定视图的裁剪锚点（逐帧眼角）与 ④ 圈点都不再随帧间画质噪声浮动；IHIT_TRACK_SMOOTH=off 可关闭。
    try:
        import visualize_features as _VF
        iris = _VF.smooth_track_xy(iris)
        out_xy = _VF.smooth_track_xy(out_xy)
        in_xy = _VF.smooth_track_xy(in_xy)
    except Exception:                                        # noqa: BLE001
        pass
    return {"iris": iris, "out": out_xy, "in": in_xy, "iris_ok": iris_ok}


def _enhance(patch):
    """亮度通道轻度 unsharp mask（不改色调/几何），返回 BGR uint8。"""
    import cv2
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[..., 0].astype(np.float32)
    blur = cv2.GaussianBlur(y, (0, 0), SHARPEN_SIGMA)
    detail = np.clip(y - blur, -SHARPEN_CLIP, SHARPEN_CLIP)
    ycrcb[..., 0] = np.clip(y + SHARPEN_AMOUNT * detail, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _warp_affine(img, M):
    import cv2
    raw = cv2.warpAffine(img, M.astype(np.float32), (PATCH_W, PATCH_H),
                         flags=cv2.INTER_LANCZOS4,
                         borderMode=cv2.BORDER_REPLICATE)
    return _enhance(raw)


def _warp_homography(img, Hm):
    import cv2
    raw = cv2.warpPerspective(
        img, Hm.astype(np.float32), (PATCH_W, PATCH_H),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE)
    return _enhance(raw)


def _metric_from_iris(patch_xy, s_mm_per_px):
    """patch 坐标 → 3D 正脸口径眼位角（°）：x 向右为正、y 向上为正。"""
    if patch_xy is None:
        return None, None
    dx_mm = (float(patch_xy[0]) - PATCH_W / 2.0) * float(s_mm_per_px)
    dy_mm = (float(patch_xy[1]) - PATCH_H / 2.0) * float(s_mm_per_px)
    ax = np.degrees(np.arcsin(np.clip(dx_mm / R_EYE_MM, -0.999, 0.999)))
    # patch v 向下为正 → 取反，与既有口径「向上为正」一致
    ay = -np.degrees(np.arcsin(np.clip(dy_mm / R_EYE_MM, -0.999, 0.999)))
    return float(ax), float(ay)


def build_eye_views(job_dir, video_path, tracks, cr, n_frames,
                    pose_rt=None, progress_cb=None):
    """生成双眼逐帧稳定图（eyes/<side>/<frame>.jpg）与 3D 校正度量。

    pose_rt = (Rs, ts, ok)：每帧 solvePnP 的 R(3×3)、t(3)、成功掩码。
    返回 meta dict（写进 signals.json 的 eyes 字段），并写 eyes/metric3d.json。
    任何一眼失败只影响该眼（ok=False + reason），不抛异常。
    """
    result = {}
    specs = {}
    for side in ("l", "r"):
        sp = _side_spec(side, tracks, cr)
        if sp is None:
            result[side] = {"ok": False, "reason": "眼角或虹膜轨迹不可用"}
        else:
            specs[side] = sp
    if not specs:
        return result

    try:
        import cv2
    except Exception as exc:                                 # noqa: BLE001
        for side in specs:
            result[side] = {"ok": False, "reason": f"缺少图像依赖：{exc}"}
        return result

    corners3d = _corner_models()
    Rs = ts = ok_pose = None
    if pose_rt is not None:
        try:
            Rs, ts, ok_pose = pose_rt
            Rs = np.asarray(Rs, float)
            ts = np.asarray(ts, float)
            ok_pose = np.asarray(ok_pose, bool)
            if len(ok_pose) < n_frames:
                ok_pose = np.concatenate(
                    [ok_pose, np.zeros(n_frames - len(ok_pose), bool)])
        except Exception:                                    # noqa: BLE001
            Rs = ts = ok_pose = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        for side in specs:
            result[side] = {"ok": False, "reason": "无法重新打开原视频取帧"}
        return result

    out_dirs = {}
    stats = {}
    for side in specs:
        d = os.path.join(job_dir, "eyes", side)
        os.makedirs(d, exist_ok=True)
        out_dirs[side] = d
        stats[side] = {
            "saved": 0, "n_bytes": 0, "missing": [],
            "rect": 0, "fallback": 0,
            "iris": [None] * n_frames,
            "metric_x": np.full(n_frames, np.nan),
            "metric_y": np.full(n_frames, np.nan),
        }

    jpg_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):
        jpg_params += [int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
                       int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)]

    k = 0
    t_last = time.time()
    try:
        while k < n_frames:
            ok_read, img = cap.read()
            if not ok_read:
                break
            have_pose = bool(Rs is not None and k < len(ok_pose) and ok_pose[k])
            ih, iw = img.shape[:2]
            for side, sp in specs.items():
                st = stats[side]
                Hm = s = None
                if have_pose and corners3d is not None and side in corners3d:
                    o3, i3 = corners3d[side]
                    Hm, s = eye_rectify_homography(o3, i3, Rs[k], ts[k], iw, ih)
                if Hm is not None:
                    # 2026-12-28：用观测（逐帧追踪）眼角重新锚定到 patch 固定位置，
                    # 修正「模型投影眼角 ≠ 真实眼角」造成的整体偏移/裁切（见 anchor_to_observed_corners）
                    try:
                        _r = anchor_to_observed_corners(Hm, s, side, sp["out"][k], sp["in"][k])
                        if _r is not None:
                            Hm, s = _r
                    except Exception:                        # noqa: BLE001
                        pass
                    patch = _warp_homography(img, Hm)
                    st["rect"] += 1
                    if sp["iris_ok"][k]:
                        ip = _image_to_patch(Hm, sp["iris"][k])
                        if ip is not None:
                            st["iris"][k] = [round(float(ip[0]), 1),
                                             round(float(ip[1]), 1)]
                            ax, ay = _metric_from_iris(ip, s)
                            if np.isfinite(ax) and np.isfinite(ay):
                                st["metric_x"][k] = ax
                                st["metric_y"][k] = ay
                else:
                    M, _L = eye_patch_matrix(sp["out"][k], sp["in"][k])
                    if M is None:
                        st["missing"].append(k)
                        continue
                    patch = _warp_affine(img, M)
                    st["fallback"] += 1
                    if sp["iris_ok"][k]:
                        ip = _apply(M, sp["iris"][k])
                        if np.isfinite(ip).all():
                            st["iris"][k] = [round(float(ip[0]), 1),
                                             round(float(ip[1]), 1)]
                ok_j, buf = cv2.imencode(".jpg", patch, jpg_params)
                if not ok_j:
                    st["missing"].append(k)
                    continue
                path = os.path.join(out_dirs[side], f"{k:05d}.jpg")
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
                st["saved"] += 1
                st["n_bytes"] += os.path.getsize(path)
            k += 1
            if progress_cb and (k % 12 == 0 or time.time() - t_last > 0.5):
                t_last = time.time()
                try:
                    progress_cb(min(1.0, k / max(1, n_frames)))
                except Exception:                            # noqa: BLE001
                    pass
    finally:
        cap.release()

    if k < n_frames:
        for side in specs:
            stats[side]["missing"].extend(range(k, n_frames))

    metric_out = {}
    for side, sp in specs.items():
        st = stats[side]
        corners = _CORNERS_PATCH[side]
        base = {
            "ok": False, "width": PATCH_W, "height": PATCH_H,
            "span": CORNER_SPAN, "ring_r": IRIS_RING_R,
            "corners": corners,
        }
        if st["saved"] < 2:
            result[side] = dict(base, reason="有效帧不足，未生成稳定视图",
                                rendered=st["saved"], missing=st["missing"][:200])
            continue
        mode = "3d-homography" if st["rect"] > 0 else "2d-fallback"
        result[side] = dict(
            base, ok=True,
            n_frames=int(n_frames),
            rendered=int(st["saved"]),
            missing=st["missing"][:200],
            n_missing=len(st["missing"]),
            bytes=int(st["n_bytes"]),
            rectified=int(st["rect"]),
            fallback=int(st["fallback"]),
            rect_mode=mode,
            iris=st["iris"],
        )
        metric_out[side] = {
            "deg_x": [None if not np.isfinite(v) else round(float(v), 4)
                      for v in st["metric_x"]],
            "deg_y": [None if not np.isfinite(v) else round(float(v), 4)
                      for v in st["metric_y"]],
            "rectified": int(st["rect"]),
            "fallback": int(st["fallback"]),
            "n": int(n_frames),
        }
    try:
        with open(os.path.join(job_dir, "eyes", "metric3d.json"), "w",
                  encoding="utf-8") as f:
            json.dump(metric_out, f, ensure_ascii=False)
    except Exception:                                        # noqa: BLE001
        pass
    return result


# ═══════════════════════════════════════════════════════════════════
# 环内暗区二次定位（暗瞳等效圆）—— 逐帧 Otsu + 连通域 + 前后帧 Viterbi
# ═══════════════════════════════════════════════════════════════════
# 旧前端实现（web/app.js eyePupilBlob）逐帧独立：阈值 = p50 − 0.45·(p50−p5)，
# 从离追踪点最近的暗像素泛洪求连通域。实测（LL_positive_p5_2 等）两个问题：
#   ① 阈值偏低 → 瞳孔暗区被反光点/睑缘切成 2–3 块 → 种子落到碎片，半径塌成
#      6–16 px 的小圆，下一帧又跳回整块（r 帧间跳变 >25% 达 31/536 帧）；
#   ② 没有时间约束 → 单帧选块可任意跳（中心帧间抖动中位 4.5 px，p95 12.8 px）。
# 新方案：
#   ① 分割用环内灰度 Otsu（并夹在 p5+4 .. p50−2），瞳孔边界稳、碎片消失；
#   ② 每帧保留所有候选连通域（完整落在环内、面积合理、不触 ROI 边）；
#   ③ 全序列 Viterbi：转移代价惩罚 |Δr| 与「扣掉追踪点位移后的中心跳变」，
#      允许“无候选”状态（眨眼/闭眼帧），再由中值+离群剔除+短缺口插值收尾。
#   结果按 job 缓存到 eyes/pupil_blob_<side>.json（只用于显示层提示圈，
#   不进入眼位/眼速/增益链路）。
PB_MIN_AREA = 100           # 候选最小面积（px²）
PB_MAX_R_FRAC = 0.85        # 等效半径上限 = 0.85 × ring_r
PB_EPS_NONE = 1.55          # “无候选”状态代价
PB_W_DIST = 0.55            # 单帧：质心距追踪点 / R
PB_W_AREA = 0.35            # 单帧：−log(area / AREA_REF)
PB_W_TOUCH = 0.0            # 触 ROI 边的惩罚（暗团中心可离追踪点较远，故不罚）
PB_W_T_DIST = 2.2           # 转移：|Δc−Δip| / R
PB_W_T_DR = 4.0             # 转移：|log(r_t / r_{t−1})|
PB_T_DR_CAP = 0.25          # r 相对变化超过 25% → 线性加罚
PB_T_DIST_CAP = 0.10        # 中心相对位移超过 0.10R → 线性加罚
PB_AREA_REF = 2500.0
PB_MED_WIN = 5              # 时域中值窗
PB_OUTLIER_R = 0.25         # r 偏离时域中值 >25% → 判离群
PB_OUTLIER_C = 4.0          # 中心偏离时域中值 >4 px → 判离群


def _pb_otsu(vals):
    """一维 Otsu 阈值（vals: 0–255 灰度样本）。"""
    import numpy as np
    h = np.bincount(np.clip(vals.astype(int), 0, 255), minlength=256).astype(float)
    tot = h.sum()
    if tot <= 0:
        return 128.0
    mu = (h * np.arange(256)).sum() / tot
    w0 = 0.0
    s0 = 0.0
    best = -1.0
    thr = 128.0
    for k in range(256):
        w0 += h[k]
        s0 += k * h[k]
        if w0 <= 0 or w0 >= tot:
            continue
        w1 = tot - w0
        m0 = s0 / w0
        m1 = (mu * tot - s0) / w1
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best:
            best = v
            thr = k
    return thr


def _pb_candidates(gray, ip, R):
    """单帧 ROI（以 ip 为心、半径 R）内的暗区候选连通域。"""
    import numpy as np
    import cv2
    H, W = gray.shape
    x0 = max(0, int(np.floor(ip[0] - R)))
    x1 = min(W - 1, int(np.floor(ip[0] + R)))
    y0 = max(0, int(np.floor(ip[1] - R)))
    y1 = min(H - 1, int(np.floor(ip[1] + R)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    roi = gray[y0:y1 + 1, x0:x1 + 1]
    bh, bw = roi.shape
    yy, xx = np.mgrid[0:bh, 0:bw]
    inc = ((xx - (ip[0] - x0)) ** 2 + (yy - (ip[1] - y0)) ** 2) <= R * R
    vals = roi[inc]
    if vals.size < 100:
        return []
    p5, p50 = np.percentile(vals, [5, 50])
    thr = float(min(_pb_otsu(vals), p50 - 2.0))
    thr = max(thr, float(p5) + 4.0)
    mask = (inc & (roi < thr)).astype(np.uint8)
    num, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=4)
    out = []
    max_area = np.pi * (PB_MAX_R_FRAC * R) ** 2
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < PB_MIN_AREA or area > max_area:
            continue
        lb = stats[i, cv2.CC_STAT_LEFT]
        tb = stats[i, cv2.CC_STAT_TOP]
        wb = stats[i, cv2.CC_STAT_WIDTH]
        hb = stats[i, cv2.CC_STAT_HEIGHT]
        touch = bool(lb <= 0 or tb <= 0 or lb + wb >= bw or tb + hb >= bh)
        out.append(dict(cx=float(cent[i][0] + x0), cy=float(cent[i][1] + y0),
                        r=float(np.sqrt(area / np.pi)), area=area, touch=touch))
    return out


def _pb_viterbi(cands, ips, R):
    """cands: list[list[dict]]；ips: (n,2)。返回逐帧选中下标（−1 = 无）。"""
    import numpy as np
    T = len(cands)
    NONE = -1
    INF = 1e18

    def unary(t, s):
        c = cands[t][s]
        d = float(np.hypot(c["cx"] - ips[t][0], c["cy"] - ips[t][1])) / R
        return (PB_W_DIST * d + PB_W_AREA * (-np.log(max(c["area"], 1.0) / PB_AREA_REF))
                + (PB_W_TOUCH if c["touch"] else 0.0))

    states = [list(range(len(cands[t]))) + [NONE] for t in range(T)]
    prev = {}
    for s in states[0]:
        prev[s] = PB_EPS_NONE if s == NONE else unary(0, s)
    back = [dict() for _ in range(T)]
    for t in range(1, T):
        cur = {}
        dx = float(ips[t][0] - ips[t - 1][0])
        dy = float(ips[t][1] - ips[t - 1][1])
        for s in states[t]:
            best = INF
            bp = NONE
            for ps, pc in prev.items():
                if s == NONE and ps == NONE:
                    tr = 0.0
                elif s == NONE or ps == NONE:
                    tr = PB_EPS_NONE * 0.5
                else:
                    cp = cands[t - 1][ps]
                    cc = cands[t][s]
                    dd = float(np.hypot(cc["cx"] - (cp["cx"] + dx),
                                        cc["cy"] - (cp["cy"] + dy))) / R
                    dr = abs(float(np.log(max(cc["r"], 1e-3) / max(cp["r"], 1e-3))))
                    tr = PB_W_T_DIST * dd + PB_W_T_DR * dr
                    if dr > PB_T_DR_CAP:
                        tr += 35.0 * (dr - PB_T_DR_CAP)
                    if dd > PB_T_DIST_CAP:
                        tr += 35.0 * (dd - PB_T_DIST_CAP)
                v = pc + tr
                if v < best:
                    best = v
                    bp = ps
            cur[s] = best + (PB_EPS_NONE if s == NONE else unary(t, s))
            back[t][s] = bp
        prev = cur
    s = min(prev, key=prev.get)
    sel = [NONE] * T
    for t in range(T - 1, -1, -1):
        sel[t] = s
        if t > 0:
            s = back[t][s]
    return sel


def _pb_nanmed(a, w):
    import numpy as np
    b = np.full(len(a), np.nan)
    half = w // 2
    for i in range(len(a)):
        seg = a[max(0, i - half):i + half + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 2:
            b[i] = np.median(seg)
    return b


def _pb_smooth(cx, cy, r, ips):
    """时域中值 + 离群剔除 + 短缺口线性插值 + 3 点均值（对 c−ip 偏移做）。"""
    import numpy as np
    T = len(cx)
    ox = cx - ips[:, 0]
    oy = cy - ips[:, 1]
    mr = _pb_nanmed(r, PB_MED_WIN)
    mox = _pb_nanmed(ox, PB_MED_WIN)
    moy = _pb_nanmed(oy, PB_MED_WIN)
    bad = (~np.isfinite(r)) | (np.abs(r - mr) > PB_OUTLIER_R * np.maximum(mr, 1.0)) \
        | (np.abs(ox - mox) > PB_OUTLIER_C) | (np.abs(oy - moy) > PB_OUTLIER_C)
    out_r = np.where(bad, np.nan, r)
    out_ox = np.where(bad, np.nan, ox)
    out_oy = np.where(bad, np.nan, oy)
    idx = np.arange(T)
    for arr in (out_r, out_ox, out_oy):
        m = np.isfinite(arr)
        if m.sum() > 2 and m.sum() < T:
            arr[~m] = np.interp(idx[~m], idx[m], arr[m])

    def ma3(a):
        b = a.copy()
        if T >= 3:
            b[1:-1] = (a[:-2] + a[1:-1] + a[2:]) / 3.0
        return b

    return ma3(out_ox) + ips[:, 0], ma3(out_oy) + ips[:, 1], ma3(out_r)


def pupil_blob_track(job_dir, side, use_cache=True):
    """逐帧暗瞳等效圆轨迹（patch 坐标）。返回 dict 或 None。

    {"side","ring_r","n","track": [[cx,cy,r] | None, ...], "n_valid": int}
    """
    import numpy as np
    import cv2
    sig_p = os.path.join(job_dir, "signals.json")
    if not os.path.isfile(sig_p):
        return None
    try:
        with open(sig_p, "r", encoding="utf-8") as f:
            sig = json.load(f)
    except Exception:                                        # noqa: BLE001
        return None
    info = (sig.get("eyes") or {}).get(side) or {}
    if not info.get("ok"):
        return None
    ring_r = float(info.get("ring_r") or 42.0)
    n = int(sig.get("n_frames") or 0)
    iris = info.get("iris") or []
    if n <= 0:
        return None
    cache_p = os.path.join(job_dir, "eyes", f"pupil_blob_{side}.json")
    if use_cache and os.path.isfile(cache_p):
        try:
            with open(cache_p, "r", encoding="utf-8") as f:
                c = json.load(f)
            if int(c.get("n", -1)) == n and abs(float(c.get("ring_r", 0)) - ring_r) < 1e-6:
                return c
        except Exception:                                    # noqa: BLE001
            pass
    eye_dir = os.path.join(job_dir, "eyes", side)
    if not os.path.isdir(eye_dir):
        return None

    # 追踪点（patch 坐标）：NaN 用前向/后向填充
    ips = np.array([[np.nan, np.nan] if (i >= len(iris) or iris[i] is None)
                    else [float(iris[i][0]), float(iris[i][1])] for i in range(n)], float)
    for k in (0, 1):
        a = ips[:, k]
        m = np.isfinite(a)
        if m.sum() >= 2:
            a[~m] = np.interp(np.arange(n)[~m], np.arange(n)[m], a[m])
        else:
            return None

    def _gray(p):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            return None
        b, g, r_ = img[..., 0].astype(np.float32), img[..., 1].astype(np.float32), img[..., 2].astype(np.float32)
        return 0.114 * b + 0.587 * g + 0.299 * r_

    cands = []
    for t in range(n):
        p = os.path.join(eye_dir, f"{t:05d}.jpg")
        g = _gray(p) if os.path.isfile(p) else None
        cands.append([] if g is None else _pb_candidates(g, ips[t], ring_r))
    sel = _pb_viterbi(cands, ips, ring_r)
    cx = np.full(n, np.nan)
    cy = np.full(n, np.nan)
    rr = np.full(n, np.nan)
    for t in range(n):
        s = sel[t]
        if s >= 0:
            c = cands[t][s]
            cx[t], cy[t], rr[t] = c["cx"], c["cy"], c["r"]
    cx, cy, rr = _pb_smooth(cx, cy, rr, ips)
    track = []
    n_valid = 0
    for t in range(n):
        if np.isfinite(cx[t]) and np.isfinite(cy[t]) and np.isfinite(rr[t]):
            track.append([round(float(cx[t]), 2), round(float(cy[t]), 2), round(float(rr[t]), 2)])
            n_valid += 1
        else:
            track.append(None)
    out = {"side": side, "ring_r": ring_r, "n": n, "track": track,
           "n_valid": int(n_valid)}
    try:
        os.makedirs(os.path.dirname(cache_p), exist_ok=True)
        with open(cache_p + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(cache_p + ".part", cache_p)
    except Exception:                                        # noqa: BLE001
        pass
    return out


# ═══════════════════════════════════════════════════════════════════
# 实验功能（2026-12-29）：部分弧几何拟合瞳孔圆（pupil_arc_track）
# ═══════════════════════════════════════════════════════════════════
# 与 pupil_blob_track（Otsu 暗区连通域 → 面积等效圆）并行，供前端实验开关选用。
# 流程：
#   1) ROI 内按直方图做 1D 3-means，取「最暗簇 vs 虹膜/阴影簇」中点作阈值
#      （Otsu 二类会把暗虹膜、睑影并进暗区，暗核阈值更稳）；
#   2) 平滑 → 阈值化 → 闭运算 + 填洞（反光点），取离追踪点最近的暗核连通域；
#   3) 轮廓点做带约束的 RANSAC 圆拟合：
#        r ≥ max(0.15R, 0.45×暗核最大跨度)（防止只拟合上下端小弧）、
#        r ≤ 0.95R、圆心距追踪点 ≤ 0.55R、内点 ±1.6px、弧跨 ≥120°、rms ≤1.6px；
#      参数 LS 精修；圆心距暗核质心 >0.28R 判为欠定（两端短弧圆心漂移）→ 弃帧；
#   4) 时域：(c−ip, r) 中值门控（4px / 18% r）→ 仅补 ≤12 帧短缺口 → 轻平滑；
#      输出每帧 [cx,cy,r] 或 None（None 时前端回退旧暗区圆）。
# 仅显示层实验，不参与眼位/速度/增益/扫视任何数值链路。
PA_MIN_AREA = 60.0
PA_RMIN_FRAC = 0.15
PA_RMAX_FRAC = 0.95
PA_EXT_FLOOR = 0.45
PA_MAX_CTR_FRAC = 0.55
PA_MAX_CTR_CTR_FRAC = 0.28
PA_RANSAC_N = 180
PA_PTS_MAX = 150
PA_TOL = 1.6
PA_MIN_SPAN = 120.0
PA_MAX_RMS = 1.6
PA_MIN_NINL = 15
PA_MED_WIN = 9
PA_OUTLIER_C = 4.0
PA_OUTLIER_R = 0.18
PA_MAX_GAP = 12
PA_SMOOTH_WIN = 9
PA_VERSION = 1


def _pa_thresh3(vals):
    """1D 3-means（直方图加速）：返回 (最低簇与中簇中点阈值, 暗核/虹膜对比度)。"""
    h = np.bincount(np.clip(vals, 0, 255).astype(np.int32), minlength=256).astype(np.float64)
    tot = float(h.sum())
    if tot <= 0:
        return None, 0.0
    xs = np.arange(256, dtype=np.float64)
    cs = np.cumsum(h)

    def _q(p):
        return float(np.searchsorted(cs, p * tot))

    c = np.array([_q(0.05), _q(0.45), _q(0.85)], float)
    for _ in range(15):
        b0 = 0.5 * (c[0] + c[1])
        b1 = 0.5 * (c[1] + c[2])
        masks = (xs < b0, (xs >= b0) & (xs < b1), xs >= b1)
        ne = c.copy()
        for k, m in enumerate(masks):
            w = float(h[m].sum())
            if w > 0:
                ne[k] = float((xs[m] * h[m]).sum() / w)
        if np.max(np.abs(ne - c)) < 0.2:
            c = ne
            break
        c = np.sort(ne)
    c = np.sort(c)
    return float(0.5 * (c[0] + c[1])), float(c[1] - c[0])


def _pa_fit_frame(gray, ip, R):
    """单帧：暗核分割 + 约束 RANSAC 部分弧圆拟合；失败返回 None。"""
    import cv2
    import math
    H, W = gray.shape
    x0 = max(0, int(math.floor(ip[0] - R)))
    x1 = min(W - 1, int(math.floor(ip[0] + R)))
    y0 = max(0, int(math.floor(ip[1] - R)))
    y1 = min(H - 1, int(math.floor(ip[1] + R)))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    roi = gray[y0:y1 + 1, x0:x1 + 1]
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    inc = ((xx - ip[0]) ** 2 + (yy - ip[1]) ** 2) <= R * R
    vals = roi[inc]
    if vals.size < 120:
        return None
    thr, sep = _pa_thresh3(vals)
    if thr is None or sep < 8.0:
        return None
    gb = cv2.GaussianBlur(gray, (0, 0), 1.0)
    m = (inc & (gb[y0:y1 + 1, x0:x1 + 1] < thr)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    inv = (1 - m).astype(np.uint8)
    pad = cv2.copyMakeBorder(inv, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(pad, None, (0, 0), 2)
    m = m | (pad[1:-1, 1:-1] == 1).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=4)
    if num < 2:
        return None
    best = None
    for i in range(1, num):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < PA_MIN_AREA:
            continue
        c = cent[i] + np.array([x0, y0])
        d = float(np.hypot(c[0] - ip[0], c[1] - ip[1]))
        if d > 0.85 * R:
            continue
        sc = a * (1.0 - 0.35 * d / R)
        if best is None or sc > best[0]:
            best = (sc, i, c)
    if best is None:
        return None
    _, i, c = best
    mm = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack(cnts).reshape(-1, 2).astype(np.float64) + np.array([x0, y0], float)
    if len(pts) < 20:
        return None
    if len(pts) > PA_PTS_MAX:
        idx = np.linspace(0, len(pts) - 1, PA_PTS_MAX).astype(int)
        sub = pts[idx]
    else:
        sub = pts
    ext = max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min())
    rmin = max(8.0, PA_RMIN_FRAC * R, PA_EXT_FLOOR * ext)
    rmax = PA_RMAX_FRAC * R
    max_ctr = PA_MAX_CTR_FRAC * R
    rng = np.random.default_rng(0)
    M = len(sub)
    tri = rng.integers(0, M, size=(PA_RANSAC_N, 3))
    p1 = sub[tri[:, 0]]
    p2 = sub[tri[:, 1]]
    p3 = sub[tri[:, 2]]
    x1_, y1_ = p1[:, 0], p1[:, 1]
    x2_, y2_ = p2[:, 0], p2[:, 1]
    x3_, y3_ = p3[:, 0], p3[:, 1]
    d = 2.0 * (x1_ * (y2_ - y3_) + x2_ * (y3_ - y1_) + x3_ * (y1_ - y2_))
    ok = np.abs(d) > 1e-3
    if int(ok.sum()) < 5:
        return None
    x1_, y1_, x2_, y2_, x3_, y3_, d = (x1_[ok], y1_[ok], x2_[ok], y2_[ok],
                                       x3_[ok], y3_[ok], d[ok])
    s1 = x1_ ** 2 + y1_ ** 2
    s2 = x2_ ** 2 + y2_ ** 2
    s3 = x3_ ** 2 + y3_ ** 2
    cx = (s1 * (y2_ - y3_) + s2 * (y3_ - y1_) + s3 * (y1_ - y2_)) / d
    cy = (s1 * (x3_ - x2_) + s2 * (x1_ - x3_) + s3 * (x2_ - x1_)) / d
    rr = np.hypot(x1_ - cx, y1_ - cy)
    good = ((rr >= rmin) & (rr <= rmax)
            & (np.hypot(cx - ip[0], cy - ip[1]) <= max_ctr))
    if int(good.sum()) < 4:
        return None
    cx, cy, rr = cx[good], cy[good], rr[good]
    dx = sub[None, :, 0] - cx[:, None]
    dy = sub[None, :, 1] - cy[:, None]
    cnt = (np.abs(np.hypot(dx, dy) - rr[:, None]) <= PA_TOL).sum(axis=1)
    order = np.argsort(-cnt)[:5]
    bestfit = None
    for k in order:
        ccx, ccy, cr = float(cx[k]), float(cy[k]), float(rr[k])
        for _ in range(4):
            dd = np.hypot(sub[:, 0] - ccx, sub[:, 1] - ccy) - cr
            inl = np.abs(dd) <= PA_TOL
            if int(inl.sum()) < 8:
                break
            X = sub[inl, 0]
            Y = sub[inl, 1]
            A = np.c_[2 * X, 2 * Y, np.ones(len(X))]
            b = X ** 2 + Y ** 2
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
            ncx, ncy = float(sol[0]), float(sol[1])
            nr = float(np.sqrt(max(1e-6, float(sol[2]) + ncx * ncx + ncy * ncy)))
            if not (np.isfinite(ncx) and np.isfinite(ncy) and np.isfinite(nr)):
                break
            ccx, ccy, cr = ncx, ncy, nr
        dd = np.hypot(sub[:, 0] - ccx, sub[:, 1] - ccy) - cr
        inl = np.abs(dd) <= PA_TOL
        ninl = int(inl.sum())
        if ninl < PA_MIN_NINL:
            continue
        if not (rmin <= cr <= rmax) or math.hypot(ccx - ip[0], ccy - ip[1]) > max_ctr:
            continue
        # 暗核质心距离门槛：只用两端短弧时圆心会纵向漂（欠定），一律弃帧交给时域/回退
        if math.hypot(ccx - c[0], ccy - c[1]) > PA_MAX_CTR_CTR_FRAC * R:
            continue
        ang = np.arctan2(sub[inl, 1] - ccy, sub[inl, 0] - ccx)
        a = np.sort(ang)
        span = 360.0 - float(np.max(np.diff(np.r_[a, a[0] + 2 * np.pi]))) * 180.0 / np.pi
        rms = float(np.sqrt(np.mean(dd[inl] ** 2)))
        if span < PA_MIN_SPAN or rms > PA_MAX_RMS:
            continue
        score = ninl * (0.35 + span / 360.0) * (1.0 - min(rms / 2.5, 0.9))
        if bestfit is None or score > bestfit["score"]:
            bestfit = dict(cx=float(ccx), cy=float(ccy), r=float(cr), ninl=ninl,
                           span=float(span), rms=float(rms), score=float(score))
    return bestfit


def _pa_fill_gaps(a, max_gap):
    """仅线性插值长度 ≤ max_gap 的 NaN 缺口；更长的保持 NaN。"""
    n = len(a)
    out = np.array(a, float)
    i = 0
    while i < n:
        if np.isfinite(out[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isfinite(out[j]):
            j += 1
        gap = j - i
        if gap <= max_gap and i > 0 and j < n and gap > 0:
            left, right = out[i - 1], out[j]
            for k in range(gap):
                out[i + k] = left + (right - left) * (k + 1) / (gap + 1)
        i = j
    return out


def _pa_nanmed(a, w):
    n = len(a)
    b = np.full(n, np.nan)
    h = w // 2
    for i in range(n):
        seg = a[max(0, i - h):i + h + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 2:
            b[i] = float(np.median(seg))
    return b


def pupil_arc_track(job_dir, side, use_cache=True):
    """实验：部分弧几何拟合瞳孔圆轨迹（patch 坐标）。返回 dict 或 None。

    {"side","ring_r","n","track": [[cx,cy,r] | None, ...], "n_valid","n_raw",
     "reliable": bool, "valid_frac": float, "step_med": float, "method":"arc_geom_v1"}
    """
    import cv2
    sig_p = os.path.join(job_dir, "signals.json")
    if not os.path.isfile(sig_p):
        return None
    try:
        with open(sig_p, "r", encoding="utf-8") as f:
            sig = json.load(f)
    except Exception:                                        # noqa: BLE001
        return None
    info = (sig.get("eyes") or {}).get(side) or {}
    if not info.get("ok"):
        return None
    ring_r = float(info.get("ring_r") or 42.0)
    n = int(sig.get("n_frames") or 0)
    iris = info.get("iris") or []
    if n <= 0:
        return None
    cache_p = os.path.join(job_dir, "eyes", f"pupil_arc_{side}.json")
    if use_cache and os.path.isfile(cache_p):
        try:
            with open(cache_p, "r", encoding="utf-8") as f:
                c = json.load(f)
            if (int(c.get("n", -1)) == n
                    and abs(float(c.get("ring_r", 0)) - ring_r) < 1e-6
                    and int(c.get("version", -1)) == PA_VERSION):
                return c
        except Exception:                                    # noqa: BLE001
            pass
    eye_dir = os.path.join(job_dir, "eyes", side)
    if not os.path.isdir(eye_dir):
        return None
    ips = np.array([[np.nan, np.nan] if (i >= len(iris) or iris[i] is None)
                    else [float(iris[i][0]), float(iris[i][1])] for i in range(n)], float)
    for k in (0, 1):
        a = ips[:, k]
        m = np.isfinite(a)
        if m.sum() >= 2:
            a[~m] = np.interp(np.arange(n)[~m], np.arange(n)[m], a[m])
        else:
            return None

    def _gray(p):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            return None
        b, g, r_ = (img[..., 0].astype(np.float32), img[..., 1].astype(np.float32),
                    img[..., 2].astype(np.float32))
        return 0.114 * b + 0.587 * g + 0.299 * r_

    ox = np.full(n, np.nan)
    oy = np.full(n, np.nan)
    rr = np.full(n, np.nan)
    n_raw = 0
    for t in range(n):
        p = os.path.join(eye_dir, f"{t:05d}.jpg")
        if not os.path.isfile(p):
            continue
        g = _gray(p)
        if g is None:
            continue
        fit = _pa_fit_frame(g, ips[t], ring_r)
        if fit is None:
            continue
        ox[t] = fit["cx"] - ips[t, 0]
        oy[t] = fit["cy"] - ips[t, 1]
        rr[t] = fit["r"]
        n_raw += 1
    # 时域：中值门控 → 仅补短缺口 → 轻平滑（SG 一次，保形）
    mox = _pa_nanmed(ox, PA_MED_WIN)
    moy = _pa_nanmed(oy, PA_MED_WIN)
    mr = _pa_nanmed(rr, PA_MED_WIN)
    bad = ((~np.isfinite(ox)) | (np.abs(ox - mox) > PA_OUTLIER_C)
           | (np.abs(oy - moy) > PA_OUTLIER_C)
           | (np.abs(rr - mr) > PA_OUTLIER_R * np.maximum(mr, 1.0)))
    ox = np.where(bad, np.nan, ox)
    oy = np.where(bad, np.nan, oy)
    rr = np.where(bad, np.nan, rr)
    ox = _pa_fill_gaps(ox, PA_MAX_GAP)
    oy = _pa_fill_gaps(oy, PA_MAX_GAP)
    rr = _pa_fill_gaps(rr, PA_MAX_GAP)
    valid = np.isfinite(ox) & np.isfinite(oy) & np.isfinite(rr)
    valid_frac = float(valid.mean()) if n > 0 else 0.0

    def _smooth(a):
        b = a.copy()
        if valid.sum() >= 5:
            idx = np.arange(n)
            filled = b.copy()
            if valid.any() and not valid.all():
                filled[~valid] = np.interp(idx[~valid], idx[valid], b[valid])
            try:
                from scipy.signal import savgol_filter
                w = min(PA_SMOOTH_WIN, (n // 2) * 2 - 1)
                if w >= 5:
                    sm = savgol_filter(filled, w, 2, mode="interp")
                    b = np.where(valid, sm, np.nan)
            except Exception:                                # noqa: BLE001
                pass
        return b

    ox_s, oy_s, rr_s = _smooth(ox), _smooth(oy), _smooth(rr)
    track = []
    n_valid = 0
    for t in range(n):
        if np.isfinite(ox_s[t]) and np.isfinite(oy_s[t]) and np.isfinite(rr_s[t]):
            track.append([round(float(ox_s[t] + ips[t, 0]), 2),
                          round(float(oy_s[t] + ips[t, 1]), 2),
                          round(float(rr_s[t]), 2)])
            n_valid += 1
        else:
            track.append(None)
    steps = []
    for t in range(n - 1):
        if track[t] and track[t + 1]:
            steps.append(float(np.hypot(track[t + 1][0] - track[t][0],
                                        track[t + 1][1] - track[t][1])))
    step_med = float(np.median(steps)) if steps else float("nan")
    reliable = bool(valid_frac >= 0.55 and
                    (not np.isfinite(step_med) or step_med <= 3.0))
    out = {"side": side, "ring_r": ring_r, "n": n, "track": track,
           "n_valid": int(n_valid), "n_raw": int(n_raw), "reliable": reliable,
           "valid_frac": round(valid_frac, 3),
           "step_med": (round(step_med, 3) if np.isfinite(step_med) else None),
           "method": "arc_geom_v1", "version": PA_VERSION}
    try:
        os.makedirs(os.path.dirname(cache_p), exist_ok=True)
        with open(cache_p + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(cache_p + ".part", cache_p)
    except Exception:                                        # noqa: BLE001
        pass
    return out
