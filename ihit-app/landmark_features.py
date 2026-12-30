"""
共享特征计算：序列插值 / 头部姿态(solvePnP) / 眼裂归一化 / 帧级质量标记。

纯函数，供瞳孔轨迹导出(export_pupil_trajectory.py)、模糊标记重算
(tools/recompute_blur_flags.py) 等下游使用。
"""

import cv2
import numpy as np

# ── solvePnP 6 点模型 ─────────────────────────────────────────────
# MediaPipe FaceMesh 关键点索引：鼻尖 / 下巴 / 左眼外角 / 右眼外角 / 左嘴角 / 右嘴角
POSE_IDX = [1, 152, 33, 263, 61, 291]

# 通用 6 点 3D 面部模型。采用 y 向下（与图像坐标一致）的约定，
# 使正对镜头时旋转接近单位阵、欧拉角连续无翻转（单位任意，仅相对几何影响旋转）。
POSE_3D = np.array([
    [0.0, 0.0, 0.0],       # 鼻尖 1
    [0.0, 100.0, -10.0],   # 下巴 152（下方）
    [-60.0, -50.0, -20.0], # 左眼外角 33（左、上）
    [60.0, -50.0, -20.0],  # 右眼外角 263（右、上）
    [-35.0, 40.0, -15.0],  # 左嘴角 61（左、下）
    [35.0, 40.0, -15.0],   # 右嘴角 291（右、下）
], dtype=np.float64)

# ── 眼部索引（复用提取脚本中的眼角/眼睑组合）────────────────────
L_LID = (159, 145)   # 左眼上/下眼睑
L_COR = (33, 133)    # 左眼内外眼角
R_LID = (386, 374)   # 右眼上/下眼睑
R_COR = (263, 362)   # 右眼内外眼角

# ── 质量标记阈值 ─────────────────────────────────────────────────
EAR_THRESHOLD      = 0.20    # 眨眼：平均 EAR 低于此值
# 模糊判定：不同素材的绝对锐度差异极大，固定阈值会把整段素材误判为模糊。
# 实测 Laplacian 方差（灰度图）：
#   p1 1280x1024@190 中位约 19（17~27）   p2 640x480@480 中位约 24（16~37）
#   p8 1024x768@190  中位约  8（ 7~ 8）   p9 1024x768@190 中位约 6（5.7~6.6）
# 若沿用固定阈值 15，p8/p9 会 100% 命中，导致置信度被整体乘 0.5。
# 故改为「相对片段自身中位数」判定，见 blur_threshold_from()。
BLUR_THRESHOLD     = 15.0    # 绝对阈值，仅作为上限与单帧调用的默认值
BLUR_REL_FACTOR    = 0.5     # 相对阈值：低于片段内中位数的这一比例即判模糊
BLUR_ABS_FLOOR     = 5.0     # 绝对下限：兜住「整段偏暗/失焦」的极端情况
# 本实验相机贴近人脸、面部几乎铺满画面，静止时关键点即贴近边缘，
# 故出框定义为关键点实际越出画面边界（余量 0px），而非"接近边缘"。
OUT_OF_FRAME_MARGIN = 0


def interpolate_sequence(seq):
    """线性插值修复 None 值（仅用于可视化 / 裁剪边界，不污染定量数据）。

    支持任意列数的序列（2 坐标 / 3 姿态角 / 4 归一化眼坐标）。
    """
    ref = next((x for x in seq if x is not None), [0.0, 0.0])
    ncol = len(ref)
    arr = np.array(
        [x if x is not None else [np.nan] * ncol for x in seq],
        dtype=float
    )
    for col in range(arr.shape[1]):
        vals = arr[:, col]
        nans = np.isnan(vals)
        if nans.any() and (~nans).any():
            idx = np.arange(len(vals))
            vals[nans] = np.interp(idx[nans], idx[~nans], vals[~nans])
            arr[:, col] = vals
    return arr.tolist()


def estimate_head_pose(landmarks, W, H):
    """MediaPipe 6 点 solvePnP → (pitch, roll) 度；关键点缺失返回 None。

    注意：6 点近共面模型对绕 y 轴的旋转（水平转头 / yaw）深度不可观，
    实测所有片段 yaw 变化均 <7°，故不输出。水平转头由鼻尖 2D 位移覆盖。
    这里 pitch 绕图像 x 轴（点头/垂直转头，可靠），roll 绕图像 z 轴（侧倾）。
    """
    pts = np.array(
        [[landmarks[i].x * W, landmarks[i].y * H] for i in POSE_IDX],
        dtype=np.float64
    )
    cam = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, _ = cv2.solvePnP(POSE_3D, pts, cam, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    pitch = np.arctan2(rmat[2, 1], rmat[2, 2])   # 绕 x 轴
    roll = np.arctan2(rmat[1, 0], rmat[0, 0])    # 绕 z 轴
    return (float(np.degrees(pitch)), float(np.degrees(roll)))


def eye_aspect_ratio(landmarks, lid, cor):
    """简化 EAR = 上下眼睑距离 / 内外眼角距离（睁眼约 0.2~0.4，闭眼趋近 0）"""
    a = np.hypot(landmarks[lid[0]].x - landmarks[lid[1]].x,
                 landmarks[lid[0]].y - landmarks[lid[1]].y)
    b = np.hypot(landmarks[cor[0]].x - landmarks[cor[1]].x,
                 landmarks[cor[0]].y - landmarks[cor[1]].y)
    if b <= 0:
        return 0.0
    return float(a / b)


def normalize_eyes(l_pupil, r_pupil, landmarks, W, H):
    """双眼瞳孔像素坐标 → 相对各自眼眶中心、除以各自眼裂宽度的归一化坐标。

    返回 (lx, ly, rx, ry)，无量纲。消除拍摄距离 / 人脸尺度带来的像素位移偏差。
    """
    def eye_geom(cor_l, cor_r):
        p1 = np.array([landmarks[cor_l].x * W, landmarks[cor_l].y * H])
        p2 = np.array([landmarks[cor_r].x * W, landmarks[cor_r].y * H])
        return (p1 + p2) / 2, np.linalg.norm(p2 - p1)

    def norm_pt(p, center, width):
        if width <= 0:
            return (0.0, 0.0)
        return ((p[0] - center[0]) / width, (p[1] - center[1]) / width)

    lc, lw = eye_geom(*L_COR)
    rc, rw = eye_geom(*R_COR)
    lx, ly = norm_pt(l_pupil, lc, lw)
    rx, ry = norm_pt(r_pupil, rc, rw)
    return [lx, ly, rx, ry]


def frame_sharpness(gray):
    """单帧清晰度 = 灰度图 Laplacian 方差（越大越锐）。gray 为空返回 nan。"""
    if gray is None or getattr(gray, "size", 0) == 0:
        return float("nan")
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blur_threshold_from(sharpness_values):
    """按片段内清晰度分布自适应求模糊阈值。

    公式：min(BLUR_THRESHOLD, max(BLUR_ABS_FLOOR, BLUR_REL_FACTOR * 中位数))

    外层取 min 是刻意的——**新阈值永远不高于旧的固定阈值**，所以
    「只减不增」：已处理过的素材结果完全不变，只修正绝对锐度偏低的素材。
    BLUR_ABS_FLOOR 用于兜住整段偏暗/失焦的极端情况（此时中位数趋近 0，
    纯相对阈值会退化成 0 而漏报）。
    """
    vals = [v for v in sharpness_values if v is not None and np.isfinite(v)]
    if not vals:
        return BLUR_THRESHOLD
    thr = max(BLUR_ABS_FLOOR, BLUR_REL_FACTOR * float(np.median(vals)))
    return float(min(BLUR_THRESHOLD, thr))


def quality_flags(landmarks, gray, W, H, blur_thr=None, sharpness=None):
    """帧级质量标记。landmarks=None 时仅标记 missing；其余标记需检测到人脸。

    blur_thr=None  → 用模块默认 BLUR_THRESHOLD（向后兼容）
    sharpness      → 已算好的清晰度，传入可避免重复计算 Laplacian（最贵的一步）

    返回 dict: missing / out_of_frame / blink / blur（均为 bool）。
    """
    flags = {"missing": landmarks is None, "out_of_frame": False, "blink": False, "blur": False}
    if landmarks is None:
        return flags

    if sharpness is not None and np.isfinite(sharpness):
        s = float(sharpness)
    elif gray is not None and gray.size > 0:
        s = frame_sharpness(gray)
    else:
        s = None
    if s is not None:
        flags["blur"] = s < (BLUR_THRESHOLD if blur_thr is None else blur_thr)

    m = OUT_OF_FRAME_MARGIN
    for i in [1, 152, 33, 133, 263, 362]:
        x, y = landmarks[i].x * W, landmarks[i].y * H
        if x < m or x > W - m or y < m or y > H - m:
            flags["out_of_frame"] = True
            break

    flags["blink"] = (eye_aspect_ratio(landmarks, L_LID, L_COR)
                      + eye_aspect_ratio(landmarks, R_LID, R_COR)) / 2 < EAR_THRESHOLD
    return flags
