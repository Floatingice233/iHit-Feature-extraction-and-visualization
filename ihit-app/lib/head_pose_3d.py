"""
3D 头姿 + 眼动残差：一次解决两个问题。

── 问题 1：垂直半规管无法分析 ──
`theta_head_deg` 是由鼻尖**横向**位移解出的 yaw，只对水平半规管有效。
垂直半规管的头动平面是三维的（yaw+pitch+roll 耦合），2D 投影轴近似不成立
（实测 LP/RA 符号反了、RP 接近 0，见 `结果-端到端流水线-全量运行.md` §8）。

── 问题 2：头转动耦合项 ──
「瞳孔相对内眼角中点」含一个几何耦合项 c = dz/R_eye，使绝对增益无法确定。

── 本模块的做法 ──
用**刚性面部关键点**（眼角/鼻翼/嘴角/下巴/鼻梁，**不含虹膜**）做 solvePnP，
得到完整 6DoF 头姿 (R, t)。然后：

  期望瞳孔位置 = project( R_t · X_pupil_ref + t_t )
  其中 X_pupil_ref 是**参考帧**（最接近正面）的瞳孔反投影到 3D 的位置。

  眼动残差 = 实测瞳孔 − 期望瞳孔位置

这个残差回答的是「**如果眼球刚性固连在头上，瞳孔会投影到哪里**」——
所以它**按构造消掉了头转动耦合项**，剩下的就是眼球自身的转动。

── 3D 模型 ──
MediaPipe 包里没有 canonical_face_model.obj（`face_geometry` 是空目录），
所以本模块用**人体测量值**手工建了一个 17 点模型。
坐标系：原点=内眼角中点，x 向右，y 向下，z 朝向相机（mm）。
关键是要有**足够的深度跨度**（鼻尖 +25mm vs 外眼角 −4mm）—— 这正是
既有的 6 点近共面模型 yaw 不可观的原因。

⚠️ 模型是手工的，**必须先通过验证才能用**：
用它算出的水平半规管结果应能复现 `theta_head_deg` 的 r = −0.65 / −0.87。
验证脚本见 `validate_head_pose3d.py`。
"""

import numpy as np
import cv2

# ── 3D 面部模型（mm，原点=内眼角中点，x右/y下/z朝相机）─────────────
# 依据：内眼角距 31mm、外眼角距 88mm、鼻尖前突约 25mm、外眼角比内眼角靠后约 4mm、
#       鼻翼宽 34mm、嘴角宽 50mm、下巴在眼线下约 78mm。
# 括号里是该点的解剖学依据，便于日后核对。
POSE3D_FULL = {
    1:   (0.0,  20.0,  25.0),   # 鼻尖（前突 25mm，眼线下 20mm）
    4:   (0.0,  22.0,  24.0),   # 鼻尖下
    5:   (0.0,  26.0,  20.0),   # 鼻底
    6:   (0.0,  28.0,  17.0),
    168: (0.0,  -8.0,   6.0),   # 鼻梁顶 nasion（眼线上 8mm，前突 6mm）
    195: (0.0, -14.0,   2.0),   # 鼻梁中
    197: (0.0,  -4.0,   4.0),
    133: (-15.5, -5.0,  0.0),   # 左内眼角（内眼角距 31mm）
    362: (15.5,  -5.0,  0.0),   # 右内眼角
    33:  (-44.0, -5.0, -4.0),   # 左外眼角（外眼角距 88mm，靠后 4mm）
    263: (44.0,  -5.0, -4.0),   # 右外眼角
    236: (-17.0, 13.0, 12.0),   # 左鼻翼（鼻翼宽 34mm）
    456: (17.0,  13.0, 12.0),   # 右鼻翼
    61:  (-25.0, 48.0,  2.0),   # 左嘴角（口宽 50mm，眼线下 48mm）
    291: (25.0,  48.0,  2.0),   # 右嘴角
    13:  (0.0,  38.0,  10.0),   # 上唇
    14:  (0.0,  50.0,   6.0),   # 下唇
    152: (0.0,  78.0,  -6.0),   # 下巴（眼线下 78mm）
}

# 用于 PnP 的关键点（全部刚性、不含虹膜）
POSE_IDX = sorted(POSE3D_FULL.keys())
POSE_OBJ = np.array([POSE3D_FULL[i] for i in POSE_IDX], dtype=np.float64)

# 眼球旋转中心的 3D 位置（左右各一）：眼线外侧约 30mm、深约 12mm
EYE_CENTER_3D = {"left": (-30.0, -5.0, -12.0), "right": (30.0, -5.0, -12.0)}
# 虹膜关键点索引（仅用于取实测瞳孔位置，**不参与 PnP**）
IRIS_IDX = {"left": 468, "right": 473}


def camera_matrix(W, H, f_ratio=1.0):
    """相机内参。f_ratio=1.0 时 f = W（与既有 solvePnP 约定一致）。"""
    f = float(W) * f_ratio
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]], dtype=np.float64)


def smooth_landmark_stack(seq, win=9, n_pts=478):
    """对逐帧关键点做**居中滑动平均**，压掉帧间抖动。

    ── 为什么需要 ──
    实测各关键点抖动（归一化单位）：虹膜 0.012 < 眼角 0.014~0.017 <
    鼻梁 0.018 < **鼻尖 0.026~0.030（虹膜的 2.5 倍）**。
    而鼻尖是 PnP 提供**深度线索**的关键点（去掉 yaw 就不可观），
    所以它的噪声会直接注入 yaw / pitch。

    ── 为什么安全 ──
    头动是低频平滑运动（vHIT 脉冲带宽 < ~10 Hz），抖动是高频白噪声。
    实测（24 片段 × 5 窗口）：平滑使 |r| 从 0.938/0.902 提升到
    0.990/0.976，而**增益几乎不变**（0.454→0.453、0.858→0.841，偏差 <2%）
    —— 线性滤波同时作用于头、眼两路，比值被保留。

    seq: list，每项是 (N,2) 数组或 None（None 表示该帧没检出）。
    返回同样长度的 list；None 帧仍为 None（不改变有效性语义）。
    """
    if win is None or win <= 1:
        return seq
    import pandas as _pd
    T = len(seq)
    if T == 0:
        return seq
    P = np.full((T, n_pts, 2), np.nan, dtype=np.float64)
    for t, a in enumerate(seq):
        if a is None:
            continue
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 2 and a.shape[0] >= n_pts and a.shape[1] >= 2:
            P[t] = a[:n_pts, :2]
    df = _pd.DataFrame(P.reshape(T, n_pts * 2))
    S = df.rolling(win, center=True, min_periods=1).mean().values.reshape(T, n_pts, 2)
    return [S[t] if seq[t] is not None else None for t in range(T)]


def load_calibrated_model(path, back=10.0):
    """加载 `calibrate_face_model.py` 的产物，替换 POSE_OBJ 与 EYE_CENTER_3D。

    标定模型的形状可能与手工模型不同（横向尺度会变），所以眼球旋转中心
    必须**从模型自身的眼角重新推导**，否则两者不一致会引入系统误差。
    """
    global POSE_OBJ, EYE_CENTER_3D
    import json as _json
    d = _json.load(open(path, encoding="utf-8"))
    m = np.array(d["calibrated_model"], dtype=np.float64)
    idx = list(d["pose_idx"])
    POSE_OBJ = m

    def _mid(a, b):
        v = 0.5 * (m[idx.index(a)] + m[idx.index(b)])
        v = v.copy()
        v[2] -= back
        return tuple(float(x) for x in v)

    EYE_CENTER_3D = {"left": _mid(133, 33), "right": _mid(362, 263)}
    return {"n_points": m.shape[0], "eye_center": EYE_CENTER_3D}


def _lm_xy(landmarks, idx, W, H):
    seq = getattr(landmarks, "landmark", landmarks)
    p = seq[idx]
    if hasattr(p, "x"):
        return np.array([p.x * W, p.y * H], dtype=np.float64)
    return np.array([float(p[0]), float(p[1])], dtype=np.float64)


def solve_head_pose(landmarks, W, H, f_ratio=1.0, use_sqpnp=True):
    """6DoF 头姿。返回 dict：ok / rvec / tvec / R / yaw / pitch / roll（度）。

    欧拉角约定（图像坐标系，x右 y下 z朝相机）：
      yaw   绕 y 轴（垂直轴，水平转头）  —— 正 = 鼻尖转向图像右
      pitch 绕 x 轴（水平轴，点头）      —— 正 = 低头
      roll  绕 z 轴（视轴，侧倾）        —— 正 = 顺时针（图像坐标）
    """
    if landmarks is None:
        return {"ok": False}
    pts = np.array([_lm_xy(landmarks, i, W, H) for i in POSE_IDX], dtype=np.float64)
    if pts.shape[0] < 8 or not np.isfinite(pts).all():
        return {"ok": False}
    cam = camera_matrix(W, H, f_ratio)
    flag = cv2.SOLVEPNP_SQPNP if use_sqpnp else cv2.SOLVEPNP_ITERATIVE
    try:
        ok, rvec, tvec = cv2.solvePnP(POSE_OBJ, pts, cam, np.zeros((4, 1)),
                                      flags=flag)
    except cv2.error:
        return {"ok": False}
    if not ok:
        return {"ok": False}
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = rotation_to_euler(R)
    t = tvec.reshape(3)
    return {"ok": True, "rvec": rvec, "tvec": t, "t": t, "R": R,
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "reproj_rmse": float(np.sqrt(np.mean(
                (cv2.projectPoints(POSE_OBJ, rvec, tvec, cam,
                                   np.zeros((4, 1)))[0].reshape(-1, 2) - pts) ** 2)))}


def rotation_to_euler(R):
    """R → (yaw, pitch, roll) 度。R 把模型坐标转到相机坐标。"""
    # 绕 y 轴（垂直）：模型 x 轴在相机 xz 平面上的投影角
    yaw = np.degrees(np.arctan2(R[0, 2], R[0, 0]))
    pitch = np.degrees(np.arcsin(np.clip(-R[2, 1], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return float(yaw), float(pitch), float(roll)


def rotation_angle_about(R, axis_model):
    """把旋转矩阵 R 分解成「绕模型坐标系中某个轴」的转角（度）。

    用于垂直半规管：把 R 投影到该半规管平面法向对应的模型轴上。
    axis_model ∈ {"x","y","z"} 或自定义 3 维单位向量。
    """
    if isinstance(axis_model, str):
        a = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]),
             "z": np.array([0, 0, 1.0])}[axis_model]
    else:
        a = np.asarray(axis_model, float)
        a = a / max(np.linalg.norm(a), 1e-12)
    # 绕轴 a 的转角：取 R 在 a 上的「有符号旋转」——用罗德里格斯分解
    # R ≈ exp(θ·[a]×)，故 θ ≈ 0.5·(a · vee(R − Rᵀ))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return float(np.degrees(np.dot(v, a)))


def unproject(px, py, R, t, cam, depth=None):
    """把一个图像点反投影到 3D（模型坐标系）。depth=None 时用 t 的 z 分量估计。"""
    K_inv = np.linalg.inv(cam)
    ray = K_inv @ np.array([px, py, 1.0])
    if depth is None:
        depth = float(np.linalg.norm(t))
    P_cam = ray * depth
    return R.T @ (P_cam - t)


def project(X_model, R, t, cam):
    """模型坐标 3D → 图像 2D。"""
    P = np.asarray(X_model, float).reshape(3)
    p = cam @ (R @ P + t)
    return np.array([p[0] / p[2], p[1] / p[2]])


def expected_pupil(pupil_ref_3d, R, t, cam):
    """「若眼球刚性固连于头」时瞳孔应投影到哪里。"""
    return project(pupil_ref_3d, R, t, cam)


def build_reference(landmarks, W, H, side="left", f_ratio=1.0):
    """在参考帧上建立：头姿 + 瞳孔的 3D 位置（反投影）。

    返回 dict：R / t / pupil3d / ok
    """
    pose = solve_head_pose(landmarks, W, H, f_ratio)
    if not pose["ok"]:
        return {"ok": False}
    px, py = _lm_xy(landmarks, IRIS_IDX[side], W, H)
    # 用眼球旋转中心所在的深度做反投影，避免把瞳孔投到错误深度
    X_eye = np.array(EYE_CENTER_3D[side], float)
    P_cam_eye = pose["R"] @ X_eye + pose["t"]
    depth = float(P_cam_eye[2])
    pupil3d = unproject(px, py, pose["R"], pose["t"], camera_matrix(W, H, f_ratio),
                        depth=depth)
    return {"ok": True, "R": pose["R"], "t": pose["t"], "pupil3d": pupil3d,
            "yaw": pose["yaw"], "pitch": pose["pitch"], "roll": pose["roll"]}


def eye_residual(landmarks, ref, W, H, side="left", f_ratio=1.0):
    """逐帧眼动残差（px）+ 6DoF 头姿角。

    残差 = 实测瞳孔 − 期望瞳孔（若眼球刚性固连于头）
    该残差**按构造消掉了头转动耦合项**。
    """
    if landmarks is None or not ref.get("ok"):
        return {"ok": False}
    pose = solve_head_pose(landmarks, W, H, f_ratio)
    if not pose["ok"]:
        return {"ok": False}
    cam = camera_matrix(W, H, f_ratio)
    exp = expected_pupil(ref["pupil3d"], pose["R"], pose["t"], cam)
    px, py = _lm_xy(landmarks, IRIS_IDX[side], W, H)
    # 零点：参考帧上 pupil3d 由「实测瞳孔 + 参考头姿」反投影而来，
    # 所以 project(pupil3d, R_ref, t_ref) 恒等于参考帧的实测瞳孔，
    # 残差在参考帧上自动为 0，无需再减参考项。
    res = np.array([px, py]) - exp
    return {"ok": True, "res_x": float(res[0]), "res_y": float(res[1]),
            "exp_x": float(exp[0]), "exp_y": float(exp[1]),
            "yaw": pose["yaw"], "pitch": pose["pitch"], "roll": pose["roll"],
            "reproj_rmse": pose["reproj_rmse"], "R": pose["R"], "t": pose["t"]}
