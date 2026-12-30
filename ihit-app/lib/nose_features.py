"""
鼻部特征提取 v2 —— 对应方案 §3 的 B1 / B2 / B4 / B5。

与 baseline (iHIT positions_detection.py) 的差异：
  B1 多源鲁棒融合  : baseline 是 (RetinaFace 鼻尖 + SCRFD 鼻尖) / 2 的**算术平均**，
                     无置信度、无失败分支。v2 用多源候选 + 迭代重加权鲁棒融合，
                     并把「各源分歧度」直接作为伪迹指示输出。
  B2 头转动角度    : 两路独立估计（眼裂透视缩短 / 鼻尖杠杆臂），互为交叉校验。
                     现管线用 6 点共面 PnP，yaw 深度不可观（实测 <7°），
                     而 vHIT 的核心恰恰是水平转头。
  B4 亚像素精化    : 以 FaceMesh 先验为中心做局部 NCC 模板匹配 + 二次曲面峰值拟合，
                     把鼻尖抖动压到亚像素。
  B5 多标尺自标定  : 虹膜直径 / 瞳距 / 内眼角距 / 外眼角距 / 鼻宽 五把标尺交叉校验，
                     输出 mm/px 及其离散度 —— 免标定方案的地基。

纯 CPU（RetinaFace 为可选源，需 modelscope + torch）。
"""

import os
import numpy as np
import cv2

# ── FaceMesh 鼻部关键点分组 ────────────────────────────────────────
# 鼻尖簇（解剖学上最靠近鼻尖的几点）
NOSE_TIP_CLUSTER = (1, 4, 5, 6)
# 鼻梁中线（面部最"刚"的结构，用于刚体约束）
NOSE_BRIDGE = (168, 6, 197, 195, 5, 4, 1)
# 鼻翼（alare）
NOSE_ALAE = (236, 456)
# 鼻孔边缘
NOSTRILS = (98, 327)
# 眼睛（用于头固定坐标系与标尺）
EYE_CORNERS = {"left": (33, 133), "right": (263, 362)}
IRIS_CENTER = {"left": 468, "right": 473}
IRIS_RING = {"left": (469, 470, 471, 472), "right": (474, 475, 476, 477)}

# ── B5 标尺的人体测量先验（成人均值，mm）────────────────────────────
SCALE_PRIORS = {
    "iris_diameter":  11.7,   # 水平虹膜直径，人群变异最小（SD ≈ 0.5mm）
    "ipd":            63.0,   # 瞳距（个体变异较大，SD ≈ 3mm）
    "inner_canthal":  31.0,   # 内眼角间距
    "outer_canthal":  88.0,   # 外眼角间距
    "nose_width":     35.0,   # 鼻翼间距
}
# 先验可信度权重（变异越小越可信）
SCALE_WEIGHTS = {
    "iris_diameter": 3.0,
    "ipd": 1.0,
    "inner_canthal": 1.5,
    "outer_canthal": 1.0,
    "nose_width": 1.5,
}

# B4 模板匹配参数
TPL_SIZE = 41          # 模板边长（像素，photos 尺度）
TPL_SEARCH = 26        # 局部搜索半径（像素）


# ══════════════════════════════════════════════════════════════════
# 基础工具
# ══════════════════════════════════════════════════════════════════

def _lm_xy(landmarks, idx, W, H):
    seq = getattr(landmarks, "landmark", landmarks)
    p = seq[idx]
    if hasattr(p, "x"):
        return np.array([p.x * W, p.y * H], dtype=np.float64)
    return np.array([float(p[0]), float(p[1])], dtype=np.float64)


def _lm_xy_many(landmarks, idxs, W, H):
    return np.array([_lm_xy(landmarks, i, W, H) for i in idxs], dtype=np.float64)


# ══════════════════════════════════════════════════════════════════
# B5 多标尺自标定
# ══════════════════════════════════════════════════════════════════

def measure_scales(landmarks, W, H):
    """测量五把标尺的像素长度。返回 {name: px}。"""
    out = {}
    # 虹膜直径：取虹膜环上点对的最大跨度（左右眼平均）
    ds = []
    for side in ("left", "right"):
        ring = _lm_xy_many(landmarks, IRIS_RING[side], W, H)
        ds.append(max(np.linalg.norm(a - b) for a in ring for b in ring))
    out["iris_diameter"] = float(np.mean(ds)) if ds else np.nan
    # 瞳距
    lc = _lm_xy(landmarks, IRIS_CENTER["left"], W, H)
    rc = _lm_xy(landmarks, IRIS_CENTER["right"], W, H)
    out["ipd"] = float(np.linalg.norm(rc - lc))
    # 内 / 外眼角间距
    li, lo = _lm_xy(landmarks, 133, W, H), _lm_xy(landmarks, 33, W, H)
    ri, ro = _lm_xy(landmarks, 362, W, H), _lm_xy(landmarks, 263, W, H)
    out["inner_canthal"] = float(np.linalg.norm(ri - li))
    out["outer_canthal"] = float(np.linalg.norm(ro - lo))
    # 鼻翼间距
    al = _lm_xy_many(landmarks, NOSE_ALAE, W, H)
    out["nose_width"] = float(np.linalg.norm(al[1] - al[0]))
    return out


def calibrate_mm_per_px(px_scales):
    """由五把标尺反推 mm/px，加权中位数融合，并报告离散度。

    注意：眼角/瞳距标尺会被头转动（yaw）透视缩短，**只有在接近正面的帧上才准**。
    调用方应先按 yaw 或「外眼角距最大」挑帧。
    """
    ests, ws = [], []
    for k, prior in SCALE_PRIORS.items():
        px = px_scales.get(k)
        if px is None or not np.isfinite(px) or px <= 1e-6:
            continue
        ests.append(prior / px)
        ws.append(SCALE_WEIGHTS[k])
    if not ests:
        return None
    ests = np.array(ests); ws = np.array(ws)
    order = np.argsort(ests)
    ests_s, ws_s = ests[order], ws[order]
    cw = np.cumsum(ws_s) / ws_s.sum()
    med = float(ests_s[np.searchsorted(cw, 0.5)])
    mad = float(np.median(np.abs(ests - med)))
    return {
        "mm_per_px": med,
        "mm_per_px_mean": float(np.average(ests, weights=ws)),
        "mad": mad,
        "rel_spread": mad / med if med > 0 else np.nan,
        "n_scales": int(len(ests)),
        "per_scale": {k: (SCALE_PRIORS[k] / v) for k, v in px_scales.items()
                      if v and np.isfinite(v) and v > 1e-6},
    }


def pick_frontal_frame(landmarks_seq, W, H):
    """挑最接近正面的帧：外眼角间距最大者（yaw 越大透视缩短越强）。"""
    best, best_w = None, -1.0
    for i, lms in enumerate(landmarks_seq):
        if lms is None:
            continue
        w = measure_scales(lms, W, H).get("outer_canthal", 0.0)
        if np.isfinite(w) and w > best_w:
            best_w, best = w, i
    return best


# ══════════════════════════════════════════════════════════════════
# B1 多源候选
# ══════════════════════════════════════════════════════════════════

def nose_candidates(landmarks, W, H, retinaface_kp=None, mp_facedet_kp=None):
    """收集全部可用的鼻尖候选，返回 {source: (x, y)}。

    每个来源都是**独立**的估计；它们的解剖学含义略有差异（鼻尖 vs 鼻底），
    这正是 baseline 直接算术平均会出问题的根源 —— 见 fuse_nose()。
    """
    cand = {}
    if landmarks is not None:
        # FaceMesh 鼻尖簇的中位数（比单点稳）
        tip = _lm_xy_many(landmarks, NOSE_TIP_CLUSTER, W, H)
        cand["fm_tipcluster"] = tuple(np.median(tip, axis=0))
        cand["fm_lm1"] = tuple(_lm_xy(landmarks, 1, W, H))
        cand["fm_lm4"] = tuple(_lm_xy(landmarks, 4, W, H))
        # 几何估计：鼻孔连线中点，沿鼻梁向上偏移 0.18×鼻宽
        nost = _lm_xy_many(landmarks, NOSTRILS, W, H)
        alae = _lm_xy_many(landmarks, NOSE_ALAE, W, H)
        base = (nost[0] + nost[1]) / 2.0
        nw = float(np.linalg.norm(alae[1] - alae[0]))
        up = _lm_xy(landmarks, 168, W, H) - _lm_xy(landmarks, 4, W, H)
        n = np.linalg.norm(up)
        up = up / n if n > 1e-6 else np.array([0.0, -1.0])
        cand["fm_geo"] = tuple(base + up * 0.18 * nw)
        # 鼻梁中线的中位点（最"刚"的结构）
        br = _lm_xy_many(landmarks, NOSE_BRIDGE, W, H)
        cand["fm_bridge"] = tuple(br[-1])       # 桥底即鼻尖
    if retinaface_kp is not None:
        cand["retinaface"] = (float(retinaface_kp[0]), float(retinaface_kp[1]))
    if mp_facedet_kp is not None:
        cand["mp_facedet"] = (float(mp_facedet_kp[0]), float(mp_facedet_kp[1]))
    return cand


def fuse_nose(cand, prior=None, huber_k=1.8, iters=6, face_scale=None,
              source_trust=None):
    """迭代重加权鲁棒融合（IRLS / Huber 型），替代算术平均。

    prior        : 先验位置（一般用 FaceMesh 鼻尖簇），用于初始化与尺度归一
    face_scale   : 面部尺度（如内眼角距），把残差换算成相对量
    source_trust : {source: 先验可信度}，默认按解剖学可靠性给

    返回 dict：xy / sigma / spread / n_src / residuals / weights / flags
    """
    if not cand:
        return None
    trust = {"fm_tipcluster": 3.0, "fm_lm1": 2.5, "fm_lm4": 2.0, "fm_bridge": 2.0,
             "fm_geo": 1.5, "retinaface": 1.0, "mp_facedet": 0.6, "template": 2.5}
    if source_trust:
        trust.update(source_trust)
    names = list(cand.keys())
    P = np.array([cand[k] for k in names], dtype=np.float64)
    if prior is None:
        prior = cand.get("fm_tipcluster", tuple(np.median(P, axis=0)))
    prior = np.asarray(prior, dtype=np.float64)
    s = float(face_scale) if face_scale and np.isfinite(face_scale) and face_scale > 0 else 100.0

    w = np.array([trust.get(k, 1.0) for k in names], dtype=np.float64)
    est = prior.copy()
    for _ in range(iters):
        d = np.linalg.norm(P - est, axis=1) / s          # 相对残差
        # Huber 权重：残差超过 k·中位绝对偏差即降权
        mad = np.median(np.abs(d - np.median(d))) + 1e-6
        u = d / (huber_k * mad)
        hub = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-6))
        ww = w * hub
        if ww.sum() <= 1e-9:
            break
        new = (P * ww[:, None]).sum(axis=0) / ww.sum()
        if np.linalg.norm(new - est) < 1e-3:
            est = new
            break
        est = new

    d = np.linalg.norm(P - est, axis=1)
    # 有效样本量 → σ（按权重折算）
    ww = w * np.where(d <= huber_k * (np.median(d) + 1e-6), 1.0,
                      1.0 / np.maximum(d / (huber_k * (np.median(d) + 1e-6)), 1e-6))
    n_eff = (ww.sum() ** 2) / max((ww ** 2).sum(), 1e-9)
    spread = float(np.sqrt(np.average((d - np.average(d, weights=ww)) ** 2, weights=ww)))
    sigma = float(np.sqrt(spread ** 2 / max(n_eff, 1.0) + (0.02 * s) ** 2))
    flags = []
    # 绝对项只兜住「整段都崩」的极端情况；真正的异常判定交给片段内的**相对项**：
    #   · flag_nose_quality      —— 分歧度相对本片段中位数
    #   · flag_source_outliers   —— 各源相对**自己的片段内基线偏移**
    # 用绝对值做阈值会恒为 100% 触发，因为分歧度里混着各源的**系统性解剖偏移**
    # （实测本底约 16.7 px，而片段内动态范围只有约 20%）。
    if spread > 0.25 * s:
        flags.append("source_disagreement")
    if n_eff < 2.0:
        flags.append("low_effective_sources")
    return {"xy": (float(est[0]), float(est[1])), "sigma": sigma, "spread": spread,
            "n_src": len(names), "n_eff": float(n_eff), "face_scale": float(s),
            "residuals": {k: float(np.linalg.norm(np.asarray(cand[k]) - est))
                          for k in names},
            "weights": {k: float(v) for k, v in zip(names, ww)},
            "flags": flags}


def flag_nose_quality(seq, k=1.22, min_frames=8, floor_ratio=0.55):
    """基于**片段自身**的源分歧度分布做伪迹标记（自标定，无需全局阈值）。

    背景：源分歧度 = 各源的系统性解剖偏移（恒定，实测本底约 16.7 px）+ 当帧的异常抖动。
    用绝对阈值会把恒定项也算进去 → 触发率恒为 100%。
    实测片段内动态范围只有约 20%（P95/中位 = 1.216），所以 k 的有效区间很窄：
    本模块默认 k=1.22 ≈ P95，即标出最差的约 5% 帧。

    · 相对项：spread > k × 片段内 spread 中位数        → 'source_disagreement'
    · 兜底项：spread < floor_ratio × 片段中位数        → 'suspiciously_consistent'
      （多源异常一致，往往是都抓到了同一个错误目标）

    就地修改 rec["flags"]，写入 rec["spread_ratio"]。返回 (标记帧数, 总帧数)。
    """
    sp = np.array([r["spread"] if r.get("spread") is not None else np.nan for r in seq],
                  dtype=float)
    ok = np.isfinite(sp)
    if ok.sum() < min_frames:
        for r in seq:
            r["spread_ratio"] = None
        return 0, len(seq)
    med = float(np.median(sp[ok]))
    n_flag = 0
    for r in seq:
        if r.get("spread") is None or not np.isfinite(r["spread"]) or med <= 1e-9:
            r["spread_ratio"] = None
            continue
        ratio = float(r["spread"] / med)
        r["spread_ratio"] = ratio
        if ratio > k:
            if "source_disagreement" not in r["flags"]:
                r["flags"].append("source_disagreement")
            n_flag += 1
        elif ratio < floor_ratio:
            r["flags"].append("suspiciously_consistent")
            n_flag += 1
    return n_flag, len(seq)


def flag_source_outliers(seq, thresh_ratio=0.05, floor_px=6.0, min_frames=8,
                         min_sources=2, emit_flags=False):
    """逐源偏离度 → **连续质量分**（默认不产出二值标记）。

    ── 为什么默认不产出二值标记 ──
    实测（30 片段 / 456 帧）：
      · 每源单独偏离率 7.0%~17.5%，8 个源叠加 → 「≥1 源偏离」74%、「≥2 源偏离」33%
      · 而鼻部融合本身是 8 源 + Huber 鲁棒平均，**真正的异常很稀少**
      · 结论：逐帧二值标记在这个信噪比下无法与普通波动区分，硬标记会淹没用户
    故默认只输出连续量：
      · rec["n_src_dev"]  —— 本帧有几个源偏离自身基线（0~8），直接当质量分用
      · rec["src_dev"]    —— 每源偏离量（px），用于诊断
    需要二值标记时传 emit_flags=True。

    ── 判据 ──
    各源标的其实是**不同的解剖点**（FaceMesh lm1 = 鼻尖、RetinaFace 的鼻点 = 鼻底、
    FaceDetection 的鼻点偏 80 px），所以每源相对融合结果都有一个**恒定的系统性偏移**
    （实测 RetinaFace ≈ −12.7 px、FaceDetection ≈ +2.3 px）。
    拿「残差 > 阈值」直接判定会把系统性偏移当成异常 —— 实测触发率高达 65~72%。
    正确判据是「该源在这一帧比它**自己**的常态偏离得多」：
        residual_is − median_i(residual_is) > max(thresh_ratio × face_scale, floor_px)

    返回 (偏离源数≥min_sources 的帧数, 总帧数)。
    """
    keys = set()
    for r in seq:
        keys |= set((r.get("residuals") or {}).keys())
    if not keys:
        return 0, len(seq)

    # 每个源的片段内基线
    base = {}
    for k in keys:
        v = np.array([r["residuals"][k] for r in seq
                      if r.get("residuals") and k in r["residuals"]], dtype=float)
        if v.size >= min_frames:
            base[k] = float(np.median(v))

    n_flag = 0
    for r in seq:
        res = r.get("residuals") or {}
        if not res:
            r["src_dev"] = None
            r["n_src_dev"] = 0
            continue
        fs_ = r.get("face_scale") or 0.0
        thr = max(thresh_ratio * fs_, floor_px)
        dev, bad = {}, []
        for k, v in res.items():
            if k not in base:
                continue
            d = float(v - base[k])
            dev[k] = d
            if d > thr:
                bad.append(k)
        r["src_dev"] = dev
        r["n_src_dev"] = len(bad)
        if len(bad) >= min_sources:
            n_flag += 1
            if emit_flags:
                for k in bad:
                    r["flags"].append(f"{k}_deviation")
    return n_flag, len(seq)


# ══════════════════════════════════════════════════════════════════
# B4 亚像素模板精化
# ══════════════════════════════════════════════════════════════════

def build_template(img, center, size=TPL_SIZE):
    """以 center 为中心裁模板（奇数边长）。越界返回 None。"""
    h, w = img.shape[:2]
    r = size // 2
    x, y = int(round(center[0])), int(round(center[1]))
    if x - r < 0 or y - r < 0 or x + r + 1 > w or y + r + 1 > h:
        return None
    return img[y - r:y + r + 1, x - r:x + r + 1].copy()


def match_subpixel(img, tpl, prior, search=TPL_SEARCH):
    """在 prior 邻域做 NCC 模板匹配，二次曲面拟合峰值 → 亚像素偏移。

    返回 (xy, ncc, ok)。NCC 低表示匹配不可信。
    """
    h, w = img.shape[:2]
    tr = tpl.shape[0] // 2
    px, py = int(round(prior[0])), int(round(prior[1]))
    # 搜索窗口：必须保证模板整体在图像内
    x0 = max(px - search, tr); x1 = min(px + search, w - tr - 1)
    y0 = max(py - search, tr); y1 = min(py + search, h - tr - 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, 0.0, False
    roi = img[y0 - tr:y1 + tr + 1, x0 - tr:x1 + tr + 1]
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return None, 0.0, False
    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
    if res.size == 0:
        return None, 0.0, False
    _, maxv, _, maxloc = cv2.minMaxLoc(res)
    # 二次曲面峰值拟合（x/y 各一维）
    def quad_peak(vals):
        if len(vals) < 3:
            return 0.0
        ym1, y0_, yp1 = vals[0], vals[1], vals[2]
        den = (ym1 - 2 * y0_ + yp1)
        if abs(den) < 1e-9:
            return 0.0
        d = 0.5 * (ym1 - yp1) / den
        return float(np.clip(d, -0.5, 0.5))
    i, j = maxloc
    dx = dy = 0.0
    if 0 < i < res.shape[1] - 1:
        dx = quad_peak([res[j, i - 1], res[j, i], res[j, i + 1]])
    if 0 < j < res.shape[0] - 1:
        dy = quad_peak([res[j - 1, i], res[j, i], res[j + 1, i]])
    cx = x0 + i + dx + tr
    cy = y0 + j + dy + tr
    return (float(cx), float(cy)), float(maxv), True


# ══════════════════════════════════════════════════════════════════
# 头固定坐标系（用于无参考地评估鼻尖抖动）
# ══════════════════════════════════════════════════════════════════

def head_frame(landmarks, W, H):
    """由内眼角构造头固定 2D 坐标系：原点=内眼角中点，尺度=内眼角距。

    **符号约定（曾踩坑）**：`x_hat` 必须指向**图像右**（+x）。
    MediaPipe 里 lm133（左眼内眼角）在图像上的 x **小于** lm362（右眼内眼角）
    —— 实测 778.5 vs 1099.1。所以 `x_hat = (lm362 − lm133)` 归一化，
    而不是反过来；早期写成 `(133 − 362)` 使整个横向偏移的符号反转，
    导致 yaw 估计符号错误，并连带把「头转动耦合项」的结论判反。
    """
    li = _lm_xy(landmarks, 133, W, H)
    ri = _lm_xy(landmarks, 362, W, H)
    origin = (li + ri) / 2.0
    v = ri - li                     # ← 指向图像右
    scale = float(np.linalg.norm(v))
    if scale <= 1e-6:
        return origin, np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1.0
    x_hat = v / scale
    y_hat = np.array([-x_hat[1], x_hat[0]])   # 逆时针 90°，指向图像下方
    return origin, x_hat, y_hat, scale


def to_head_frame(pt, frame):
    origin, x_hat, y_hat, scale = frame
    d = np.asarray(pt, dtype=np.float64) - origin
    return np.array([d @ x_hat, d @ y_hat]) / scale


# ══════════════════════════════════════════════════════════════════
# B2 头转动角度（两路独立估计 + 交叉校验）
# ══════════════════════════════════════════════════════════════════

def yaw_from_foreshortening(width_px, width_ref_px):
    """眼裂/眼角间距的透视缩短 → |yaw|。width_ref 取片段内最大值（最接近正面）。

    ⚠ 有平移混淆：头在脉冲中会前后移动，画幅尺度随之变化，也会改变眼角间距。
    故本估计量只作参考，不作为主估计。
    """
    if not width_ref_px or width_ref_px <= 1e-6:
        return np.nan
    c = float(np.clip(width_px / width_ref_px, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


# 鼻尖相对「眼线平面」的前后距离（成人均值，mm）。
# 这是 yaw 杠杆臂的**唯一**未知量，必须来自人体测量先验，不能由横向偏移反推
# —— 早期版本误把「鼻尖横向偏移」当成深度，导致 yaw 估计完全失效（实测 RMSE 50.6°）。
NOSE_DEPTH_MM = 25.0


def yaw_from_nose_lever(u_now, u_ref, depth_ratio=0.8):
    """由**归一化**鼻尖横向偏移反解 yaw。

    u = (鼻尖 − 内眼角中点)·x̂ / 内眼角距   —— 尺度不变 + 平移不变
    头绕垂直轴转 θ 时，鼻尖相对眼线的横向投影位移 ≈ D·sinθ（D = 鼻尖相对眼线的深度）。
    归一化后：Δu = (D / 内眼角距)·sinθ = depth_ratio·sinθ

    depth_ratio 默认 0.8（= 25mm 鼻深 / 31mm 内眼角距），与像素尺度无关，
    所以这个估计量在 photos / videos 上通用。
    """
    if depth_ratio is None or abs(depth_ratio) < 1e-6:
        return np.nan
    s = float(np.clip((u_now - u_ref) / depth_ratio, -1.0, 1.0))
    return float(np.degrees(np.arcsin(s)))


def nose_asymmetry(landmarks, W, H):
    """独立的 yaw 代理量：鼻尖到左右内眼角距离的不对称性。

    r = (dR − dL) / (dR + dL)，对 yaw 单调，且尺度不变、平移不变。
    与 yaw_from_nose_lever 走的是不同几何路径，可作交叉校验。
    """
    tip = np.median(_lm_xy_many(landmarks, NOSE_TIP_CLUSTER, W, H), axis=0)
    li = _lm_xy(landmarks, 133, W, H)
    ri = _lm_xy(landmarks, 362, W, H)
    dL = float(np.linalg.norm(tip - li))
    dR = float(np.linalg.norm(tip - ri))
    if dL + dR <= 1e-6:
        return np.nan
    return (dR - dL) / (dR + dL)


def nose_offset_normalized(landmarks, W, H):
    """鼻尖相对内眼角中点的归一化横向偏移 u（尺度不变 + 平移不变）。"""
    origin, x_hat, _, scale = head_frame(landmarks, W, H)
    tip = np.median(_lm_xy_many(landmarks, NOSE_TIP_CLUSTER, W, H), axis=0)
    return float((tip - origin) @ x_hat / scale)


def nose_offset_normalized_v(landmarks, W, H):
    """鼻尖相对内眼角中点的**归一化竖直**偏移 v（y_hat 指向图像下方）。

    与横向的 u 对称：头绕**水平轴**俯仰 φ 时，鼻尖相对眼线的竖直投影位移
    ≈ (鼻深 D)·sinφ，归一化后 Δv = (D / 内眼角距)·sinφ = depth_ratio·sinφ。
    所以俯仰角 φ = asin(Δv / depth_ratio)，与 yaw 完全同一套逻辑。
    """
    origin, _, y_hat, scale = head_frame(landmarks, W, H)
    tip = np.median(_lm_xy_many(landmarks, NOSE_TIP_CLUSTER, W, H), axis=0)
    return float((tip - origin) @ y_hat / scale)


def pitch_from_nose_lever(v_now, v_ref, depth_ratio=0.8):
    """由**归一化竖直**鼻尖偏移反解俯仰角（度）。与 yaw_from_nose_lever 对称。"""
    if depth_ratio is None or abs(depth_ratio) < 1e-6:
        return np.nan
    x = float(np.clip((v_now - v_ref) / depth_ratio, -1.0, 1.0))
    return float(np.degrees(np.arcsin(x)))


def head_frame_export(landmarks, W, H):
    """导出头固定坐标系的四元组，供下游对**任意投影轴**做分析。

    返回 dict: origin_x/origin_y（内眼角中点）、x_hat_x/x_hat_y（基向量）、
               y_hat_x/y_hat_y、scale（内眼角距，px）。
    下游可据此把任意点投影到任意方向：
        e_h = ((px-ox)*xh_x + (py-oy)*xh_y) / scale
        e_v = ((px-ox)*yh_x + (py-oy)*yh_y) / scale
    """
    origin, x_hat, y_hat, scale = head_frame(landmarks, W, H)
    return {"origin_x": float(origin[0]), "origin_y": float(origin[1]),
            "x_hat_x": float(x_hat[0]), "x_hat_y": float(x_hat[1]),
            "y_hat_x": float(y_hat[0]), "y_hat_y": float(y_hat[1]),
            "scale": float(scale)}


def nose_offset_px(landmarks, W, H):
    """鼻尖相对内眼角中点的水平偏移（沿头固定 x 轴），带符号。"""
    frame = head_frame(landmarks, W, H)
    tip = _lm_xy_many(landmarks, NOSE_TIP_CLUSTER, W, H)
    tip = np.median(tip, axis=0)
    return float(to_head_frame(tip, frame)[0] * frame[3]), frame


# ══════════════════════════════════════════════════════════════════
# 序列级提取
# ══════════════════════════════════════════════════════════════════

class CVKalman2D:
    """状态 [x, y, vx, vy] 的常速卡尔曼，用于鼻尖轨迹去抖。"""

    def __init__(self, q=0.02, r=1.0):
        self.x = None
        self.P = np.eye(4) * 10.0
        self.q, self.r = q, r

    def step(self, z=None):
        if self.x is None:
            if z is None:
                return None
            self.x = np.array([z[0], z[1], 0.0, 0.0], float)
            return self.x[:2]
        F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.eye(4) * self.q
        if z is not None:
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
            y = np.asarray(z, float) - H @ self.x
            S = H @ self.P @ H.T + np.eye(2) * self.r
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ H) @ self.P
        return self.x[:2]


def extract_nose_sequence(imgs, landmarks_seq, W, H,
                          retinaface_kps=None, mp_facedet_kps=None,
                          use_template=True, use_kalman=True, tpl_frame=None):
    """逐帧提取鼻尖。

    retinaface_kps / mp_facedet_kps : 与 imgs 等长的 list，元素为 (x, y) 或 None
    use_template : 是否启用 B4 亚像素模板匹配（会以片段内最可信帧建模板）
    tpl_frame    : 手动指定建模板的帧号；None = 自动挑（FaceMesh 鼻尖簇最接近各源中位数者）

    返回 list[dict]：
        ok / x, y（融合后全局像素，经卡尔曼）/ raw_x, raw_y（未平滑）
        sigma / spread / n_src / residuals / flags / cand / tpl_ncc / source
    """
    n = len(imgs)
    rf = list(retinaface_kps) if retinaface_kps is not None else [None] * n
    mf = list(mp_facedet_kps) if mp_facedet_kps is not None else [None] * n

    # ── 建模板（B4）：挑一帧，各源分歧最小的 ──
    tpl = None
    if use_template:
        cands_per_frame = []
        for i in range(n):
            c = nose_candidates(landmarks_seq[i], W, H, rf[i], mf[i])
            cands_per_frame.append(c)
        if tpl_frame is None:
            best_i, best_sp = None, 1e18
            for i, c in enumerate(cands_per_frame):
                if landmarks_seq[i] is None or "fm_tipcluster" not in c:
                    continue
                P = np.array(list(c.values()))
                sp = float(np.max(np.linalg.norm(P - np.median(P, axis=0), axis=1)))
                if sp < best_sp:
                    best_sp, best_i = sp, i
            tpl_frame = best_i
        if tpl_frame is not None and landmarks_seq[tpl_frame] is not None:
            c0 = cands_per_frame[tpl_frame]
            anchor = c0.get("fm_tipcluster") or np.median(np.array(list(c0.values())), axis=0)
            gray0 = cv2.cvtColor(imgs[tpl_frame], cv2.COLOR_BGR2GRAY)
            tpl = build_template(gray0, anchor, TPL_SIZE)

    kf = CVKalman2D(q=0.02, r=1.0)
    seq = []
    for i in range(n):
        rec = {"ok": False, "x": None, "y": None, "raw_x": None, "raw_y": None,
               "sigma": None, "spread": None, "n_src": 0, "residuals": {},
               "flags": [], "cand": {}, "tpl_ncc": None, "source": "none", "idx": i}
        lms = landmarks_seq[i]
        cand = nose_candidates(lms, W, H, rf[i], mf[i])
        rec["cand"] = {k: [float(v[0]), float(v[1])] for k, v in cand.items()}

        face_scale = None
        if lms is not None:
            sc = measure_scales(lms, W, H)
            face_scale = sc.get("inner_canthal")

        # B4：模板匹配作为一路独立候选
        if tpl is not None and lms is not None and "fm_tipcluster" in cand:
            prior = np.array(cand["fm_tipcluster"])
            gray = cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY)
            xy, ncc, ok = match_subpixel(gray, tpl, prior)
            rec["tpl_ncc"] = ncc
            if ok and ncc >= 0.55:
                cand["template"] = xy
            elif ok:
                rec["flags"].append("template_low_ncc")

        if not cand:
            rec["flags"].append("no_candidate")
            if use_kalman:
                p = kf.step(None)
                if p is not None:
                    rec["x"], rec["y"] = float(p[0]), float(p[1])
                    rec["source"] = "predicted"
                    rec["sigma"] = 8.0
            seq.append(rec)
            continue

        f = fuse_nose(cand, prior=cand.get("fm_tipcluster"), face_scale=face_scale)
        rec.update({"ok": True, "raw_x": f["xy"][0], "raw_y": f["xy"][1],
                    "sigma": f["sigma"], "spread": f["spread"], "n_src": f["n_src"],
                    "residuals": f["residuals"], "flags": f["flags"]})
        if use_kalman:
            p = kf.step(f["xy"])
            rec["x"], rec["y"] = float(p[0]), float(p[1])
        else:
            rec["x"], rec["y"] = f["xy"]
        rec["source"] = "measured"
        seq.append(rec)
    # 片段内相对标记（自标定，见两个函数各自的说明）
    flag_nose_quality(seq)
    flag_source_outliers(seq)
    return seq, tpl_frame
