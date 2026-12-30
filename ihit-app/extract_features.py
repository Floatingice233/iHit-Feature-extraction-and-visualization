# -*- coding: utf-8 -*-
"""
统一特征提取入口 —— 每种「眼/头定位方案」一块实现，输出统一的 3 个特征文件。

═══════════════════════════════════════════════════════════════════════
设计约定
═══════════════════════════════════════════════════════════════════════
每个方案（--method）都产出**同样结构的 3 个 CSV**，写到
    data/features/<source>/<method>/

    left_eye.csv     左眼（虹膜中心）
    right_eye.csv    右眼（虹膜中心）
    head.csv         头部（鼻尖，作为头动的代理量）

<source> 由 --source 决定（photos / videos），保证两类数据互不覆盖。

三个文件列结构完全一致：
    clip_name, frame_id, x, y, vis, ok
      x, y    像素坐标（原视频分辨率）
      vis     该帧该点「可见/可信」程度，0~1；无此概念时填 1.0
      ok      该帧是否可用（0/1）

同目录还会写一个 _meta.csv，记录每个片段的 fps / 分辨率，供可视化使用。

这样下游可视化 / 分析只需认这一套 schema，换方案就是换特征目录。

═══════════════════════════════════════════════════════════════════════
可用方案
═══════════════════════════════════════════════════════════════════════
  mediapipe            MediaPipe FaceMesh 逐帧独立检测（当前主管线基线）
  cotracker_online     CoTracker3 online 点跟踪（滑动窗口，~22fps，显存省）
  cotracker_offline    CoTracker3 offline 点跟踪（全序列，需分块滑窗）

  all                  依次跑全部方案

用法：
  python extract_features.py -m mediapipe
  python extract_features.py -m cotracker_online -s videos -n 2
  python extract_features.py -m all -s photos -c Z_LA_negative__g148
"""

import argparse
import os
import re
import random
import shutil
import sys
import time
from pathlib import Path

# Apple Silicon 的 MPS 后端缺少个别算子（例如部分 3D 池化/5D 采样）时，
# 允许 PyTorch 自动把该算子放到 CPU 执行，而不是整段推理失败。
# 必须在首次 import torch 之前设置；本模块的 torch 都是延迟导入。
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import run_package                            # noqa: E402
import geometry_features                      # noqa: E402
from frame_source import get_frame_source, VIDEO_EXTENSIONS   # noqa: E402

DATASET_DIRS = [str(ROOT / "data" / "photos"), str(ROOT / "data" / "videos")]
FEATURES_BASE = ROOT / "results" / "features"
CKPT_DIR = ROOT / "models" / "cotracker_ckpt"

# 数据源：photos = data/photos 下的图片目录；videos = data/videos 下的视频文件
#（.avi / .mp4 / .mkv / .mov，见 frame_source.VIDEO_EXTENSIONS）
SOURCE_DIRS = {
    "photos": ROOT / "data" / "photos",
    "videos": ROOT / "data" / "videos",
}
# photos 是静态图片目录，无原生帧率；沿用采集设定
PHOTO_FPS = 190.0

# 运行时由 --source 决定（见 resolve_sources）
_SOURCES = ["videos"]

# MediaPipe 关键点编号
LM_NOSE = 1
LM_IRIS_L = 468
LM_IRIS_R = 473
LM_LID_L = 159
LM_LID_R = 386

# 眼角：用于构造「眼裂中心」（眼在眶内的参考原点）。
# 眼裂中心随头刚性运动、不随眼球转动 → 「虹膜 − 眼裂中心」= 眼在眶内位移。
# 左眼 33=外 133=内；右眼 263=外 362=内。
LM_CORNER_L_OUT = 33
LM_CORNER_L_IN = 133
LM_CORNER_R_OUT = 263
LM_CORNER_R_IN = 362
CORNER_IDS = (LM_CORNER_L_OUT, LM_CORNER_L_IN,
              LM_CORNER_R_OUT, LM_CORNER_R_IN)

# 眼角列名 → **病人视角**（必须与虹膜特征的 left/right 一致）
#   263/362 = 图像右 = 病人左眼 → l_out / l_in
#    33/133 = 图像左 = 病人右眼 → r_out / r_in
# ⚠️ MediaPipe 的 33/133 是「图像左」命名，直接按 L→l 映射会让
#    「病人左眼虹膜 − 病人右眼眼角」错配，扫视峰值虚高约 2 倍（实测 402 vs 184 °/s）。
CORNER_TAGS = {LM_CORNER_R_OUT: "l_out", LM_CORNER_R_IN: "l_in",
               LM_CORNER_L_OUT: "r_out", LM_CORNER_L_IN: "r_in"}

# ── 解剖学方位映射（图像方位 → 病人自身视角）──────────────────
# MediaPipe 的 468/473 是**图像方位**命名：468 在图像左侧。
# 实测摄像头**未镜像**：向左转头时鼻尖向图像右侧移
#   LL 片段鼻尖 x 变化 +101/+102/+91 px；RL 片段 −109/−19 px
# → 「图像左」= 病人右眼，「图像右」= 病人左眼。
# 本项目对外一律用**病人视角**命名：left = 病人左眼。
# ⚠️ 若将来确认视频做过镜像，把下面两行互换即可。
PATIENT_LEFT_LM = 473       # 图像右 → 病人左眼
PATIENT_RIGHT_LM = 468      # 图像左 → 病人右眼
PATIENT_LEFT_LID = LM_LID_R   # 兜底用的上眼睑，同侧
PATIENT_RIGHT_LID = LM_LID_L

# ── 几何分析用关键点（3D 头姿 solvePnP + 多标尺自标定）──────────────
# 头姿 18 点，对应 works/paper2-feature-viz/code/head_pose_3d.py 的 POSE3D_FULL
POSE_LANDMARKS = [1, 4, 5, 6, 168, 195, 197, 133, 362, 33, 263,
                  236, 456, 61, 291, 13, 14, 152]
# 虹膜环（自标定用它测虹膜直径）+ 虹膜中心
IRIS_RING_L = [469, 470, 471, 472]
IRIS_RING_R = [474, 475, 476, 477]
# 几何分析需要保留的全部关键点
GEOM_LANDMARKS = sorted(set(POSE_LANDMARKS) | set(IRIS_RING_L) | set(IRIS_RING_R)
                        | {LM_IRIS_L, LM_IRIS_R})

FEATURE_FILES = ["left_eye.csv", "right_eye.csv", "head.csv"]


def log(m):
    print(m, flush=True)


# ── 进度 ────────────────────────────────────────────────────────────
# 长任务（448 片段 × 数秒）需要知道「跑到哪了、还要多久」。
# 日志会重定向到文件，tqdm 那种回车刷新在文件里会糊成一行，所以用文本计数。
_PROG = {"n": 0, "total": 0, "t0": 0.0, "skip": 0}


def progress_start(total, t0, skip=0):
    """开始一个方案的进度统计。skip = 断点续跑已跳过的片段数。"""
    _PROG.update(n=0, total=int(total), t0=float(t0), skip=int(skip))


def progress_tick():
    """每处理完一个片段调用一次，返回 '[123/448 27%]' 前缀。"""
    _PROG["n"] += 1
    n, tot = _PROG["n"], _PROG["total"]
    if not tot:
        return f"[{n}]"
    return f"[{n}/{tot} {n / tot * 100:.0f}%]"


def progress_eta():
    """(已用秒, 预计剩余秒)；样本不足时返回 None"""
    n, tot, t0 = _PROG["n"], _PROG["total"], _PROG["t0"]
    if not (n and tot and t0):
        return None
    el = time.time() - t0
    return el, el / n * (tot - n)


def fmt_dur(sec):
    """秒 → '12m34s' / '1h02m'"""
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


# ═══════════════════════════════════════════════════════════════════
# 公共工具
# ═══════════════════════════════════════════════════════════════════
def build_clip_index():
    """在指定数据源里建立 clip_name -> 绝对路径

    videos : data/videos/{病人}/{方向}/{片段}.{avi,mp4,mkv,mov}（跳过 "(1)" 副本）
    photos : data/photos/Z_<SCC>_<极性>__g<N>/（目录内是 0.jpg,1.jpg,...）
    """
    dirs = [SOURCE_DIRS[s] for s in _SOURCES]
    files = {}
    for d in dirs:
        if not d.is_dir():
            # 目录不存在时原来静默 continue → 索引为空 → 报「0 个片段」，看不出原因。
            # 素材目录改名后最容易踩这个坑：原来静默 continue → 索引为空 →
            # 只报「0 个片段」，看不出原因。改成明确报错。
            log(f"  [错误] 数据源目录不存在：{d}")
            log(f"         期望布局：{d}/<病人号>/<方向>/<片段>.avi|.mp4")
            continue
        for root, _, fs in os.walk(d):
            vids = [f for f in fs
                    if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
                    and "(" not in f]
            for f in vids:
                files.setdefault(os.path.splitext(f)[0], Path(root) / f)
            jpgs = [f for f in fs if f.lower().endswith(".jpg")]
            if jpgs:
                files.setdefault(os.path.basename(root), Path(root))
    return files


def read_frames(path):
    """读全部帧 -> (list[BGR], fps, (w,h))。视频与图片目录统一入口。"""
    path = Path(path)
    if path.is_dir():
        idxs = sorted(int(os.path.splitext(f)[0]) for f in os.listdir(path)
                      if f.lower().endswith(".jpg")
                      and os.path.splitext(f)[0].isdigit())
        frames = [cv2.imread(str(path / f"{i}.jpg")) for i in idxs]
        frames = [f for f in frames if f is not None]
        if not frames:
            raise RuntimeError(f"目录无可用图片: {path}")
        return frames, PHOTO_FPS, (frames[0].shape[1], frames[0].shape[0])

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"视频无可用帧: {path}")
    return frames, fps, (frames[0].shape[1], frames[0].shape[0])


# ── 追踪前预处理（2026-12-28）：灰度增强 / 锐化真正喂给「识别 + 跟踪」──
# none=原帧；clahe=灰度 CLAHE(clipLimit=2.0, tile 8×8)；sharp=反锐化掩膜(σ=1.2, 0.8×)；
# clahe_sharp=先 CLAHE 再锐化。注意：LocoTrack 进网络前会把整帧 resize 到 256×256(INTER_AREA)，
# 原分辨率上做的高频锐化会被下采样平均掉；实测（works/temp/_preproc_track*.py）对跟踪稳定性无收益，
# 只改变种子点位置（±1–3 px），默认必须保持 none。
PREPROC_MODES = ("none", "clahe", "sharp", "clahe_sharp")


def _new_clahe_obj():
    import cv2
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preproc_frame(frame, kind="none", state=None):
    """单帧追踪前预处理（BGR→BGR）。state 传 dict 可复用 CLAHE 对象（逐帧 apply 更快）。"""
    if kind in (None, "", "none"):
        return frame
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
    if kind in ("clahe", "clahe_sharp"):
        if state is not None:
            obj = state.get("clahe")
            if obj is None:
                obj = state["clahe"] = _new_clahe_obj()
        else:
            obj = _new_clahe_obj()
        g = obj.apply(g)
    if kind in ("sharp", "clahe_sharp"):
        blur = cv2.GaussianBlur(g, (0, 0), 1.2)
        g = cv2.addWeighted(g, 1.8, blur, -0.8, 0.0)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def preproc_frames(frames, kind="none"):
    """整段帧的追踪前预处理；kind 见 PREPROC_MODES，未知值抛错。"""
    if kind in (None, "", "none"):
        return frames
    if kind not in PREPROC_MODES:
        raise ValueError(f"未知预处理 {kind}，可选 {PREPROC_MODES}")
    st = {}
    return [preproc_frame(f, kind, st) for f in frames]


VEL_SMOOTH_DEFAULT = 9


def _smooth_series(v, win):
    """按窗口做居中滑动平均；先线性插值补 NaN，避免孔洞扩散。"""
    v = np.asarray(v, dtype=float)
    if not win or win <= 1 or len(v) < 3:
        return v.copy()
    ser = pd.Series(v)
    if ser.isna().any():
        ser = ser.interpolate(limit_direction="both")
    return ser.rolling(win, center=True, min_periods=1).mean().to_numpy()


def _rows(clip, xs, ys, vis, ok, fps=None, smooth=VEL_SMOOTH_DEFAULT):
    """统一构造 3 个 DataFrame 共用的长表片段。

    除坐标外附带 2D 速度（px/s）：
      vx / vy  —— 平滑后的一阶差分，沿图像坐标轴
      speed    —— 合速度 hypot(vx, vy)
    速度在此处算好，下游不必再逐片段求导；可视化仍按自己的口径
    （沿运动主方向投影）重算，两者不冲突。
    """
    n = len(xs)
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    if fps and fps > 0 and n > 2:
        vx = np.gradient(_smooth_series(x, smooth)) * float(fps)
        vy = np.gradient(_smooth_series(y, smooth)) * float(fps)
    speed = np.hypot(vx, vy)
    return pd.DataFrame({
        "clip_name": [clip] * n,
        "frame_id": np.arange(n),
        "x": x,
        "y": y,
        "vis": np.asarray(vis, dtype=float),
        "ok": np.asarray(ok, dtype=int),
        "vx": vx,
        "vy": vy,
        "speed": speed,
    })


def _is_subset_run(args):
    """是否为「只跑一部分片段」的运行（-c 指定片段 / -n 抽样 / -P 病人筛选）。

    子集运行**不能覆盖全量目录**，否则一次调试就把整个数据集截断
    （实测踩过两次：① 跑 5 个片段的测试把 448 片段覆盖成 5 个；
     ② 加 -P 后忘了同步本函数，跑 -P 8,9,11,21 把 583 段覆盖成 285 段）。
    """
    if args is None:
        return False
    return bool(getattr(args, "clips", "")
                or getattr(args, "sample", 0)
                or getattr(args, "patient", ""))


def _merge_prev(path, df_new, done_clips, log_tag=""):
    """把本次结果并回既有文件：只替换本次处理过的片段，其余原样保留。"""
    if not (path.exists() and done_clips):
        return df_new, 0
    try:
        old = pd.read_csv(path)
    except Exception:                                        # noqa: BLE001
        return df_new, 0
    if "clip_name" not in old.columns:
        return df_new, 0
    kept = old[~old.clip_name.isin(done_clips)]
    if len(kept) == 0:
        return df_new, 0
    return pd.concat([kept, df_new], ignore_index=True), len(kept)


def save_features(method, per_clip, meta=None, args=None, clips=None):
    """per_clip: {clip: {"left":(xs,ys,vis,ok), "right":..., "head":...}}

    输出结构：
        results/features/<source>/<method>/             ← 最新一次（便于脚本继续读）
        results/features/<source>/<时间戳>_<method>/    ← 本次运行的打包快照 + info.txt

    ⚠️ 子集运行（-c / -n）会与既有文件**合并**，不会截断全量数据。
    """
    src_tag = "all" if len(_SOURCES) > 1 else _SOURCES[0]
    out = FEATURES_BASE / src_tag / method
    out.mkdir(parents=True, exist_ok=True)
    subset = _is_subset_run(args)
    done = set(per_clip)
    keys = [("left_eye.csv", "left"), ("right_eye.csv", "right"), ("head.csv", "head")]
    stats = {}
    for fname, k in keys:
        parts = []
        for clip, d in per_clip.items():
            xs, ys, vis, ok = d[k]
            parts.append(_rows(clip, xs, ys, vis, ok,
                               fps=(meta.get(clip) or {}).get("fps")))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["clip_name", "frame_id", "x", "y", "vis", "ok",
                           "vx", "vy", "speed"])
        if subset:
            df, kept = _merge_prev(out / fname, df, done)
            if kept:
                log(f"      子集运行：{fname} 保留既有 {kept} 行，替换 {len(done)} 个片段")
        df.to_csv(out / fname, index=False, encoding="utf-8-sig")
        n_ok = int(df["ok"].sum()) if len(df) else 0
        stats[fname] = dict(rows=len(df), ok=n_ok,
                            ok_rate=round(n_ok / max(len(df), 1), 4))
    log(f"\n  [{method}] 写入 {out}")
    for f, s in stats.items():
        log(f"      {f:16s} {s['rows']:6d} 行  可用 {s['ok_rate']*100:5.1f}%")

    if meta:
        mdf = pd.DataFrame([
            dict(clip_name=c, **m) for c, m in sorted(meta.items())
        ])
        if subset:
            mdf, kept = _merge_prev(out / "_meta.csv", mdf, done)
            if kept:
                log(f"      子集运行：_meta.csv 保留既有 {kept} 行")
        mdf.to_csv(out / "_meta.csv", index=False, encoding="utf-8-sig")
        log(f"      _meta.csv        {len(meta)} 个片段（fps/分辨率）")

    # ── 眼角（可选）：供诊断图构造「虹膜 − 眼裂中心」───────
    # 只有跟踪了眼角的方法（locotrack）才有；其余方法跳过。
    with_cr = {c: d["corners"] for c, d in per_clip.items() if "corners" in d}
    if with_cr:
        crows = []
        for clip, cr in with_cr.items():
            n = len(cr[CORNER_IDS[0]][0])
            for t in range(n):
                row = {"clip_name": clip, "frame_id": t}
                okall = 1
                for lm in CORNER_IDS:
                    tag = CORNER_TAGS[lm]
                    xs, ys, vis, ok = cr[lm]
                    row[f"{tag}_x"] = xs[t]
                    row[f"{tag}_y"] = ys[t]
                    okall &= int(ok[t])
                row["ok"] = okall
                crows.append(row)
        cdf = pd.DataFrame(crows)
        if subset:
            cdf, kept = _merge_prev(out / "eye_corners.csv", cdf, done)
            if kept:
                log(f"      子集运行：eye_corners.csv 保留既有 {kept} 行")
        cdf.to_csv(out / "eye_corners.csv", index=False, encoding="utf-8-sig")
        log(f"      eye_corners.csv  {len(cdf):6d} 行  （{len(with_cr)} 个片段）")

    # ── 打包快照：<时间戳>_<method>/ + info.txt ──────────────────
    pkg = run_package.make_package(str(FEATURES_BASE / src_tag), method)
    for f in ["left_eye.csv", "right_eye.csv", "head.csv", "_meta.csv",
              "eye_corners.csv"]:
        if (out / f).exists():
            shutil.copy2(out / f, os.path.join(pkg, f))
    # 几何子目录一并快照：否则 geometry 被误覆盖后无从恢复
    # （2026-11-13 的覆盖事故里，head/eyes 从快照几分钟恢复，几何只能重跑）
    _gsub = out / "geometry"
    if _gsub.is_dir():
        shutil.copytree(_gsub, os.path.join(pkg, "geometry"), dirs_exist_ok=True)

    a = vars(args) if args else {}
    n_frames = sum(v.get("n_frames", 0) for v in (meta or {}).values())
    run_package.write_info(
        pkg,
        f"特征提取 · {method}",
        params={
            "脚本": "extract_features.py",
            "方法 --method": method,
            "数据源 --source": args.source if args else src_tag,
            "片段数": len(per_clip),
            "总帧数": n_frames,
            "随机抽样 --sample": a.get("sample", 0) or "否",
            "片段上限 --limit": a.get("limit", 0) or "否",
            "帧数上限 --cap": a.get("cap", 0) or "否",
        },
        sections=[
            ("产物统计", {f: f"{s['rows']} 行（可用 {s['ok_rate']*100:.1f}%）"
                          for f, s in stats.items()}),
            ("片段选取", run_package.summarize_selection(
                sorted(per_clip) if isinstance(per_clip, dict) else list(per_clip),
                _describe_mode(a))),
            ("特征格式", [
                "列结构: clip_name, frame_id, x, y, vis, ok",
                "  x,y  像素坐标（原始分辨率）",
                "  vis  该点可见/可信度 0~1（CoTracker 为模型自报可见性，MediaPipe 为检出二值）",
                "  ok   该帧是否可用 0/1",
                "其余文件: _meta.csv（每片段 fps / 宽 / 高 / 帧数）",
            ]),
        ],
        extra=[
            f"最新特征同时存放在（供下游脚本直接读取）: {out}",
        ],
    )
    # latest 目录也留一份 info.txt，供可视化脚本回溯「这是哪一版特征」
    shutil.copy2(os.path.join(pkg, "info.txt"), out / "info.txt")
    log(f"      打包快照 → {pkg}")
    return out


def _describe_mode(a):
    """把抽样参数翻译成人话"""
    if not a:
        return "全部样本"
    if a.get("clips"):
        return f"指定片段（{a['clips']}）"
    if a.get("sample"):
        return f"随机抽样 {a['sample']} 个"
    if a.get("limit"):
        return f"前 {a['limit']} 个"
    return "全部样本"


def _src_tag():
    return "all" if len(_SOURCES) > 1 else _SOURCES[0]


def _ckpt_path(method):
    return FEATURES_BASE / _src_tag() / method / "_checkpoint.pkl"


def save_checkpoint(method, per_clip, meta):
    """把「已完成的片段」落盘，长任务中途崩了可 --resume 接着跑"""
    import pickle
    p = _ckpt_path(method)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"per_clip": per_clip, "meta": meta}, f, protocol=4)
    os.replace(tmp, p)                    # 原子替换，避免写一半被中断


def load_checkpoint(method):
    """返回 (per_clip, meta)；无断点则 ({}, {})"""
    import pickle
    p = _ckpt_path(method)
    if not p.exists():
        return {}, {}
    try:
        with open(p, "rb") as f:
            d = pickle.load(f)
        return d.get("per_clip", {}), d.get("meta", {})
    except Exception as exc:              # noqa: BLE001
        log(f"  [警告] 断点损坏，忽略：{exc}")
        return {}, {}


_PATIENT_RE = re.compile(r"_p(\d+)_")


def patient_of(clip):
    """从片段名解析病人号（LL_positive_p21_1 -> '21'）；解析不出返回 None。"""
    m = _PATIENT_RE.search(clip)
    return m.group(1) if m else None


def resolve_sources(args):
    """--source -> 实际要扫描的数据源名列表"""
    return ["photos", "videos"] if args.source == "all" else [args.source]


def pick_clips(args, files):
    """决定要处理哪些片段。

    --clips 显式指定时只认这些；否则取该数据源的全部片段（照片按名称排序，
    视频按 index.csv 排序以便与旧结果对齐；index.csv 不存在时退回目录全集）。
    """
    if args.clips:
        clips = [c.strip() for c in args.clips.split(",") if c.strip()]
        missing = [c for c in clips if c not in files]
        for c in missing:
            log(f"  [警告] 数据源 {args.source} 中找不到片段 {c}")
        clips = [c for c in clips if c in files]
    else:
        clips = sorted(files)

    # 病人筛选（-P）：在 --clips 之后、抽样之前生效
    pats = [p.strip().lstrip("pP")
            for p in (getattr(args, "patient", "") or "").split(",") if p.strip()]
    if pats:
        want = set(pats)
        before = len(clips)
        clips = [c for c in clips if patient_of(c) in want]
        log(f"  病人筛选 {sorted(want, key=int)}：{before} → {len(clips)} 个片段")

    if args.sample > 0:
        rng = random.Random(0)
        clips = rng.sample(clips, min(args.sample, len(clips)))
    if args.limit > 0:
        clips = clips[: args.limit]
    return clips


# ═══════════════════════════════════════════════════════════════════
# 方案 1：MediaPipe FaceMesh（逐帧独立检测）
# ═══════════════════════════════════════════════════════════════════
def _mp_detect_all(frames, extra_ids=None):
    """逐帧 FaceMesh -> {lm_id: (T,2) ndarray, NaN=未检出}

    extra_ids 非空时额外保留这些关键点（几何分析用：3D 头姿 + 自标定）。
    """
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    ids = [LM_NOSE, LM_IRIS_L, LM_IRIS_R, LM_LID_L, LM_LID_R]
    if extra_ids:
        ids = sorted(set(ids) | set(extra_ids))
    out = {i: np.full((len(frames), 2), np.nan) for i in ids}
    for t, bgr in enumerate(frames):
        res = fm.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            continue
        lm = res.multi_face_landmarks[0].landmark
        h, w = bgr.shape[:2]
        for i in ids:
            if i < len(lm):
                out[i][t] = (lm[i].x * w, lm[i].y * h)
    fm.close()
    return out


def _compute_geometry(clip, det, w, h, geo_pose, geo_cal, geo_eye):
    """由逐帧关键点算 3D 头姿 / mm_per_px / 眼在眶内转角，写入三个 dict。

    抽出来给 mediapipe 与三个跟踪方法共用：只要同一趟 FaceMesh 拿到了
    GEOM_LANDMARKS，几何就不必再单独读一遍视频。
    """
    try:
        yaw, pitch, roll, rmse, gok = geometry_features.compute_head_pose(
            det, w, h, GEOM_LANDMARKS)
        # 杠杆臂估计的头转角（比 solvePnP 裸欧拉角稳健，见 geometry_features）
        lev = geometry_features.compute_head_angle_lever(det, w, h, GEOM_LANDMARKS)
        geo_pose[clip] = dict(yaw=yaw, pitch=pitch, roll=roll,
                              rmse=rmse, ok=gok, **lev)
        cal = geometry_features.compute_calibration(det, w, h, GEOM_LANDMARKS)
        if cal:
            geo_cal[clip] = cal
            geo_eye[clip] = geometry_features.compute_eye_angles(
                det, w, h, GEOM_LANDMARKS, cal["mm_per_px"],
                cal.get("rel_spread"))
    except Exception as exc:                              # noqa: BLE001
        log(f"      !! 几何计算失败（不影响特征）：{exc}")


def method_mediapipe(clips, files, args, seed=None, on_clip=None):
    """MediaPipe 逐帧独立检测。vis 用「是否检出」二值化。

    若 args.geometry 为真，同时算 3D 头姿与 mm_per_px，另存 geometry/。
    """
    per_clip = dict(seed[0]) if seed else {}
    meta = dict(seed[1]) if seed else {}
    geo_pose, geo_cal, geo_eye = {}, {}, {}
    for clip in clips:
        if clip in per_clip:                       # 断点续跑：已完成
            continue
        path = files[clip]
        frames, fps, (w, h) = read_frames(path)
        if args.cap:
            frames = frames[: args.cap]
        _pp = getattr(args, "preproc", "none") or "none"
        if _pp != "none":
            frames = preproc_frames(frames, _pp)
        meta[clip] = dict(fps=float(fps or 0.0), width=int(w), height=int(h),
                          n_frames=len(frames))
        want_geo = getattr(args, "geometry", True)
        # 眼角（33/133/263/362）无论是否算几何都要——诊断图的扫视速度依赖它，
        # 且同一趟 FaceMesh 多取 4 个点几乎零开销。
        extra = set(CORNER_IDS)
        if want_geo:
            extra |= set(GEOM_LANDMARKS)
        det = _mp_detect_all(frames, extra_ids=sorted(extra))
        if want_geo:
            _compute_geometry(clip, det, w, h, geo_pose, geo_cal, geo_eye)

        def pack(lm_id, fallback=None):
            p = det[lm_id]
            if fallback is not None:
                fb = det[fallback]
                m = ~np.isfinite(p).all(axis=1)
                p = p.copy()
                p[m] = fb[m]
            ok = np.isfinite(p).all(axis=1)
            return p[:, 0], p[:, 1], ok.astype(float), ok.astype(int)

        per_clip[clip] = {
            "left": pack(PATIENT_LEFT_LM, PATIENT_LEFT_LID),
            "right": pack(PATIENT_RIGHT_LM, PATIENT_RIGHT_LID),
            "head": pack(LM_NOSE),
        }
        # 眼角：供诊断图用「虹膜 − 眼角中点」构造眼在眶内位移（扫视速度）
        cr = {lm: pack(lm) for lm in CORNER_IDS}
        if all(v is not None for v in cr.values()):
            per_clip[clip]["corners"] = cr
        log(f"  {progress_tick()} [mediapipe] {clip}: {len(frames)} 帧  "
            f"眼可用 {per_clip[clip]['left'][3].mean()*100:.0f}%  "
            f"鼻可用 {per_clip[clip]['head'][3].mean()*100:.0f}%  "
            f"眼角 {'齐' if 'corners' in per_clip[clip] else '缺'}")
        if on_clip:
            on_clip(per_clip, meta)
    if geo_pose:
        _save_geometry(geo_pose, geo_cal, geo_eye, meta, args=args,
                       method="mediapipe")
    return per_clip, meta


def _write_geo_csv(path, df, done_clips, subset, name):
    """写几何 CSV；子集运行时与既有文件合并，避免截断全量。"""
    if subset:
        df, kept = _merge_prev(path, df, done_clips)
        if kept:
            log(f"      子集运行：{name} 保留既有 {kept} 行")
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _save_geometry(geo_pose, geo_cal, geo_eye, meta, args=None, method=None):
    """把 3D 头姿、自标定、眼在眶内转角写到特征目录下的 geometry/。

    位置随 method 走：
      · 给了 method → results/features/<source>/<method>/geometry/（自包含，便于单独打包）
      · 没给        → results/features/<source>/geometry/（旧位置，四方法共用）

    ⚠️ 子集运行（-c / -P / -n）会与既有文件**合并**，不会截断全量。
    """
    base = FEATURES_BASE / _src_tag()
    out = base / method / "geometry" if method else base / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    subset = _is_subset_run(args)
    done = set(geo_pose)

    rows = []
    for clip, g in geo_pose.items():
        n = len(g["yaw"])
        ly = g.get("yaw_deg", np.full(n, np.nan))
        lp = g.get("pitch_deg", np.full(n, np.nan))
        # 3D 角速度：平滑后一阶差分（°/s），与 2D 速度同窗口
        _fps = float((meta.get(clip) or {}).get("fps") or 0.0)
        if _fps > 0 and n > 2:
            _yr = np.gradient(_smooth_series(np.asarray(g["yaw"], float),
                                             VEL_SMOOTH_DEFAULT)) * _fps
            _pr = np.gradient(_smooth_series(np.asarray(g["pitch"], float),
                                             VEL_SMOOTH_DEFAULT)) * _fps
            _rr = np.gradient(_smooth_series(np.asarray(g["roll"], float),
                                             VEL_SMOOTH_DEFAULT)) * _fps
        else:
            _yr = _pr = _rr = np.full(n, np.nan)
        for t in range(n):
            rows.append({
                "clip_name": clip, "frame_id": t,
                "yaw_deg": g["yaw"][t], "pitch_deg": g["pitch"][t],
                "roll_deg": g["roll"][t], "reproj_rmse": g["rmse"][t],
                "ok": int(g["ok"][t]),
                # 杠杆臂口径（推荐用于 VOR 增益）
                "yaw_lever_deg": ly[t], "pitch_lever_deg": lp[t],
                # 解 3D 后的角速度
                "yaw_rate_dps": _yr[t], "pitch_rate_dps": _pr[t],
                "roll_rate_dps": _rr[t],
            })
    if rows:
        _write_geo_csv(out / "head_pose.csv", pd.DataFrame(rows), done, subset,
                       "head_pose.csv")

    crows = []
    for clip, c in sorted(geo_cal.items()):
        crows.append({"clip_name": clip,
                      "mm_per_px": c["mm_per_px"],
                      "rel_spread": c["rel_spread"],
                      "n_scales": c["n_scales"],
                      "frontal_frame": c["frontal_frame"]})
    if crows:
        _write_geo_csv(out / "calibration.csv", pd.DataFrame(crows), done, subset,
                       "calibration.csv")

    # 眼在眶内转角（VOR 增益的分子）
    erows = []
    for clip, eye in sorted(geo_eye.items()):
        if not eye:
            continue
        # compute_eye_angles 的 "left"/"right" 是**图像方位**；
        # 对外写出时换成**病人视角**（图像左 = 病人右），见 PATIENT_LEFT_LM 注释。
        L, R = eye.get("right"), eye.get("left")
        n = len(geo_pose[clip]["yaw"])
        _fps = float((meta.get(clip) or {}).get("fps") or 0.0)

        def _rate(arr):
            """平滑后一阶差分（°/s）；长度对齐到 n，缺测填 NaN。"""
            if arr is None:
                return np.full(n, np.nan)
            a = np.asarray(arr, float)
            m = min(len(a), n)
            out = np.full(n, np.nan)
            if _fps > 0 and m > 2:
                out[:m] = np.gradient(
                    _smooth_series(a[:m], VEL_SMOOTH_DEFAULT)) * _fps
            return out

        _lxr = _rate(L["deg_x"] if L else None)
        _lyr = _rate(L["deg_y"] if L else None)
        _rxr = _rate(R["deg_x"] if R else None)
        _ryr = _rate(R["deg_y"] if R else None)
        for t in range(n):
            erows.append({
                "clip_name": clip, "frame_id": t,
                "eye_l_deg_x": L["deg_x"][t] if L else np.nan,
                "eye_l_deg_y": L["deg_y"][t] if L else np.nan,
                "eye_r_deg_x": R["deg_x"][t] if R else np.nan,
                "eye_r_deg_y": R["deg_y"][t] if R else np.nan,
                "eye_l_res_x": L["res_x"][t] if L else np.nan,
                "eye_r_res_x": R["res_x"][t] if R else np.nan,
                "sigma_deg": L["sigma_deg"][t] if L else np.nan,
                # 眼在眶内角速度（°/s）
                "eye_l_deg_x_rate": _lxr[t], "eye_l_deg_y_rate": _lyr[t],
                "eye_r_deg_x_rate": _rxr[t], "eye_r_deg_y_rate": _ryr[t],
            })
    if erows:
        _write_geo_csv(out / "eye_in_orbit.csv", pd.DataFrame(erows), done, subset,
                       "eye_in_orbit.csv")

    # 元信息：每片段的标定与姿态可用率
    mrows = []
    for clip in sorted(geo_pose):
        m = meta.get(clip, {})
        mrows.append({"clip_name": clip,
                      "n_frames": m.get("n_frames", len(geo_pose[clip]["yaw"])),
                      "width": m.get("width"), "height": m.get("height"),
                      "fps": m.get("fps"),
                      "mm_per_px": geo_cal.get(clip, {}).get("mm_per_px"),
                      "calib_rel_spread": geo_cal.get(clip, {}).get("rel_spread"),
                      "pose_ok_rate": float(np.mean(geo_pose[clip]["ok"]))})
    if mrows:
        _write_geo_csv(out / "_meta.csv", pd.DataFrame(mrows), done, subset,
                       "_meta.csv")

    log(f"      几何 → {out}")
    log(f"        head_pose.csv    {len(rows)} 行（{len(geo_pose)} 片段）")
    log(f"        eye_in_orbit.csv {len(erows)} 行")
    log(f"        calibration.csv  {len(crows)} 片段有标定")


# ═══════════════════════════════════════════════════════════════════
# 方案 2/3：CoTracker3（online / offline 共用一套前处理）
# ═══════════════════════════════════════════════════════════════════
_MODEL_CACHE = {}


def _get_cotracker(name, window_len=16):
    key = (name, window_len)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    import torch
    if name == "online":
        from cotracker.predictor import CoTrackerOnlinePredictor
        m = CoTrackerOnlinePredictor(
            checkpoint=str(CKPT_DIR / "scaled_online.pth"),
            window_len=window_len, v2=False).cuda()
    else:
        from cotracker.predictor import CoTrackerPredictor
        m = CoTrackerPredictor(
            checkpoint=str(CKPT_DIR / "scaled_offline.pth"),
            window_len=60, v2=False).cuda()
    _MODEL_CACHE[key] = m
    return m


def _run_cotracker(frames, model_name, queries, window_len=16,
                   offline_cut=None):
    """跑 CoTracker3 -> (pred (T,N,2), vis (T,N), 秒, 显存MB)

    online：窗口 16 / 步长 8，块长必须 <= window_len，靠右对齐拼接。
    offline：权重硬绑定 window_len=60，显存与「分辨率×帧数」成正比，
             故 60 帧窗口滑窗（重叠 12），块间用上块末帧位置重置查询点。
    """
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    T = len(frames)
    # 视频常驻 CPU（uint8），每次只把当前块搬到 GPU。
    # 若整段一次性 .float().cuda()，1024x768/1280x1024 的长片段会直接打满 8GB 显存。
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()

    def gpu_chunk(a, b):
        """取 [a,b) 帧 → (1,3,n,H,W) float32 on GPU"""
        return video[a:b].float().cuda().unsqueeze(0)

    def pad_to(chunk, want):
        if chunk.shape[1] < want:
            k = want - chunk.shape[1]
            chunk = torch.cat([chunk, chunk[:, -1:].expand(-1, k, -1, -1, -1)], 1)
        return chunk

    t0 = time.time()
    if model_name == "online":
        model = _get_cotracker("online", window_len)
        step = model.step
        # 第一块要**保留全部 window_len 帧**：它是 is_first_step，所有帧都是新的。
        # 旧实现把这一步的返回值丢掉、循环从 ind=0 重跑并只取末 step 帧，
        # 导致前 step 帧从未输出 → 整条轨迹**前移 step 帧**
        # （实测与 MediaPipe 的最佳对齐滞后 −6~−10 帧，正好等于 step=8）。
        n0 = min(window_len, T)
        # is_first_step 只做状态初始化并返回 (None, None)，不产出轨迹。
        model(video_chunk=pad_to(gpu_chunk(0, n0), window_len),
              is_first_step=True, queries=queries.cuda())
        # 第一块的普通调用返回全部 window_len 帧，**全部是新帧**，不能只取末 step 帧。
        pr, vi = model(video_chunk=pad_to(gpu_chunk(0, n0), window_len))
        tracks, viss = [pr[:, :n0].cpu()], [vi[:, :n0].cpu()]
        for ind in range(step, T - step, step):
            chunk = pad_to(gpu_chunk(ind, ind + window_len), window_len)
            pr, vi = model(video_chunk=chunk)
            tracks.append(pr[:, -step:].cpu()); viss.append(vi[:, -step:].cpu())
            del chunk
            torch.cuda.empty_cache()
        pred = torch.cat(tracks, 1); vis = torch.cat(viss, 1)
        if pred.shape[1] > T:
            # 必须从**头部**截，不能取末 T 帧（那会把偏移又加回来）
            pred, vis = pred[:, :T], vis[:, :T]
    else:
        S, ov = 60, 12
        # 块间重叠 ov 帧 → 新块前 ov 帧必须丢弃，否则重复计入、序列与真实帧错位。
        # 旧值 ov//2 会让每个接缝重复 ov/2 帧（实测 182 帧片段拼出 200 帧，
        # 截断到 T 后尾部 18 帧丢失、整体时间轴被压缩）。
        cut_ov = ov if offline_cut is None else int(offline_cut)
        model = _get_cotracker("offline")
        preds, viss = [], []
        cur_q = queries.clone()
        cur_q[0, :, 0] = torch.clamp(cur_q[0, :, 0], 0, S - 1)
        for s in range(0, T, S - ov):
            e = min(s + S, T)
            cut = 0 if s == 0 else cut_ov
            # 这一块扣掉重叠后必须还有新帧，否则 pr[cut:] 为空、
            # 后面 preds[-1][-1] 会 IndexError（实测 T ≡ 12 (mod 48) 的片段全中）。
            if e - s - cut <= 0:
                break
            chunk = pad_to(gpu_chunk(s, e), S)
            pr, vi = model(chunk, queries=cur_q.cuda())
            pr = pr[0, : e - s].detach().cpu().numpy()
            vi = vi[0, : e - s].detach().cpu().numpy()
            preds.append(pr[cut:]); viss.append(vi[cut:])
            del chunk
            torch.cuda.empty_cache()
            cur_q = torch.zeros_like(cur_q)
            cur_q[0, :, 0] = 0
            cur_q[0, :, 1:] = torch.from_numpy(
                np.nan_to_num(preds[-1][-1], nan=0.0))
        if not preds:
            raise RuntimeError(f"片段过短（{T} 帧），offline 模式无法处理")
        pred = np.concatenate(preds, 0); vis = np.concatenate(viss, 0)

    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if torch.is_tensor(pred):
        pred = pred[0].detach().cpu().numpy()
    if torch.is_tensor(vis):
        vis = vis[0].detach().cpu().numpy()
    if vis.ndim == 1:
        vis = vis[:, None]
    # 对齐到原序列长度
    if pred.shape[0] != T:
        if pred.shape[0] > T:
            pred, vis = pred[:T], vis[:T]
        else:
            pad = T - pred.shape[0]
            pred = np.concatenate([pred, np.repeat(pred[-1:], pad, 0)], 0)
            vis = np.concatenate([vis, np.repeat(vis[-1:], pad, 0)], 0)
    del video
    torch.cuda.empty_cache()
    return pred, vis, dt, peak


def _pick_query(det, fid_candidates):
    """在候选帧里找第一个「左虹膜/右虹膜/鼻尖」都可检出的帧"""
    for cand in fid_candidates:
        p = []
        for lm in (LM_IRIS_L, LM_IRIS_R, LM_NOSE):
            q = det[lm][cand]
            if not np.isfinite(q).all():
                p = None
                break
            p.append(q)
        if p:
            return cand, np.array(p, dtype=np.float32)
    return None, None


def _pick_query_all(det, candidates, ids, required=3):
    """找第一个「前 required 个点都可检出」的帧，返回该帧**全部可用点**

    与 `_pick_query` 的区别：不要求所有点都齐，只要求前 required 个（虹膜 L/R + 鼻尖）；
    眼角等附加点有就带上，没有就跳过（`keep` 记录实际查询了哪些 landmark）。
    """
    for cand in candidates:
        base = [det[i][cand] for i in ids[:required] if i in det]
        if len(base) < required or not all(np.isfinite(p).all() for p in base):
            continue
        pts, keep = [], []
        for i in ids:
            if i not in det:
                continue
            p = det[i][cand]
            if np.isfinite(p).all():
                pts.append(p)
                keep.append(i)
        return cand, np.array(pts, dtype=np.float32), keep
    return None, None, None


# ── 虹膜查询点吸附到瞳孔（2026-12-28）────────────────────────────────────
# 为什么需要：MediaPipe 的虹膜关键点（468/473）在小脸 / 大角度转头 / 半闭眼时会失灵。
# 实测 RP_negative_p17_7（眼宽 60 px、yaw −33~−41°）：468/473 几乎停在眼角中点
# （眼宽 0.53 处），而真正瞳孔在 0.88 处 → 差 12–14 px（≈3.7 mm ≈ 17° 眼位）。
# LocoTrack 只能忠实跟踪「给它的那个纹理点」，于是整段偏在虹膜鼻侧缘。
# 修法：在查询帧上，于眼框内找最暗连通块（瞳孔）质心，仅当 MediaPipe 点明显偏离它
# （≥10% 眼宽）时才吸附；多重护栏（块位置须在眼裂内、面积占比合理）不过就保持原样。
PUPIL_SNAP_MIN_FRAC = 0.10     # 偏离 ≥10% 眼宽才吸附
PUPIL_SNAP_MAX_FRAC = 0.45
PUPIL_SNAP_POS_RANGE = (0.08, 0.96)   # 暗团沿眼角轴位置（0=内眼角，1=外眼角）
PUPIL_SNAP_AREA_FRAC = (0.004, 0.25)  # 暗团面积 / 眼框面积
PUPIL_SNAP_DELTA = 18.0        # 阈值 = 眼框内灰度 p1 + 18


def _pupil_blob_center(frame_bgr, c_in, c_out):
    """眼框内最暗连通块（瞳孔）质心；失败返回 None。

    frame_bgr：BGR 帧；c_in/c_out：该眼内/外眼角像素坐标。
    返回 dict(cx, cy, L, pos, area, frac)；pos = 质心沿眼角轴的位置（0 内眼角 → 1 外眼角）。
    """
    try:
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    except Exception:                                        # noqa: BLE001
        return None
    H, W = g.shape[:2]
    c_in = np.asarray(c_in, float); c_out = np.asarray(c_out, float)
    if not (np.isfinite(c_in).all() and np.isfinite(c_out).all()):
        return None
    e = c_out - c_in
    L = float(np.linalg.norm(e))
    if not np.isfinite(L) or L < 12.0:
        return None
    u = e / L
    v = np.array([-u[1], u[0]])
    cs = np.array([c_in + a * e + b * L * v
                   for a in (-0.15, 1.15) for b in (-0.42, 0.42)])
    x0 = int(max(0, np.floor(cs[:, 0].min()))); x1 = int(min(W, np.ceil(cs[:, 0].max()) + 1))
    y0 = int(max(0, np.floor(cs[:, 1].min()))); y1 = int(min(H, np.ceil(cs[:, 1].max()) + 1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    roi = g[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    uu = ((xx - c_in[0]) * u[0] + (yy - c_in[1]) * u[1]) / L
    vv = ((xx - c_in[0]) * v[0] + (yy - c_in[1]) * v[1]) / L
    inbox = (uu >= -0.15) & (uu <= 1.15) & (vv >= -0.42) & (vv <= 0.42)
    vals = roi[inbox]
    if vals.size < 50:
        return None
    thr = float(np.percentile(vals, 1)) + PUPIL_SNAP_DELTA
    mask = ((roi < thr) & inbox).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = float(cent[k][0] + x0), float(cent[k][1] + y0)
    area = int(stats[k, cv2.CC_STAT_AREA])
    pos = float(((cx - c_in[0]) * u[0] + (cy - c_in[1]) * u[1]) / L)
    return dict(cx=cx, cy=cy, L=L, pos=pos, area=area,
                frac=area / max(1.0, float(inbox.sum())))


def _snap_iris_query(frame_bgr, pts, keep, det, t):
    """把虹膜查询点（pts 中 468/473 两项）吸附到瞳孔暗团质心。

    返回 (pts_new, deltas)。deltas = {lm: (dx, dy)}，仅包含被吸附的点（Δ = 吸附后 − 原值）；
    锚点（anchors）需同步加上同一 Δ（否则锚定重定位会把吸附后的轨道拽回偏的 MediaPipe 点）。
    未触发护栏（偏离 <10% 眼宽 / 暗团位置或面积异常 / 眼角缺失）时保持原样。
    """
    pts_new = np.asarray(pts, np.float32).copy()
    deltas = {}
    for lm, cin_lm, cout_lm in ((473, 362, 263), (468, 133, 33)):
        if lm not in keep or cin_lm not in det or cout_lm not in det:
            continue
        j = keep.index(lm)
        try:
            ci = np.asarray(det[cin_lm][t], float)
            co = np.asarray(det[cout_lm][t], float)
        except Exception:                                    # noqa: BLE001
            continue
        if not (np.isfinite(ci).all() and np.isfinite(co).all()):
            continue
        r = _pupil_blob_center(frame_bgr, ci, co)
        if r is None:
            continue
        d = float(np.hypot(r["cx"] - pts_new[j][0], r["cy"] - pts_new[j][1])) / max(r["L"], 1e-6)
        if not (PUPIL_SNAP_MIN_FRAC <= d <= PUPIL_SNAP_MAX_FRAC):
            continue
        if not (PUPIL_SNAP_POS_RANGE[0] <= r["pos"] <= PUPIL_SNAP_POS_RANGE[1]):
            continue
        if not (PUPIL_SNAP_AREA_FRAC[0] <= r["frac"] <= PUPIL_SNAP_AREA_FRAC[1]):
            continue
        dx = r["cx"] - float(pts_new[j][0]); dy = r["cy"] - float(pts_new[j][1])
        pts_new[j] = (r["cx"], r["cy"])
        deltas[lm] = (dx, dy)
    return pts_new, deltas


def _method_cotracker(clips, files, args, model_name, seed=None, on_clip=None):
    per_clip = dict(seed[0]) if seed else {}
    meta = dict(seed[1]) if seed else {}
    geo_pose, geo_cal, geo_eye = {}, {}, {}
    for clip in clips:
        if clip in per_clip:                       # 断点续跑：已完成
            continue
        path = files[clip]
        frames, fps, (w, h) = read_frames(path)
        if args.cap:
            frames = frames[: args.cap]
        _pp = getattr(args, "preproc", "none") or "none"
        if _pp != "none":
            frames = preproc_frames(frames, _pp)
        T = len(frames)
        meta[clip] = dict(fps=float(fps or 0.0), width=int(w), height=int(h),
                          n_frames=T)
        log(f"\n  {progress_tick()} [{model_name}] {clip}: {T} 帧 {w}x{h}@{fps:.0f}")

        # 不开几何时只在前 30 帧跑 MediaPipe 取查询点；
        # 开几何时扩到全帧——同一趟 FaceMesh 顺带把 3D 头姿算掉，
        # 比"跑完 cotracker 再单跑一趟 mediapipe"省一次视频解码。
        head = min(30, T)
        want_geo = getattr(args, "geometry", True)
        if want_geo:
            det = _mp_detect_all(frames, extra_ids=sorted(GEOM_LANDMARKS))
        else:
            det = _mp_detect_all(frames[:head])
        fid, pts = _pick_query(det, range(head))
        if fid is None:
            log("      !! 前 30 帧无足够关键点，跳过")
            continue

        q = np.zeros((1, 3, 3), dtype=np.float32)     # [B, N, 3] = (t,x,y)
        q[0, :, 1:] = pts
        q[0, :, 0] = fid
        import torch
        try:
            pred, vis, dt, peak = _run_cotracker(frames, model_name,
                                                 torch.from_numpy(q))
        except Exception as exc:                      # noqa: BLE001
            log(f"      !! 跟踪失败，跳过：{exc}")
            continue
        log(f"      查询帧 {fid}  跟踪 {dt:.1f}s ({T/max(dt,1e-6):.0f}fps)  "
            f"显存 {peak:.0f}MB")

        def pack(j):
            p = pred[:, j, :]
            # _run_cotracker 已把 vis 压成 2D (T,N)；兼容仍为 3D 的情况
            if vis.ndim == 2:
                v = vis[:, j]
            elif vis.ndim == 3:
                v = vis[:, j, 0]
            else:
                v = vis
            v = np.asarray(v, dtype=float).reshape(-1)[: len(p)]
            ok = np.isfinite(p).all(axis=1) & (v > 0.5)
            xs = np.where(ok, p[:, 0], np.nan)
            ys = np.where(ok, p[:, 1], np.nan)
            return xs, ys, np.clip(v, 0, 1), ok.astype(int)

        # CoTracker 查询顺序固定为 (468=图像左, 473=图像右, 鼻尖)
        # → 病人左眼 = index 1，病人右眼 = index 0（见 PATIENT_LEFT_LM 注释）
        per_clip[clip] = {"left": pack(1), "right": pack(0), "head": pack(2)}
        log(f"      眼可用 {per_clip[clip]['left'][3].mean()*100:.0f}%  "
            f"鼻可用 {per_clip[clip]['head'][3].mean()*100:.0f}%")
        if want_geo:
            _compute_geometry(clip, det, w, h, geo_pose, geo_cal, geo_eye)
            log(f"      几何 {'已算' if clip in geo_pose else '失败'}")
        if on_clip:
            on_clip(per_clip, meta)
    if geo_pose:
        _save_geometry(geo_pose, geo_cal, geo_eye, meta, args=args,
                       method=f"cotracker_{model_name}")
    return per_clip, meta


def method_cotracker_online(clips, files, args, seed=None, on_clip=None):
    return _method_cotracker(clips, files, args, "online", seed, on_clip)


def method_cotracker_offline(clips, files, args, seed=None, on_clip=None):
    return _method_cotracker(clips, files, args, "offline", seed, on_clip)


# ═══════════════════════════════════════════════════════════════════
# LocoTrack（ECCV 2024）—— 整帧缩放到 256，分块 + 查询点接力
# ═══════════════════════════════════════════════════════════════════
LT_DIR = ROOT / "models" / "locotrack"
_LT_CACHE = {}
_LT_FORCED_DEVICE = None


def _lt_mode():
    return (os.environ.get("IHIT_LT_DEVICE") or "auto").strip().lower()


def locotrack_device():
    """LocoTrack 推理设备：auto→CUDA→MPS→CPU；可用 IHIT_LT_DEVICE 强制指定。

    - Windows / Linux：有 CUDA 用 CUDA，否则 CPU；
    - Apple Silicon：无 CUDA 时优先 MPS（PyTorch >= 2.3 的 Metal 后端），否则 CPU；
    - Intel Mac：PyTorch 没有 MPS，走 CPU。
    auto 模式下如果 MPS 实测不可用，_get_locotrack() 会把设备锁定到 CPU。
    """
    import torch
    if _LT_FORCED_DEVICE is not None:
        return _LT_FORCED_DEVICE
    mode = _lt_mode()
    if mode not in ("auto", "cuda", "mps", "cpu"):
        raise RuntimeError(
            f"IHIT_LT_DEVICE 只支持 auto/cuda/mps/cpu，当前为 {mode!r}")
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "IHIT_LT_DEVICE=cuda，但当前 PyTorch 没有可用的 CUDA 设备")
        return torch.device("cuda")
    if mode == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError(
                "IHIT_LT_DEVICE=mps，但当前 PyTorch/Mac 没有可用的 MPS 后端")
        return torch.device("mps")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and getattr(mps, "is_built", lambda: True)():
        return torch.device("mps")
    return torch.device("cpu")


def locotrack_device_name():
    """当前/首选设备名；设备初始化失败时返回 unavailable（供 UI 状态显示）。"""
    try:
        return str(locotrack_device())
    except Exception:                                        # noqa: BLE001
        return "unavailable"


def _lt_sync(device=None):
    """推理计时/读取结果前同步异步设备；CPU 为空操作。"""
    import torch
    d = locotrack_device() if device is None else torch.device(device)
    try:
        if d.type == "cuda":
            torch.cuda.synchronize(d)
        elif d.type == "mps":
            torch.mps.synchronize()
    except Exception:                                        # noqa: BLE001
        pass


def _lt_reset_peak(device=None):
    import torch
    d = locotrack_device() if device is None else torch.device(device)
    if d.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(d)


def _lt_peak_mb(device=None):
    """CUDA 返回峰值显存；MPS 返回当前驱动分配；CPU 返回 0。单位 MB。"""
    import torch
    d = locotrack_device() if device is None else torch.device(device)
    try:
        if d.type == "cuda" and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(d) / 1024 ** 2)
        if d.type == "mps":
            for fn in ("driver_allocated_memory", "current_allocated_memory"):
                f = getattr(torch.mps, fn, None)
                if callable(f):
                    return float(f() / 1024 ** 2)
    except Exception:                                        # noqa: BLE001
        pass
    return 0.0


def _lt_empty_cache(device=None):
    import torch
    d = locotrack_device() if device is None else torch.device(device)
    try:
        if d.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif d.type == "mps":
            torch.mps.empty_cache()
    except Exception:                                        # noqa: BLE001
        pass


def _lt_force_cpu(reason):
    global _LT_FORCED_DEVICE
    import torch
    _LT_FORCED_DEVICE = torch.device("cpu")
    log(f"      !! LocoTrack 在 MPS 上不可用，自动回退 CPU：{reason}")


def _probe_locotrack_model(model, device):
    """MPS 启动自检：跑一次极小前向，提前发现不支持的算子/显存不足。"""
    import torch
    torch.manual_seed(0)
    video = torch.zeros((1, 4, 256, 256, 3), dtype=torch.float32, device=device)
    queries = torch.tensor(
        [[[0.0, 128.0, 128.0], [0.0, 100.0, 160.0], [0.0, 90.0, 80.0]]],
        dtype=torch.float32, device=device)
    with torch.inference_mode():
        out = model(video, queries)
    _lt_sync(device)
    if "tracks" not in out or not bool(torch.isfinite(out["tracks"]).all().item()):
        raise RuntimeError("MPS 前向输出为空或包含非有限值")


def _get_locotrack():
    import torch
    if "m" in _LT_CACHE:
        return _LT_CACHE["m"]
    src = LT_DIR / "locotrack_pytorch"
    ckpt = LT_DIR / "ckpt" / "locotrack_base.ckpt"
    if not ckpt.exists():
        raise RuntimeError(
            f"缺少 LocoTrack 权重：{ckpt}\n"
            "  下载 https://hf-mirror.com/datasets/hamacojr/LocoTrack-pytorch-weights"
            "/resolve/main/locotrack_base.ckpt")
    if not src.exists():
        raise RuntimeError(f"缺少 LocoTrack 源码：{src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from models.locotrack_model import load_model
    device = locotrack_device()
    log(f"      · LocoTrack 设备：{device.type.upper()}（torch {torch.__version__}）")
    m = load_model(ckpt_path=str(ckpt), model_size="base").to(device).eval()
    if device.type == "mps":
        try:
            _probe_locotrack_model(m, device)
        except Exception as exc:                            # noqa: BLE001
            if _lt_mode() != "auto":
                raise RuntimeError(
                    f"LocoTrack 在 MPS 上前向失败：{exc}；"
                    "请设置 IHIT_LT_DEVICE=cpu 或 auto") from exc
            _lt_force_cpu(str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__)
            m = m.to(locotrack_device()).eval()
    _LT_CACHE["m"] = m
    return m


# LocoTrack 分块参数（2026-10-25 实测调优，6 片段中位）
#   chunk 48 / ov 4  → err 0.97 / 1.53 px，129 fps，1.3 GB
#   chunk 96 / ov 8  → err 0.80 / 0.95 px，155 fps，2.5 GB   ← 采用
#   chunk 192 / ov 16→ err 0.84 / 0.30 px， 35 fps，5.0 GB（显存与时延都不划算）
# 块越长时序上下文越足，精度越好；但超过 96 后模型内部窗口效率骤降，吞吐掉 4 倍。
LT_CHUNK = 96
LT_OVERLAP = 8

# 锚定重定位（2026-12-27）：LocoTrack 逐帧局部相关会累积漂移、滑到邻近结构
# （内眼角/鼻梁），vis 仍是 0.6–1.0 不报警（见 p14_47 的 468）。这里用 MediaPipe
# 逐帧虹膜关键点做锚：某帧轨迹与锚偏差 > LT_ANCHOR_PX 时，就地用锚的位置重置
# 分块查询，从该帧重跑（最多 LT_ANCHOR_MAX 次）。anchors 为与 pts 同序的
# (T,2) 数组列表（NaN=该帧无锚）；不传/长度不符时退化为原逻辑。
LT_ANCHOR_PX = 20.0
LT_ANCHOR_MAX = 20


def _run_locotrack(frames, pts, t_query=0, res=256, chunk=None, overlap=None,
                   anchors=None):
    """返回 pred (T,N,2) 原帧坐标、vis (T,N)、耗时、显存/设备内存峰值

    口径：**整帧 resize 到 res x res**。2026-10-22 实测，原生分辨率 ROI 裁切
    反而略差（3.58 vs 2.87px）——与论文「高分辨率下局部相关性有效感受野减小」一致。

    分块 + 查询点接力：查询点设在**块首帧**，位置由上一块最后一个保留帧接力。
    这一步是精度关键：整段一次送入或块间不接力会让漂移累积（实测 iris 243px → 2.07px）。

    设备内存不足时自动退回小分块（chunk=48/ov=4）。CUDA/MPS/CPU 由
    locotrack_device() 选择，Windows 有 CUDA 时行为与旧版一致。
    """
    chunk = LT_CHUNK if chunk is None else chunk
    overlap = LT_OVERLAP if overlap is None else overlap
    try:
        return _run_locotrack_impl(frames, pts, t_query, res, chunk, overlap,
                                   anchors=anchors)
    except RuntimeError as exc:                       # 显存/内存 OOM → 降档重试
        msg = str(exc).lower()
        if not any(k in msg for k in ("out of memory", "outofmemory",
                                      "can't allocate memory")) or chunk <= 48:
            raise
        log(f"      !! 设备内存不足（chunk={chunk}），退回 chunk=48/overlap=4 重试")
        _lt_empty_cache()
        return _run_locotrack_impl(frames, pts, t_query, res, 48, 4,
                                   anchors=anchors)


def _run_locotrack_impl(frames, pts, t_query, res, chunk, overlap, anchors=None):
    """`_run_locotrack` 的实际实现（分块推理）"""
    import torch
    model = _get_locotrack()
    device = locotrack_device()
    T = len(frames)
    H, W = frames[0].shape[:2]
    scale = np.array([W / res, H / res], np.float32)

    small = [cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA) for f in frames]
    N = pts.shape[0]
    pred = np.full((T, N, 2), np.nan, np.float32)
    vis = np.zeros((T, N), np.float32)

    # 锚定重定位用：anchors 列表 [(T,2)]*N → (N,T,2)；形状不符则不用
    ank = None
    if anchors is not None:
        try:
            ank = np.stack([np.asarray(a, dtype=np.float32) for a in anchors], 0)
            if ank.shape[0] != N or ank.shape[1] != T:
                ank = None
        except Exception:                                    # noqa: BLE001
            ank = None
    n_anchor = 0

    _lt_reset_peak(device)
    _lt_sync(device)
    t0 = time.time()
    cur = np.asarray(pts, np.float32) / scale
    a = max(0, int(t_query))
    while a < T:
        b = min(T, a + chunk)
        seg = small[a:b]
        n = len(seg)
        if n < 2:
            pred[a:b] = cur * scale
            vis[a:b] = 1.0
            break
        vid = np.stack(seg).astype(np.float32) / 255.0 * 2.0 - 1.0
        v = torch.from_numpy(vid).unsqueeze(0).to(device)
        q = torch.zeros((1, N, 3), dtype=torch.float32, device=device)
        q[0, :, 0] = 0.0                                     # 查询在块首帧
        q[0, :, 1] = torch.from_numpy(cur[:, 1])              # y
        q[0, :, 2] = torch.from_numpy(cur[:, 0])              # x
        with torch.no_grad():
            o = model(v, q)
        tr = o["tracks"][0].float().cpu().numpy()             # (N,n,2)
        oc = torch.sigmoid(o["occlusion"])[0].float().cpu().numpy()
        tr = np.transpose(tr, (1, 0, 2))                      # (n,N,2)
        oc = np.transpose(oc, (1, 0))                         # (n,N)

        keep = n if b >= T else max(1, n - overlap)
        pred[a:a + keep] = tr[:keep] * scale
        vis[a:a + keep] = np.clip(1.0 - oc[:keep], 0.0, 1.0)

        # —— 锚定重定位：某帧轨迹偏离 MediaPipe 锚 > LT_ANCHOR_PX → 用锚重置查询 ——
        if ank is not None and n_anchor < LT_ANCHOR_MAX:
            tr_full = tr[:keep] * scale                          # (keep,N,2)
            aa = np.transpose(ank[:, a:a + keep, :], (1, 0, 2))  # (keep,N,2)
            d = np.linalg.norm(tr_full - aa, axis=-1)            # (keep,N)
            dm = np.nanmax(d[:, :2], axis=1)                     # 只看虹膜两点
            hit = np.where(np.nan_to_num(dm, nan=0.0) > LT_ANCHOR_PX)[0]
            if hit.size:
                f = a + int(hit[0])
                nxt = ank[:, f, :] / scale                       # (N,2)
                if f < T and np.isfinite(nxt).all():
                    cur = nxt.astype(np.float32).copy()
                    a = f
                    n_anchor += 1
                    continue
        if b >= T:
            break
        cur = tr[keep - 1].copy()
        a = a + keep

    if n_anchor:
        log(f"      · 锚定重定位 {n_anchor} 次")
    _lt_sync(device)
    dt = time.time() - t0
    peak = _lt_peak_mb(device)
    return pred, vis, dt, peak


def method_locotrack(clips, files, args, seed=None, on_clip=None):
    per_clip = dict(seed[0]) if seed else {}
    meta = dict(seed[1]) if seed else {}
    geo_pose, geo_cal, geo_eye = {}, {}, {}
    for clip in clips:
        if clip in per_clip:                       # 断点续跑：已完成
            continue
        path = files[clip]
        frames, fps, (w, h) = read_frames(path)
        if args.cap:
            frames = frames[: args.cap]
        _pp = getattr(args, "preproc", "none") or "none"
        if _pp != "none":
            frames = preproc_frames(frames, _pp)
        T = len(frames)
        meta[clip] = dict(fps=float(fps or 0.0), width=int(w), height=int(h),
                          n_frames=T)
        log(f"\n  {progress_tick()} [locotrack] {clip}: {T} 帧 {w}x{h}@{fps:.0f}")

        head = min(30, T)
        want_geo = getattr(args, "geometry", True)
        extra = set(CORNER_IDS)
        if want_geo:
            # 一次全帧 FaceMesh 同时拿查询点与几何点，省掉单独跑 mediapipe 的那趟
            extra |= set(GEOM_LANDMARKS)
            det = _mp_detect_all(frames, extra_ids=sorted(extra))
        else:
            det = _mp_detect_all(frames[:head], extra_ids=sorted(extra))
        ids = [LM_IRIS_L, LM_IRIS_R, LM_NOSE] + list(CORNER_IDS)
        fid, pts, keep = _pick_query_all(det, range(head), ids, required=3)
        if fid is None:
            log("      !! 前 30 帧无足够关键点，跳过")
            continue
        # 2026-12-28：虹膜查询点吸附到瞳孔暗团质心（MediaPipe 虹膜点可能偏到虹膜缘）
        _delta = {}
        try:
            pts, _delta = _snap_iris_query(frames[fid], pts, keep, det, fid)
            if _delta:
                log("      虹膜查询点吸附到瞳孔: " + ", ".join(
                    f"{k} Δ=({v[0]:+.1f},{v[1]:+.1f})" for k, v in _delta.items()))
        except Exception:                                    # noqa: BLE001
            _delta = {}
        # 锚定重定位的锚 = MediaPipe 逐帧虹膜点（只在 det 覆盖全帧时可用）；
        # 虹膜点被吸附过的，锚同步加同一 Δ（否则会把已吸附到瞳孔的轨道拽回偏的 MP 点）
        anchors = None
        try:
            if all(lm in det and np.asarray(det[lm]).shape[0] == T for lm in keep):
                anchors = [np.asarray(det[lm], float)
                           + np.asarray(_delta.get(lm, (0.0, 0.0)), float)[None, :]
                           for lm in keep]
        except Exception:                                # noqa: BLE001
            anchors = None
        try:
            pred, vis, dt, peak = _run_locotrack(frames, pts, t_query=fid,
                                                 anchors=anchors)
        except Exception as exc:                      # noqa: BLE001
            log(f"      !! 跟踪失败，跳过：{exc}")
            continue
        log(f"      查询帧 {fid}  跟踪 {dt:.1f}s ({T/max(dt,1e-6):.0f}fps)  "
            f"显存 {peak:.0f}MB  点数 {len(keep)}")

        pos = {lm: j for j, lm in enumerate(keep)}

        def pack(lm):
            j = pos.get(lm)
            if j is None:
                return None
            p = pred[:, j, :]
            v = np.asarray(vis[:, j], dtype=float).reshape(-1)[: len(p)]
            ok = np.isfinite(p).all(axis=1) & (v > 0.5)
            xs = np.where(ok, p[:, 0], np.nan)
            ys = np.where(ok, p[:, 1], np.nan)
            return xs, ys, np.clip(v, 0, 1), ok.astype(int)

        per_clip[clip] = {"left": pack(PATIENT_LEFT_LM),
                          "right": pack(PATIENT_RIGHT_LM),
                          "head": pack(LM_NOSE)}
        # 眼角：只有四个都跟上才写（诊断图要用「虹膜 − 眼角中点」构造眼在眶内位移）
        cr = {lm: pack(lm) for lm in CORNER_IDS}
        if all(v is not None for v in cr.values()):
            per_clip[clip]["corners"] = cr
        log(f"      眼可用 {per_clip[clip]['left'][3].mean()*100:.0f}%  "
            f"鼻可用 {per_clip[clip]['head'][3].mean()*100:.0f}%  "
            f"眼角 {'齐' if 'corners' in per_clip[clip] else '缺'}")
        if want_geo:
            _compute_geometry(clip, det, w, h, geo_pose, geo_cal, geo_eye)
            log(f"      几何 {'已算' if clip in geo_pose else '失败'}")
        if on_clip:
            on_clip(per_clip, meta)
    if geo_pose:
        _save_geometry(geo_pose, geo_cal, geo_eye, meta, args=args,
                       method="locotrack")
    return per_clip, meta


# ═══════════════════════════════════════════════════════════════════
METHODS = {
    "mediapipe": method_mediapipe,
    "cotracker_online": method_cotracker_online,
    "cotracker_offline": method_cotracker_offline,
    "locotrack": method_locotrack,
}

# CoTracker 实现仍是 CUDA-only；LocoTrack 已支持 CUDA / MPS / CPU。
_GPU_ONLY_METHODS = ("cotracker_online", "cotracker_offline")
_TORCH_METHODS = ("locotrack",) + _GPU_ONLY_METHODS


def check_method_requirements(methods):
    """跑之前先检查硬件与依赖，给出可执行的提示。

    LocoTrack 现在可在 CUDA / Apple Silicon MPS / CPU 上运行；只有 CoTracker
    仍要求 CUDA。这里在建模前拦截缺 torch/einops 或 CoTracker 无 CUDA 的情况。
    """
    need_torch = [m for m in methods if m in _TORCH_METHODS]
    if not need_torch:
        return

    try:
        import torch
        import importlib.util
    except ImportError:
        raise SystemExit(
            f"[错误] 方法 {need_torch} 需要 PyTorch，但当前环境没装 torch。\n"
            "   · 只想跑 mediapipe：改用  -m mediapipe（纯 CPU，功能完整）\n"
            "   · LocoTrack：安装 desktop/requirements-macos-<arm64|x86_64>.txt\n"
            "     （Windows 用 desktop/requirements-win-gpu.txt）")
    if "locotrack" in need_torch and importlib.util.find_spec("einops") is None:
        raise SystemExit(
            "[错误] locotrack 需要 einops，当前环境未安装。\n"
            "   · LocoTrack 的 Mac 依赖：desktop/requirements-macos-<arch>.txt")
    need_gpu = [m for m in need_torch if m in _GPU_ONLY_METHODS]
    if need_gpu and not torch.cuda.is_available():
        raise SystemExit(
            f"[错误] 方法 {need_gpu} 需要 NVIDIA 显卡 + CUDA，"
            f"但 torch.cuda.is_available() = False。\n"
            f"   · 当前 torch {torch.__version__}\n"
            "   · CoTracker 仍为 CUDA-only；macOS 上请用 locotrack 或 mediapipe")
    for m in need_torch:
        if m.startswith("cotracker"):
            try:
                import cotracker                                  # noqa: F401
            except ImportError:
                raise SystemExit(
                    f"[错误] 方法 {m} 需要 co-tracker 包（不在 PyPI），当前未安装。\n"
                    "   安装方法见 README「安装 CoTracker」一节")


def main():
    ap = argparse.ArgumentParser(
        description="统一特征提取：每种方法输出 left_eye/right_eye/head 三个 CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python extract_features.py -m mediapipe
  python extract_features.py -m cotracker_online --source videos -n 2
  python extract_features.py -m all --source photos -c Z_LA_negative__g148
""")
    ap.add_argument("-m", "--method", required=True,
                    choices=list(METHODS) + ["all"],
                    help="定位方案；all = 依次跑全部")
    ap.add_argument("-s", "--source", default="videos",
                    choices=["photos", "videos", "all"],
                    help="数据源类型（默认 videos）")
    ap.add_argument("-c", "--clips", default="",
                    help="逗号分隔片段名；不填=该数据源全部片段")
    ap.add_argument("-P", "--patient", default="",
                    help="按病人号筛选，逗号分隔（如 8,9,11,21 或 p8,p9）；空=全部")
    ap.add_argument("-n", "--sample", type=int, default=0,
                    help="随机抽 N 个片段（0=全部）")
    ap.add_argument("-L", "--limit", type=int, default=0,
                    help="最多处理前 N 个片段（0=全部）")
    ap.add_argument("--cap", type=int, default=0,
                    help="每片段最多帧数，调试用（0=全部）")
    ap.add_argument("--preproc", default="none", choices=list(PREPROC_MODES),
                    help="追踪前预处理（默认 none）：clahe 灰度增强 / sharp 锐化 / clahe_sharp 两者；"
                         "实测对 LocoTrack 稳定性无收益，仅用于 A/B")
    ap.add_argument("--no-geometry", dest="geometry", action="store_false",
                    help="mediapipe 不额外算 3D 头姿/mm_per_px（默认会算，存 geometry/）")
    ap.set_defaults(geometry=True)
    ap.add_argument("--resume", action="store_true",
                    help="从上次断点继续（跳过已完成的片段）")
    ap.add_argument("--ckpt-every", type=int, default=5,
                    help="每处理 N 个片段存一次断点（默认 5）")
    args = ap.parse_args()

    global _SOURCES
    _SOURCES = resolve_sources(args)
    files = build_clip_index()
    clips = pick_clips(args, files)
    if not clips:
        raise SystemExit(f"数据源 {args.source} 下没有可用片段")

    methods = list(METHODS) if args.method == "all" else [args.method]
    check_method_requirements(methods)
    log(f"方法 {methods}  数据源 {args.source}  片段 {len(clips)} 个")

    for m in methods:
        t0 = time.time()
        log(f"\n{'='*72}\n方案 {m}\n{'='*72}")

        seed = None
        if args.resume:
            seed = load_checkpoint(m)
            done = len(seed[0])
            if done:
                log(f"  断点续跑：已完成 {done} 个片段，跳过")

        # 每 N 个片段落一次盘，长任务中断也能续
        prog = {"n": 0}
        every = max(1, args.ckpt_every)
        todo = len(clips) - len(seed[0]) if seed else len(clips)
        progress_start(todo, t0, skip=len(seed[0]) if seed else 0)
        if todo:
            log(f"  待处理 {todo} 个片段")

        def on_clip(pc, mt, _m=m, _p=prog, _e=every):
            _p["n"] += 1
            if _p["n"] % _e == 0:
                save_checkpoint(_m, pc, mt)
                eta = progress_eta()
                if eta:
                    el, rem = eta
                    log(f"      [断点] 已存 {len(pc)} 个片段  "
                        f"（已用 {fmt_dur(el)}，预计剩余 {fmt_dur(rem)}）")
                else:
                    log(f"      [断点] 已存 {len(pc)} 个片段")

        per_clip, meta = METHODS[m](clips, files, args, seed=seed, on_clip=on_clip)
        if per_clip:
            save_features(m, per_clip, meta, args=args, clips=clips)
            save_checkpoint(m, per_clip, meta)
            log(f"      完成 {len(per_clip)}/{len(clips)} 个片段")
        log(f"  方案 {m} 用时 {fmt_dur(time.time() - t0)}")


if __name__ == "__main__":
    main()
