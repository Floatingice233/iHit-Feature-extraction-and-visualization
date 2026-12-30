"""
位置提取 —— 鼻尖检测器融合 + 眼部加权融合（鼻尖 + 左右瞳孔）
─────────────────────────────────────────────────────────────────
鼻尖：MediaPipe Face Detection 鼻尖关键点 + FaceMesh landmark 1 取平均
左右眼：虹膜中心 + 眼角 + 眼睑三组关键点加权融合
每帧调用 Face Detection 与 FaceMesh 各一次，缺失帧线性插值。
输出：nose_positions.pkl / leye_positions.pkl / reye_positions.pkl
─────────────────────────────────────────────────────────────────
"""

import os
import sys
import random
import argparse
import warnings
import logging
import cv2
import pickle
import numpy as np

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
for _name in ('tensorflow', 'mediapipe', 'absl', 'keras'):
    logging.getLogger(_name).setLevel(logging.ERROR)

# ⚠️ mediapipe 不在模块顶层导入 —— `import mediapipe` 实测要 41 秒
# （TF/XNNPACK 初始化，与建图无关：建图只需 0.1 秒）。本模块被
# export_pupil_trajectory.py 延迟导入，其中 `--mode pkl` 路径根本不需要
# mediapipe；顶层导入会让 `--help` 和 pkl 模式白白干等 40 秒。
# 见 get_face_mesh() / get_face_detection()，首次真正用时才导入并建图。
from frame_source import iter_frame_sources
from landmark_features import (
    interpolate_sequence,
    estimate_head_pose,
    normalize_eyes,
    quality_flags,
)

# ── 配置路径 ──────────────────────────────────────────────────────
# 用脚本自身位置推导根目录，避免依赖当前工作目录
_ROOT = os.path.dirname(os.path.abspath(__file__))

# 旧 pkl 特征输出目录。注意：新管线已改用 extract_features.py（输出
# results/features/<source>/<method>/ 的 3-CSV 格式），本目录现在只作为
# export_pupil_trajectory.py 的 `--mode pkl/auto` 后端输入保留。
OUTPUT_DIR     = os.path.join(_ROOT, "results", "features", "legacy_pkl")
TRIM_META_PATH = os.path.join(OUTPUT_DIR, "trim_meta.pkl")

SOURCE_MAP = {
    "photos": [os.path.join(_ROOT, "data", "photos")],
    "videos": [os.path.join(_ROOT, "data", "videos")],
    "all":    [os.path.join(_ROOT, "data", "photos"),
               os.path.join(_ROOT, "data", "videos")],
}
# ────────────────────────────────────────────────────────────────────

# ── MediaPipe 检测器：惰性导入 + 惰性构建 ─────────────────────────
# 顶层不导入 mediapipe（约 41 秒），也不建图；首次真正需要时才做，之后缓存复用。
# 这样 `--help` 与不需要 mediapipe 的调用方（如 export 的 --mode pkl）都是秒级。
_mp = None
_face_mesh = None
_face_detection = None


def _get_mp():
    """惰性导入 mediapipe（约 41 秒，只做一次）"""
    global _mp
    if _mp is None:
        import mediapipe as _mp_mod
        _mp = _mp_mod
    return _mp


def get_face_mesh():
    """返回 FaceMesh 实例（惰性导入 + 惰性创建，单例）"""
    global _face_mesh
    if _face_mesh is None:
        mp = _get_mp()
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return _face_mesh


def get_face_detection():
    """返回 Face Detection 实例（惰性导入 + 惰性创建，单例）"""
    global _face_detection
    if _face_detection is None:
        mp = _get_mp()
        _face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )
    return _face_detection


# 兼容旧引用名（外部脚本可能直接 `from positions_detection_improved import face_mesh`）
class _LazyMesh:
    """惰性代理：任何属性访问都转发到 get_face_mesh()"""
    def __getattr__(self, name):
        return getattr(get_face_mesh(), name)


class _LazyDetector:
    """惰性代理：任何属性访问都转发到 get_face_detection()"""
    def __getattr__(self, name):
        return getattr(get_face_detection(), name)


face_mesh = _LazyMesh()
face_detection = _LazyDetector()

# ── 鼻尖关键点索引 ────────────────────────────────────────────────
# FaceMesh 鼻尖 landmark 索引（与 Face Detection 鼻尖关键点取平均）
NOSE_LANDMARK = 1

# MediaPipe Face Detection 6 关键点中鼻尖的索引（右眼/左眼/鼻尖/嘴/右耳/左耳）
FACE_DET_NOSE_IDX = 2

# ── 左眼关键点索引（**病人左眼** = 图像右侧）────────────────────
# 摄像头未镜像：468 在图像左侧 = 病人右眼。判别依据见
# extract_features.py 的 PATIENT_LEFT_LM 注释（LL 片段鼻尖 +101px）。
# 若将来确认视频做过镜像，把这两组索引互换即可。
L_IRIS_IDX      = [473]
L_IRIS_WEIGHT   = 0.5
L_CORNER_IDX    = [263, 362]
L_CORNER_WEIGHT = 0.25
L_LID_IDX       = [386, 374]
L_LID_WEIGHT    = 0.25

# ── 右眼关键点索引（**病人右眼** = 图像左侧）────────────────────
R_IRIS_IDX      = [468]
R_IRIS_WEIGHT   = 0.5
R_CORNER_IDX    = [33, 133]
R_CORNER_WEIGHT = 0.25
R_LID_IDX       = [159, 145]
R_LID_WEIGHT    = 0.25

def weighted_position(landmarks, indices, weight, W, H):
    """计算一组关键点的加权中心（不做归一化，直接返回加权和）"""
    per_point_w = weight / len(indices)
    x_sum, y_sum = 0.0, 0.0
    for idx in indices:
        lm = landmarks[idx]
        x_sum += lm.x * W * per_point_w
        y_sum += lm.y * H * per_point_w
    return x_sum, y_sum


def _trim_indices(positions: list, smooth_win: int = 15, thr_factor: float = 1.8, pad: int = 10) -> tuple:
    """按鼻尖平滑轨迹的速度定位脉冲区间，返回 (start, end)。

    头部脉冲是首尾静止段之间的一段快速移动。先对轨迹做边缘填充的滑动平均
    抑制检测抖动，再取速度中位数作为静止基线；速度超过 baseline*thr_factor
    且与峰值速度帧连通的区间即脉冲，前后各留 pad 帧缓冲。
    """
    arr = np.asarray(positions, dtype=float)
    n = arr.shape[0]
    if n < 2 * smooth_win + 20 or not np.all(np.isfinite(arr)):
        return 0, n

    def _smooth(v):
        padded = np.pad(v, (smooth_win, smooth_win), mode="edge")
        return np.convolve(padded, np.ones(smooth_win) / smooth_win, mode="valid")

    xs = _smooth(arr[:, 0])
    ys = _smooth(arr[:, 1])
    speed = np.linalg.norm(np.diff(np.stack([xs, ys], axis=1), axis=0), axis=1)
    speed = np.append(speed, 0.0)

    baseline = float(np.median(speed))
    peak = int(np.argmax(speed))
    if baseline <= 0 or speed[peak] <= baseline * thr_factor:
        return 0, n

    active = speed > baseline * thr_factor
    start = peak
    while start - 1 >= 0 and active[start - 1]:
        start -= 1
    end = peak
    while end + 1 < n and active[end + 1]:
        end += 1

    start = max(0, start - pad)
    end = min(n, end + pad)
    if end <= start:
        return 0, n
    return start, end


def process_from_sources(sources: list, output_dir: str, trim: bool = True,
                         trim_thr: float = 1.5, trim_pad: int = 20):
    """从给定的 FrameSource 列表中提取鼻尖 + 左右眼位置，逐片段写入避免内存堆积"""
    os.makedirs(output_dir, exist_ok=True)

    pkl_paths = {
        "nose":  os.path.join(output_dir, "nose_positions.pkl"),
        "leye":  os.path.join(output_dir, "leye_positions.pkl"),
        "reye":  os.path.join(output_dir, "reye_positions.pkl"),
        "pose":  os.path.join(output_dir, "head_pose.pkl"),
        "norm":  os.path.join(output_dir, "eye_norm.pkl"),
        "qual":  os.path.join(output_dir, "quality.pkl"),
        "rates": os.path.join(output_dir, "rates.pkl"),
    }
    # 初始化空 pkl
    for path in pkl_paths.values():
        with open(path, 'wb') as f:
            pickle.dump({}, f)

    trim_meta = {}
    print(f"  开始处理 {len(sources)} 个片段，共约 {sum(s.frame_count for s in sources)} 帧...")
    sys.stdout.flush()

    for si, source in enumerate(sources, 1):
        total = source.frame_count
        print(f"  [{si}/{len(sources)}] {source.clip_name} ({total} 帧)")

        nose_seq  = []
        left_seq  = []
        right_seq = []
        pose_seq  = []
        norm_seq  = []
        qual_seq  = []

        for _frame_idx, image in source.iter_frames():
            # 每 5 帧刷新一次同行进度
            if _frame_idx % 5 == 0:
                pct = (_frame_idx + 1) / total * 100
                print(f"\r    进度: {_frame_idx + 1}/{total} ({pct:.0f}%)", end="", flush=True)
            if image is None:
                nose_seq.append(None)
                left_seq.append(None)
                right_seq.append(None)
                pose_seq.append(None)
                norm_seq.append(None)
                qual_seq.append(quality_flags(None, None, 0, 0))
                continue

            H, W = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # 鼻尖：Face Detection 鼻尖关键点 + FaceMesh landmark 1 取平均
            fd_nose = None
            det = face_detection.process(rgb)
            if det.detections:
                kps = det.detections[0].location_data.relative_keypoints
                if len(kps) > FACE_DET_NOSE_IDX:
                    fd_nose = (kps[FACE_DET_NOSE_IDX].x * W, kps[FACE_DET_NOSE_IDX].y * H)

            result = face_mesh.process(rgb)
            landmarks = result.multi_face_landmarks[0].landmark if result.multi_face_landmarks else None
            fm_nose = (landmarks[NOSE_LANDMARK].x * W, landmarks[NOSE_LANDMARK].y * H) if landmarks else None

            if fd_nose is not None and fm_nose is not None:
                nose_seq.append([(fd_nose[0] + fm_nose[0]) / 2, (fd_nose[1] + fm_nose[1]) / 2])
            elif fd_nose is not None:
                nose_seq.append([fd_nose[0], fd_nose[1]])
            elif fm_nose is not None:
                nose_seq.append([fm_nose[0], fm_nose[1]])
            else:
                nose_seq.append(None)

            # 双眼（依赖 FaceMesh）
            if landmarks is not None:
                # 左眼
                iris_l = weighted_position(landmarks, L_IRIS_IDX, L_IRIS_WEIGHT, W, H)
                corner_l = weighted_position(landmarks, L_CORNER_IDX, L_CORNER_WEIGHT, W, H)
                lid_l = weighted_position(landmarks, L_LID_IDX, L_LID_WEIGHT, W, H)
                l_pupil = [iris_l[0] + corner_l[0] + lid_l[0],
                           iris_l[1] + corner_l[1] + lid_l[1]]
                left_seq.append(l_pupil)

                # 右眼
                iris_r = weighted_position(landmarks, R_IRIS_IDX, R_IRIS_WEIGHT, W, H)
                corner_r = weighted_position(landmarks, R_CORNER_IDX, R_CORNER_WEIGHT, W, H)
                lid_r = weighted_position(landmarks, R_LID_IDX, R_LID_WEIGHT, W, H)
                r_pupil = [iris_r[0] + corner_r[0] + lid_r[0],
                           iris_r[1] + corner_r[1] + lid_r[1]]
                right_seq.append(r_pupil)

                pose_seq.append(estimate_head_pose(landmarks, W, H))
                norm_seq.append(normalize_eyes(l_pupil, r_pupil, landmarks, W, H))
                qual_seq.append(quality_flags(landmarks, gray, W, H))
            else:
                left_seq.append(None)
                right_seq.append(None)
                pose_seq.append(None)
                norm_seq.append(None)
                qual_seq.append(quality_flags(None, gray, W, H))

        # 插值仅用于确定裁剪边界（不写入 pkl，避免污染定量数据）
        nose_interp = interpolate_sequence(nose_seq)

        start, end = 0, len(nose_interp)
        if trim:
            start, end = _trim_indices(nose_interp, thr_factor=trim_thr, pad=trim_pad)
            if end - start < len(nose_interp):
                print(f"\r    裁剪: 保留第 {start + 1}~{end} 帧（{end - start}/{len(nose_interp)} 帧）")
                sys.stdout.flush()
        trim_meta[source.clip_name] = {"start": start, "end": end}

        # 裁剪作用于原始序列（保留 None，缺失帧交给可视化端插值）
        trimmed = {
            "nose": nose_seq[start:end],
            "leye": left_seq[start:end],
            "reye": right_seq[start:end],
            "pose": pose_seq[start:end],
            "norm": norm_seq[start:end],
            "qual": qual_seq[start:end],
        }

        # rates：仅视频、且帧率有效时，按真实时间间隔计算变化率
        rates = None
        if source.is_video and source.fps is not None:
            nose_arr = np.asarray(interpolate_sequence(trimmed["nose"]), dtype=float)
            pose_arr = np.asarray(interpolate_sequence(trimmed["pose"]), dtype=float)
            norm_arr = np.asarray(interpolate_sequence(trimmed["norm"]), dtype=float)
            if nose_arr.shape[0] >= 2 and norm_arr.shape[0] >= 2:
                dt = 1.0 / source.fps
                def _gradient(a):
                    return np.gradient(a, axis=0) / dt
                rates = {
                    "fps": float(source.fps),
                    "nose_vel": _gradient(nose_arr),            # px/s（头部运动主特征）
                    "head_ang_vel": _gradient(pose_arr),       # 度/s（姿态辅助）
                    "eye_vel_l": _gradient(norm_arr[:, 0:2]),  # 归一化单位/s
                    "eye_vel_r": _gradient(norm_arr[:, 2:4]),
                }
            else:
                print(f"\r    [警告] 有效帧不足，跳过 {source.clip_name} 的变化率计算")
                sys.stdout.flush()

        # 逐片段增量写入 pkl，避免所有片段数据堆积在内存
        for key in ("nose", "leye", "reye", "pose", "norm", "qual"):
            path = pkl_paths[key]
            with open(path, 'rb') as f:
                data = pickle.load(f)
            data[source.clip_name] = trimmed[key]
            with open(path, 'wb') as f:
                pickle.dump(data, f)

        if rates is not None:
            path = pkl_paths["rates"]
            with open(path, 'rb') as f:
                data = pickle.load(f)
            data[source.clip_name] = rates
            with open(path, 'wb') as f:
                pickle.dump(data, f)

        source.close()
        print(f"\r    进度: {total}/{total} (100%) - 完成")
        sys.stdout.flush()

    with open(os.path.join(output_dir, "trim_meta.pkl"), 'wb') as f:
        pickle.dump(trim_meta, f)

    for path in pkl_paths.values():
        print(f"  [OK] 已保存: {path}")
    print(f"  [OK] 已保存: {os.path.join(output_dir, 'trim_meta.pkl')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多关键点融合位置提取（鼻尖 + 左右瞳孔）")
    parser.add_argument("--source", "-s", choices=["photos", "videos", "all"],
                        default="videos", help="数据来源: photos / videos / all (默认: videos)")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="指定单个片段名称（不含扩展名）")
    parser.add_argument("--sample", "-n", type=int, default=0,
                        help="随机抽取 N 个片段处理 (0 = 全部)")
    parser.add_argument("--no-trim", dest="trim", action="store_false",
                        help="禁用首尾静止帧裁剪（默认启用）")
    parser.set_defaults(trim=True)
    parser.add_argument("--trim-thr", type=float, default=1.5,
                        help="脉冲速度阈值 = 静止基线速度 x 该倍数，越低保留越多 (默认: 1.5)")
    parser.add_argument("--trim-pad", type=int, default=20,
                        help="脉冲区间前后保留的缓冲帧数 (默认: 20)")
    args = parser.parse_args()

    data_dirs = SOURCE_MAP[args.source]
    print(" 多关键点融合位置提取（鼻尖 + 左右瞳孔）")
    print(f"  来源: {args.source}")
    print(f"  输入: {data_dirs}")

    sources = list(iter_frame_sources(*data_dirs))
    if not sources:
        print("  未找到有效数据源，退出。")
        sys.exit(1)

    if args.file:
        target = os.path.splitext(os.path.basename(args.file))[0]
        sources = [s for s in sources if s.clip_name == target]
        if not sources:
            print(f"  未找到片段: {args.file}")
            sys.exit(1)
        print(f"  指定: {args.file}")
    elif args.sample > 0:
        n = min(args.sample, len(sources))
        sources = random.sample(sources, n)
        print(f"  随机抽取: {n}/{len(list(iter_frame_sources(*data_dirs)))} 个")

    print(f"  输出: {OUTPUT_DIR}\n")
    sys.stdout.flush()
    try:
        process_from_sources(sources, OUTPUT_DIR, trim=args.trim,
                             trim_thr=args.trim_thr, trim_pad=args.trim_pad)
        print("\n[OK] 完成！")
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    print("  nose_positions.pkl  —— 鼻尖多点融合坐标")
    print("  leye_positions.pkl  —— 左眼多点融合坐标")
    print("  reye_positions.pkl  —— 右眼多点融合坐标")
