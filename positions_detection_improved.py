"""
位置提取 —— 多关键点加权融合（鼻尖 + 左右瞳孔）
─────────────────────────────────────────────────────────────────
对原始单点方案的改进：
  鼻尖：鼻部 + 眉部 + 下颌三组关键点加权融合
  左右眼：虹膜中心 + 眼角 + 眼睑三组关键点加权融合
每帧仅调用一次 MediaPipe，线性插值修复缺失帧。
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

import mediapipe as mp
from frame_source import iter_frame_sources

# ── 配置路径 ──────────────────────────────────────────────────────
OUTPUT_DIR  = "data/save/features"

SOURCE_MAP = {
    "photos": ["data/photos"],
    "videos": ["data/vedios"],
    "all":    ["data/photos", "data/vedios"],
}
# ────────────────────────────────────────────────────────────────────

# ── MediaPipe FaceMesh ────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ── 鼻尖关键点索引 ────────────────────────────────────────────────
NOSE_IDX    = [1, 4, 19]
NOSE_WEIGHT = 0.5

BROW_IDX    = [70, 107, 336, 296]
BROW_WEIGHT = 0.25

CHIN_IDX    = [152, 377, 148, 176]
CHIN_WEIGHT = 0.25

# ── 左眼关键点索引 ────────────────────────────────────────────────
L_IRIS_IDX      = [468]
L_IRIS_WEIGHT   = 0.5
L_CORNER_IDX    = [33, 133]
L_CORNER_WEIGHT = 0.25
L_LID_IDX       = [159, 145]
L_LID_WEIGHT    = 0.25

# ── 右眼关键点索引 ────────────────────────────────────────────────
R_IRIS_IDX      = [473]
R_IRIS_WEIGHT   = 0.5
R_CORNER_IDX    = [263, 362]
R_CORNER_WEIGHT = 0.25
R_LID_IDX       = [386, 374]
R_LID_WEIGHT    = 0.25

# ── 所有关键点索引的并集（一次 face_mesh.process 全部取到）──
ALL_IDX = list(set(
    NOSE_IDX + BROW_IDX + CHIN_IDX
    + L_IRIS_IDX + L_CORNER_IDX + L_LID_IDX
    + R_IRIS_IDX + R_CORNER_IDX + R_LID_IDX
))


def weighted_position(landmarks, indices, weight, W, H):
    """计算一组关键点的加权中心（不做归一化，直接返回加权和）"""
    per_point_w = weight / len(indices)
    x_sum, y_sum = 0.0, 0.0
    for idx in indices:
        lm = landmarks[idx]
        x_sum += lm.x * W * per_point_w
        y_sum += lm.y * H * per_point_w
    return x_sum, y_sum


def interpolate_sequence(seq: list) -> list:
    """线性插值修复 None 值"""
    arr = np.array(
        [x if x is not None else [np.nan, np.nan] for x in seq],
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


def process_from_sources(sources: list, output_dir: str):
    """从给定的 FrameSource 列表中提取鼻尖 + 左右眼位置，逐片段写入避免内存堆积"""
    os.makedirs(output_dir, exist_ok=True)

    pkl_paths = {
        "nose":  os.path.join(output_dir, "nose_positions.pkl"),
        "leye":  os.path.join(output_dir, "leye_positions.pkl"),
        "reye":  os.path.join(output_dir, "reye_positions.pkl"),
    }
    # 初始化空 pkl
    for path in pkl_paths.values():
        with open(path, 'wb') as f:
            pickle.dump({}, f)

    print(f"  开始处理 {len(sources)} 个片段，共约 {sum(s.frame_count for s in sources)} 帧...")
    sys.stdout.flush()

    for si, source in enumerate(sources, 1):
        total = source.frame_count
        print(f"  [{si}/{len(sources)}] {source.clip_name} ({total} 帧)")

        nose_seq  = []
        left_seq  = []
        right_seq = []

        for _frame_idx, image in source.iter_frames():
            # 每 5 帧刷新一次同行进度
            if _frame_idx % 5 == 0:
                pct = (_frame_idx + 1) / total * 100
                print(f"\r    进度: {_frame_idx + 1}/{total} ({pct:.0f}%)", end="", flush=True)
            if image is None:
                nose_seq.append(None)
                left_seq.append(None)
                right_seq.append(None)
                continue

            H, W = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                nose_seq.append(None)
                left_seq.append(None)
                right_seq.append(None)
                continue

            landmarks = result.multi_face_landmarks[0].landmark

            # 鼻尖
            nose = weighted_position(landmarks, NOSE_IDX, NOSE_WEIGHT, W, H)
            brow = weighted_position(landmarks, BROW_IDX, BROW_WEIGHT, W, H)
            chin = weighted_position(landmarks, CHIN_IDX, CHIN_WEIGHT, W, H)
            nose_seq.append([
                nose[0] + brow[0] + chin[0],
                nose[1] + brow[1] + chin[1],
            ])

            # 左眼
            iris_l = weighted_position(landmarks, L_IRIS_IDX, L_IRIS_WEIGHT, W, H)
            corner_l = weighted_position(landmarks, L_CORNER_IDX, L_CORNER_WEIGHT, W, H)
            lid_l = weighted_position(landmarks, L_LID_IDX, L_LID_WEIGHT, W, H)
            left_seq.append([
                iris_l[0] + corner_l[0] + lid_l[0],
                iris_l[1] + corner_l[1] + lid_l[1],
            ])

            # 右眼
            iris_r = weighted_position(landmarks, R_IRIS_IDX, R_IRIS_WEIGHT, W, H)
            corner_r = weighted_position(landmarks, R_CORNER_IDX, R_CORNER_WEIGHT, W, H)
            lid_r = weighted_position(landmarks, R_LID_IDX, R_LID_WEIGHT, W, H)
            right_seq.append([
                iris_r[0] + corner_r[0] + lid_r[0],
                iris_r[1] + corner_r[1] + lid_r[1],
            ])

        # 逐片段增量写入 pkl，避免所有片段数据堆积在内存
        for key, seq, pkl_key in [
            ("nose", nose_seq, "nose"),
            ("left", left_seq, "leye"),
            ("right", right_seq, "reye"),
        ]:
            path = pkl_paths[pkl_key]
            with open(path, 'rb') as f:
                data = pickle.load(f)
            data[source.clip_name] = interpolate_sequence(seq)
            with open(path, 'wb') as f:
                pickle.dump(data, f)

        source.close()
        print(f"\r    进度: {total}/{total} (100%) - 完成")
        sys.stdout.flush()

    for path in pkl_paths.values():
        print(f"  [OK] 已保存: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多关键点融合位置提取（鼻尖 + 左右瞳孔）")
    parser.add_argument("--source", "-s", choices=["photos", "videos", "all"],
                        default="videos", help="数据来源: photos / videos / all (默认: videos)")
    parser.add_argument("--file", "-f", type=str, default=None,
                        help="指定单个片段名称（不含扩展名）")
    parser.add_argument("--sample", "-n", type=int, default=0,
                        help="随机抽取 N 个片段处理 (0 = 全部)")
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
        process_from_sources(sources, OUTPUT_DIR)
        print("\n[OK] 完成！")
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    print("  nose_positions.pkl  —— 鼻尖多点融合坐标")
    print("  leye_positions.pkl  —— 左眼多点融合坐标")
    print("  reye_positions.pkl  —— 右眼多点融合坐标")
