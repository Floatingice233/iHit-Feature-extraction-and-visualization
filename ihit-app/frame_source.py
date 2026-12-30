"""
Frame source abstraction: supports both image folders and video files
(.avi / .mkv / .mp4 / .mov / .m4v —— 只要 OpenCV 的 FFmpeg 后端能解就行).
Provides uniform frame-by-frame access for the detection and visualization pipelines.
"""

import os
import re
import numpy as np
import cv2

VIDEO_EXTENSIONS = {'.mkv', '.avi', '.mp4', '.mov', '.m4v'}
# 注：.mp4 只是容器，H.264/H.265 都走 OpenCV 的 FFmpeg 后端，
# 与 .avi(MJPG) 在读帧路径上完全一致，无需转码。

# "(1)" / "(2)" 这类重复副本：与基准文件逐字节相同，处理它们纯属浪费
_DUPLICATE_SUFFIX_RE = re.compile(r"\(\d+\)$")


class FrameSource:
    def __init__(self, source_path):
        self.source_path = source_path
        _, ext = os.path.splitext(source_path)
        self.is_video = os.path.isfile(source_path) and ext.lower() in VIDEO_EXTENSIONS
        self._cap = None
        self._cache = []
        self._valid = True
        self._frame_count = 0
        self._width = 0
        self._height = 0
        self.fps = None

        if self.is_video:
            self._init_video()
        else:
            self._init_folder()

    def _init_video(self):
        self._cap = cv2.VideoCapture(self.source_path)
        if not self._cap.isOpened():
            self._valid = False
            return
        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 and np.isfinite(fps) else None
        self.clip_name = os.path.splitext(os.path.basename(self.source_path))[0]

    def _init_folder(self):
        files = [f for f in os.listdir(self.source_path) if f.endswith('.jpg')]
        self._frame_count = len(files)
        self.clip_name = os.path.basename(self.source_path.rstrip('/\\'))
        if self._frame_count == 0:
            self._valid = False
            return
        first = cv2.imread(os.path.join(self.source_path, "0.jpg"))
        if first is not None:
            self._height, self._width = first.shape[:2]
        else:
            self._valid = False

    @property
    def is_valid(self):
        return self._valid

    @property
    def frame_count(self):
        return self._frame_count

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def iter_frames(self):
        """Sequential iteration: yields (index, frame). Use for extraction pipeline.
        Does NOT cache frames — memory-efficient for batch processing."""
        if self.is_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
            while True:
                ret, frame = self._cap.read()
                if not ret:
                    break
                yield idx, frame
                idx += 1
        else:
            for i in range(self._frame_count):
                path = os.path.join(self.source_path, f"{i}.jpg")
                frame = cv2.imread(path)
                yield i, frame

    def get_frame(self, i):
        """Random access: returns the i-th frame (or None). Use for visualization.

        Note: _cache is a sparse list padded with None for indices never fetched.
        Only trust a cache hit when the slot is actually filled, otherwise a prior
        pass with a different stride would make later lookups silently return None.
        """
        if 0 <= i < len(self._cache) and self._cache[i] is not None:
            return self._cache[i]
        if i < 0 or i >= self._frame_count:
            return None
        if self.is_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = self._cap.read()
            if ret:
                while len(self._cache) <= i:
                    self._cache.append(None)
                self._cache[i] = frame
            return frame if ret else None
        else:
            path = os.path.join(self.source_path, f"{i}.jpg")
            frame = cv2.imread(path)
            while len(self._cache) <= i:
                self._cache.append(None)
            self._cache[i] = frame
            return frame

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __del__(self):
        self.close()


def iter_frame_sources(*data_dirs, recursive=True, skip_duplicates=True):
    """Enumerate all valid frame sources (folders + videos) across multiple directories.

    recursive=True       下钻子目录，支持 data/videos/{病人号}/{方向}/{片段}.avi 三层布局
                         （旧版只扫顶层，会静默找到 0 个视频）。
    skip_duplicates=True 跳过 "(1)"/"(2)" 重复副本（与基准文件逐字节相同，且 pkl 键会撞名）。
    recursive=False      保持旧的顶层扫描语义。
    """
    for data_dir in data_dirs:
        if not os.path.isdir(data_dir):
            continue

        if not recursive:
            for entry in sorted(os.listdir(data_dir)):
                full_path = os.path.join(data_dir, entry)
                stem, ext = os.path.splitext(entry)
                if os.path.isdir(full_path):
                    source = FrameSource(full_path)
                elif ext.lower() in VIDEO_EXTENSIONS:
                    if skip_duplicates and _DUPLICATE_SUFFIX_RE.search(stem):
                        continue
                    source = FrameSource(full_path)
                else:
                    continue
                if source.is_valid:
                    yield source
                else:
                    print(f"  [警告] 跳过无效数据源: {entry}")
                    source.close()
            continue

        for dirpath, dirnames, filenames in os.walk(data_dir):
            dirnames.sort()
            filenames = sorted(filenames)

            # 目录型数据源：目录里直接放 0.jpg, 1.jpg, ...（如 data/photos/Z_xxx/）
            if any(f.lower().endswith('.jpg') for f in filenames):
                source = FrameSource(dirpath)
                if source.is_valid:
                    yield source
                else:
                    source.close()

            # 视频型数据源
            for f in filenames:
                stem, ext = os.path.splitext(f)
                if ext.lower() not in VIDEO_EXTENSIONS:
                    continue
                if skip_duplicates and _DUPLICATE_SUFFIX_RE.search(stem):
                    continue
                source = FrameSource(os.path.join(dirpath, f))
                if source.is_valid:
                    yield source
                else:
                    print(f"  [警告] 跳过无效数据源: {f}")
                    source.close()

            if not recursive:
                break


_SOURCE_INDEX_CACHE = {}


def _build_source_index(data_dir):
    """递归索引 clip_name -> 路径，支持 data/videos/{病人号}/{方向}/{片段}.avi 这类嵌套布局。

    同名候选优先取不带 "(1)" 的基准文件（重复副本按名称排在后面）。
    """
    candidates = {}
    for dirpath, dirnames, filenames in os.walk(data_dir):
        dirnames.sort()
        for d in dirnames:
            candidates.setdefault(d, []).append(os.path.join(dirpath, d))
        for f in sorted(filenames):
            stem, ext = os.path.splitext(f)
            if ext.lower() in VIDEO_EXTENSIONS:
                candidates.setdefault(stem, []).append(os.path.join(dirpath, f))

    def _rank(path):
        stem = os.path.splitext(os.path.basename(path))[0]
        return (1 if "(" in stem else 0, len(path), path)

    return {k: sorted(v, key=_rank)[0] for k, v in candidates.items()}


def get_frame_source(*data_dirs, clip_name=None):
    """Get a FrameSource for a specific clip_name across multiple directories.
    Tries folder first, then .mkv in each directory; falls back to a recursive
    index so nested layouts (data/videos/{patient}/{direction}/{clip}.avi) work.

    Can be called as:
        get_frame_source(dir1, dir2, clip_name="xxx")
    """
    if clip_name is None:
        return None
    for data_dir in data_dirs:
        if not os.path.isdir(data_dir):
            continue
        folder_path = os.path.join(data_dir, clip_name)
        if os.path.isdir(folder_path):
            source = FrameSource(folder_path)
            if source.is_valid:
                return source
        for ext in VIDEO_EXTENSIONS:
            video_path = os.path.join(data_dir, f"{clip_name}{ext}")
            if os.path.isfile(video_path):
                source = FrameSource(video_path)
                if source.is_valid:
                    return source

        if data_dir not in _SOURCE_INDEX_CACHE:
            _SOURCE_INDEX_CACHE[data_dir] = _build_source_index(data_dir)
        hit = _SOURCE_INDEX_CACHE[data_dir].get(clip_name)
        if hit:
            source = FrameSource(hit)
            if source.is_valid:
                return source
    return None
