"""
Frame source abstraction: supports both image folders and video files (.mkv, .avi).
Provides uniform frame-by-frame access for the detection and visualization pipelines.
"""

import os
import cv2

VIDEO_EXTENSIONS = {'.mkv', '.avi'}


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
        """Sequential iteration: yields (index, frame). Use for extraction pipeline."""
        if self.is_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
            while True:
                ret, frame = self._cap.read()
                if not ret:
                    break
                self._cache.append(frame)
                yield idx, frame
                idx += 1
        else:
            for i in range(self._frame_count):
                path = os.path.join(self.source_path, f"{i}.jpg")
                frame = cv2.imread(path)
                self._cache.append(frame)
                yield i, frame

    def get_frame(self, i):
        """Random access: returns the i-th frame (or None). Use for visualization."""
        if 0 <= i < len(self._cache):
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


def iter_frame_sources(*data_dirs):
    """Enumerate all valid frame sources (folders + .mkv files) across multiple directories."""
    for data_dir in data_dirs:
        if not os.path.isdir(data_dir):
            continue
        for entry in sorted(os.listdir(data_dir)):
            full_path = os.path.join(data_dir, entry)
            if os.path.isdir(full_path):
                source = FrameSource(full_path)
            elif os.path.splitext(entry)[1].lower() in VIDEO_EXTENSIONS:
                source = FrameSource(full_path)
            else:
                continue
            if source.is_valid:
                yield source
            else:
                print(f"  [警告] 跳过无效数据源: {entry}")
                source.close()


def get_frame_source(*data_dirs, clip_name=None):
    """Get a FrameSource for a specific clip_name across multiple directories.
    Tries folder first, then .mkv in each directory.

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
    return None
