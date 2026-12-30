# -*- coding: utf-8 -*-
"""iHIT 交互三视图 · 本地 Web 应用服务。

只依赖 Python 标准库做 HTTP 服务（ThreadingHTTPServer），处理计算复用
ihit_engine / 根目录核心管线。默认监听 127.0.0.1:8765。

接口：
  GET  /                       前端页面
  GET  /static/<file>          前端静态资源（web/）
  GET  /api/engine             引擎预热状态
  POST /api/analyze?name=&canal=&method= 上传视频片段（body=二进制），返回 {job_id}
                             method: locotrack（默认，GPU）/ mediapipe（CPU）
  GET  /api/job/<id>           任务状态 / 进度
  GET  /api/job/<id>/result    三视图信号 JSON（完成后）
  GET  /api/job/<id>/frame/<i> 第 i 帧预览 JPEG
  GET  /api/job/<id>/blobtrack/<l|r> ④ 双眼稳定视图「暗瞳等效圆」整段轨道（Otsu+前后帧 Viterbi，缓存 eyes/pupil_blob_<side>.json）
  GET  /api/job/<id>/arctrack/<l|r>  ④ 双眼稳定视图「实验：部分弧几何拟合瞳孔圆」轨道（缓存 eyes/pupil_arc_<side>.json）

用法：
  python app.py [--port 8765] [--no-browser]
"""
import argparse
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
# 桌面版把可写数据放在系统用户目录；未设置 IHIT_DATA_DIR 时保持原行为（应用目录/cache）。
DATA_DIR = os.path.abspath(os.environ.get("IHIT_DATA_DIR") or APP_DIR)
CACHE_DIR = os.path.join(DATA_DIR, "cache")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import ihit_engine as ENGINE                                  # noqa: E402

CANAL_CODES = ("LL", "RL", "LA", "RA", "LP", "RP")
# 追踪前预处理（2026-12-28）：none=原帧；clahe=灰度增强；sharp=锐化；clahe_sharp=先增强再锐化
_PREPROC_OK = ("none", "clahe", "sharp", "clahe_sharp")
VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov")
MAX_UPLOAD_BYTES = 2 * 1024 ** 3
def _default_clips_dir():
    """默认片段库：优先环境变量 → ihit-app/data/videos → 主项目 data/videos → ihit-app/clips。"""
    for c in (
        os.environ.get("IHIT_CLIPS_DIR"),
        os.path.join(APP_DIR, "data", "videos"),
        os.path.join(os.path.dirname(APP_DIR), "2026.5.21 ihit", "data", "videos"),
        os.path.join(APP_DIR, "clips"),
    ):
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return os.path.join(APP_DIR, "clips")


CLIPS_DIR = _default_clips_dir()                # 默认片段库（data/videos 结构：病号/方向/文件）
LIB_MAX_CLIPS = 2000
MARKS_FILE = os.path.join(CACHE_DIR, "library_marks.json")  # 片段标记（★）持久化

_jobs = {}
_jobs_lock = threading.Lock()
_task_q = queue.Queue()
_state = {"engine_ready": False, "engine_warming": True,
          "methods": {"locotrack": False, "mediapipe": True},
          "locotrack_device": None}


# ═══════════════════════════════════════════════════════════════════
# 任务管理
# ═══════════════════════════════════════════════════════════════════
def _detect_canal(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    up = stem.upper()
    for code in CANAL_CODES:
        if up.startswith(code + "_") or up.startswith(code):
            if up == code or up.startswith(code + "_") or up.startswith(code + "-") \
                    or up.startswith(code + ".") or up.startswith(code + " "):
                return code
    for code in CANAL_CODES:
        if f"_{code}_" in up:
            return code
    return None


def _clean_name(name):
    name = os.path.basename(str(name or "clip"))
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name or "clip.mp4"


def _clips_dir(raw):
    """片段库目录：空 → 默认 CLIPS_DIR；支持 ~ 与去引号。"""
    raw = (raw or "").strip().strip('"').strip("'")
    if not raw:
        return CLIPS_DIR
    return os.path.abspath(os.path.expanduser(raw))


def _list_clips(dirpath):
    """递归列出片段库内所有视频（相对路径、大小、mtime、按文件名识别的半规管）。"""
    items = []
    if not os.path.isdir(dirpath):
        return items
    for root, dirs, files in os.walk(dirpath):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in VIDEO_EXTS:
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, dirpath).replace(os.sep, "/")
            try:
                stt = os.stat(full)
            except OSError:
                continue
            m = re.search(r"_p(\d+)_", fn)
            if m:
                pid = int(m.group(1))
            else:
                _first = rel.split("/")[0]
                pid = int(_first) if _first.isdigit() else None
            items.append({
                "name": fn, "rel": rel, "path": os.path.abspath(full),
                "size": int(stt.st_size), "mtime": int(stt.st_mtime),
                "canal": _detect_canal(fn), "patient": pid,
            })
            if len(items) >= LIB_MAX_CLIPS:
                return sorted(items, key=lambda x: x["rel"].lower())
    items.sort(key=lambda x: x["rel"].lower())
    return items


def _norm_mark(v):
    """标记值归一：老格式 true/false（★）→ {"star": 0/1, "bad": 0/1}（2026-12-28 加「异常」bad）。"""
    if isinstance(v, dict):
        return {"star": int(bool(v.get("star"))), "bad": int(bool(v.get("bad")))}
    return {"star": int(bool(v)), "bad": 0}


def _load_marks():
    """片段标记表：{绝对路径: {"star":0/1, "bad":0/1}}（★ 已标记 / ⚠ 异常；网页片段库用）。"""
    try:
        with open(MARKS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        out = {}
        for k, v in (d or {}).items():
            m = _norm_mark(v)
            if m["star"] or m["bad"]:
                out[k] = m
        return out
    except Exception:                                        # noqa: BLE001
        return {}


def _save_marks(d):
    try:
        tmp = MARKS_FILE + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        os.replace(tmp, MARKS_FILE)
    except Exception:                                        # noqa: BLE001
        pass


def _save_job(job):
    try:
        p = os.path.join(job["dir"], "job.json")
        tmp = p + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    except Exception:                                        # noqa: BLE001
        pass


def _new_job(display_name, canal_req, canon_name, method=ENGINE.DEFAULT_METHOD,
             preproc="none"):
    import uuid
    jid = uuid.uuid4().hex[:10]
    jdir = os.path.join(CACHE_DIR, jid)
    os.makedirs(os.path.join(jdir, "input"), exist_ok=True)
    stem = os.path.splitext(display_name)[0]
    auto = _detect_canal(display_name)
    canal = canal_req or auto
    if canal_req and auto != canal_req:
        canon_name = f"{canal_req}_{stem}"
    else:
        canon_name = stem if auto else f"{canal}_{stem}"
    job = {
        "id": jid, "status": "queued", "stage": "排队中", "frac": 0.0,
        "detail": "", "error": None,
        "display_name": display_name, "clip": canon_name,
        "canal": canal, "method": method, "preproc": preproc,
        "created": time.time(),
        "dir": jdir, "input": os.path.join(jdir, "input", display_name),
        "n_frames": None, "fps": None, "width": None, "height": None,
    }
    with _jobs_lock:
        _jobs[jid] = job
    _save_job(job)
    return job


def _public(job):
    return {k: job.get(k) for k in (
        "id", "status", "stage", "frac", "detail", "error", "display_name",
        "clip", "canal", "method", "preproc", "n_frames", "fps", "width",
        "height", "created", "source_path")}


def _worker_loop():
    while True:
        jid = _task_q.get()
        with _jobs_lock:
            job = _jobs.get(jid)
        if job is None:
            continue
        job["status"] = "running"
        job["stage"] = "开始处理"
        _save_job(job)
        last_save = [0.0]

        def cb(stage, frac, detail=""):
            job["stage"] = stage
            job["frac"] = round(min(1.0, max(0.0, float(frac))), 4)
            job["detail"] = detail
            now = time.time()
            if now - last_save[0] > 0.8:
                last_save[0] = now
                _save_job(job)

        try:
            res = ENGINE.process_clip(
                job["input"], job["clip"], job["display_name"],
                job["dir"], progress_cb=cb,
                method=job.get("method") or ENGINE.DEFAULT_METHOD,
                preproc=job.get("preproc") or "none")
            job["status"] = "done"
            job["stage"] = "完成"
            job["frac"] = 1.0
            job["detail"] = f"{res['n_frames']} 帧"
            job["n_frames"] = res["n_frames"]
            job["fps"] = res["fps"]
            job["width"] = res["width"]
            job["height"] = res["height"]
            job["summary"] = res.get("summary")
        except Exception as exc:                             # noqa: BLE001
            job["status"] = "error"
            job["stage"] = "处理失败"
            job["error"] = str(exc) or exc.__class__.__name__
        finally:
            os.chdir(APP_DIR)
            _save_job(job)


def _warm_loop():
    try:
        ENGINE.warmup()
        _state["methods"]["locotrack"] = bool(ENGINE.locotrack_available())
        try:
            import extract_features as EF
            _state["locotrack_device"] = EF.locotrack_device_name()
        except Exception:                                    # noqa: BLE001
            _state["locotrack_device"] = None
        _state["engine_ready"] = True
    except Exception as exc:                                 # noqa: BLE001
        _state["error"] = str(exc) or exc.__class__.__name__
        print(f"[warn] 引擎预热失败：{exc}", flush=True)
    finally:
        _state["engine_warming"] = False


def _restore_jobs():
    """服务重启后恢复缓存里已完成/未完成的任务记录。"""
    if not os.path.isdir(CACHE_DIR):
        return
    for name in sorted(os.listdir(CACHE_DIR)):
        jd = os.path.join(CACHE_DIR, name)
        jp = os.path.join(jd, "job.json")
        if not os.path.isfile(jp):
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                job = json.load(f)
            job["dir"] = jd
            _inp = os.path.join(jd, "input", job.get("display_name", ""))
            if os.path.isfile(_inp) or not job.get("input"):
                job["input"] = _inp
            if not job.get("method"):
                job["method"] = "mediapipe"          # 旧版任务（加入 locotrack 之前）都是 mediapipe
            if job.get("status") in ("queued", "running"):
                job["status"] = "error"
                job["error"] = "服务重启，任务中断，请重新投入片段"
            if job.get("status") == "done" and not os.path.isfile(
                    os.path.join(jd, "signals.json")):
                job["status"] = "error"
                job["error"] = "结果文件缺失"
            _jobs[job["id"]] = job
        except Exception:                                    # noqa: BLE001
            continue


# ═══════════════════════════════════════════════════════════════════
# HTTP
# ═══════════════════════════════════════════════════════════════════
MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
        ".jpg": "image/jpeg", ".json": "application/json; charset=utf-8",
        ".ico": "image/x-icon", ".woff2": "font/woff2"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):                      # 安静一点
        if os.environ.get("IHIT_APP_VERBOSE"):
            super().log_message(fmt, *args)

    # ── 工具 ──
    def _send(self, code, body=b"", ctype="application/octet-stream", headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False),
                   "application/json; charset=utf-8")

    def _file(self, path, cache=False):
        if not os.path.isfile(path):
            self._json(404, {"error": "not found"})
            return
        ctype = MIME.get(os.path.splitext(path)[1].lower(),
                         "application/octet-stream")
        try:
            with open(path, "rb") as f:
                data = f.read()
        except Exception as exc:                             # noqa: BLE001
            self._json(500, {"error": str(exc)})
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control",
                         "public, max-age=86400, immutable" if cache else "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _job(self, jid):
        with _jobs_lock:
            return _jobs.get(jid)

    # ── 路由 ──
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(u.path)
        if path in ("/", "/index.html"):
            return self._file(os.path.join(WEB_DIR, "index.html"))
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            full = os.path.abspath(os.path.join(WEB_DIR, rel))
            if not full.startswith(WEB_DIR + os.sep):
                return self._json(403, {"error": "forbidden"})
            return self._file(full)
        if path == "/api/engine":
            return self._json(200, _state)
        if path == "/api/clips":
            qs = urllib.parse.parse_qs(u.query)
            raw = (qs.get("dir") or [""])[0]
            d = _clips_dir(raw)
            exists = os.path.isdir(d)
            items = _list_clips(d) if exists else []
            return self._json(200, {"dir": d, "default": CLIPS_DIR,
                                    "exists": exists, "n": len(items),
                                    "marks": _load_marks(),
                                    "clips": items})
        if path == "/api/marks":
            return self._json(200, {"marks": _load_marks()})
        m = re.match(r"^/api/job/([0-9a-f]+)$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            return self._json(200, _public(job))
        m = re.match(r"^/api/job/([0-9a-f]+)/result$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            if job.get("status") != "done":
                return self._json(409, {"error": "任务尚未完成",
                                        "status": job.get("status")})
            return self._file(os.path.join(job["dir"], "signals.json"))
        m = re.match(r"^/api/job/([0-9a-f]+)/eye/(l|r)/(\d+)(?:\.jpg)?$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            i = int(m.group(3))
            p = os.path.join(job["dir"], "eyes", m.group(2), f"{i:05d}.jpg")
            # ?enh=1 → 灰度增强（CLAHE 2.0 / 8x8，仅显示；结果缓存在 eyes_enh/，不改原图）
            qs = urllib.parse.parse_qs(u.query)
            enh = (qs.get("enh") or ["0"])[0] in ("1", "true", "clahe")
            if enh and os.path.isfile(p):
                pe = os.path.join(job["dir"], "eyes_enh", m.group(2), f"{i:05d}.jpg")
                if not os.path.isfile(pe):
                    try:
                        import cv2
                        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
                            os.makedirs(os.path.dirname(pe), exist_ok=True)
                            cv2.imwrite(pe, g, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    except Exception:                            # noqa: BLE001
                        pass
                if os.path.isfile(pe):
                    return self._file(pe, cache=True)
            return self._file(p, cache=True)
        m = re.match(r"^/api/job/([0-9a-f]+)/blobtrack/(l|r)$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            if job.get("status") != "done":
                return self._json(409, {"error": "任务尚未完成",
                                        "status": job.get("status")})
            try:
                import ihit_eye_view as IV
                res = IV.pupil_blob_track(job["dir"], m.group(2))
            except Exception as exc:                         # noqa: BLE001
                return self._json(500, {"error": str(exc)})
            if res is None:
                return self._json(404, {"error": "该眼无稳定视图或信号文件"})
            return self._json(200, res)
        m = re.match(r"^/api/job/([0-9a-f]+)/arctrack/(l|r)$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            if job.get("status") != "done":
                return self._json(409, {"error": "任务尚未完成",
                                        "status": job.get("status")})
            try:
                import ihit_eye_view as IV
                res = IV.pupil_arc_track(job["dir"], m.group(2))
            except Exception as exc:                         # noqa: BLE001
                return self._json(500, {"error": str(exc)})
            if res is None:
                return self._json(404, {"error": "该眼无稳定视图或信号文件"})
            return self._json(200, res)
        m = re.match(r"^/api/job/([0-9a-f]+)/frame/(\d+)(?:\.jpg)?$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json(404, {"error": "任务不存在"})
            i = int(m.group(2))
            p = os.path.join(job["dir"], "frames", f"{i:05d}.jpg")
            return self._file(p, cache=True)
        if path == "/favicon.ico":
            return self._send(204)
        return self._json(404, {"error": "not found"})

    do_HEAD = do_GET

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(u.path)
        q = urllib.parse.parse_qs(u.query)
        if path == "/api/mark":
            return self._mark(q)
        if path == "/api/analyze_local":
            return self._analyze_local(q)
        if path != "/api/analyze":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            return self._json(400, {"error": "空文件"})
        if length > MAX_UPLOAD_BYTES:
            return self._json(413, {"error": "文件过大（>2GB）"})

        raw_name = (q.get("name") or [""])[0]
        display_name = _clean_name(raw_name or "clip.mp4")
        ext = os.path.splitext(display_name)[1].lower()
        if ext not in VIDEO_EXTS:
            # 不合法扩展名也要把请求体读掉，避免连接异常
            self._drain(length)
            return self._json(400, {"error": f"不支持的视频格式 {ext or '（无扩展名）'}，"
                                              f"支持 {' / '.join(VIDEO_EXTS)}"})
        canal_req = (q.get("canal") or ["auto"])[0].upper()
        if canal_req == "AUTO" or canal_req == "":
            canal_req = None
        if canal_req is not None and canal_req not in CANAL_CODES:
            self._drain(length)
            return self._json(400, {"error": "半规管方向无效"})
        canal_eff = canal_req or _detect_canal(display_name)
        if canal_eff is None:
            self._drain(length)
            return self._json(400, {"error": "无法从文件名识别半规管方向（LL/RL/LA/RA/LP/RP），"
                                              "请手动选择方向后重试"})
        method = (q.get("method") or [ENGINE.DEFAULT_METHOD])[0].strip().lower()
        if method not in ENGINE.METHODS:
            self._drain(length)
            return self._json(400, {"error": f"不支持的追踪方法 {method}，"
                                              f"可选：{' / '.join(ENGINE.METHODS)}"})
        if method == "locotrack" and not _state["methods"].get("locotrack"):
            if _state["engine_warming"]:
                pass  # 预热中，仍需真正尝试加载；交给工作线程报错也行
            elif not _state["engine_warming"]:
                self._drain(length)
                return self._json(400, {"error": "当前环境 LocoTrack 不可用（需要 torch 与可用的 CUDA/MPS/CPU 设备，"
                                                  "或缺少 einops / models/locotrack 权重）；请改用 MediaPipe 方法"})
        preproc = (q.get("preproc") or ["none"])[0].strip().lower() or "none"
        if preproc not in _PREPROC_OK:
            self._drain(length)
            return self._json(400, {"error": f"不支持的追踪前预处理 {preproc}，可选：none / clahe / sharp / clahe_sharp"})
        stem = os.path.splitext(display_name)[0]
        canon = (f"{canal_req}_{stem}"
                 if (canal_req and _detect_canal(display_name) != canal_req)
                 else (stem if _detect_canal(display_name) else f"{canal_eff}_{stem}"))

        job = _new_job(display_name, canal_req, canon, method, preproc=preproc)
        dst = job["input"]
        remain = length
        try:
            with open(dst, "wb") as f:
                while remain > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remain))
                    if not chunk:
                        break
                    f.write(chunk)
                    remain -= len(chunk)
        except Exception as exc:                             # noqa: BLE001
            job["status"] = "error"
            job["error"] = f"上传中断：{exc}"
            _save_job(job)
            return
        if remain > 0:
            job["status"] = "error"
            job["error"] = "上传中断"
            _save_job(job)
            return
        _task_q.put(job["id"])
        return self._json(200, {"job_id": job["id"], "clip": job["clip"],
                                "canal": job["canal"], "method": job.get("method"),
                                "preproc": job.get("preproc"),
                                "display_name": display_name})

    def _mark(self, q):
        """片段标记：POST /api/mark?path=<abs>[&star=1|0][&bad=1|0]
        star = ★ 已标记；bad = ⚠ 异常（用户认为不正常的片段）。只传 path 时沿用旧行为=标星。"""
        fp = (q.get("path") or [""])[0]
        if not fp:
            return self._json(400, {"error": "缺少 path"})
        fp = os.path.normpath(fp)          # 统一分隔符，避免同一片段存两条标记
        _falsey = ("0", "false", "False", "")
        has_star = "star" in q
        has_bad = "bad" in q
        marks = _load_marks()
        cur = dict(marks.get(fp) or {"star": 0, "bad": 0})
        if has_star:
            cur["star"] = 0 if str(q["star"][0]) in _falsey else 1
        elif not has_bad:
            cur["star"] = 1                       # 旧行为：只传 path → 标星
        if has_bad:
            cur["bad"] = 0 if str(q["bad"][0]) in _falsey else 1
        if cur["star"] or cur["bad"]:
            marks[fp] = cur
        else:
            marks.pop(fp, None)
        _save_marks(marks)
        return self._json(200, {"ok": True, "path": fp, "star": bool(cur["star"]),
                                "bad": bool(cur["bad"]), "n": len(marks)})

    def _analyze_local(self, q):
        """片段库直接开跑：不起 HTTP 上传，按服务器本地路径建任务。"""
        raw_dir = (q.get("dir") or [""])[0]
        name = (q.get("name") or [""])[0]
        d = _clips_dir(raw_dir)
        d_real = os.path.realpath(d)
        full = os.path.realpath(os.path.join(d_real, name)) if name else ""
        if not name or not os.path.isfile(full):
            return self._json(404, {"error": "找不到片段文件"})
        try:
            if os.path.commonpath([d_real, full]) != d_real:
                return self._json(403, {"error": "路径不在片段目录内"})
        except ValueError:
            return self._json(403, {"error": "路径不在片段目录内"})
        display_name = _clean_name(os.path.basename(full))
        ext = os.path.splitext(display_name)[1].lower()
        if ext not in VIDEO_EXTS:
            return self._json(400, {"error": f"不支持的视频格式 {ext}，"
                                              f"支持 {' / '.join(VIDEO_EXTS)}"})
        canal_req = (q.get("canal") or ["auto"])[0].upper()
        if canal_req in ("AUTO", ""):
            canal_req = None
        if canal_req is not None and canal_req not in CANAL_CODES:
            return self._json(400, {"error": "半规管方向无效"})
        auto = _detect_canal(display_name)
        canal_eff = canal_req or auto
        if canal_eff is None:
            return self._json(400, {"error": "无法从文件名识别半规管方向（LL/RL/LA/RA/LP/RP），"
                                              "请手动选择方向后重试"})
        method = (q.get("method") or [ENGINE.DEFAULT_METHOD])[0].strip().lower()
        if method not in ENGINE.METHODS:
            return self._json(400, {"error": f"不支持的追踪方法 {method}，"
                                              f"可选：{' / '.join(ENGINE.METHODS)}"})
        if method == "locotrack" and not _state["methods"].get("locotrack") \
                and not _state["engine_warming"]:
            return self._json(400, {"error": "当前环境 LocoTrack 不可用（需要 torch 与可用的 CUDA/MPS/CPU 设备，"
                                              "或缺少 einops / models/locotrack 权重）；请改用 MediaPipe 方法"})
        preproc = (q.get("preproc") or ["none"])[0].strip().lower() or "none"
        if preproc not in _PREPROC_OK:
            return self._json(400, {"error": f"不支持的追踪前预处理 {preproc}，可选：none / clahe / sharp / clahe_sharp"})
        stem = os.path.splitext(display_name)[0]
        canon = (f"{canal_req}_{stem}" if (canal_req and auto != canal_req)
                 else (stem if auto else f"{canal_eff}_{stem}"))
        job = _new_job(display_name, canal_req, canon, method, preproc=preproc)
        job["input"] = full
        job["source_path"] = full
        _save_job(job)
        _task_q.put(job["id"])
        return self._json(200, {"job_id": job["id"], "clip": job["clip"],
                                "canal": job["canal"], "method": job.get("method"),
                                "preproc": job.get("preproc"),
                                "display_name": display_name})

    def _drain(self, n):
        remain = n
        try:
            while remain > 0:
                chunk = self.rfile.read(min(1024 * 1024, remain))
                if not chunk:
                    break
                remain -= len(chunk)
        except Exception:                                    # noqa: BLE001
            pass


def _pick_port(preferred):
    import socket
    for p in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("找不到可用端口")


# 必需依赖（import 名 → pip 包名）：启动前快速体检，缺了就直接给出安装指引
_REQUIRED_DEPS = [
    ("numpy", "numpy"), ("cv2", "opencv-contrib-python"),
    ("pandas", "pandas"), ("scipy", "scipy"), ("PIL", "Pillow"),
    ("mediapipe", "mediapipe"),
]


def _preflight():
    """检查运行依赖；缺失时打印可执行的安装步骤并退出（退出码 2）。"""
    import importlib.util
    miss = []
    for mod, pkg in _REQUIRED_DEPS:
        try:
            ok = importlib.util.find_spec(mod) is not None
        except Exception:                                    # noqa: BLE001
            ok = False
        if not ok:
            miss.append(pkg)
    if miss:
        print("=" * 60, flush=True)
        print("  [错误] 当前 Python 缺少运行依赖：" + "、".join(miss), flush=True)
        print("  请先安装（推荐用 conda 新建一个环境）：", flush=True)
        print("    conda create -n ihit-app python=3.9 -y", flush=True)
        print("    conda activate ihit-app", flush=True)
        print("    pip install -r requirements.txt", flush=True)
        print("  需要 LocoTrack：Windows 装 desktop/requirements-win-gpu.txt；macOS 装 desktop/requirements-macos-<arch>.txt", flush=True)
        print("  只装 requirements.txt 也能用：会自动改用 MediaPipe 方法", flush=True)
        print("=" * 60, flush=True)
        sys.exit(2)


def start_server(port=8765, open_browser=True):
    """启动后台线程并绑定本地端口，返回 (httpd, 实际端口)。

    网页版由 main() 调用后阻塞在 serve_forever()；桌面版由 desktop_app.py 调用，
    再在独立线程里 serve_forever()，并用同一进程内的原生 WebView 打开页面。
    """
    _preflight()
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        os.makedirs(CLIPS_DIR, exist_ok=True)
    except OSError:
        pass
    _restore_jobs()

    threading.Thread(target=_warm_loop, daemon=True).start()
    threading.Thread(target=_worker_loop, daemon=True).start()

    port = _pick_port(port)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{port}/"
    print("=" * 56, flush=True)
    print("  iHIT 交互三视图 已启动", flush=True)
    print(f"  打开浏览器访问：{url}", flush=True)
    print("  追踪方法：LocoTrack（CUDA/MPS/CPU 自动选择，启动后自检）· MediaPipe（始终可用）",
          flush=True)
    print(f"  片段库目录：{CLIPS_DIR}（把视频放进去，网页里可直接选）", flush=True)
    print("  按 Ctrl+C 结束服务", flush=True)
    print("=" * 56, flush=True)
    if open_browser:
        def _open():
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:                                # noqa: BLE001
                pass
        threading.Thread(target=_open, daemon=True).start()
    return httpd, port


def main():
    ap = argparse.ArgumentParser(description="iHIT 交互三视图 · 本地服务")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    httpd, _ = start_server(args.port, open_browser=not args.no_browser)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出…", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
