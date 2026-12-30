# -*- coding: utf-8 -*-
"""iHIT 桌面应用入口。

在进程内启动现有本地 HTTP 服务（仅监听 127.0.0.1），再用 pywebview 的
系统 WebView（Windows: WebView2，macOS: WKWebView）显示界面。用户不需要
安装 Python、打开浏览器或手工配置环境。
"""
import ctypes
import os
import socket
import sys
import threading
import time
import traceback

APP_TITLE = "iHIT 交互三视图"
APP_VERSION = "1.0.0"
APP_ID = "org.ihit.desktop"

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)


def _data_root():
    """可写数据目录：缓存、片段库默认目录、WebView 本地存储与日志。"""
    override = os.environ.get("IHIT_DATA_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "iHIT")
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library",
                            "Application Support", "iHIT")
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "iHIT")


def _redirect_streams(log_dir):
    """窗口模式下 stdout/stderr 为 None；转存到日志便于诊断启动失败。"""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        os.makedirs(log_dir, exist_ok=True)
        stream = open(os.path.join(log_dir, "desktop.log"), "a",
                      encoding="utf-8", buffering=1)
    except Exception:                                        # noqa: BLE001
        stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def _show_error(message):
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, str(message), APP_TITLE, 0x10)
        except Exception:                                    # noqa: BLE001
            pass
    print("[fatal] " + str(message), flush=True)


def _wait_for_port(port, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


class DesktopApi:
    """暴露给前端 window.pywebview.api 的桌面能力。"""

    def __init__(self):
        # 私有属性：pywebview 会遍历公开属性生成 JS 桥；存窗口对象会触发 .NET
        # 对象反射问题，因此只能用下划线开头的内部字段。
        self._window = None

    def choose_clips_folder(self, current=""):
        """打开系统文件夹选择器，返回绝对路径；取消时返回空字符串。"""
        if self._window is None:
            return ""
        import webview
        kwargs = {}
        current = str(current or "").strip().strip('"')
        if current and os.path.isdir(os.path.expanduser(current)):
            kwargs["directory"] = os.path.expanduser(current)
        try:
            result = self._window.create_file_dialog(
                webview.FOLDER_DIALOG, allow_multiple=False, **kwargs)
        except TypeError:
            result = self._window.create_file_dialog(
                webview.FOLDER_DIALOG, allow_multiple=False)
        if not result:
            return ""
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else ""
        return str(result)


def _initial_size(webview):
    """在常见笔记本屏幕上留出菜单栏/任务栏空间，同时尽量保持三列布局。"""
    try:
        screen = webview.screens[0]
        sw, sh = int(screen.width), int(screen.height)
        return (min(1480, max(1120, int(sw * 0.92))),
                min(980, max(720, int(sh * 0.90))))
    except Exception:                                        # noqa: BLE001
        return (1440, 900)


def _run():
    data_root = _data_root()
    log_dir = os.path.join(data_root, "logs")
    cache_dir = os.path.join(data_root, "cache")
    clips_dir = os.path.join(data_root, "clips")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(clips_dir, exist_ok=True)
    _redirect_streams(log_dir)

    # 在导入后端之前注入路径：缓存/片段库/标记都落在可写用户目录。
    os.environ.setdefault("IHIT_DATA_DIR", data_root)
    os.environ.setdefault("IHIT_CLIPS_DIR", clips_dir)
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:                                    # noqa: BLE001
            pass

    print(f"[desktop] iHIT {APP_VERSION} starting; data={data_root}", flush=True)
    import app as server_app
    import webview

    preferred = int(os.environ.get("IHIT_PORT", "8765"))
    httpd, port = server_app.start_server(preferred, open_browser=False)
    server_thread = threading.Thread(
        target=httpd.serve_forever, name="ihit-http", daemon=True)
    server_thread.start()
    if not _wait_for_port(port):
        raise RuntimeError(f"本地服务未能在端口 {port} 就绪")

    width, height = _initial_size(webview)
    api = DesktopApi()
    window = webview.create_window(
        APP_TITLE,
        f"http://127.0.0.1:{port}/",
        js_api=api,
        width=width,
        height=height,
        min_size=(960, 640),
        resizable=True,
        background_color="#f3f5f8",
        text_select=True,
        zoomable=True,
    )
    api._window = window

    stopped = threading.Event()

    def _stop_server():
        if stopped.is_set():
            return
        stopped.set()
        try:
            httpd.shutdown()
        except Exception:                                    # noqa: BLE001
            pass

    window.events.closed += _stop_server
    debug = os.environ.get("IHIT_DESKTOP_DEBUG") == "1"
    try:
        webview.start(
            debug=debug,
            private_mode=False,
            storage_path=os.path.join(data_root, "webview"),
        )
    finally:
        _stop_server()
        try:
            httpd.server_close()
        except Exception:                                    # noqa: BLE001
            pass
        print("[desktop] closed", flush=True)


def main():
    try:
        _run()
    except SystemExit:
        raise
    except Exception as exc:                                 # noqa: BLE001
        traceback.print_exc()
        _show_error(
            f"{APP_TITLE} 启动失败：\n{exc}\n\n"
            f"日志：{os.path.join(_data_root(), 'logs', 'desktop.log')}"
        )
        raise


if __name__ == "__main__":
    main()
