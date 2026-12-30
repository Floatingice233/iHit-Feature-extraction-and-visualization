# -*- coding: utf-8 -*-
"""
统一「产物打包」工具 —— 给每次运行建一个 <时间戳>_<描述>/ 文件夹，并写入 info.txt。

═══════════════════════════════════════════════════════════════════════
命名规范
═══════════════════════════════════════════════════════════════════════
    results/features/20261008-213000_mediapipe/        特征提取：时间戳+方法名
    results/visualizations/20261008-213000_videos/     可视化：  时间戳+数据源
    results/pupil_trajectory/20261008-213000_pupil/    轨迹整理：时间戳+描述

description 规则：
  features         → 方法名（mediapipe / cotracker_online / …）
  visualizations   → 数据源（photos / videos / combined）
  pupil_trajectory → 固定 'pupil'（或调用方给的自定义描述）

═══════════════════════════════════════════════════════════════════════
info.txt 内容
═══════════════════════════════════════════════════════════════════════
记录这次运行「用了什么」：时间、脚本、参数、数据源、特征版本、
处理模式（全量/抽样）、片段清单、产物统计。目的是让事后翻目录时
一眼知道这包结果是怎么来的。
"""

import os
import platform
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))


def timestamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def make_package(parent, description, when=None):
    """在 parent 下建 <时间戳>_<描述>/ 并返回路径（已 mkdir）。

    description 会做文件名安全处理（去空格、斜杠等）。
    """
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(description))
    name = f"{when or timestamp()}_{safe}"
    path = os.path.join(parent, name)
    os.makedirs(path, exist_ok=True)
    return path


def _fmt_value(v):
    if isinstance(v, (list, tuple, set)):
        v = ",".join(str(x) for x in v)
    return str(v)


def write_info(pkg_dir, title, params=None, sections=None, extra=None):
    """写 info.txt 到 pkg_dir。

    title     : 一句话说明（如「特征提取 · mediapipe」）
    params    : dict，脚本运行时参数（会按 key 排序逐行列出）
    sections  : list[(小标题, dict|list[str])]，用于补充结构化信息
    extra     : list[str]，自由文本行
    """
    lines = []
    lines.append("=" * 68)
    lines.append(f"  {title}")
    lines.append("=" * 68)
    lines.append(f"生成时间   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"工作目录   : {ROOT}")
    lines.append(f"Python     : {sys.version.split()[0]}  ({platform.system()} {platform.release()})")
    lines.append(f"输出目录   : {pkg_dir}")
    lines.append("")

    if params:
        lines.append("── 运行参数 ─" + "─" * 52)
        for k in sorted(params):
            lines.append(f"  {k:<18}: {_fmt_value(params[k])}")
        lines.append("")

    for name, body in (sections or []):
        lines.append(f"── {name} ─" + "─" * max(0, 58 - len(name) * 2))
        if isinstance(body, dict):
            for k in sorted(body):
                lines.append(f"  {k:<18}: {_fmt_value(body[k])}")
        else:
            for item in body:
                lines.append(f"  {item}")
        lines.append("")

    if extra:
        lines.append("── 备注 ─" + "─" * 56)
        for line in extra:
            lines.append(f"  {line}")
        lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(pkg_dir, "info.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def summarize_selection(clips, mode_desc, limit=40):
    """把片段清单压成 info.txt 里好看的几行。"""
    n = len(clips)
    head = list(clips)[:limit]
    out = [f"片段数     : {n}", f"选取模式   : {mode_desc}"]
    if n <= limit:
        out.append("片段清单   : " + ", ".join(head))
    else:
        out.append(f"片段清单   : {', '.join(head)} …（其余 {n - limit} 个省略）")
    return out
