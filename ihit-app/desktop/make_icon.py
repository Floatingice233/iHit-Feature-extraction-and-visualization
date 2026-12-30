# -*- coding: utf-8 -*-
"""生成 iHIT 桌面应用图标（沿用网页品牌标记的深色底、琥珀波形与双色圆点）。"""
import math
import os

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 1024
SS = 2  # 超采样后缩小，保证圆角与曲线边缘平滑


def _bezier(p0, p1, p2, p3, steps=80):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _scale(pt, s, origin):
    return (origin + pt[0] * s, origin + pt[1] * s)


def _stroke(draw, pts, fill, width):
    """逐段线段 + 圆头叠加，避免 Pillow 折线接头出现透明细缝。"""
    r = width / 2.0
    for a, b in zip(pts[:-1], pts[1:]):
        draw.line([a, b], fill=fill, width=width)
    for x, y in pts:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def build_master():
    s = SIZE * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    # 背景：圆角方块 + 轻微纵向渐变
    bg = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    px = bg.load()
    top, bottom = (18, 29, 51), (8, 14, 27)
    for y in range(s):
        t = y / (s - 1)
        c = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)) + (255,)
        for x in range(s):
            px[x, y] = c
    mask = Image.new("L", (s, s), 0)
    md = ImageDraw.Draw(mask)
    inset = int(48 * SS)
    md.rounded_rectangle([inset, inset, s - inset, s - inset],
                         radius=int(220 * SS), fill=255)
    img.paste(bg, (0, 0), mask)

    # 内描边，提高深浅背景上的辨识度
    edge = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ed = ImageDraw.Draw(edge)
    ed.rounded_rectangle([inset, inset, s - inset, s - inset],
                         radius=int(220 * SS), outline=(51, 65, 85, 180),
                         width=int(5 * SS))
    img = Image.alpha_composite(img, edge)

    # 品牌波形（与 web/index.html 中 40×40 viewBox 的路径一致）
    sc = 21.0 * SS
    origin = (512 - 20 * 21.0) * SS
    segs = [
        ((7, 24), (12, 24), (12, 12), (17, 12)),
        ((17, 12), (22, 12), (22, 29), (27, 29)),
        ((27, 29), (31, 29), (31, 18), (34, 18)),
    ]
    pts = []
    for seg in segs:
        b = _bezier(*seg)
        if pts:
            b = b[1:]
        pts.extend(b)
    pts = [_scale(p, sc, origin) for p in pts]

    # 先画一层柔和辉光，再画实线
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    _stroke(gd, pts, (245, 158, 11, 120), int(62 * SS))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=20 * SS))
    img = Image.alpha_composite(img, glow)
    line = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ld = ImageDraw.Draw(line)
    _stroke(ld, pts, (245, 158, 11, 255), int(48 * SS))
    for p in (pts[0], pts[-1]):
        r = 24 * SS
        ld.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(245, 158, 11, 255))
    img = Image.alpha_composite(img, line)

    # 两个节点：上绿下红
    dots = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dots)
    for pt, color in (((17, 12), (34, 197, 94)), ((27, 29), (239, 68, 68))):
        cx, cy = _scale(pt, sc, origin)
        r = 42 * SS
        dd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (255,))
    img = Image.alpha_composite(img, dots)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def main():
    master = build_master()
    png_path = os.path.join(HERE, "icon.png")
    ico_path = os.path.join(HERE, "icon.ico")
    master.save(png_path)
    master.save(ico_path, format="ICO",
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    # macOS 构建脚本用 iconutil 从这些尺寸组装 .icns
    iconset = os.path.join(HERE, "icon.iconset")
    os.makedirs(iconset, exist_ok=True)
    for size in (16, 32, 128, 256, 512):
        master.resize((size, size), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}.png"))
        master.resize((size * 2, size * 2), Image.LANCZOS).save(
            os.path.join(iconset, f"icon_{size}x{size}@2x.png"))
    print("icon written:", png_path, ico_path)


if __name__ == "__main__":
    main()
