#!/usr/bin/env python3
"""Render properly shaped Bengali text using uharfbuzz + freetype-py + Pillow."""
import freetype
import uharfbuzz as hb
from PIL import Image

FONT_PATH = "fonts/NotoSansBengali.ttf"
LINES = [
    "প্রতিটি শিশুর হৃদয়ে",
    "লুকিয়ে থাকে একটি সুন্দর ভবিষ্যতের স্বপ্ন।",
]
FONT_SIZE = 54
LINE_SPACING = 18
OUT_PATH = "text_bn.png"

def shape_and_render_line(text, font_path, font_size):
    with open(font_path, "rb") as f:
        font_data = f.read()
    hb_blob = hb.Blob(font_data)
    hb_face = hb.Face(hb_blob)
    hb_font = hb.Font(hb_face)
    upem = hb_face.upem
    hb_font.scale = (upem, upem)

    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font, buf)

    infos = buf.glyph_infos
    positions = buf.glyph_positions

    face = freetype.Face(font_path)
    face.set_pixel_sizes(0, font_size)
    scale = font_size / upem

    # First pass: compute bounding box
    pen_x = 0.0
    pen_y = 0.0
    min_x, min_y = 1e9, 1e9
    max_x, max_y = -1e9, -1e9
    glyphs = []

    for info, pos in zip(infos, positions):
        gid = info.codepoint
        face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_NORMAL)
        bm = face.glyph.bitmap
        x_off = pos.x_offset * scale
        y_off = pos.y_offset * scale
        gx = int(round(pen_x + x_off + face.glyph.bitmap_left))
        gy = int(round(pen_y - y_off - face.glyph.bitmap_top))
        if bm.width > 0 and bm.rows > 0:
            min_x = min(min_x, gx)
            min_y = min(min_y, gy)
            max_x = max(max_x, gx + bm.width)
            max_y = max(max_y, gy + bm.rows)
        glyphs.append((gx, gy, bm.width, bm.rows, bytes(bm.buffer)))
        pen_x += pos.x_advance * scale
        pen_y += pos.y_advance * scale

    if min_x >= max_x:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))

    w = int(max_x - min_x) + 4
    h = int(max_y - min_y) + 4
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = img.load()
    for gx, gy, bw, bh, buf_bytes in glyphs:
        ox = gx - int(min_x) + 2
        oy = gy - int(min_y) + 2
        for row in range(bh):
            for col in range(bw):
                a = buf_bytes[row * bw + col]
                if a > 0:
                    x, y = ox + col, oy + row
                    if 0 <= x < w and 0 <= y < h:
                        old_a = px[x, y][3]
                        new_a = max(old_a, a)
                        px[x, y] = (255, 255, 255, new_a)
    return img

line_imgs = [shape_and_render_line(line, FONT_PATH, FONT_SIZE) for line in LINES]
total_w = max(im.width for im in line_imgs) + 40
total_h = sum(im.height for im in line_imgs) + LINE_SPACING * (len(line_imgs) - 1) + 20

out = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
y = 10
for im in line_imgs:
    x = (total_w - im.width) // 2
    out.paste(im, (x, y), im)
    y += im.height + LINE_SPACING

out.save(OUT_PATH)
print(f"Saved {OUT_PATH}: {out.size}")
