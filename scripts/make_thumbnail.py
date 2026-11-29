"""Build the campaign thumbnail (1280×720) from the film's own look.

Composition: a single pinned archival print on the left over a dark cutting mat,
a hard type stack on the right. Everything is drawn in post — no AI-rendered
Bengali, and the children's faces are the real photograph, only graded.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw  # noqa: E402

import film_lib as F  # noqa: E402
import render_film as R  # noqa: E402
from film_lib import (BONE, CRIMSON, GOLD, GOLD_BRIGHT, IVORY, TYPE,  # noqa: E402
                      crop_box_frac, paper_print, paste)
from render_film import cap, corners, hair, headline, paper_bg  # noqa: E402

ROOT = R.ROOT
OUT = os.path.join(ROOT, "thumbnail.jpg")
W, H = 1280, 720


def main():
    lay = R.Layout(False)
    assets = R.Assets(lay)

    # ---- bed: dark mat + paper tooth + faint gold grid --------------------
    frame = paper_bg(W, H, seed=44).convert("RGBA")
    ink = Image.new("RGBA", (W, H), (7, 8, 9, 214))
    frame.alpha_composite(ink)
    d = ImageDraw.Draw(frame)
    for gx in range(0, W + 1, 64):
        d.line([(gx, 0), (gx, H)], fill=(*GOLD, 9))
    for gy in range(0, H + 1, 64):
        d.line([(0, gy), (W, gy)], fill=(*GOLD, 9))
    # one warm light leak from the top-left
    leak = F.make_light_leak(W, H, seed=6, color=(255, 150, 70), strength=0.24)
    frame = Image.alpha_composite(frame, leak.convert("RGBA"))
    frame.alpha_composite(lay.vig.resize((W, H)))

    # ---- the print -------------------------------------------------------
    pw = 486
    pr = paper_print(crop_box_frac(assets.photos[4], 0.44, 0.54, 0.80, pw, 306),
                     pw, 306, seed=17, rotate=-2.4, border=14, shadow=10, halo=0.0,
                     paper=(228, 218, 198))
    pr = Image.blend(pr.convert("RGBA"),
                     Image.new("RGBA", pr.size, (10, 9, 8, 255)), 0.30)
    px, py = 84, 200
    frame.alpha_composite(pr, (px, py))
    corners(frame, (px + 6, py + 6, px + pr.width - 6, py + pr.height - 6), 26, GOLD, 0.6, 2)
    R.red_circle(frame, px + pr.width * 0.50, py + pr.height * 0.60, 118, 62,
                 progress=1.0, width=3, alpha=0.85, seed=41)
    paste(frame, cap("CLASS IN SESSION · 2025", 11, CRIMSON, 2.6), px + 4,
          py + pr.height + 30, 0.95)
    paste(frame, cap("ARCHIVE PRINT · DHAKA", 10, BONE, 2.4), px + 4,
          py + pr.height + 52, 0.42)
    # a single strip of tape, top-left corner of the print
    tape = Image.new("RGBA", (96, 26), (232, 224, 206, 34))
    tape = tape.rotate(-32, expand=True, resample=Image.Resampling.BICUBIC)
    frame.alpha_composite(tape, (px + 6, py - 20))

    # ---- type stack ------------------------------------------------------
    x = int(W * 0.552)
    y = 96
    paste(frame, cap("ADMISSION CAMPAIGN 2027", 13, GOLD_BRIGHT, 4.6), x, y, 0.95)
    hair(frame, [(x, y + 38), (x + 300, y + 38)], CRIMSON, 0.95, 3)

    y += 66
    bn = headline([("ভর্তি", IVORY, None), ("চলছে", GOLD_BRIGHT, (240, 168, 84))],
                  px=76, gap=0.9)
    frame.alpha_composite(bn, (x - 2, y))
    y += bn.height + 66

    yr = TYPE.get("2027", "bebas", 92, IVORY, tracking=5)
    paste(frame, yr, x - 2, y, 0.95)
    paste(frame, TYPE.get("শিক্ষাবর্ষ", "bn_semibold", 38, GOLD_BRIGHT),
          x + yr.width + 20, y + 32, 0.96)
    y += yr.height + 36

    hair(frame, [(x, y), (x + 500, y)], GOLD, 0.45)
    y += 20
    en = headline([("DARUNNAZAT MODEL SCHOOL", IVORY, None),
                   ("AND COLLEGE", IVORY, None)], px=31, font="bebas", gap=1.12)
    frame.alpha_composite(en, (x, y))
    y += en.height + 8
    paste(frame, TYPE.get("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 24, BONE),
          x, y, 0.92)
    y += 44
    paste(frame, TYPE.get("আধুনিক শিক্ষায় আলোকিত, ইসলামী আদর্শে সমৃদ্ধ।", "bn_medium", 20, BONE),
          x, y, 0.6)

    # ---- frame furniture -------------------------------------------------
    d = ImageDraw.Draw(frame)
    m = 26
    d.rectangle([m, m, W - m, H - m], outline=(*GOLD, 80), width=1)
    corners(frame, (m + 8, m + 8, W - m - 8, H - m - 8), 22, GOLD, 0.55, 2)
    for yy in (11, H - 19):
        for i in range(0, W, 32):
            d.rectangle([i + 12, yy, i + 26, yy + 8], fill=(238, 231, 216, 55))

    out = frame.convert("RGB")
    out = F.filmic_curve(out, gamma=1.02)
    out = F.soft_bloom(out, 0.78, 0.07, 14)
    out = F.add_soft_grain(out, 7, amount=0.07)
    out = F.gate_scrape(out, 11)
    out.save(OUT, quality=92, optimize=True)
    print("wrote", OUT, out.size)


if __name__ == "__main__":
    main()
