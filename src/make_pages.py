import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = Path("data/pages")
EQ_DIR = Path("data/unimer/UniMER-Test/hwe")
W, H = 800, 1100
CLASSES = ["text", "equation", "sketch"]

# Handwriting-style fonts that often exist on macOS. Missing ones are skipped.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Noteworthy.ttc",
    "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
    "/System/Library/Fonts/MarkerFelt.ttc",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Snell Roundhand.ttc",
]
FONTS = [p for p in FONT_CANDIDATES if Path(p).exists()]
print(f"Fonts found: {len(FONTS)}", FONTS)

WORDS = ("the function is continuous on the interval so we can apply theorem "
         "let x be a real number then by definition the derivative exists "
         "note that energy is conserved in this system proof follows from "
         "lemma two and therefore the limit converges to zero").split()


def get_font(size):
    if FONTS:
        return ImageFont.truetype(random.choice(FONTS), size)
    return ImageFont.load_default(size)


def fit_width(img, max_w):
    if img.width > max_w:
        s = max_w / img.width
        img = img.resize((max_w, max(1, int(img.height * s))), Image.BICUBIC)
    return img


def make_text_item():
    font = get_font(random.randint(22, 34))
    text = " ".join(random.choices(WORDS, k=random.randint(3, 8)))
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    img = Image.new("L", (r - l + 16, b - t + 12), 255)
    ImageDraw.Draw(img).text((8 - l, 6 - t), text, font=font,
                             fill=random.randint(0, 70))
    return img


def make_eq_item(files):
    img = Image.open(random.choice(files)).convert("L")
    s = random.uniform(1.2, 2.5)
    img = img.resize((int(img.width * s), int(img.height * s)), Image.BICUBIC)
    return img


def make_sketch_item():
    w, h = random.randint(150, 350), random.randint(120, 260)
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    lw, ink = random.randint(2, 4), random.randint(0, 70)
    kind = random.choice(["axes", "circle", "triangle", "rect", "scribble"])
    if kind == "axes":
        d.line((20, h - 20, w - 15, h - 20), fill=ink, width=lw)
        d.line((20, h - 20, 20, 15), fill=ink, width=lw)
        amp, freq = random.uniform(15, 50), random.uniform(0.02, 0.06)
        pts = [(x, h / 2 + amp * math.sin(freq * x)) for x in range(25, w - 15, 4)]
        d.line(pts, fill=ink, width=lw)
    elif kind == "circle":
        m = random.randint(10, 30)
        d.ellipse((m, m, w - m, h - m), outline=ink, width=lw)
    elif kind == "triangle":
        pts = [(random.randint(10, w - 10), random.randint(10, h - 10)) for _ in range(3)]
        d.line(pts + [pts[0]], fill=ink, width=lw)
    elif kind == "rect":
        d.rectangle((15, 15, w - 15, h - 15), outline=ink, width=lw)
    else:
        x, y = w / 2, h / 2
        pts = [(x, y)]
        for _ in range(40):
            x = min(max(x + random.randint(-30, 30), 5), w - 5)
            y = min(max(y + random.randint(-30, 30), 5), h - 5)
            pts.append((x, y))
        d.line(pts, fill=ink, width=lw)
    return img


def make_page(eq_files):
    page = Image.new("L", (W, H), random.randint(235, 255))
    if random.random() < 0.5:  # ruled notebook lines
        d = ImageDraw.Draw(page)
        for ly in range(60, H, 36):
            d.line((0, ly, W, ly), fill=random.randint(190, 220), width=1)
    y, boxes = random.randint(40, 90), []
    while len(boxes) < 12:
        cls = random.choices([0, 1, 2], weights=[4, 4, 2])[0]
        item = [make_text_item, lambda: make_eq_item(eq_files), make_sketch_item][cls]()
        item = fit_width(item, W - 60)
        if y + item.height > H - 40:
            break
        x = random.randint(30, max(30, W - 30 - item.width))
        box = (x, y, x + item.width, y + item.height)
        region = page.crop(box)
        page.paste(ImageChops.multiply(region, item), (x, y))
        boxes.append((cls, *box))
        y += item.height + random.randint(15, 50)
    arr = np.array(page).astype(np.float32)
    arr += np.random.normal(0, random.uniform(2, 10), arr.shape)
    arr *= random.uniform(0.85, 1.05)
    page = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB")
    if random.random() < 0.4:
        page = page.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    return page, boxes


def main():
    eq_files = sorted(EQ_DIR.glob("*.png"))
    assert eq_files, f"No equation images in {EQ_DIR}"
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    first_val = None
    for i in range(N):
        split = "val" if i >= int(N * 0.85) else "train"
        page, boxes = make_page(eq_files)
        name = f"page_{i:05d}"
        img_path = OUT / "images" / split / f"{name}.png"
        page.save(img_path)
        lines = []
        for cls, x1, y1, x2, y2 in boxes:
            lines.append(f"{cls} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} "
                         f"{(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        if split == "val" and first_val is None:
            first_val = (page.copy(), boxes)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: text\n  1: equation\n  2: sketch\n")
    # Preview with boxes drawn, so you can sanity-check labels by eye
    img, boxes = first_val
    d = ImageDraw.Draw(img)
    colors = {0: "red", 1: "blue", 2: "green"}
    for cls, x1, y1, x2, y2 in boxes:
        d.rectangle((x1, y1, x2, y2), outline=colors[cls], width=3)
    img.save(OUT / "preview.png")
    print(f"Wrote {N} pages to {OUT}. Open {OUT/'preview.png'} to check boxes.")


main()
