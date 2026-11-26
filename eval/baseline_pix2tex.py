import re
import sys
from pathlib import Path

import mlflow
from PIL import Image, ImageOps
from pix2tex.cli import LatexOCR
from rapidfuzz.distance import Levenshtein

ROOT = Path("data/unimer/UniMER-Test")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MODE = sys.argv[2] if len(sys.argv) > 2 else "raw"  # raw | preproc

images = sorted((ROOT / "hwe").glob("*.png"))
labels = (ROOT / "hwe.txt").read_text().splitlines()
assert len(images) == len(labels)


def norm(s):
    return re.sub(r"\s+", "", s)


def load(path):
    img = Image.open(path)
    if MODE == "preproc":
        img = img.convert("L")
        img = img.resize((img.width * 3, img.height * 3), Image.BICUBIC)
        img = ImageOps.expand(img, border=20, fill=255)
    return img.convert("RGB")


model = LatexOCR()
exact, capped_cer_sum = 0, 0.0
failures = []

mlflow.set_experiment("handwriting-to-latex")
with mlflow.start_run(run_name=f"baseline-pix2tex-hwe-{N}-{MODE}"):
    mlflow.log_param("model", "pix2tex-pretrained")
    mlflow.log_param("mode", MODE)
    mlflow.log_param("n_samples", N)

    for i, (p_img, gt) in enumerate(zip(images[:N], labels[:N])):
        try:
            pred = model(load(p_img))
        except Exception as e:
            pred = ""
            print(f"[{i}] error: {e}")
        p, g = norm(pred), norm(gt)
        d = Levenshtein.distance(p, g)
        exact += int(p == g)
        capped_cer_sum += min(d / max(len(g), 1), 1.0)  # capped at 100% per sample
        if p != g and len(failures) < 5:
            failures.append((p_img.name, gt, pred))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{N} exact so far: {exact / (i + 1):.2%}")

    exprate = exact / N
    cer = capped_cer_sum / N
    mlflow.log_metric("exprate", exprate)
    mlflow.log_metric("capped_cer", cer)
    print(f"\nMODE={MODE}  ExpRate: {exprate:.2%}  Capped CER: {cer:.2%}")
    for name, gt, pred in failures:
        print(f"- {name}\n  GT:   {gt}\n  PRED: {pred}")
