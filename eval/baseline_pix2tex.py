import re
import sys
from pathlib import Path

import mlflow
from PIL import Image
from pix2tex.cli import LatexOCR
from rapidfuzz.distance import Levenshtein

ROOT = Path("data/unimer/UniMER-Test")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100

images = sorted((ROOT / "hwe").glob("*.png"))
labels = (ROOT / "hwe.txt").read_text().splitlines()
print(f"{len(images)} images, {len(labels)} labels")
assert len(images) == len(labels), "Image/label count mismatch, check format"


def norm(s: str) -> str:
    # Remove all whitespace so formatting differences don't count as errors
    return re.sub(r"\s+", "", s)


model = LatexOCR()
exact, total_dist, total_len = 0, 0, 0
failures = []

mlflow.set_experiment("handwriting-to-latex")
with mlflow.start_run(run_name=f"baseline-pix2tex-hwe-{N}"):
    mlflow.log_param("model", "pix2tex-pretrained")
    mlflow.log_param("dataset", "UniMER-Test/hwe")
    mlflow.log_param("n_samples", N)

    for i, (img_path, gt) in enumerate(zip(images[:N], labels[:N])):
        try:
            pred = model(Image.open(img_path).convert("RGB"))
        except Exception as e:
            pred = ""
            print(f"[{i}] error: {e}")
        p, g = norm(pred), norm(gt)
        d = Levenshtein.distance(p, g)
        exact += int(p == g)
        total_dist += d
        total_len += max(len(g), 1)
        if p != g and len(failures) < 10:
            failures.append((img_path.name, gt, pred))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{N} done, exact so far: {exact / (i + 1):.2%}")

    exprate = exact / N
    cer = total_dist / total_len
    mlflow.log_metric("exprate", exprate)
    mlflow.log_metric("char_error_rate", cer)
    print(f"\nExpRate (exact match): {exprate:.2%}")
    print(f"Char error rate: {cer:.2%}")

    print("\nSample failures:")
    for name, gt, pred in failures:
        print(f"- {name}\n  GT:   {gt}\n  PRED: {pred}")
