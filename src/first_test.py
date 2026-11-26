from PIL import Image
from pix2tex.cli import LatexOCR

model = LatexOCR()  # downloads weights on first run (a few hundred MB)
print(model(Image.open("data/test_eq.png")))