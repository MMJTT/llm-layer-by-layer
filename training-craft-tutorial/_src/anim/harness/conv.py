# usage: python3 conv.py outdir  -> PNGs + contact sheet sheet.png
import sys, glob, os, cairosvg
from PIL import Image
d = sys.argv[1]; ims = []
for f in sorted(glob.glob(os.path.join(d, 's*.svg'))):
    p = f[:-4] + '.png'; cairosvg.svg2png(url=f, write_to=p, output_width=900 if 'w380' not in d else 380); ims.append(Image.open(p).convert('RGB'))
if ims:
    cols = 3; w = max(i.width for i in ims); h = max(i.height for i in ims); rows = (len(ims) + cols - 1) // cols
    sh = Image.new('RGB', (cols * w, rows * h), 'white')
    for k, im in enumerate(ims): sh.paste(im, ((k % cols) * w, (k // cols) * h))
    sh.thumbnail((2400, 2400 * rows)); sh.save(os.path.join(d, 'sheet.png')); print('sheet', sh.size, len(ims))
