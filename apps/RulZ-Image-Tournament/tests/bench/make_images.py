import sys, os, numpy as np
from PIL import Image
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def photo(w, h, seed):
    r = np.random.default_rng(seed); a = np.zeros((h, w, 3), np.float32)
    for n, amp in ((4, 90), (16, 50), (64, 30), (256, 16), (1024, 8)):
        s = Image.fromarray((r.random((max(2, n*h//w), n, 3))*255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        a += (np.asarray(s, np.float32)/255-.5)*2*amp
    a += r.normal(0, 3, a.shape)
    return Image.fromarray(np.clip(a+128, 0, 255).astype(np.uint8))
for name, w, h in (("1mp", 1024, 1024), ("4mp", 1664, 2432), ("12mp", 4000, 3000), ("24mp", 6000, 4000)):
    for i in (0, 1):
        im = photo(w, h, i+w)
        im.save(f"{out}/{name}-{i}.jpg", quality=92)
        if name != "24mp": im.save(f"{out}/{name}-{i}.png", compress_level=4)
        if name in ("1mp", "4mp"): im.save(f"{out}/{name}-{i}.webp", quality=90)
im = photo(4000, 3000, 7); e = Image.Exif(); e[0x112] = 6
im.save(f"{out}/12mp-turned.jpg", quality=92, exif=e)
