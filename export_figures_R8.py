"""Export the seven manuscript figures as separate submission files (ECM Guide for Authors):
Figure_n.pdf (vector, as produced by p10/p04/p08) and Figure_n.tif rendered from that PDF at 1000 dpi (line art),
LZW-compressed. Order = order of first citation in the R8 manuscript.
"""
import os, shutil, sys
import fitz  # PyMuPDF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecgb_core as C

ORDER = ["Fig1_framework", "Fig2_zero_shot", "Fig3_seasonal_shape", "Fig4_strategies", "Fig5_decision_map",
         "Fig7_risk_calibration", "Fig6_thermal_propagation"]
OUT = os.path.join(os.path.dirname(C.FIG), "manuscript", "figures_R8")
os.makedirs(OUT, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
for i, name in enumerate(ORDER, 1):
    src = os.path.join(C.FIG, f"{name}.pdf")
    shutil.copy(src, os.path.join(OUT, f"Figure_{i}.pdf"))
    page = fitz.open(src)[0]
    # ECM minimum widths for 1000-dpi line art: single column 3543 px, full page 7480 px (1.5 column 5315 px)
    w_in = page.rect.width / 72
    native = w_in * 1000
    target = 3543 if native <= 3600 else (5315 if native <= 5600 else 7480)
    dpi = int(max(1000, -(-target // w_in) + 1))
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    assert pix.width >= target, (name, pix.width, target)
    png = os.path.join(OUT, f"_tmp_{i}.png"); pix.save(png)
    im = Image.open(png).convert("RGB")
    im.save(os.path.join(OUT, f"Figure_{i}.tif"), compression="tiff_lzw", dpi=(1000, 1000))
    w_cm = im.width / 1000 * 2.54
    im.close(); os.remove(png)
    print(f"Figure_{i} <- {name}: {pix.width} x {pix.height} px at 1000 dpi ({w_cm:.1f} cm wide)")


