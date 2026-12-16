"""Production settings and image loading (decision #59)."""
from PIL import Image

from ocr_agent.extract import FIXES, build_prompt
from ocr_agent.ocr import CONFIGS
from ocr_agent.pipeline import PRODUCTION, load_image


def test_production_settings_are_valid():
    assert PRODUCTION["ocr_config"] in CONFIGS
    assert set(PRODUCTION["fixes"]) <= set(FIXES)
    build_prompt(PRODUCTION["fixes"])           # raises on an unknown fix


def test_load_image_applies_exif_rotation(tmp_path):
    img = Image.new("RGB", (40, 20), "white")   # landscape pixels
    exif = Image.Exif()
    exif[0x0112] = 6                             # "rotate 90 degrees" flag, as phones write it
    path = tmp_path / "r.jpg"
    img.save(path, exif=exif)
    assert load_image(path).size == (20, 40)    # shown upright = portrait
