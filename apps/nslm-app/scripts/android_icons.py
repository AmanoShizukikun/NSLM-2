import argparse
from pathlib import Path

from PIL import Image, ImageDraw

APP = Path(__file__).resolve().parents[1]
REPO = APP.parents[1]
RES = APP / "src-tauri" / "gen" / "android" / "app" / "src" / "main" / "res"
DENSITIES = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}
ADAPTIVE = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
  <background android:drawable="@color/ic_launcher_background"/>
  <foreground android:drawable="@mipmap/ic_launcher_foreground"/>
</adaptive-icon>
"""


def fit(logo: Image.Image, canvas: int, ratio: float) -> Image.Image:
    side = max(1, round(canvas * ratio))
    scaled = logo.resize((side, side), Image.LANCZOS)
    out = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    out.alpha_composite(scaled, ((canvas - side) // 2, (canvas - side) // 2))
    return out


def plate(size: int, color: str, round_: bool) -> Image.Image:
    big = size * 4
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if round_:
        draw.ellipse((0, 0, big - 1, big - 1), fill=color)
    else:
        draw.rounded_rectangle((0, 0, big - 1, big - 1), radius=big * 0.22, fill=color)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logo", default=str(REPO / "webui" / "static" / "logo-256.png"))
    ap.add_argument("--background", default="#231D2A")
    a = ap.parse_args()
    logo = Image.open(a.logo).convert("RGBA")
    for old in (RES / "drawable" / "ic_launcher_background.xml", RES / "drawable-v24" / "ic_launcher_foreground.xml"):
        if old.exists():
            old.unlink()
    for name, scale in DENSITIES.items():
        folder = RES / f"mipmap-{name}"
        folder.mkdir(parents=True, exist_ok=True)
        fit(logo, round(108 * scale), 0.62).save(folder / "ic_launcher_foreground.png")
        size = round(48 * scale)
        for file, round_ in (("ic_launcher.png", False), ("ic_launcher_round.png", True)):
            icon = plate(size, a.background, round_)
            icon.alpha_composite(fit(logo, size, 0.8))
            icon.save(folder / file)
    (RES / "mipmap-anydpi-v26").mkdir(parents=True, exist_ok=True)
    for file in ("ic_launcher.xml", "ic_launcher_round.xml"):
        (RES / "mipmap-anydpi-v26" / file).write_text(ADAPTIVE, encoding="utf-8")
    (RES / "values" / "ic_launcher_background.xml").write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n<resources>\n  <color name="ic_launcher_background">{a.background}</color>\n</resources>\n',
        encoding="utf-8")
    print(f"Android 圖示已更新：{RES}")


if __name__ == "__main__":
    main()
