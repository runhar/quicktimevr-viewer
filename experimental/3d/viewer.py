"""Build the stand-alone turntable viewer (one HTML file, frames built in)."""
import base64
import json
from pathlib import Path

import cv2

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def _data_urls(imgs, quality):
    out = []
    for img in imgs:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    return out


def write_viewer(path, title, imgs, cols, rows, direction, subtitle="", credit="", enhanced=None):
    """imgs: the original frames (BGR arrays); enhanced: optional upscaled frames, same order."""
    sets = {"original": _data_urls(imgs, 92)}
    if enhanced:
        sets["enhanced"] = _data_urls(enhanced, 84)
    h, w = imgs[0].shape[:2]
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = (TEMPLATE.read_text().replace("__TITLE__", esc(title)).replace("__SUBTITLE__", esc(subtitle))
            .replace("__CREDIT__", esc(credit)).replace("__COLS__", str(cols))
            .replace("__ROWS__", str(rows)).replace("__DIR__", str(direction))
            .replace("__W__", str(w)).replace("__H__", str(h))
            .replace("__SETS__", json.dumps(sets)))
    Path(path).write_text(html)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Rebuild viewer.html for a prepared folder, "
                                 "with the upscaled frames (images_x4/) if present.")
    ap.add_argument("folder")
    ap.add_argument("--title"); ap.add_argument("--subtitle"); ap.add_argument("--credit")
    a = ap.parse_args()
    folder = Path(a.folder)
    info = json.loads((folder / "info.json").read_text())
    names = sorted(p.name for p in (folder / "images").glob("*.png"))
    imgs = [cv2.imread(str(folder / "images" / n)) for n in names]
    x4 = folder / "images_x4"
    enhanced = None
    if x4.is_dir() and all((x4 / n).exists() for n in names):
        enhanced = [cv2.imread(str(x4 / n)) for n in names]
    v = info.setdefault("viewer", {})
    for k in ("title", "subtitle", "credit"):
        if getattr(a, k) is not None:
            v[k] = getattr(a, k)
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    write_viewer(folder / "viewer.html", v.get("title") or folder.name, imgs, info["columns"], info["rows"],
                 info["direction"], v.get("subtitle", ""), v.get("credit", ""), enhanced)
    print(f"viewer: {folder / 'viewer.html'}" + (" (with AI-enhanced frames)" if enhanced else ""))


if __name__ == "__main__":
    main()
