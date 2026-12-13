#!/usr/bin/env python3
"""Build the static website (for GitHub Pages) from the work folder.

    python build_site.py                      work/ -> docs/
    python build_site.py --work ../qtvr-to-3d/museum

Every object folder in work/ (made by extract.py or gem.py) becomes docs/objects/<name>/
with its own page and the frames as separate JPEG files; docs/index.html lists them all.
The texts come from site/texts/*.md and the settings from site/site.json: edit those,
not the files in docs/, which are rebuilt each time.

Needs: opencv-python.
"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
SITE = HERE / "site"


# ---------------------------------------------------------------- tiny markdown

def inline(text):
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
               lambda m: f'<a href="{html.escape(m[2])}">{m[1]}</a>', t)
    return t


def markdown(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return "\n".join(f"<p>{inline(' '.join(p.split()))}</p>" for p in paras)


def contact_phrase(cfg):
    c = (cfg.get("contact") or "").strip()
    repo = (cfg.get("repository") or "").strip().rstrip("/")
    if c.startswith("http"):
        return f"[contact me]({c})"
    if "@" in c:
        return f"email me at [{c}](mailto:{c})"
    if repo:
        return f"[open an issue on GitHub]({repo}/issues)"
    return "contact me through this project's GitHub page"


# ---------------------------------------------------------------- objects

def object_meta(folder, info):
    meta = dict(info.get("meta") or {})
    if not meta.get("title"):
        try:                                        # objects of the Global Egyptian Museum
            from gem import ID_BY_STEM, meta_for
            oid = ID_BY_STEM.get(folder.name.lower())
            if oid:
                meta = {**meta_for(oid), **meta}
        except Exception:
            pass
    old = info.get("viewer") or {}                  # folders made by the earlier qtvr-to-3d scripts
    meta.setdefault("title", old.get("title") or folder.name)
    meta.setdefault("subtitle", (old.get("subtitle") or "").split(" · ")[0])
    return meta


def write_jpeg(src, dst, quality, max_width=None):
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return False
    img = cv2.imread(str(src))
    if max_width and img.shape[1] > max_width:
        h = round(img.shape[0] * max_width / img.shape[1])
        img = cv2.resize(img, (max_width, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    return True


def build_object(folder, info, docs, cfg, robots):
    meta = object_meta(folder, info)
    slug = folder.name
    out = docs / "objects" / slug
    names = sorted(p.name for p in (folder / "images").glob("*.png"))
    if not names:
        raise RuntimeError("no frames")
    sets = {}
    (out / "original").mkdir(parents=True, exist_ok=True)
    sets["original"] = []
    for k, n in enumerate(names, 1):
        write_jpeg(folder / "images" / n, out / "original" / f"{k:03d}.jpg", cfg["original_quality"])
        sets["original"].append(f"original/{k:03d}.jpg")
    x4 = folder / "images_x4"
    enhanced = x4.is_dir() and all((x4 / n).exists() for n in names)
    if enhanced:
        (out / "enhanced").mkdir(exist_ok=True)
        sets["enhanced"] = []
        for k, n in enumerate(names, 1):
            write_jpeg(x4 / n, out / "enhanced" / f"{k:03d}.jpg", cfg["enhanced_quality"], cfg["enhanced_width"])
            sets["enhanced"].append(f"enhanced/{k:03d}.jpg")
    elif (out / "enhanced").exists():
        shutil.rmtree(out / "enhanced")
    for sub in ("original", "enhanced"):           # frames left over from an earlier, longer version
        if (out / sub).is_dir():
            keep = {Path(x).name for x in sets.get(sub, [])}
            for f in (out / sub).glob("*.jpg"):
                if f.name not in keep:
                    f.unlink()
    first = (x4 / names[0]) if enhanced else (folder / "images" / names[0])
    write_jpeg(first, out / "thumb.jpg", 84, 480)

    w, h = info["size"]
    config = {"cols": info["columns"], "rows": info["rows"], "dir": info.get("direction", 1),
              "w": w, "h": h, "sets": sets}
    e = html.escape
    year = (info.get("created") or "")[:4]
    facts = []
    if meta.get("collection"):
        facts.append(("Collection", e(meta["collection"])))
    if meta.get("inventory"):
        facts.append(("Inventory no.", e(meta["inventory"])))
    step = 360 / info["columns"]
    n_frames = info["columns"] * info["rows"]
    step_txt = f"{step:g}°" if abs(step - round(step)) < 0.05 else f"{step:.1f}°"
    facts.append(("Frames", f"{n_frames}, one every {step_txt}"
                  + (f" at {info['rows']} camera heights" if info["rows"] > 1 else "")))
    movie = e(info.get("movie", ""))
    if meta.get("movie_url"):
        movie = f'<a href="{e(meta["movie_url"])}">{movie}</a>'
    facts.append(("Original movie", movie + (f" ({e(info['created'])})" if info.get("created") else "")))
    if meta.get("record_url"):
        facts.append(("Record", f'<a href="{e(meta["record_url"])}">{e(meta.get("source") or "source")} ↗</a>'))
    facts_html = "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in facts)
    notes = ""
    if enhanced:
        notes = ("<p>Shown <strong>AI-enhanced</strong> by default: the frames are enlarged with Real-ESRGAN, "
                 "which can invent fine detail. The button at the bottom switches to the original frames.</p>")
    holder = meta.get("collection") or "the collection concerned"
    rights = (f"Images © {e(holder)}. Shown non-commercially so the object can be seen again; "
              f"removed on request ({inline(contact_phrase(cfg))}).")
    page = (SITE / "object.html").read_text()
    for k, v in {"title": e(meta["title"]), "site_title": e(cfg["title"]), "robots": robots,
                 "subtitle": e(meta.get("subtitle", "")), "facts": facts_html, "notes": notes,
                 "rights": rights, "config": json.dumps(config)}.items():
        page = page.replace("{{" + k + "}}", v)
    (out / "index.html").write_text(page)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    return {"slug": slug, "meta": meta, "enhanced": enhanced, "year": year, "size": size,
            "views": info["columns"], "rows": info["rows"]}


def build(work, docs, log=print):
    work, docs = Path(work), Path(docs)
    cfg = json.loads((SITE / "site.json").read_text())
    docs.mkdir(parents=True, exist_ok=True)
    for f in ("viewer.js", "viewer.css"):
        shutil.copy(SITE / f, docs / f)
    (docs / ".nojekyll").write_text("")
    robots = '<meta name="robots" content="noindex, nofollow">' if cfg.get("noindex") else ""
    if cfg.get("noindex"):
        (docs / "robots.txt").write_text("User-agent: *\nDisallow: /\n")
    elif (docs / "robots.txt").exists():
        (docs / "robots.txt").unlink()

    objects, problems = [], []
    folders = sorted(p.parent for p in work.glob("*/info.json"))
    log(f"building the site from {len(folders)} objects in {work}/ ...")
    for folder in folders:
        try:
            info = json.loads((folder / "info.json").read_text())
            objects.append(build_object(folder, info, docs, cfg, robots))
        except Exception as ex:
            problems.append((folder.name, str(ex)))
    keep = {o["slug"] for o in objects}            # drop pages of objects no longer in work/
    if (docs / "objects").is_dir():
        for d in (docs / "objects").iterdir():
            if d.is_dir() and d.name not in keep:
                shutil.rmtree(d)

    objects.sort(key=lambda o: (o["meta"].get("collection", ""), o["meta"].get("title", "")))
    e = html.escape
    cards = []
    for o in objects:
        m = o["meta"]
        links = [f'<a href="objects/{e(o["slug"])}/index.html">View</a>']
        if m.get("record_url"):
            links.append(f'<a href="{e(m["record_url"])}">Museum record ↗</a>')
        cards.append(
            f'<div class="card"><a class="open" href="objects/{e(o["slug"])}/index.html">'
            f'<div class="pic"><img src="objects/{e(o["slug"])}/thumb.jpg" alt="{e(m["title"])}" loading="lazy"></div>'
            f'<div class="txt"><div class="t">{e(m["title"])}</div><div class="s">{e(m.get("subtitle", ""))}</div></div></a>'
            f'<div class="links">{"".join(links)}</div></div>')
    texts = {k: (SITE / "texts" / f"{k}.md").read_text() for k in ("intro", "notice", "footer")}
    contact = contact_phrase(cfg)
    repo = (cfg.get("repository") or "").strip()
    texts["notice"] = texts["notice"].replace("{{contact}}", contact)
    texts["footer"] = texts["footer"].replace("{{source}}", f"Source code: [{repo}]({repo})." if repo else "")
    page = (SITE / "index.html").read_text()
    for k, v in {"site_title": e(cfg["title"]), "robots": robots, "intro": markdown(texts["intro"]),
                 "notice": markdown(texts["notice"]), "footer": markdown(texts["footer"]),
                 "cards": "\n".join(cards)}.items():
        page = page.replace("{{" + k + "}}", v)
    (docs / "index.html").write_text(page)

    total = sum(f.stat().st_size for f in docs.rglob("*") if f.is_file())
    log(f"site: {len(objects)} objects, {total / 1e6:.0f} MB in {docs}/ "
        f"(GitHub Pages allows 1 GB). Open {docs / 'index.html'} to check it.")
    for name, msg in problems:
        log(f"  skipped {name}: {msg}")
    return objects


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--docs", default="docs")
    a = ap.parse_args()
    build(a.work, a.docs)


if __name__ == "__main__":
    main()
