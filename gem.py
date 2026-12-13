#!/usr/bin/env python3
"""Fetch and process every QuickTime VR movie of the Global Egyptian Museum.

    python gem.py                    download, extract and upscale all objects into work/,
                                     then build the site into docs/
    python gem.py --list             only find the movie links and report
    python gem.py --only 4966 459    just these objects (ids from globalegyptianmuseum.org)
    python gem.py --no-upscale       skip the AI step (fast; original frames only)

It picks up where it stopped: downloaded movies, frames and upscaled frames are kept.
If the movie link of an object can't be found, put a line "<id> <url>" in work/movies.txt.

Needs: numpy, opencv-python, imageio-ffmpeg, torch (see requirements.txt).
"""
import argparse
import html
import json
import re
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

SITE = "https://globalegyptianmuseum.org/"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) quicktimevr-viewer (personal archive of the GEM QTVR movies)"

# The 31 objects listed by result.aspx?attachments=mov (December 2026): id, title, collection, inventory no.
CATALOGUE = [
    (459, "Red polished ceramic with figured decoration", "KMKG-MRAH Brussels", "E.3002"),
    (1633, "Amulet of Harpocrates", "NMI Dublin", "1892:230"),
    (4383, "Wooden Statuettes", "NMGM Liverpool", "M13505-6"),
    (6149, "", "IPEL Lille", "L 0624"),
    (9358, "Shabti", "SAT Florence", "2097"),
    (484, "Portrait of King Menkaure/Mycerinus", "KMKG-MRAH Brussels", "E.3074"),
    (2693, "Kneeling figure", "NMI Dublin", "1954:160"),
    (4390, "Wood figure of servant carrying a lotus jar", "NMGM Liverpool", "M13519"),
    (6794, "", "IPEL Lille", "L 2482"),
    (9562, "Statue of the goddess Isis", "SAT Florence", "313"),
    (767, "Statue of a woman", "KMKG-MRAH Brussels", "E.5335"),
    (2731, "Statue of Senemiah", "NMI Dublin", "E72:105"),
    (4966, "Hippopotamus", "KhM Vienna", "4211"),
    (7467, "Shabti box of Khabekhent", "MAN Madrid", "15222"),
    (10410, "Statuette of a prince", "RPM Hildesheim", "0054"),
    (1028, "Small vase with handles", "KMKG-MRAH Brussels", "E.6354"),
    (4287, "Gold ring", "NMGM Liverpool", "M11437"),
    (5277, "Shabti of Sennedjem", "KhM Vienna", "6614"),
    (7889, "Anepigraphic canopic jar of Hapi", "MAN Madrid", "1976/114/a/1874"),
    (10566, "Terracotta statuette of two actors", "RPM Hildesheim", "0464"),
    (1183, "The vizier Bakenrenef", "KMKG-MRAH Brussels", "E.7049"),
    (4332, "Glass alabastron", "NMGM Liverpool", "M11763"),
    (5489, "Servant grinding corn", "KhM Vienna", "7500"),
    (8651, "Statue of Harsomtusemhat", "MAN Madrid", "2014"),
    (10944, "Statue of Ptah-shepses", "RPM Hildesheim", "2141"),
    (11654, "Funerary mask", "MAL Lisbon", "E 132"),
    (11879, "Statuette of Osiris", "MAL Lisbon", "E 318"),
    (12293, "Block statue of Osoroeris", "APM Amsterdam", "APM 8844"),
    (12446, "Stelaphorous statuette of Amenemheb", "APM Amsterdam", "APM 6290"),
    (12618, "Model of a boat with crew", "APM Amsterdam", "APM 9115"),
    (11719, "Bust of a pharaoh", "MAL Lisbon", "E 196"),
]

# Movie file names, read from each object's page (all 31 checked: present, December 2026).
KNOWN_MOVIES = {
    459: "Bru_3002.mov",
    1633: "dub_1892230.mov",
    4383: "Liv_1305-6.mov",
    6149: "Lil_624.mov",
    9358: "flo_2097-99.mov",
    484: "Bru_3074.mov",
    2693: "Dub_1954-160.mov",
    4390: "Liv_13519.mov",
    6794: "Lil_2482.mov",
    9562: "flo_313-53.mov",
    767: "Bru_5335.mov",
    2731: "Dub_72105.mov",
    4966: "Wen_4211.mov",
    7467: "mad_1522.mov",
    10410: "hil_0054.mov",
    1028: "bru_6354.mov",
    4287: "Liv_11437.mov",
    5277: "Wen_6614.mov",
    7889: "mad_1874.mov",
    10566: "hil_0464.mov",
    1183: "Bru_7049.mov",
    4332: "Liv_11763.mov",
    5489: "Wen_7500.mov",
    8651: "mad_2014.mov",
    10944: "Hil_2141.mov",
    11654: "Lis_132.mov",
    11879: "Lis_318.mov",
    12293: "Ams_8844.mov",
    12446: "Ams_6290.mov",
    12618: "Ams_9115.mov",
    11719: "Lis_196.mov",
}



def get(url, binary=False, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "replace")
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def discover_ids():
    """Object ids on the museum's own 'has a movie' search, to catch changes to the list."""
    ids, page = [], 1
    while page < 20:
        try:
            text = get(f"{SITE}result.aspx?attachments=mov&pag={page}")
        except Exception:
            break
        found = [int(x) for x in re.findall(r"detail\.aspx\?id=(\d+)", text)]
        new = [x for x in dict.fromkeys(found) if x not in ids]
        if not new:
            break
        ids += new
        page += 1
        time.sleep(1)
    return ids


def find_movie_url(oid, catalogue_entry):
    """The movie of an object: from the checked list, else from the object's page,
    where it is linked as javascript:attachment('Name.mov')."""
    if oid in KNOWN_MOVIES:
        return SITE + "attachments/" + urllib.parse.quote(KNOWN_MOVIES[oid]), "known"
    for page in (f"detail.aspx?id={oid}", f"record.aspx?id={oid}"):
        try:
            text = get(SITE + page)
        except Exception:
            continue
        hits = re.findall(r"""attachment\(\s*['"]([^'"]+?\.mov)['"]""", text, flags=re.I) or \
            re.findall(r"""["'(=\s]([^"'()<>\s]*?[\w\-%]+\.mov)\b""", text, flags=re.I)
        for h in hits:
            h = html.unescape(h).strip()
            if "/" in h:
                return urllib.parse.urljoin(SITE + page, h), page
            return SITE + "attachments/" + urllib.parse.quote(h), page
        time.sleep(0.5)
    return None, None


def is_quicktime(data):
    head = data[:64]
    return any(tag in head for tag in (b"moov", b"mdat", b"ftyp", b"wide", b"free", b"skip", b"pnot"))


def meta_for(oid, year=""):
    """Title, subtitle and links for an object of the catalogue."""
    c = CATALOGUE_BY_ID.get(oid, (oid, "", "", ""))
    title = c[1] or (f"Object {c[3]}" if c[3] else f"Object {oid}")
    return {"title": title, "collection": c[2], "inventory": c[3],
            "subtitle": " ".join(x for x in (c[2], c[3]) if x),
            "record_url": f"{SITE}detail.aspx?id={oid}", "source": "Global Egyptian Museum",
            "gem_id": oid}


CATALOGUE_BY_ID = {c[0]: c for c in CATALOGUE}
ID_BY_STEM = {Path(v).stem.lower(): k for k, v in KNOWN_MOVIES.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--only", type=int, nargs="*", help="object ids to do")
    ap.add_argument("--list", action="store_true", help="only find the movie links and report")
    ap.add_argument("--no-upscale", action="store_true")
    ap.add_argument("--no-site", action="store_true", help="don't rebuild docs/ at the end")
    ap.add_argument("--denoise", type=float, default=0.5)
    ap.add_argument("--redo", action="store_true", help="extract frames again (keeps downloads)")
    a = ap.parse_args()

    from extract import extract

    root = Path(a.work)
    (root / "movies").mkdir(parents=True, exist_ok=True)
    print("checking the museum's list of objects with movies ...")
    live = discover_ids()
    ids = list(dict.fromkeys([c[0] for c in CATALOGUE] + live))
    if live:
        extra = [i for i in live if i not in CATALOGUE_BY_ID]
        gone = [i for i in CATALOGUE_BY_ID if i not in live]
        print(f"  site lists {len(live)} objects" + (f"; new: {extra}" if extra else "")
              + (f"; no longer listed: {gone}" if gone else ""))
    else:
        print(f"  could not read the list from the site; using the built-in list of {len(CATALOGUE)}")
    if a.only:
        ids = [i for i in ids if i in a.only]

    overrides = {}
    mfile = root / "movies.txt"
    if mfile.exists():
        for line in mfile.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                overrides[int(parts[0])] = parts[1]
    state_file = root / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}

    net = device = None
    done, problems = [], []
    for n, oid in enumerate(ids, 1):
        meta = meta_for(oid)
        st = state.setdefault(str(oid), {})
        print(f"\n[{n}/{len(ids)}] {meta['title']} ({meta['subtitle']}, id {oid})")
        try:
            url = overrides.get(oid) or st.get("url")
            if not url:
                url, how = find_movie_url(oid, CATALOGUE_BY_ID.get(oid))
                if url and how != "known":
                    print(f"  movie found on {how}: {url}")
                    time.sleep(1)
            if not url:
                raise RuntimeError("no movie link found on the object's page (add it to work/movies.txt)")
            st["url"] = url
            mov = root / "movies" / Path(urllib.parse.urlparse(url).path).name
            if a.list:
                print(f"  {url}")
                continue
            if not mov.exists():
                data = get(url, binary=True)
                if not is_quicktime(data):
                    raise RuntimeError(f"the link did not give a QuickTime movie ({len(data)} bytes)")
                mov.write_bytes(data)
                print(f"  downloaded {len(data) / 1e6:.1f} MB")
                time.sleep(1)
            folder = root / mov.stem
            meta["movie_url"] = url
            if a.redo or not (folder / "info.json").exists() or not (folder / "images").is_dir():
                extract(mov, root, meta=meta, log=lambda m: print("  " + m.strip()))
            else:                                   # refresh the metadata only
                from extract import read_created
                info = json.loads((folder / "info.json").read_text())
                info["meta"] = {**info.get("meta", {}), **meta}
                info.setdefault("movie", mov.name)
                if not info.get("created"):
                    info["created"] = read_created(mov)
                (folder / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
            if not a.no_upscale:
                names = sorted(p.name for p in (folder / "images").glob("*.png"))
                todo = [x for x in names if not (folder / "images_x4" / x).exists()]
                if todo:
                    if net is None:
                        from upscale import load_model, pick_device
                        device = pick_device()
                        net = load_model("general", a.denoise, Path(__file__).with_name("weights")).to(device)
                        print(f"  (upscaler running on {device})")
                    from upscale import upscale_folder
                    t0 = time.time()
                    upscale_folder(folder, net, device, log=lambda m: None)
                    print(f"  upscaled {len(todo)} frames in {time.time() - t0:.0f} s")
            st.update(ok=True, slug=mov.stem, problem=None)
            done.append(oid)
        except (Exception, SystemExit) as e:
            msg = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
            print(f"  PROBLEM: {msg}")
            if not isinstance(e, (RuntimeError, SystemExit)):
                traceback.print_exc(limit=2)
            st.update(ok=False, problem=msg)
            problems.append((oid, meta["title"], msg))
        state_file.write_text(json.dumps(state, indent=2))

    if a.list:
        return
    print(f"\n{len(done)} of {len(ids)} objects ready in {root}/")
    for oid, title, msg in problems:
        print(f"  not done: {oid} {title}: {msg}")
    if not a.no_site:
        from build_site import build
        build(root, Path(a.docs))


if __name__ == "__main__":
    main()
