#!/usr/bin/env python3
"""Extract the views of a QuickTime VR object movie as still frames.

    python extract.py Wen_4211.mov                 -> work/Wen_4211/images/*.png + info.json
    python extract.py movie.mov --title "Hippopotamus" --subtitle "KhM Vienna 4211"

A QuickTime VR object movie is a turntable recording: the object turns in fixed steps
in front of a fixed camera. Its 'NAVG' header says how many views per turn (columns)
and how many camera heights (rows) there are; this script reads that, extracts every
view in order, and records what it found in info.json.

Needs: numpy, opencv-python, and ffmpeg (on PATH, or `pip install imageio-ffmpeg`).
"""
import argparse
import datetime
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- movie header

def read_navg(path):
    """Columns, rows and pan/tilt ranges from the QTVR 1.0 'NAVG' atom, or None."""
    data = Path(path).read_bytes()
    i = data.find(b"NAVG")
    if i < 0:
        return None
    d = data[i + 4:i + 4 + 48]
    version, cols, rows, _, loop, fdur, mtype, _ = struct.unpack(">8H", d[:16])
    raw = struct.unpack(">7I", d[16:44])

    def num(v):                     # IEEE float if sensible, else 16.16 fixed point
        f = struct.unpack(">f", struct.pack(">I", v))[0]
        return f if (v == 0 or 1e-3 < abs(f) < 1e4) else v / 65536.0
    fov, start_h, end_h, end_v, start_v, init_h, init_v = (num(v) for v in raw)
    return {"version": version, "columns": cols, "rows": rows, "loop_size": loop,
            "field_of_view": fov, "start_hpan": start_h, "end_hpan": end_h,
            "start_vpan": start_v, "end_vpan": end_v}


def read_created(path):
    """Creation date stored in the movie header ('mvhd'), as YYYY-MM-DD, or None."""
    data = Path(path).read_bytes()
    i = data.find(b"mvhd")
    if i < 0:
        return None
    version = data[i + 4]
    secs = (struct.unpack(">Q", data[i + 8:i + 16])[0] if version == 1
            else struct.unpack(">I", data[i + 8:i + 12])[0])
    if secs == 0:
        return None
    d = datetime.datetime(1904, 1, 1) + datetime.timedelta(seconds=secs)
    return d.date().isoformat() if 1985 < d.year < 2030 else None


# ---------------------------------------------------------------- frames

def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Install it with:  pip install imageio-ffmpeg")


def extract_frames(movie, tmp):
    """Every stored frame, none dropped or repeated. Newer ffmpeg (7.1+) only knows
    -fps_mode passthrough; older versions only -vsync 0."""
    exe, out = ffmpeg_exe(), str(Path(tmp) / "f_%04d.png")
    err = ""
    for opt in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
        for f in Path(tmp).glob("f_*.png"):
            f.unlink()
        r = subprocess.run([exe, "-v", "error", "-i", str(movie), *opt, out],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return [cv2.imread(str(p)) for p in sorted(Path(tmp).glob("f_*.png"))]
        err = (r.stderr or "").strip().splitlines()
        err = err[-1] if err else f"ffmpeg exit code {r.returncode}"
    raise SystemExit(f"ffmpeg could not read the movie: {err}")


def frame_times(movie):
    """Display time of every stored frame, and the movie's duration (seconds)."""
    r = subprocess.run([ffmpeg_exe(), "-i", str(movie), "-fps_mode", "passthrough", "-vf", "showinfo",
                        "-f", "null", "-"], capture_output=True, text=True)
    if r.returncode != 0:          # older ffmpeg
        r = subprocess.run([ffmpeg_exe(), "-i", str(movie), "-vsync", "0", "-vf", "showinfo",
                            "-f", "null", "-"], capture_output=True, text=True)
    times = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", r.stderr or "")]
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", r.stderr or "")
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    return times, dur


def spread_by_time(movie, frames, n):
    """n views from a movie that stores some views once but shows them longer:
    for each view, the frame on screen in the middle of its time slot."""
    times, dur = frame_times(movie)
    if len(times) != len(frames) or dur <= 0:
        return []
    out, j = [], 0
    for k in range(n):
        t = (k + 0.5) * dur / n
        while j + 1 < len(times) and times[j + 1] <= t:
            j += 1
        out.append(frames[j])
    return out


def drop_repeats(frames, tol=0.5):
    """Remove frames identical to the one before (movies often end with a copy of their
    last view, shown for a split second), and a last frame that equals the first."""
    keep = [frames[0]]
    for f in frames[1:]:
        if f.shape != keep[-1].shape or np.abs(f.astype(np.int16) - keep[-1]).mean() > tol:
            keep.append(f)
    if len(keep) > 2 and np.abs(keep[-1].astype(np.int16) - keep[0]).mean() <= tol:
        keep.pop()
    return keep


def frame_hash(img):
    import hashlib
    return hashlib.md5(img.tobytes()).hexdigest()


def background_info(frames):
    """How dark the top edge and upper sides are: a clean black background gives ~100%.
    (Only matters for 3D experiments; the viewer works on any background.)"""
    def edge(f):
        h = int(f.shape[0] * 0.6)
        return np.concatenate([f[:4].reshape(-1, 3), f[:h, :4].reshape(-1, 3), f[:h, -4:].reshape(-1, 3)])
    b = np.concatenate([edge(f) for f in frames[::3]])
    dark = float((b.max(1) <= 12).mean())
    return {"border_dark_share": round(dark, 3), "black": dark > 0.9}


# ---------------------------------------------------------------- main

def extract(movie, out_root="work", columns=None, rows=None, direction=1, meta=None, log=print):
    """Write out_root/<movie name>/images/rRR_cCCC.png and info.json. Returns info."""
    movie = Path(movie)
    name = movie.stem
    out = Path(out_root) / name
    old_hash = {}                                   # content of the previous extraction
    if (out / "images").exists():
        for p in sorted((out / "images").glob("*.png")):
            img = cv2.imread(str(p))
            if img is not None:
                old_hash.setdefault(frame_hash(img), p.name)
        shutil.rmtree(out / "images")
    (out / "images").mkdir(parents=True)

    user_set = bool(columns or rows)
    navg = read_navg(movie) or {}
    if not navg:
        log("  note: no QuickTime VR object header; treating every frame as one view of a full turn")
    cols = columns or navg.get("columns") or 0
    rows = rows or navg.get("rows") or 1
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(movie, tmp)
    if not frames:
        raise SystemExit(f"{name}: no frames could be read from the movie")
    repeats = 0
    if rows == 1 and not user_set:
        uniq = drop_repeats(frames)
        repeats = len(frames) - len(uniq)
        if repeats:
            log(f"  note: dropped {repeats} repeated frame{'s' if repeats > 1 else ''}; "
                f"{len(uniq)} distinct views over the full turn")
        frames, cols = uniq, len(uniq)
    elif cols and len(frames) < cols * rows:
        timed = spread_by_time(movie, frames, cols * rows)
        if len(timed) == cols * rows:
            log(f"  note: the movie stores {len(frames)} frames for {cols * rows} views "
                f"(some shown longer); took the frame on screen for each view")
            frames = timed
    if not cols:
        cols = len(frames) // rows
    need = cols * rows
    log(f"{name}: {len(frames)} frames, {cols} columns x {rows} rows, "
        f"{frames[0].shape[1]}x{frames[0].shape[0]} px")
    if len(frames) < need:
        if user_set:
            raise SystemExit(f"Only {len(frames)} frames, expected {need}. Check --columns/--rows.")
        old = f"{cols} x {rows}"
        cols = len(frames) // rows if rows > 1 and len(frames) % rows == 0 else len(frames)
        rows = 1 if cols == len(frames) else rows
        need = cols * rows
        log(f"  note: the header says {old} views but the movie has {len(frames)} frames; using {cols} x {rows}")
    if len(frames) > need:
        log(f"  note: using the first {need} of {len(frames)} frames")
        frames = frames[:need]

    new_names = []
    for k, img in enumerate(frames):
        r, c = divmod(k, cols)
        fn = f"r{r + 1:02d}_c{c + 1:03d}.png"
        cv2.imwrite(str(out / "images" / fn), img)
        new_names.append((fn, frame_hash(img)))
    x4 = out / "images_x4"
    if x4.is_dir():                                 # keep upscaled frames whose source is unchanged
        tmp = out / "images_x4.new"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        reused = 0
        for fn, h in new_names:
            src = x4 / old_hash[h] if h in old_hash else None
            if src is not None and src.exists():
                shutil.copy(src, tmp / fn)          # fresh timestamp: the site rebuilds it
                reused += 1
        shutil.rmtree(x4)
        tmp.rename(x4)
        if reused < len(new_names):
            log(f"  {len(new_names) - reused} frames need upscaling again")
    h, w = frames[0].shape[:2]
    info = {"movie": movie.name, "created": read_created(movie), "navg": navg,
            "is_object_movie": bool(navg), "frames": len(frames), "repeats_dropped": repeats,
            "columns": cols, "rows": rows, "direction": direction, "size": [w, h],
            "background": background_info(frames), "meta": meta or {}}
    old_info = out / "info.json"
    if old_info.exists():                       # keep metadata added earlier by hand
        try:
            prev = json.loads(old_info.read_text()).get("meta") or {}
            info["meta"] = {**prev, **info["meta"]}
        except Exception:
            pass
    old_info.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie")
    ap.add_argument("--out", default="work", help="work folder (default: work)")
    ap.add_argument("--columns", type=int, help="views per turn (default: from the movie)")
    ap.add_argument("--rows", type=int, help="number of camera heights (default: from the movie)")
    ap.add_argument("--direction", type=int, choices=(1, -1), default=1,
                    help="-1 if dragging turns the object the wrong way")
    ap.add_argument("--title", help="object title for the site")
    ap.add_argument("--subtitle", help="e.g. collection and inventory number")
    a = ap.parse_args(argv)
    meta = {k: v for k, v in (("title", a.title), ("subtitle", a.subtitle)) if v}
    info = extract(a.movie, a.out, a.columns, a.rows, a.direction, meta)
    print(f"  done: {Path(a.out) / Path(a.movie).stem}")
    return info


if __name__ == "__main__":
    main()
