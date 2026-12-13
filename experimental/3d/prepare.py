#!/usr/bin/env python3
"""Turn a QuickTime VR object movie into input for 3D / Gaussian-splat tools.

    python experimental/3d/prepare.py work/movies/Wen_4211.mov --out experimental/3d/out

Output folder:
    images/          the frames as PNG (black background kept)
    masked/          the same frames with a transparent background
    sparse/0/        a COLMAP model: turntable camera poses plus a starting point cloud
    points.ply       the starting point cloud (a coloured "visual hull") to look at
    viewer.html      a simple drag-to-turn viewer of the original frames
    info.json        what was read and assumed

Needs: numpy, opencv-python, and ffmpeg (on PATH, or `pip install imageio-ffmpeg`).
"""
import argparse
import json
import re
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import turntable as T
from viewer import write_viewer


# ---------------------------------------------------------------- movie header

def read_navg(path):
    """Columns, rows and pan/tilt ranges from the QTVR 1.0 'NAVG' atom, if present."""
    data = Path(path).read_bytes()
    i = data.find(b"NAVG")
    if i < 0:
        return None
    d = data[i + 4:i + 4 + 48]
    version, cols, rows, _, loop, fdur, mtype, _ = struct.unpack(">8H", d[:16])
    raw = struct.unpack(">7I", d[16:44])

    def num(v):                                   # IEEE float if sensible, else 16.16 fixed point
        f = struct.unpack(">f", struct.pack(">I", v))[0]
        return f if (v == 0 or 1e-3 < abs(f) < 1e4) else v / 65536.0
    fov, start_h, end_h, end_v, start_v, init_h, init_v = (num(v) for v in raw)
    return {"version": version, "columns": cols, "rows": rows, "loop_size": loop,
            "field_of_view": fov, "start_hpan": start_h, "end_hpan": end_h,
            "start_vpan": start_v, "end_vpan": end_v}


def read_created(path):
    """Creation date stored in the movie header ('mvhd'), as YYYY-MM-DD, or None."""
    import datetime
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


def make_mask(img, thr):
    m = (img.max(axis=2) > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):                         # drop specks
        if stats[k, cv2.CC_STAT_AREA] > 0.01 * m.size:
            keep[lab == k] = 255
    flood = keep.copy()                           # fill holes
    cv2.floodFill(flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    return keep | cv2.bitwise_not(flood)


def frame_times(movie):
    """Display time of every stored frame, and the movie's duration (seconds)."""
    r = subprocess.run([ffmpeg_exe(), "-i", str(movie), "-fps_mode", "passthrough", "-vf", "showinfo",
                        "-f", "null", "-"], capture_output=True, text=True)
    if r.returncode != 0:        # older ffmpeg
        r = subprocess.run([ffmpeg_exe(), "-i", str(movie), "-vsync", "0", "-vf", "showinfo",
                            "-f", "null", "-"], capture_output=True, text=True)
    times = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", r.stderr or "")]
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", r.stderr or "")
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    return times, dur


def spread_by_time(movie, frames, n):
    """n views from frames a movie shows for different lengths of time: for each view,
    the frame on screen in the middle of its time slot."""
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


# ---------------------------------------------------------------- visual hull

def project(P, R, t, f, w, h):
    c = P @ R.T + t
    z = c[:, 2]
    return f * c[:, 0] / z + w / 2, f * c[:, 1] / z + h / 2, z


def visual_hull(masks, imgs, angles, f, dist, res, slack):
    h, w = masks[0].shape
    half = 1.15 * dist * max(w, h) / 2 / f        # box that fills the view at the object
    g = np.linspace(-half, half, res, dtype=np.float32)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    outside = np.zeros(len(P), np.int16)
    poses = [T.pose(az, el, dist) for az, el in angles]
    for (R, t), m in zip(poses, masks):
        u, v, _ = project(P, R, t, f, w, h)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        hit = np.zeros(len(P), bool)
        hit[inside] = m[vi[inside], ui[inside]] > 0
        outside += ~hit
    occ = (outside <= slack).reshape(res, res, res)
    if not occ.any():
        return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    # surface voxels and outward normals
    occf = occ.astype(np.float32)
    nb = sum(np.roll(occf, s, a) for a in range(3) for s in (-1, 1))
    surf = occ & (nb < 6)
    sm = cv2.GaussianBlur(occf.reshape(res, -1), (0, 0), 1.2).reshape(res, res, res)
    gx, gy, gz = np.gradient(sm)
    idx = np.nonzero(surf)
    pts = P.reshape(res, res, res, 3)[idx]
    nrm = -np.stack([gx[idx], gy[idx], gz[idx]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    # colour: average over the views that face the surface
    col = np.zeros((len(pts), 3)); wsum = np.zeros(len(pts))
    for (R, t), img in zip(poses, imgs):
        C = -R.T @ t
        view = C - pts
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        wt = np.clip((nrm * view).sum(1), 0, None) ** 2
        u, v, _ = project(pts, R, t, f, w, h)
        ui = np.clip(np.round(u).astype(int), 0, w - 1)
        vi = np.clip(np.round(v).astype(int), 0, h - 1)
        col += wt[:, None] * img[vi, ui, ::-1]
        wsum += wt
    col = col / np.maximum(wsum, 1e-6)[:, None]
    return pts, col, float(occ.mean())


def write_ply(path, pts, cols):
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(pts))
        fh.write("property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(pts, cols):
            fh.write("%.5f %.5f %.5f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))


# ---------------------------------------------------------------- viewer

# ---------------------------------------------------------------- main

def background_info(frames):
    """How dark and even the border of the frames is: a clean black background gives ~0."""
    # top edge and the upper part of the sides: a plinth or turntable often touches the bottom
    def edge(f):
        h = int(f.shape[0] * 0.6)
        return np.concatenate([f[:4].reshape(-1, 3), f[:h, :4].reshape(-1, 3), f[:h, -4:].reshape(-1, 3)])
    b = np.concatenate([edge(f) for f in frames[::3]])
    level = float(np.median(b.max(1)))
    dark = float((b.max(1) <= 12).mean())
    return {"border_median": level, "border_dark_share": round(dark, 3), "black": dark > 0.9}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("movie")
    ap.add_argument("--out", default="out")
    ap.add_argument("--columns", type=int, help="views per turn (default: from the movie)")
    ap.add_argument("--rows", type=int, help="number of camera heights (default: from the movie)")
    ap.add_argument("--elev", type=float, default=5.0,
                    help="camera height in degrees for a one-row movie (default 5)")
    ap.add_argument("--elev-range", type=float, nargs=2, metavar=("TOP", "BOTTOM"),
                    help="camera heights of the first and last row, for multi-row movies")
    ap.add_argument("--direction", type=int, choices=(1, -1), default=1,
                    help="1: object turns clockwise seen from above (camera orbits counter-clockwise)")
    ap.add_argument("--focal", type=float, default=1000,
                    help="focal length in pixels at the original size (default 1000; barely matters)")
    ap.add_argument("--upscale", type=float, default=1.0, help="enlarge frames, e.g. 2 (adds no detail)")
    ap.add_argument("--threshold", type=int, default=12, help="background brightness cut-off (0-255)")
    ap.add_argument("--title", help="viewer title (default: the movie's name)")
    ap.add_argument("--subtitle", default="", help="viewer subtitle, e.g. object and collection")
    ap.add_argument("--credit", default="Frames: QuickTime VR object movie",
                    help="small credit line in the viewer")
    ap.add_argument("--viewer-only", action="store_true",
                    help="only frames and viewer: skip masks, camera poses and point cloud")
    ap.add_argument("--hull-res", type=int, default=128)
    ap.add_argument("--hull-slack", type=int, default=2,
                    help="views a point may fall outside the outline and still count (default 2)")
    a = ap.parse_args(argv)

    movie = Path(a.movie)
    name = movie.stem
    out = Path(a.out) / name
    if out.exists():
        shutil.rmtree(out)
    for sub in (("images",) if a.viewer_only else ("images", "masked", "sparse/0")):
        (out / sub).mkdir(parents=True)

    navg = read_navg(movie) or {}
    if not navg:
        print("  note: no QuickTime VR object header; treating every frame as one view of a full turn")
    cols = a.columns or navg.get("columns") or 0
    rows = a.rows or navg.get("rows") or 1
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(movie, tmp)
        if cols and len(frames) < cols * rows:
            timed = spread_by_time(movie, frames, cols * rows)
            if len(timed) == cols * rows:
                print(f"  note: the movie stores {len(frames)} frames for {cols * rows} views "
                      f"(some shown longer); sampled its timeline to get all {cols * rows}")
                frames = timed
    if not cols:
        cols = len(frames) // rows
    need = cols * rows
    print(f"{name}: {len(frames)} frames, {cols} columns x {rows} rows, "
          f"{frames[0].shape[1]}x{frames[0].shape[0]} px")
    if not frames:
        raise SystemExit(f"{name}: no frames could be read from the movie")
    if len(frames) < need:
        if a.columns or a.rows:
            raise SystemExit(f"Only {len(frames)} frames, expected {need}. Check --columns/--rows.")
        # the header promises more views than the movie holds: use what is there, over a full turn
        old = f"{cols} x {rows}"
        cols = len(frames) // rows if rows > 1 and len(frames) % rows == 0 else len(frames)
        rows = 1 if cols == len(frames) else rows
        need = cols * rows
        print(f"  note: the header says {old} views but the movie has {len(frames)} frames; "
              f"using {cols} x {rows}")
    if len(frames) > need:
        print(f"  note: using the first {need} of {len(frames)} frames")
        frames = frames[:need]

    span = 360.0
    if navg and abs(navg.get("end_hpan", 0) - navg.get("start_hpan", 0)) > 1:
        span = abs(navg["end_hpan"] - navg["start_hpan"])
    step = span / cols if abs(span - 360) < 1 else span / max(1, cols - 1)
    if rows == 1:
        elevs = [a.elev]
    elif a.elev_range:
        elevs = list(np.linspace(a.elev_range[0], a.elev_range[1], rows))
    elif navg and abs(navg.get("start_vpan", 0) - navg.get("end_vpan", 0)) > 1:
        elevs = list(np.linspace(navg["start_vpan"], navg["end_vpan"], rows))
    else:
        elevs = list(np.linspace(30, -10, rows))
        print("  note: tilt range unknown, assuming 30 to -10 degrees; set --elev-range")

    s = a.upscale
    names, angles, imgs, masks = [], [], [], []
    for k, img in enumerate(frames):
        r, c = divmod(k, cols)
        if s != 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
        fn = f"r{r + 1:02d}_c{c + 1:03d}.png"
        cv2.imwrite(str(out / "images" / fn), img)
        m = None
        if not a.viewer_only:
            m = make_mask(img, a.threshold)
            cv2.imwrite(str(out / "masked" / fn), np.dstack([img, m]))
        names.append(fn); angles.append((a.direction * step * c, elevs[r])); imgs.append(img); masks.append(m)

    h, w = imgs[0].shape[:2]
    f = a.focal * s
    dist = 4.0
    bg = background_info(imgs)
    print(f"  background: {'clean black' if bg['black'] else 'not plain black'} "
          f"({bg['border_dark_share']:.0%} of the border is dark)")
    info = {"movie": movie.name, "created": read_created(movie), "navg": navg, "is_object_movie": bool(navg), "frames_in_movie": len(frames),
            "columns": cols, "rows": rows, "step_deg": step,
            "elevations_deg": elevs, "direction": a.direction, "focal_px": f, "size": [w, h],
            "upscale": s, "camera_distance": dist, "background": bg,
            "viewer": {"title": a.title or name, "subtitle": a.subtitle, "credit": a.credit}}
    if a.viewer_only:
        write_viewer(out / "viewer.html", a.title or name, imgs, cols, rows, a.direction,
                     subtitle=a.subtitle, credit=a.credit)
        (out / "info.json").write_text(json.dumps(info, indent=2))
        print(f"  done: {out}")
        return info
    T.write_model(out / "sparse/0", names, angles, w, h, f, dist=dist)

    pts, col, fill = visual_hull(masks, imgs, angles, f, dist, a.hull_res, a.hull_slack)
    if len(pts) > 200000:
        sel = np.random.default_rng(0).choice(len(pts), 200000, replace=False)
        pts, col = pts[sel], col[sel]
    T.write_points(out / "sparse/0", pts, col)
    write_ply(out / "points.ply", pts, col.astype(int))
    print(f"  starting point cloud: {len(pts)} surface points (hull fills {fill:.1%} of its box)")
    if len(pts) < 500:
        print("  warning: the outline carving left almost nothing. The camera guesses "
              "(--direction, --elev) are probably wrong for this movie.")

    write_viewer(out / "viewer.html", a.title or name, imgs, cols, rows, a.direction,
                 subtitle=a.subtitle, credit=a.credit)
    info["hull_points"] = len(pts)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"  done: {out}")
    return info


if __name__ == "__main__":
    main()
