"""Camera poses for a turntable capture, written as a COLMAP text model.

World frame: z up, object at the origin. Azimuth 0 looks from -y; positive azimuth
moves the camera counter-clockwise seen from above. Elevation is the camera's
height angle above the turntable plane.
"""
import math
import sqlite3
from pathlib import Path

import numpy as np


def look_at(C, up=np.array([0, 0, 1.0])):
    z = -C / np.linalg.norm(C)                      # camera looks at the origin
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                              # image 'down'
    R = np.stack([x, y, z])                         # world -> camera
    return R, -R @ C


def quat(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def pose(azim_deg, elev_deg, dist=4.0):
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    C = dist * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    return look_at(C)


def image_ids(db, names):
    con = sqlite3.connect(str(db))
    ids = dict(con.execute("select name, image_id from images").fetchall())
    con.close()
    return [ids[n] for n in names]


def write_model(out, names, angles, w, h, f, ids=None, model="PINHOLE", dist=4.0):
    """angles: list of (azimuth, elevation) per image, same order as names."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if model == "SIMPLE_RADIAL":
        cam = f"1 SIMPLE_RADIAL {w} {h} {f} {w / 2} {h / 2} 0\n"
    else:
        cam = f"1 PINHOLE {w} {h} {f} {f} {w / 2} {h / 2}\n"
    (out / "cameras.txt").write_text(cam)
    ids = ids or list(range(1, len(names) + 1))
    lines = []
    for iid, name, (az, el) in zip(ids, names, angles):
        R, t = pose(az, el, dist)
        q = quat(R)
        lines.append(f"{iid} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                     f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} 1 {name}\n\n")
    (out / "images.txt").write_text("".join(lines))
    (out / "points3D.txt").write_text("")
    return out


def write_points(out, pts, cols):
    with open(Path(out) / "points3D.txt", "w") as fh:
        for i, (p, c) in enumerate(zip(pts, cols), 1):
            fh.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")
