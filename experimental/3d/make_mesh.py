#!/usr/bin/env python3
"""Solid textured mesh from a prepared turntable folder (run prepare.py first).

    python make_mesh.py out/Wen_4211          -> out/Wen_4211/mesh/

The shape is carved from the outlines in every frame (a "visual hull"), the plinth is
cut off, and the surface is painted from the photos that look at it most directly.
Output: model.glb (opens in Blender with its material and texture), model.obj/.mtl,
texture.png, and preview.png.

Limits: hollows that no outline shows (e.g. the inside of a curled arm) get filled in,
and surfaces no frame sees (the underside) are coloured from their neighbours.

Needs: numpy, opencv-python, scikit-image, scipy, trimesh, xatlas, fast-simplification, pillow.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage
from skimage import measure

import turntable as T
from prepare import make_mask, project


def load(folder):
    info = json.loads((folder / "info.json").read_text())
    names = sorted(p.name for p in (folder / "images").glob("*.png"))
    cols, rows = info["columns"], info["rows"]
    imgs, angles = [], []
    for k, n in enumerate(names):
        r, c = divmod(k, cols)
        imgs.append(cv2.imread(str(folder / "images" / n)))
        angles.append((info["direction"] * info["step_deg"] * c, info["elevations_deg"][r]))
    return info, imgs, angles


def carve(masks, poses, f, w, h, half, res, slack):
    g = np.linspace(-half, half, res, dtype=np.float32)
    out = np.zeros((res, res, res), np.int16)
    X, Y = np.meshgrid(g, g, indexing="ij")
    for zi, z in enumerate(g):                     # one horizontal slice at a time
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z, np.float32)], 1)
        miss = np.zeros(len(P), np.int16)
        for (R, t), m in zip(poses, masks):
            u, v, _ = project(P, R, t, f, w, h)
            ui, vi = np.round(u).astype(np.int32), np.round(v).astype(np.int32)
            ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            hit = np.zeros(len(P), bool)
            hit[ok] = m[vi[ok], ui[ok]] > 0
            miss += ~hit
        out[:, :, zi] = miss.reshape(res, res)
    return out <= slack, g


def base_cut(occ):
    """Index of the first slice above the plinth, or None if there is no plinth.

    The plinth shows as a wide peak in cross-section area near the bottom, followed
    by a sharp drop to the feet."""
    area = occ.sum((0, 1)).astype(float)
    z = np.nonzero(area)[0]
    if len(z) == 0:
        return None
    lo, hi = z[0], z[-1]
    low = lo + int(0.4 * (hi - lo))
    peak = lo + int(np.argmax(area[lo:low + 1]))
    upper = np.median(area[lo + (hi - lo) // 2: hi + 1]) + 1
    if area[peak] < 1.8 * upper:
        return None
    for k in range(peak, hi):
        if area[k] < 0.3 * area[peak] and area[k + 1] < 0.3 * area[peak]:
            return k + 1
    return None


def plinth_pixels(img, R, t, f, z_top, footprint, g, obj_sat=22):
    """Pixels showing the plinth top: pale, and their line of sight lands on the plinth top."""
    h, w = img.shape[:2]
    C = -R.T @ t
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.stack([(xx - w / 2) / f, (yy - h / 2) / f, np.ones_like(xx, float)], -1) @ R   # rows: R.T @ ray
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (z_top - C[2]) / d[..., 2]
    X, Y = C[0] + s * d[..., 0], C[1] + s * d[..., 1]
    step = g[1] - g[0]
    ix = np.round((X - g[0]) / step).astype(int)
    iy = np.round((Y - g[0]) / step).astype(int)
    ok = (s > 0) & (ix >= 0) & (ix < len(g)) & (iy >= 0) & (iy < len(g))
    on_top = np.zeros((h, w), bool)
    on_top[ok] = footprint[ix[ok], iy[ok]]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = cv2.medianBlur(hsv[..., 1], 5).astype(int)
    # the object's own colour: clearly saturated and not dark (shadow); everything else
    # whose line of sight lands on the plinth top is plinth or shadow on it
    obj = (sat > obj_sat) & (hsv[..., 2] > 60)
    obj = cv2.dilate(obj.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return on_top & ~obj


def bake(mesh, imgs, masks, poses, f, w, h, size, sharp):
    vmapping, faces, uvs = xatlas.parametrize(mesh.vertices, mesh.faces)
    V = mesh.vertices[vmapping]
    N = mesh.vertex_normals[vmapping]
    # rasterise triangle ids into texture space
    px = uvs * (size - 1)
    tri_id = np.full((size, size), -1, np.int32)
    for i, fc in enumerate(faces):
        pts = np.round(px[fc] * 16).astype(np.int32)
        cv2.fillConvexPoly(tri_id, pts, i, lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(tri_id >= 0)
    tid = tri_id[ys, xs]
    a, b, c = (px[faces[tid, k]] for k in range(3))
    p = np.stack([xs, ys], 1).astype(float)
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den[np.abs(den) < 1e-12] = 1e-12
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    l1, l2 = np.clip(l1, 0, 1), np.clip(l2, 0, 1)
    l0 = np.clip(1 - l1 - l2, 0, 1)
    pos = l0[:, None] * V[faces[tid, 0]] + l1[:, None] * V[faces[tid, 1]] + l2[:, None] * V[faces[tid, 2]]
    nrm = l0[:, None] * N[faces[tid, 0]] + l1[:, None] * N[faces[tid, 1]] + l2[:, None] * N[faces[tid, 2]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9

    col = np.zeros((len(pos), 3)); wsum = np.zeros(len(pos))
    for (R, t), img, m in zip(poses, imgs, masks):
        inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0     # keep away from the black edge
        u, v, z = project(pos, R, t, f, w, h)
        ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
        ok = (ui >= 1) & (ui < w - 1) & (vi >= 1) & (vi < h - 1)
        # depth buffer from the surface samples themselves: keep the nearest per pixel
        zb = np.full(h * w, np.inf)
        pix = vi[ok] * w + ui[ok]
        order = np.argsort(-z[ok])                 # far first, near overwrites
        zb[pix[order]] = z[ok][order]
        zb = cv2.erode(zb.reshape(h, w).astype(np.float32), np.ones((3, 3), np.uint8))  # min over 3x3
        vis = np.zeros(len(pos), bool)
        vis[ok] = (z[ok] <= zb[vi[ok], ui[ok]] + 0.06) & inner[vi[ok], ui[ok]]
        C = -R.T @ t
        view = C - pos
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        facing = np.clip((nrm * view).sum(1), 0, None)
        wt = np.where(vis & (facing > 0), facing ** sharp + 1e-6, 0)
        n = len(u); pad = (-n) % 4096          # remap wants a 2-D map under 32k per side
        mu = np.concatenate([u, np.zeros(pad)]).astype(np.float32).reshape(-1, 4096)
        mv = np.concatenate([v, np.zeros(pad)]).astype(np.float32).reshape(-1, 4096)
        sample = cv2.remap(img, mu, mv, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n].astype(float)
        col += wt[:, None] * sample[:, ::-1]
        wsum += wt
    tex = np.zeros((size, size, 3), np.uint8)
    seen = wsum > 0
    tex[ys[seen], xs[seen]] = np.clip(col[seen] / wsum[seen, None], 0, 255)
    # fill unseen texels and pad chart borders, so seams and the underside don't show black
    hole = np.ones((size, size), np.uint8)
    hole[ys[seen], xs[seen]] = 0
    q = (size // 4, size // 4)
    wsm = cv2.resize((1 - hole).astype(np.float32), q, interpolation=cv2.INTER_AREA)
    small = cv2.resize(tex.astype(np.float32), q, interpolation=cv2.INTER_AREA) / np.maximum(wsm, 1e-6)[..., None]
    small = np.clip(small, 0, 255).astype(np.uint8)
    small = cv2.inpaint(small, (wsm < 0.05).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    big = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
    tex[hole > 0] = big[hole > 0]
    return V, faces, uvs, tex, float(seen.mean())


def render_preview(mesh, tex_img, uvs_mesh, views, f=1000, w=432, h=352):
    """Rough check render: dense surface samples splatted with a depth buffer."""
    pts, fid = trimesh.sample.sample_surface_even(mesh, 400000, seed=0)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[fid], pts)
    uv = (bary[:, :, None] * uvs_mesh[mesh.faces[fid]]).sum(1)
    S = tex_img.shape[0]
    colr = tex_img[np.clip(((1 - uv[:, 1]) * (S - 1)).astype(int), 0, S - 1),
                   np.clip((uv[:, 0] * (S - 1)).astype(int), 0, S - 1)]
    shade = np.clip(0.55 + 0.45 * mesh.face_normals[fid] @ np.array([0.3, -0.5, 0.8]), 0.35, 1)
    tiles = []
    for az, el in views:
        R, t = T.pose(az, el, 4.0)
        u, v, z = project(pts, R, t, f, w, h)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        img = np.zeros((h, w, 3), np.uint8)
        order = np.argsort(-z[ok])
        idx = np.nonzero(ok)[0][order]
        img[vi[idx], ui[idx]] = (colr[idx] * shade[idx, None]).astype(np.uint8)
        empty = img.max(2) == 0
        grown = cv2.dilate(img, np.ones((3, 3), np.uint8))
        img[empty] = grown[empty]
        tiles.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of prepare.py, e.g. out/Wen_4211")
    ap.add_argument("--res", type=int, default=256, help="carving grid size (default 256)")
    ap.add_argument("--slack", type=int, default=1,
                    help="views a point may fall outside the outline (default 1)")
    ap.add_argument("--keep-base", action="store_true", help="keep the plinth")
    ap.add_argument("--faces", type=int, default=80000, help="triangles in the final mesh")
    ap.add_argument("--texture", type=int, default=2048, help="texture size in pixels")
    ap.add_argument("--sharp", type=float, default=6,
                    help="how strongly the most direct photo wins when painting (default 6)")
    a = ap.parse_args()

    folder = Path(a.folder)
    info, imgs, angles = load(folder)
    h, w = imgs[0].shape[:2]
    f, dist = info["focal_px"], info["camera_distance"]
    masks = [make_mask(im, 12) for im in imgs]
    poses = [T.pose(az, el, dist) for az, el in angles]
    half = 1.15 * dist * max(w, h) / 2 / f

    print(f"carving {a.res}^3 from {len(imgs)} outlines ...")
    occ, g = carve(masks, poses, f, w, h, half, a.res, a.slack)
    if not a.keep_base:
        k = base_cut(occ)
        if k is not None:
            print(f"  plinth top at height {g[k]:.3f}; carving again without it ...")
            footprint = occ[:, :, max(0, k - 3)]
            footprint = ndimage.binary_dilation(footprint, iterations=2)
            masks = [m & ~(plinth_pixels(im, R, t, f, g[k], footprint, g).astype(np.uint8) * 255)
                     for m, im, (R, t) in zip(masks, imgs, poses)]
            masks = [cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) for m in masks]
            occ2, _ = carve(masks, poses, f, w, h, half, a.res, a.slack + 3)
            occ = occ2 & occ
            occ[:, :, :k] = False
        else:
            print("  no plinth found")
    lab, n = ndimage.label(occ)
    if n > 1:
        sizes = ndimage.sum(occ, lab, range(1, n + 1))
        occ = lab == (1 + int(np.argmax(sizes)))
    vol = ndimage.gaussian_filter(occ.astype(np.float32), 1.0)
    vol = np.pad(vol, 1)
    step = g[1] - g[0]
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5, spacing=(step, step, step))
    verts += g[0] - step
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    if len(mesh.faces) > a.faces:
        mesh = mesh.simplify_quadric_decimation(face_count=a.faces)
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    mesh.fix_normals()
    print(f"  mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} triangles, watertight={mesh.is_watertight}")

    print("painting the texture from the photos ...")
    V, F, uvs, tex, seen = bake(mesh, imgs, masks, poses, f, w, h, a.texture, a.sharp)
    print(f"  {seen:.0%} of the surface seen in at least one photo")

    out = folder / "mesh"
    out.mkdir(exist_ok=True)
    img = Image.fromarray(tex[::-1])               # glTF/OBJ: v=0 at the bottom
    img.save(out / "texture.png")
    # rotate to Y-up for Blender/glTF viewers (our model is Z-up)
    Vy = V @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.6, metallicFactor=0.0)
    tm = trimesh.Trimesh(Vy, F, visual=trimesh.visual.TextureVisuals(uv=uvs, material=material), process=False)
    tm.export(out / "model.glb")
    simple = trimesh.visual.material.SimpleMaterial(image=img)
    trimesh.Trimesh(Vy, F, visual=trimesh.visual.TextureVisuals(uv=uvs, material=simple),
                    process=False).export(out / "model.obj")

    check = trimesh.Trimesh(V, F, process=False)
    tiles = render_preview(check, tex[::-1], uvs, [(0, 5), (45, 25), (135, 40), (250, 10), (0, 80), (300, -25)])
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(out / "preview.png"), sheet)
    print(f"  done: {out}")


if __name__ == "__main__":
    main()
