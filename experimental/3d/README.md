# 3D experiments (not used by the site)

Early attempts to turn a one-ring QuickTime VR object movie into 3D:

- `prepare.py` reads the movie header and writes the frames, masks and a COLMAP model with the turntable camera poses. That is input for Gaussian-splat tools such as Spirula Studio or Brush.
- `make_mesh.py` carves a textured mesh from the outlines (visual hull) and paints it from the photos. It needs a clean black background.

With 36 small frames from a single camera height, the results stay vague. The tops and undersides are never seen, and hollows can't be carved. The site therefore shows the original views instead. These scripts are kept for objects filmed from several heights.

Extra requirements: `scipy scikit-image trimesh xatlas fast-simplification pillow`.
