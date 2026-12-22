# RoboIAD-40 mesh explorer

Embed `index.html` at 100% width and 512 px high. Allow at least 620 px for narrow screens. The viewer also opens directly from disk. Its local scripts require no runtime packages, WebGL, or network access.

## Data provenance

- `mesh.js` derives from `online/geometry/vase3.tar.gz` in the RoboIAD-40 release. The two OBJ files for `vase3/bulge0` supply 66,022 normal-region faces followed by 2,574 anomaly faces of the same defective object. Hiding the annotation retains the bulge. All 68,596 triangles are preserved without decimation. Equal positions are welded across UV and annotation seams, leaving 34,300 positions. The renderer uses synthetic shading and no source textures.
- Positions use the category's `scene.json` transform, applying quaternion `q` (wxyz), adding `p` and subtracting `center`. Data arrays are base64 little-endian, with XYZ coordinates rounded to signed 16-bit integers at 350,000 units per meter, area-weighted unit vertex normals scaled by 127 as signed bytes and unsigned 16-bit triangle indices.
- The 48 view records come from `vase3/frames.json` in the offline `vase3` shard for instance `bulge0`. Each stores the view ID, azimuth and elevation in radians from the OpenGL camera-to-world matrix's positive Z axis, using atan2(y,x) and asin(z). The viewer matches the viewing direction with a centered, upright orthographic projection. It does not reproduce camera intrinsics, range, roll or RGB renders.
- The initial angle, free orbit and optional rotation are display choices. The recorded acquisition protocol in `scene.json` returns home after each view. No robot trajectory is interpolated.

Drag or use arrow keys on the canvas. Select a view using the camera strip on desktop or the slider on mobile. The two arrow buttons work at all widths. Rotation is opt-in and stops on manual inspection.

The viewer loads one full-resolution recorded frame and its grayscale defect mask at a time. These PNGs come directly from the test and ground-truth directories for `vase3/bulge/bulge0`. The displayed red contour is an SVG outline of the mask. Switching off the highlight hides the contour and the mesh annotation together.

The initial preview comes from the renderer at view 32. The first draw runs during setup so that an offscreen embed already has a frame when it comes into view.
