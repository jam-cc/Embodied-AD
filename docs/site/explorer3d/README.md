# RoboIAD-40 mesh explorer

Embed `index.html` at 100% width and 460 px high. Use 640 px height for iframe widths below 640 px. The viewer also opens directly from disk. Its two local scripts require no runtime packages, WebGL, or network access.

## Data provenance

- `mesh.js` derives from `release/hf-sim/geometry/vase3.tar.gz`. The two OBJ files for `vase3/bulge0` supply 66,022 normal-region faces followed by 2,574 anomaly faces of the same defective object. Hiding the annotation retains the bulge. All 68,596 triangles are preserved without decimation. Equal positions are welded across UV and annotation seams, leaving 34,300 positions. The renderer uses synthetic shading and no source textures.
- Positions use the category's `scene.json` transform, applying quaternion `q` (wxyz), adding `p` and subtracting `center`. Data arrays are base64 little-endian, with XYZ coordinates rounded to signed 16-bit integers at 350,000 units per meter, area-weighted unit vertex normals scaled by 127 as signed bytes and unsigned 16-bit triangle indices.
- The 48 view records come from `data/inspection_cell_dataset_jitter/vase3/frames.json` for instance `bulge0`. Each stores the view ID, azimuth and elevation in radians from the OpenGL camera-to-world matrix's positive Z axis, using atan2(y,x) and asin(z). The viewer matches the viewing direction with a centered, upright orthographic projection. It does not reproduce camera intrinsics, range, roll or RGB renders.
- The initial angle, free orbit and optional rotation are display choices. The recorded acquisition protocol in `scene.json` returns home after each view. No robot trajectory is interpolated.

Drag or use arrow keys on the canvas. Tab to individual view buttons and use Enter or Space to select one. Rotation is opt-in and stops on manual inspection.
