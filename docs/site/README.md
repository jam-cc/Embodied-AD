# Embodied-AD project page

Open `index.html` in a browser, or view the live page on GitHub Pages. The page is pure static HTML, CSS, and JavaScript with no build step, external CDN, analytics, or backend server.

## Visual provenance

| Asset | Source |
| --- | --- |
| Inspection-cell views & robot loop | SAPIEN third-person renders of the Franka Panda inspection cell (`bag0/bulge0`) across the 15 acquired episode poses |
| Recorded viewpoints & defect overlays | RoboIAD-40 instances `vase3/bulge0`, `cap0/concavity2` and `bowl5/concavity0` with translucent ground-truth overlays |
| Perception showcase | Real `hull-v1` checkpoint outputs (`Query`, pose-aligned `3DGS Reference`, continuous `Anomaly Map`, and `Ground Truth`) for `bag0`, `bottle3`, and `bowl5` |
| 3D explorer | See [mesh and camera provenance](explorer3d/README.md); includes all 48 visibility-annotated wrist-camera thumbnails for `vase3/bulge0` |
| Online replay | Synchronized third-person cell and wrist-camera renders across all 15 acquired views (13 coverage + 2 local refinement) of the `bag0/bulge0` episode |
| Method figure | The paper’s passive perception diagram, rasterized for the web |
