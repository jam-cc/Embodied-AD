# Embodied-AD project page

Open `index.html` in a browser, or serve this directory from a static host. The page requires no build step, CDN, analytics, or API server. Project links point to the code, dataset, and model release.

## Visual provenance

| Asset | Source |
| --- | --- |
| Inspection-cell image | The existing SAPIEN scene render used in the paper |
| Recorded viewpoints | RoboIAD-40 instances `vase3/bulge0`, `cap0/concavity2` and `bowl5/concavity0`; exact view indices are shown in the viewer |
| Mask toggle | Binary annotations from the same frames, with visibility determined by nonzero pixel count |
| 3D explorer | See [mesh and camera provenance](explorer3d/README.md) |
| Online replay | The 13 foreground-composited coverage images saved during one released-policy smoke test on `bag0/bulge0`, shown in logged order |
| Method figure | The paper’s passive perception diagram, rasterized for the web |

The replay is a qualitative smoke-test example. The animated 3D orbit is a viewer operation. The mesh-viewer camera direction can match a recorded view, while the recorded-view panel shows the original offline capture.
