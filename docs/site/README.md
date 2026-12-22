# Embodied-AD project page

Open `index.html` in a browser or serve this directory with a static web server. All interactive examples run locally. No build, GPU, external CDN or analytics are required.

## What the examples show

- **Robotic inspection.** The SAPIEN overview shows the wrist camera at the pose of `bag0/bulge0` view 01. The schematic cone connects the projected camera center to the product. The wrist crop, fused response and optional ground truth come from the same held-out fixture used below. The overview was rendered separately at 48 samples per pixel with the recorded camera pose.
- **Changing viewpoint.** The recorded pairs in the dataset section come from RoboIAD-40 `bag0/bulge0`, `cap0/hole0` and `bucket0/crak4`. Each left image shows view 00. The slider changes only the right view. Red outlines come from the dataset annotations. The robot photo is an overview from the simulated bag episode, with a schematic viewing cone.
- **Detector responses.** Three `examples/*/anomaly` cases use the released hull-v1 model with cached normal renders and supplied camera poses. Each of the four smoothed maps is the output of one reference-conditioned pass. The final map takes the pixelwise minimum before image scoring. The expandable CPU example uses all four cached renders for the selected checkpoint. The maps use one color scale across cases, fading low responses into the underlying RGB. The red outlines appear separately and are never inputs to the detector.
- **Architecture and dataset.** The perception diagram and dataset overview reproduce the corresponding figures in the paper.
- **Paper comparisons.** The five examples display the original cells of the paper's qualitative figure. The maps are normalized for visual interpretation within each method. They are separate from the three checkpoint examples.
- **Online replay.** The two cameras replay the 15 poses of a single bag0/bulge0 episode. Robot and wrist frames were re-rendered at 16 samples per pixel for display. Scores come from the original four-sample run. The first 13 poses aim to cover the surface. The last two check the peak at view 12. The historical IK-only trajectory differs from the current simulator’s sampled path checks.
- **Geometry.** See [mesh provenance](explorer3d/README.md). Free orbit moves only the mesh. Choosing a camera view realigns it with a recorded image.
- **Results.** Tables 1–4 and S11 of the [paper](https://arxiv.org/abs/2612.24290) report full experiments. The 40-category aggregate uses the historical template bank. The demo weights cover three categories.
- **Experiment commands.** The controls compose commands for the [plugin runner](../ACTIVE_API.md). All model inference, downloads and simulation run on the researcher’s machine after copying the commands. The sample plugins exercise the API independently of the trained detector.

## Detector trace details

Each `assets/trace/*-refN.png` is the unmodified fixture render for template N (0–3). The UI numbers them 1–4. The `map0` through `map3` fields come from the four calls to `Inspector.gauss` during `Inspector.inspect`. The `map4` field is the returned canonical map. Each PNG encodes a 392 × 392 field for display with the same color ramp, transparent below 0.15 and saturated at 0.58. Use the model output for quantitative comparisons. The metadata contains the shared crop, the displayed RGB crop and the top-1% mean scores. The page maps the response back through the 448 resize and 392 center crop.
