# mmWave Radar Heatmap MAE

A research code snapshot for radar-based human pose estimation. It covers the pipeline from millimeter-wave intermediate-frequency (IF) measurements to multi-view heatmaps, radar heatmap augmentation, and masked autoencoding of the radar heatmaps.

## Project workflow

1. Apply range FFT, static-clutter suppression, Doppler FFT, and MVDR beamforming to simulated or measured radar IF sequences.
2. Store the front, bird's-eye, side, and range–Doppler heatmaps as four aligned views. The historical sequence layout also used metadata from matched pose annotations.
3. Apply heatmap augmentations and train a shared Transformer encoder with per-view input adapters and reconstruction heads. The MAE receives visible patches and reconstructs masked patches of the same sample.
4. Evaluate reconstruction on measured radar heatmaps. A separate model variant exposes a 3D joint regression head for pose fine-tuning.

## Project figures

### Radar signal processing

![Radar IF to four aligned heatmap views](docs/radar-processing-pipeline.png)

### Four-view masked reconstruction

![Four-view masked autoencoder and 3D pose fine-tuning path](docs/multiview-mae-reconstruction.png)

### Sim-to-real evaluation

![Measured-domain reconstruction loss across five augmentation runs](docs/sim2real-augmentation-results.png)

The plot reports the mean measured-domain L2 reconstruction loss over 21 logged validation steps per run in the shared 495,000–500,000 iteration window. The full training schedules differ across runs.

## Contents

| Directory | Implementation |
| --- | --- |
| [radar_processing](radar_processing/) | Simulated and measured IF conversion, FFT, clutter suppression, and MVDR heatmap generation. |
| [augmentation](augmentation/) | Gaussian blur and noise, ghost reflections, local Gaussian halos, histogram operations, and SSIM utilities. |
| [models](models/) | Single-frame four-view MAE and its 3D pose variant. |
| [training](training/) | Archived train/eval entry points and example configurations. |
| [examples](examples/) | Four-view CPU example using synthetic heatmap tensors. |

## Run the MAE example

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

The example reports reconstruction loss and mask shapes for the four inputs. It uses random weights and synthetic data. To process radar recordings, install the dependencies in requirements.txt and provide compatible IF arrays and pose annotations. For the SMPL-dependent script paths, supply licensed body-model assets separately. Set the input and output paths in the command-line arguments or script configuration before running data processing or augmentation.

## Experiment context

The research setup used simulated AMASS-based radar heatmaps for training and measured radar heatmaps for validation. The assessed variations included fixed and progressive augmentation, with L2 reconstruction loss tracked across training. The pose branch is a separate fine-tuning path.

## Attribution

The [original research README](docs/upstream_readme.md) credits Cheng Guo and records the MIT license for the MAE research code. It also documents the upstream relationship to [ScoreHMR](https://github.com/statho/ScoreHMR) and [RoHM](https://github.com/sanweiliti/RoHM). See [the upstream MAE license notice](docs/mae_license.txt).
