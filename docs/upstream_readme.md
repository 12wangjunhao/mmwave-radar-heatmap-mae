# ScoreHMR + RoHM + Latent Diffusion

This project extends the ScoreHMR framework by integrating Radar-based Human Motion (RoHM) representations with a latent-space diffusion model for SMPL-based motion synthesis.

---

## Project Structure

```
mmMoToken/
├─ configs/
│  ├─ heatmap_mae.yaml # configs for MAE
├─ mmMoToken/
│  ├─ datasets/               # SequenceDataset, MotionSeqDataset
│  ├─ mae/multimodal_mae.py            # MAE
│  ├─ models/                 # VQ-VAE, ResNet1D, quantizer
│  └─ utils/                  # Logging, transforms, config loaders
├─ train_mae.py                   # MAE training script
├─ requirements.txt           # Python dependencies
└─ README.md                  # This file
```

## Train by yourself
2. **Train MAE**
   ```bash
      python train_mae.py \
     --name HEATMAP_MAE_debug \
     --config mmMoToken/configs/heatmap_mae.yaml
   ```

3. **Visualize with TensorBoard**
   ```bash
   tensorboard --logdir checkpoints/
   ```
   Inspect reconstruction loss, heatmaps, etc.


*Authors: Cheng Guo*
*License: MIT*
