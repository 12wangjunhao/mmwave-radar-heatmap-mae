# Training and evaluation

These scripts show how the archived radar experiment wired data loading, the MAE, checkpointing, and TensorBoard together. Use them from a compatible mmMoToken research environment with the original dataset loader and configuration package installed on PYTHONPATH. Example configurations record the project structure and should be adapted to your own data and body-model paths.

- train_mae.py runs masked reconstruction training on radar heatmap sequences.
- eval_mae.py evaluates a checkpoint on a compatible validation split.
- train_pose_finetune.py uses the pose-enabled MAE package and a pretrained reconstruction checkpoint.

For an independent model check, run the synthetic example in the repository root. The archived scripts expect front, bird, side, and doppler views with consistent frame indices and sequence-level metadata. Configure input sizes for your preprocessing output before running training.
