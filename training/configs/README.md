# 早期训练配置

我留了两份跑原始 `mmMoToken` 代码时用的配置，方便回头查数据划分、模型大小和掩码比例。

- [heatmap_mae_amass.example.yaml](heatmap_mae_amass.example.yaml) 指定仿真训练目录、实测验证目录和四路 MAE 的训练参数。
- [mae_pose_finetune.example.yaml](mae_pose_finetune.example.yaml) 给姿态微调用，权重由 `--pretrained` 传入。

复用时先换数据路径和 SMPL 模型路径，再用 `--config` 指向对应的 YAML。`train_mae_gan.py` 的参数从命令行传入，见 [训练说明](../README.md)。
