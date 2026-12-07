# 训练和验证

我把早期的 MAE 预训练、评估和姿态微调脚本放在这里，后面加了一个可以直接读四路序列的 PatchGAN 入口。

| 要做什么 | 从这里开始 |
| --- | --- |
| 仿真热图上的掩码预训练 | [train_mae.py](train_mae.py) |
| 用检查点跑验证 | [eval_mae.py](eval_mae.py) |
| 用预训练权重做三维关节微调 | [train_pose_finetune.py](train_pose_finetune.py) |
| 在生成热图上加局部判别约束 | [train_mae_gan.py](train_mae_gan.py) |

前三份脚本和原来的 `mmMoToken` 数据加载器一起用，路径和权重参数见 [配置说明](configs/)。

## 跑 PatchGAN

命令在 [首页](../README.md#有四路热图后再训练-patchgan)。训练和验证用不同的采集序列。`--real-train` 给判别器提供真样本，`--real-val` 留到验证。四路数组用 `[帧数, 高, 宽]`，值域为 `[0, 1]`。前视和侧视最大为 `128 × 64`，俯视和多普勒最大为 `128 × 128`。

- 加载和原始大模型配置匹配的 MAE 权重时，用 `--model archive` 并把路径传给 `--init-mae`。
- 用 `--adv-weight 0 --dog-weight 0` 可以跑纯 MAE 对照。
- 验证会记录整图 MSE、SSIM、峰值位置误差和峰值强度误差。最终保存的是 EMA 生成器。
