# 毫米波雷达多视图热图重建与 Sim2Real

面向毫米波雷达人体姿态估计。先从雷达中频信号生成四路热图，用仿真热图训练 MAE，再到实测热图上验证重建效果。后续沿用这套 MAE，加入 PatchGAN 学习实测回波的局部形态。

[四路 MAE](#阶段一-四路-mae) · [MAE + PatchGAN](#阶段二-mae-与-patchgan) · [运行方法](#运行方法)

## 阶段一 四路 MAE

### 从信号到模型输入

![信号处理流程。去除静态杂波后，MVDR 生成三个空间投影，多普勒 FFT 生成距离–多普勒图。](docs/radar-processing-pipeline.png)

仿真和实测数据使用同一套处理流程。前视、俯视和侧视描述空间能量分布，距离–多普勒图补充径向运动信息。四路热图按帧对齐。

### 学习热图表征

![四路 MAE。每路独立切块与遮挡，可见图块共同编码，再按视图补全。](docs/multiview-mae-reconstruction.png)

编码器学习四路互补的信息，预训练只在遮挡位置计算 L2 损失。后续可在预训练编码器上接三维关节回归头，使用关节标注微调。

### 看增强是否有用

![五种仿真训练策略的实测验证损失和相对基线变化。](docs/sim2real-augmentation-results.png)

训练用基于 AMASS 动作数据生成的仿真热图，验证用实测热图。各组训练总步数不同，因此取共同覆盖的 **495,000–500,000 步**比较。该窗口内，渐进重影组的平均 L2 损失为 **0.001534**，原始仿真组为 **0.001550**，相对低约 **1.0%**。

## 阶段二 MAE 与 PatchGAN

沿用四路 MAE 作为生成器，每路接一个 PatchGAN 判别器。仿真图提供重建目标，未配对的实测训练图给判别器提供真样本。先训练掩码重建，再逐步提高对抗损失权重，配合差分高斯（DoG）损失、R1 正则和生成器 EMA。

![毕设的四路 MAE 和 PatchGAN 总体技术路线图。](docs/thesis-mae-gan.png)

*图源：张睿彧，《基于三维雷达热图域迁移的复杂人体姿态估计方法研究》，本科毕设，图 3.2。*

### 毕设里的重建对照

| 指标 | MAE 基线 | MAE + GAN |
| --- | ---: | ---: |
| SSIM ↑ | 0.938–0.942 | 0.947–0.953 |
| 峰值位置误差 ↓ | 3.5–4.2 px | 3.0–3.8 px |
| 峰值强度误差 ↓ | 0.055–0.070 | 0.050–0.060 |

数值来自毕设表 4.2，衡量的是热图重建。仓库中的后续实现已通过合成数据测试，实测结果待复现。

<details>
<summary>查看毕设原始对比曲线（图 4.3）</summary>

![毕设图 4.3。四幅曲线分别比较重建损失、SSIM、峰值位置误差和峰值强度误差。](docs/thesis-mae-gan-results.png)

</details>

## 运行方法

### 在 CPU 上检查四路 MAE

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

示例用合成热图和随机初始化的模型，输出重建损失和各路掩码的形状。处理雷达记录时，安装 [requirements.txt](requirements.txt) 中的依赖，并在脚本配置中指定数据路径。依赖 SMPL 的脚本需准备获授权的模型资产。

### 训练 MAE + PatchGAN

~~~bash
python -m pip install torch numpy einops scikit-image
python -m training.train_mae_gan \
  --sim-train data/sim/train \
  --real-train data/real/train \
  --real-val data/real/val \
  --output outputs/mae_gan.pth
~~~

每个序列目录包含 `front.npy`、`bird.npy`、`side.npy`、`doppler.npy`，格式为 `[帧数, 高, 宽]`，值域为 `[0, 1]`。前视和侧视最多 128 × 64，俯视和距离–多普勒图最多 128 × 128。同一视图的尺寸在各划分中应一致，实测训练和验证按采集序列分开。

<details>
<summary>从 MAE 权重初始化或运行对照</summary>

- `--init-mae` 加载已有 MAE 权重，归档配置对应 `--model archive`。
- `--augment blur` 或 `--augment ghost` 启用渐进增强。
- `--adv-weight 0 --dog-weight 0` 跑纯 MAE 对照。比较时保持仿真训练集、实测验证集和随机种子一致。

</details>

训练入口见 [train_mae_gan.py](training/train_mae_gan.py)。验证输出整图 MSE、SSIM、峰值位置和峰值强度误差，最终保存 EMA 生成器。

## 代码目录

| 目录 | 内容 |
| --- | --- |
| [radar_processing](radar_processing/) | 雷达 IF 信号处理和四路热图生成。 |
| [augmentation](augmentation/) | 高斯模糊、噪声、重影、局部光晕和直方图操作。 |
| [models](models/) | 四路 MAE 和三维关节回归。 |
| [training](training/) | MAE、MAE + PatchGAN、姿态微调及示例配置。 |
| [examples](examples/) | 使用合成热图的 CPU 示例。 |

## 上游代码与许可

[原始研究说明](docs/upstream_readme.md) 记录了 Cheng Guo 对 MAE 研究代码的贡献及其 MIT 许可证，也说明了与 [ScoreHMR](https://github.com/statho/ScoreHMR) 和 [RoHM](https://github.com/sanweiliti/RoHM) 的上游关系。许可全文见 [MAE 许可证](docs/mae_license.txt)。
