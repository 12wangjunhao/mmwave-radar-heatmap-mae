# 毫米波雷达多视图热图重建与 Sim2Real

在仿真热图上训练模型，在实测热图上验证重建能力。先搭建从雷达信号到四路 MAE 的基线，再分别从输入和输出入手缩小域差：输入侧模拟实测退化，输出侧用 PatchGAN 约束回波形态。

[域差从哪来](#仿真与实测的差异) · [四路 MAE](#阶段一-从信号到四路-mae) · [数据增强与 mmGAN](#阶段二-数据增强与-mmgan) · [运行方法](#运行方法)

## 仿真与实测的差异

<p align="center"><img src="docs/thesis-sim-real.png" width="620" alt="最新版毕设图 1.1，左为仿真热图，右为实测热图。"></p>

*最新版毕设图 1.1。左为仿真，右为实测。*

两张图的能量峰、背景纹理和旁瓣响应存在差异。实测回波还会受到噪声和多径传播等影响，这些退化较难在仿真中完整模拟。

## 阶段一 从信号到四路 MAE

### 生成四路模型输入

![项目自绘。去除静态杂波后，MVDR 生成三个空间投影，多普勒 FFT 生成距离–多普勒图。](docs/radar-processing-pipeline.png)

去除静态杂波后，MVDR 生成前视、俯视和侧视三个空间图，多普勒 FFT 生成距离–多普勒图，补充径向运动信息。四路按同一帧对齐。

### 让模型从可见图块恢复结构

![项目自绘。四路分别切块和遮挡，可见图块共同编码，再按视图补全。](docs/multiview-mae-reconstruction.png)

四路热图分别切块，遮挡约 75%。共享编码器融合各路可见信息，解码器分路重建，只对被遮挡位置计算 L2 损失。这套结构也为后面的 mmGAN 提供了生成器。

<details>
<summary>查看项目早期的增强对照日志</summary>

![项目自绘。五种仿真训练策略的实测验证损失和相对基线变化。](docs/sim2real-augmentation-results.png)

项目早期日志取 **495,000–500,000 步**的 21 次实测验证记录求均值。渐进重影组为 **0.001534**，原始仿真组为 **0.001550**。这一组按固定步数窗口统计，下面的毕设实验按各自的基线和表格引用。

</details>

## 阶段二 数据增强与 mmGAN

### 输入侧模拟实测退化

先在仿真图上模拟能量扩散和局部峰值变化，例如用高斯模糊扩展能量峰，或在强响应附近做局部扰动。最新版毕设中，这两组增强的重建损失与 FID 均低于各自对照中的无增强基线。

| 毕设增强实验 | 实测验证重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 无增强 MAE | 0.00112 | 71.84 |
| 高斯模糊 | 0.00036 | 50.72 |
| 峰值区域扰动 | 0.00038 | 53.96 |

*数据来自最新版毕设表 4.1、表 4.2。*

### 输出侧让判别器约束局部回波

输入增强能模拟已知的退化。为了直接约束生成热图的局部形态，mmGAN 沿用四路 MAE 作为生成器，每路接一个 PatchGAN 判别器。训练先做掩码重建，再逐步提高对抗损失权重，配合差分高斯（DoG）损失、R1 正则和生成器 EMA。

![最新版毕设图 3.2。四路热图进入 MAE 生成器，再由 PatchGAN 判断局部块的真实性。](docs/thesis-mae-gan.png)

*最新版毕设图 3.2，mmGAN 总体技术路线。*

### 用重建损失和 FID 验证结果

**重建损失**看模型补全实测图被遮挡区域的能力。**FID**比较仿真图重建结果与实测图在特征空间中的分布距离。mmGAN 实验使用表 4.3 中的基础 MAE 作为对照。

| 毕设 mmGAN 实验 | 实测验证重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 基础 MAE | 0.0019 | 68.73 |
| mmGAN | **0.0017** | **55.86** |

![最新版毕设图 4.2。前视、侧视、俯视和多普勒四路热图的重建前后对比。](docs/thesis-mae-gan-results.png)

*最新版毕设图 4.2。每组左图为重建前，右图为重建后。*

毕设结果衡量的是热图重建与域迁移。仓库的 PatchGAN 实现已通过合成数据测试，实测复现待完成。

图表来源为张睿彧本科毕设《基于数据增强的人体姿态热图域迁移方法研究》（2026 年 4 月）。项目流程图、MAE 示意图和早期日志图为项目自绘。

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
