# 毫米波雷达多视图热图重建与 Sim2Real

面向毫米波雷达人体姿态估计，本项目将雷达中频信号转换为多视图热图，用掩码自编码器（MAE）学习热图表征，并在实测热图上评估用仿真数据训练的模型。仓库包含信号处理、热图增强、掩码预训练和三维关节回归的代码。

## 项目流程

### 1. 从雷达信号生成四路热图

对仿真或实测中频（IF）信号依次进行距离 FFT、静态杂波去除和多普勒 FFT。多普勒频谱用于生成距离–多普勒热图，MVDR 波束形成用于估计空间能量分布并生成前视、俯视和侧视热图。四路数据按同一帧对齐，距离–多普勒图补充径向运动信息。

![毫米波雷达中频信号到四路热图的处理流程](docs/radar-processing-pipeline.png)

### 2. 用 MAE 学习多视图热图表征

四路热图各自切成图块并随机遮挡一部分。各路可见图块经独立输入适配器进入共享的 Transformer 编码器，再由各路解码器预测被遮挡位置的回波强度。训练以同一个样本的热图为重建目标，在遮挡位置计算 L2 损失。下游姿态分支在预训练编码器后接三维关节回归头，可用关节标注进行微调。

![四路热图的掩码重建流程与三维姿态微调分支](docs/multiview-mae-reconstruction.png)

### 3. 用实测热图比较增强策略

训练使用基于 AMASS 人体运动数据生成的仿真雷达热图，验证使用实测雷达热图。对比原始仿真数据、离线高斯模糊、离线重影，以及训练中逐步提高触发概率的渐进模糊和渐进重影。验证时遮挡实测热图的一部分，用同一张实测图计算重建损失。

![五种训练策略在实测热图上的平均 L2 重建损失](docs/sim2real-augmentation-results.png)

在各组共同覆盖的 **495,000–500,000 步**窗口内，每组取 21 次验证记录求均值。渐进重影组的实测验证 L2 损失为 **0.001534**，原始仿真组为 **0.001550**，相对低约 **1.0%**。另外三组在该窗口内的均值均高于原始仿真组。各组完整训练计划的总步数不同，这里比较的是该窗口内的热图重建表现。

## 后续实验：MAE + PatchGAN

参考同方向本科毕设的 MAE + GAN 方案，沿用上面的四路 MAE。在仿真样本上做掩码重建，用增强前的热图约束结构；再给每路热图加一个 PatchGAN 判别器，用未配对的实测热图作为真样本。生成器额外使用 DoG 损失保留局部能量变化。训练前段先做重建，再逐步提高对抗损失的权重，配合 R1 正则和生成器 EMA。

训练入口是 [train_mae_gan.py](training/train_mae_gan.py)。每个序列目录放置 front.npy、bird.npy、side.npy、doppler.npy，数组按 [帧数, 高, 宽] 存储，值域为 [0, 1]。同一视图在不同划分中的高宽需一致。同一条实测采集序列应完整放在训练或验证的一侧。

~~~bash
python -m pip install torch numpy einops scikit-image
python -m training.train_mae_gan \
  --sim-train data/sim/train \
  --real-train data/real/train \
  --real-val data/real/val \
  --output outputs/mae_gan.pth
~~~

四路图的尺寸沿用原 MAE 网格，前视和侧视最多 128 × 64，俯视和距离–多普勒最多 128 × 128。可用 `--augment blur` 或 `--augment ghost` 启用渐进增强。有原 MAE 权重时，用 `--init-mae` 加载，模型尺寸须与权重一致，归档配置对应 `--model archive`。

验证在留出的实测序列上做掩码重建，输出整图 MSE、SSIM、峰值位置和峰值强度误差，最终保存 EMA 生成器。对照实验可用相同的仿真训练集、实测验证集和随机种子，将 `--adv-weight 0 --dog-weight 0` 设为纯 MAE 基线。本节提供训练代码，以上的增强结果来自前一阶段。

## 代码目录

| 目录 | 内容 |
| --- | --- |
| [radar_processing](radar_processing/) | 仿真和实测 IF 信号处理、FFT、杂波去除及 MVDR 热图生成。 |
| [augmentation](augmentation/) | 高斯模糊与噪声、重影、局部高斯光晕、直方图操作和 SSIM 计算工具。 |
| [models](models/) | 单帧四路热图 MAE 和三维关节回归模型。 |
| [training](training/) | MAE 和 MAE + PatchGAN 训练、实测验证、姿态微调脚本及示例配置。 |
| [examples](examples/) | 使用合成热图张量运行的四路 MAE 示例。 |

## 在 CPU 上运行示例

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

示例用随机初始化的模型和合成热图输出重建损失及各路掩码形状。处理雷达记录时，请安装 [requirements.txt](requirements.txt) 中的依赖，准备符合脚本输入格式的 IF 数据及对应的姿态标注，并在命令行参数或配置中填写数据路径。依赖 SMPL 的处理脚本需要另行准备获授权的模型资产。

## 上游代码与许可

[原始研究说明](docs/upstream_readme.md) 记录了 Cheng Guo 对 MAE 研究代码的贡献及其 MIT 许可证，也说明了与 [ScoreHMR](https://github.com/statho/ScoreHMR) 和 [RoHM](https://github.com/sanweiliti/RoHM) 的上游关系。许可全文见 [MAE 许可证](docs/mae_license.txt)。
