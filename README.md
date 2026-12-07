# 毫米波雷达多视图热图重建与 Sim2Real

我想解决的是一个跨域重建问题：用仿真雷达热图训练的 MAE，到了实测数据上还能不能补回被遮挡的回波？我先搭通了从雷达中频信号到四路热图的处理流程，用掩码重建做基线，再比较输入端的数据增强，最后在训练代码里接入 PatchGAN，让生成结果在局部回波形态上更接近实测图。

[四路热图与 MAE](#从雷达信号到四路-mae) · [增强与 mmGAN](#从输入端增强到输出端对齐) · [运行方法](#运行方法)

## 仿真训练为什么难迁到实测

<p align="center"><img src="docs/thesis-sim-real.png" width="620" alt="左侧为仿真雷达热图，右侧为实测雷达热图。"></p>

*仿真热图（左）与实测热图（右）。*

我对照两种热图时，主要看强回波周围的能量分布。实测图的背景纹理和旁瓣更明显，峰值的位置和强度也会变化。我用掩码重建来看模型在这些条件下能补回多少回波结构。

## 从雷达信号到四路 MAE

我先对中频信号做距离 FFT 和静态杂波抑制，再分两路处理。空间支路用 MVDR 估计三维能量体，再投影成前视、俯视和侧视图。速度支路做多普勒 FFT，得到距离–多普勒图。

![雷达 IF 信号生成四路热图的流程](docs/radar-processing-pipeline.png?v=5ef6227)

我用同一帧的四路热图训练 MAE，在切块和掩码前按实验配置做增强。每路先用卷积切块并加上位置编码，随机掩码后，把四路可见 token 拼到一个共享 Transformer 编码器里。编码结果按视图拆开，补齐 mask token 并恢复顺序，再分别解码和预测图块像素。MAE 用掩码前的输入作监督，只在被遮住的图块上计算 MSE。

![四路热图做MAE自监督训练](docs/multiview-mae-reconstruction.png?v=mae-patches-and-augmentation)

*上半部分用同一张前视热图示意三种增强操作，下半部分用前视图展开切块、掩码和重建，另外三路也参与编码和解码。*

<details>
<summary>早期增强实验的验证日志</summary>

![五种仿真训练策略在实测图上的重建损失](docs/sim2real-augmentation-results.png)

我取了第 495,000–500,000 步内的 21 次实测验证记录。渐进重影组的平均重建损失是 0.001534，原始仿真组是 0.001550。这组数是固定步数窗口内的日志均值。

</details>

## 从输入端增强到输出端对齐

我先从输入端试增强。高斯模糊用来模拟回波能量扩散，峰值区域扰动用来改变强响应周围的能量分布。下表的两个增强配置在各自的对照中都降低了重建损失和 FID。

| 增强配置 | 重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 无增强 MAE | 0.00112 | 71.84 |
| 高斯模糊 | 0.00036 | 50.72 |
| 峰值区域扰动 | 0.00038 | 53.96 |

接着我在训练代码里加了输出端约束。我用四路 MAE 做生成器，每路接一个 PatchGAN 判别器。判别器从局部图块区分生成结果与实测热图。我先做掩码重建，再逐步提高对抗损失的权重，同时用高斯差分（DoG）损失约束局部能量变化。

![使用 MAE 生成器和 PatchGAN 判别器的 mmGAN 训练流程](docs/thesis-mae-gan.png)

我用两个指标看输出端的效果。重建损失衡量实测热图上被遮挡区域的补全误差，FID 衡量仿真热图的重建结果与实测热图在特征分布上的差距。下面是 MAE 与 mmGAN 的配对结果。

| 模型 | 重建损失 ↓ | FID ↓ |
| --- | ---: | ---: |
| 基础 MAE | 0.0019 | 68.73 |
| mmGAN | **0.0017** | **55.86** |

![前视、侧视、俯视和多普勒热图的重建前后对照](docs/thesis-mae-gan-results.png)

*每组左图为重建前，右图为重建后。* [图表与实验记录](docs/)

## 运行方法

### 先在 CPU 上过一遍 MAE

我留了一个随机热图示例，用来检查输入、掩码和损失。跑完会打印四路损失和对应的掩码形状。

~~~bash
python -m pip install torch einops
python -m examples.mae_smoke
~~~

### 有四路热图后再训练 PatchGAN

我按采集序列组织数据，每段序列放四个数组，`front.npy`、`bird.npy`、`side.npy`、`doppler.npy`。格式统一为 `[帧数, 高, 宽]`，值域为 `[0, 1]`。实测训练与验证用不同的采集序列，各数据划分中同一视图的尺寸一致。

~~~bash
python -m pip install torch numpy einops scikit-image
python -m training.train_mae_gan \
  --sim-train data/sim/train \
  --real-train data/real/train \
  --real-val data/real/val \
  --output outputs/mae_gan.pth
~~~

我在这个入口里记录整图 MSE、SSIM 和峰值误差。具体参数和数据约定见 [训练说明](training/)。

## 代码放在哪

| 目录 | 内容 |
| --- | --- |
| [radar_processing](radar_processing/) | 中频信号处理与四路热图生成。 |
| [augmentation](augmentation/) | 高斯模糊、重影、峰值扰动等离线增强脚本。 |
| [models](models/) | 四路 MAE、热图重建与三维关节回归头。 |
| [training](training/) | 预训练、验证、PatchGAN 训练与姿态微调。 |
| [examples](examples/) | 随机热图的 MAE CPU 示例。 |
| [docs](docs/) | 项目图、图表说明与上游代码信息。 |

## 上游代码

我在 Cheng Guo 的毫米波研究代码上组织这套流程，保留了原始训练代码的 [上游说明](docs/upstream_readme.md) 和 [MIT 许可证](docs/mae_license.txt)。上游项目包括 [ScoreHMR](https://github.com/statho/ScoreHMR) 和 [RoHM](https://github.com/sanweiliti/RoHM)。
