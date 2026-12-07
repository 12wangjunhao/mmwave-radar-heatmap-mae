# 图表与实验记录

我用 [信号处理图](radar-processing-pipeline.png) 和 [MAE 图](multiview-mae-reconstruction.png) 串起从中频信号到掩码重建的流程。两张图中的热图小样都取自下方列出的图 4.2 的重建前一栏。

[早期增强对照](sim2real-augmentation-results.png) 由实测验证日志整理，取第 495,000–500,000 步间的 21 条记录。首页另外两组表分别记录增强配置和 MAE／mmGAN 的对照，各自沿用原实验的评估口径。

| 首页内容 | 对应图表 |
| --- | --- |
| [仿真与实测热图](thesis-sim-real.png) | 图 1.1 |
| [mmGAN 训练流程](thesis-mae-gan.png) | 图 3.2 |
| [四路热图重建对照](thesis-mae-gan-results.png) | 图 4.2 |
| 无增强、高斯模糊、峰值区域扰动 | 表 4.1、表 4.2 |
| 基础 MAE 与 mmGAN | 表 4.3 |

以上图表出自我指导的张睿彧本科毕业设计《基于数据增强的人体姿态热图域迁移方法研究》。

我也把原始 MAE 训练代码的 [上游说明](upstream_readme.md) 和 [MIT 许可证](mae_license.txt) 放在这里。
