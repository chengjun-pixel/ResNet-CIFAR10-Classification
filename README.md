# 机器学习第二次大作业：CIFAR-10 图像分类（PyTorch 实现）

本项目用 PyTorch 从零搭建卷积神经网络完成 CIFAR-10 十分类，包含四组对照实验：

| 实验 | 模型 | 数据增强 | 轮数 | 用途 |
|---|---|---|---|---|
| `baseline_vgg` | 朴素 CNN（无 BN、无残差） | 否 | 25 | 传统基线 |
| `resnet18` | CIFAR 版 ResNet-18（BN + 残差 + GAP） | 是 | 40 | **主实验** |
| `resnet18_noaug` | 同主实验，仅关闭数据增强 | 否 | 40 | 消融①：增强的作用 |
| `plain18` | 同主实验，仅去掉残差连接 | 是 | 40 | 消融②：残差的作用 |

---

## 1. 目录结构

```
code/
├─ run_all.py        一键批量训练 + 汇总 + 画图（主入口）
├─ run_all.bat       Windows 双击运行（先自检再训练）
├─ check_env.py      环境自检（torch / CUDA / 依赖 / 数据）
├─ fetch_cifar.py    数据集多线程下载（官方源很慢时用，支持断点续传）
├─ requirements.txt  除 torch 之外的依赖
├─ src/
│  ├─ config.py      路径常量 + 四组实验的超参注册表
│  ├─ data.py        CIFAR-10 加载、预处理、数据增强、训练/验证/测试划分
│  ├─ models.py      SmallVGG / ResNetCIFAR / Plain18 + 参数量与计算量统计
│  ├─ engine.py      单组实验的完整训练与评估流程
│  ├─ train.py       单组训练命令行入口
│  ├─ evaluate.py    用已有权重独立评估测试集
│  ├─ visualize.py   曲线、混淆矩阵、卷积核、特征图、错误样本
│  └─ utils.py       随机种子、日志、设备检测等工具
├─ data/             数据集（自动下载，约 170 MB）
└─ results/          所有实验产物
   ├─ runs/<实验名>/  history.csv / metrics.json / best.pt / train.log / test_predictions.npz
   ├─ figures/       九张图（报告与 PPT 直接引用）
   └─ summary.json    四组实验的全部指标
```

---

## 2. 环境安装（Windows + NVIDIA 显卡）

在 `code/` 目录下打开 PowerShell，依次执行：

```powershell
# 1) 用系统 Python 建一个干净的虚拟环境
python -m venv .venv

# 2) 升级 pip（用清华镜像，速度快）
.\.venv\Scripts\python.exe -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 安装 GPU 版 PyTorch（CUDA 12.4 轮子，适配 RTX 40 系）
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4) 安装其余依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 5) 自检
.\.venv\Scripts\python.exe check_env.py
```

`check_env.py` 最后必须显示 **“自检通过”**，并且 `CUDA 可用 : True`。

### 常见安装问题

| 现象 | 处理办法 |
|---|---|
| `pip` 下载超时 | 加 `--timeout 120` 重试；或换 `-i https://mirrors.aliyun.com/pypi/simple` |
| 下载 PyTorch 太慢 | 换 `--index-url https://mirrors.aliyun.com/pytorch-wheels/cu124` |
| `import torch` 报 DLL 错误 | 安装 [VC++ 2015-2022 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe) 后重试 |
| `CUDA 可用 : False` | 多半装成了 CPU 版：`pip uninstall -y torch torchvision` 后按第 3 步重装 |
| 商店版 Python 建 venv 失败 | 改用 Miniconda：`conda create -n ml python=3.11 -y`，再在其中执行第 3、4 步 |

---

## 3. 运行

```powershell
# 数据集下载很慢/卡住时，先用这个多线程脚本把数据拉下来（支持断点续传）
.\.venv\Scripts\python.exe fetch_cifar.py --threads 8

# 冒烟测试：1~2 分钟，先确认整条链路（数据→模型→AMP→保存→评估→画图）没问题
.\.venv\Scripts\python.exe run_all.py --smoke

# 正式实验：四组对照，RTX 4060 约 1 小时
.\.venv\Scripts\python.exe run_all.py --all
```

Windows 也可以直接双击 `run_all.bat`。

其他命令：

```powershell
# 时间不够时的降级档（轮数减半）
.\.venv\Scripts\python.exe run_all.py --quick

# 只重跑其中一组
.\.venv\Scripts\python.exe run_all.py --all --only resnet18

# 单组训练（自定义超参）
.\.venv\Scripts\python.exe -m src.train --tag my_exp --model resnet18 --epochs 40

# 用已有权重重新评估
.\.venv\Scripts\python.exe -m src.evaluate --run results/runs/resnet18

# 只用已有结果重新画图
.\.venv\Scripts\python.exe -m src.visualize
```

训练开始后会逐轮打印：

```
[resnet18]   1/40 | lr 0.0100 | train loss 1.8421 acc 32.15% | val loss 1.5012 acc 45.30% | 21.3s | 预计剩余 13m48s
```

`lr` 每轮都在变是正常的——OneCycleLR 是**按 batch** 更新的调度器。

如果显卡较弱、预计总时长超过 90 分钟，可以中断后改用：

```powershell
.\.venv\Scripts\python.exe run_all.py --all --epochs 30
```

---

## 4. 输出说明

* `results/summary.json`：四组实验的精度、耗时、参数量、混淆矩阵、每类精度等全部数字
* `results/summary.md`：便于直接粘贴的 Markdown 结果表
* `results/figures/`：九张图
  * `fig_curves.png` 四组实验的训练/验证损失与精度曲线
  * `fig_main_curves.png` 主实验单独的曲线（标注最优轮次）
  * `fig_compare.png` 四组实验测试精度柱状图
  * `fig_confusion.png` 主实验混淆矩阵
  * `fig_per_class.png` 各类别精度对比
  * `fig_filters.png` 第一层 64 个卷积核
  * `fig_features.png` 五个阶段的特征图（任务书要求的“各卷积层输出可视化”）
  * `fig_input.png` 被可视化的那张测试图
  * `fig_errors.png` 最自信的 16 个错误样本
* `results/runs/<实验名>/history.csv`：逐轮的 lr / 损失 / 精度 / 耗时 / 显存

---

## 5. 关键实现说明

* **数据划分**：50000 张训练集中切 45000 训练 + 5000 验证，10000 张测试集只在最后评估一次，避免用测试集调参。
* **数据增强**：`RandomCrop(32, padding=4)` + `RandomHorizontalFlip(p=0.5)`，只在训练时启用。
* **损失函数**：交叉熵 + 标签平滑 0.1。
* **优化器**：SGD（momentum 0.9、nesterov、weight decay 5e-4），OneCycleLR（峰值 0.1，前 15% 预热，余弦退火到 1e-3）。
* **混合精度**：GPU 上自动开启 AMP，速度约提升 1.5~2 倍，显存约减半。
* **模型选择**：每个 epoch 在验证集上评估，保存验证精度最高的权重用于测试。
* **可复现性**：固定随机种子 42，四组实验共用同一份数据划分。

---

## 6. 参考

* Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. 2009.
* He et al. *Deep Residual Learning for Image Recognition*. CVPR 2016.
* Ioffe & Szegedy. *Batch Normalization*. ICML 2015.
* Smith & Topin. *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates*. 2018.
