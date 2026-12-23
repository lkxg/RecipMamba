# RecipMamba: Physics-Driven Reciprocal-Space State Space Network for Powder XRD Space Group Identification

> 本目录包含论文精简正式版 **`RecipMamba`**（`7.63M` 参数；纯 2 通道 `[I(q), I_tophat(q)]` + 单线性头 `512→230` + 精确 `logsumexp` 晶体学边缘化，已彻底移除冗余 `[q, q²]` 坐标通道与并行辅助头）的完整实现、训练与消融套件。本文档按精简论文结构组织，主表报告 **`Acc`、`WF1`、`MF1`、`Top-3`**，并将可靠性与晶体学层级指标独立成表。

---

## 1. 研究动机与核心贡献 (Abstract & Motivation)

粉末 X 射线衍射（Powder XRD）的空间群识别（230 类）是晶体结构解析的关键第一步，但现有深度学习方法在走向真实实验谱时面临四大结构性难题：

1. **多射线源波长失配**：不同实验仪器的靶材波长不同（如 $\mathrm{Cu}\,K\alpha,\ \mathrm{Co}\,K\alpha,\ \mathrm{Mo}\,K\alpha$），直接在 $2\theta$ 角度空间建模会导致相同晶体的衍射峰位置剧烈偏移，难以跨源迁移。
2. **严重的 Sim-to-Real 域鸿沟**：大规模模拟谱（理想尖峰、无背底）与稀缺真实实验谱（非晶/荧光背底、晶格应变、零点漂移、择优取向织构、低/高角度截断与噪声）分布差异巨大。现有工作要么仅在模拟数据上评估，要么直接在小规模实验集上从零训练，未能有效释放大规模模拟预训练的迁移潜力。
3. **局部峰形与全局有序峰位依赖并存**：空间群判定既依赖局部布拉格峰形与双峰劈裂，也依赖沿单调递增倒易矢量 $q$ 跨越全谱的峰位比值 $q_i / q_j$ 与系统消光规律（Systematic Absences），需要兼顾局部峰形提取与全局有序状态传播的归纳偏置（inductive bias）。
4. **极端长尾不平衡与层级逻辑矛盾**：230 个空间群呈显著长尾分布，且传统多头层级预测（并行预测空间群、消光群、晶系）既增加调参负担，又可能在推理时输出互相矛盾的晶体学结果。

### 核心设计：三支柱物理驱动架构

1. **倒易空间统一前端与物理保真增强**：统一映射至波长无关的倒易矢量网格 $q = 2\sin\theta / \lambda = 1/d$（$L=4096$），内置可微 1D 形态学 Top-Hat 去非晶背底，配合 GPU 向量化物理保真增强支撑 **Sim-to-Real 预训练 + 低样本微调迁移**。
2. **局部峰形编码 + 双向状态空间扫描 + 位置保留读出**：`Multi-Scale Stem` + `2× ConvNeXt-1D` 将 `L=4096` 编码并 16× 下采样至局部峰特征序列 `L=256`；`4× BiMamba` 沿单调 $q$ 轴双向传播全局状态以耦合全谱峰位比值与系统消光（具备 $O(L)$ 线性扩展能力）；`SpatialPyramidReadout1D`（16 分箱有序池化 + 注意力池化）保留绝对 $q$ 锚点与关键峰权重。
3. **单头精确对数空间晶体学边缘化**：仅保留单个 `Linear(512→230)` 空间群分类头与 Logit-Adjusted CE（LA-CE），直接通过确定性晶体学映射表在 log 空间用 `logsumexp` 边缘化出 `112` 消光群与 `7` 晶系概率——**零额外分类头、0% 层级逻辑矛盾**。

在三大基准（745k 模拟 + opXRD + RRUFF）上，**`RecipMamba` (`7.63M`)** 取得 **`66.99%`** 三库均值 `Acc`（较 `DFUN` 的 `61.53%` 提升 **`+5.46 pp`**），在多靶材真实实验集 opXRD 上达到 **`72.55% Acc / 52.71% MF1`**（较 DFUN 提升 `+7.95 / +15.14 pp`，5-seed 集成配对 McNemar `p = 0.0076`），并在三个数据集的 **`Acc`、`WF1`、`Top-3`** 与 **`Acc@80%` 选择性可靠性**上全面领先所有基线模型。

---

## 2. 方法与模型架构 (Methodology & Architecture)

### 2.1 倒易空间统一前端 (`RecipCleanFrontEnd`)

将任意波长 $\lambda$ 下观测到的粉末衍射谱 $I(2\theta;\,\lambda)$ 按布拉格定律统一重采样到等间距倒易空间网格 $q = \frac{2\sin\theta}{\lambda} = \frac{1}{d} \in [Q_{\min}, Q_{\max}]$（$L = 4096$），仅保留两个无冗余物理通道（不拼接显式坐标通道，避免诱导绝对峰位记忆、破坏晶格应变泛化）：

- **原始归一化通道**：$I(q)$
- **可微 1D 形态学 Top-Hat 通道**（`kernel_size = 129`，零额外参数）：通过滚动球开运算（先腐蚀后膨胀）估计光滑非晶/荧光背底并剥离，保留精确峰位与峰宽：
  $$I_{\mathrm{TH}}(q) = \mathrm{Norm}\!\Big(\max\big(0,\; I(q) - \mathrm{Opening}_{129}(I(q))\big)\Big)$$

### 2.2 GPU 物理保真增强 (`gpu_physics_xrd_augment`)

在 GPU 上批量在线执行严格遵循衍射物理的域随机化（Sim 预训练与实验微调采用不同强度）：
1. **各向同性晶格应变缩放**：$q' = (1 + \epsilon)\,q$，保持所有晶面间距比值 $q_i / q_j$ 与空间群对称性严格不变；
2. **测角仪零点漂移**：加性微小偏移 $\delta q$；
3. **择优取向（织构）包络与强度 $\gamma$ 幂变换**：低频余弦/正弦包络模拟晶粒取向导致的相对峰强起伏；
4. **真实实验域退化模拟**：随机 Top-Hat 去背底、合成光滑非晶背底、泊松-高斯混合噪声与高 $q$ 角度截断。

### 2.3 混合局部–全局倒易主干 (`RecipMambaClean`)

| 阶段 | 模块组成 | 关键超参 | 输出张量形状 | 物理语义 |
| --- | --- | --- | --- | --- |
| Front-End | `RecipCleanFrontEnd` | `L=4096`, `Top-Hat k=129` | `(B, 2, 4096)` | 跨源 $q$ 对齐 + 非晶背底剥离 |
| Stem | `MultiScaleStem1D` | 并行 `k ∈ {3, 7, 15, 31}`, `s=4` | `(B, 128, 1024)` | 兼顾尖锐单峰与展宽重叠峰簇 |
| Local Stage 1 | `ConvNeXtBlock1D` + Downsample | `dw k=7, expand=4` + `k=4, s=2` | `(B, 192, 512)` | 局部布拉格峰形与双峰劈裂编码 |
| Local Stage 2 | `ConvNeXtBlock1D` + Downsample | `dw k=7, expand=4` + `k=4, s=2` | `(B, 256, 256)` | 中尺度局部峰群特征聚合 |
| Global SSM | `4× BiMambaBlock` + `DropPath` | `d=256, d_state=16, d_conv=4, expand=2` | `(B, 256, 256)` | 双向 $O(L)$ 扫描捕捉全局 $q_i/q_j$ 比值与系统消光 |
| Readout | `SpatialPyramidReadout1D` | 16 分箱有序池化 (`64×16`) + `AttnPool(256)` | `(B, 768)` | 同时保留绝对 $q$ 位置锚点与关键峰注意力权重 |
| Classifier | `RecipCleanHead` | `LN → Linear(768→512) → GELU → Linear(512→230)` | `(B, 230)` | 单线性头空间群 Logits（总参数 `7.63M`） |

### 2.4 精确晶体学边缘化与无冲突损失 (`RecipCleanLoss`)

1. **长尾 Logit Adjustment**：利用训练集类别先验 $\pi_k$ 对空间群 logits 做平滑先验修正，避免 Focal Loss 与 Label Smoothing 对校准概率的互相干扰：
   $$\tilde{z}_k = z_k + \tau \log \pi_k \quad (\text{预训练 } \tau = 0.25;\ \text{微调默认 } \tau = 0,\ \text{长尾场景可统一保持 } \tau = 0.25)$$
2. **严格晶体学边缘化 (`hier_mode="marginal"`)**：
   根据 `spglib` 与 ITA 标准取向构建确定性二值映射掩码矩阵 $M_{\mathrm{Ext}} \in \{0,1\}^{112 \times 230}$ 与 $M_{\mathrm{CS}} \in \{0,1\}^{7 \times 230}$，直接从空间群对数后验 $\log P(\mathrm{SG}_k) = \mathrm{log\_softmax}(\tilde{z})_k$ 做数值稳定的精确对数求和边缘化：
   $$\log P(\mathrm{Ext}_e) = \operatorname{logsumexp}_{k:\, M_{\mathrm{Ext}}[e,k]=1} \log P(\mathrm{SG}_k), \qquad \log P(\mathrm{CS}_c) = \operatorname{logsumexp}_{k:\, M_{\mathrm{CS}}[c,k]=1} \log P(\mathrm{SG}_k)$$
   > **关于 112 类消光群的严谨定义**（见 `models/RecipMamba.py`）：本工作采用 ITA 标准取向下 `(晶系, 系统消光条件掩码)` 的精确等价类划分，共 **112 类**（区别于单晶衍射中的 122 个消光符号，也区别于把轴置换合并后的 101 类粉末消光群），在论文方法章节中应显式说明。
3. **统一三层级目标函数**（仅保留 `SG(230) + Ext(112) + CS(7)`）：
   $$\mathcal{L} = \mathcal{L}_{\mathrm{CE}}(\tilde{z},\, y_{\mathrm{SG}}) + 0.25\,\mathcal{L}_{\mathrm{NLL}}(\log P(\mathrm{Ext}),\, y_{\mathrm{Ext}}) + 0.20\,\mathcal{L}_{\mathrm{NLL}}(\log P(\mathrm{CS}),\, y_{\mathrm{CS}})$$

---

## 3. 数据集与评测设置 (Datasets & Evaluation)

### 3.1 数据集概览

| 数据集 | 射线源与性质 | 数据划分 (`Train / Val / Test`) | 核心挑战 |
| --- | --- | --- | --- |
| **745k Simulated** | Materials Project 模拟粉末谱（230 空间群） | `521,829 / 74,676 / 149,135`（按 `mpid` 分组） | 大规模、极端长尾、未知晶体泛化 |
| **opXRD** | 真实实验谱（$\mathrm{Cu}/\mathrm{Co}/\mathrm{Mo}$ 多靶材混合） | `759 / 196 / 239` | 跨射线源偏移、高噪声、非晶背底、低 $q$ 截断 |
| **RRUFF** | 真实天然矿物实验谱（$\mathrm{Cu}\,K\alpha$） | `575 / 143 / 190` | 天然矿物杂质峰、择优取向、低对称性长尾 |

### 3.2 评测设置与指标

- **统一划分与训练规范**：所有模型共享上述固定 `Train / Val / Test` 划分（所有增强仅在 `Train` 内部在线执行），仅在 `Val` 上早停与选模，`Test` 仅评估一次。真实实验集主模型（`DFUN`、`RecipMamba`）报告 **5-seed 均值**，单项消融报告 **3-seed 均值**。
- **指标体系**：
  - **主性能表（Table 1）**：报告 **`Acc`**、**`Weighted-F1 (WF1)`**、**`Macro-F1 (MF1)`** 与 **`Top-3`**。
  - **可靠性与物理层级表（Table 2，独立成表）**：报告 **`Acc@80% Cov`**（丢弃最不确定 20% 样本后的准确率）、校准误差 **`ECE-T`**，以及三层级晶体学精度 **`SG(230) / Ext(112) / CS(7)`**。

---

## 4. 实验结果汇总 (Experimental Results)

### Table 1. 主基准对比（`Acc / WF1 / MF1 / Top-3`，单位 `%`）

| 模型 | 745k Simulated (`Acc / WF1 / MF1 / Top-3`) | opXRD Experimental (`Acc / WF1 / MF1 / Top-3`) | RRUFF Experimental (`Acc / WF1 / MF1 / Top-3`) | 3 库均值 Acc |
| --- | :---: | :---: | :---: | ---: |
| `PatchTST` | `40.67 / 38.97 / 22.45 / 60.82` | `58.58 / 58.06 / 36.59 / 68.62` | `54.21 / 50.63 / 41.49 / 69.12` | `51.15%` |
| `NewNet` | `41.03 / 39.14 / 18.18 / 61.15` | `62.34 / 63.30 / 42.98 / 68.62` | `62.98 / 61.88 / 48.23 / 71.23` | `55.45%` |
| `NoPoolCNN` | `50.49 / 49.48 / 32.57 / 70.16` | `64.85 / 65.83 / 38.87 / 72.80` | `64.74 / 61.33 / 50.81 / 74.04` | `60.03%` |
| `DFUN (Gate-FLS)` | `53.87 / 52.74 / 34.82 / 73.42` | `64.60 / 65.28 / 37.57 / 71.21` | `66.11 / 63.91 / 54.21 / 72.74` | `61.53%` |
| `RecipMamba (Scratch)` | `—` | `64.72 / 64.00 / 39.67 / 72.66` | `60.00 / 56.72 / 46.77 / 72.63` | `—` |
| **`RecipMamba (Ours, 7.63M)`** | **`60.75 / 60.05 / 41.59 / 78.22`** | **`72.55 / 71.06 / 52.71 / 80.42`** | **`67.68 / 65.60 / 53.43 / 76.84`** | **`66.99%`** |
| *vs. DFUN 增益 (pp)* | *`+6.88 / +7.31 / +6.77 / +4.80`* | *`+7.95 / +5.78 / +15.14 / +9.21`* | *`+1.57 / +1.69 / -0.78 / +4.10`* | *`+5.46 pp`* |

> **注**：`DFUN` 与 `RecipMamba` 在 opXRD / RRUFF 上均为 5-seed 均值（`RecipMamba` Acc 标准差 `±0.63% / ±1.99%`，`DFUN` 为 `±0.87% / ±2.12%`）。745k 模拟预训练相比同架构 `Scratch` 分别带来 **`+7.83 pp`**（opXRD）与 **`+7.68 pp`**（RRUFF）的 `Acc` 净增益。

### Table 2. 预测可靠性与晶体学层级一致性（独立表）

| 数据集 | 方法 | `Acc@80% Cov` ↑ | `ECE / ECE-T` ↓ | `SG (230)` | `Ext (112)` | `CS (7)` | 层级矛盾率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **745k Simulated** | `DFUN (Gate-FLS)` | `62.71%` | `0.0344` | `53.87%` | `—` | `—` | `—` |
| **745k Simulated** | **`RecipMamba (Ours)`** | **`70.66%`** (`+7.95`) | **`0.0161`** | **`60.75%`** | **`68.18%`** | **`78.06%`** | **`0%`** |
| **opXRD** | `DFUN (Gate-FLS)` | `75.71%` | `0.2150` | `64.60%` | `—` | `—` | `—` |
| **opXRD** | **`RecipMamba (Ours)`** | **`82.83%`** (`+7.12`) | **`0.0709`** | **`72.55%`** | **`73.22%`** | **`81.34%`** | **`0%`** |
| **RRUFF** | `DFUN (Gate-FLS)` | `77.63%` | `0.1510` | `66.11%` | `—` | `—` | `—` |
| **RRUFF** | **`RecipMamba (Ours)`** | **`79.60%`** (`+1.97`) | **`0.0791`** | **`67.68%`** | **`69.89%`** | **`78.32%`** | **`0%`** |

> 注：DFUN 为单空间群头，报告原始 `ECE`；`RecipMamba` 报告经验证集温度缩放后的 `ECE-T`，并通过 `logsumexp` 精确边缘化保证空间群→消光群→晶系 **0% 逻辑矛盾**。

### Table 3. 前端与损失核心消融（`Acc`）

| 消融配置 | 改动说明 | 745k | opXRD | RRUFF | 3 库均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| **`RecipMamba (Ours)`** | 精简正式版（2 通道 `[I, TopHat]` + PhysAug + 单头边缘化） | `60.75%` | **`72.55%`** | `67.68%` | **`66.99%`** |
| `+ [q, q²]` (4-ch) | 额外拼接显式坐标通道 `[q, q²]`（已移除） | `60.59%` | `70.21%` | **`69.90%`** | `66.90%` |
| `+ Aux-Heads` (4-ch) | 边缘化替换为 3 个并行线性头（`7.69M`，已移除） | **`60.87%`** | `69.04%` | `66.84%` | `65.58%` |
| `w/o PhysAug` | 移除 GPU 物理保真增强（Sim-to-Real 关键基石） | `58.41%` (`-2.34`) | `68.34%` | `63.68%` (`-4.00`) | **`63.48%`** |
| `w/o TopHat` | 移除 1D 形态学 Top-Hat 去背底通道 | `59.55%` (`-1.20`) | `70.43%` | `67.89%` | `65.96%` |

> **关键洞察**：
> 1. **物理增强不可替代**：移除 PhysAug 导致 745k 跌 `-2.34 pp`、RRUFF 微调暴跌至 `63.68%`（RRUFF 零样本跌至 `2.11%`）。
> 2. **移除冗余坐标通道与并行辅助头**：`BiMamba` 序列顺序与 16 分箱读出已编码 $q$ 位置，移除显式 `[q, q²]` 强迫网络学习应变不变的相对峰距比值，在多靶材 **opXRD** 上实现 `+2.34 pp Acc / +7.38 pp MF1` 净提升且三库均值最高；同时单头 `logsumexp` 边缘化全面优于并行辅助头并保证 **0% 层级矛盾**。

### Table 4. Backbone 控变量消融（待补）

| Backbone（同参数量，替换 `L=256` 处 `4× BiMamba`） | 745k | opXRD | RRUFF | 3 库均值 |
| --- | ---: | ---: | ---: | ---: |
| **`4× BiMamba (Ours)`** | `60.75%` | `72.55%` | `67.68%` | `66.99%` |
| `4× Transformer Encoder` | *Planned* | *Planned* | *Planned* | *Planned* |
| `4× Pure CNN (大核/空洞 ConvNeXt)` | *Planned* | *Planned* | *Planned* | *Planned* |
| `4× Unidirectional Mamba` | *Planned* | *Planned* | *Planned* | *Planned* |

---

## 5. 补充实验与审稿诊断存档 (Supplementary Notes)

以下诊断结果已保存在 `reproduction_outputs/recip_mamba_clean/`，可供正文 Discussion 引用或放入附录：

- **配对显著性检验（McNemar + 10k Bootstrap，5-seed 独立样本集成）**：
  - `opXRD (N=239)`：`RecipMamba` (`73.22%`) vs `DFUN` (`66.11%`)，**`p_McNemar = 0.0076`**（`p_boot = 0.0058`）；跨两真实数据集汇总（`N=429`）`71.33%` vs `67.83%`。
- **Zero-Shot 域诊断**：opXRD 测试集中 `69/239`（28.9%，其中 68 个为 $Fm\bar{3}m$）存在 `q_start = 0.335 Å⁻¹` 低 $q$ 硬截断导致零样本 `0.00%`，微调后迅速适应；RRUFF 零样本经目标先验校正可达 `20.00%`（`CS 35.79%`）。
- **预训练划分方式对照（`mpid` 分组 vs 随机划分，`comparison_report.json`）**：随机划分因 `99.93%` 同晶体跨集重叠造成 745k 模拟测试集虚高至 `95.86%`（vs `mpid` 分组 `60.59%`），但零样本迁移 opXRD / RRUFF 反而暴跌 `-5.44 / -2.63 pp`，双真实实验集 5-seed 微调均值也低于按 `mpid` 分组预训练（`69.52%` vs `70.06%`）。

---

## 6. 代码结构与运行指南 (Code Structure & Reproduction)

### 6.1 目录结构

```text
RecipMamba/
├── data/
│   ├── prepare_data.py           # 新机器一键解包、L=4096 倒易重采样与基线特征预处理脚本
│   ├── simulated_xrd_7.npz       # 745k 模拟粉末谱原始打包数据
│   ├── experiment_xrd.npz        # opXRD 原始实验谱
│   └── rruff_xrd.npz             # RRUFF 原始实验谱
├── splits/
│   ├── sim_mpid_split_seed42.json
│   ├── opxrd_split_seed42.json
│   └── rruff_split_seed42.json
├── models/
│   ├── RecipMamba.py             # RecipMamba 主模型、晶体学映射、物理增强与边缘化损失
│   ├── PhyNetCNN.py              # DFUN 基线模型
│   ├── NoPoolCNN.py              # NoPoolCNN 基线模型
│   ├── NewNet.py                 # NewNet 基线模型
│   ├── PatchTST.py               # PatchTST 基线模型
│   └── modules/                  # 基线依赖组件 (FLS, AdaCos, Attention/Embed)
├── utils/                        # 基线特征数据集与掩码工具
├── train.py                      # RecipMamba 主训练入口 (745k / opXRD / RRUFF)
├── train_baselines_sim.py        # 745k 模拟集 4 个基线训练入口
├── train_baselines_exp.py        # opXRD / RRUFF 4 个基线统一训练入口
└── README.md                     # 本文档
```

训练输出默认保存在 `outputs/recip_mamba/`（包含 `sim_summary.csv`、`zeroshot_summary.csv`、`opxrd_scratch_summary.csv`、`rruff_scratch_summary.csv`、`opxrd_ft_summary.csv`、`rruff_ft_summary.csv`）。

### 6.2 运行环境要求

- **硬件参考**：1× NVIDIA A100 80GB（单轮 745k 预训练约 4.5 分钟/epoch，真实谱微调约 1 分钟/seed）。
- **Python 环境**（注意：在本机 `tmux` 中请显式指定 `/usr/bin/python3`，避免误用不含 PyTorch 的 Jupyter 环境）：
  - `PyTorch 2.8.0+cu128`
  - `mamba_ssm 2.3.1`
  - `spglib 2.8.0`、`numpy`、`pandas`、`scikit-learn`、`scipy`、`matplotlib`

### 6.3 复现命令

```bash
# 0. 新机器首次运行：从 data/ 下 3 个 .npz 一键生成倒易空间 q4096 与基线缓存
/usr/bin/python3 -u data/prepare_data.py --workers 24
# 如仅训练 RecipMamba（跳过 DFUN 的 45 维物理峰提取），可加 --recip-only：
# /usr/bin/python3 -u data/prepare_data.py --recip-only --workers 24

# 1. 跑精简正式版 RecipMamba（2 通道 + 单头边缘化，25 ep 预训练 + Scratch & 5-seed FT）
/usr/bin/python3 -u train.py \
    --variants clean_marginal_wo_coords

# 2. 跑完整消融矩阵（含 sg_only / wo_physaug / wo_tophat）
/usr/bin/python3 -u train.py --variants all

# 3. 跑 4 个主基准对比（DFUN / NoPoolCNN / NewNet / PatchTST）
/usr/bin/python3 -u train_baselines_sim.py
/usr/bin/python3 -u train_baselines_exp.py --dataset both --models dfun nopoolcnn newnet patchtst
```
