# 实验五：多模态情感分析（Multimodal Sentiment Analysis）

给定一条推文的**文本**与**配图**，预测三分类情感标签：`positive` / `neutral` / `negative`。
本仓库包含完整可复现的数据处理、特征提取、模型实现、对比/消融实验、测试集预测与错误分析代码，以及实验报告。

- 实验报告：[`report/report.pdf`](report/report.pdf)（LaTeX 源文件 `report/report.tex`，7 页）
- 测试集预测结果：[`outputs/test_predictions.txt`](outputs/test_predictions.txt)
- GitHub 地址：<https://github.com/begonialavender/homework1/tree/作业5>（仓库 `homework1` 的 `作业5` 分支，代码位于 `5/` 目录）

---

## 1. 结果速览（验证集 800 条，3 个随机种子均值 ± 标准差）

| 模型 | 输入 | Acc (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---|---:|---:|---:|
| 基线：CLIP 文本专家 | 文本 | 72.42 ± 0.16 | 57.40 ± 0.35 | 70.36 |
| 基线：Twitter-RoBERTa 情感模型 | 文本 | 73.08 ± 0.31 | 57.68 ± 0.39 | 71.01 |
| 异构双文本专家（CLIP + RoBERTa） | 文本 | 74.29 ± 0.62 | 60.17 ± 0.99 | 72.40 |
| CLIP 视觉专家（原图 + 水平翻转平均） | 图像 | 75.88 ± 0.37 | 60.31 ± 0.34 | 73.80 |
| Concat 融合（CLIP-only 特征） | 文本+图像 | 78.04 ± 0.31 | 65.42 ± 0.10 | 76.92 |
| 门控融合（CLIP-only 特征） | 文本+图像 | 77.92 ± 0.36 | 64.71 ± 1.22 | 76.82 |
| **GIF-Hybrid（最终模型，3 种子平均）** | 文本+图像 | **79.42 ± 0.16** | **67.54 ± 1.44** | **78.57** |
| **GIF-Hybrid（3 模型概率平均集成）** | 文本+图像 | **79.75** | **68.28** | **78.88** |
| CAF-CLIP（LoRA + 双向跨模态注意力，端到端微调） | 文本+图像 | 78.50 | 66.83 | 77.68 |

> 说明：验证集按 80/20 分层抽样由 `train.txt` 固定划分（seed=42，3200/800，`outputs/split.json`）。
> 最终模型 = **异构双文本专家（CLIP 文本 512d + Twitter-RoBERTa 768d）+ CLIP 视觉专家（512d，原图/翻转平均）
> + 门控交互融合（`aux-weight=0`）**，仅 0.93M 可训练参数。

更多结果（全部融合方式、损失函数、文本清洗、模态 dropout、辅助损失、图像翻转等消融）见
`outputs/results/summary.csv` 与报告第 3.4 节。

---

## 2. 代码文件结构

```
5/                              # homework1 仓库 作业5 分支中的目录
├── README.md
├── requirements.txt            # 精确依赖版本（Python 3.11 / torch 2.6.0+cu124 等）
├── .gitignore                  # 忽略原始数据、特征缓存、检查点、日志
├── src/
│   ├── data.py                 # 读取 train/test、文本清洗 clean_text、固定分层划分 make_split
│   ├── features.py             # 提取并缓存冻结 CLIP 文本/图像(含水平翻转)特征
│   ├── roberta_features.py     # 提取并缓存 Twitter-RoBERTa 概率/logits/均值池化特征
│   ├── models.py               # MLPExpert、FeatureFusion(concat/late/film/gated/cgate)、LoRA、CAFCLIP
│   ├── losses.py               # CE / 加权 CE / Focal / Label Smoothing 损失与 Acc/Macro-F1 指标
│   ├── train_head.py           # 冻结特征上的训练：多种子、模态/融合/预处理消融、保存检查点
│   ├── finetune.py             # CAF-CLIP 端到端微调（LoRA / frozen / full、AMP、图像增强、TTA）
│   ├── predict.py              # CAF-CLIP 检查点验证/测试预测（支持多检查点概率平均）
│   ├── predict_frozen.py       # 冻结特征模型检查点验证/测试预测（支持多种子集成）
│   └── analyze.py              # 汇总结果表、绘制报告图、导出 bad case 与错误样例拼图
├── scripts/
│   └── run_frozen_experiments.py  # 一键复现全部冻结特征对比与消融实验
├── outputs/
│   ├── split.json              # 固定的训练/验证集 guid 划分
│   ├── test_predictions.txt    # 提交用测试集预测（guid,tag，共 511 行 + 表头）
│   ├── results/                # 所有实验的 JSON 结果、summary.csv、bad_cases.csv、验证/测试概率 npz
│   ├── figures/                # 报告图表（pdf/png/jpg）
│   ├── features/               # （不提交）特征缓存
│   └── ckpt/                   # （不提交）模型检查点
└── report/
    ├── report.tex              # LaTeX 源文件（xelatex + ctex）
    └── report.pdf              # 提交报告（≤ 8 页，7 页）
```

原始数据（`data/`、`train.txt`、`test_without_label.txt`）**不包含在仓库中**。使用前请把课程提供的
`project5.zip` 解压到项目根目录，使 `train.txt`、`test_without_label.txt` 与 `data/` 位于 `5/` 下。

---

## 3. 运行环境

- 操作系统：Windows 11（Linux 同样可用）
- Python 3.11.9
- GPU：NVIDIA GeForce RTX 3050 Laptop 4 GB（CUDA 12.4），无 GPU 时冻结特征实验也可在 CPU 运行
- 主要依赖（完整见 `requirements.txt`）：

```bash
pip install -r requirements.txt
```

| 包 | 版本 |
|---|---|
| torch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| transformers | 5.27.0 |
| huggingface_hub | 2.6.0 |
| pillow / numpy / pandas / scikit-learn | 12.3.0 / 2.3.5 / 2.3.3 / 1.9.1 |
| tqdm / matplotlib | 4.67.1 / 3.10.8 |

依赖的两个预训练模型（首次运行自动下载并缓存到 `~/.cache/huggingface`）：

1. `openai/clip-vit-base-patch32`（约 605 MB）
2. `cardiffnlp/twitter-roberta-base-sentiment-latest`（约 501 MB）

若直连 HuggingFace 超时，可设置镜像并隔离网络限流：

```bash
export HF_ENDPOINT=https://hf-mirror.com        # Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
```

下载完成后可设置 `HF_HUB_OFFLINE=1` 离线运行。Windows 下使用 transformers 5.x 训练/推理时，代码已自动设置
`USE_HUB_KERNELS=NO`（见第 6 节问题 3）。

---

## 4. 完整执行流程

以下命令均在 `5/` 根目录执行（Windows bash；PowerShell 下把 `export X=Y` 换成 `$env:X="Y"`）。

### 步骤 0：准备数据

将 `project5.zip` 解压到当前目录，确认存在 `data/`、`train.txt`、`test_without_label.txt`。

### 步骤 1：提取冻结特征（GPU 约 2 + 3 分钟）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python src/features.py --out outputs/features/clip_b32_raw.npz --flip
python src/features.py --out outputs/features/clip_b32_clean.npz --flip --clean   # 文本清洗消融用（可选）
python src/roberta_features.py
```

产物：`clip_b32_raw.npz`（guids、text 512d、image 512d、image_flip 512d）、`clip_b32_clean.npz`、
`roberta_twitter.npz`（guids、probs、logits、meanpool 768d、cls 768d）。

### 步骤 2：训练最终模型（GIF-Hybrid，3 种子，CPU/GPU 约 1–3 分钟）

```bash
export HF_HUB_OFFLINE=1
python -m src.train_head \
  --features outputs/features/clip_b32_raw.npz --extra-text outputs/features/roberta_twitter.npz \
  --flip --modality both --fusion gated --aux-weight 0 \
  --lr 5e-4 --wd 0.05 --dropout 0.5 --epochs 50 --label-smoothing 0.1 --select acc \
  --seeds 42 43 44 --save-dir outputs/ckpt/frozen --save-prefix hybrid_gated_noaux \
  --out outputs/results/final_hybrid.json
```

### 步骤 3：验证集评估与测试集预测（3 模型 softmax 概率平均）

```bash
python -m src.predict_frozen --mode val \
  --ckpts outputs/ckpt/frozen/hybrid_gated_noaux_seed42.pt outputs/ckpt/frozen/hybrid_gated_noaux_seed43.pt outputs/ckpt/frozen/hybrid_gated_noaux_seed44.pt \
  --out-npz outputs/results/val_probs_final.npz

python -m src.predict_frozen --mode test \
  --ckpts outputs/ckpt/frozen/hybrid_gated_noaux_seed42.pt outputs/ckpt/frozen/hybrid_gated_noaux_seed43.pt outputs/ckpt/frozen/hybrid_gated_noaux_seed44.pt \
  --out-pred outputs/test_predictions.txt --out-npz outputs/results/test_probs_final.npz
```

预期输出：`VAL acc 0.7975 | macro_f1 0.6828 | weighted_f1 0.7888`；
`test_predictions.txt` 共 512 行（表头 + 511 条），标签分布 positive 306 / negative 169 / neutral 36。

### 步骤 4：复现全部对比与消融实验（约 10 分钟）

```bash
python scripts/run_frozen_experiments.py
```

`EXPERIMENTS` 字典列出 19 组受控实验（单模态、清洗、翻转、4 种融合结构、损失函数、模态 dropout、辅助损失）。
也可只运行其中几组：

```bash
python scripts/run_frozen_experiments.py frozen_text_raw frozen_hybrid_late_flip
```

### 步骤 5：汇总、作图与错误分析

```bash
python src/analyze.py
```

生成 `outputs/results/summary.csv`、`outputs/results/bad_cases.csv`、
`outputs/figures/fig_comparison.pdf`、`fig_diagnostics.pdf`、`fig_badcases.jpg`。

### 步骤 6（可选）：CAF-CLIP 端到端 LoRA 微调

```bash
# 主实验：门控融合 + 跨模态注意力，6 轮（约 11 分钟）
python -m src.finetune --tag cafclip_base --epochs 6 --seeds 42 --eval-tta \
  --ckpt-dir outputs/ckpt --out outputs/results/ft_base.json
# 变体：Late 融合 + 图像增强，8 轮（约 11 分钟）
python -m src.finetune --tag cafclip_late_aug --fusion late --epochs 8 --aug --seeds 42 \
  --eval-tta --ckpt-dir outputs/ckpt --out outputs/results/ft_late_aug.json
# 用检查点推理（示例）
python -m src.predict --mode val --ckpts outputs/ckpt/cafclip_base_seed42.pt --tta \
  --out-npz outputs/results/val_ft_base.npz
```

### 步骤 7（可选）：重新编译报告

```bash
cd report && xelatex report.tex && xelatex report.tex   # 需要 TeX Live / MiKTeX（含 ctex）
```

---

## 5. 方法摘要

1. **冻结特征**：CLIP ViT-B/32 视觉特征（原图与水平翻转平均后 L2 归一化）、CLIP 文本特征（512d）、
   Twitter-RoBERTa-base-sentiment 的均值池化隐状态（768d）；所有特征 L2 归一化，文本侧拼接为 1280d。
2. **模态专家**：`LayerNorm → Linear → GELU → Dropout(0.5) → Linear → GELU → Dropout(0.5)`，输出 256d 嵌入。
3. **门控交互融合**：`g = σ(W_g [e_t; e_v; e_t ⊙ e_v])`，`z = g ⊙ e_t + (1−g) ⊙ e_v`，
   分类器输入 `[z; e_t ⊙ e_v]`（512d）→ 3 类。
4. **训练**：AdamW lr 5e-4 / wd 0.05，余弦退火 50 轮，batch 64，label smoothing 0.1，dropout 0.5，
   不施加辅助单模态损失；3 种子 42/43/44 按验证 Acc 选最优轮次，测试按概率平均集成。
5. **CAF-CLIP 探索**：在冻结 CLIP 的注意力/MLP 投影上注入 LoRA（r=8, α=16）+ 双向跨模态注意力
   （文本 token 看图像 patch，图像 CLS 看文本 token）+ 门控融合 + 模态 dropout + 辅助头，AMP fp16 端到端训练。

### 主要实验结论

- 多模态融合（79.42%）显著优于仅文本（74.29%）与仅图像（75.88%）：融合有效。
- 在相同 CLIP 特征与配方下，异构文本专家（CLIP + Twitter-RoBERTa）使纯文本 +1.87、融合 +1.12 Acc。
- 图像水平翻转特征平均稳定提升 +0.7～1.1 Acc；文本清洗对 CLIP 文本 Macro-F1 +1.0，但最终模型用原始文本。
- 辅助单模态损失在异构专家上反而有害（去掉后 Acc +0.38、Macro-F1 +1.6），最终设 `aux-weight=0`。
- 门控在 L2 归一化输入上退化为近似常数（std 0.006），主要增益来自专家互补、乘性交互项与强正则；
  尝试的置信度感知门控 cGate Acc 79.54 但 Macro-F1 仅 0.643，未采用。
- 端到端 CAF-CLIP LoRA 微调在 3200 条训练样本上最高 78.50%，未超过冻结异构融合（79.42%），
  且“仅图像”分支（79.37%）高于融合，说明小样本噪声数据上冻结强特征 + 轻量融合更稳。

---

## 6. 遇到的问题（Bug）与解决

| # | 现象 / 报错 | 原因 | 解决 |
|---|---|---|---|
| 1 | `Can't pickle local object 'make_collate.<locals>.collate'` / `EOFError`（Windows DataLoader `num_workers>0`） | spawn 子进程无法 pickle 函数内闭包 | 改为模块级可调用类 `Collate`（`src/finetune.py`） |
| 2 | `'BaseModelOutputWithPooling' object has no attribute 'shape'` | transformers 5.x 中 `get_text_features` / `get_image_features` 返回输出对象而非 Tensor | 读取 `.pooler_output`（512d 投影）；词元级用 `text_model`/`vision_model` 的 `last_hidden_state` 再过 projection |
| 3 | 训练时 `OSError: [Errno 22] Invalid argument: ...python.exe`（`kernels` / `platform.lib_ver()`） | transformers 5.x 自动 hub kernelization 在 Windows 上失败 | 脚本入口 `os.environ.setdefault("USE_HUB_KERNELS","NO")`；预下载后 `HF_HUB_OFFLINE=1` |
| 4 | `ConnectTimeout (WinError 10060)`；镜像 `429 Too Many Requests`；`does not appear to have a file named pytorch_model.bin` | 直连 HF 超时；`snapshot_download` 的 `allow_patterns` 漏掉权重文件 | `HF_ENDPOINT=https://hf-mirror.com` 下载并重试；补全 `pytorch_model.bin` 模式；之后离线加载 |
| 5 | `RuntimeError: Tensors must have same number of dimensions: got 2 and 3` | `visual_projection` 输出 [B,50,512]，交叉注意力输出 [B,1,512] 未压缩 | `v_vec = v_vec[:, 0]`（`src/models.py`） |
| 6 | 冻结特征 MLP 1–3 轮即过拟合；按 Macro-F1 选模导致高 F1 / 低 Acc | 小样本 + 模型容量相对大；选模指标不一致 | dropout 0.5、wd 0.05、lr 5e-4、label smoothing 0.1、余弦退火、按验证 Acc 选模；3 种子报告 |
| 7 | 门控输出几乎为常数（std 0.003–0.006） | L2 归一化后门控输入尺度小、两模态都可靠，任务损失无样本级切换动力 | 实现概率空间 cGate 对比实验（未提升 Macro-F1）；报告如实说明门控退化，保留交互项与强正则 |
| 8 | 4 GB 显存无法全参微调 | 模型 156M 参数 + 优化器状态 + 激活 | 冻结特征缓存 + LoRA（6.03M 可训练）+ AMP fp16 + batch 16 |
| 9 | 文本截断到 141 字符、emoji 变成“?”、URL/@ 占 token | 原始数据预处理 | `clean_text` 清洗并做消融；RoBERTa 已面向推文训练，最终模型保留原始文本 |

---

## 7. 参考的仓库与论文

1. A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
   权重/实现：HuggingFace `openai/clip-vit-base-patch32`（`transformers` CLIP）。
2. F. Barbieri et al., *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*, Findings of EMNLP 2020.
   权重：`cardiffnlp/twitter-roberta-base-sentiment-latest`。
3. Y. Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019.
4. E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
5. A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
6. HuggingFace Transformers 文档：<https://huggingface.co/docs/transformers>；scikit-learn 指标实现。
7. README 格式参考（课程提示）：<https://github.com/RecklessRonan/GloGNN/blob/master/readme.md>。

---

## 8. 提交物对应关系

| 提交项 | 位置 |
|---|---|
| 代码 | 本仓库（`src/`、`scripts/`、`requirements.txt`、`README.md`） |
| 报告（PDF，≤8 页，实为 7 页） | `report/report.pdf`（源：`report/report.tex`） |
| 测试集结果文件 | `outputs/test_predictions.txt`（把 `test_without_label.txt` 中 `null` 替换为 positive/neutral/negative） |

> 提交文件已按课程要求命名为 `10245501486-田朴序-实验五`，报告第一页已填写学号、姓名、日期与 GitHub 地址。
> **请勿把原始数据（`data/`、`train.txt`、`test_without_label.txt`）打包提交。**
