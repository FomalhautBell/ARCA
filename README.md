# ARCA

噬菌体基因组中**功能相关基因**的识别与解释。

核心问题不是"这个簇好不好"，而是**簇内哪些基因互相依赖、依赖多强**——这才能直接指导实验（敲除哪个、和谁一起看）。
做法：用整条基因组做上下文，遮住一个基因（或一对基因），看目标基因的家族还能被找回多少；遮住 i 后 j 恢复得越差，说明 j 越依赖 i。

| 部分 | 位置 | 说明 |
| --- | --- | --- |
| **ORF-RoPE 上下文编码器**（主线） | `code/`、`Eval/`、`training/`、`logs/`、`reports/`、`figures/` | 需要 PyTorch、ESM-C 和 GPU；依赖度计算见 `code/score.py`；下面是完整训练报告 |
| FGN-CLI（可选的粗筛） | `FGN-CLI.sh`、`scripts/`、`calc_weights_rs/`、`gbkit.py` | 窗口相似度 + Leiden 聚类，纯 CPU（Python + Rust）；Rust 扩展用 `cd calc_weights_rs && maturin develop --release` 安装 |

FGN-CLI 流程：`preprocess.py` → `extract_windows.py` → `calc_weights.py` → `run_leiden.py` → `merge_clusters.py`。

---

# ORF-RoPE · 噬菌体 ORF 上下文模型（2026-10 训练与评估快照）

![loss](figures/loss_curve.png)

本分支是 [ARCA](https://github.com/FomalhautBell/ARCA) 的**孤儿分支**（orphan branch，和 `main` 没有共同历史），
归档 `261015ORFRoPE` 项目 2026-10-18 收尾时的代码、结果、日志与图件。
原始工作目录：`svr48: /data/tangchuqi/261015ORFRoPE`（原本不在 git 管理下，这次是第一次进版本控制）。
内容基本原样搬运：删掉了 `__pycache__/`、`*.pyc`、`*.pid`、`training/main` 的权重和 `bin/skani`，另外补了这份 README 和 `figures/`。

---

## 1. 训练在什么基础上

**上游数据（只读，不在本仓库）**

| 来源 | 内容 |
| --- | --- |
| `/data/tangchuqi/2604MICRO` | PHROG 四层蛋白家族库（medoid 向量 + `target_clusters.tsv`）与 `ESMPCA/family_medoid_pca128_v1` 的 PCA-128 数组 |
| `/data/tangchuqi/All_Phages` | 噬菌体基因组 FASTA / 基因表 / 蛋白序列，训练样本的 ORF 全部来自这里 |

**每个 ORF 的输入特征**

蛋白序列 → **ESM-C 600M** 嵌入 → 冻结的 **PCA-128** 变换 → 按家族库统计量做的**逐维标准化**（scaler 在 `bank/scaler.npz`，冻结）。
也就是说：编码器本身**完全从零训练**，不加载任何预训练 transformer 权重，预训练语义只通过 ESM-C → PCA-128 这一步作为固定特征注入。

**家族库（retrieval bank，`code/prepare_bank.py` 生成）**

共 **967,224** 个家族，每层一个 128 维 medoid 向量和一个家族大小：

| 层 | 家族数 |
| --- | ---: |
| phrog | 35,728 |
| ephrog | 49,793 |
| bphrog | 38,631 |
| ophrog | 843,072 |

家族大小用来算 `logQ = log(size / Σsize)`，在采样 softmax 里做 popularity 校正。

**模型（`code/model.py`）**

12 层 pre-LN Transformer，宽 768，12 头，FFN 3,072，**双向 RoPE**（无 causal mask），最长 1,024 个 ORF token。
每个 token = `MLP(PCA-128)` + kind embedding（pad / known / orphan / singleton）+ 4 维数值特征（log 家族大小、家族离散度、log ORF 长度、contig 端点）
+ strand embedding（无序模式不加）+ **inter-ORF 距离偏置**（把相邻 ORF 之间的 bp gap 累积成基因组坐标，取 `floor(log2(距离+1))` 分 32 桶，
作为加性 bias 加进 attention）。被掩码的 ORF 整个特征换成可学习的 mask token。
输出是 L2 归一化的 128 维向量，与家族库做**余弦检索**，温度可学（初始 0.07，clamp 到 0.02–1.0）。
参数量 ≈ 86 M（12 × 768 的 encoder，embedding 很小，家族库本身不占参数）。

## 2. 怎么训练的

**样本**：一条 contig 上 ≤1,024 个 ORF 的滑窗。batch = 4 条 contig，梯度累积 8 ⇒ 每步 32 条窗口。
每个 batch：50% 概率把整条 contig 反向倒序并翻转链号（距离绝对值不变），30% 概率切成 unordered（去掉 RoPE 和 strand，退化成集合模型）。

**掩码**（`training.py: sample_mask`）：一半按比例（随机 0–100% 的成员），一半按 k 值
（60% k∈1–3、25% k∈4–5、15% k∈6–8）；位置结构 55% 随机、20% 连续块、10% 同家族、15% 空间近邻。

**目标**（`training.py: retrieval_loss`）：采样 softmax 检索损失。
正样本 = 被掩码 ORF 的家族标签；候选 = 本步所有正样本家族 ∪ 4,096 个按 `Q` 抽的随机负样本；
打分 `cos(q, bank) / T − logQ`，交叉熵；被掩码的 ORF 是 orphan（kind = 2）时权重 0.3、known / singleton 权重 1.0；
再加 0.05 × (1 − cos) 的余弦回归项。本轮**没有**用 hard negatives（需要完整近邻表，见第 8 节）。

**优化**：AdamW（β = 0.9 / 0.98，weight decay 0.05），bf16 autocast，梯度裁剪 1.0；
warmup 2,000 步线性升到 3e-4，然后 cosine 衰减到 3e-5。seed 261015。

**数据课程**（`runs.jsonl` 里逐条记录）：

| 阶段 | step | 数据 | 规模 |
| --- | --- | --- | --- |
| stage-0 | 1 – 50 | 小快照 | 1,446 example / 1,388 簇 |
| stage-1 | 51 – 5,600 | 5,000 个基因组，每个 ANI 簇取一条代表 | 4,766 训练簇 / 234 验证簇 |
| 全量 | 5,601 – 200,000 | `datasets/full` | 248,466 example / 40,622 训练簇 / 2,131 验证簇 |

切换是自动的：只有当全量 manifest 报告 `errors == 0` 且所有基因组转换完成时，才在下一个存档点切过去（`completed_manifest`）。
训练驱动会拒绝任何跨 split 的 ANI 簇（同一簇出现在 train/val 里直接报错并退出），验证集因此是**簇不相交**的。
每 200 步算一次验证（8 个 batch），每 200 步存一次档，全程 65.8 小时。

## 3. loss 曲线

左图是全流程（train 用 200 步中位数看趋势，细线是逐步原始值；验证集切换点在 step 5,600，橙色是 stage-1 阶段）。
右图只保留切到全量验证集之后的点（2,131 个 ANI 簇），因为 stage-1 的 234 簇验证集和它不是同一个分布，**不可直接比较**。

| step | train_loss | val_loss |
| ---: | ---: | ---: |
| 1 | 11.600 | — |
| 50 | 8.557 | 8.399 |
| 5,600 | 5.819 | 5.710（仍是 stage-1 验证集） |
| 5,800 | — | 7.371（换成全量验证集后的第一次） |
| 10,000 | 6.001 | 7.260 |
| 50,000 | 3.764 | 6.816 |
| 100,000 | 2.981 | 6.525 |
| 150,000 | 3.642 | 6.378 |
| 200,000 | 2.739 | 6.225 |

按 2 万步窗口取均值：train **6.24 → 3.50**（单调下降，末端 18 万步窗口 3.503）；
全量验证集 **7.37 → 6.23**（step 5,800 第一次测量，右图 rolling 均值）。

几点读法：

- 曲线在 step 5,600 有个 +1.5 的台阶，那是**换了验证集**，不是变差。
- 全量验证集上从 7.37 降到 6.23（−1.14），但 **150k 之后 30,000 步只降了 0.15**（6.378 → 6.225），右图 rolling 均值已经走平 ⇒ 这轮 200k 步基本饱和，继续加步数收益很小。
- `progress.json` 里的 `best_val_loss = 5.710` 是 **stage-1 验证集**上的最小值，切换后不可比，别当成全量验证集的最优值。
- train 与 val 的口径不同（train 是当步随机掩码 + 当场随机负样本的即时损失，val 是 8 个 batch 的均值），差 2.7 不能直接当泛化 gap 读；但 train 3.5 / val 6.2 的并列仍然提示「继续堆步数不如换目标函数或换数据」。
- 逐 step 原始数据在 `training/main/loss.jsonl`（200,000 行，含 lr / masked 数 / grad_norm / 已耗时 / UTC 时间戳），图里没有做任何平滑以外的处理。
  仓库里以 **`training/main/loss.jsonl.gz`** 存放（8.6 MB，解压后 56.99 MB，200,000 行），还原：`gunzip -k training/main/loss.jsonl.gz`。
  解压后 sha256 = `74e580881a03bf2bcac3b8af7b93070b2089740483008d3afd7972a3e9785e67`。

## 4. 结果（step 200,000 checkpoint）

已知模块基准 B1：λ / T4 / T7 上 16 个文献支持的模块，取其中 13 个可评估，
每个模块对 100 组同基因组、同 k 的随机 ORF 对照（seed 261018），读数是「成员家族在联合掩码下的平均对数概率」的 AUC。

| 打分方式 | 全部 13 模块 | k ≥ 3 子集 |
| --- | ---: | ---: |
| ordered / retrieval（B1 / A1 / A2） | **0.791** | **0.857** |
| unordered / retrieval（A1） | 0.662 | 0.643 |
| ordered / pairwise_mean（A3） | 0.870 | 0.847 |
| ordered / total_correlation_per_link（A3） | 0.852 | 0.826 |

分基因组看 ordered AUROC：**T4 0.947**（n=7）、T7 0.720（n=2）、λ 0.552（n=4）。
T4 的聚合酶全酶、包装马达、基板楔都是 1.000；拖后腿的是 λ 的 `red`（0.320）、`red_gam`（0.370）和 T7 的 `replisome`（0.470）。
有序（ordered）明显好于无序（unordered，0.791 vs 0.662）—— 基因组顺序和距离里确实有信号。

**只能当探索性结果读**：λ / T4 / T7 三个参考基因组都出现在预训练集里，属于训练集内检验，AUROC 偏乐观；
模块之间有重叠（比如 T4 完整复制体包含引发体和聚合酶全酶），模块间 AUROC 不独立；
A1 / A2 的消融脚本虽然写好了，但对应的两个新模型**还没从头训练**，所以现在表里 A1 / A2 引用的仍是同一个 200k checkpoint，只是换了打分模式。
逐模块表见 `Eval/B1/report.md`，文献依据与证据强度见 `Eval/ref/AUROC.md`。

## 5. 目录

```
code/          18 个 .py + 2 个 .sh：建家族库 → 单例扫描/嵌入 → 建 example → 训练 → 打分 → 评估全链路
               分步操作说明在 code/README.md
Eval/          A1 / A2 / A3 / B1 四组评估 + evaluate.py、ablation_train.py、write_reports.py
               ├─ */main_*/   scores.jsonl、summary.json、report.md、run.log、sampled_sets.json
               ├─ smoke_*/    烟测跑批（含 1.5 MB 的完整小模型 checkpoint）
               └─ ref/        λ / T4 / T7 的已知模块清单、基因表、reference.gb、mapped_cds.json
logs/          10 份运行日志（train_main.log 6.2 MB、cluster_ani_full.log、embed_singletons_gpu.log …）
reports/       5 张 checkpoint-loss 曲线 PDF（2026-10-16 ~ 10-18 导出）
figures/       loss_curve.png（README 顶部那张）+ plot_loss_curve.py（从 loss.jsonl.gz 重画，不依赖服务器）
training/main/ loss.jsonl.gz（8.6 MB，解压后 57 MB / 200,000 行）、progress.json、runs.jsonl、process.json
orf_eval_261018.tar.gz   评估结果打包
```

## 6. 这个分支里没有的（以及为什么）

原始数据和权重没进 Git：单文件超过 GitHub 的 100 MB 硬限制，而且都能用 `code/` 里的脚本重算。

| 未包含 | 大小 | 说明 |
| --- | ---: | --- |
| `datasets/` | 12 GB | 49.7 万个 npz + json example |
| `ani/skani_edges.tsv` | 6.2 GB | 全量 ANI 边表，`cluster_ani_full.py` 可重算 |
| `bank/vectors.npy` | 472 MB | 967,224 × 128 嵌入库，`prepare_bank.py` 可重算 |
| `singletons/` | 150 MB | vectors.zarr + index.sqlite |
| `preprocess/` | 163 MB | 1,494 个分片 + 60 MB manifest |
| `smoke/` | 57 MB | 烟测产物 |
| `training/main/latest.pt`、`archives/step_{170,190}k.pt` | 每个 1.03 GB | 滚动 / 里程碑 checkpoint |
| `bin/skani` | 3.7 MB | skani 0.4.0 静态 x86-64 ELF，未随仓库分发 |

## 7. 复现

按 `code/README.md` 的「Staged preparation」走，环境是 `svr48:/data/tangchuqi/miniconda3/envs/ESMENV`：

1. `prepare_bank.py` → `bank/`；`scan_phage_singletons.py` + `embed_singletons_gpu.py` + `index_singletons.py` → `singletons/`；
2. `cluster_ani_full.py` 做 95% ANI / 50% 双向 AF 的连通分量（需要 skani 0.4.0）；
3. `prepare_examples.py` / `bulk_prepare_examples.py` 建 ORF 张量，`prepare_hard_neighbors.py` 建近邻表（需要项目内 faiss-cpu）；
4. 写 `path / ani_cluster / split` 三列 manifest，`train_run.py` 起训练（`--upgrade-manifest` 做数据切换）；
5. `Eval/evaluate.py` + `write_reports.py` 复现第 4 节的表。

## 8. 出处与已知缺口

- 训练 2026-10-15 05:43Z → 10-17 23:56Z（236,877 s），评估 10-18
- 家族库 medoid 不是真质心，家族离散度和成员级 PCA 向量缺失，所以 dispersion 标量恒为 0，成员向量增广也没实现；
- 训练驱动还缺 order-consistency 正则、genus/family 级 split、完整的候选搜索 + FDR 流程；
- hard-neighbor 负样本需要完整近邻表，本轮未启用；
- 已知这一轮是**初始阶段**，不要当最终研究证据。
