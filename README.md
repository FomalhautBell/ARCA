# ARCA（ARchitectural Clustering of Adjacent genes Algorithm）

本文档阐述 ARCA 的核心思想、实现要点与典型应用场景，并给出关键参数与使用建议。

## 1. 总览

ARCA 通过“锚基因”在基因组上的局部邻域（window）来刻画功能模块，先抽取所有样本中的候选窗口，再利用基于标签与相对位置的相似性度量构建窗口相似图，最后用 Leiden-CPM 对图进行聚类，得到跨样本的保守功能邻域（cluster）。

典型输入为注释表（`*_genes.tsv`）、蛋白序列（`*_proteins.faa`）与可选的基因组序列（`*.fna|*.fasta[.gz]`）。核心产物为：

- `results/windows.tsv`：每个窗口的概要信息（聚类后包含 `cluster_id`）
- `results/edges.tsv`：窗口间加权边（二进制：`uint32, uint32, float32`，首行含格式元数据）
- `results/window_index.tsv`：窗口索引与 `window_id` 映射
- `results/edges_metadata.json`：边统计信息
- `results/stats.txt`：流水线统计

## 2. 数据预处理（ID 标准化）

预处理阶段会：

- 在样本根目录内按 accession 归档文件，并重写 `gene`/FASTA 条目 ID，统一前缀，确保跨文件对齐；
- 丢弃无关文件与无效 accession；
- 生成标记文件 `ARCA_preprocessed.json` 记录版本与处理信息。

参考：`scripts/preprocess.py`。

## 3. 窗口抽取（锚基因驱动）

ARCA 通过正则模式识别锚基因（默认偏向噬菌体/裂解相关注释，用于发现病毒或病毒样功能模块），对每个锚在其所在 contig 上取对称窗口：

- 锚检测：`annotation_description` 匹配 `LYSIS_PAT`（包含 terminase、capsid、holin、HNH endonuclease 等关键词），见 `scripts/extract_windows.py:11`。
- 窗口大小：`mini` 模式窗口半径 2；`plus` 模式半径 15，见 `scripts/extract_windows.py:50`。
- 锚去重：同 contig 相邻锚间距小于 `2*win` 只保留一个（减少高度重叠窗口），见 `scripts/extract_windows.py:55`-`scripts/extract_windows.py:63`。
- 窗口记录：包含 `orf_ids`、`annotation_accessions`、`marker` 等字段，并写出 `calc_windows.tsv` 与 `windows.tsv`，见 `scripts/extract_windows.py:69`-`scripts/extract_windows.py:81`、`scripts/extract_windows.py:137`-`scripts/extract_windows.py:145`。

这一阶段产出的 `calc_windows.tsv` 为后续相似性计算提供每个窗口内的 ORF 顺序与标签集合。

## 4. 窗口相似性与边权（S_strict）

窗口两两之间的相似性由三部分组成：标签重叠、覆盖度与位置一致性。实现见 `scripts/calc_weights.py`。

- 标签集合与占位：
  - 窗口内每个 ORF 携带一个标签集合，来自 `annotation_accessions` 与 `marker`；若均缺失则用 `UNMAPPED` 占位，见 `scripts/calc_weights.py:141`-`scripts/calc_weights.py:152`。
  - 标签重叠函数 `tags_overlap`：若存在非 `UNMAPPED` 的交集视为 1；若双方均为 `UNMAPPED`，计为 `alpha`（默认 0.07）；否则为 0，见 `scripts/calc_weights.py:97`-`scripts/calc_weights.py:103`。

- 位置距离权重 λ(d)：
  - `mini`：距离 ≤5 记 1，否则 0；
  - `plus`：≤6 记 1，(6,15] 按 `exp(-(d-6)/nu)` 衰减，>15 记 0（`nu` 默认 3），见 `scripts/calc_weights.py:105`-`scripts/calc_weights.py:112`。

- 组合得分 S_strict：
  - 令 ω 为标签重叠×位置权重在所有重叠对上的平均；
  - 覆盖度 `cov = |overlap| / sqrt(|Gi|*|Gj|)`；
  - 位置一致性项 `pi = exp(- sum(|pos_i - pos_j|) / (beta * |overlap|))`；
  - 最终 `S = (ω^γ) * (cov^((1-γ)/2)) * (pi^((1-γ)/2))`（γ∈[0,1] 平衡“局部同位性”与“覆盖/一致性”），见 `scripts/calc_weights.py:114`-`scripts/calc_weights.py:133`。

### 4.1 候选生成与懒评估（可选 Rust 加速）

为避免全对全计算，ARCA先基于标签倒排索引生成候选，再用上界估计与早停策略进行 Top-K 懒评估：

- 构建：每窗口统计标签频次，建立倒排索引并计算 IDF（低频标签权重更高），见 `scripts/calc_weights.py:155`-`scripts/calc_weights.py:175`、`scripts/calc_weights.py:179`-`scripts/calc_weights.py:194`。
- 候选生成：遍历按 IDF 降序的标签序列，累积窗口间重叠计数；周期性用覆盖度上界剪枝到 `candidate_limit`，见 `scripts/calc_weights.py:253`-`scripts/calc_weights.py:311`。
- 懒评估：按候选的上界从高到低批处理，维护 Top-K；当“已评估得分总和 + 未评估上界和”不足以改变当前 Top-K 且覆盖率达到阈值 `tau` 或出现拐点 `eta` 时提前停止；关键逻辑见 `scripts/calc_weights.py:409`-`scripts/calc_weights.py:424` 与 `lazy_topk_for_node` 相关片段。
- 性能：若环境可用，调用 PyO3/Rust 扩展加速窗口初始化、候选与懒评估，见 `scripts/calc_weights.py:21`-`scripts/calc_weights.py:49`、`scripts/calc_weights.py:485`-`scripts/calc_weights.py:495`、`scripts/calc_weights.py:427`-`scripts/calc_weights.py:448`。
- 边写入：Rust 扩展直接以二进制写出 `edges.tsv`，`scripts/run_leiden.py` 会自动识别 `#binary` 头并以 `numpy.memmap` 方式加载，避免亿级边表的文本解析开销。

输出的边集合经去重（无向边取较大权），写成二进制 `edges.tsv`（Rust 写入，首行包含 `#binary` 头，随后为 little-endian `uint32, uint32, float32` 顺序的边记录），并伴随 `window_index.tsv` 与 `edges_metadata.json`（记录写入后端与格式信息）。

## 5. 图聚类（Leiden-CPM）

ARCA 将窗口与边权构成加权图，先保留权重前百分位（默认 5%）以提升鲁棒性，再用 Leiden-CPM 进行社区发现：

- 边过滤与建图：见 `scripts/run_leiden.py:51`-`scripts/run_leiden.py:58`、`scripts/run_leiden.py:67`-`scripts/run_leiden.py:81`；
- 聚类：`leidenalg.CPMVertexPartition`，分辨率参数 γ（默认 1.3）控制模块粒度，见 `scripts/run_leiden.py:85`-`scripts/run_leiden.py:91`；
- 结果过滤：去除单元素模块，仅保留规模 >1 的 cluster，见 `scripts/run_leiden.py:99`-`scripts/run_leiden.py:106`；同时 `scripts/merge_clusters.py` 会直接删除这些窗口行，确保 `windows.tsv` 中仅保留参与聚类的窗口；
- 合并输出：`windows_to_clusters.tsv` 与原 `windows.tsv` 合并，增加 `cluster_id` 列，见 `scripts/merge_clusters.py:17`-`scripts/merge_clusters.py:20`。

## 6. 典型应用场景

- 噬菌体与病毒相关模块识别：terminase、capsid、holin 等相关基因的保守邻域与变体模块。
- 移动遗传元件（MGEs）：转座酶、整合酶等邻域组合的跨样本聚类与家族划分。
- 操纵子/功能模块挖掘：微生物基因邻域（共线性）与功能共现的模块化结构。
- 次级代谢/抗性岛定位：与特定标记（marker）或注释 accession 共同出现的可移动模块。
- 跨样本比较基因组学：对保守邻域进行跨物种、跨环境的模块级比较与演化分析。
- 下游可视化/报告：利用 `gbkit.py` 从目标 `cluster_id` 导出窗口的 GenBank/FASTA，便于人工审阅与图示。

## 7. 参数要点与建议

- 模式选择：
  - `mini`（快、局部严格）：适合高置信锚、短邻域；
  - `plus`（宽、容错高）：适合复杂模块或注释噪声更大的数据。
- 相似性参数：
  - `gamma`（默认 0.7）：越大越强调局部标签-位置共线性；
  - `beta`（默认 6）：位置一致性项的衰减尺度；
  - `alpha`（默认 0.07）：双方均未注释时的弱匹配强度；
  - `nu`（默认 3）：`plus` 模式下的长程衰减。
- 候选/懒评估：`k_min/k_max`、`batch_size`、`tau`、`eta` 可按规模调优；大型数据建议开启 Rust 扩展以提速。
- 聚类：Leiden-CPM 的 `gamma` 与边权保留比例 `threshold` 共同决定模块颗粒度与纯度，经验起点为 `gamma=1.3`、`threshold=0.05`。

## 8. 使用示例

假设输入根目录为 `annot_root/`，其中包含多个 accession 的 `*_genes.tsv`、`*_proteins.faa` 与可选基因组序列：

```bash
# 运行主流程（脚本文件名保持为 FGN-CLI.sh，但程序名/输出已为 ARCA-CLI）
bash FGN-CLI.sh \
  -i annot_root \
  -o output_dir \
  -m plus \
  -t 64 --gamma 0.7 --beta 6 --alpha 0.07 --nu 3 --threshold 0.05

# 聚类后导出指定 cluster 的窗口为 GenBank/FASTA
python3 gbkit.py \
  --windows output_dir/results/windows.tsv \
  --cluster 12,47 \
  --threads 32 \
  --input_root annot_root \
  --output_dir output_dir/gbk
```

## 9. 数据要求与局限

- 注释质量：ARCA 依赖 `annotation_accessions`/`marker`，若注释缺失或不一致，匹配依赖 `UNMAPPED` 弱信号，结果会保守；
- 锚偏置：默认锚模式面向病毒相关特征，其他领域应定制 `LYSIS_PAT` 以匹配目标功能；
- contig 边界：跨 contig 的长程共线性不会被捕获；
- 参数敏感：过严的边权阈值或过高的 `gamma` 可能导致碎片化模块；
- 规模与性能：大规模数据建议安装 Rust 扩展（通过 `maturin develop` 构建）并适当调大并行线程与批大小。

