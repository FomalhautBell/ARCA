# ARCA

噬菌体基因组中**功能相关基因**的识别与解释。

核心问题不是"这个簇好不好"，而是**簇内哪些基因互相依赖、依赖多强**——这才能直接指导实验（敲除哪个、和谁一起看）。

## ORF-RoPE 上下文编码器（主线）

12 层双向 RoPE Transformer，输入整条基因组的 ORF 序列（最长 1,024 个）。
遮住一个基因（或一对基因），看目标基因的家族在其余上下文下还能被找回多少：
遮住 i 后 j 的恢复程度下降得越多，说明 j 越依赖 i。

- 训练 / 评估 / 复现步骤：[docs/orf-rope.md](docs/orf-rope.md)、[code/README.md](code/README.md)
- 依赖度计算：`code/score.py`（`subset_logprobs`、`statistics`）
- 评估：`Eval/`（A1 / A2 / A3 / B1）
- 需要 PyTorch、ESM-C 和 GPU；权重和原始数据不在仓库里，见 docs/orf-rope.md 第 6 节

## FGN-CLI（可选的粗筛）

基于窗口相似度 + Leiden 聚类的功能基因邻域识别，纯 CPU（Python + Rust）。

```
FGN-CLI.sh  scripts/  calc_weights_rs/  gbkit.py
```

流程：`preprocess.py` → `extract_windows.py` → `calc_weights.py`（Rust 加速）→ `run_leiden.py` → `merge_clusters.py`。
Rust 扩展用 `cd calc_weights_rs && maturin develop --release` 安装。

## 状态

2026-10 的 200k 步 checkpoint 是**初始阶段**，不是最终研究证据；已知缺口见 docs/orf-rope.md 第 8 节。
