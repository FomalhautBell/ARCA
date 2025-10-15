#!/usr/bin/env bash
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
RESET='\033[0m'

info() {
  local TS
  TS=$(date +'%H:%M:%S')
  echo -e "${BLUE}[${TS}]${RESET} $*"
}
warn() {
  local TS
  TS=$(date +'%H:%M:%S')
  echo -e "${YELLOW}[${TS}] [WARN]${RESET} $*" >&2
}
error() {
  local TS
  TS=$(date +'%H:%M:%S')
  echo -e "${RED}[${TS}] [ERROR]${RESET} $*" >&2
  exit 1
}
info_timed() {
  local START=$1
  shift
  local END ELAPSED
  END=$(date +%s)
  ELAPSED=$(( END - START ))
  local TS
  TS=$(date +'%H:%M:%S')
  echo -e "${BLUE}[${TS}]${RESET} $*，用时 ${ELAPSED} 秒"
}

MODE="mini"
THREADS=128
GAMMA=0.7
BETA=6
ALPHA=0.07
NU=3
THRESHOLD=0.05
CHUNKSIZE=80000
VERSION="v0.5-beta"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEEP_ZARR=false


RUST_MANIFEST="$SCRIPT_DIR/calc_weights_rs/Cargo.toml"
RUST_BIN="$SCRIPT_DIR/calc_weights_rs/target/release/calc_weights_rs"
if [[ ! -x "$RUST_BIN" ]]; then
  info "找不到 Rust 二进制文件，开始编译..."
  cargo build --release --manifest-path "$RUST_MANIFEST" \
    || { error " Rust 编译失败，退出，请检查编译器等相关配置。"; exit 1; }
  info "Rust 编译成功。"
fi

usage() {
  echo -e "${BOLD}Usage:${RESET} $(basename "$0") -i INPUT_DIR -o OUTPUT_DIR [options]"
  echo
  echo -e "${BOLD}Required:${RESET}"
  echo -e "  -i, --input     原始注释目录（含 *_genes.tsv, *_proteins.faa, 可选的 *.fna/fasta）"
  echo -e "  -o, --output    输出根目录（会在其中创建 results/）"
  echo
  echo -e "${BOLD}Options:${RESET}"
  echo -e "  -m, --mode      窗口模式：mini 或 plus [默认: $MODE]"
  echo -e "  -t, --threads   并行线程数 [默认: $THREADS]"
  echo -e "      --gamma     S_strict γ [默认: $GAMMA]"
  echo -e "      --beta      位置衰减 β [默认: $BETA]"
  echo -e "      --alpha     标签惩罚 α [默认: $ALPHA]"
  echo -e "      --nu        plus 模式 ν [默认: $NU]"
  echo -e "      --threshold 保留边权前百分位 [默认: $THRESHOLD]"
  echo -e "      --chunksize 聚类块大小 [默认: $CHUNKSIZE]"
  echo -e "      --keep-zarr 保留 calc_weights 生成的 edges.zarr [默认: 删除]"
  echo -e "  -h, --help      显示此帮助并退出"
  exit 0
}

if [[ $# -eq 0 ]]; then usage; fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input)    INPUT_DIR="$2"; shift 2;;
    -o|--output)   OUTPUT_DIR="$2"; shift 2;;
    -m|--mode)     MODE="$2"; shift 2;;
    -t|--threads)  THREADS="$2"; shift 2;;
    --gamma)       GAMMA="$2"; shift 2;;
    --beta)        BETA="$2"; shift 2;;
    --alpha)       ALPHA="$2"; shift 2;;
    --nu)          NU="$2"; shift 2;;
    --threshold)   THRESHOLD="$2"; shift 2;;
    --chunksize)   CHUNKSIZE="$2"; shift 2;;
    -h|--help)     usage;;
    *) error "Unknown option: $1";;
  esac
done

if [[ -z "${INPUT_DIR:-}" || -z "${OUTPUT_DIR:-}" ]]; then
  error "缺少必需参数 -i 或 -o"
fi

RESULT_DIR="$OUTPUT_DIR/results"
mkdir -p "$RESULT_DIR/logs"
EDGE_STORE="$RESULT_DIR/edges.zarr"

PIPELINE_START=$(date +%s)
info "FGN-CLI 版本: ${YELLOW}$VERSION${RESET}"
info "开始 FGN 流程: mode=$MODE, threads=$THREADS"

info "${GREEN}[0/5]${RESET} 检测预处理标记..."
INPUT_BASENAME=$(basename "$INPUT_DIR")
MARKER_FILE="$INPUT_DIR/FGN_preprocessed.json"
if [[ -f "$MARKER_FILE" ]]; then
  info "检测到标记 ${MARKER_FILE}"
  info "标记文件内容如下："
  MARKER_PATH="$MARKER_FILE" python3 - <<'PY'
import json, os, pathlib
path = pathlib.Path(os.environ['MARKER_PATH'])
try:
    data = json.loads(path.read_text(encoding='utf-8'))
except Exception as exc:  # noqa: BLE001
    print(f"[WARN] 无法解析 {path.name}: {exc}")
else:
    print(json.dumps(data, ensure_ascii=False, indent=2))
PY
  if ! read -r -p "是否重新执行预处理? [y/N]: " REPLY; then
    REPLY="n"
  fi
  if [[ "$REPLY" =~ ^[Yy]$ ]]; then
    info "用户选择重新执行预处理"
    STEP_START=$(date +%s)
    python3 "$SCRIPT_DIR/scripts/preprocess.py" \
      --input_dir "$INPUT_DIR" \
      --threads "$THREADS"
    info_timed "$STEP_START" "${GREEN}[1/5]${RESET} Step 1 完成"
  else
    info "保留现有预处理结果"
  fi
  STEP_START=$(date +%s)
  python3 "$SCRIPT_DIR/scripts/preprocess.py" \
    --input_dir "$INPUT_DIR" \
    --threads "$THREADS"
  info_timed "$STEP_START" "${GREEN}[1/5]${RESET} Step 1 完成"
fi

info "${GREEN}[2/5]${RESET} 提取基因功能邻域，使用 ${RED}${MODE}${RESET} 模式..."
STEP_START=$(date +%s)
python3 "$SCRIPT_DIR/scripts/extract_windows.py" \
  --input_root "$INPUT_DIR" \
  --mode "$MODE" \
  --threads "$THREADS" \
  --output_dir "$RESULT_DIR"
info_timed "$STEP_START" "${GREEN}[2/5]${RESET} Step 2 完成"
info "删除原始输入目录下的中间窗口文件 *_calc_windows.tsv …"
find "$INPUT_DIR" -maxdepth 2 -type f -name "*_calc_windows.tsv" -delete

info "${GREEN}[3/5]${RESET} 计算归一化加权边权 (S_strict)，写入稀疏 Zarr 存储..."
STEP_START=$(date +%s)
python3 "$SCRIPT_DIR/scripts/calc_weights.py" \
  --windows_file "$RESULT_DIR/calc_windows.tsv" \
  --input_root "$RESULT_DIR" \
  --mode "$MODE" \
  --gamma "$GAMMA" \
  --beta "$BETA" \
  --alpha "$ALPHA" \
  --nu "$NU" \
  --threads "$THREADS" \
  --chunksize "$CHUNKSIZE" \
  --output "$EDGE_STORE"
info_timed "$STEP_START" "${GREEN}[3/5]${RESET} Step 3 完成"
info "删除全局 calc_windows.tsv …"
rm -f "$RESULT_DIR/calc_windows.tsv"

info "${GREEN}[4/5]${RESET} 运行 Leiden-CPM 聚类..."
STEP_START=$(date +%s)
python3 "$SCRIPT_DIR/scripts/run_leiden.py" \
  --edge_store "$EDGE_STORE" \
  --gamma "$GAMMA" \
  --threshold "$THRESHOLD" \
  --out_prefix "$RESULT_DIR/leiden_cpm"
info_timed "$STEP_START" "${GREEN}[4/5]${RESET} Step 4 完成"
EDGES_COUNT=$(EDGE_STORE_PATH="$EDGE_STORE" python3 - <<'PY'
import os
import zarr
from pathlib import Path
store = zarr.open_group(Path(os.environ['EDGE_STORE_PATH']), mode='r')
meta = store.attrs.get('metadata', {})
print(meta.get('edges', int(store['weight'].shape[0])))
PY
)
info "合并聚类结果到 windows.tsv ..."
python3 "$SCRIPT_DIR/scripts/merge_clusters.py" \
  --windows "$RESULT_DIR/windows.tsv" \
  --clusters "$RESULT_DIR/windows_to_clusters.tsv"
rm -f "$RESULT_DIR/windows_to_clusters.tsv" "$RESULT_DIR/leiden_cpm_clusters.tsv"
if [[ "$KEEP_ZARR" == false ]]; then
  info "删除中间文件 edges.zarr …"
  rm -rf "$EDGE_STORE"
else
  info "保留中间文件 edges.zarr 以供后续使用"
fi

info "${GREEN}[5/5]${RESET} 汇总并输出结果..."
WINDOWS_COUNT=$(wc -l < "$RESULT_DIR/windows.tsv")
CLUSTERS_COUNT=$(awk -F '\t' 'NR>1{print $NF}' "$RESULT_DIR/windows.tsv" | sort -u | wc -l)
PIPELINE_END=$(date +%s)
TOTAL_TIME=$(( PIPELINE_END - PIPELINE_START ))

cat > "$RESULT_DIR/stats.txt" <<EOF
FGN Pipeline Stats
Mode: $MODE
Threads: $THREADS
Gamma: $GAMMA; Beta: $BETA; Alpha: $ALPHA; Nu: $NU
Windows: $WINDOWS_COUNT
Edges: $EDGES_COUNT
Clusters: $CLUSTERS_COUNT
Total Time: ${TOTAL_TIME} seconds
EOF

info "FGN 流程完成，总耗时 ${TOTAL_TIME} 秒。结果保存在 $OUTPUT_DIR"
