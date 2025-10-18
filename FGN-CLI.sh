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
VERSION="v0.5-beta"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


RUST_MANIFEST="$SCRIPT_DIR/calc_weights_rs/Cargo.toml"
PYTHON_BIN="${PYTHON:-python3}"

check_rust_extension() {
  "$PYTHON_BIN" - <<'PY'
import os
import sys
from pathlib import Path

release_dir = Path(os.environ["SCRIPT_DIR"]) / "calc_weights_rs" / "target" / "release"
if release_dir.exists():
    sys.path.insert(0, str(release_dir))

try:
    import calc_weights_rs as mod  # noqa: F401
except Exception as exc:  # noqa: BLE001
    print(f"{exc.__class__.__name__}: {exc}")
    sys.exit(1)
else:
    print(getattr(mod, "__file__", ""))
PY
}

ensure_rust_extension() {
  local IMPORT_PATH
  if IMPORT_PATH=$(SCRIPT_DIR="$SCRIPT_DIR" check_rust_extension 2>/dev/null); then
    info "检测到 Rust 扩展: ${IMPORT_PATH:-已安装在 Python 环境中}"
    return 0
  fi

  warn "Rust 扩展未正确安装，尝试使用 maturin 构建..."
  if "$PYTHON_BIN" -m maturin --help >/dev/null 2>&1; then
    info "执行: $PYTHON_BIN -m maturin develop --release"
    "$PYTHON_BIN" -m maturin develop --release --manifest-path "$RUST_MANIFEST" \
      || { error "maturin 构建失败，请确认 maturin 已安装且 Rust 工具链可用。"; }
  elif command -v maturin >/dev/null 2>&1; then
    info "执行: maturin develop --release"
    maturin develop --release --manifest-path "$RUST_MANIFEST" \
      || { error "maturin 构建失败，请确认 maturin 已安装且 Rust 工具链可用。"; }
  else
    error "未找到 maturin，请先运行 'pip install maturin' 或设置 PYTHON=... 来指定解释器。"
  fi

  if IMPORT_PATH=$(SCRIPT_DIR="$SCRIPT_DIR" check_rust_extension); then
    info "Rust 扩展已就绪: ${IMPORT_PATH:-已安装在 Python 环境中}"
  else
    error "Rust 扩展仍无法导入: ${IMPORT_PATH}"
  fi
}

ensure_rust_extension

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
    -h|--help)     usage;;
    *) error "Unknown option: $1";;
  esac
done

if [[ -z "${INPUT_DIR:-}" || -z "${OUTPUT_DIR:-}" ]]; then
  error "缺少必需参数 -i 或 -o"
fi

RESULT_DIR="$OUTPUT_DIR/results"
mkdir -p "$RESULT_DIR/logs"
EDGE_FILE="$RESULT_DIR/edges.tsv"
EDGE_METADATA="$RESULT_DIR/edges_metadata.json"
GLOBAL_CALC_WINDOWS="$RESULT_DIR/calc_windows.tsv"
GLOBAL_WINDOWS="$RESULT_DIR/windows.tsv"
RUN_EXTRACT_WINDOWS=true
REMOVE_GLOBAL_CALC=true

PIPELINE_START=$(date +%s)
info "FGN-CLI 版本: ${YELLOW}$VERSION${RESET}"
info "开始 FGN 流程: mode=$MODE, threads=$THREADS"

info "${GREEN}[0/5]${RESET} 检测预处理标记..."
MARKER_FILE="$INPUT_DIR/FGN_preprocessed.json"
RUN_PREPROCESS=true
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
  if ! read -r -p "是否跳过预处理? [y/N]: " REPLY; then
    REPLY="n"
  fi
  if [[ "$REPLY" =~ ^[Yy]$ ]]; then
    info "保留现有预处理结果"
    RUN_PREPROCESS=false
  else
    info "将重新执行预处理"
  fi
else
  info "未检测到预处理标记，将执行预处理"
fi

if [[ "$RUN_PREPROCESS" == true ]]; then
  STEP_START=$(date +%s)
  python3 "$SCRIPT_DIR/scripts/preprocess.py" \
    --input_dir "$INPUT_DIR" \
    --threads "$THREADS"
  info_timed "$STEP_START" "${GREEN}[1/5]${RESET} Step 1 完成"
else
  info "跳过预处理步骤"
fi

if [[ -f "$GLOBAL_CALC_WINDOWS" ]]; then
  info "检测到已有全局 calc_windows.tsv，开始验证..."
  if CALC_PATH="$GLOBAL_CALC_WINDOWS" WINDOWS_PATH="$GLOBAL_WINDOWS" python3 - <<'PY'
import os
import sys
from pathlib import Path

import pandas as pd

calc_path = Path(os.environ['CALC_PATH'])
windows_path = Path(os.environ['WINDOWS_PATH'])

required_cols = {
    'window_id',
    'contig',
    'anchor_gene',
    'anchor_desc',
    'anchor_pos',
    'orf_count',
    'window_length',
    'window_start',
    'window_end',
    'orf_ids',
    'annotation_accessions',
    'marker',
}

try:
    calc_df = pd.read_csv(calc_path, sep='\t')
except Exception as exc:  # noqa: BLE001
    print(f"[ERROR] 读取 {calc_path.name} 失败: {exc}")
    sys.exit(1)

missing = sorted(required_cols.difference(calc_df.columns))
if missing:
    print(f"[ERROR] 缺少必要列: {', '.join(missing)}")
    sys.exit(2)

if calc_df['window_id'].isna().any():
    print('[ERROR] calc_windows.tsv 存在缺失的 window_id')
    sys.exit(3)

calc_rows = calc_df.shape[0]
print(f"calc_windows.tsv 行数: {calc_rows}")

if calc_rows == 0:
    print('[ERROR] calc_windows.tsv 为空')
    sys.exit(4)

if windows_path.exists():
    try:
        windows_df = pd.read_csv(windows_path, sep='\t')
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 读取 {windows_path.name} 失败: {exc}")
        sys.exit(5)

    win_required = [
        'window_id',
        'contig',
        'anchor_gene',
        'anchor_desc',
        'anchor_pos',
        'orf_count',
        'window_length',
        'window_start',
        'window_end',
    ]
    missing_win = [c for c in win_required if c not in windows_df.columns]
    if missing_win:
        print(f"[ERROR] windows.tsv 缺少必要列: {', '.join(missing_win)}")
        sys.exit(6)

    win_rows = windows_df.shape[0]
    print(f"windows.tsv 行数: {win_rows}")

    calc_ids = set(calc_df['window_id'].astype(str))
    win_ids = set(windows_df['window_id'].astype(str))
    if calc_ids != win_ids:
        print('[ERROR] windows.tsv 与 calc_windows.tsv 的 window_id 不一致')
        sys.exit(7)
else:
    print('[WARN] 未找到 windows.tsv，将无法复用现有窗口')
    sys.exit(8)

print('现有 calc_windows.tsv 完整性检查通过')
PY
  then
    if ! read -r -p "是否复用现有 calc_windows.tsv? [y/N]: " REPLY; then
      REPLY="n"
    fi
    if [[ "$REPLY" =~ ^[Yy]$ ]]; then
      info "将复用现有 calc_windows.tsv"
      RUN_EXTRACT_WINDOWS=false
      REMOVE_GLOBAL_CALC=false
    else
      info "将重新生成 calc_windows.tsv"
    fi
  else
    warn "现有 calc_windows.tsv 验证失败，将重新生成"
  fi
fi

if [[ "$RUN_EXTRACT_WINDOWS" == true ]]; then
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
else
  info "${GREEN}[2/5]${RESET} 跳过 Step 2，复用现有 calc_windows.tsv"
fi

info "${GREEN}[3/5]${RESET} 计算归一化加权边权 (S_strict)，写入 TSV..."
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
  --output "$EDGE_FILE"
info_timed "$STEP_START" "${GREEN}[3/5]${RESET} Step 3 完成"
if [[ "$REMOVE_GLOBAL_CALC" == true ]]; then
  info "删除全局 calc_windows.tsv …"
  rm -f "$RESULT_DIR/calc_windows.tsv"
else
  info "保留全局 calc_windows.tsv 以便后续复用"
fi

info "${GREEN}[4/5]${RESET} 运行 Leiden-CPM 聚类..."
STEP_START=$(date +%s)
python3 "$SCRIPT_DIR/scripts/run_leiden.py" \
  --edge_file "$EDGE_FILE" \
  --gamma "$GAMMA" \
  --threshold "$THRESHOLD" \
  --out_prefix "$RESULT_DIR/leiden_cpm"
info_timed "$STEP_START" "${GREEN}[4/5]${RESET} Step 4 完成"
EDGES_COUNT=$(EDGE_FILE="$EDGE_FILE" EDGE_METADATA="$EDGE_METADATA" python3 - <<'PY'
import json
import os
from pathlib import Path
meta_path = Path(os.environ['EDGE_METADATA'])
if meta_path.exists():
    data = json.loads(meta_path.read_text(encoding='utf-8'))
    print(data.get('edges', 0))
else:
    import pandas as pd
    edge_file = Path(os.environ['EDGE_FILE'])
    if edge_file.exists():
        df = pd.read_csv(edge_file, sep='\t')
        print(int(df.shape[0]))
    else:
        print(0)
PY
)
info "合并聚类结果到 windows.tsv ..."
python3 "$SCRIPT_DIR/scripts/merge_clusters.py" \
  --windows "$RESULT_DIR/windows.tsv" \
  --clusters "$RESULT_DIR/windows_to_clusters.tsv"
rm -f "$RESULT_DIR/windows_to_clusters.tsv" "$RESULT_DIR/leiden_cpm_clusters.tsv"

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
