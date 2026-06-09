#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

make build

BIN=$(make -s print-bin)
OUT_DIR="${SCRIPT_DIR}/ncu_l2_ada"
mkdir -p "${OUT_DIR}"

L2_SIZES_KB=${L2_SIZES_KB:-"67584 50688 33792 16896 0"}
NCU_METRICS=${NCU_METRICS:-"lts__t_sector_hit_rate.pct,lts__t_sectors.sum,lts__t_sectors_lookup_hit.sum,lts__t_sectors_lookup_miss.sum"}

echo "Sanity run on RTX 6000 Ada:"
"${BIN}" \
  --l2-cache-sizes-kb=67584 \
  --l2-window=b \
  --l2-hit-ratio=1.0 \
  --iterations=1 \
  --reference-check=false

echo
echo "NCU L2 sweep:"
for l2_kb in ${L2_SIZES_KB}; do
  log_file="${OUT_DIR}/ncu_l2_${l2_kb}kb.csv"
  echo "Profiling l2_cache_size_kb=${l2_kb}, log=${log_file}"

  ncu \
    --target-processes application-only \
    --launch-skip 1 \
    --launch-count 1 \
    --metrics "${NCU_METRICS}" \
    --csv \
    --page raw \
    --log-file "${log_file}" \
    "${BIN}" \
      --l2-cache-sizes-kb="${l2_kb}" \
      --l2-window=b \
      --l2-hit-ratio=1.0 \
      --iterations=1 \
      --reference-check=false
done

echo
echo "Done. CSV files are in ${OUT_DIR}"
