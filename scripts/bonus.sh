#!/usr/bin/env bash
# Bonus trên GPU (Colab T4): train cả hai contract (+5) và micro-sweep r × lr (+5), mỗi lần đổi một thứ.
#   bash scripts/bonus.sh 2>&1 | tee bonus.log
# Mỗi cấu hình: train → chấm adapted (tool·zero, sql·few) trên toàn bộ dev → results/bonus/<tên>/.
# Chạy lại được: cấu hình đã có kết quả thì bỏ qua. Không ghi đè results/*.json chính.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
LIMIT=${LIMIT:-0}
DRIVE=${DRIVE:-/content/drive/MyDrive/lab21}

one() {
  name=$1; sqlmodes=$2; shift 2
  if [ -f "results/bonus/$name/adapted-tool-zero.json" ]; then echo "== skip $name (đã có kết quả)"; return; fi
  echo "== $name · train $* · $(date +%T)"
  if [ ! -f "adapters/$name/adapter_config.json" ]; then
    python steps/2_train.py --out "adapters/$name" "$@" 2>&1 | grep -v -i warn
    [ -f "adapters/$name/adapter_config.json" ] || { echo "!! train $name thất bại"; return; }
  fi
  echo "== $name · eval · $(date +%T)"
  python steps/bonus_eval.py --adapter "adapters/$name" --name "$name" --limit "$LIMIT" --sql-modes $sqlmodes 2>&1 | grep -v -i warn
  if [ -d "$DRIVE" ]; then
    mkdir -p "$DRIVE/results/bonus" "$DRIVE/bonus-adapters"
    rsync -a results/bonus/ "$DRIVE/results/bonus/"
    rsync -a --exclude _ckpt "adapters/$name" "$DRIVE/bonus-adapters/"
  fi
}

one both   "few zero" --contracts tool sql
one r4     "few"      --r 4  --alpha 8
one r64    "few"      --r 64 --alpha 128
one lr5e-5 "few"      --lr 5e-5
one lr5e-4 "few"      --lr 5e-4
echo "== xong · $(date +%T)"
