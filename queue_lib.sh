# shared by the final queues: run <task> <name> <trainer args...>; skips finished runs
cd "$(dirname "$0")"; . .venv/bin/activate; mkdir -p logs results
run() { local task=$1 name=$2; shift 2; [ -f results/$task/$name/metrics.json ] && return
  echo "$(date -u +%H:%M:%S) start $task/$name"; python train_encoder.py --task $task --name $name "$@" > logs/${task}_$name.log 2>&1 || echo "FAILED $task/$name"
  # disk: keep weights only for seed 0 of the full-data ModernBERT-base family and for the LoRA adapters
  case "$name" in *qwen*) ;; *_n300_*|*_n1000_*|*_n3000_*|*large*|*_s[1-9]) rm -f runs/$task/$name/best.pt ;; esac; }
T="--lr 1e-5 --head-lr 1e-4 --epochs 3"       # terms settings, chosen on the validation curve
B=answerdotai/ModernBERT-base; L=answerdotai/ModernBERT-large; P=runs/pretrain/tranche-base
