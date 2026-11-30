#!/usr/bin/env bash
# Final grid, AWS box 1 (A10G 24 GB, 4 vCPU): classic baselines, ModernBERT-base and -large, ablations, Qwen3.5 matching, low-data.
export JOBS=4
. "$(dirname "$0")/queue_lib.sh"
# CPU baselines first and one at a time
for b in matching terms lowdata; do [ -f logs/baselines_$b.done ] || { echo "$(date -u +%H:%M:%S) baselines $b"; python baselines.py $b > logs/baselines_$b.log 2>&1 && touch logs/baselines_$b.done || echo "FAILED baselines $b"; }; done
for s in 0 1 2 3 4; do run matching mbert-base_name+inc_s$s --model $B --config name+inc --seed $s; done
for s in 0 1 2; do run terms mbert-base_full_s$s --model $B --config full --seed $s $T; done
for s in 0 1 2; do run matching mbert-base-hybrid_name+inc_s$s --model $B --config name+inc --stack-lr --seed $s; done
run matching mbert-base_name_s0 --model $B --config name --seed 0
run matching mbert-base_full_s0 --model $B --config full --seed 0
run terms mbert-base_no_lender_s0 --model $B --config no_lender --seed 0 $T
run terms mbert-base_no_market_s0 --model $B --config no_market --seed 0 $T
for s in 0 1 2; do run matching mbert-large_name+inc_s$s --model $L --config name+inc --seed $s --lr 2e-5; done
for s in 0 1 2; do run terms mbert-large_full_s$s --model $L --config full --seed $s $T; done
Q="--pool last --lora 16 --lr 1e-4 --bs 16 --epochs 3"
for s in 0 1 2; do run matching qwen3.5-2B_name+inc_s$s --model Qwen/Qwen3.5-2B $Q --config name+inc --seed $s; done
run matching qwen3.5-0.8B_name+inc_s0 --model Qwen/Qwen3.5-0.8B $Q --config name+inc --seed 0
for n in 300 1000 3000; do for s in 0 1 2; do
  run matching mbert-base_name+inc_n${n}_s$s --model $B --config name+inc --seed $s --train-n $n
  run terms mbert-base_full_n${n}_s$s --model $B --config full --seed $s $T --train-n $n
done; done
echo "$(date -u +%H:%M:%S) FINAL DONE"; touch FINAL_DONE
