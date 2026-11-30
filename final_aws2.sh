#!/usr/bin/env bash
# Final grid, AWS box 2 (A10G 24 GB, 4 vCPU): Tranche = domain pre-training + fine-tune (plain and hybrid), low-data, data-removal rebuild, Qwen3.5 terms.
export JOBS=4
. "$(dirname "$0")/queue_lib.sh"
[ -f $P/pretrain.json ] || { echo "$(date -u +%H:%M:%S) start pretrain"; python pretrain_mlm.py --out $P --bs 64 > logs/pretrain_tranche-base.log 2>&1 || { echo "FAILED pretrain"; touch FINAL_DONE; exit 1; }; }
for s in 0 1 2 3 4; do run matching tranche-base-hybrid_name+inc_s$s --model $P --config name+inc --stack-lr --seed $s; done
for s in 0 1 2; do run terms tranche-base_full_s$s --model $P --config full --seed $s $T; done
for s in 0 1 2; do run matching tranche-base_name+inc_s$s --model $P --config name+inc --seed $s; done
for n in 300 1000 3000; do for s in 0 1 2; do
  run matching tranche-base-hybrid_name+inc_n${n}_s$s --model $P --config name+inc --stack-lr --seed $s --train-n $n
  run matching tranche-base_name+inc_n${n}_s$s --model $P --config name+inc --seed $s --train-n $n
  run terms tranche-base_full_n${n}_s$s --model $P --config full --seed $s $T --train-n $n
done; done
# data-removal rebuild: drop one manager from the pre-training corpus and both fine-tunes; time the whole thing
X="Antares"; PX=runs/pretrain/tranche-base-ex; t0=$(date +%s)
[ -f $PX/pretrain.json ] || python pretrain_mlm.py --out $PX --bs 64 --exclude-manager "$X" > logs/pretrain_tranche-base-ex.log 2>&1
t1=$(date +%s)
run matching tranche-base-hybrid-ex_name+inc_s0 --model $PX --config name+inc --stack-lr --seed 0 --exclude-manager "$X"; t2=$(date +%s)
run terms tranche-base-ex_full_s0 --model $PX --config full --seed 0 $T --exclude-manager "$X"; t3=$(date +%s)
echo "{\"excluded_manager\": \"$X\", \"pretrain_seconds\": $((t1-t0)), \"matching_seconds\": $((t2-t1)), \"terms_seconds\": $((t3-t2)), \"total_seconds\": $((t3-t0)), \"gpu\": \"NVIDIA A10G 24 GB\"}" > results/maintenance_removal.json
Q="--pool last --lora 16 --lr 1e-4 --bs 16 --epochs 3"
run terms qwen3.5-2B_full_s0 --model Qwen/Qwen3.5-2B $Q --config full --seed 0
run terms qwen3.5-0.8B_full_s0 --model Qwen/Qwen3.5-0.8B $Q --config full --seed 0
echo "$(date -u +%H:%M:%S) FINAL DONE"; touch FINAL_DONE
