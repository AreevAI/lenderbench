#!/usr/bin/env bash
# Low-data check for the plain encoder: every run in the low-data experiment used five passes over its data, so smaller
# training sets also got fewer optimisation steps. This repeats ModernBERT-base on matching with the step count matched
# to the full-set runs (about 785 at batch size 32), and trains the full set for nine passes. One GPU, about 30 minutes.
cd "$(dirname "$0")"; export LM_RESULTS=results_epochcheck; mkdir -p logs
B=answerdotai/ModernBERT-base
run() { n=$1; shift; [ -f results_epochcheck/matching/$n/metrics.json ] || python train_encoder.py --task matching --name $n --model $B --config name+inc "$@" > logs/ec_$n.log 2>&1 || echo "FAILED $n"; }
for s in 0 1 2; do run mbert-base_n3000_e9_s$s --train-n 3000 --epochs 9 --seed $s; done
for s in 0 1 2; do run mbert-base_n1000_e25_s$s --train-n 1000 --epochs 25 --seed $s; done
for s in 0 1 2; do run mbert-base_n300_e79_s$s --train-n 300 --epochs 79 --seed $s; done
for s in 0 1 2; do run mbert-base_full_e9_s$s --epochs 9 --seed $s; done
run mbert-base_n3000_e15_s0 --train-n 3000 --epochs 15 --seed 0
