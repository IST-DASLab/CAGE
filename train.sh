#!/bin/bash

set -e

export VOCAB_SIZE=32000
export BATCH_SIZE=64
export ACC_STEPS=8
export SEQUENCE_LENGTH=512
export DATASET="c4"


set_model_config() {
    local prefix="$1"
    case "$prefix" in
        "30M")
            export N_LAYER=6
            export N_EMBD=640
            export N_HEAD=5
            export LR=0.0012
            export TOKENS=${TOKENS:-3000000000} # 3B
            ;;
        "50M")
            export N_LAYER=7
            export N_EMBD=768
            export N_HEAD=6
            export LR=0.0012
            export TOKENS=${TOKENS:-5000000000} # 5B
            ;;
        "100M")
            export N_LAYER=8
            export N_EMBD=1024
            export N_HEAD=8
            export LR=0.0006
            export TOKENS=${TOKENS:-10000000000} # 10B
            ;;
        "200M")
            export N_LAYER=10
            export N_EMBD=1280
            export N_HEAD=10
            export LR=0.0003
            export TOKENS=${TOKENS:-20000000000} # 20B
            ;;
        "430M")
            export N_LAYER=13
            export N_EMBD=1664
            export N_HEAD=13
            export LR=0.00015
            export TOKENS=${TOKENS:-43000000000} # 43B
            ;;
        "800M")
            export N_LAYER=16
            export N_EMBD=2048
            export N_HEAD=16
            export LR=0.000075
            export TOKENS=${TOKENS:-80000000000} # 80B
            ;;
        "1700M")
            export N_LAYER=20
            export N_EMBD=2688
            export N_HEAD=21
            export LR=0.0000375
            export TOKENS=${TOKENS:-10750000000} # 10.75B
            ;;
        "3200M")
            export N_LAYER=28
            export N_EMBD=3072
            export N_HEAD=24
            export LR=0.000075
            export TOKENS=${TOKENS:-20000000000} # 20B
            ;;
        *)
            echo "Unknown model prefix: $prefix"
            return 1
            ;;
    esac
}

export MODEL_SIZE_PREFIX="30M"

export W_QUANT="HadamardMSEQuantizer"
export A_QUANT="HadamardMSEQuantizer"
export W_BITS=4
export A_BITS=4


export WANDB_ENTITY="ist"
# export WANDB_PROJECT="RUSH-GraDe-pretraining"
export WANDB_PROJECT="CAGE-pretraining"

if [ -z "${NUM_GPUS}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
        export NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -cv '^$')
        if [ "${NUM_GPUS}" -eq 0 ]; then
            export NUM_GPUS=1
        fi
    elif command -v nvidia-smi &> /dev/null; then
        export NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
        if [ "${NUM_GPUS}" -eq 0 ]; then
            export NUM_GPUS=1
        fi
    else
        export NUM_GPUS=1
    fi
else
    export NUM_GPUS=1
fi

export OPT="adamw"

export USE_CAGE=True
export CAGE_LAMBDA=10
export CAGE_SILENCE_RATIO=0.8
export CAGE_SCHEDULE="linear_ramp"
export CAGE_TRACK_STATS=True

export SEED=0
export RUN_ID=$RANDOM

# Check for dataset directories in order of preference
if [ -d "/mnt/GPU100localdata/localhome/stabesh/data/quest/" ]; then
    export DATASETS_DIR="/mnt/GPU100localdata/localhome/stabesh/data/quest/"
elif [ -d "/dev/shm/stabesh/quest/" ]; then
    export DATASETS_DIR="/dev/shm/stabesh/quest/"
elif [ -d "/nfs/scistore19/alistgrp/stabesh/datasets/quest/" ]; then
    export DATASETS_DIR="/nfs/scistore19/alistgrp/stabesh/datasets/quest/"
else
    export DATASETS_DIR="./datasets/"
fi
echo "Using datasets from $DATASETS_DIR"


for arg in "$@"; do
    if [[ $arg == --*=* ]]; then
        key="${arg#--}"
        key="${key%%=*}"
        value="${arg#*=}"
        key=$(echo "$key" | tr '[:lower:]' '[:upper:]' | tr '-' '_')
        export "$key"="$value"
    fi
done

if [[ -n "${TOKENS}" && "${TOKENS}" =~ ^([0-9]+([.][0-9]+)?)B$ ]]; then
    TOKENS_NUM="${BASH_REMATCH[1]}"
    TOKENS=$(awk "BEGIN {printf \"%.0f\", ${TOKENS_NUM} * 1000000000}")
    export TOKENS
elif [[ -n "${TPP}" ]]; then
    MODEL_SIZE_NUM="${MODEL_SIZE_PREFIX//[!0-9]/}"
    export TOKENS=$(awk "BEGIN {printf \"%.0f\", ${MODEL_SIZE_NUM} * ${TPP} * 1000000}")
fi

# Calculate the number of iterations based on tokens and batch settings
set_model_config ${MODEL_SIZE_PREFIX}

ITERATIONS=$((TOKENS / (BATCH_SIZE * ACC_STEPS * SEQUENCE_LENGTH)))
WARMUP_STEPS=$((ITERATIONS / 10))

WANDB_PREFIX="LLAMA-${MODEL_SIZE_PREFIX}-CAGE=${USE_CAGE}-CAGE_LAMBDA=${CAGE_LAMBDA}-CAGE_SILENCE_RATIO=${CAGE_SILENCE_RATIO}-CAGE_SCHEDULE=${CAGE_SCHEDULE}-${W_QUANT}@${W_BITS}:${A_QUANT}@${A_BITS}-${DATASET}-${RUN_ID}"

export W_QUANT_KWARGS="{\"bits\": ${W_BITS}}"
export A_QUANT_KWARGS="{\"bits\": ${A_BITS}}"

torchrun --nproc_per_node=${NUM_GPUS} ./src/main.py \
    --distributed-backend nccl \
    --dataset ${DATASET} \
    --datasets-dir ${DATASETS_DIR} \
    --model llama \
    --opt ${OPT} \
    --use-cage ${USE_CAGE} \
    --cage-lambda ${CAGE_LAMBDA} \
    --cage-silence-ratio ${CAGE_SILENCE_RATIO} \
    --cage-schedule ${CAGE_SCHEDULE} \
    --cage-track-stats ${CAGE_TRACK_STATS} \
    --compile \
    --latest-ckpt-interval 1000 \
    --acc-steps ${ACC_STEPS} \
    --batch-size ${BATCH_SIZE} \
    --seed ${SEED} \
    --wandb \
    --wandb-project "${WANDB_PROJECT}" \
    --wandb-run-prefix "${WANDB_PREFIX}" \
    --n-layer ${N_LAYER} \
    --n-embd ${N_EMBD} \
    --n-head ${N_HEAD} \
    --warmup-steps ${WARMUP_STEPS} \
    --iterations ${ITERATIONS} \
    --lr ${LR} \
    --w-quant ${W_QUANT} \
    --w-quant-kwargs "${W_QUANT_KWARGS}" \
    --a-quant ${A_QUANT} \
    --a-quant-kwargs "${A_QUANT_KWARGS}"
