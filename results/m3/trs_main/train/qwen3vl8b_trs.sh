# ms-swift LoRA SFT arguments for Qwen3-VL-8B on TRS targets (plan Decisions; paper App. C).
# Sourced by train/*.sh; each script adds --dataset, --output_dir, --learning_rate and step control.
# LoRA r 32 / alpha 64 on all linear layers of the LLM; vision tower and merger frozen.
# 1 epoch, per-device batch 1, grad-accum 8, bf16, cosine schedule with 5% warmup. max_length covers the longest
# frame-wise target (~5K tokens) plus 8 frames; over-long samples would be dropped (none expected).
# --save_steps is set per run by the train/*.sh scripts. flash-attn is not in the image, so sdpa.
# MAX_PIXELS matches infer/generate.py --max-pixels (960x480): every 480p AG frame stays at native size.
export USE_HF=1   # load Qwen/Qwen3-VL-8B-Instruct from the HF cache, not ModelScope
export MAX_PIXELS=460800
export IMAGE_MAX_TOKEN_NUM=1024   # newer ms-swift/qwen3_vl reads this instead of MAX_PIXELS (450 tokens/frame at 854x480)
SWIFT_ARGS="--model Qwen/Qwen3-VL-8B-Instruct \
 --tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0.05 --target_modules all-linear \
 --freeze_vit true --freeze_aligner true \
 --torch_dtype bfloat16 --num_train_epochs 1 \
 --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
 --lr_scheduler_type cosine --warmup_ratio 0.05 \
 --max_length 12288 --truncation_strategy delete \
 --gradient_checkpointing true --attn_impl sdpa \
 --logging_steps 5 --save_total_limit 10 --save_only_model false \
 --dataloader_num_workers 4 --dataset_num_proc 8 --seed 42 --data_seed 42 \
 --split_dataset_ratio 0 --report_to tensorboard --add_version false"
