# SFT driver: the evaluated B858 Q3 route image + an action-expert LoRA merged at load.
FROM jm-a15-b858q3-route:20260923-v1
COPY overlay/ /app/jm_sft/
ARG LORA_RANK=16
ARG LORA_ALPHA=32
ENV JM_SFT_LORA=/app/jm_sft/lora.pt JM_SFT_RANK=${LORA_RANK} JM_SFT_ALPHA=${LORA_ALPHA}
ENTRYPOINT ["python", "/app/jm_sft/entrypoint.py"]
