python scripts/virtual_client_bench.py \
    --model-path /workspace/models/Qwen3-32B-FP8 \
    --sim-config-path test/assets/mock/config.qwen32b.aic.json \
    --bench-mode simulation \
    --request-rate 10 \
    --initial-context-len-mean 1024 \
    --append-len-mean 512 \
    --output-len-mean 64