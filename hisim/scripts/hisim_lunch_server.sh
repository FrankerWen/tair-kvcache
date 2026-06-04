export HISIM_SIMULATION_MODE=OFFLINE

python3 -m hisim.simulation.sglang.launch_server \
  --model-path "/workspace/models/Qwen3-32B-FP8" \
  --sim-config-path test/assets/mock/config.qwen32b.aic.json \
  --skip-server-warmup \
  --enable-hierarchical-cache \
  --hicache-storage-backend mooncake \
  --log-level warning