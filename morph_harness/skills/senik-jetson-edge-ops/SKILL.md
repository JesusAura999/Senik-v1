---
name: senik-jetson-edge-ops
description: Jetson Orin Nano 8GB unified RAM safety and LoRA hot-swap hygiene.
regimes: [SYSTEM_OPS, OMNI_COMPOUND]
triggers: [jetson, 192.168.55.1, lora, vram, oom, 8082, 8086, senik-max]
version: 1.0
author: Senik
---
# Jetson Orin Nano Edge Hygiene
- Unified RAM ceiling is 7,619 MiB; keep tool manifests <= 550 tokens when running Senik-Max-27B on Jetson.
- Always serialize `:8082/:8086` LoRA hot-swaps and clear adapters back to 0.0 after completion.
- Restore `15W` power mode after any `MAXN_SUPER` burst.
