+++
id = "high-latency-triage"
title = "High latency triage"
services = ["checkout-api", "payments-api"]
tags = ["latency", "performance", "slow"]
+++

# High latency triage

## Check, in order
1. Is it one service or many? Many services at once points to shared infrastructure (network, database, DNS).
2. Did anything change: deploys, config, feature flags, traffic?
3. Saturation: CPU, memory, thread or connection pools, queue depth.
4. Dependencies: slow upstream calls in logs (timeouts, retries).

## Next
- Pool saturation → see `db-connection-pool-exhaustion`.
- A bad deploy → see `rollback-a-deploy`.
