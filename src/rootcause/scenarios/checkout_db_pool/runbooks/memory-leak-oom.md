+++
id = "memory-leak-oom"
title = "Memory leak and out-of-memory restarts"
services = ["checkout-api", "payments-api", "orders-worker"]
tags = ["memory", "oom", "restarts", "leak"]
+++

# Memory leak and out-of-memory restarts

## Symptoms
- Memory grows steadily until the process is killed (`OOMKilled`, exit code 137), then restarts.
- Errors in bursts at each restart; a saw-tooth memory graph.

## Check
1. Memory per instance over the last hours: steady growth or a sudden jump?
2. Restart count and exit codes.
3. A deploy that added caching, large payloads or a new library?

## Remediation
1. Roll back the deploy that introduced the growth (see `rollback-a-deploy`).
2. Temporary: raise the memory limit or restart instances on a schedule.
3. Take a heap profile to find the leak.
