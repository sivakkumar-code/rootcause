+++
id = "upstream-dependency-latency"
title = "Slow upstream dependency"
services = ["checkout-api", "payments-api"]
tags = ["latency", "dependency", "timeout", "third-party", "retries"]
+++

# Slow upstream dependency

## Symptoms
- Latency of the calling service rises; logs show slow or timed-out calls to one dependency
  (e.g. `fraud-check call took 1800ms`).
- Error rate rises only if the calls time out and the caller has no fallback.

## Check
1. Which dependency is slow, and since when? Compare with the start of the incident.
2. Is the slowdown big and frequent enough to explain the symptoms, or a single slow call?
3. Are retries multiplying the load on the dependency?

## Remediation
1. Lower the client timeout and enable the fallback (e.g. skip the optional check).
2. Turn off retries that amplify the load; add a circuit breaker.
3. Contact the dependency's owner or provider.
