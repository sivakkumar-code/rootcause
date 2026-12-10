+++
id = "queue-consumer-lag"
title = "Queue consumer lag"
services = ["orders-worker"]
tags = ["queue", "kafka", "lag", "worker", "backlog"]
+++

# Queue consumer lag

## Symptoms
- Orders are processed minutes late; consumer lag grows steadily.
- The worker is running but slow, or some partitions have no consumer.

## Check
1. Lag per partition: all partitions, or one stuck partition?
2. Worker errors or retries on one poison message?
3. Fewer worker instances than usual?

## Remediation
1. Scale out the workers (up to the number of partitions).
2. Move the poison message to a dead-letter queue.
