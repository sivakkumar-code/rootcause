+++
id = "rollback-a-deploy"
title = "Roll back a deploy"
services = ["checkout-api", "payments-api", "orders-worker"]
tags = ["deploy", "rollback", "release"]
+++

# Roll back a deploy

## When
A recent deploy is the likely cause of an incident and the previous version was healthy.

## Steps
1. Find the deploy id and the previous version (deploy history).
2. Announce the rollback in the incident channel.
3. Redeploy the previous version with the standard pipeline (no manual changes on servers).
4. Watch error rate and latency for 10 minutes.

## Verify
- Error rate and latency back to the levels before the bad deploy.
- Open a follow-up ticket to fix and re-release the change safely.
