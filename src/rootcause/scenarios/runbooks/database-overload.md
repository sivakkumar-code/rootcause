+++
id = "database-overload"
title = "Database overload"
services = ["postgres-orders"]
tags = ["database", "postgres", "cpu", "slow-queries", "max-connections"]
+++

# Database overload

## Symptoms
- Many services that share the database get slow or fail at the same time.
- Database CPU near 100%, or `active_connections` close to `max_connections`.
- Logs: `too many clients already`, `canceling statement due to statement timeout`.

## Check
1. Database CPU, active connections and slow-query log: is the database itself the bottleneck?
2. A new or changed query (missing index, full table scan) after a deploy or migration?
3. A batch job or report running against the primary?

## Remediation
1. Stop or pause the batch job, or kill the runaway queries.
2. Add the missing index, or roll back the migration.
3. Move read-heavy traffic to a replica.

## Not this runbook
- Database healthy (normal CPU, connections far below the limit) but one service times out acquiring a
  connection: that is the service's own pool, see `db-connection-pool-exhaustion`.
