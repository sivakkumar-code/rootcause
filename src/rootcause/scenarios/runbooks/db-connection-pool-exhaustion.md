+++
id = "db-connection-pool-exhaustion"
title = "Database connection pool exhaustion"
services = ["checkout-api", "orders-worker"]
tags = ["database", "connection-pool", "timeout", "5xx", "latency"]
+++

# Database connection pool exhaustion

## Symptoms
- HTTP 503 / 5xx errors rising, p95 latency jumping to around the pool timeout (2 s).
- Logs: `Timeout acquiring DB connection after 2000ms (pool_size=…, in_use=…, waiting=…)`.
- Metrics: `db_pool_in_use` flat at the pool size, `db_pool_waiting` above 0.
- The database itself usually looks healthy (normal CPU, connections far below `max_connections`).

## Check
1. Is `db_pool_in_use` equal to the pool size, and `db_pool_waiting` > 0?
2. Did a deploy change concurrency (workers, threads, async tasks) or how connections are held (transactions)?
3. Are there slow queries holding connections longer than usual?

## Common causes
- Concurrency raised above the pool size: more workers than connections, so requests queue for a connection.
- Connections held for the whole request (e.g. one transaction per request) instead of per query.
- Connection leaks: connections not returned to the pool.

## Remediation
1. **Fastest, safest:** roll back the deploy that changed concurrency or connection handling (see runbook
   `rollback-a-deploy`).
2. If a rollback isn't possible: lower worker concurrency to at most the pool size, or raise the pool size, staying
   well under the database's `max_connections` across all instances.
3. Fix forward later: hold connections only for the duration of a query.

## Verify
- `db_pool_waiting` back to 0, error rate below 1%, p95 latency back to normal (~200 ms) for 10 minutes.
