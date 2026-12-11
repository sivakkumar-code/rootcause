+++
id = "disk-full"
title = "Disk full"
services = ["postgres-orders", "orders-worker"]
tags = ["disk", "storage", "logs", "no-space"]
+++

# Disk full

## Symptoms
- Writes fail: `No space left on device`; the database may become read-only.
- Disk usage at 100% on one volume.

## Check
1. Which volume is full, and what grew: logs, temporary files, database WAL?
2. Is log rotation working?

## Remediation
1. Free space: delete rotated logs and temporary files (never database data files).
2. Grow the volume.
3. Fix log rotation or retention so it doesn't happen again.
