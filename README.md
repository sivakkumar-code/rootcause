# 🔍 RootCause

**A multi-agent incident-response assistant built with LangGraph and LangSmith.**

When an alert fires ("checkout-api error rate 12%"), RootCause's **Incident Commander** (a supervisor agent)
runs the investigation by calling specialist sub-agents as tools:

| Sub-agent | Job |
|---|---|
| 🔎 Log Analyst | searches service logs for errors and patterns |
| 📈 Metrics Analyst | reads latency / error-rate / CPU metrics and spots anomalies |
| 🚢 Deploy Historian | answers "what changed?": recent deploys and config changes |
| 📚 Runbook Expert | finds the right runbook steps (RAG) |

The commander combines the findings and states the **likely root cause** along with the evidence. It then proposes a
**remediation** (rollback, restart, scale up), waits for **human approval** before doing anything risky, and writes
the **postmortem**.

```mermaid
flowchart TB
    A[🚨 Alert] --> IC[🧑‍✈️ Incident Commander<br/>supervisor]
    IC -->|tool call| LA[🔎 Log Analyst]
    IC -->|tool call| MA[📈 Metrics Analyst]
    IC -->|tool call| DH[🚢 Deploy Historian]
    IC -->|tool call| RE[📚 Runbook Expert]
    IC --> H{👤 Human approval}
    H -->|approve| ACT[⚙️ Remediation]
    IC --> PM[📝 Postmortem]
```

The agents read data through **connector interfaces** (`LogSource`, `MetricSource`, `DeploySource`,
`RunbookSource`), so the same agents work with any company's tools: fixture files for tests, Prometheus and
Grafana Loki in the demo stack, or Datadog, Elastic and others. Development and CI use **synthetic local data**, so
they're free and the tests are deterministic.

**Built to production standards:** typed and tested code, CI with an eval quality gate, tracing and SLOs,
human approval before any production change, prompt-injection defense, PII masking, multi-tenant isolation,
Docker + Postgres, and CD.

## How this repo is built: one step per branch

This project is built **step by step, from "hello LLM" to production**. Each step lives on its own branch and
builds on the previous one, so you can see exactly **what** was added and **why**.

- `main`: the latest completed step (the full code at the end)
- `step-00-…`, `step-01-…`, …: one branch per step, each created from the previous one
- Compare any two steps: `git diff step-03-first-tool step-04-log-analyst`

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env            # add your Gemini key from https://aistudio.google.com/apikey

.venv/bin/pytest -q             # tests use fake models: no key needed
.venv/bin/rootcause ask "What is the root cause of an incident?"
```

## Progress

| Step | What it added |
|---|---|
| ✅ 00 | Python project, typed settings, first Gemini call, tests with a fake model |
