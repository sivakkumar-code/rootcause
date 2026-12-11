# 🔍 RootCause

[![CI](https://github.com/sivakkumar-code/rootcause/actions/workflows/ci.yml/badge.svg)](https://github.com/sivakkumar-code/rootcause/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![Type checked: mypy strict](https://img.shields.io/badge/types-mypy%20strict-informational)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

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
    IC -->|asks| LA[🔎 Log Analyst]
    IC -->|asks| MA[📈 Metrics Analyst]
    IC -->|asks| DH[🚢 Deploy Historian]
    IC -->|asks| RE[📚 Runbook Expert]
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
.venv/bin/rootcause investigate --show-steps                # the Incident Commander asks the specialists
.venv/bin/rootcause investigate --agent logs --show-steps   # or one specialist alone (logs, metrics, deploys, runbooks)
.venv/bin/rootcause investigate --json                      # the report as JSON
.venv/bin/rootcause followup "Why was the payments deploy ruled out?"   # ask about a finished investigation
.venv/bin/rootcause investigate --fresh                     # investigations are saved; --fresh starts over
.venv/bin/rootcause approve 1 --reject 2 --reason "…"     # decide on proposed actions (simulated, never real)
```

### HTTP API

```bash
export ROOTCAUSE_API_KEYS="ops:$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
.venv/bin/rootcause serve                 # http://127.0.0.1:8000, interactive docs at /docs

KEY=…   # the part after "ops:"
curl -N -X POST -H "X-API-Key: $KEY" http://127.0.0.1:8000/v1/incidents/checkout_db_pool/investigation
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"decisions": [{"action": 1, "verdict": "approve"}]}' \
     http://127.0.0.1:8000/v1/incidents/checkout_db_pool/approval
```

The investigation streams its progress as Server-Sent Events (`progress` events, then one `result` or `error`).
Every `/v1` route needs a key (`X-API-Key`); the key's name is recorded as who decided on actions. Errors are JSON
(`{"error": {"code", "message", "request_id"}}`) with the matching status code; `/health` and `/ready` need no key.

### Evals

```bash
.venv/bin/rootcause eval                      # investigate the 4 golden incidents and grade them (about 8 minutes)
.venv/bin/rootcause eval --retrieval-only     # only the runbook search (no investigations)
.venv/bin/rootcause eval --langsmith          # also record a LangSmith experiment (needs a key that can read)
.venv/bin/rootcause eval --gate --repeat 2    # exit by the quality bar (pass rates; see evals/gate.py)
```

Four golden incidents, each with a hand-written expected answer (`scenarios/<name>/expected.json`): a deploy that
exhausts a connection pool, a memory leak with a red-herring deploy a minute after a crash, a payment-provider
outage where no deploy is at fault (a rollback is the wrong answer), and a database overloaded by a batch job that
looks like pool exhaustion. Code checks grade each report: root cause named, red herrings not blamed and ruled
out, evidence labelled with its real source, runbooks cited, the right rollback (or none), every specialist
answered. A report goes to `.rootcause-data/evals/`.

In CI, `.github/workflows/evals.yml` runs `rootcause eval --gate --repeat 2` with the real model when a push changes the agents, tools, evals or golden data (or by hand from the Actions tab). It needs the `GOOGLE_API_KEY` repository secret, and shows as an `eval-gate` check with the report in the run summary.

### Tracing (optional)

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (see `.env.example`) to send each investigation to
[LangSmith](https://smith.langchain.com) as one trace: the Incident Commander's run, and inside it every specialist
it asked, with each model call and tool call. The trace id is printed on stderr and is the `investigation_id` in the
logs. A trace contains the prompts, the alert and the tool results, so keep tracing off for data that must not
leave your machine.

## Development

```bash
.venv/bin/pre-commit install    # once: run the checks below automatically on every commit

.venv/bin/ruff check .          # lint
.venv/bin/ruff format .         # format
.venv/bin/mypy                  # strict type check
.venv/bin/pytest --cov          # tests + coverage (must stay ≥ 90%)
```

CI runs the same checks on every push and pull request, on Python 3.12 and 3.14. Tests use fake models, so CI
needs no API keys.

## Progress

| Step | What it added |
|---|---|
| ✅ 00 | Python project, typed settings, first Gemini call, tests with a fake model |
| ✅ 01 | Quality gates: ruff, mypy (strict), coverage ≥ 90%, pre-commit, GitHub Actions CI |
| ✅ 02 | Domain models, connector interfaces (`LogSource`, `MetricSource`, `DeploySource`, `RunbookSource`), fixture connectors, and a reproducible synthetic incident (`checkout_db_pool`) |
| ✅ 03 | First tool (`search_logs`) and a single triage agent; `rootcause investigate`; agent tests with a scripted fake model |
| ✅ 04 | Log Analyst specialist: `summarize_logs` (all matching lines grouped by pattern), `search_logs` with total match count and most-recent-first truncation, long-message shortening |
| ✅ 05 | Metrics Analyst (`list_metrics`, `query_metric` with stats and biggest changes) and Deploy Historian (`recent_deploys`); `rootcause investigate --agent logs\|metrics\|deploys` |
| ✅ 06 | Incident Commander (supervisor) with the three specialists as its tools; each tool returns only the specialist's report; unusable or unfinished specialist answers are reported, not passed on |
| ✅ 07 | Structured `IncidentReport` (validated fields: root cause, evidence by source and time, timeline, ruled out, confidence, next steps); invalid reports go back to the model to fix; `--json` output; exit code 1 when no report |
| ✅ 08 | Error handling: retries with backoff for rate limits and other temporary failures, model-call timeouts, a failing specialist doesn't stop the investigation, partial results and exit codes (0 report, 1 no report, 2 failed) instead of tracebacks, tool bugs returned to the model, JSON logs (`--log-level`), failure tests with fake models |
| ✅ 09 | LangSmith tracing (optional, off by default): one trace per investigation with each specialist nested under the call that asked it, investigation metadata on every run, the trace id shared with the logs, traces flushed before exit; trace-shape tests with a mock LangSmith client |
| ✅ 10 | Runbook Expert (RAG): runbooks split into sections, embedded with Gemini (`gemini-embedding-2`) and searched by meaning (`search_runbooks`, `read_runbook`); answers cite `[runbook > section]`; the report lists the runbooks its next steps follow; runbook vectors cached on disk; embedding calls get timeouts and retries; 10 runbooks including near-misses |
| ✅ 11 | Incident Commander rebuilt as an explicit LangGraph `StateGraph`: fixed stages (plan → 3 specialists in parallel → assess, with up to 2 rounds of follow-ups → Runbook Expert, always → report → code check); the check sends a report back once if its evidence cites a specialist that gave no answer or a runbook the Runbook Expert didn't cite; retries per stage; `--show-steps` prints each round |
| ✅ 12 | Saved investigations: a LangGraph SQLite checkpointer, one thread per incident; an unfinished investigation resumes without re-running finished steps, a finished one is shown from storage (no model calls, `--fresh` starts over); `rootcause followup` answers questions from the saved record and keeps them; only listed types can be loaded back |
| ✅ 13 | Human approval: after the report the commander proposes up to 3 actions (rollback, scale, restart); code checks each (known service, a rollback only to an earlier version from the deploy history) and sends problems back once; the investigation pauses (`interrupt()`, exit code 3) until `rootcause approve` approves, edits or rejects every action; only approved actions run, on a simulated target, with who and when recorded |
| ✅ 14 | HTTP API (FastAPI): the investigation streams its progress live (Server-Sent Events); read a saved investigation, ask follow-ups, approve actions; named API keys; JSON errors with the right status codes and a request id, never a traceback; request time limits; one operation per incident at a time; `/health`, `/ready`; `rootcause serve` |
| ✅ 15 | Evals: 4 golden incidents with hand-written expected answers (two caused by a deploy, one where no deploy is at fault, one that looks like pool exhaustion but is a database overload); code checks of the report's content (root cause, red herrings, evidence labels, runbooks, the right rollback or none); runbook retrieval eval; `rootcause eval`, with LangSmith datasets and experiments; prompt changes measured with it (from 0/4 to 3/4 incidents passing every check) |
| ✅ 16 | Eval gate in CI: real-model evals when agent code changes (or by hand), each incident twice, a pass-rate quality bar in code (each check ≥ 75%, the right action 100%, retrieval ≥ 90% first), provider-error cases retried and left out, the report in the run summary; one eval at a time across branches |
