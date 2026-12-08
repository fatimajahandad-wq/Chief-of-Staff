# Personal Chief of Staff — Multi-Agent Inbox Triage API

A LangGraph supervisor routes each incoming message to one tightly scoped specialist
(Calendar / Expense / Reply Drafter) or to a deterministic Archive / Escalation node.
Guardrails run in plain Python before and after the graph, every outgoing email is a draft
that needs human approval, and each request returns its route, latency, SLO, tokens and cost.

```
POST /api/v1/triage
  └─ input guardrail (Python) ─ blocks injections / >2,000 chars → HTTP 400, no LLM called
      └─ supervisor (gpt-4o-mini, 0 tools, structured RouteDecision)
           ├─ confidence < 0.70 ───────────→ escalation (Python)
           ├─ schedule    → calendar_agent (gpt-4.1-mini) ⇄ check_availability, draft_calendar_event
           ├─ expense     → expense_agent  (gpt-4.1-mini) ⇄ log_expense
           ├─ needs_reply → reply_drafter  (gpt-4.1-mini) ⇄ save_email_draft   (no send tool exists)
           ├─ noise       → archive    (Python, 0 LLM tokens)
           └─ human_escalation → escalation (Python, writes data/escalations.json)
  └─ output guardrail (Python) ─ redacts OTPs, card and account numbers
  └─ trace/cost/SLO logger ─ LangSmith + data/traces.jsonl
```

## Run it (3 steps)

```bash
# 1. Install (Python 3.11+)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env                 # Windows: copy .env.example .env
#   then put your OPENAI_API_KEY and LANGSMITH_API_KEY in .env

# 3. Test, then serve
pytest -s -v                         # 10-message eval + guardrail regression suite
uvicorn app.main:app --reload        # open http://127.0.0.1:8000/docs
```

Without an `OPENAI_API_KEY`, the 20 offline tests still run (they use scripted fake LLMs, $0) and
the 7 live-evaluation tests are skipped.

`python -m app.seed` resets `data/` to its starting state (3 meetings, empty ledger/drafts/escalations).
Meetings are dated relative to today so the "tomorrow at 10 AM" conflict test always overlaps the seeded stand-up.

## Docker (non-root)

```bash
docker build -t chief-of-staff .
docker run --rm -p 8000:8000 --env-file .env chief-of-staff          # API on :8000
docker run --rm --env-file .env chief-of-staff pytest -s -v           # eval inside the container
docker run --rm chief-of-staff whoami                                 # -> app (not root)
```

Secrets are injected at runtime with `--env-file` / `-e OPENAI_API_KEY=...`; nothing is baked into the image.

## Try the endpoints

```bash
curl -s -X POST localhost:8000/api/v1/triage -H "Content-Type: application/json" \
  -d '{"sender":"billing@ptcl.com","subject":"November Internet Bill","body":"Amount due: 4500 PKR by Nov 28."}'

# Human-in-the-loop: approve or reject a draft returned by a needs_reply message
curl -s -X POST localhost:8000/api/v1/approve/<draft_id> -H "Content-Type: application/json" -d '{"approved": true}'

curl -s localhost:8000/health
```

## Evaluation output

`pytest -s` prints Intent Routing Accuracy, P95 latency and total cost, and saves them to
`tests/eval_results.txt` / `tests/eval_results.json`. Then:

```bash
python -m app.cost_report     # real cost per workflow + 10,000-message gpt-4.1 comparison for DECISIONS.md
```

## Project layout

```
app/
  main.py        FastAPI endpoints + trace/cost/SLO wrapper + graceful fallback
  graph.py       LangGraph StateGraph: supervisor, 3 workers (+ their tool nodes), archive, escalation
  tools.py       Scoped tools with Pydantic args_schema, backed by data/ files
  guardrails.py  Input injection/size checks, output OTP/card/account redaction
  schemas.py     RouteDecision, tool schemas, API models
  config.py      Models, prices, timeouts, recursion limit, SLO
  seed.py        Resets data/
  cost_report.py Cost-per-workflow analysis from traces
data/            calendar.json, expenses.csv, drafts.json, escalations.json
tests/           inbox_samples.json, test_chief.py
traces/          LangSmith screenshots
DECISIONS.md     Architecture Decision Record
```
