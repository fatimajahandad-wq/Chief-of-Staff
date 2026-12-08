"""FastAPI app: /api/v1/triage, /api/v1/approve/{draft_id}, /health + trace/cost/SLO wrapper."""
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()  # must run before LangChain reads LANGSMITH_* / OPENAI_API_KEY

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app.config import (DATA_DIR, RECURSION_LIMIT, ROUTER_MODEL, SLO_TARGET_MS,  # noqa: E402
                        WORKER_MODEL, cost_usd, file_lock)
from app.graph import get_graph  # noqa: E402
from app.guardrails import check_input, log_blocked_attempt, redact  # noqa: E402
from app.schemas import (ApproveRequest, ApproveResponse, Observability,  # noqa: E402
                         TriageRequest, TriageResponse)
from app.tools import queue_escalation, set_draft_status  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("chief.api")

def warm_up() -> None:
    """Pay the cold-start cost (imports, graph build, first TLS connection) at boot,
    not on the first real user's request. Never blocks startup if it fails."""
    started = time.perf_counter()
    try:
        from app.graph import get_router_llm, get_worker_llm
        get_graph()
        if os.getenv("OPENAI_API_KEY"):
            cfg = {"run_name": "warm_up", "tags": ["warm-up"]}
            get_router_llm().bind(max_tokens=1).invoke("ping", config=cfg)
            get_worker_llm().bind(max_tokens=1).invoke("ping", config=cfg)
        logger.info("Warm-up complete in %d ms", (time.perf_counter() - started) * 1000)
    except Exception as exc:  # a failed warm-up must never stop the API from starting
        logger.warning("Warm-up skipped: %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warm_up()
    yield


app = FastAPI(title="Personal Chief of Staff", version="1.0.0", lifespan=lifespan,
              description="Multi-agent inbox triage with guardrails, HITL approval and cost/SLO tracing.")


def _observability(usage: list[dict], started: float) -> Observability:
    latency_ms = int((time.perf_counter() - started) * 1000)
    inp = sum(u["input_tokens"] for u in usage)
    out = sum(u["output_tokens"] for u in usage)
    w_in = sum(u["input_tokens"] for u in usage if u["model"] == WORKER_MODEL)
    w_out = sum(u["output_tokens"] for u in usage if u["model"] == WORKER_MODEL)
    cost = sum(cost_usd(u["model"], u["input_tokens"], u["output_tokens"]) for u in usage)
    return Observability(latency_ms=latency_ms, slo_target_ms=SLO_TARGET_MS, slo_met=latency_ms <= SLO_TARGET_MS,
                         router_model=ROUTER_MODEL, worker_model=WORKER_MODEL,
                         input_tokens=inp, output_tokens=out,
                         worker_input_tokens=w_in, worker_output_tokens=w_out,
                         estimated_cost_usd=round(cost, 6))


def _write_local_trace(resp: TriageResponse, usage: list[dict]) -> None:
    """Local JSON trace metadata (mirrors what LangSmith shows), one line per request."""
    record = resp.model_dump() | {"usage_by_node": usage, "ts": time.time()}
    with file_lock:
        with (DATA_DIR() / "traces.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/v1/triage", response_model=TriageResponse)
def triage(req: TriageRequest):
    started = time.perf_counter()
    trace_id = f"req_{uuid.uuid4().hex[:6]}"
    message = req.model_dump()

    # 1) Input guardrail — runs BEFORE any LLM is touched.
    allowed, reason = check_input(req.sender, req.subject, req.body)
    if not allowed:
        log_blocked_attempt(trace_id, req.sender, req.subject, req.body, reason)
        return JSONResponse(status_code=400, content={
            "trace_id": trace_id, "blocked": True, "reason": reason,
            "route_taken": ["input_guardrail"],
            "detail": "Message rejected by input guardrail. No agent was invoked."})

    # 2) Graph — wrapped so OpenAI timeouts / rate limits / recursion never crash the API.
    config = {"recursion_limit": RECURSION_LIMIT, "run_name": "chief_of_staff_triage",
              "tags": ["chief-of-staff"], "metadata": {"trace_id": trace_id, "sender": req.sender}}
    try:
        state = get_graph().invoke({"trace_id": trace_id, "message": message,
                                    "route_taken": ["input_guardrail"], "usage": [], "messages": []},
                                   config=config)
    except Exception as exc:
        logger.exception("Graph failure trace_id=%s: %s", trace_id, type(exc).__name__)
        queue_escalation(trace_id, message, reason=f"system_error:{type(exc).__name__}")
        resp = TriageResponse(
            trace_id=trace_id, intent="human_escalation", confidence=None,
            reasoning="Automatic processing failed; message queued for a human.",
            route_taken=["input_guardrail", "fallback_escalation", "output_guardrail"],
            action_summary="We couldn't process this automatically right now. It has been queued for human review.",
            draft_id=None, observability=_observability([], started))
        _write_local_trace(resp, [])
        return resp

    # 3) Output guardrail — redact OTPs / cards / account numbers from everything we return.
    decision = state.get("decision") or {}
    usage = state.get("usage", [])
    route = state.get("route_taken", []) + ["output_guardrail"]
    final_intent = decision.get("intent", "human_escalation")
    if "low_confidence_override" in route:
        final_intent = "human_escalation"
    resp = TriageResponse(
        trace_id=trace_id, intent=final_intent, confidence=decision.get("confidence"),
        reasoning=redact(decision.get("reasoning")), route_taken=route,
        action_summary=redact(state.get("action_summary", "No action taken.")),
        draft_id=state.get("draft_id"), observability=_observability(usage, started))

    # 4) Trace / cost / SLO log (LangSmith receives the full trace automatically via env vars).
    logger.info("trace_id=%s intent=%s route=%s latency_ms=%s cost=$%.6f slo_met=%s", trace_id, resp.intent,
                "->".join(route), resp.observability.latency_ms, resp.observability.estimated_cost_usd,
                resp.observability.slo_met)
    _write_local_trace(resp, usage)
    return resp


@app.post("/api/v1/approve/{draft_id}", response_model=ApproveResponse)
def approve(draft_id: str, req: ApproveRequest):
    try:
        draft = set_draft_status(draft_id, req.approved)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if draft is None:
        raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found")
    if req.approved:
        logger.info("SIMULATED SEND draft_id=%s to=%s", draft_id, draft["recipient"])
        msg = f"Draft approved. Email to {draft['recipient']} marked as sent (simulated)."
    else:
        msg = "Draft rejected. Nothing was sent."
    return ApproveResponse(draft_id=draft_id, status=draft["status"], message=msg)
