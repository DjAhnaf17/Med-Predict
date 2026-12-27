"""One LangGraph invocation per user turn. Only carry intake state across turns."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from backend.agents.intake import emergency, vocabulary
from backend.agents.conversation import generation_lock, respond
from backend.config import PORTABLE_ASSETS
from backend.portable import index
from backend.config import MAX_TRIAGE_RETRIES
from backend.ml.ml_tool import predict_disease_ml
from backend.rag.pipeline import checked_excerpt
from backend.rag.disease_index import disease_id, retrieve



class Turn(TypedDict, total=False):
    pending: str | None
    message: str
    notes: str
    urgent: bool
    symptoms: list[str]
    attempts: int
    confirm: bool
    status: str
    reply: str
    scores: list[dict]
    records: list[dict]
    candidate: dict | None
    result: dict


def screen(state):
    if state["urgent"] or emergency(state["message"] + " " + state["notes"], state["symptoms"]):
        return {"status": "urgent", "reply": (
            "An urgent selection or possible emergency phrase stopped the analysis. "
            "If this describes a current emergency, call local emergency services immediately."
        )}
    return {"status": "intake"}


def intake(state):
    terms, pending, response = respond(state["message"], state["symptoms"], state["pending"])
    if len(terms) > 30:
        return {"status": "review", "pending": None, "reply": "Please select at most 30 terms."}
    if pending:
        return {"status": "follow_up", "pending": pending, "symptoms": terms, "reply": response}
    prefix = response + " " if response else ""
    if emergency("", terms):
        return {"status": "urgent", "reply": "Analysis stopped. For a current emergency call local emergency services immediately."}
    if response and state["message"] and len(terms) < 2:
        return {"status": "follow_up", "symptoms": terms, "reply": response +
                (" What other symptom is present, if any?" if terms else " Which symptoms are present?")}
    if len(terms) < 2:
        attempts = 0 if terms != state["symptoms"] else state["attempts"] + 1
        if attempts > MAX_TRIAGE_RETRIES:
            return {"status": "abstained", "reply": "Too few recognized terms for this demo. Start a new example."}
        return {"status": "follow_up", "symptoms": terms, "attempts": attempts,
                "reply": prefix + ("I have " + terms[0] + ". What else is present, if anything?" if terms else
                          "Which symptoms are present? Try two specific terms such as itching and skin rash.")}
    if state["confirm"] and not state["message"] and set(terms) <= set(vocabulary()):
        return {"status": "confirmed", "symptoms": terms}
    return {"status": "review", "symptoms": terms, "attempts": 0,
            "reply": prefix + "I have " + ", ".join(terms) + ". You can correct these or confirm to run the check."}


def predict(state):
    return {"scores": predict_disease_ml(state["symptoms"], strict=True)}


def research(state):
    labels = [row["disease"] for row in state["scores"]]
    rows = (index().search(state["symptoms"], labels, disease_id) if PORTABLE_ASSETS
            else retrieve(", ".join(state["symptoms"]), candidates=labels))
    if not rows or {disease_id(x) for x in labels} != {disease_id(r["disease"]) for r in rows}:
        return {"status": "abstained", "reply": "The model and reference index disagree. Results withheld."}
    return {"records": rows}


def reasoning(state):
    if PORTABLE_ASSETS:
        return {"candidate": state["records"][0]["choice"]}
    with generation_lock:
        return {"candidate": checked_excerpt(state["records"][0])}


def validate(state):
    ref, item = state["records"][0], state["candidate"]
    if (not item or item.get("source") != ref["source"] or not item.get("excerpt")
            or item["excerpt"] not in ref["description"]):
        return {"status": "abstained", "reply": "No verified excerpt was selected. Results withheld."}
    return {"status": "complete", "reply": "One source sentence matched the retrieved record.",
            "result": {"scores": state["scores"], "evidence": item,
                       "references": [{k: r[k] for k in ("disease", "distance", "description")}
                                      for r in state["records"]]}}


STEPS = {"screen": "Emergency phrase check", "intake": "Symptom review",
         "predict": "XGBoost ranking", "research": "MiniLM + ChromaDB retrieval",
         "reasoning": "MedGemma selection", "validate": "Source verification"}

if PORTABLE_ASSETS:
    STEPS.update(research="MiniLM similarity search", reasoning="Cached MedGemma selection")

builder = StateGraph(Turn)
for node in (screen, intake, predict, research, reasoning, validate):
    builder.add_node(node)
builder.add_edge(START, "screen")
builder.add_conditional_edges("screen", lambda s: END if s["status"] == "urgent" else "intake")
builder.add_conditional_edges("intake", lambda s: "predict" if s["status"] == "confirmed" else END)
builder.add_edge("predict", "research")
builder.add_conditional_edges("research", lambda s: "reasoning" if s["status"] == "confirmed" else END)
builder.add_edge("reasoning", "validate")
builder.add_edge("validate", END)
graph = builder.compile()


def stream_turn(message="", symptoms=(), attempts=0, confirm=False, notes="", urgent=False, pending=None):
    state = Turn(pending=pending, message=message, symptoms=list(dict.fromkeys(symptoms)), attempts=attempts,
                 confirm=confirm, notes=notes, urgent=urgent)
    for update in graph.stream(state, stream_mode="updates"):
        for name, values in update.items():
            if name == "intake":
                state["pending"] = None
            state.update(values)
            yield {"step": name, "label": STEPS[name]}
    yield {k: state[k] for k in ("status", "reply", "symptoms", "attempts", "pending", "result") if k in state}
