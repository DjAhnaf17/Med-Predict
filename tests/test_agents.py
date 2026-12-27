import json

import pytest
from fastapi.testclient import TestClient

from backend.agents import intake
from backend.graph import workflow
from backend.main import app


@pytest.fixture(autouse=True)
def vocab(monkeypatch):
    terms = lambda: ("headache", "itching", "skin rash", "nausea")
    monkeypatch.setattr(intake, "vocabulary", terms)
    monkeypatch.setattr(workflow, "vocabulary", terms)
    intake.matcher.cache_clear()
    yield
    intake.matcher.cache_clear()


def run(**kwargs):
    response = TestClient(app).post("/agents/stream", json=kwargs)
    assert response.status_code == 200
    return [json.loads(line) for line in response.iter_lines()]


@pytest.mark.parametrize("case", [
    {"message": "I can't breathe"}, {"notes": "slurred speech"},
    {"urgent": True}, {"symptoms": ["chest pain", "sweating"]},
])
def test_stop_before_inference(case):
    events = run(**case, confirm=True)
    assert [e.get("step") for e in events] == ["screen", None]
    assert events[-1]["status"] == "urgent" and "result" not in events[-1]


def test_review():
    first = run(message="I have headaches but no nausea")[-1]
    assert first["status"] == "follow_up" and first["symptoms"] == ["headache"]
    second = run(message="also nausea", symptoms=first["symptoms"], attempts=1)[-1]
    assert second["status"] == "review" and second["symptoms"] == ["headache", "nausea"]
    assert run(message="nothing", attempts=workflow.MAX_TRIAGE_RETRIES)[-1]["status"] == "abstained"


@pytest.mark.parametrize("valid", [True, False])
def test_only_verified_results_released(monkeypatch, valid):
    monkeypatch.setattr(workflow, "predict_disease_ml", lambda *a, **kw: [{"disease": "A", "probability": 1}])
    ref = dict(source="file#A", description="Example.", disease="A", distance=0.5)
    monkeypatch.setattr(workflow, "retrieve", lambda *a, **kw: [ref])
    monkeypatch.setattr(workflow, "checked_excerpt", lambda r: {
        "excerpt": "Example." if valid else "Invented.", "source": r["source"]})
    events = run(symptoms=["itching", "skin rash"], confirm=True)
    assert [e["step"] for e in events[:-1]] == list(workflow.STEPS)
    assert all(set(e) == {"step", "label"} for e in events[:-1])
    assert ("result" in events[-1]) == valid
    assert "Invented." not in str(events)


def test_suggestion_requires_acceptance(monkeypatch):
    from backend.agents import conversation
    monkeypatch.setattr(conversation, "suggest", lambda *_: "headache")
    proposal = run(message="My head is pounding", symptoms=["itching"])[-1]
    assert proposal["pending"] == "headache" and proposal["symptoms"] == ["itching"]
    for answer in ("yes", "no"):
        response = run(message=answer, symptoms=["itching"], pending=proposal["pending"])[-1]
        assert response["pending"] is None
        assert ("headache" in response["symptoms"]) == (answer == "yes")
        assert "result" not in response
    assert run(message="remove headache", symptoms=["itching", "headache"])[-1]["symptoms"] == ["itching"]


def test_clarifications_and_interrupt():
    assert run(message="I feel like I might throw up")[-1]["pending"] == "nausea"
    fever = run(message="itching and fever")[-1]
    assert fever["pending"] == "fever" and fever["symptoms"] == ["itching"]
    assert run(message="mild", pending="fever", symptoms=["itching"])[-1]["symptoms"] == ["itching", "mild fever"]
    assert run(message="no fever", symptoms=["mild fever", "itching"])[-1]["symptoms"] == ["itching"]
    assert run(message="I can't catch my breath", pending="headache")[-1]["status"] == "urgent"


@pytest.mark.parametrize("choice, status", [
    ({"source": "file#A", "excerpt": "Example."}, "complete"),
    ({"source": "file#B", "excerpt": "Example."}, "abstained"),
    ({"source": "file#A", "excerpt": "Missing."}, "abstained"),
    (None, "abstained"),
])
def test_cached_selection_is_checked(monkeypatch, choice, status):
    from types import SimpleNamespace
    ref = dict(source="file#A", description="Example.", disease="A", distance=0.1, choice=choice)
    monkeypatch.setattr(workflow, "PORTABLE_ASSETS", "test")
    monkeypatch.setattr(workflow, "index", lambda: SimpleNamespace(search=lambda *_: [ref]))
    monkeypatch.setattr(workflow, "predict_disease_ml", lambda *a, **kw: [{"disease": "A", "probability": 1}])
    monkeypatch.setattr(workflow, "checked_excerpt", lambda _: pytest.fail("Unexpected live generation"))
    event = run(symptoms=["itching", "skin rash"], confirm=True)[-1]
    assert event["status"] == status
    assert ("result" in event) == (status == "complete")
