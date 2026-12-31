"""Stream progress and only the validated final payload."""
import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

router = APIRouter()


class AgentRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list, max_length=30)
    pending: str | None = Field(default=None, max_length=80)
    message: str = Field(default="", max_length=600)
    notes: str = Field(default="", max_length=1000)
    attempts: int = Field(default=0, ge=0, le=10)
    confirm: bool = False
    urgent: bool = False


@router.post("/agents/stream")
def agents(payload: AgentRequest):
    def events():
        try:
            # Lazy import keeps FastAPI cold startup fast when serving /health and /predict.
            from .workflow import stream_turn

            for event in stream_turn(**payload.model_dump()):
                yield json.dumps(event, allow_nan=False) + "\n"
        except Exception as exc:
            logging.getLogger(__name__).error("Agent failure: %s", type(exc).__name__)
            yield json.dumps({"error": "Analysis unavailable. Check local model and index setup."}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
