"""The assistant's other half: which Alphas to submit.

Two short model calls around a decision neither makes. The first reads the message into a
filter; the rules choose (:mod:`..tools.shortlist`); the second explains what was chosen. The
rules' own summary always opens the reply, and wording that names an Alpha or a figure the
facts do not hold is dropped, leaving that summary alone.
"""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import structlog

from ..tools.shortlist import Named, unsupported
from .chat import REASONING, Reasoning, transcript
from .keys import LLMError
from .prompts import SUBMISSION_ASK, SUBMISSION_REPLY
from .text import loads_or

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..db.models import ChatMessage
    from .service import LLMService

log = structlog.get_logger(__name__)

type Kind = Literal["shortlist", "question", "other"]

ASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["shortlist", "question", "other"]},
        "competition": {"type": "string"},
        "theme": {"type": "string"},
        "region": {"type": "string"},
        "delay": {"type": "integer"},
        "count": {"type": "integer"},
        "include_not_lean": {"type": "boolean"},
    },
    "required": ["kind"],
}
REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
}


@dataclass(slots=True)
class Read:
    """A message, read."""

    kind: Kind
    payload: dict[str, Any]
    model: str
    tokens: int


async def read(
    llm: LLMService,
    text: str,
    history: list[ChatMessage],
    competitions: Sequence[Named],
    themes: Sequence[Named],
    *,
    model: str | None,
) -> Read:
    def menu(items: Sequence[Named]) -> str:
        return "\n".join(f"  {n.id}: {n.name}" for n in items) or "  (none)"

    answer = await llm.generate(
        system=SUBMISSION_ASK,
        user="\n\n".join(
            [
                f"COMPETITIONS RUNNING NOW:\n{menu(competitions)}",
                f"THEMES SEEN ON THEIR ALPHAS:\n{menu(themes)}",
                transcript(history),
                f"THEIR MESSAGE:\n{text}",
            ]
        ),
        model_ref=model,
        temperature=0.0,
        response_schema=ASK_SCHEMA,
        # Filling in a form: thinking harder about it only spends the budget.
        thinking="MINIMAL",
    )
    payload = loads_or(answer.text)
    kind = payload.get("kind")
    if kind not in ("shortlist", "question", "other"):
        raise LLMError(
            "The model did not return a readable request, so nothing was looked up. "
            "Try again, or pick another model."
        )
    return Read(kind, payload, answer.model, answer.total_tokens)


async def explain(
    llm: LLMService,
    text: str,
    history: list[ChatMessage],
    facts: dict[str, Any],
    ids: set[str],
    *,
    model: str | None,
    reasoning: Reasoning,
) -> tuple[str | None, int]:
    """``(wording, tokens)``. No wording when the model failed or said what is not in the facts:
    the list stands without it, so this never fails the message."""
    try:
        answer = await llm.generate(
            system=SUBMISSION_REPLY,
            user="\n\n".join(
                [
                    f"FACTS:\n{json.dumps(facts, ensure_ascii=False)}",
                    transcript(history),
                    f"THEIR MESSAGE:\n{text}",
                ]
            ),
            model_ref=model,
            temperature=0.2,
            response_schema=REPLY_SCHEMA,
            thinking=REASONING[reasoning]["level"],
        )
    except LLMError as exc:
        log.warning("submissions.explain_failed", error=str(exc))
        return None, 0
    said = str(loads_or(answer.text).get("reply") or "").strip()
    invented = unsupported(said, facts, ids)
    if invented:
        log.warning("submissions.unsupported", said=invented[:10])
    return (said if said and not invented else None), answer.total_tokens
