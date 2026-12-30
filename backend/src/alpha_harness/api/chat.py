"""Talking to the assistant.

Where diversity comes from: dropdowns give everyone who picks the same options the same
answer, a sentence in someone's own words does not. What comes back is a list of real data
fields, checked against the catalogue, ready to hand to a lab that runs them.
"""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from ..brain.errors import BrainError
from ..catalog.queries import Tuple4
from ..db.models import ChatMessage
from ..labs.playbook import REGIONS
from ..llm.chat import DEFAULT_REASONING, Reasoning, reasoning_options
from ..llm.registry import LLMModels
from ..llm.submissions import explain, read
from ..schemas import Out
from ..tools import shortlist
from ..tools.base_payment import theme_multiplier
from ..vault.yields import checks_of
from .competitions import is_ongoing
from .deps import State, refuse
from .tools import AdvisedAlpha, advise_on

router = APIRouter(prefix="/api/chat", tags=["chat"])
log = structlog.get_logger(__name__)


class ReasoningOption(Out):
    value: Reasoning
    level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]
    label: str
    description: str


class ChatOptions(Out):
    models: LLMModels
    reasoning: list[ReasoningOption]
    default_reasoning: Reasoning
    note: str


class ChatThreadSummary(Out):
    id: int
    title: str
    #: ``USA/D1/TOP3000``.
    scope: str
    updated_at: str | None


class ThreadScope(Out):
    instrument_type: str
    region: str
    delay: int
    universe: str


class ChatMessageOut(Out):
    id: int
    role: Literal["user", "assistant"]
    text: str
    #: ``picks``, ``model``, ``reasoning`` and ``tokens`` on an assistant reply.
    meta: dict[str, Any]
    created_at: str | None


class ChatThreadOut(Out):
    id: int
    title: str
    scope: ThreadScope
    messages: list[ChatMessageOut]


class LLMUsage(Out):
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int
    total_tokens: int


class ChatReply(Out):
    thread_id: int
    reply: str
    #: ``{field, why}`` and whatever else the model said about the field.
    picks: list[dict[str, Any]]
    datasets: list[str]
    #: Field ids the model named that do not exist in the catalogue.
    dropped: list[str]
    catalog_note: str | None
    usage: LLMUsage
    model: str
    reasoning: Reasoning


@router.get("/options")
async def options(state: State) -> ChatOptions:
    """The two choices a conversation offers: which model, and how hard to think."""
    return ChatOptions.model_validate(
        {
            "models": state.llm.registry.roster(),
            "reasoning": reasoning_options(),
            "defaultReasoning": DEFAULT_REASONING,
            "note": (
                "Thinking harder is not free — those tokens come out of the same daily "
                "budget as the answer. Normal is the right choice almost always."
            ),
        }
    )


@router.get("/threads")
async def threads(
    state: State, limit: Annotated[int, Query(ge=1, le=200)] = 30
) -> list[ChatThreadSummary]:
    return [
        ChatThreadSummary.model_validate(
            {
                "id": t.id,
                "title": t.title,
                "scope": f"{t.region}/D{t.delay}/{t.universe}",
                "updatedAt": t.updated_at.isoformat() if t.updated_at else None,
            }
        )
        for t in await state.chat.threads(limit)
    ]


@router.get("/threads/{thread_id}")
async def thread(thread_id: int, state: State) -> ChatThreadOut:
    found = await state.chat.thread(thread_id)
    if found is None:
        raise refuse(404, "no_such_thread", "No such conversation.")
    row, messages = found
    return ChatThreadOut.model_validate(
        {
            "id": row.id,
            "title": row.title,
            "scope": {
                "instrumentType": row.instrument_type,
                "region": row.region,
                "delay": row.delay,
                "universe": row.universe,
            },
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "text": m.text,
                    "meta": m.meta,
                    "createdAt": m.created_at.isoformat() if m.created_at else None,
                }
                for m in messages
            ],
        }
    )


@router.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(thread_id: int, state: State) -> None:
    await state.chat.delete(thread_id)


class Say(BaseModel):
    """One message. Everything except the text has a sensible default."""

    text: str = Field(description="Your idea, in your own words")
    scope: Tuple4
    thread_id: int | None = Field(default=None, description="Omit to start a new conversation")
    model: str | None = None
    reasoning: Reasoning = DEFAULT_REASONING
    dataset_ids: list[str] = Field(
        default_factory=list, description="Narrow it to particular datasets"
    )


@router.post("")
async def say(body: Say, state: State) -> ChatReply:
    """Send a message and get back a reply plus the fields it chose.

    Anything the assistant names that is not really in the catalogue is dropped before
    you see it and reported in ``dropped`` — an invented field costs a simulation to
    discover, and the consultant has a limited number each day.
    """
    try:
        answered = await state.chat.say(
            body.thread_id,
            body.text,
            scope=body.scope,
            model=body.model,
            reasoning=body.reasoning,
            dataset_ids=body.dataset_ids,
        )
    except ValueError as exc:
        # A market with nothing downloaded or an unknown conversation: each phrases itself,
        # so say it rather than raising a bare 500.
        raise refuse(400, "cannot_answer", str(exc)) from exc
    return ChatReply.model_validate(answered)


# --- What to submit ----------------------------------------------------------


class ShortlistAlpha(Out):
    """One Alpha the rules chose. Every figure is BRAIN's or the vault's, never the model's."""

    alpha_id: str
    brain_url: str
    region: str | None
    universe: str | None
    sharpe: float | None
    fitness: float | None
    returns: float | None
    turnover: float | None
    prod_correlation: float | None
    score: float
    operators: int | None
    fields: int | None
    theme_multiplier: float | None
    competitions: list[str]
    #: Why it is worth submitting, and what to know first, strongest first.
    strengths: list[str]
    cautions: list[str]


class Shortlist(Out):
    """The rules' answer. ``ready`` and ``to_check`` are never merged: see ``tools.shortlist``."""

    #: What was filtered on, in words.
    title: str
    ready: list[ShortlistAlpha]
    #: Nothing against them yet, but BRAIN still has checks to run.
    to_check: list[ShortlistAlpha]
    wanted: int
    #: Alphas that fitted the request but are over the lean limits.
    not_lean: int
    #: BRAIN's day, and how many regular Alphas it still takes in it.
    brain_day: str
    slots_left: int
    #: For a competition: when it closes, and how many of yours its board counts. It can lag.
    closes_at: str | None
    board_alphas: int | None
    as_of: str


class SubmissionAsk(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    #: The market the conversation is filed under; it does not filter the shortlist.
    scope: Tuple4
    thread_id: int | None = Field(default=None, description="Omit to start a new conversation")
    model: str | None = None
    reasoning: Reasoning = DEFAULT_REASONING


class SubmissionReply(Out):
    thread_id: int
    reply: str
    shortlist: Shortlist | None
    model: str
    tokens: int


#: Reasons shown per Alpha: enough to decide on, short enough to read.
REASONS = 4
#: How many of the newest Alphas are read for the themes now running.
THEME_SAMPLE = 400

OTHER = (
    "Here I only choose from Alphas your Tasks have already found. To run new simulations, "
    "open a Lab. To find data for an idea, switch this conversation to Find data."
)
UNWORDED = (
    "I could not word an answer that the list supports, so I left it out. The last list above "
    "still stands; ask again, or open the Alpha for its details."
)


async def _running(state: State) -> tuple[list[dict[str, Any]], bool]:
    """``(competitions running now that you are in, whether BRAIN answered)``."""
    try:
        listed = await state.endpoints.competitions()
    except BrainError:
        log.warning("submissions.competitions_failed", exc_info=True)
        return [], False
    now = datetime.now(UTC)
    return [c for c in listed if is_ongoing(c, now) and c.get("signUpDate")], True


async def _themes(state: State) -> list[shortlist.Named]:
    rows = await state.alphas.catalog.query(
        "SELECT checks FROM alpha WHERE checks LIKE '%MATCHES_THEMES%' "
        "ORDER BY date_created DESC NULLS LAST LIMIT ?",
        [THEME_SAMPLE],
    )
    return shortlist.known_themes([checks_of(r.get("checks")) for r in rows])


def _title(ask: shortlist.Ask, themes: list[shortlist.Named]) -> str:
    parts: list[str] = []
    if ask.competition:
        parts.append(ask.competition.name)
    if ask.theme == shortlist.ANY_THEME:
        parts.append("any paying theme")
    elif ask.theme:
        parts.append(next(t.name for t in themes if t.id == ask.theme))
    if ask.region or ask.delay is not None:
        delay = "" if ask.delay is None else f"D{ask.delay}"
        parts.append(" ".join(p for p in (ask.region, delay) if p))
    return " · ".join(parts) or "All your Tasks"


def _row(alpha: AdvisedAlpha, checks: list[dict[str, Any]]) -> ShortlistAlpha:
    settings = alpha.settings or {}
    found = shortlist.shape(alpha.expression)
    return ShortlistAlpha(
        alpha_id=alpha.alpha_id,
        brain_url=alpha.brain_url,
        region=settings.get("region"),
        universe=settings.get("universe"),
        sharpe=alpha.sharpe,
        fitness=alpha.fitness,
        returns=alpha.returns,
        turnover=alpha.turnover,
        prod_correlation=alpha.prod_correlation,
        score=alpha.score,
        operators=found[0] if found else None,
        fields=found[1] if found else None,
        theme_multiplier=theme_multiplier(checks),
        competitions=[c.name for c in shortlist.competitions_of(checks)],
        strengths=alpha.strengths[:REASONS],
        cautions=alpha.cautions[:REASONS],
    )


async def _choose(
    state: State,
    ask: shortlist.Ask,
    running: list[dict[str, Any]],
    themes: list[shortlist.Named],
) -> Shortlist:
    left_out = 0
    checks_by_id: dict[str, list[dict[str, Any]]] = {}

    def keep(row: dict[str, Any], checks: list[dict[str, Any]]) -> bool:
        nonlocal left_out
        if not shortlist.fits(ask, row.get("settings") or {}, checks):
            return False
        # An expression that cannot be read is not shown to be lean, so it is not called it.
        if ask.lean and shortlist.is_lean(row.get("expression")) is not True:
            left_out += 1
            return False
        checks_by_id[str(row["alphaId"])] = checks
        return True

    advised, ctx, allowance = await advise_on(state, keep, ask.count)
    rows = {a.alpha_id: a for a in advised}
    ready = [a for a in advised if a.status == "recommended"]
    # As many leads as there are places the ready ones leave open, and a few to fall back on.
    waiting = shortlist.leads(
        ctx["advice"], ctx["days"], ctx["locked"], max(0, ask.count - len(ready)) + 2
    )
    closes: str | None = None
    board: int | None = None
    if ask.competition:
        listed = next(c for c in running if str(c["id"]) == ask.competition.id)
        closes = listed.get("endDate")
        try:
            detail = await state.endpoints.competition(ask.competition.id)
            standing = detail.get("leaderboard")
            board = standing.get("alphas") if isinstance(standing, dict) else None
        except BrainError:
            log.warning("submissions.board_failed", exc_info=True)
    return Shortlist(
        title=_title(ask, themes),
        ready=[_row(a, checks_by_id[a.alpha_id]) for a in ready],
        to_check=[_row(rows[a.alpha_id], checks_by_id[a.alpha_id]) for a in waiting],
        wanted=ask.count,
        not_lean=left_out,
        brain_day=allowance["today"],
        slots_left=allowance["alphaRemaining"],
        closes_at=closes,
        board_alphas=board,
        as_of=datetime.now(UTC).isoformat(),
    )


def _summary(found: Shortlist) -> str:
    """What the rules decided, in words of their own: this opens every shortlist reply."""
    ready, waiting = len(found.ready), len(found.to_check)
    if not ready and not waiting:
        lines = [f"{found.title}: nothing to submit or check among your Tasks' Alphas."]
    elif not ready:
        lines = [
            f"{found.title}: nothing is ready yet. {waiting} "
            f"{'is' if waiting == 1 else 'are'} worth checking on BRAIN first."
        ]
    else:
        lines = [f"{found.title}: {ready} ready to submit, in the order shown."]
        if ready < found.wanted:
            lines.append(f"You asked for {found.wanted}.")
        if waiting:
            lines.append(f"{waiting} more to check on BRAIN first.")
    if found.slots_left == 0:
        lines.append(f"BRAIN day {found.brain_day} is full, so these are for the next one.")
    else:
        lines.append(f"Places left in BRAIN day {found.brain_day}: {found.slots_left}.")
    if found.not_lean:
        lines.append(f"Left out {found.not_lean} that are not lean.")
    return " ".join(lines)


@router.post("/submissions")
async def submissions(body: SubmissionAsk, state: State) -> SubmissionReply:
    """Ask in plain words which Alphas to submit, for a competition, a theme or a market.

    The Submit Advisor's rules choose; the model only reads the question and words the answer.
    Submits nothing and runs no simulation. Spends up to two assistant requests.
    """
    history: list[ChatMessage] = []
    if body.thread_id is not None:
        opened = await state.chat.thread(body.thread_id)
        if opened is None:
            raise refuse(404, "no_such_thread", "No such conversation.")
        history = opened[1]
    earlier = next(
        (m.meta["shortlist"] for m in reversed(history) if (m.meta or {}).get("shortlist")), None
    )

    running, answered = await _running(state)
    known = [shortlist.Named(str(c["id"]), str(c.get("name") or c["id"])) for c in running]
    themes = await _themes(state)
    asked = await read(state.llm, body.text, history, known, themes, model=body.model)
    tokens = asked.tokens
    found: Shortlist | None = None

    async def worded(shown: dict[str, Any]) -> str | None:
        nonlocal tokens
        ids = {a["alphaId"] for a in [*shown["ready"], *shown["toCheck"]]}
        # The links carry the ids again and nothing to say.
        facts = shown | {
            key: [{k: v for k, v in a.items() if k != "brainUrl"} for a in shown[key]]
            for key in ("ready", "toCheck")
        }
        said, spent = await explain(
            state.llm, body.text, history, facts, ids, model=body.model, reasoning=body.reasoning
        )
        tokens += spent
        return said

    if asked.kind == "other":
        reply = OTHER
    elif asked.kind == "question" and earlier is not None:
        reply = await worded(earlier) or UNWORDED
    else:
        ask = shortlist.understand(asked.payload, known, themes, list(REGIONS))
        if ask.unknown:
            # Never the unfiltered list instead: it would read as the answer to what they asked.
            reply = f"I found no {' or '.join(ask.unknown)}, so I have not made a list."
            if not answered:
                reply += " BRAIN did not answer when I asked which competitions are running."
            elif known:
                reply += f" Running now: {', '.join(n.name for n in known)}."
        else:
            found = await _choose(state, ask, running, themes)
            reply = _summary(found)
            if (found.ready or found.to_check) and (
                said := await worded(found.model_dump(mode="json", by_alias=True))
            ):
                reply += f"\n\n{said}"

    stored = found.model_dump(mode="json", by_alias=True) if found else None
    thread_id = await state.chat.record(
        body.thread_id,
        body.text,
        reply,
        scope=body.scope,
        mode="submissions",
        shortlist=stored,
        model=asked.model,
        reasoning=body.reasoning,
        tokens=tokens,
    )
    return SubmissionReply(
        thread_id=thread_id, reply=reply, shortlist=found, model=asked.model, tokens=tokens
    )
