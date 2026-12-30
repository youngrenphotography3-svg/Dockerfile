# ruff: noqa: S101  -- a test file asserts
"""What to submit, asked in words: the rules choose, the model only reads and explains."""

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from alpha_harness import state as state_module
from alpha_harness.api import chat as chat_api
from alpha_harness.api import tools as tools_api
from alpha_harness.api.lab_tasks import TaskAlpha
from alpha_harness.brain.errors import BrainTransportError
from alpha_harness.brain.schemas import Alpha
from alpha_harness.config import Settings
from alpha_harness.llm.keys import LLMError
from alpha_harness.llm.service import Answer
from alpha_harness.tools import shortlist as sl

if TYPE_CHECKING:
    from pathlib import Path

CAC = {"id": "CAC2026", "name": "China Alpha Competition"}
AQP = {"id": "AQP202612", "name": "Alpha Quality Project December 2026"}
GBR_THEME = {"id": "AyomoJD", "multiplier": 2.5, "name": "DEU/D1 GBR/D1 Theme"}
PP_THEME = {"id": "EygJeO4", "multiplier": 1, "name": "D1 Underutilized Fields Power Pool"}
LEAN = "subtract(group_zscore(ts_backfill(aa, 63), industry), group_zscore(bb, industry))"
HEAVY = "rank(ts_delta(aa, 5)) * zscore(bb) + ts_rank(cc, 20) / ts_std_dev(dd, 60)"


def comp(result: str, *items: dict[str, Any]) -> dict[str, Any]:
    return {"name": "MATCHES_COMPETITION", "result": result, "competitions": list(items)}


def theme(result: str, *items: dict[str, Any]) -> dict[str, Any]:
    return {"name": "MATCHES_THEMES", "result": result, "themes": list(items)}


#: The shape BRAIN sent for a CHN Alpha on 2026-12-30: what it matches, then what it does not.
CHN = [comp("PASS", CAC), comp("WARNING", AQP), theme("WARNING", GBR_THEME)]
GBR = [comp("WARNING", AQP, CAC), theme("PASS", GBR_THEME) | {"multiplier": 2.5}]


def test_only_a_passing_check_is_a_match() -> None:
    assert [c.id for c in sl.competitions_of(CHN)] == ["CAC2026"]
    assert sl.competitions_of(GBR) == []
    assert sl.themes_of(CHN) == [] and [t.id for t in sl.themes_of(GBR)] == ["AyomoJD"]
    known = sl.known_themes([CHN, [theme("PENDING", PP_THEME)]])
    assert [t.id for t in known] == ["AyomoJD"]


def test_lean_counts_spellings_once_and_backfills_not_at_all() -> None:
    assert sl.shape(LEAN) == (2, 2)
    assert sl.shape("add(rank(aa), bb) + cc") == (2, 3)
    assert sl.is_lean(LEAN) is True and sl.is_lean(HEAVY) is False
    assert sl.is_lean("rank((") is None and sl.is_lean(None) is None


def test_names_are_checked_before_they_filter() -> None:
    comps, themes = [sl.Named(**CAC)], [sl.Named(**GBR_THEME)]

    def ask(**payload: Any) -> sl.Ask:
        return sl.understand(payload, comps, themes, ["CHN", "GBR"])

    assert ask(competition="cac2026", count=99).competition == comps[0]
    assert ask(count=99).count == sl.MAX_COUNT and ask(count=True).count == sl.DAY
    assert ask(theme="DEU/D1 GBR/D1 Theme").theme == "AyomoJD"
    assert ask(theme="any").theme == sl.ANY_THEME
    assert ask(competition="null", region="").unknown == []
    assert len(ask(competition="XYZ", region="MARS", theme="blue").unknown) == 3


def test_wording_is_held_to_the_facts() -> None:
    facts = {
        "ready": [{"alphaId": "A1za8RwQ", "sharpe": 2.713, "returns": 0.0854}],
        "u": "TOP2000U",
    }
    ids = {"A1za8RwQ"}
    fine = "A1za8RwQ in TOP2000U has Sharpe 2.71 and returns of 8.5%. Submit up to 4."
    assert sl.unsupported(fine, facts, ids) == []
    assert sl.unsupported("Try 9qMa17wo.", facts, ids) == ["9qMa17wo"]
    assert sl.unsupported("A1za8RwQ has Sharpe 2.91.", facts, ids) == ["2.91"]
    assert sl.unsupported("Turnover is 45%.", facts, ids) == ["45"]


# -- the whole conversation, with a stand-in model ----------------------------------


def candidate(alpha_id: str, checks: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    return {
        "id": alpha_id,
        "region": "CHN",
        "sharpe": 2.6,
        "expression": LEAN,
        "prod": 0.4,
        "pending": False,
        "checks": checks,
    } | over


class Model:
    """Answers in turn, and keeps what it was sent."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.sent: list[dict[str, Any]] = []

    async def generate(self, **sent: Any) -> Answer:
        self.sent.append(sent)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Answer(json.dumps(answer), "stand-in", 1, 1, 0, 2)


def series(seed: int, base: np.ndarray | None = None) -> dict[date, float]:
    values = np.random.default_rng(seed).normal(size=900)
    if base is not None:
        values = base + values * 0.1
    start = date(2023, 1, 2)
    return {start + timedelta(days=i): float(v) for i, v in enumerate(values)}


def talk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rows: list[dict[str, Any]],
    turns: list[tuple[str, Model]],
    days: dict[str, dict[date, float]] | None = None,
    offline: bool = False,
) -> list[Any]:
    monkeypatch.setattr(state_module, "Settings", lambda: Settings(data_dir=tmp_path))
    soon = (datetime.now(UTC) + timedelta(days=4)).isoformat()
    past = (datetime.now(UTC) - timedelta(days=20)).isoformat()
    running = {"startDate": past, "endDate": soon, "signUpDate": past}

    async def listed() -> list[dict[str, Any]]:
        if offline:
            raise BrainTransportError("down", maybe_delivered=False)
        return [CAC | running, AQP | running]

    async def one(_: str) -> dict[str, Any]:
        return {"leaderboard": {"rank": 9, "alphas": 2}}

    async def nothing(*_: Any, **__: Any) -> dict[Any, float]:
        return {}

    async def pnl(ids: list[str]) -> dict[str, dict[date, float]]:
        return {i: d for i, d in (days or {}).items() if i in ids}

    async def found(_: Any) -> list[TaskAlpha]:
        return [
            TaskAlpha.model_validate(
                {
                    "trialId": n,
                    "number": n,
                    "alphaId": r["id"],
                    "expression": r["expression"],
                    "settings": {"region": r["region"], "delay": 1, "universe": "TOP2000U"},
                    "value": r["sharpe"],
                    "sharpe": r["sharpe"],
                    "fitness": 1.6,
                    "turnover": 0.1,
                    "returns": 0.12,
                    "drawdown": 0.02,
                    "margin": 0.002,
                    "testSharpe": 2.0,
                    "afterCostSharpe": 2.0,
                    "prodCorrelation": r["prod"],
                    "feasible": True,
                    "failedChecks": [],
                    "refusedBy": [],
                    "submittable": True,
                    "pending": r["pending"],
                    "taskId": 1,
                    "taskName": "t",
                }
            )
            for n, r in enumerate(rows)
        ]

    async def run() -> list[Any]:
        s = state_module.AppState()
        await s.startup()
        try:
            s.endpoints.competitions = listed  # type: ignore[method-assign]
            s.endpoints.competition = one  # type: ignore[method-assign]
            s.alphas.daily_pnl = pnl  # type: ignore[method-assign]
            s.backfill.schedule_returns = lambda _: None  # type: ignore[method-assign]
            monkeypatch.setattr(tools_api, "submittable_alphas", found)
            monkeypatch.setattr(tools_api, "_refresh_submitted", nothing)
            monkeypatch.setattr(tools_api, "_multipliers", nothing)
            if rows:
                await s.alphas.save_alphas(
                    [
                        Alpha.model_validate(
                            {
                                "id": r["id"],
                                "type": "REGULAR",
                                "status": "UNSUBMITTED",
                                "dateCreated": "2026-12-30T00:00:00Z",
                                "settings": {
                                    "region": r["region"],
                                    "delay": 1,
                                    "universe": "TOP2000U",
                                },
                                "regular": {"code": r["expression"]},
                                "is": {"sharpe": r["sharpe"], "checks": r["checks"]},
                            }
                        )
                        for r in rows
                    ]
                )
            out: list[Any] = []
            thread: int | None = None
            for text, model in turns:
                monkeypatch.setattr(s.llm, "generate", model.generate)
                body = chat_api.SubmissionAsk.model_validate(
                    {
                        "text": text,
                        "thread_id": thread,
                        "scope": {
                            "instrument_type": "EQUITY",
                            "region": "USA",
                            "delay": 1,
                            "universe": "TOP3000",
                        },
                    }
                )
                out.append(await chat_api.submissions(body, s))
                thread = out[-1].thread_id
            stored = await s.chat.thread(thread) if thread else None
            assert stored is not None and len(stored[1]) == 2 * len(turns)
            return out
        finally:
            await s.shutdown()

    return asyncio.run(run())


ROWS = [
    candidate("CHNready", CHN),
    candidate("CHNwait1", CHN, pending=True, prod=None, sharpe=2.9),
    candidate("CHNheavy", CHN, expression=HEAVY, sharpe=3.5),
    candidate("CHNlow01", CHN, sharpe=1.8),
    candidate("CHNlow02", CHN, sharpe=1.8, pending=True, prod=None),
    candidate("GBRtheme", GBR, region="GBR", sharpe=2.4),
]


def ids(rows: list[Any]) -> list[str]:
    return [r.alpha_id for r in rows]


def test_a_competition_question(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ask = {"kind": "shortlist", "competition": "CAC2026", "count": 4}
    model = Model(ask, {"reply": "CHNready has a Sharpe of 2.6."})
    follow = Model({"kind": "question"}, {"reply": "CHNwait1 still waits on BRAIN."})
    first, second = talk(monkeypatch, tmp_path, ROWS, [("four for CAC?", model), ("why?", follow)])
    found = first.shortlist
    assert ids(found.ready) == ["CHNready"] and ids(found.to_check) == ["CHNwait1"]
    assert found.not_lean == 1 and found.slots_left == 4 and found.board_alphas == 2
    assert "1 ready to submit" in first.reply and "You asked for 4" in first.reply
    assert first.reply.endswith("CHNready has a Sharpe of 2.6.") and first.tokens == 4
    # The follow-up is answered from the same list, not a new one.
    assert second.shortlist is None and second.reply == "CHNwait1 still waits on BRAIN."
    assert "CHNready" in follow.sent[1]["user"]


def test_a_theme_question(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = Model({"kind": "shortlist", "theme": "AyomoJD", "region": "GBR"}, {"reply": "Good."})
    got = talk(monkeypatch, tmp_path, ROWS, [("GBR theme?", model)])[0]
    assert ids(got.shortlist.ready) == ["GBRtheme"]
    assert got.shortlist.ready[0].theme_multiplier == 2.5
    assert "DEU/D1 GBR/D1 Theme" in model.sent[0]["user"]


@pytest.mark.parametrize(
    "answer",
    [{"reply": "Submit zzQ9mm1A first."}, {"reply": "Its Sharpe is 4.44."}, LLMError("spent")],
)
def test_a_model_that_invents_or_fails_is_not_shown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Any
) -> None:
    model = Model({"kind": "shortlist", "competition": "CAC2026"}, answer)
    got = talk(monkeypatch, tmp_path, ROWS, [("CAC?", model)])[0]
    assert ids(got.shortlist.ready) == ["CHNready"]
    assert "zzQ9mm1A" not in got.reply and "4.44" not in got.reply and "\n" not in got.reply


def test_an_unknown_name_makes_no_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = Model({"kind": "shortlist", "competition": "Olympics"})
    got = talk(monkeypatch, tmp_path, ROWS, [("Olympics?", model)])[0]
    assert got.shortlist is None and "China Alpha Competition" in got.reply


def test_brain_being_down_is_said(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = Model({"kind": "shortlist", "competition": "CAC"})
    got = talk(monkeypatch, tmp_path, ROWS, [("CAC?", model)], offline=True)[0]
    assert got.shortlist is None and "BRAIN did not answer" in got.reply


def test_running_a_screen_is_declined(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    got = talk(monkeypatch, tmp_path, [], [("run 100 sims", Model({"kind": "other"}))])[0]
    assert got.shortlist is None and got.reply == chat_api.OTHER


def test_a_copy_is_not_worth_a_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    first = series(1)
    base = np.array(list(first.values()))
    rows = [
        candidate("CHNready", CHN),
        candidate("CHNcopy1", CHN, pending=True, prod=None, sharpe=3.2),
        candidate("CHNfresh", CHN, pending=True, prod=None),
    ]
    days = {"CHNready": first, "CHNcopy1": series(2, base), "CHNfresh": series(3)}
    model = Model({"kind": "shortlist", "region": "CHN"}, {"reply": "Good."})
    got = talk(monkeypatch, tmp_path, rows, [("CHN?", model)], days)[0]
    assert ids(got.shortlist.ready) == ["CHNready"] and ids(got.shortlist.to_check) == ["CHNfresh"]


def test_a_market_is_not_crowded_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    better = [candidate(f"GBRbest{i}", GBR, region="GBR", sharpe=4.0) for i in range(12)]
    model = Model({"kind": "shortlist", "region": "CHN"}, {"reply": "Good."})
    got = talk(monkeypatch, tmp_path, [*better, ROWS[0]], [("CHN?", model)])[0]
    assert ids(got.shortlist.ready) == ["CHNready"]
