"""Shortlist: "which four for this competition?", answered by rule.

The assistant only turns a sentence into an :class:`Ask` and words the outcome. Which Alphas
are named, in what order and with which figures is decided here and in
:mod:`.submit_advisor`, so a model cannot promote an Alpha, or invent one.

Two lists come back and are never merged. **Ready** passed every check the Submit Advisor
reads. **To check** has nothing against it but still waits on BRAIN, most often for its
correlations: those are leads, not recommendations.
"""

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..labs.fastexpr import ParseError, data_fields, distinct_operators, parse
from .submission_planner import correlations, grid, window_start
from .submit_advisor import CEILING, Advice

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

#: A lean Alpha: at most this many different operators (backfills are free) and data fields.
LEAN_OPERATORS = 4
LEAN_FIELDS = 2
#: BRAIN takes four regular Alphas a day.
DAY = 4
MAX_COUNT = 10
#: Any theme: one that pays more than 1x. A Power Pool theme is listed at 1x and is not for a
#: regular submission.
ANY_THEME = "any"
#: An operator BRAIN counts once whichever way it is written.
SPELLED = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}


@dataclass(frozen=True, slots=True)
class Named:
    """A competition or theme, by BRAIN's id and name."""

    id: str
    name: str
    multiplier: float | None = None


@dataclass(slots=True)
class Ask:
    """What was asked for, once every name in it is known to exist."""

    competition: Named | None = None
    #: :data:`ANY_THEME`, or a theme's id.
    theme: str | None = None
    region: str | None = None
    delay: int | None = None
    count: int = DAY
    #: Leave out Alphas over the lean limits. On unless they asked for the others too.
    lean: bool = True
    #: Names they used that match nothing, to say so rather than quietly ignore.
    unknown: list[str] = field(default_factory=list)


def matched(checks: Sequence[dict[str, Any]], check: str, key: str) -> list[Named]:
    """What an Alpha matches, from every check of that name.

    BRAIN sends the check more than once: one ``PASS`` listing what the Alpha matches and one
    ``WARNING`` listing what it does **not** (read 2026-12-30: a CHN Alpha passed CAC2026 and
    warned AQP202612). Only the passing one counts.
    """
    out: dict[str, Named] = {}
    for row in checks:
        if str(row.get("name", "")).upper() != check or str(row.get("result", "")) != "PASS":
            continue
        for item in row.get(key) or []:
            if isinstance(item, dict) and item.get("id"):
                value = item.get("multiplier")
                out[str(item["id"])] = Named(
                    str(item["id"]),
                    str(item.get("name") or item["id"]),
                    float(value) if isinstance(value, int | float) else None,
                )
    return list(out.values())


def competitions_of(checks: Sequence[dict[str, Any]]) -> list[Named]:
    return matched(checks, "MATCHES_COMPETITION", "competitions")


def known_themes(rows: Sequence[Sequence[dict[str, Any]]]) -> list[Named]:
    """Every paying theme BRAIN has judged these Alphas against, matched or not."""
    found: dict[str, Named] = {}
    for checks in rows:
        # Read as if all had passed: here the question is which themes exist.
        for theme in themes_of([c | {"result": "PASS"} for c in checks]):
            if (theme.multiplier or 0) > 1:
                found.setdefault(theme.id, theme)
    return list(found.values())


def themes_of(checks: Sequence[dict[str, Any]]) -> list[Named]:
    return matched(checks, "MATCHES_THEMES", "themes")


def shape(expression: str | None) -> tuple[int, int] | None:
    """``(different operators, data fields)``, or ``None`` when the expression will not parse."""
    if not expression:
        return None
    try:
        tree = parse(expression)
    except ParseError, RecursionError:
        return None
    # A leading minus is ``reverse``, another operator than the ``-`` between two values, but
    # both arrive as "-": counted as one here, which can only let an Alpha pass by one.
    operators = {SPELLED.get(name, name) for name in distinct_operators(tree)}
    return len(operators), len(data_fields(tree))


def is_lean(expression: str | None) -> bool | None:
    """Whether it keeps to the lean limits; ``None`` when that cannot be told."""
    found = shape(expression)
    return None if found is None else found[0] <= LEAN_OPERATORS and found[1] <= LEAN_FIELDS


def understand(
    payload: dict[str, Any],
    competitions: Sequence[Named],
    themes: Sequence[Named],
    regions: Sequence[str],
) -> Ask:
    """The model's reading of a message, with everything it names checked against what exists."""
    ask = Ask()
    # Models fill a key they were told to leave out with a word for nothing.
    payload = {
        k: v
        for k, v in payload.items()
        if not (isinstance(v, str) and v.strip().casefold() in {"", "null", "none", "n/a"})
    }

    def pick(value: Any, known: Sequence[Named]) -> Named | None:
        text = str(value).strip().casefold()
        return next((n for n in known if text in (n.id.casefold(), n.name.casefold())), None)

    if payload.get("competition"):
        ask.competition = pick(payload["competition"], competitions)
        if ask.competition is None:
            ask.unknown.append(f"competition “{str(payload['competition'])[:60]}”")
    if payload.get("theme"):
        named = pick(payload["theme"], themes)
        if named is not None:
            ask.theme = named.id
        elif str(payload["theme"]).strip().casefold() == ANY_THEME:
            ask.theme = ANY_THEME
        else:
            ask.unknown.append(f"theme “{str(payload['theme'])[:60]}”")
    if payload.get("region"):
        region = str(payload["region"]).strip().upper()
        if region in regions:
            ask.region = region
        else:
            ask.unknown.append(f"region “{region[:20]}”")
    if payload.get("delay") in (0, 1) and not isinstance(payload.get("delay"), bool):
        ask.delay = int(payload["delay"])
    count = payload.get("count")
    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
        ask.count = min(count, MAX_COUNT)
    ask.lean = payload.get("include_not_lean") is not True
    return ask


def fits(ask: Ask, settings: dict[str, Any], checks: Sequence[dict[str, Any]]) -> bool:
    """Whether an Alpha is in what was asked for. Lean is judged apart, so it can be counted."""
    if ask.region and str(settings.get("region") or "").upper() != ask.region:
        return False
    if ask.delay is not None and (0 if settings.get("delay") == 0 else 1) != ask.delay:
        return False
    if ask.competition and ask.competition.id not in {c.id for c in competitions_of(checks)}:
        return False
    if ask.theme == ANY_THEME:
        return any((t.multiplier or 0) > 1 for t in themes_of(checks))
    return not ask.theme or ask.theme in {t.id for t in themes_of(checks)}


def leads(
    advice: Sequence[Advice],
    days: dict[str, dict[date, float]],
    submitted: Sequence[str],
    limit: int,
) -> list[Advice]:
    """The best Alphas still waiting on BRAIN, each distinct from the ready ones, from what is
    already submitted and from the leads before it: a check spent on a repeat is wasted."""
    waiting = sorted(
        (a for a in advice if a.status == "needs_check"), key=lambda a: (-a.score, a.alpha_id)
    )
    against = [a.alpha_id for a in advice if a.status == "recommended"] + list(submitted)
    ids = list(dict.fromkeys([*(a.alpha_id for a in waiting), *against]))
    kept, dates, matrix = grid(days, ids)
    if not kept or not dates:
        return waiting[:limit]
    start = window_start(dates[-1])
    recent = matrix[np.array([d >= start for d in dates])]
    at = {a: i for i, a in enumerate(kept)}
    taken = [at[a] for a in against if a in at]
    out: list[Advice] = []
    for item in waiting:
        if len(out) >= limit:
            break
        column = at.get(item.alpha_id)
        if column is not None:
            if taken:
                row = correlations(recent[:, [column]], recent[:, taken])
                if np.any(np.nan_to_num(row, nan=-1.0) >= CEILING):
                    continue
            taken.append(column)
        out.append(item)
    return out


# -- what the model may say ---------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
#: Eight letters and digits: BRAIN's Alpha ids. A plain word has no digit and no inner capital.
_ID = re.compile(r"\b(?=\w*(?:\d|[a-z][A-Z]|[A-Z]{2}))[A-Za-z0-9]{8}\b")
#: Whole numbers this small are counts and positions, not figures about an Alpha.
SMALL = 10


def _numbers(value: Any) -> set[float]:
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, int | float):
        return {abs(float(value))}
    if isinstance(value, dict):
        return set().union(*(_numbers(v) for v in value.values()), set())
    if isinstance(value, list | tuple):
        return set().union(*(_numbers(v) for v in value), set())
    return {float(m) for m in _NUMBER.findall(str(value))}


def unsupported(text: str, facts: Any, ids: set[str]) -> list[str]:
    """Alpha ids and figures in a model's wording that the facts do not contain.

    Anything returned means the wording is thrown away. It cannot catch a wrong *reason*,
    which is why the list itself is always shown from the rules and never from the model.
    """
    # The facts hold other names of that shape too, TOP2000U among them.
    spoken_of = str(facts)
    bad = [i for i in _ID.findall(text) if i not in ids and i not in spoken_of]
    rest = text
    for known in sorted(ids, key=len, reverse=True):
        rest = rest.replace(known, " ")
    known_numbers = _numbers(facts)
    # A share is stored as 0.085 and spoken of as 8.5%.
    known_numbers |= {n * 100 for n in known_numbers}
    for token in _NUMBER.findall(_ID.sub(" ", rest)):
        places = len(token.partition(".")[2])
        said = float(token)
        if places == 0 and said <= SMALL:
            continue
        if not any(abs(round(n, places) - said) < 1e-9 for n in known_numbers):
            bad.append(token)
    return bad
