"""Trial 21: the same brain, spread out (docs/DECISIONS.md).

Trial 15 put about a fifth of the big paper account in each of 5 stocks, most days from the
same corner of the market, so one bad morning in one theme moved the whole account. Trial 21
changes nothing about the brain. It changes only how its list is bought: the top 20 by
conviction instead of the top 5, at most 4 from any one sector, each at a twentieth of the
account less the 2% cash reserve.

Trial 15's top 5 is still listed, locked and graded every day (the $100 account still
mirrors it), so the two lists are compared on the same sessions. ``spec()`` is the rule book,
written to the registry before the first trial 21 order.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from stoa import event_signals, membership
from stoa.broker.base import BrokerPosition
from stoa.experiments import Registry
from stoa.models import PlannedOrder
from stoa.newsbrain import trial15

SPEC = "trial21:spread:v1"
NAME = "trial21:preregistration"
DECIDED = date(2026, 12, 30)
PICKS = 20
GROUP_CAP = 4  # at most this many of the 20 from one sector
RESERVE = trial15.RESERVE  # 2% cash; each pick gets (1 - RESERVE) / PICKS of equity
SESSIONS = 20  # graded sessions both lists need before the line is read, once
REASON = "trial21_pick"


def spec() -> dict[str, Any]:
    """The pre-registered rules, written to the registry before the first trial 21 order."""
    return {
        "spec": SPEC,
        "decided": f"{DECIDED} by the owner",
        "question": "does the same brain's list, bought as 20 stocks with at most 4 from one "
        "sector instead of its top 5, give the big paper account a steadier ride without "
        "giving up return for the swing it takes",
        "why": "through the 2026-12-29 close trial 15 held about 20% of the account in each of "
        "5 stocks. Of its 155 graded picks, 98 were Information Technology, and on 16 of 31 "
        "graded days at least 4 of the 5 came from one sector. 86 of the 155 beat SPY after "
        "costs (55.5%), average edge +0.35% a pick, average win +3.69%, average loss -3.80%. "
        "The day's 5 together swung 3.94% a day against SPY after costs (standard deviation "
        "over the 31 days). The account closed at $104,257.95, 10.5% under its 2026-12-18 "
        "high of $116,524.30, after six losing days in a row. An edge that small cannot be "
        "told from luck through swings that large, and five stocks from one theme make the "
        "swings",
        "brain": "unchanged. Trial 15's live brain, its nightly learner and takeover rule, its "
        "nightly review and rules, its reader and Claude's second reading run as registered "
        "in trial15:preregistration (spec 557c95176a137379). Nothing is retrained, tuned or "
        "ranked differently for this trial",
        "trading": "every trading day the 9:00 am job ranks every stock the live brain scores "
        "by conviction, as trial 15 does, after the same rules from the nightly review. It "
        "walks down that ranking and takes a stock unless 4 already taken share its sector, "
        "until it has 20. At 9:45 am the stocks held and not picked are sold and the 20 "
        "bought at equal weight, (equity x 0.98) / 20 each, so 2% stays in cash. A stock "
        "picked again is kept and resized to its weight when $50 or more off. Fewer than 20 "
        "to take: the ones there are, same size each, the rest in cash. Funds and SPY are "
        "never picks",
        "groups": "a stock's sector is the one in stoa/reference (sectors.csv for the S&P "
        "500, sectors_wide.csv for the rest, 11 sectors); a stock in neither takes the "
        "sector of its SEC industry code (stoa/membership.py, sic_sector); a stock with no "
        "sector either way counts under Unknown, capped at 4 like any sector",
        "rails": "trial 15's, unchanged. Kept: the 25% kill switch and the price sanity check "
        "on every order. Off: the 0.55 line, the regime filter, the SPY core, the "
        "correlation limit, the 3% daily loss stop, the ATR exits and broker-side stops. The "
        "account's position limit is 20 and its order limit 40 a day (20 sales and 20 buys), "
        "so neither decides which picks are held. The sector limit is applied when the 20 "
        "are picked, not again at 9:45 am",
        "top5_record": "trial 15's top 5 by conviction is still listed, locked and graded "
        "every day in big-paper/trial15/ exactly as before, and the $100 account still "
        "mirrors it. The big paper account no longer buys it. The learner's shadow and its "
        "takeover rule still read the top 5",
        "grading": "each pick as in trial 15: its 9:45 am to 9:45 am return, one session "
        "later, minus SPY's over the same span, minus a round trip of slippage and the fee. "
        "A list's edge for a day is the mean of that net return over its graded picks. Its "
        "swing is the standard deviation of its daily edge (n - 1)",
        "line": "read once, on the first 20 sessions graded for both lists. The spread stays "
        "if its swing is smaller than the top 5's and its average daily edge divided by its "
        "swing is at least the top 5's. Otherwise big_paper.strategy goes back to trial15, "
        "as its own recorded decision. The summary reports both lists every day and the "
        "outcome on the day the 20th session is graded",
        "limits": "20 sessions cannot show whether the brain has an edge; this line only "
        "decides which of the two lists the paper account follows. No top 20 list was graded "
        "before these rules were written: 20 and 4 were set from the concentration above, "
        "not from any result",
        "account": "the big paper account only; paper money",
    }


def spec_hash() -> str:
    return hashlib.sha256(json.dumps(spec(), sort_keys=True).encode()).hexdigest()[:16]


def preregister(registry: Registry) -> bool:
    """The rules, in the registry before the first trial 21 order. Written once, never
    rewritten; true when this call wrote them. Not a trial result: it holds no returns."""
    if any(e.kind == "preregistration" and e.name == NAME for e in registry.load()):
        return False
    registry.append(
        kind="preregistration",
        name=NAME,
        config_hash=spec_hash(),
        data_hash="none",
        params=spec(),
        metrics={},
    )
    return True


def preregistered(registry: Registry) -> bool:
    return any(
        e.kind == "preregistration" and e.name == NAME and e.config_hash == spec_hash()
        for e in registry.load()
    )


# ---- the 9:00 am picks ------------------------------------------------------------------------


def group(symbol: str, sic: Mapping[str, str | None] | None = None) -> str:
    """The sector a stock counts under: the reference files first, then its SEC industry
    code, else Unknown."""
    name = membership.sector_of(symbol)
    if name != membership.UNKNOWN_SECTOR:
        return name
    return membership.sic_sector((sic or {}).get(symbol))


def pick(
    ranked: Sequence[str],
    group_of: Callable[[str], str],
    n: int = PICKS,
    cap: int = GROUP_CAP,
) -> list[str]:
    """Walk down ``ranked`` (best first) and take a stock unless ``cap`` already taken share
    its sector, until there are ``n``."""
    out: list[str] = []
    seen: set[str] = set()
    count: dict[str, int] = {}
    for sym in ranked:
        if len(out) >= n:
            break
        if sym in seen:
            continue
        g = group_of(sym)
        if count.get(g, 0) >= cap:
            continue
        seen.add(sym)
        count[g] = count.get(g, 0) + 1
        out.append(sym)
    return out


def shortlist(
    ranked: pd.DataFrame, sic: Mapping[str, str | None] | None = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """From the whole ranking (``trial15.choose`` with no limit, best first): the rows of
    trial 15's top 5 and of the 20, still best first, and each one's sector. The 9:00 am job
    reads the top 5 off the front and takes the 20 with ``pick``."""
    if ranked.empty:
        return ranked, {}
    names = [str(x) for x in ranked["symbol"]]
    group_of = {x: group(x, sic) for x in names}
    keep = {*names[: trial15.PICKS], *pick(names, group_of.__getitem__)}
    rows = ranked[ranked["symbol"].isin(keep)].reset_index(drop=True)
    return rows, {x: group_of[x] for x in names if x in keep}


def target_notional(equity: Decimal) -> Decimal:
    """Each pick's money: (equity x 0.98) / 20."""
    return trial15.target_notional(equity, PICKS)


def plan_orders(
    picks: Sequence[event_signals.Signal],
    held: Mapping[str, BrokerPosition],
    equity: Decimal,
    ref_prices: Mapping[str, Decimal],
    fractionable: Mapping[str, bool],
) -> list[PlannedOrder]:
    """Sell what is held and not picked; buy each new pick at (equity x 0.98) / 20; resize a
    pick already held to that weight. Sells come first."""
    return trial15.plan_orders(
        picks,
        held,
        equity,
        ref_prices,
        fractionable,
        n=PICKS,
        reason=REASON,
        dropped="held one session; not in the new 20",
    )


# ---- grading -----------------------------------------------------------------------------------


def day_edge(day: Mapping[str, Any]) -> float | None:
    """A graded day's edge: the mean net return of its graded picks against SPY."""
    nets = [float(g["net"]) for g in day.get("picks", []) if g.get("hit") is not None]
    return sum(nets) / len(nets) if nets else None


def _stats(xs: Sequence[float]) -> dict[str, Any]:
    mean = sum(xs) / len(xs) if xs else None
    swing = statistics.stdev(xs) if len(xs) > 1 else None
    ratio = mean / swing if mean is not None and swing is not None and swing > 0 else None
    return {
        "days": len(xs),
        "avg_edge": mean,
        "swing": swing,
        "ratio": ratio,
        "worst_day": min(xs) if xs else None,
        "days_beating_spy": sum(1 for x in xs if x > 0),
    }


def compare(
    spread_days: Sequence[Mapping[str, Any]],
    top5_days: Sequence[Mapping[str, Any]],
    sessions: int = SESSIONS,
) -> dict[str, Any]:
    """The two lists on the sessions graded for both, the first ``sessions`` of them only.
    ``keep`` is None until there are that many; then true when the spread's swing is smaller
    and its edge for the swing it takes is at least the top 5's."""
    a = {str(d["session"]): day_edge(d) for d in spread_days}
    b = {str(d["session"]): day_edge(d) for d in top5_days}
    both = [s for s in sorted(a) if a[s] is not None and b.get(s) is not None][:sessions]
    spread = _stats([float(a[s]) for s in both])  # type: ignore[arg-type]
    top5 = _stats([float(b[s]) for s in both])  # type: ignore[arg-type]
    keep: bool | None = None
    if len(both) >= sessions:
        ok = all(
            v is not None and math.isfinite(v)
            for v in (spread["swing"], top5["swing"], spread["ratio"], top5["ratio"])
        )
        keep = bool(ok and spread["swing"] < top5["swing"] and spread["ratio"] >= top5["ratio"])
    return {
        "sessions": len(both),
        "needed": sessions,
        "through": both[-1] if both else None,
        "spread": spread,
        "top5": top5,
        "keep": keep,
    }
