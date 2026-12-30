"""Trial 21: the same brain, spread out. The top 20 by conviction with at most 4 from one
sector, a twentieth of the account each, 2% in cash; trial 15's top 5 is still listed and
graded beside it, and the two lists are compared once after 20 graded sessions."""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from stoa import alerts, bigpaper, clock, mirror
from stoa.config import Secrets
from stoa.event_signals import Signal
from stoa.experiments import Registry
from stoa.models import Side
from stoa.newsbrain import trial15, trial21
from stoa.state import StateStore
from tests.conftest import make_settings
from tests.test_bigpaper import BIG, SESSION, SMALL, FakeBroker, at, bars_for
from tests.test_bigpaper import runtime as runtime15
from tests.test_mirror import DictFiles
from tests.test_trial15 import pos, sig

D = Decimal

# The morning's ranking, best first: 8 from technology, 6 banks, then the rest.
TECH = ["AAPL", "MSFT", "NVDA", "AMD", "MU", "ORCL", "AVGO", "CRM"]
BANKS = ["JPM", "BAC", "WFC", "C", "GS", "MS"]
REST = ["XOM", "CVX", "COP", "KO", "PG", "PEP", "JNJ", "PFE", "MRK", "LLY", "CAT", "GE", "HON"]
RANKED = TECH + BANKS + REST
# At most 4 from one sector: the 5th technology name and the 5th bank are passed over.
TWENTY = TECH[:4] + BANKS[:4] + REST[:12]
TOP5 = TECH[:5]
PRICES = {"SPY": D(400), **{s: D(100) for s in RANKED}}


def ranked_signals() -> list[Signal]:
    return [sig(s, 0.9 - i / 100) for i, s in enumerate(RANKED)]


def live(tmp_path: Path, fb: FakeBroker, sigs: list[Signal], hhmm: str = "09:00") -> Any:
    """The big account under trial 21, with its registry inside the test's folder."""
    rec = alerts.RecordingNotifier()
    base = make_settings(
        state__dir=str(tmp_path / "state"),
        big_paper__enabled="true",
        big_paper__state_dir=str(tmp_path / "big"),
        big_paper__strategy="trial21",
        big_paper__idle_money="cash",
        earnings__block_when_unknown="false",
        risk__block_entries_when_risk_off="false",
        risk__max_pair_correlation="1.0",
    )
    rt = bigpaper.BigRuntime(
        base=base,
        secrets=Secrets.from_env({**SMALL, **BIG}),
        notifier=rec,
        broker=fb,  # type: ignore[arg-type]
        now=lambda: at(SESSION, hhmm),
        signals=lambda d: sigs,
    )
    return rt, rec


# ---- the rules ----------------------------------------------------------------------------------


def test_the_rules_are_the_registered_ones() -> None:
    # Changing a rule is a new trial: the spec written to the registry is 712a18c91e04938c.
    assert trial21.spec_hash() == "712a18c91e04938c"
    assert trial15.spec_hash() == "557c95176a137379"  # trial 15's rules are not touched
    rules = trial21.spec()
    assert trial21.PICKS == 20 and trial21.GROUP_CAP == 4 and trial21.SESSIONS == 20
    assert "(equity x 0.98) / 20" in rules["trading"]
    assert "unchanged" in rules["brain"] and "557c95176a137379" in rules["brain"]
    assert "25% kill switch" in rules["rails"] and "price sanity" in rules["rails"]
    assert "read once" in rules["line"]


def test_the_rules_go_in_the_registry_once(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.jsonl")
    assert not trial21.preregistered(registry)
    assert trial21.preregister(registry) and not trial21.preregister(registry)
    (entry,) = registry.load()
    assert entry.kind == "preregistration" and entry.name == "trial21:preregistration"
    assert entry.config_hash == trial21.spec_hash() and trial21.preregistered(registry)


def test_only_cash_is_allowed_as_idle_money() -> None:
    with pytest.raises(ValueError, match="idle_money must be cash under trial21"):
        make_settings(big_paper__strategy="trial21", big_paper__idle_money="spy")


# ---- the 20 -------------------------------------------------------------------------------------


def test_a_stocks_sector_comes_from_the_files_then_its_industry_code() -> None:
    assert trial21.group("NVDA") == "Information Technology"
    assert trial21.group("JPM") == "Financials"
    assert trial21.group("ZZZZ") == "Unknown"
    assert trial21.group("ZZZZ", {"ZZZZ": "3674"}) == "Information Technology"
    assert trial21.group("ZZZZ", {"ZZZZ": None}) == "Unknown"


def test_the_20_are_taken_down_the_ranking_with_at_most_4_from_one_sector() -> None:
    got = trial21.pick(RANKED, trial21.group)
    assert got == TWENTY and len(got) == 20
    by: dict[str, int] = {}
    for s in got:
        by[trial21.group(s)] = by.get(trial21.group(s), 0) + 1
    assert max(by.values()) == 4 and by["Information Technology"] == 4 and by["Financials"] == 4
    # MU ranks 5th overall and is passed over; so are the 5th and 6th banks.
    assert "MU" not in got and "GS" not in got and "MS" not in got
    # Fewer than 20 to take: the ones there are. A stock listed twice counts once.
    assert trial21.pick(["AAPL", "AAPL", "JPM"], trial21.group) == ["AAPL", "JPM"]
    # Stocks with no sector share the Unknown group and its limit of 4.
    assert trial21.pick([f"ZZ{i}" for i in range(9)], trial21.group) == [
        "ZZ0",
        "ZZ1",
        "ZZ2",
        "ZZ3",
    ]


def test_the_shortlist_holds_the_top_5_and_the_20_best_first() -> None:
    sic = dict.fromkeys(RANKED, "3571")
    rows = pd.DataFrame(
        {
            "symbol": [*RANKED, "SPY"],
            "conviction": [0.9 - i / 100 for i in range(len(RANKED))] + [0.99],
            "adv": 5e9,
        }
    )
    ranked = trial15.choose(rows, {**sic, "SPY": None}, len(rows))
    assert list(ranked["symbol"]) == RANKED  # SPY is never a pick
    short, groups = trial21.shortlist(ranked, sic)
    names = list(short["symbol"])
    assert names[:5] == TOP5  # trial 15's list reads off the front, as before
    assert set(names) == {*TOP5, *TWENTY} and len(names) == 21
    assert trial21.pick(names, groups.__getitem__) == TWENTY  # the same 20 from the shortlist
    assert groups["MU"] == "Information Technology" and set(groups) == set(names)
    empty, none = trial21.shortlist(rows.iloc[0:0])
    assert empty.empty and none == {}


def test_the_plan_buys_20_at_a_twentieth_and_trims_what_trial_15_held() -> None:
    # Yesterday's trial 15 book: 5 stocks at about 20% each. MU is not in the new 20.
    held = {s: pos(s, "196", "100") for s in TOP5}
    picks = [sig(s) for s in TWENTY]
    ref = dict.fromkeys(RANKED, D(100))
    orders = trial21.plan_orders(picks, held, D(100000), ref, dict.fromkeys(ref, True))
    target = D("4900.00")  # (100,000 x 0.98) / 20
    assert trial21.target_notional(D(100000)) == target
    by = {(o.symbol, o.side): o for o in orders}
    assert by[("MU", Side.SELL)].qty == D(196) and by[("MU", Side.SELL)].reason == "hold_period"
    assert by[("MU", Side.SELL)].thesis == "held one session; not in the new 20"
    for s in TECH[:4]:  # picked again: trimmed from $19,600 to $4,900, not sold and bought back
        assert by[(s, Side.SELL)].reason == "resize" and by[(s, Side.SELL)].qty == D(147)
        assert (s, Side.BUY) not in by
    new = [o for o in orders if o.side is Side.BUY]
    assert len(new) == 16 and all(o.notional == target for o in new)
    assert all(o.reason == "trial21_pick" for o in new)
    assert orders[0].side is Side.SELL  # sells first


# ---- the big paper account under trial 21 -------------------------------------------------------


def test_trial_21_holds_20_at_equal_weight_and_still_records_the_top_5(tmp_path: Path) -> None:
    fb = FakeBroker(D(2000), dict(PRICES), held=dict.fromkeys(TOP5, D(196)), last_equity=D(100000))
    rt, rec = live(tmp_path, fb, ranked_signals())
    assert rt.spread and rt.top5 and not rt.core
    assert rt.label == "Trial 21, 20 picks a day across sectors, idle money in cash"
    assert rt.settings.risk.max_positions == 20 and rt.settings.risk.max_orders_per_day == 40
    assert rt.settings.risk.kill_switch_drawdown_pct == rt.base.risk.kill_switch_drawdown_pct
    assert bigpaper.picks(rt).status == "picked"
    plan = StateStore(tmp_path / "big").load().pending_plan
    assert plan is not None and plan.strategy == "trial21"
    buys = {o.symbol: o for o in plan.orders if o.side is Side.BUY}
    assert set(buys) == set(TWENTY) - set(TOP5) and "SPY" not in buys
    assert all(o.notional == D("4900.00") for o in buys.values())
    msg = rec.alerts[-1].message
    assert msg.startswith("Trial 21, 20 picks a day across sectors, idle money in cash.")
    assert "20 picks, at most 4 from one sector: " in msg
    assert "Information Technology 4" in msg and "Financials 4" in msg
    assert f"Trial 21's rules are in the registry (spec {trial21.spec_hash()})." in msg
    assert trial21.preregistered(Registry(rt.base.registry_path))
    assert str(tmp_path) in str(rt.base.registry_path)
    # The 20, each with its sector; the top 5 saved where trial 15 and the $100 mirror read.
    saved = bigpaper.picks21(rt, SESSION)
    assert [p["symbol"] for p in saved] == TWENTY and saved[0]["sector"] == "Information Technology"
    top = bigpaper.picks15(rt, SESSION)
    assert [p["symbol"] for p in top] == TOP5
    assert all(p["ref_price"] == "100" for p in top)  # MU's 9:00 am price too
    assert "sector" not in top[0]
    rt.now = lambda: at(SESSION, "09:46")
    assert bigpaper.execute(rt).status == "executed"
    held = fb.positions()
    assert set(held) == set(TWENTY)
    for p in held.values():
        assert p.market_value == pytest.approx(D(4900), abs=D("0.01"))
    assert fb.cash == pytest.approx(D(2000), abs=D("0.25"))  # the 2% reserve
    assert not any(o.symbol == "SPY" and o.side is Side.BUY for o in fb.orders.values())
    # The rules are written once: the next morning says nothing about the registry.
    rt2, rec2 = live(tmp_path, fb, ranked_signals())
    rt2.now = lambda: at(clock.next_session(SESSION), "09:00")
    assert bigpaper.picks(rt2).status == "picked"
    assert "registry" not in rec2.alerts[-1].message
    assert len(Registry(rt.base.registry_path).load()) == 1


def test_a_full_change_of_all_20_fits_the_order_limit(tmp_path: Path) -> None:
    # 20 held, none picked again: 20 sales and 20 buys the same morning, nothing refused.
    old = [f"OLD{i:02d}" for i in range(20)]
    prices = {**PRICES, **dict.fromkeys(old, D(100))}
    fb = FakeBroker(D(2000), prices, held=dict.fromkeys(old, D(49)), last_equity=D(100000))
    rt, rec = live(tmp_path, fb, ranked_signals())
    bigpaper.picks(rt)
    plan = StateStore(tmp_path / "big").load().pending_plan
    assert plan is not None and len(plan.orders) == 40
    rt.now = lambda: at(SESSION, "09:46")
    assert bigpaper.execute(rt).status == "executed"
    assert set(fb.positions()) == set(TWENTY)
    text = rec.alerts[-1].message.lower()
    assert "max_positions" not in text and "max_orders" not in text and "max orders" not in text


def test_trial_15_alone_is_unchanged(tmp_path: Path) -> None:
    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    rt, _ = runtime15(
        tmp_path,
        fb,
        "trial15",
        now=lambda: at(SESSION, "09:00"),
        signals=lambda d: ranked_signals(),
    )
    assert rt.top5 and not rt.spread and rt.settings.risk == rt.base.risk
    bigpaper.picks(rt)
    plan = StateStore(tmp_path / "big").load().pending_plan
    assert plan is not None and plan.strategy == "trial15"
    buys = [o for o in plan.orders if o.side is Side.BUY]
    assert [o.symbol for o in buys] == TOP5 and all(o.notional == D("19600.00") for o in buys)
    assert all(o.reason == "trial15_pick" for o in buys)
    assert bigpaper.picks21(rt, SESSION) == [] and not (tmp_path / "big" / "trial21").exists()


def test_the_kill_switch_and_the_price_check_still_hold(tmp_path: Path) -> None:
    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    rt, rec = live(tmp_path, fb, ranked_signals())
    bigpaper.picks(rt)
    fb.prices["AAPL"] = D(115)  # 15% above the 9:00 am price by 9:45 am
    rt.now = lambda: at(SESSION, "09:46")
    bigpaper.execute(rt)
    assert set(fb.positions()) == set(TWENTY) - {"AAPL"}
    assert "price sanity" in rec.alerts[-1].message.lower().replace("_", " ")


# ---- grading and the line -----------------------------------------------------------------------


def test_the_summary_grades_both_lists_and_sets_them_side_by_side(tmp_path: Path) -> None:
    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    nxt = clock.next_session(SESSION)
    entry = {"SPY": 400.0, **dict.fromkeys(RANKED, 100.0)}
    # SPY +1%. The technology names +4%, everything else level with SPY.
    exit_ = {"SPY": 404.0, **{s: 104.0 if s in TECH else 101.0 for s in RANKED}}
    rt, _ = live(tmp_path, fb, ranked_signals())
    rt.prices_945 = lambda day, syms: entry if day == SESSION else exit_
    rt.bars = lambda syms, through: {}
    rt.chosen = [{"symbol": s, "adv": 5e9} for s in RANKED]
    bigpaper.picks(rt)
    top5_lines = bigpaper.summary15_lines(rt, nxt)  # the summary grades the top 5 first
    text = "\n".join(bigpaper.summary21_lines(rt, nxt))
    assert f"The 20 picks of {SESSION}, 9:45 am to 9:45 am after costs: together" in text
    assert "4 of 20 beat it." in text  # the four technology names; level with SPY loses to costs
    assert "Trial 21 against the top 5 over the same 1 graded day:" in text
    assert "The line is read once, after 20 days." in text
    assert "Day hit rate 5 of 5 (100%)" in "\n".join(top5_lines)
    (day,) = bigpaper.graded21(rt)
    assert len(day["picks"]) == 20 and day["session"] == SESSION.isoformat()
    spread_edge = trial21.day_edge(day)
    top5_edge = trial21.day_edge(bigpaper.graded15(rt)[0])
    assert spread_edge is not None and top5_edge is not None and top5_edge > spread_edge > 0
    # Graded once: the next evening's lines do not count the same picks again.
    bigpaper.summary21_lines(rt, nxt)
    assert len(bigpaper.graded21(rt)) == 1


def test_a_whole_day_and_the_next_evenings_grades_in_the_summary_alert(tmp_path: Path) -> None:
    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    nxt = clock.next_session(SESSION)
    entry = {"SPY": 400.0, **dict.fromkeys(RANKED, 100.0)}
    exit_ = {"SPY": 404.0, **{s: 104.0 if s in TECH else 101.0 for s in RANKED}}
    rt, rec = live(tmp_path, fb, ranked_signals())
    rt.prices_945 = lambda day, syms: entry if day == SESSION else exit_
    rt.bars = bars_for
    bigpaper.picks(rt)
    rt.now = lambda: at(SESSION, "09:46")
    bigpaper.execute(rt)
    rt.now = lambda: at(SESSION, "17:16")
    assert bigpaper.summary(rt).status == "summarized"
    first = rec.alerts[-1].message
    assert "Today's 20 picks" in first
    assert "Trial 21 against the top 5: no day graded for both yet; read after 20." in first
    head = "The top 5 list, still graded every day (this account no longer buys it"
    assert head in first and first.index("Today's 20 picks") < first.index(head)
    assert first.index(head) < first.index("Running hit rate: none graded yet")
    rt.now = lambda: at(nxt, "17:16")
    assert bigpaper.summary(rt).status == "summarized"
    second = rec.alerts[-1].message
    assert f"The 20 picks of {SESSION}, 9:45 am to 9:45 am after costs: together" in second
    assert "Trial 21 against the top 5 over the same 1 graded day:" in second
    assert (
        second.index("The 20 picks of") < second.index(head) < second.index("Day hit rate 5 of 5")
    )
    assert len(bigpaper.graded21(rt)) == 1 and len(bigpaper.graded15(rt)) == 1


def days(edges: list[float], start: int = 0) -> list[dict[str, Any]]:
    """One graded pick a day with that net return, on consecutive days."""
    first = pd.Timestamp("2027-01-04").date()
    return [
        {
            "session": (first + timedelta(days=start + i)).isoformat(),
            "picks": [{"symbol": "X", "net": e, "hit": e > 0}],
        }
        for i, e in enumerate(edges)
    ]


def test_the_line_is_read_once_on_the_first_20_days_both_lists_have() -> None:
    calm = [0.004, -0.002] * 10  # average +0.1% a day, small swing
    wild = [0.03, -0.028] * 10  # the same average, a swing about ten times larger
    early = trial21.compare(days(calm[:19]), days(wild[:19]))
    assert early["sessions"] == 19 and early["keep"] is None
    c = trial21.compare(days(calm), days(wild))
    assert c["sessions"] == 20 and c["keep"] is True
    assert c["spread"]["swing"] < c["top5"]["swing"]
    assert c["spread"]["ratio"] > c["top5"]["ratio"]
    assert c["spread"]["avg_edge"] == pytest.approx(0.001)
    # A smaller swing is not enough: less return for the swing it takes fails the line.
    flat = [0.0001, -0.0001] * 10
    strong = [0.03, 0.01] * 10
    assert trial21.compare(days(flat), days(strong))["keep"] is False
    # A larger swing fails whatever it earns.
    assert trial21.compare(days(wild), days(calm))["keep"] is False
    # Only days graded for both count, and nothing after the 20th moves the outcome.
    later = trial21.compare(days(calm + [-0.5] * 5), days(wild + [0.5] * 5))
    assert later["sessions"] == 20 and later["keep"] is True
    assert later["through"] == c["through"]
    offset = trial21.compare(days(calm), days(wild, start=15))
    assert offset["sessions"] == 5 and offset["keep"] is None
    none = trial21.compare([], days(wild))
    assert none["sessions"] == 0 and none["keep"] is None and none["spread"]["avg_edge"] is None


def test_the_summary_says_when_the_line_is_read(tmp_path: Path) -> None:
    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    rt, _ = live(tmp_path, fb, ranked_signals())
    for folder, edges in (("trial21", [0.004, -0.002] * 10), ("trial15", [0.03, -0.028] * 10)):
        path = tmp_path / "big" / folder / "days.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(d) + "\n" for d in days(edges)), encoding="utf-8")
    line = bigpaper.compare21_line(rt)
    assert "over the same 20 graded days" in line and "the spread stays." in line
    assert "the 20 average +0.10% a day against SPY, the top 5 +0.10%." in line
    assert "Daily swing: 0.31% for the 20, 2.98% for the top 5." in line


def test_the_dashboard_shows_the_20_by_sector_and_both_lists(tmp_path: Path) -> None:
    from stoa import dashboard
    from tests.test_bigpaper import ROOT, dash_settings

    fb = FakeBroker(D(100000), dict(PRICES), last_equity=D(100000))
    rt, _ = live(tmp_path, fb, ranked_signals())
    bigpaper.picks(rt)
    for folder, edges in (("trial21", [0.004, -0.002]), ("trial15", [0.03, -0.028])):
        path = tmp_path / "big" / folder / "days.jsonl"
        path.write_text("".join(json.dumps(d) + "\n" for d in days(edges)), encoding="utf-8")
    page = dashboard.build(dash_settings(tmp_path), tmp_path / "site", ROOT).read_text(
        encoding="utf-8"
    )
    assert "Big paper account (trial 21)" in page
    assert "Information Technology: AAPL, MSFT, NVDA, AMD; Financials: JPM, BAC, WFC, C" in page
    assert "Over the same 2 graded days the 20 average +0.1% a day against SPY" in page
    assert "The line is read once, after 20 days." in page
    assert "The top 5 list, still graded every day:" in page


# ---- the $100 mirror still gets every 9:00 am price ---------------------------------------------


def test_the_mirror_reads_a_top_5_price_the_plan_no_longer_lists() -> None:
    session = SESSION
    decided = clock.previous_session(session).isoformat()
    settings = make_settings(usd100__strategy="mirror_trial15")
    picks = {
        "session": session.isoformat(),
        "picks": [
            {"rank": i + 1, "symbol": s, "conviction": 0.9, "detail": "", "ref_price": "100"}
            for i, s in enumerate(TOP5)
        ],
    }
    # Trial 21's plan lists its own 20: MU, the 5th of the top 5, is not in it.
    plan = {
        "execute_session": session.isoformat(),
        "created_at": "2021-01-01T14:00:00+00:00",
        "orders": [{"symbol": s, "ref_price": "101"} for s in TWENTY],
    }
    files = DictFiles(
        {
            f"big-paper/trial15/picks/{session.isoformat()}.json": json.dumps(picks),
            f"big-paper/plans/{decided}-abc.json": json.dumps(plan),
        }
    )
    got = mirror.load_picks(settings, session, files)
    assert isinstance(got, mirror.Picks) and got.symbols == TOP5
    by = {p.symbol: p.ref_price for p in got.picks}
    assert by["AAPL"] == D(101)  # the plan's price where the plan has one
    assert by["MU"] == D(100)  # else the price kept beside the pick
