# Decisions

Choices made while building Stoa, and why. Newest last.

## Modules beyond the architecture list

Every module in ARCHITECTURE.md exists. A few more were added to keep boundaries clean:

- `models.py`: shared value types (orders, fills, trades) and Decimal helpers.
- `strategy.py`: the agent pipeline (exits, scout, quant, risk) and the strategy factory.
- `trader.py`: the one execution path shared by backtests, signal, paper and live.
- `net.py`: the HTTP retry rule shared by the trading and market data clients.
- `data/base.py`, `data/alpaca.py`, `data/yahoo.py`, `data/csv.py`, `data/cache.py`, `data/synthetic.py`, `data/factory.py`: the providers behind one interface.
- `scripts/state-branch.sh`, `scripts/check_text.py`, `scripts/demo.py`: workflow and CI helpers and the offline demo.

## Money is Decimal, indicators are float

Cash, quantities, fill prices and fees are `Decimal` end to end, so the accounting tests can assert exact equality. Indicators stay float in pandas. A float crosses into money in one place, `models.dec`, which uses the float's shortest repr (and unwraps numpy floats first).

## Fixed windows for every indicator

ATR and RSI use simple rolling averages instead of Wilder's exponential smoothing. An exponential average depends on how far back the history starts, so a live run that fetches 450 days would get slightly different numbers than a 10 year backtest. Fixed windows make the two identical, and a test checks that.

## One execution path

`trader.execute_plan` runs in backtests, signal mode, paper and live. It sells first, then resizes buys to the cash actually available, rechecks every rule, and looks up each client order id before submitting. Because the backtest depends on it, the trader and the execution-time risk checks were committed with v0.1 rather than v0.3. The risk tests themselves came in v0.3.

## Sells always close the whole position

Every exit sells everything held in that symbol, at the quantity the broker reports at execution. A split overnight changes the share count; selling the planned count would leave a stub.

## Baselines skip the risk engine

SPY buy-and-hold and the 50/200 rule are executed without the 20% cap, the cash buffer or the kill switch. Otherwise they would not measure what their names say. They use the same fills, slippage, fees and calendar.

## The first decision is the close before the window

So every strategy holds cash at the window's first open and gets its first fill there. Equity curves start at the starting equity on the day before the window.

## Backtests never reset the kill switch

Once tripped in a backtest, the agents stay flat for the rest of the window. That is the pessimistic reading of "manual reset only".

## Kill switch checked at the close and at the open

The architecture says the switch trips at a 25% drawdown. Stoa checks after each close (and plans the flatten) and again at the open before any order (so an overnight gap trips it the same morning). The high-water mark only moves on closes.

## Equity at DECIDE is marked at the official close

Alpaca marks positions at the latest trade, which after 4 pm can be an after-hours print. DECIDE re-marks watchlist positions at the session's closing bar so sizing, the daily loss limit and the kill switch use the same prices as the backtest.

## Daily loss baseline

The daily loss limit compares today's close to Stoa's own record of the previous close. If Stoa has no record for that session, it falls back to Alpaca's `last_equity`.

## Signal mode keeps a shadow portfolio

Signal mode never touches a broker, but it still needs equity, positions and stops to make sensible plans. It keeps a simulated portfolio in state and settles the previous plan at today's open, using today's completed bar, through the same execution code. It starts from `money.deposit`.

## Empty plans are kept

A plan with no orders still goes to EXECUTE, so the kill switch is checked at every open.

## Orders still working after 90 seconds

EXECUTE waits up to `alpaca.fill_timeout_seconds` for each order to finish. Anything still open is recorded in state, alerted, and settled at the next DECIDE (entry metadata for buys, realized P&L for sells).

## Data freshness

DECIDE fetches about 450 calendar days of bars for every run and requires every watchlist symbol's latest bar to be the session that just closed. Anything else is a data failure: urgent alert, non-zero exit, nothing traded.

The bar request ends 16 minutes before now, because the free plan does not serve the latest 15 minutes of SIP data. If SIP is refused, the request is retried on IEX. DECIDE runs 30 minutes or more after the close, so the daily bar is complete either way. IEX volume is a slice of consolidated volume, so the liquidity gate is conservative on IEX.

## Live prices at execution

Price sanity uses the latest trade from `/v2/stocks/trades/latest` on the IEX feed, which the free plan allows in real time. The feed is set by `data.quote_feed`.

## Market clock cross-check

EXECUTE trusts the NYSE calendar for its window, and also asks Alpaca's `/v2/clock` whether the market is open before sending anything.

## Withdrawals and the high-water mark

`stoa money confirm-withdrawal` rebases the high-water mark to current equity. Separately, DECIDE reads cash transfers (activity types TRANS, CSD, CSW) after the inception date and moves the high-water mark by each one, so a withdrawal never looks like a loss. When a confirmed withdrawal later shows up in that feed, it is matched and not subtracted twice. A TRANS entry that mirrors a CSD or CSW entry on the same date and amount is counted once.

## The money plan needs a matching account size

Alpaca paper accounts start at $100,000 unless reset. If the account's first equity is not within half to one and a half times `money.deposit`, the plan stays off and the first summary says why. Reset the paper balance to $100 in the Alpaca dashboard, or change `money.deposit`.

## Withdraw alert title

The architecture asks for "Withdraw $100 now". The title prints whole dollars that way and falls back to cents only when the deposit has cents.

## Realized P&L and the tax reserve

Realized gains are tracked per calendar year from fills (sell price minus the broker's average entry price, minus fees). The reserve is the configured rate on net realized gains, rounded up to the cent, and zero when the year is net negative. Every gain is labeled short-term because no position is held for a year. It is an estimate, not tax advice.

## LLM cost accounting

Token counts come from `response.usage` and are priced from `llm.prices` in config. Spend is recorded per calendar month in state, so the monthly cap survives between workflow runs. In backtests, a replay cache hit costs nothing. The scoreboard's `api_cost` check uses list price per month of simulated time, because that is what live operation would cost. One real-money budget is shared across a whole `stoa score --llm` run.

## Anonymized prompts

With `llm.anonymize: true`, prompts show only scale-free features (returns, distances, volatility, RSI, relative strength) and no prices, dates or tickers. Aliases are reshuffled every session, so "Asset C" is not the same stock two days in a row. The model's answer is mapped back and any unknown id, duplicate or out-of-range conviction is dropped.

## Schema limits

The Pydantic schema sent to Claude has no numeric or length constraints, per the structured output limits. Ranges are checked after parsing, and theses are trimmed to 280 characters.

## Rule scout conviction

The rule scout gives conviction 5 to its top idea, then 4, 3, 2, 1. Conviction does not change position size; every entry is sized to the 20% cap.

## State on a branch

The workflow keeps `state/` on a branch named `stoa-state`, checked out as a git worktree. If the branch does not exist yet, the first run creates it as an orphan branch. Pushes retry with a rebase. The LLM replay cache is stored there too, so live runs never pay twice for the same prompt.

## Workflow permissions

`daily.yml` needs `contents: write` to push the state branch. CI needs only `contents: read`.

## Running before setup

If `STOA_NTFY_TOPIC` or the Alpaca paper keys are missing, the daily workflow logs which ones and exits 0, so the repository stays green until it is configured.

## Commit message check

CI fails on co-author or sign-off trailers and on em dashes in commit messages, over the commits in a push or pull request.

## Repository visibility

The task description calls the repository private, but GitHub reports it as public. GitHub disables scheduled workflows in a public repository after 60 days without activity. It is not documented whether bot commits to the state branch count, so the runbook says not to rely on them.

# v0.2

## v1 review: defects found and fixed

A skeptical pass over every v1 module before adding anything. Each item below was a real defect and has a regression test in `tests/test_v1_fixes.py`.

1. **Splits and dividends broke stored prices.** Live bars use `adjustment=all`, so every split or dividend rewrites all earlier prices. Stoa stored entry price and entry ATR from an earlier run and compared them with re-adjusted closes. A 4 for 1 split looked like a 75% crash: the stop fired, and in signal mode the shadow book's share count no longer matched and the kill switch could trip. The inception SPY close drifted the same way on every SPY dividend. Fix: `stoa/adjust.py`. Every stored price carries an anchor (a session and the adjusted close seen then). Each DECIDE compares the anchor bar today with the stored close and rescales entry price, ATR and the signal-mode share count and average cost by the same factor, then moves the anchor to today.
2. **Entry ATR on the wrong scale after an overnight split.** The plan's ATR came from the DECIDE bars, the entry price from the next morning's fill. A split effective at that open put the stop on the old scale. Fix: the ATR is carried as a fraction of the decision close and applied to the fill price (`trader.scaled_atr`), for immediate fills and for orders settled later.
3. **A withdrawal after the close could trip the kill switch at the open.** Cash transfers were only read at DECIDE. A withdrawal made in the evening lowered equity at the next open, and EXECUTE compared it with the old high-water mark. Fix: EXECUTE reads transfers too, before the kill switch check (`jobs.sync_flows`).
4. **Withdrawals looked like a down day.** The daily loss limit compared equity with the last close, without the money that moved since. A $50 withdrawal on a $100 account read as a 50% loss and blocked buying. Fix: flows applied since the last close are added to the baseline (`state.flows_since_close`).
5. **One delisted or halted symbol stopped all trading.** DECIDE required every watchlist symbol to have today's bar, and the Alpaca provider raised if any symbol came back empty. A single halt or delisting meant no trades and no stop checks for anyone. Fix: the benchmark and every held symbol must be fresh (a stale held symbol still fails loudly, because its stop cannot be checked). Other stale symbols are skipped for the day and named in the summary, as long as at least `data.min_fresh_fraction` (90%) are fresh. The provider now reports missing symbols instead of raising; `stoa data fetch` still refuses an incomplete watchlist.
6. **The simulated broker failed the whole execution when one symbol had no price.** Alpaca leaves a missing symbol out of its latest trades answer; the simulator raised. Backtests could crash on a symbol that stopped trading. Fix: the simulator matches Alpaca, and the risk check skips that one buy for having no live price.
7. **Secrets could reach logs and alerts.** Exception text went straight into the urgent failure alert, and an HTTP error can carry a URL. v0.2 adds secret-bearing URLs (the healthcheck ping URL, a quote API token in a query string). Fix: `stoa/redact.py`. Every secret read from the environment is registered; a logging filter masks them in every record, `httpcore` debug logging is capped at WARNING, and every alert title and message is scrubbed before it is sent or printed.
8. **Signal mode's daily loss baseline ignored the session check.** It used the last recorded close even when that close was not the previous session. Fix: it goes through the same `prev_close_equity` rule as paper and live.

## v1 review: checked and correct

- **Lookahead.** Features at t use bars up to t only; decisions at the close of t fill at the open of t+1; exits use the close of t. The perturbation test still holds and is extended to the model features in v0.2.
- **Session alignment.** Cron slots, DST and early closes behave as documented. The second slot of each pair exits as already done.
- **Idempotent EXECUTE.** A crash after submitting and before saving state re-runs safely: every order is looked up by its deterministic client order id and adopted, never resubmitted.
- **Workflow.** DECIDE and EXECUTE share one concurrency group, state is saved even on failure, and a failure outside Stoa still sends its own urgent alert.
- **The demo's $20 of cash.** On a $100 account the plan bought four names at $20 each. The scout's fifth idea (PG) was killed by the overbought gate (RSI 92.5 over 85). Had it passed, it would have been sized to $18, not $20: the 2% cash buffer ($2) comes out of the last slot. So the most a full book can hold is 98% invested with five positions, which is the intended reading of 5 positions, 20% each, 2% cash. A position can drift above 20% by rising after entry; Stoa never buys above the cap and does not trim winners.

## Data sources chosen

| Need | Source | License and limits | Why |
| --- | --- | --- | --- |
| Index membership history | `S&P 500 Historical Components & Changes (Updated).csv` from github.com/fja05680/sp500, vendored at commit a2430f2, changes through 2026-08-18 | MIT. A community dataset, reconciled by hand against Wikipedia and news; may be off by a day on some changes. 503 to 505 members on every date checked since 2016. | The only free, reproducible, point-in-time list found. `scripts/build_reference.py` rebuilds Stoa's interval file from it. |
| Sectors | `sp500.csv` in the same repository (GICS sector from Wikipedia) | MIT. Today's sectors applied to the past; names that left before the snapshot are `Unknown`. | Free. The sector cap treats `Unknown` as its own bucket. |
| Bars | Alpaca market data (as in v1), into a second cache namespace `universe/` | Free plan, SIP history from 2016 except the last 15 minutes. Alpaca does not document whether delisted symbols keep their bars and has no historical asset list. | Already the data source. Coverage is measured, not assumed: `stoa universe build` writes `coverage.json` by year and for names that left. |
| Fundamentals and earnings history | SEC EDGAR `data.sec.gov` (`submissions`, `api/xbrl/companyfacts`, `files/company_tickers.json`) | US government, public domain. Needs a User-Agent with a contact email; 10 requests a second (Stoa uses 8) and caches everything to disk. The ticker map only covers current filers, so some delisted names have no CIK. | Acceptance times give true point-in-time stamps. 8-K item 2.02 is the earnings release. |
| News | Alpaca News API, `/v1beta1/news` (Benzinga) | Free with the market data keys, from 2015, 50 items a page. | Already authorized; timestamps on every item. |
| Earnings call transcripts | none | No free, legitimate, bulk source was found. | Documented gap; the analyst reads news and 8-K text instead. |
| Upcoming earnings dates | Finnhub `/calendar/earnings` with a free key, else Yahoo through `yfinance` (optional install) | Finnhub free tier: 60 calls a minute. Yahoo has no key and rate-limits cloud IP ranges at times. | Finnhub works from GitHub Actions with a key. Without either, the conservative unknown-date rule applies. |
| Second price | Finnhub `/quote` (key in the `X-Finnhub-Token` header, never the URL), else Yahoo | Same limits as above. A quote older than 30 minutes counts as unavailable. | Independent of Alpaca. Stooq was considered and dropped: since March 2026 its CSV download needs a key. |
| FOMC dates | federalreserve.gov: the 2016 to 2020 tentative schedules from the press releases of 2015-05-11, 2016-06-28, 2017-05-11, 2018-05-25 and 2019-05-17; 2021 to 2027 from the FOMC calendar page; the two March 2020 emergency actions | Public domain. 2027 is tentative until confirmed. | Vendored with a source URL on every row. |
| CPI dates | bls.gov: the CPI release archive (2016 to 2025, from archive file names) and the 2026 and 2027 release schedules | Public domain. October 2025 CPI was never published (funding lapse); September 2025 moved to 10-24. | Vendored with a source URL on every row. |

## The model, not the scout, makes the prediction

The training plan says Claude remembers 2019 to mid 2026, so it cannot honestly predict that period. In v0.2 the prediction is a calibrated logistic regression or gradient boosted tree trained by walk-forward. Claude is demoted to an optional analyst that reads text into scores with no prices in view. The v1 scout pipeline stays as the `agents` baseline and as DECIDE's fallback while no model is promoted.

## Label and execution price

The label measures from the next open, Stoa's actual execution price, to the close H sessions later, against SPY over exactly the same span. A stock that stops trading inside the horizon is valued at its last close; otherwise every company's final weeks before a failure would be dropped from training.

## Features are ranked, not raw

Every feature is a cross-sectional z-score per day, clipped at 3, with missing values set to the day's mean. The model learns which names look better today, so it does not depend on price levels or the market's overall direction (the regime filter handles that).

## Calibration inside each training fold

Each training set is split by time: the earlier 75% fits the classifier, then an embargo of H sessions, then the last 25% fits the isotonic (or Platt) calibrator. The test slice never touches either. Probabilities are clipped to [0.01, 0.99].

## Choosing the model

By pooled out-of-sample log loss, then Brier. For backtests in the scoreboard, only folds that end before the validation window count, so the validation window never influences which model is graded on it.

## What counts as a trial

A trial is a distinct configuration: the effective settings hash plus the run's parameters. Rerunning the same configuration on more data (the monthly retrain, or the same `stoa score` twice) does not add a trial. Changing a setting that changes decisions does. The variance of trial Sharpe ratios comes from trials measured the same way; with fewer than two of those, all trials are used, so the penalty never silently drops to zero.

## The ranking's Sharpe uses non-overlapping returns

The registry's Sharpe for a walk-forward run is computed on the top-ranked basket's return minus the average scored name's, every H-th day only. Averaging overlapping 10 day returns every day would shrink volatility by about the square root of 10 and inflate the Sharpe by the same factor. Subtracting the average scored name removes the market: if every stock beat SPY that period, a random basket would too, and that is not skill. Stored Sharpe ratios are per session so trials with different horizons are comparable; the deflated Sharpe rescales the variance to the series' period.

## The deflated Sharpe on the scoreboard

The scoreboard logs the graded validation run as a trial, then deflates it by every distinct configuration in the registry. A strategy can beat SPY on every risk measure and still fail on the trial penalty; the synthetic sample in SCOREBOARD.md shows that happening with three trials.

## Sizing defaults

Quarter Kelly on the calibrated probability (with the payoff ratio from the training fold), divided by 20 day realized volatility floored at 10%, scaled so the book targets 15% annual volatility, then every hard cap. Quarter Kelly because full Kelly on an estimated edge is famously too aggressive; the floor because a quiet stock would otherwise ask for an enormous weight. `sizing.method: equal` restores v1's every-entry-at-the-cap rule.

## Sector and correlation caps

Sector room is counted after this plan's sells and including this plan's buys. With no sector map at all (unit tests, the v1 baselines), the cap is skipped; with a map, an unknown sector is its own bucket. The correlation check uses 60 sessions of daily returns and also compares buys planned together. When return history is supplied but a symbol has none, that symbol is refused, because the check cannot be done.

## Earnings timing

Stoa trades a few minutes after the open. The last safe session before a release is the last session whose execution time is before the release: a release before the open of day D makes D - 1 the last safe session; during the day or after the close, D itself. Exits sell at the open of the session before the last safe one would be passed, so no position is held through a release. A position whose date only became known late is sold at the next open and the alert says so.

Historical release dates come from SEC acceptance times, but EDGAR does not record when the *date* was announced. Stoa assumes 10 sessions ahead (`earnings.confirm_lead_sessions`). Real announcements are usually 2 to 4 weeks ahead, so this is on the cautious side for the no-entry rule. Symbols without SEC history use a volume-spike proxy, marked `proxy`.

The unknown-date rule also exits a held position once its last report is over 80 days old with no confirmed next date, rather than risk holding through an unannounced report.

## Event days

"Go light" applies on the decision day before an FOMC statement or CPI release and on the event day itself, because a buy decided the evening before executes on the event day. Only new positions are sized down. A weekend event (the Sunday 15 March 2020 cut) maps to the next session.

## Hand approval

The phone posts `approve <plan id> <symbol> <nonce>` to a second, secret ntfy topic. EXECUTE polls it with `poll=1&since=` the plan's creation time, keeps the newest message per symbol with the right plan id and nonce published between plan creation and the end of the execute window, and sends only approved orders. No token or key is ever in a notification. Polling is bounded both by the clock and by a count, so a stalled clock cannot hang the job. Kill switch flattening never waits for a tap. Sells otherwise need one during the approval month; they are trades.

`approval.mode: auto` turns it on in live mode before the first live fill and for 30 calendar days after it. `always` turns it on in any mode (the way to try it on paper).

## Honest paper

Each paper or live fill adds the backtest's slippage (and the regulatory fee the broker did not charge) to a running cost drag. Each close records broker equity and broker equity minus that drag. The paper exam, the drift fallback and the quit rule use the adjusted number; the raw number is reported beside it. Signal mode already pays backtest costs in its shadow book. Returns between records exclude deposits and withdrawals.

## The exam grades only the strategy that would go live

Each daily record carries the strategy whose plan produced it. The paper exam counts only the latest unbroken run of the configured strategy, so days the rule pipeline traded while no model was promoted do not count toward the model's exam.

## Drift fallback and quit rule

The expectation bands come from the walk-forward's out-of-sample book: the 5th percentile of rolling 63 session Sharpe and the 95th percentile of a block-bootstrapped max drawdown. They are written next to the promoted model and only change when a model is promoted. The quit rule joins paper and live returns segment by segment (never across the seam between two accounts of different sizes). In fallback the benchmark may be held up to `risk.max_benchmark_pct` (98%, leaving the cash buffer), exempt from the 20% and sector caps; every other cap, the kill switch and the cash buffer still apply, and the regime filter does not block the SPY buy.

## Live state is kept apart from the paper record

In live mode the workflow uses `live-state/` on the state branch, and points `exam.paper_state_dir` at `state/`, so the live account starts fresh while the exam check and the quit rule still read the paper record. Models, the registry, data and exam records live in `shared/`. v1's advice to rename the state branch before going live is replaced by this.

## Monthly retrain and model artifacts

Models are pickled `TrainedModel` objects with a JSON metadata file (code SHA, config hash, data hash, features, training window, out-of-sample scores, experiment id) under `shared/models/<version>/`, with `current.json` naming the live one and `promotions.jsonl` recording every change. They are on the state branch, so a scheduled run always loads the model it was promoted with. The promotion gate requires calibration error under 0.05 and log loss and Brier no worse than the current model's on the same rows of the last four folds; the first model must beat the base rate. `--force-promote` and `stoa model promote <version>` bypass the gate by hand and say so in the record.

The monthly workflow restores the bar and SEC cache from the Actions cache, refetches, retrains and commits the result. The default cron (11:17 UTC on the 2nd) is before the open and outside the daily slots; both workflows share one concurrency group so they never touch state at the same time.

## Training cutoff before the holdout

Until the holdout is scored, `stoa model train` and `stoa model report` stop at the session before the holdout start, whatever the date. Walk-forward test labels that would finish after the cutoff are blanked, so no holdout price ever enters a score. After the holdout is scored, training uses everything.

## The analyst budget

One ledger (`state.llm_spend_by_month`) and one cap (`budget.monthly_cap_usd`, $25) for every Claude call: the v1 scout's own cap is never allowed above it. A backfill prints its estimate first and refuses if it exceeds what is left this month, unless `--allow-spend`; even then it stops submitting batches once the cap is reached. Batch ids are written before polling, so an interrupted backfill collects the same batch on the next run instead of paying again. The replay cache is keyed by a hash of the model, the system prompt, the item text and the schema.

The system prompt is about 930 tokens, above Haiku 5.5's 512 token caching minimum (a shorter prompt is silently not cached). Daily calls use the 5 minute cache; batches use the 1 hour cache because batches can take longer than 5 minutes.

## Cost estimates

At list price for Claude Haiku 5.5 ($0.10 per million input tokens, $0.50 output, cache reads at 0.1x, 1 hour cache writes at 2x, batch at half), with a 930 token cached system prompt, about 320 tokens of item text and about 120 output tokens per item:

Figures below come from `analyst.estimate_cost`, the same estimator the backfill uses before it spends anything: about **$0.061 per 1,000 items in batch** and **$0.115 per 1,000 one by one** (output tokens are most of it).

- Historical backfill, watchlist only (28 names, 2016 to 2026, at most 3 items per name per day): roughly 60,000 to 100,000 items, so about **$4 to $6** once. `stoa analyst backfill --estimate` prints the exact figure from the stored news.
- Backfill for the whole index (`analyst.symbols: universe`): roughly 1 to 2 million items, about **$60 to $120**, several months of the cap. It would have to be spread out, or run with `--allow-spend` after raising the Console limit. Not recommended unless the watchlist ablation shows text helps.
- A normal month with text features on: about 30 to 90 new watchlist items a trading day, one by one with the cached prompt: about **$0.10 to $0.25 a month**. The v1 Claude scout, if used, adds about $0.50 to $3 a month. The owner's $3 to $10 estimate is comfortably above both, and the $25 cap is a hard ceiling either way.

## Things that could not be verified without real keys

- Whether Alpaca's bar history includes symbols that were delisted (the docs are silent; `coverage.json` will show it on the first real `stoa universe build`).
- The exact JSON shape of Alpaca's news API under the free plan beyond what the official SDK models (`news`, `next_page_token`, `created_at`, `updated_at`, `symbols`).
- Live behavior of the Finnhub and Yahoo endpoints from GitHub Actions.
- The SEC endpoints were not reachable from the build machine; the parser was built from the documented format and tested on fixtures.
- ntfy action buttons on a real phone, and healthchecks.io's ntfy integration.
- Anthropic batch and caching behavior against the live API (built against the installed SDK's types and the official docs; tested with fakes).

## Version number

The owner calls this release v0.2, so the package version is 0.2.0. v1's internal 1.0.0 was the label of the last build stage, not a published release; nothing depends on the number.

## Strict typing

mypy strict covers every module that handles money, sizing, approvals, the model or secrets: the v1 list plus `adjust`, `analyst`, `approvals`, `calibration`, `crosscheck`, `events`, `exam`, `experiments`, `healthcheck`, `membership`, `model`, `pit`, `redact`, `retrain`, `sizing`, `tracking` and `walkforward`. scikit-learn ships no type information, so its imports are untyped and the classifier is reached through a small `Classifier` protocol.

## v0.3: broker stops and the dashboard

- **Which stop goes to the broker.** The one the exit rules already use: the ATR stop or, once higher, the trailing stop. DECIDE stores it on the position and only ever raises it, so the broker stop is never looser than the rule. Rounded up to the tick for the same reason.
- **DAY stops, re-placed each morning.** Positions are fractional at this account size and Alpaca takes fractional orders only as DAY orders. The gap between the open and EXECUTE is the same window the close-based rules always had.
- **No stop on a position bought that morning.** A stop that fills the same day would be a round trip, which the risk engine never allows.
- **Price already through the stop at the open.** No order is placed, because a stop above the market fills at once and that would be a new market sell nobody planned. An alert goes out and the close rule decides. A split that lands overnight shows up the same way and is handled the same way.
- **Cancel before any sell, confirmed.** A working stop holds the shares, so the planned sell would be rejected. The kill switch flatten goes through the same hook.
- **MTUM on the dashboard.** DECIDE now fetches the reference funds beside the watchlist (never traded, never fatal) and records each close in the daily record, rescaled for dividends like the SPY close. The chart starts on the first day every line has a value.
- **The dashboard is read only by construction.** It is built in a workflow that gets no secrets, from committed files, with no network calls and no scripts in the page. The output is also scrubbed for every secret name and any secret value in the build environment.
- **Whether the dead man's switch ping went out.** Not recorded before; DECIDE now writes `healthcheck.json` (signal, time, sent or not, never the URL).
- **Version 0.3.0.** `stops`, `dashboard` and `files` join the strict mypy list.

## Trial 6: monthly horizon

Pre-registered on 2026-10-24, before any code for it was written and before it was trained. Trial 5 and earlier (the 10 and 5 session price and quality models) failed walk-forward on real data: out-of-sample AUC 0.496, log loss worse than the base rate. This is the one follow-up design. It is trained once. If it fails, the result is reported and nothing is tuned or retried.

- **Target:** the probability a stock beats SPY over the next 21 sessions, from the next open to the close 21 sessions later (`model.horizon: 21`).
- **Rebalance:** new positions only when the execute session is the first session of a month (`model.rebalance: monthly`). Stops, the broker stops, earnings exits, the other exit rules and the kill switch still run every day.
- **Features:** 12-1 month momentum (`f_mom_12_1`), 6-1 month momentum (`f_mom_6_1`), distance from the 200 day average (`f_trend_200`), 60 day volatility (`f_vol_60`), and the five existing quality features (`q_gross_profitability`, `q_roe`, `q_accruals`, `q_leverage`, `q_earnings_stability`). All rank-normalized across stocks each day: the percentile rank, scaled to -1 to 1, missing values at 0 (`model.price_features`, `model.normalize: rank`).
- **Model:** logistic regression only, one model, one horizon (`model.candidates: [logistic]`, `model.test_horizon: null`).
- **Unchanged:** the walk-forward (63 session test slices, expanding window, 504 sessions minimum training), the embargo (at least the horizon, so 21), isotonic calibration inside each training fold, the 0.55 threshold, up to 10 candidates, costs, the scoreboard windows and the pass bar (calibration error under 0.05, log loss better than the base rate, deflated Sharpe at least 0.95 counting every recorded trial, and every scoreboard check).
- **Data:** the universe and fundamentals as of 2026-10-24, with the renamed tickers (BK, FI, JEC, WLTW) fetched under their current symbols. Training stops on 2026-06-30, the day before the holdout. The holdout is not sealed or scored.
- **What it adds to the registry:** `stoa model train` logs exactly one new trial (logistic, 21 sessions). `stoa model report` reruns the same configuration, which is not a new trial. `stoa score` appends its scoreboard backtest record, as every scoreboard run does.
- **If it passes every walk-forward check:** promote it and set `model.rebalance: monthly` in `config/default.yaml` so paper DECIDE uses it. **If it fails:** report it and stop.

## The holdout gets a fixed end

Decided 2026-10-24, before the holdout was sealed. The holdout was every session from 2026-07-01 onward, which left no clean data for a forward test of anything. It is now 2026-07-01 to 2026-10-23 (`backtest.holdout_end`), about 80 sessions after the analyst model's knowledge cutoff. Until it is scored, no training row or label touches it; later sessions are free for forward tests. Features after the end look back over the window as live decisions always do. `stoa holdout score` is the only reader. A perturbation test guards it.

## Trial 7: analyst forward test

Pre-registered on 2026-10-24, before any code for it was written. It asks one question: do the Claude analyst's news scores add anything to the price and quality model, measured only on news the model could not have known about?

- **Why forward only.** The analyst model (`claude-haiku-5-5`) knows events through mid-2026, so scoring older news can leak outcomes. Only news published on or after **2026-10-26 00:00 New York time** is scored for this trial. The holdout ends 2026-10-23 (see "The holdout gets a fixed end"), so the forward window does not overlap it.
- **Shadow mode.** Scores are stored with their `known_at` in `shared/shadow/` on the state branch and never reach DECIDE, EXECUTE or any order. `model.use_text` stays false.
- **Scope.** Every stock in the point-in-time S&P 500 on each session (the vendored membership file), plus nothing else. News from the existing Alpaca (Benzinga) feed, full text: headline plus body, up to 1200 characters, at most 3 items per symbol per day (longest first), as `analyst.text_chars` and `analyst.max_items_per_symbol_per_day` already set. Sized on the week of 2026-10-19: about 620 items a session, about $0.033 a session through the Batch API with prompt caching at the configured prices. Target under $0.60, so no trimming.
- **Sessions.** A session's news is everything published from the previous session's close to this session's close (the first session starts at 2026-10-26 00:00 New York time). A session counts as scored once all of its news is scored and stored. A session the job misses, or skips because the spend cap paused the analyst, does not count.
- **Job.** A separate weekday workflow after the daily DECIDE: fetch the session's news from Alpaca, score it through the Batch API, poll to completion, commit the scores to the state branch. It never delays or blocks DECIDE or EXECUTE; a failure sends one alert. The analyst spend cap (80% heads-up, pause and ask at the cap, $75 ceiling) applies, counting every Claude call in the month.
- **Evaluation.** Once, after **210 scored sessions** (2027-08-26 at the earliest), with `stoa analyst evaluate`. Two walk-forward runs, identical except for the text features: logistic regression, 10 session horizon, trial 1's features (all ten price features and the five quality features, z-scored), with and without the six text features (`t_sentiment`, `t_guidance`, `t_surprise`, `t_risk`, `t_materiality`, `t_count`). Same walk-forward (63 session test slices, expanding window, 504 sessions minimum training, embargo 10, isotonic calibration inside each fold), same costs. The holdout stays excluded. 210 sessions is what the unchanged walk-forward needs for a full test fold to train on a meaningful stretch of scored news; 60 was not enough (see the exchange on 2026-10-24).
- **Pass bar.** Measured on the out-of-sample rows dated 2026-10-26 or later, for the model with text: calibration error under 0.05, log loss better than the base rate, log loss lower than the same model without text, and deflated Sharpe at least 0.95 counting every recorded trial. All four, or it fails.
- **Registry.** `stoa analyst evaluate` logs exactly one trial and refuses to run a second time. It refuses to run before 210 scored sessions.

## Trial 8: event-driven

Pre-registered on 2026-10-24, before any code for it was written. A fixed rule with no fitted parameters: two well-known event effects (post-earnings drift after a strong surprise, and clusters of insider buying), traded on a universe widened into mid and small caps. It is run once with `stoa score --strategy event`. If it fails, the result is reported and nothing is tuned or retried.

**Universe.** Point-in-time S&P 400 and S&P 600 membership with dated removals is not freely available (only commercial sources), so the universe is a liquidity universe, measured each day with no lookahead:

- Candidates: every Alpaca US equity listed on NYSE, Nasdaq, NYSE American, NYSE Arca or Cboe BZX, active or inactive (delisted). OTC is excluded. On 2026-10-24 that is 13,187 active and 2,864 inactive symbols.
- On each session: close at least $5 and 20 session average dollar volume (close times volume, the 20 sessions ending that day) at least $5 million. On 2026-10-23, 4,287 names passed. ETFs and funds can pass but never produce an event.
- Account fit, applied at each decision in backtests exactly as live: the stock is fractionable at Alpaca, or its close is below the position size (20% of current equity). Fractionability is Alpaca's flag as of 2026-10-24 (delisted names keep their last flag). On 2026-10-23, 4,205 of the 4,287 passed.
- Known bias: Alpaca's inactive list is the only record of delisted names, and it may miss names delisted before its coverage. Any such gap favors survivors.

**Data, all point in time.** Daily bars from Alpaca (split and dividend adjusted), 2016 on. Insider purchases from the SEC Insider Transactions Data Sets, quarterly, 2015 Q3 to 2026 Q3. Earnings release times from SEC 8-K item 2.02 acceptance times by CIK; the CIK comes from the SEC ticker map, or for delisted names from the issuer ticker and CIK in the insider data sets. Sector for the 40% cap: the SIC major group (first two digits) from SEC submissions, `Unknown` when there is none.

**Earnings drift signal.** For a release with a known time: the close before the release is the last close before the release time; the first full session after it is the first session that opens after the release (a release before the open uses that day; after the close, the next day; during a session, the next day). The excess return over SPY from that close to the close of the first full session must be at least +5%, and that session's volume at least 2 times the average volume of the 20 sessions before it. Known at the close of that session. Enter at the next open. Hold 20 sessions. Releases without a time (the volume-spike proxy) never produce this signal.

**Insider cluster signal.** Open-market purchases (transaction code P, acquired) by officers or directors (relationship includes Officer or Director). Purchases flagged 10b5-1 (`AFF10B5ONE` true, where the flag exists, 2023 on) are excluded. An amendment that repeats a purchase (same insider, date, shares and price) counts once. A cluster is 2 or more distinct insiders whose purchase dates fall within 10 sessions, at least $100,000 combined (shares times price). **Known at the close of the first session after the filing date of the purchase that completes the cluster.** The brief said the close of the filing date, but the SEC data sets give the filing date without a time and Form 4s are filed until 10 pm, so that would use filings before they existed; this is Stoa's rule for date-only data. Enter at the next open. Hold 40 sessions. An issuer signals at most once in any 40 sessions.

**Slots.** When signals exceed open slots: insider clusters first (largest combined purchase first), then earnings drift by size of the excess move. A signal not entered at its next open is dropped, not queued. A stock already held is not bought again.

**Exits.** The hold period (decided at the close of the 20th or 40th session held, sold at the next open), the ATR stop and trailing stop (2.5 and 3 ATR, `exits`), the earnings rules (never hold through the next report), and the kill switch. Not the 30 session time exit, the trend break or the model's horizon exit.

**Risk, unchanged.** 5 positions, 20% each, 40% per sector, 2% cash, the correlation check, the regime filter (no new entries while SPY is below its 200 day average), the daily loss limit, the 25% kill switch, and broker stops live.

**Costs.** One-way slippage in basis points = 25 times the square root of ($10 million divided by the stock's 20 session average dollar volume), at least 5 and at most 75, per fill, using the average up to the decision day. $100 million a day costs about 8 bps, $10 million 25 bps, $5 million 35 bps. Sell fees unchanged. Applied to every strategy in this scoreboard run, so SPY and MTUM sit at the 5 bps floor as before.

**Grading.** The combined strategy only. Per-signal results (trades, hit rate against SPY over the same holding period, average excess return per trade) are reported as diagnostics, never picked between.

**Pass bar.** Every scoreboard check (Sharpe and Sortino above SPY and max drawdown below SPY on the validation window, Sharpe above SPY in at least 2 of the 3 tune windows, the 25% drawdown cap, at least 30 trades, the API cost cap), deflated Sharpe at least 0.95 counting every recorded trial, and Sharpe above MTUM's on the validation window. All, or it fails.

**Holdout.** 2026-07-01 to 2026-10-23 stays excluded and unscored. The scoreboard windows end 2026-06-30.

**Registry.** The one `stoa score --strategy event` run logs exactly one trial.

## The new day: summary at 5:15 pm, picks at 9:00 am, orders at 9:45 am

Decided 2026-10-25.

- **DECIDE at 5:15 pm is quiet.** It records the day and sends the day summary (each position's move today, today's buys against their fill price, sells, the account against SPY today and since the start), then plans the next open without announcing it. Safety alerts (kill switch, fallback, stop-outs, the withdraw milestone) still go out at once.
- **The sweep at 9:00 am.** It reads every article published after the plan's close and visible by 9:00 (created after the close, last updated by 9:00) on the planned buys and the reserves (only articles that tag at most 3 tickers, since roundups are rarely about the name), with ProsusAI/finbert pinned at revision `0bc2ac10`, on CPU, headline plus summary, 128 tokens. A buy is dropped when one article is at least 0.80 negative and the night's mean tone (positive minus negative) is at or below -0.30. A reserve is added when one article is at least 0.90 positive and the mean tone is at or above +0.50, only into a free slot, at most one a day. Reserves are candidates the rules and quant gates passed and the risk engine turned down only for capacity, so an add can never bypass the regime filter, the kill switch or the daily loss limit; EXECUTE resizes it and re-runs every check. **These thresholds are a judgment call, not a tested edge.** Trials 9 and 10 measure whether this kind of news signal has any value. Sells are never changed by the sweep.
- **The sweep starts at 8:57** and Stoa waits until 9:00 so the night's news is complete. cron-job.org starts it (and every other job) by `workflow_dispatch`, with Task Scheduler on the Dell as a backup at the same minute and GitHub cron at 9:05, because on 2026-10-26 the 8:55 cron never fired (RUNBOOK, section 13). cron-job.org took over as the primary clock the same day so the Dell can be closed; a missed slot is reported by the next job. Window: 8:50 am until EXECUTE starts. A sweep that runs after 9:40 still sends the picks but says they will be skipped.
- **Every buy needs a tap** (`approval.buys: always`), in paper too. The approval code is drawn at the sweep, so a tap can only answer the final picks. Taps count until 9:40 am. Sells follow `approval.mode` as before (live: the first 30 days). The kill switch never waits.
- **Taps close out loud** (decided 2026-10-26). At 9:40 the close job sends "Approvals closed at 9:40: approved X, Y; skipped the rest", and replies "Too late, approvals closed at 9:40." to every tap until 10:15. On the first morning the picks reached the phone at 9:16, taps came at 9:49 and nothing said they were too late. The cutoff itself is unchanged.
- **A missed evening run.** If no plan exists for today and the last session was never decided, the sweep runs the evening work first (without the evening summary). This also covers the very first day.
- **No sweep, no buys.** If the sweep never runs, EXECUTE finds no approval code and skips every buy with a "Skipped" alert; sells still run.
- **FinBERT on CPU in Actions.** CPU-only torch and transformers are installed only for the sweep (`.[reader]`), and the model files are cached by revision. A night of watchlist news is a few dozen articles, a few seconds on the runner's CPU.

## Trial 9: the news brain, daily

Pre-registered on 2026-10-25, before any feature, label or training code for it was written and before any of its data was looked at beyond pull smoke tests. It is trained once and tested once. If it fails, the result is reported and nothing is tuned or retried.

**Question.** Does news, read by a free open-source model, predict which stocks beat SPY after realistic costs, in a book run through Stoa's real risk rails?

**Data, all point in time.** Alpaca (Benzinga) news from 2015-01-01 for the 14,858 symbols of the wide universe (id, created and updated times, symbols, headline, summary); an article is known at its `updated_at`. SEC EDGAR text: 8-K item 2.02 main documents and EX-99 exhibits, 10-K paragraphs that tie a customer or supplier to a share of sales, other 8-Ks; each known at its EDGAR acceptance time. Daily bars from the wide cache. Every article and filing is read by ProsusAI/finbert at revision `0bc2ac10` (positive, negative, neutral): news from headline plus summary (128 tokens), filings from the first section (the first substantial paragraphs, about 1,500 characters, 256 tokens). Only articles that tag at most 3 tickers are read, as in the live sweep. No Claude, no paid service.

**Timing.** The decision for session t is made at 9:00 am New York time on t. It sees daily bars through the close of t-1, and articles and filings known by 9:00 am on t; news after 4:00 pm counts for the next session by construction. A session's fresh news is everything known after 9:00 am on t-1 and by 9:00 am on t. Entry at 9:45 am on t.

**Universe.** Trial 8's liquidity universe, measured each day with no lookahead: close at least $5, 20 session average dollar volume at least $5 million, fractionable or priced below the position size. A row is a (symbol, session) with at least one fresh article, a filing in the last 5 sessions, or a ripple signal; other rows are not scored or traded.

**Features (each per symbol and session, from information known by 9:00 am).**

- `sent`: weighted mean FinBERT tone (positive minus negative) of the fresh articles; first breaks weigh 1, rewrites 0.25.
- `surprise`: `sent` minus the symbol's mean daily `sent` over its previous 60 sessions with news, over their standard deviation (at least 5 such sessions, else 0).
- `first_break`: share of fresh articles that are first on their story. An article is a rewrite when the same symbol had an article in the previous 3 days whose headline shares at least half its word set (Jaccard of lower-case words of 3 or more letters, at least 0.5).
- `quiet_spike`: log((1 + fresh articles) / (1 + the symbol's average daily articles over the previous 60 sessions)), and `coverage`: log(1 + that average). A rarely covered name with news scores high on the first and low on the second.
- `ripple`: the mean `sent` times `first_break` of the company's linked customers and suppliers over sessions t-1 to t-3 (never the same day). Links come from 10-K paragraphs that tie a named customer or supplier to a share of sales; names are matched to universe companies by their SEC names (legal suffixes dropped, at least 5 characters, among the 1,500 most traded names that month). A link is known from the 10-K's acceptance and lasts until the next 10-K or 15 months. Signals pass from the larger to the smaller company only (by 20 session dollar volume).
- `filing_tone`, `guidance`, `beat_miss`: for an 8-K item 2.02 accepted in the last 5 sessions, FinBERT's tone of the press release's first section (the EX-99, else the main document); guidance +1 when the text says guidance or outlook was raised, -1 when lowered, cut or reduced, else 0; beat_miss +1 for exceeded, above or beat expectations or consensus, -1 for below expectations or consensus or missed, else 0.
- Controls from daily bars: the return of t-1, the 5 session return to t-1, 20 session volatility, log 20 session dollar volume.

**Labels.** For h in 1, 5 and 20 sessions: the return from the open of t to the open of t+h, minus SPY's over the same span, minus costs. Costs per fill in basis points: 25 times the square root of ($10 million over the 20 session dollar volume), at least 5 and at most 75 (trial 8's rule, wider for small caps), on both fills, plus the sell fee. The label is 1 when the net excess return is above 0. Training uses the open as the entry; the replay uses the real 9:45 price.

**Model.** Gradient boosted trees (scikit-learn HistGradientBoostingClassifier: max_depth 3, learning_rate 0.05, max_iter 300, l2_regularization 1.0, min_samples_leaf 200), isotonic calibration inside each training set on its last quarter with its own gap. Fixed now; nothing is tuned.

**Walk-forward on 2016-01-01 to 2022-12-31.** 63 session test slices, expanding window, 504 sessions minimum training, embargo at least the horizon, purged labels: the existing protocol. Reported: log loss against the base rate, Brier, AUC, calibration error, hit rate by bucket. Then the model is frozen: one fit on every row whose label ends by 2022-12-30, calibrated the same way. Nothing from 2023-01-01 on is read by any training, tuning or feature-selection step.

**Fast-forward test, 2023-01-01 to 2026-06-30.** Replayed session by session through the backtest engine, the simulated broker and the risk engine, as if live. At 9:00 am the frozen model scores that morning's rows; names with a probability of at least 0.55 are candidates, best first, up to 10. Risk unchanged: 5 positions, 20% each, 40% per sector (SIC major group), 2% cash, the correlation check, the regime filter, the daily loss limit, the 25% kill switch, the ATR stop and trailing stop (2.5 and 3 ATR), and the earnings rules (never hold through a confirmed next report). Hold h sessions, decided at the close of the h-th session and sold at 9:45 am the next session, like every exit. Buys and sells fill at the 9:45 am price from Alpaca minute bars plus the slippage above. $100 start, fractional shares. SPY and MTUM run through the same engine.

**Grading.** The 5 session horizon is the graded strategy. The 1 and 20 session runs are reported beside it as diagnostics and logged as trials, so they count in the deflated Sharpe; they are never picked between. Reported for each: total return, Sharpe, max drawdown, hit rate (closed trades that beat SPY over their holding span after costs) and trade count, against SPY and MTUM, and by size: small (market value under $2 billion), mid ($2 to $10 billion), large (over $10 billion), from SEC shares outstanding times price at entry, else by dollar volume (under $20 million small, under $100 million mid).

**Pass bar (SCOREBOARD.md, applied to the replay).** All of: max drawdown below SPY's, and Sharpe and Sortino above SPY's, on the validation window (2025-01-01 to 2026-06-30); Sharpe above SPY's on tune_c (2023-01-01 to 2024-12-31), the only tune window outside training, so it must pass; max drawdown never past 25%; at least 30 closed trades; Claude spend under $25 in every month (it is $0); deflated Sharpe at least 0.95 counting every distinct configuration in the registry; and, as for trial 8, Sharpe above MTUM's on the validation window.

**Known limits, said now.** The test window overlaps tune_c and validation, which earlier trials were scored on: it is out of sample for this model but not unseen by the research. FinBERT's training text predates 2019, so it cannot know how any test-period story ended. Alpaca's inactive list is the only record of delisted names. 10-K name matching misses customers named loosely ("a large retailer").

**Holdout.** 2026-07-01 to 2026-10-23 stays sealed and unscored.

**Registry.** One run logs three trials (1, 5 and 20 sessions).

**The holdout wall** (added 2026-10-26, before any trial 9 run). `stoa/newsbrain/sealed.py` stops trials 9 and 10 from reading 2026-07-01 to 2026-10-23 in code, not only by date choice: the panel calendar, the replay windows and the test window refuse an end date inside it; 9:45 am prices and minute bars refuse a holdout day before any request or file read; holdout news months are never opened; SEC filings accepted from midnight New York time on 2026-07-01 are dropped at load; panel rows from the holdout are dropped before training. Tests hold the dates to `backtest.holdout_start` and `holdout_end`. The raw minute bars for July to October are on disk (the pull covers 2016 to now), but nothing in the trials opens them. `stoa holdout seal` was tried the same day and refused, as designed, because no model has passed walk-forward; no HOLDOUT.lock exists. The owner decided the same day not to force it: the holdout stays unsealed, with the code wall in place, and is sealed once a model passes walk-forward.

## Trial 10: the news brain, with minute timing

Pre-registered on 2026-10-25 with trial 9. Identical to trial 9 (data, features, model, frozen fit, replay, grading on the 5 session horizon, pass bar) except the entry time, which uses Alpaca minute bars.

**Entry.** For a buy on session t, follow the minute bars from 9:30 am. Let r5 be the absolute 5 minute return (the close of the minute over the close 5 minutes earlier, less 1) and P the largest r5 seen since 9:30. Enter at the open of the first minute at or after 9:45 am whose r5 is at most a third of P: the first spike has cooled. If none by 11:00 am, enter at 11:00 am. Sells stay at 9:45 am. The model, its features (known by 9:00 am) and its labels do not change.

**When.** Run once, after the minute bar pull is complete. Trial 9 does not wait for it.

**Registry.** One run logs three trials (1, 5 and 20 sessions).

## Trial 11: the news brain, entering in pre-market

Pre-registered on 2026-10-26, before any trial 11 code ran and before any of its rows, fills or results were looked at; trials 9 and 10 had not run yet either. Trained once and tested once. If it fails, the result is reported and nothing is tuned or retried. The rules below are also in the experiment registry as entry `trial11:preregistration`, spec hash `0e96967fa65b95a0` (`stoa/newsbrain/premarket.py`, `spec()`), written before the run.

**Question.** Does acting on news in pre-market, instead of waiting for the 9:45 am entry, add return after realistic pre-market costs, and does it help most for small, quietly covered companies whose price may be slow to catch up?

**Same as trial 9:** the data, the 13 features, the model settings, the walk-forward protocol on 2016-01-01 to 2022-12-31 (frozen on labels ending by 2022-12-30), the test window 2023-01-01 to 2026-06-30, the replay engine, every risk rail, the pass bar and the holdout wall. Only the following differ.

**Rows.** A (symbol, session t) of trial 9's universe (liquid at the close of t-1) with at least one article (at most 3 tickers) known from 4:00 am to before 9:25 am New York time on t.

**Decision time and features.** The decision minute is the first such article's known time rounded up to the whole minute. The fresh-news features (`sent`, `surprise`, `first_break`, `quiet_spike`, `coverage`) use the fresh articles known by the decision minute (known after 9:00 am on t-1), with trial 9's 60 session baselines from sessions before t. Filing features are as known at 4:00 am on t. Ripple and the bar controls are trial 9's (t-1 and earlier).

**Entry: a buy limit order.** The reference is the close of the symbol's last minute bar on t before the decision minute (from 4:00 am), else the close of t-1; the limit is the reference plus 1%. From the decision minute through 9:25 am, a minute qualifies when its dollar volume (volume times its volume-weighted price) is at least $1,000, ten times the largest order the $100 book places, and it has at least one trade. Thinner minutes are skipped. At the first qualifying minute whose volume-weighted price plus the cost is at or under the limit, the buy fills at that price plus the cost. No fill by 9:25 am means no trade.

**Cost model (pre-market buys), one way, in bps:** min(300 bps, 2 x base x volume factor x cap factor).

- base: trial 9's rule, 25 x sqrt($10 million / 20 session dollar volume), clipped to 5 to 75.
- volume factor: sqrt($50,000 / the minute's dollar volume, at least $1,000), clipped to 1 to 4. A busy minute costs the base; a thin one up to 4 times it.
- cap factor: small 1.5, mid 1.2, large 1.0, sized at the decision (SEC shares outstanding times the reference: small under $2 billion, mid to $10 billion, large above; else by dollar volume as trial 9).
- Sells stay at 9:45 am at trial 9's cost plus the sell fee.

**Labels (training, rows that filled).** From the fill to the open of t+h (trial 9's rule when missing), minus SPY from its last minute close at or before the fill minute (else its open of t) to its open of t+h, minus the exit cost and the sell fee. 1 when above 0.

**Signals.** At p of at least 0.55, taken in order of decision minute, earliest first (a 6 am decision cannot see a 9 am one), up to 10 a session, rows that filled only. Buys fill at their pre-market price with its cost (the engine's own slippage is netted out); sells and holds at 9:45 am. Known simplification: the engine settles a session's 9:45 am sells and its buys together, so a pre-market buy may use cash a sell frees later that morning; real trading would wait for it or need margin.

**Comparison.** The same signals, in the same order, buying at 9:45 am at trial 9's cost.

**Grading.** The 5 session pre-market run on trial 9's pass bar, including Sharpe above MTUM on validation and the deflated Sharpe at least 0.95 counting every distinct configuration. The 1 and 20 session runs and all three 9:45 am comparison runs are reported and logged as trials (six configurations), so they count in the deflation.

**Reported:** for each horizon and for small, mid and large caps: trades, hit rate, mean excess return and profit for both entries, the profit gain or loss of pre-market entry against 9:45 am, and the mean entry advantage (the 9:45 am price with its cost over the pre-market fill, less 1). Also rows triggered and filled by cap.

**When.** Run once, after trial 10 finishes and its results are committed. Reads the minute bars as pulled (4:00 am to 8:00 pm), before the compaction.

**Known limits, said now.** Benzinga's known time can lag the event itself. A $100 book's orders are tiny, so these fills say little about larger size. Pre-market quotes are not in the data; the spread is modelled from volume, not measured. The test window overlaps windows earlier trials were scored on.

**Holdout.** 2026-07-01 to 2026-10-23 is never read: rows from it are dropped and minute bars check each day against the wall.

## News timing (analysis only)

Added 2026-10-26 beside trial 11. It changes none of trial 11's rules and grades nothing. Using 2016 to 2022 only (the training years, so the 2023 to 2026 test window stays clean and the holdout is never read): when news lands by hour of day, New York time, on weekdays and weekends, split by small, mid and large cap; which hours' news was followed by the biggest moves against SPY over the next 1 and 5 sessions (count of articles and share of the total absolute move per hour); and which scan windows a live news watcher would need to catch most of the moves, with what each extra hour adds. Written to `docs/NEWS_TIMING.md` with its charts, run alongside trial 11, and the recommended windows go in trial 11's result alert.

## Starved runs

Decided 2026-10-27, before trial 10 runs. A trial whose graded run closes fewer than 30 trades in its test window, or fewer than a quarter of the trades its pre-registration expects when it states a number, is labelled STARVED, not FAIL, in its result alert, its report (`verdict`) and the registry (each logged horizon with too few test trades is tagged `starved`). The pass and fail math does not change: a starved run has failed, and the label says it never traded enough to be judged. Trial 9 (6 graded trades) would have read STARVED; its record is left as written. None of trials 9, 10 or 11 states an expected trade count, so for them the 30 trade floor is the rule.

## Analyst job, 2026-10-26

- **Cause.** The 7:45 pm trial 7 job failed three times on 2026-10-26 (7:53 pm from the Dell's start, 8:02 pm from cron-job.org's, 10:35 pm from the GitHub cron backup): one failure, reported once by each clock. Each run scored the same session; 5 to 12 of its 499 items failed, and a session counts only when every item is scored. Claude Haiku 5.5 thinks by default and its thinking counts toward `max_tokens`, which was 400, so an item it thought about longer was cut off before its JSON and could not be read. Nothing on the Dell was involved (the job runs on GitHub; the trial 9 commit, the panel build and the minute pull did not touch it).
- **Fix.** `analyst.max_tokens` is now 4,000 (billed only for tokens used), every failed item now logs its reason (cut off, refusal with its category, or schema), the run summary and the ledger say why, and `stoa analyst explain-failures` re-reads finished batches at no cost. The scoring prompt, model and schema are unchanged; no trial 7 session had been scored yet. The change alters the effective-config hash, so the next model training or scoring run counts as one new configuration in the deflated Sharpe.
- **One failure alert a day.** When a clock (cron-job.org, the Dell or GitHub cron) already ran a job today and it failed, a later start from a backup clock skips the job and sends nothing (`stoa triggers already-failed`). A start by hand always runs. Missed-trigger alerts are unchanged. The trade-off, accepted: a failed 9:45 am EXECUTE is no longer retried by the 9:50 am backup; rerun it by hand if the failure was passing.

## Trial 12: the 1 session signal with idle money in SPY

Pre-registered on 2026-10-27, before any trial 12 code ran on data. Trained once (trial 9's frozen models) and tested once. If it fails, the result is reported and nothing is tuned or retried. The rules are also in the experiment registry as entry `trial12:preregistration`, spec hash `e75fa8775469de92` (`stoa/newsbrain/spycore.py`, `spec()`), written before the run.

**Question.** Does the news brain's 1 session signal beat SPY when idle money sits in SPY instead of cash? Trial 9's graded 5 session model starved (6 trades). Its 1 session run (+51.8%, Sharpe 1.22, 196 trades) lagged SPY partly because the account sat in cash most of the time in a strong bull market.

**Same as trial 9:** the data, the 13 features, the model settings, the walk-forward on 2016-01-01 to 2022-12-31 with labels ending by 2022-12-30 (trial 9's frozen models are used as they are, not refit), the test window 2023-01-01 to 2026-06-30, the replay engine, every risk rail, the pass bar (including Sharpe above MTUM on validation and the deflated Sharpe at least 0.95), the signals (p of at least 0.55, up to 10 a session, best first) and the holdout wall. Only the following differ.

- **Graded horizon: 1 session.** The 5 and 20 session runs are reported and count as trials in the deflation.
- **SPY core.** Cash above the 2% reserve sits in SPY. At 9:45 am, a buy that cash cannot cover sells SPY at the same 9:45 am fill. After the session's orders, cash above the reserve buys SPY, so when a pick exits its money goes back to SPY. SPY is never bought and sold in the same session (the account's no same-day round trip rule), so spare cash on a session SPY was sold waits one session. The rails see SPY as idle money: it counts in cash and equity but takes no position slot, no size cap and no sector. The kill switch sells SPY too, and nothing is swept while it is on. SPY itself is never a pick. Swaps are not trades: they are counted on their own, not in the trade count.
- **SPY costs.** Every SPY trade pays trial 9's cost model (25 x sqrt($10 million / 20 session dollar volume), 5 to 75 bps; 5 bps for SPY) plus the sell fee.
- **Comparison.** The same signals with idle money in cash (trial 9's rule), logged as its own trial.

**Reported, for both the SPY core and cash versions and each horizon:** trades, hit rate, return, Sharpe, Sortino, max drawdown and deflated Sharpe, against SPY and MTUM, and split by small, mid and large caps. Also the share of sessions fully in SPY (no pick held) and the total cost paid on SPY swaps. Six configurations are logged as trials. The starved-run rule (above) applies.

**Known limits, said now.** The 1 session horizon was chosen after seeing trial 9's results on this same test window, so a pass here is a lead, not proof. Real proof is the sealed holdout and live paper trading. The deflated Sharpe counts every trial so far plus the six configurations here.

**When.** Run once, after trial 11 in the after-pull chain, behind the same known-answer gate.

**Holdout.** 2026-07-01 to 2026-10-23 is never read.

## Harness known-answer test, 2026-10-27

Run before trial 10 through trial 9's own code on 2023-01-01 to 2026-06-30 (`stoa/newsbrain/harness.py`), never the holdout, and kept out of the registry. A lookahead cheater passed every check (Sharpe 10.97, 701 trades). Random picks, 5 seeds, averaged -0.75% a trade against SPY, within 3 standard errors of the known -0.44% for the average eligible row after the same costs (33 to 36 bps a round trip). An S&P 500 buy and hold (IVV, since the event strategy never trades the benchmark symbol SPY) returned its exposure times IVV day by day (Sharpe 0.62 against an exact 0.65; the 0.28% gap is costs) but failed a Sharpe rule set beforehand that wrongly assumed a fully invested book; the rails held it in only 61% of sessions at 20%. No engine bug was found, so no earlier trial is touched. The owner reviewed this and released the gate for trial 10 the same day.

## Trial 12 on the holdout

Decided 2026-10-27, written before anything read the holdout.

Owner opens the holdout (2026-07-01 to 2026-10-23) once, for trial 12 as pre-registered (spec e75fa8775469de92), after trial 12 passed 7 of 9 checks on 2023 to mid-2026 and beat SPY. One run. No tuning, no retries, no other trial on this window, ever. After this the holdout is spent, and the next proof is live paper trading.

**Pre-registration, before any run** (also in the registry as `trial12:holdout`, spec hash `2c9d9e8a89e908d5`, `stoa/newsbrain/holdout12.py`, `spec()`):

- **Same as trial 12:** trial 9's frozen models (no refit), the 13 features, the 1 session graded horizon, the SPY core, p of at least 0.55 and up to 10 a session, 9:45 am fills (fetched by the same code as trial 12), the cost model and every risk rail. Only the window changes, to 2026-07-01 to 2026-10-23 (81 sessions). Features are built the same way through 2026-10-23.
- **Reported beside it, not graded:** the cash version and the 5 and 20 session runs.
- **Expected trades:** 17.9, trial 12's test-window rate (193 graded trades in 875 sessions) times the holdout's 81 sessions. A run with fewer than a quarter of that (4.47) is STARVED; the 30 trade floor is not reachable in 81 sessions.
- **Pass bar on the holdout,** for the 1 session SPY core run: Sharpe at or above SPY's, return at or above SPY's, max drawdown at or below SPY's, max drawdown under 25%, and not starved. All five, or it fails.
- **Reported, not graded:** MTUM and the deflated Sharpe. Four months is too short for either to mean much.
- **The wall.** `stoa.newsbrain.sealed.opened` lifts the wall for this one run, up to 2026-10-23, and nothing else. A marker is written the moment it opens; once the run finishes the holdout is spent and no run can open it again. A run that stops part way reopens only on the owner's word. The formal `stoa holdout seal` and `score` path was never sealed and is not used; this decision takes its place for trial 12. The result is logged in the registry as kind `holdout`, not as a new trial.
- **When.** After the minute-bar compaction in the after-pull chain and before the backup, so it never runs while the minute bars are being rewritten. One run, stop and alert on failure, never rerun without the owner's word.

## Trial 13: trial 12's picks with a risk overlay

Decided 2026-10-28, written and registered before any run.

Trial 12 beat SPY but failed its holdout on one check, drawdown. Its worst walk-forward drop (2025-03-05 to 2025-04-08, 14.9%, back by 2025-05-13) was the SPY core falling with the market in the tariff selloff; the three picks held in that stretch made money. Its holdout drop (5.8% on 2026-07-29, made back the next day) was three chip and AI stocks (MU, MRVL, NBIS) bought the same morning at 20% each. Trial 13 keeps trial 12's picks exactly and adds a risk overlay only.

**Pre-registration** (registry `trial13:preregistration`, spec hash `c74642fefb0fac6b`, `stoa/newsbrain/trial13.py`, `spec()`; the overlay is `stoa/overlay.py`):

- **Same as trial 12** (spec e75fa8775469de92): trial 9's frozen 1 session model, the 13 features, p of at least 0.55 and up to 10 a session, SPY never a pick, buy at 9:45 am and sell at 9:45 am one session later, the SPY core, the cost model and every trial 12 rail (5 positions, 10 orders a day, the 2% reserve, the 3% daily loss stop, the regime filter, the 40% sector cap, the 0.8 correlation limit, the close-based ATR exits, the 25% kill switch).
- **Account:** $100,000, the big paper account's size.
- **a. Volatility-scaled size:** each new position risks 1% of equity at the engine's existing 2.5 ATR(14) stop, so money in it is 1% of equity divided by 2.5 ATR as a share of the price. 1% is the common fixed-fraction rule; nothing was tried and compared.
- **b. Per-position cap:** 5% of equity (the owner's number).
- **c. Exposure cap:** picks plus SPY at most 100% of equity normally (the existing no-borrowing rail), and at most 50% while the account is 10% or more off its high or the brake is holding entries. Money above it sits in cash, not SPY. Halving at the brake's line keeps one drawdown measure for every lever.
- **d. Drawdown brake:** 10% off the high, new positions at half size; 15% off, no new positions until it is back within 10% (the owner's numbers).
- **e. Broker-side ATR stops** from the existing stop code: 2.5 ATR under entry, then 3 ATR under the highest high, placed after the 9:45 am orders on every position held from a prior session. A position bought that morning gets none (no same-day round trip), and with a 1 session hold most positions are sold at 9:45 am before a stop is placed, so the stops mostly guard a sale that fails.
- **Which piece aims at which drop:** c and d at the walk-forward drop (SPY falling with the market); a and b at the holdout drop (several big positions falling together). The numbers were not changed for either.
- **Run:** once, on trial 12's windows (2023-01-01 to 2026-06-30), with trial 12's checks (trial 9's pass bar). One configuration, logged as one trial. Fewer than 30 trades is STARVED.
- **In-sample.** Trial 12 already ran on this window and its drawdown was seen before the overlay was set, so this run is in-sample for the overlay: a lead, not proof. The holdout was spent by trial 12 and is never read again. The real grade is the live big paper account.

## The big paper account runs trial 12

Decided 2026-10-28 by the owner.

- **What.** The big paper account (about $100,000, `stoa/bigpaper.py`) runs trial 12 exactly as registered (spec e75fa8775469de92): its sizing (up to 5 picks at 20% each), its rails, its SPY core, no overlay and no broker-side stops, as its backtest ran. Trial 13's code and registry entry stay as they are; `big_paper.strategy: trial13` would bring its overlay back.
- **Why not trial 13.** It failed its own checks (deflated Sharpe, Sharpe against MTUM) and did not fix the drawdown: 15.8% against trial 12's 14.9%.
- **No new trial.** Nothing is re-tested or re-scored; the account is live paper trading of a registered trial.
- **The news brain's data off the Dell.** The morning picks read a rolling state (`stoa/newsbrain/rolling.py`) that a GitHub feed (`stoa/newsbrain/feed.py`) keeps up to date, instead of rebuilding from 2015 on the Dell. It must give trial 9's full rebuild bit for bit; see the RUNBOOK, section 13b, for the checks.

## The $100 account's picks go through without a tap

Decided 2026-10-28 by the owner: he does not want to approve trades he cannot judge.

- **What.** On paper, the $100 account's buys no longer wait for Approve. At about 9:00 am one FYI alert lists what will be bought and sold at 9:45 am, with no buttons, the same way the big account's picks work. The setting is `approval.buys: mode`: buys follow `approval.mode`, which asks for no tap on paper.
- **Unchanged.** The v1 rules, the sizing, the keys, every risk cap, the price sanity and cross-checks, the broker-side stops and the kill switch.
- **Still in the code.** The Approve and Skip machinery. `approval.mode: auto` still asks for a tap on every trade in the first 30 days of live trading; whether to keep that is a separate decision before going live. `approval.buys: always` puts the buttons back on paper.

## Trial 12 retrain-all, judged by a shadow scoreboard

Decided 2026-10-28 by the owner.

- **What.** Trial 9's model, as trial 12 uses it, refit on every labelled session from 2016 to the last completed trading day: the 2023 to 2026 test window and the spent holdout included. Same 13 features, same 1 session label (open of t to open of t+1, against SPY, after costs), same classifier, same fit and calibration split, same p >= 0.55 buy line, same SPY core for idle money. Only the training window changes. Logged in the trial registry as `trial12:retrain-all`.
- **Rows.** The Dell's own, built on Windows like the feed and picks runners, so log and log1p round as they do live: trial 12's holdout panel, then the Dell's rebuilds of the sessions after it, which matched the feed exactly. The Dell's daily bars end on 2026-10-23, so the labels after 2026-10-22 use Yahoo's opens, adjusted for splits and dividends like the Dell's Alpaca bars (they agree to about 0.001% where both exist).
- **No out-of-sample test is left.** Every session it could be tested on is in its training window. Its test is the shadow scoreboard: every stock it scores each morning, locked before the open with a hash on the state branch, graded the session after on the trades' own 9:45 am to 9:45 am rule (docs/RUNBOOK.md 13b). Backfilled mornings are in-sample and kept apart.
- **Swap.** The picks move to it only after a dry picks run on the Windows runner with it, `model-check` (the Dell's p to the last bit, picks without errors) and the feature match of the dry runs; else the frozen model stays. `big_paper.model` back to blank rolls back; the frozen model stays in the feed state.
- **Unchanged.** The big account's sizing, rails, kill switch and keys, the $100 account, trial 12's and trial 13's code and records.
- **Result, 2026-10-28.** Version `t12-all-20261027`: trained on 2016-02-02 to 2026-10-27 (the last label ends at the open of 2026-10-28), 1,633,249 rows over 2,700 sessions, git 88ee6d5, built on the Dell; registry entry 48dd44d677bb. Its calibration (trial 9's rule: the last quarter of sessions, mid-2024 to 2026) never gives a p above 0.520, so it can never reach the 0.55 buy line: swapped in, the account would hold only SPY. The data behind it: in 2025 and 2026 its own top-ranked stocks beat SPY after costs 42% of the time, against a 44% base rate, while the frozen model's p >= 0.55 picks still did 53% of the time (above the base, below what p claims). **Not swapped**: the picks keep trial 9's frozen model, and the scoreboard grades that model from 2026-10-29. Whether to swap anyway, to shadow-score the retrained model beside it, or to change the line is the owner's call. The model and its five backfilled mornings are on the Dell (`data\newsbrain\models\t12-all-20261027`, `data\newsbrain\scoreboard-out`), not uploaded.
- **Side by side, decided 2026-10-29 by the owner.** The frozen model stays the picks' model. `t12-all-20261027` becomes a shadow model (`big_paper.shadow_models`): every morning, right after the picks, it scores the same rows, and its list is locked before 9:30 am and graded on the shadow scoreboard exactly as the frozen model's is, with its own totals and its own column on the card. It never trades. Its five backfilled mornings count in its column's backfill totals, never in its locked ones.

## Trial 14: trial 12 with idle money in cash

Decided 2026-10-29 by the owner: the big paper account stops parking idle money in SPY, so its result shows the brain's picks alone. Written and registered before any run.

**Pre-registration** (registry `trial14:preregistration`, spec hash `f385bc9d5040ef7b`, `stoa/newsbrain/trial14.py`, `spec()`):

- **Same as trial 12** (spec e75fa8775469de92): trial 9's frozen 1 session model, the 13 features, p of at least 0.55 and up to 10 a session, SPY never a pick, buy at 9:45 am and sell at 9:45 am one session later, 20% a position and 5 positions, the cost model and every trial 12 rail (10 orders a day, the 2% reserve, the 3% daily loss stop, the regime filter, the 40% sector cap, the 0.8 correlation limit, the close-based ATR exits, the 25% kill switch). No overlay, no broker-side stops.
- **The one change:** money not in a pick stays in cash. SPY is never bought or held.
- **Account:** $100,000, the big paper account.
- **Run:** once, on trial 12's windows (2023-01-01 to 2026-06-30), with trial 12's checks (trial 9's pass bar). One configuration, logged as one trial. Fewer than 30 trades is STARVED.
- **Reference:** trial 12's SPY core replayed at $100,000 beside it with the same code, so the only difference is where idle money sits. Not logged as a trial. Trial 12's own report ($100) is shown as recorded and never rerun.
- **In-sample.** Trial 12 already ran on this window, these same signals with idle money in cash included (at $100, `trial12:cash:h1`). A lead, not proof. The holdout was spent by trial 12 and is never read again. The real grade is the live big paper account.

**Result, 2026-10-29: FAIL** (registry `trial14:cash:h1:validation`; full report on the state branch, `shared/results/trial14-20261029/`). Test window, 2023-01-01 to 2026-06-30:

| | Trial 14 (cash) | Trial 12 at $100,000 (SPY core) | Trial 12 as recorded ($100) | SPY |
|---|---|---|---|---|
| Total return | +54.0% | +173.9% | +169.4% | +103.1% |
| Max drawdown | 9.3% | 14.9% | 14.9% | 18.8% |
| Sharpe | 1.26 | 1.68 | 1.66 | 1.42 |
| Closed trades | 197 | 194 | 193 | |
| Average share in cash | 95.5% | 1.8% | not recorded | 0% |

Checks: trial 14 passes drawdown, Sharpe and Sortino against SPY on 2025 to mid-2026 (1.29 against 1.04), the 25% drawdown cap, the trade count and the cost check. It fails Sharpe against SPY on 2023 to 2024 (1.37 against 1.82), the deflated Sharpe (0.183, needs 0.95) and Sharpe against MTUM (1.29 against 1.50). Trial 12 failed only the last two. Picks beat SPY after costs 54% of the time, as in trial 12.

In plain words: the picks alone made about half of what SPY made, with about half of SPY's worst drop, because the account sat in cash 95% of the time. Trial 12's lead over SPY came mostly from the SPY it held, plus the picks on top. The live account now shows the picks alone; on days with no pick it stays flat while SPY moves.

## The big paper account runs trial 14

Decided 2026-10-29 by the owner.

- **What.** `big_paper.strategy: trial14` and `big_paper.idle_money: cash`. Everything about trial 12 stays the same: the frozen model, the 0.55 line, the picks, the timing, the sizing, the rails, the kill switch and the risk caps. The shadow scoreboard and its shadow models are unchanged.
- **The switch.** The first 9:00 am plan after it holds the SPY left from trial 12's core as a sale (reason `idle_cash`), placed at 9:45 am alongside that day's picks. While `idle_money` is `cash`, the 9:45 am run has no SPY core and never buys SPY. SPY stays the benchmark line on the dashboard and in the 5:15 pm summary.
- **Why not stay on trial 12.** The owner wants the account's result to show the brain's picks only. Trial 14's result above, which fails, did not change that.
- **Unchanged.** The $100 account, the shadow scoreboard and shadow models, the kill switch, the risk caps, and trial 12's and trial 13's code and records.

## Every trial stops

Decided 2026-10-29 by the owner: "If I wanted to buy SPY, I would not need an app." All current trials stop before the 2026-10-30 9:00 am run; the owner's own trial comes next.

- **What.** `stop.usd100`, `stop.big_paper` and `stop.shadow` are `true`. The $100 account and the big paper account each sell everything they hold at their next 9:45 am run (2026-10-30) and buy nothing, then trade nothing. The shadow scoreboard scores, locks and grades nothing.
- **How.** The 9:45 am run takes the kill switch's flatten path (cancel every open order, sell every position at the broker), without turning the kill switch on. The $100 account's evening plan and morning sweep buy nothing and read no news; the big account's 9:00 am plan lists every position as a sale and reads nothing from the news brain.
- **Already done by hand.** The owner sold the big account's SPY on 2026-10-29 at about 3 pm New York time; that afternoon's dry picks run planned no orders.
- **Unchanged.** The kill switch, the risk caps, the keys, the workflows and the 8:15 am feed. Trials 12, 13 and 14 and their records stay as they are. The pre-registration to turn off the $100 account's SPY fallback (registry `fallback-off:preregistration`, spec `94fc7428e857a21c`) stays in the registry but was never applied; with the account stopped the fallback cannot buy anything.
- **Undo.** Set a `stop` value back to `false`, as its own recorded decision. `stop.usd100` was undone on 2026-11-03 ("The $100 account mirrors trial 15").

## Trial 15: the owner's brain, 5 picks a day

Decided 2026-10-29 by the owner. The rules are in the registry before any trial 15 code (registry `trial15:preregistration`, spec hash `557c95176a137379`, `stoa/newsbrain/trial15.py`, `spec()`; state branch commit 69dc0d2). In short: every trading day, the 5 stocks the brain is most sure of, bought at 9:45 am at equal weight with 2% kept in cash, sold at 9:45 am the next session. No SPY, no 0.55 line, no regime filter. The 25% kill switch and the price sanity check stay. The owner's target is that picks beat SPY after costs 75% of the time; it is reported every day and never used to tune anything.

**What stays stopped.** The $100 account (`stop.usd100`) and the old shadow scoreboard (`stop.shadow`). `stop.big_paper` is back to `false` and `big_paper.strategy` is `trial15`, so the big paper account's first trial 15 orders go in at 9:45 am on 2026-10-30.

**Calls made while building it (each its own line so it can be argued with):**

- **The brain on day one is trial 9's frozen model.** The new brain goes live only after it beats the frozen one on the pre-registered comparison and its live inputs run every morning. Until then the frozen model ranks the stocks.
- **Conviction is the score before calibration.** The frozen model's calibrated p has flat steps: on the 2026-10-28 dry run the top 4 stocks all had p 0.494435. Ranking on the classifier's own probability ranks the same way and breaks those ties; ties left after that go by symbol.
- **Funds are never picks.** A pick must be an operating company: it has an industry code (SIC) in the SEC map and that code is not a fund or trust (6221, 6722, 6726). SPY, QQQ, sector and country funds have no code and are skipped. A few real foreign companies with no code on file (TEVA was one on 2026-10-28) are skipped too; that is the cost of a simple rule.
- **A stock picked again is kept and resized,** not sold and bought back the same morning: topped up when it is $50 or more below its weight, trimmed when $50 or more above. Same exposure, half the trading cost. The risk engine knows these orders as `resize`.
- **Rails switched off for trial 15:** the sector cap, the 0.8 correlation limit, the 3% daily loss stop, the regime filter, the ATR exits and the earnings blackout. Each would change which 5 are held, and the owner asked for the top 5. Kept: the kill switch (everything sold at 25% below the high, nothing bought until reset by hand) and the price sanity check.
- **The price sanity check reads from 9:00 am, not the last close.** Each buy's reference price is the latest trade when the 9:00 am plan is made (pre-market when there is one). The check still refuses an order whose price moved more than 8% between the plan and 9:45 am. Measured from the last close instead, it would refuse nearly every small company that jumped on overnight news, which is what the pre-market hunter looks for.
- **"Beat SPY" is the shadow scoreboard's rule:** the pick's 9:45 am to 9:45 am return, minus SPY's over the same span, minus a round trip of slippage (by dollar volume) and the fee. Hit rate is the share of picks above zero; average edge is the mean of that number.
- **The 5:15 pm summary grades the picks bought the session before.** A pick bought at 9:45 am today is sold at 9:45 am tomorrow, so its result is not known at 5:15 pm today. The summary shows today's 5 from 9:45 am to the close (not final, no costs), then the session before's 5 graded in full, that day's hit rate and the running hit rate against 75%. Records: `state/big-paper/trial15/picks/<session>.json` (what each pick saw) and `trial15/days.jsonl` (the grades).

**The event reader (history).** `stoa/newsbrain/eventread.py`, `python -m stoa.newsbrain events`, running on the Dell GPU since 2026-10-29 4:14 pm.

- **Model:** Qwen2.5-1.5B-Instruct (Apache 2.0, pinned revision). It fits the Dell's 6 GB laptop GPU with room for a batch; larger open models do not fit in half precision. Never Claude on history.
- **Answers are picked, not written:** the model's next token is read only over the allowed letters, then the allowed signs, then the allowed sizes, so every label has the same shape and keeps its probabilities (direction = p(good) minus p(bad); size = expected size).
- **20 event types,** the owner's 10 plus analyst up and down split, buyback or dividend, product or partnership, layoffs or bankruptcy, insider or big holder trades, dividend cut, index change and "other". "Other" is the first choice and the prompt has 11 made-up examples; without them the small model called lifestyle stories lawsuits (tested on 2,000 items from 2024-03).
- **Only companies:** items whose company has an SEC filer behind it (1.68M of 1.82M article and company pairs); crypto, currencies and most funds are skipped.
- **The headline and 120 characters of summary.** The GPU tops out near 50 items a second, so text length sets the run time (about 10 hours for the decade).
- **Known limit:** an open model trained on text through about 2024 may know how some stories ended. The labels are what the text says; every outcome comes from prices. This is written into the registered spec.
- **The holdout months are read.** The holdout was spent by trial 12 and is never graded again; its news may train later refits, as the retrain-all did.

**More calls, 2026-10-29 evening:**

- **The event memory's sector is the SIC division** (10 broad groups such as manufacturing or finance), not the 2-digit major group the sector cap uses (about 70): 20 event types by 3 signs by 3 sizes by 70 groups leaves most cells empty. Its "event type" includes the sign (an FDA ruling for and against are kept apart). A cell needs about 50 past rows to count as much as its parent: n / (n + 50) of its own mean, the rest the type and sign's mean, which in turn leans on the overall mean the same way.
- **No peeking in the memory.** A session's memory reads only rows at least 2 sessions back, since a row's 1 session label ends at the next open, after 9:00 am. Tested (`tests/test_brain15.py`).
- **The ripple map types each 10-K mention by the closest cue word** (customer, supplier, competitor, other), from the 10-K text already pulled, with the top-1,500 dollar volume guard of trial 9's links and extra guards against common words that are also company names (target, southern, shell). 6,376 links between 905 filers and 427 named companies; spot checks found about 93% of customer links and 83% of supplier links right. A link lasts until the filer's next 10-K, at most 15 months. Only customer and supplier links feed the brain: the news direction at the company's customers and at its suppliers this session and the one before, and how such companies did the next session after that kind of partner news (memory, 2 sessions back).
- **The pre-market hunter's catch-up is measured from minute bars** for news landing between the close before and 9:00 am on small (bottom third by dollar volume that session) and thinly covered (at most 2 articles in the 60 sessions before) companies: 21,025 events, 2016-02 to 2026-06. Finding: about 95% (up moves) to 97% (down moves) of the move from the close before to the next 9:45 am sale is already done by 9:45 am, when the account buys; the median time to 80% of the day's move is 19 minutes after the open. Its input `pm_done` is that share for past events of the same type and sign.
- **The comparison's walk-forward fits without calibration.** Only the ranking matters for a top 5, and the classifier's own probability ranks; calibration would only add steps and ties. The frozen brain is ranked the same way (its probability before calibration), so both are judged alike.
- **The new brain is judged on trial 9's open-to-open label;** the live account trades 9:45 am to 9:45 am. That is the registered rule (the label the decade has); the live grade uses 9:45 am.
- **Baseline before any new input, 2023 to 2026-06-30, top 5 a day:** the frozen brain's picks beat SPY after costs 47.8% of the time (average edge +0.04% a pick, 874 days); any eligible stock did 43.2% (average -0.30%). The same 13 inputs refit every 63 sessions with recent rows weighted more did 46.8% (-0.04%). Recency weighting alone did not help.
- **The live local reader runs on the runner's CPU,** time-boxed (20 minutes at 8:15 am, 4 at 9:00 am), into `events/` in the private dataset beside the rolling state, never inside it, so trial 9's exact-match state is untouched. CPU and GPU labels agree: on 118 items the event types matched 100% and directions within 0.014. The model files are cached on the runner with FinBERT.
- **Claude's live reading is a recorded second opinion.** It reads the day's news behind the top 20 at 9:00 am with the existing analyst (model, prompt, schema, replay cache) and its reading is listed with the picks and graded nightly (`lessons.json`, "claude": did the sign of its reading match the result). It cannot change the picks: there is no history to test it on, since Claude is never run on old news. Spend: its own ledger in the shared state, counted by every other caller (`shadow.merged_view`), so the one $25 monthly cap covers all of them; at the cap it skips. It reads headlines only (the feed keeps no summaries).
- **The rule menu was checked against the decade once, up front,** for all four rules the lessons can turn into (skip a stock up over 5% the day before, skip a stock with no article, skip a round trip over 0.5%, skip the most volatile tenth), on the frozen brain's top 5 a day, 2016 to 2025 (the frozen brain was fit on 2016 to 2022, so those years are in-sample for it; the rule's effect is measured within the same brain). None passed: skip_volatile helped overall (+0.036% against +0.034% a pick) but in only 6 of 10 years; skip_jumps 4 of 10; need_news hurt overall (-0.004%); cost_cap changed nothing. Logged in the registry (`trial15:lesson:<rule>`, kind `lesson_check`) and `big-paper/trial15/rule_checks.json`. So no lesson can switch a rule on, however often its reason recurs, unless the menu or the check is changed as its own decision.
- **Reasons a pick lost, in order, the first that fits:** it beat SPY but not by its costs; bad news about it after the buy (the reader's labels); it had jumped more than 5% the day before; no news behind it; a loss inside its usual 20-day wobble; else a loss bigger than its wobble with no clear cause.
- **The nightly learner is the live brain's design** (today trial 9's 13 inputs) refit on every labelled row, recent rows weighted more. It runs after the 5:15 pm summary on the runner from the decade's rows (`learn/base.parquet`, 1,633,249 rows through 2026-10-27, built on the Dell from the retrain-all's rows) plus each morning's rows the picks job keeps. It shadows from the next morning; its top 5 are locked with a sha256 before 9:30 am and graded like the picks; it takes over after 20 graded sessions only if, over the last 20, its average edge is higher and its hit rate at least as high (`promoted.json`; delete it to roll back).
- **The decade's rows reach the private dataset only by the owner's hand.** The Dell has no Hugging Face login and the repository is public, so the rows cannot go anywhere public and cannot be uploaded from here. `scripts\push-learn-base.ps1` uploads them once with a write token typed at the prompt. Until then the learner waits and says so.

**The first day, 2026-10-30.** The 8:15 am feed (31 minutes; its reader spent its 20 minutes on the night's news), the 9:00 am picks (7 minutes, done 9:10) and the 9:45 am run all went as trial 15 on the frozen brain. Picks: MU, XP, CRWV, NBIS, CRM, each bought for $19,558.28 (equity x 0.98 / 5), all filled, nothing rejected, no SPY. All five had fallen 4.6% to 6.5% the day before. Claude read 26 items behind the top 20 for $0.003. The reader left 439 articles in its backlog at 9:00 am; they are labelled at the next run.

**The history reader finished** at 2:44 am on 2026-10-30: all 142 months, 1,680,374 labels, at 43 to 51 items a second on the Dell's GPU.

**Result of the registered comparison, 2026-10-30: the new brain does not go live.** Run once (registry `trial15:comparison`, kind backtest, its daily top 5 returns logged; report on the state branch `shared/results/trial15-20261030/comparison.json`). 2023-01-01 to 2026-06-30, 874 days, the same 656,489 eligible rows for both brains:

| | New brain (25 inputs, recent rows weighted more) | Frozen trial 9 brain |
|---|---|---|
| Picks beating SPY after costs | 47.4% | 47.8% |
| Average edge a pick | +0.007% | +0.045% |
| Days whose 5 together beat SPY | 49.9% | 49.1% |
| 2023 / 2024 / 2025 / 2026 hit rate | 46.8% / 47.1% / 46.5% / 51.0% | 48.9% / 47.5% / 45.8% / 50.0% |

The rule was a higher average edge and a hit rate at least as high; the new brain has neither, so the frozen brain stays and, as the owner asked, no live path for the new brain was built. Any stock picked at random did 43.2% (average edge -0.29%). The new brain's code, its rows and this run stay as they are; trying again with changes is a new trial.

**What the new pieces found over the decade** (descriptive, all labelled panel rows 2016 to mid-2026, next session open to open against SPY after costs):

- **The reader** called 78% of items "other" and 17% "earnings beat"; every other type is under 1%. The small model leans on "earnings beat" for many earnings stories, good or bad, so its types are rough. Its direction (good or bad) is the more useful part.
- **The event memory:** no kind of event beat SPY after costs on average the next session. The best was an analyst upgrade (-0.05% a row, 47.5% beat SPY); the worst were a lost contract (-0.57%) and a bad executive change (-0.52%). Next to the average row (-0.29%, 43.1%), the gaps are small, and costs eat what is there.
- **Ripples:** a company's customers having good or bad news made no difference to it the next session (-0.286% against -0.285%); suppliers' news a hair (-0.14% against -0.17%).
- **The pre-market hunter:** small, thinly covered companies with news before the open did worse than average (42.8% beat SPY, -0.47% a row), because about 95% of the move is done by 9:45 am and their trading costs are higher.

## The $100 account mirrors trial 15

Decided 2026-11-03 by the owner: the $100 account buys every day so it has a case study.

- **Undoing the stop.** `stop.usd100` goes back to `false`. That is this recorded decision, as "Every trial stops" requires. `stop.big_paper` and `stop.shadow` are unchanged.
- **What.** `usd100.strategy: mirror_trial15`. Every trading day at 9:45 am the $100 paper account sells what it still holds from the session before and buys the same 5 stocks the big paper account picked that morning (`big-paper/trial15/picks/<session>.json` on the state branch, fetched fresh right before it is read), at (equity x 0.98) / 5 each, as fractional dollar orders sized from its own equity. It holds them one session, 9:45 am to 9:45 am, like trial 15.
- **A stock picked again** is kept and resized to its weight, not sold and bought back: the risk engine refuses to buy back a stock sold the same morning. At $100 the big account's $50 resize step would never fire, so the mirror resizes whenever the difference is $1 or more (the smallest order Alpaca takes). The 5 end the morning at equal weight, give or take a dollar.
- **Rails, matching trial 15.** Kept: the 25% kill switch and the 8% price sanity check. The price check compares the 9:45 am price with the big account's 9:00 am price for the same stock, from its 9:00 am plan in `big-paper/plans/` (written in the same commit as the picks). A pick with no 9:00 am price is not bought, as in trial 15. Off for this account in this mode: the sector cap, the correlation limit, the 3% daily loss stop, the regime filter, the ATR exits, the broker-side stops, the earnings blackout and the SPY fallback. The max positions gate is raised to the 10 order a day cap so it never decides which picks are bought; the order cap stays. It never buys SPY. Nothing waits for Approve or Skip.
- **No picks, no buys.** If the picks file is missing, unreadable or for another day, the account buys nothing, keeps what it holds, logs the exact reason and sends one alert. If the big account picked nothing that day (its brain's data was not ready), the mirror does what the big account does: sells and stays in cash. Every session with no orders records its reason in the journal and on the dashboard.
- **Paper only.** Mirror mode refuses to run if `STOA_MODE` is live and says why. Going live is a separate decision.
- **A paper case study, not a trial.** Registered as `usd100:mirror_trial15` (kind `case_study`, entry a36310d4b433, spec hash 2e5e7e6002477ea9, state branch commit c83cc61; no returns, so it never counts in the trial penalty). It has no pass or fail line and nothing is tuned from it. The dashboard grades the picks it actually bought by trial 15's own rule (9:45 am to 9:45 am, against SPY, after costs) and shows its equity against SPY and against the big paper account.
- **Unchanged.** Trial 15, the big paper account, its keys, its picks, the learner, the feed, the shadow scoreboard settings. The v1 rules, their code and records stay in place and do not run in this mode; `usd100.strategy: rules` would bring them back, as its own decision.
- **First orders:** 9:45 am New York time on Wednesday 2026-11-04.

## Trial 16: the daily contract announcements

Decided 2026-11-12 by the owner: test whether a big Department of War contract award to a small public company, posted at 5 pm after the close, moves the stock the next day before the market prices it in. Prove or kill it with the honest grading harness; touch trial 15 only if it passes.

**Pre-registration** (registry `trial16:preregistration`, entry 19f14fb6483d, spec hash `0e9dbd07fae2fe16`, `stoa/contracts/trial16.py`, `spec()`; state branch 3ca05ae, written at 11:05 am New York time, before any 2023 to 2026 result was computed):

- **Universe.** Awards typed new, IDIQ (single award, its announced ceiling) or order, one awardee, matched to a public company that traded on the entry day, with a market value at the prior close. One row per company and announcement date, values summed.
- **Excluded.** Multiple-award contracts: the ceiling caps all the awardees' orders together and the split is settled by later competition, so dividing it equally would invent award sizes. Counted, not traded. Modifications and option exercises: their own group, reported beside the trial, never mixed in.
- **Known at** 5 pm New York time on the announcement date (the pages carry no time of their own). Entry at the open of the first session after the post; primary exit at that session's close; secondary holds to the close 1 and 5 sessions later (reported, not graded). SPY over the same span. Trial 15's costs: a round trip of slippage by 20 session dollar volume plus the 0.3 bps fee. Every SEC fact filed before the announcement date.
- **Signal.** Award value over market value at the prior close; a row trades at or above T. T chosen on 2016 to 2022 only from 0.1%, 0.25%, 0.5%, 1%, 2%, 5%: the best average net excess with at least 100 trades. Each grid point logged as a trial.
- **Test.** 2023-01-01 to 2026-06-30, once, T frozen. The holdout from 2026-07-01 stays sealed.
- **Pass.** Average net excess above zero, hit rate above 54%, deflated Sharpe at least 0.95 (every registry trial counted), at least 30 trades (else STARVED). Gate first: the shared known-answer harness and this grader's own three known-answer legs.
- **If it passes,** wire it into trial 15's 9:00 am picks. **If it fails,** record the numbers and wire nothing.

**The data, built for it** (all in the git-ignored `data/contracts/`; RUNBOOK section 13e):

- **Archive.** 2,674 daily pages, 2016-01-04 to 2026-11-10, from war.gov only, one request a second, 2,946 requests, never refused. A bare user agent got a 403; the crawler convention `Mozilla/5.0 (compatible; StoaResearch/1.0)` names itself and was let in, and robots.txt allows the listing and the articles. 68 trading days have no page: federal holidays the market kept open, the January 2016 blizzard, inaugurations and the 2018 and 2019 shutdowns.
- **Parse, by rules only.** 52,879 award rows from 2,670 pages (two days had no contracts, one page was only an update, one was not a contracts page). New money 21,715 (12,672 definitive contracts, 6,383 single-award IDIQs, 2,660 orders), multiple awards 16,088, modifications 10,230 and option exercises 4,846. No local model was needed to break ties; no hosted model read a historical page.
- **Rows by year and type:**

| Year | New | IDIQ | Order | Multiple award | Modification | Option | All |
|---|---|---|---|---|---|---|---|
| 2016 | 1,104 | 513 | 255 | 1,170 | 973 | 459 | 4,474 |
| 2017 | 1,117 | 555 | 257 | 1,298 | 982 | 438 | 4,648 |
| 2018 | 1,302 | 610 | 308 | 1,633 | 1,003 | 471 | 5,327 |
| 2019 | 1,340 | 659 | 274 | 1,192 | 989 | 485 | 4,939 |
| 2020 | 1,316 | 696 | 280 | 1,646 | 1,011 | 505 | 5,454 |
| 2021 | 1,109 | 641 | 233 | 1,811 | 839 | 559 | 5,192 |
| 2022 | 1,038 | 510 | 251 | 1,369 | 953 | 526 | 4,647 |
| 2023 | 1,197 | 470 | 199 | 1,236 | 1,016 | 445 | 4,563 |
| 2024 | 1,188 | 524 | 212 | 1,583 | 927 | 408 | 4,842 |
| 2025 | 987 | 547 | 182 | 1,460 | 858 | 316 | 4,350 |
| 2026 (to Nov. 10) | 974 | 658 | 209 | 1,690 | 678 | 234 | 4,443 |

- **Hand checks of the parser against the page, 3 rounds of 30 random rows.** Round 1: company, city, state, value, contract number and small-business mark right on all 30; 3 type labels and 1 awardee count wrong. Round 2: 29 of 30 right on place and value (a fuel list with an amount per awardee garbled one name); 4 type labels wrong, 3 of them putting a new task order or an undefinitized contract among the modifications. Round 3, on the fixed parser: 26 of 30 fully right; 2 type labels, 1 solicitation number taken for the contract number, and 1 contract number the page itself misprints. Each rule was fixed and tested (`tests/test_contracts.py::test_hand_check_fixes_of_2026_11_12`); rounds 2 and 3 now read 59 of 60 right, the last one the page's misprint.
- **Tickers, point in time.** 13,205 rows (25.0%) map to 341 companies: new money 25.0%, modifications 41.6%, multiple awards 9.4%. Dropped: 39,005 unmatched (private, foreign, or a company with no prices on disk), 488 whose company was not filing reports then, 168 with no bar on the entry day, 13 ambiguous. Small-business awardees almost never match (1.4%). Names come from EDGAR's own name history; subsidiaries from 10-K exhibits 21 and 22: 4,685 lists found by EDGAR full-text search for the 8,973 names not placed or placed only by a shortened name, plus every list of the 429 most traded companies. A shortened name stops at two words: one word found namesakes (Boeing's Tapestry Solutions and Tapestry, Inc.; Universal, Cherokee, Rafael).
- **Hand check of 50 random matches:** 49 right, 1 wrong (2%: "Rogers, Lovelock & Fritz Inc.", architects, to Rogers Corp. by the word before the comma; the rule was fixed). Also right: Metro Machine to General Dynamics, U.S. Oil and Refining to Par Pacific, L3 Technologies after 2019 to L3Harris, Rockwell Collins in 2021 to RTX. A further 20 random small-company matches were all right.
- **Known gap: delisted companies with no prices on disk** stay out, though they were public: L3 Technologies, Rockwell Collins (before 2018), Orbital ATK, Aerojet Rocketdyne, Kaman, Cubic (before 2021), Great Lakes Dredge & Dock. Delisted companies with prices on disk stay in (Raytheon Co., Engility, ManTech, Esterline).
- **Market value from adjusted bars.** The daily bars are adjusted for later splits and dividends, and SEC share counts are as filed, so price times shares understated companies that later split (a bias toward future winners). Fixed before the test, from SEC data on disk: splits from the SEC's own restated share counts, dividends from reported dividends per share (`split_factor`, `dividend_adjustment`). Checked: Tetra Tech $162 in December 2021 (not $32), Apple $173 in June 2019, Nvidia $227 in March 2023, Leidos $45 in February 2016. Spin-offs are not undone (AT&T before 2022 reads about 20% low; a large company either way).

**Result, 2026-11-12: FAIL** (registry `trial16:contracts:test`, entry 15a5f6d06990; tuning entries `trial16:tune:T=...`; summary on the state branch, `shared/results/trial16-20261112/summary.json`, commit eed66dd).

Gates passed. The shared harness rerun matched the run released on 2026-10-27 to the last digit on the index leg (the same Sharpe rule failing as then, its return within costs of the known answer) and to about nine decimals on the cheater and random legs. This grader's own legs were honest on both windows: SPY as every pick lost exactly its costs, the cheater passed every check, random stock days landed within 3 standard errors of the average stock day.

Tuning, 2016 to 2022, open to close against SPY after costs. Every threshold lost, and bigger awards relative to the company lost more:

| T (award / market value) | Trades | Beat SPY | Average a trade |
|---|---|---|---|
| 0.1% (chosen) | 1,722 | 41.3% | -0.23% |
| 0.25% | 1,198 | 40.2% | -0.27% |
| 0.5% | 822 | 38.7% | -0.34% |
| 1% | 529 | 37.6% | -0.42% |
| 2% | 341 | 34.3% | -0.54% |
| 5% | 183 | 34.4% | -0.61% |

Test, 2023-01-01 to 2026-06-30, T = 0.1%: 680 trades on 441 days. **42.2% beat SPY after costs (needs above 54%); average -0.08% a trade (needs above zero); deflated Sharpe 0.000 over 36 trials (needs 0.95).** Before costs the stocks rose +0.20% open to close against SPY's +0.05%; the round trip cost about 0.23%. Held 1 session longer: 44.7%, +0.02%; held 5: 47.5%, +0.21% (not graded). By year: 2023 42.7% (-0.17%), 2024 34.4% (-0.30%), 2025 45.0% (-0.11%), first half of 2026 50.9% (+0.52%).

**How much moves before Stoa can buy.** For the 677 test trades with minute bars, the stock's average move from the 4 pm close before the post to the next close was +0.35%: +0.14% in the overnight gap (41%) and +0.05% from 9:30 to 9:45 am, so 54% is done by 9:45 am. Over every new award in the window, 58% is done by 9:45 am. Bought at 9:45 am instead of the open: 40.2% beat SPY, -0.11% a trade.

**By bucket, every eligible row in the test window (not only those over T):**

| | Trades | Beat SPY | Average |
|---|---|---|---|
| New awards, all | 1,298 | 42.5% | -0.15% |
| Award under 0.1% of market value | 618 | 42.9% | -0.23% |
| 0.1% to 0.5% | 336 | 43.2% | -0.09% |
| 0.5% to 2% | 213 | 40.4% | -0.07% |
| 2% to 5% | 66 | 36.4% | -0.50% |
| 5% or more | 65 | 49.2% | +0.37% |
| Small companies (under $2B) | 67 | 37.3% | -0.22% |
| Mid ($2B to $10B) | 208 | 39.9% | -0.08% |
| Large (over $10B) | 1,023 | 43.4% | -0.16% |
| Modifications and options, all | 1,470 | 42.2% | -0.19% |

The only positive bucket, awards of 5% or more of the company, was the worst of the tuning grid in 2016 to 2022 (-0.61%) and beat SPY less than half the time here: noise, not a lead. Small companies rose +0.53% before costs on average in the test window but paid more than that to trade.

**In plain words.** The announcements are public and the move, such as it is, mostly happens overnight and in the first minutes; what is left after 9:30 or 9:45 am does not pay a small company's trading costs. Nothing is wired into trial 15: no nightly scrape, no feed input, no dashboard card. The code and the data stay for reuse; trying again with changes is a new trial.

## The $100 account's close equity

Found 2026-11-12. The dashboard showed $100.22 for the $100 account, the 2026-11-11 decision line showed $98.52 at 9:45 am, and "-1.0% since the mirror began" seemed to match neither.

- **Which number was wrong: the $100.22.** The 9:45 am lines are Alpaca's live equity at the run and agree, day after day, with the account rebuilt from its own fills (within a few cents). The close equity is written by the 5:15 pm DECIDE, which marks each holding at the session's official close, but it fetched closes only for the watchlist; every mirror pick is off the watchlist, so every holding fell through to Alpaca's latest trade at 5:15 pm, an after-hours print. Marked at the official 4 pm closes, the account was worth about $100.41 on 2026-11-11 (cash $21.23 plus four picks), not $100.22; on 2026-11-05 the gap was largest, $84.03 recorded against $85.44.
- **The percent was not a third number.** "Since the mirror began" is that same close equity against the close of 2026-11-03 ($101.27, all cash): 100.22 / 101.27 - 1 = -1.0%. It inherited the after-hours mark; by official closes it was -0.85%. The 9:45 am line is a different moment of the next day, so it never matches the close.
- **Fix.** DECIDE fetches the session's official close for every held symbol not on the watchlist (`jobs.held_closes`) and marks the close equity, the high-water mark and `holdings_at_close` with it (before, a holding with no bar was also written into `holdings_at_close` at its entry price). A symbol with no bar still falls back to the broker's mark. The dashboard tile now says which close it is ("Equity at the 2026-11-11 close"). Test: `tests/test_mirror.py::test_the_close_marks_picks_off_the_watchlist_at_the_official_close`.
- **History is not rewritten.** The track days 2026-11-04 to 2026-11-11 on the state branch keep the after-hours marks they were recorded with; days from 2026-11-12 on use official closes. Rebuilt from fills at official closes: 11-04 $98.01, 11-05 $85.44, 11-06 $92.09, 11-09 $101.11, 11-10 $96.46, 11-11 $100.41 (Yahoo daily closes, read once for this check).

## Trials 17 and 20 read the spent holdout months

Decided by the owner 2026-11-19, before trial 20 or 17a ran.

**The decision.** Trial 12 spent the 2026-07-01 to 2026-10-23 holdout on 2026-10-27. For trials that never touched it, those months are ordinary out-of-sample history. Trial 17 (17a and 17b) and trial 20 (trial 18's rules) may read them; both windows run to 2026-11-13, the latest close when they were registered.

**Why.** The holdout was kept to give the news brain one clean, unseen test. That test was used once, by trial 12, as pre-registered. Trials 17 and 20 are new ideas (filing text changes, weekly EIA reports) that were never fit, tuned or looked at on those months, so the months tell them nothing they have already seen; leaving out four of the most recent months would only shorten their out-of-sample record.

**The wall stays.** `stoa/newsbrain/sealed.py` keeps the news brain's loaders (minute bars, 9:45 am prices, news, filings) off those months for every news brain model, unchanged. Trials 17 and 20 do not lift it or call around it: they read through their own paths. Trial 17 reads daily bars and its own EDGAR pull, which never went through the news brain's loaders. Trial 20 reads the same compacted minute files through its own reader in `stoa/commod/run18.py`, and a test holds that the news brain's reader still refuses a holdout day. The exemption is written into both specs.

**Trials 18 and 19, void.** Trial 18 (pre-registered 2026-11-19) crashed before any result: the EIA API returns history back to 1982 and the trade functions looked those reports up in the trading calendar, which starts in 2015; fixed so reports before the window only feed the averages and the scaling (a test pins it). Trial 19, the same rules, crashed before any result: its 18b minute bars for July 2026 went through the news brain's wall, which refused them. No trade, return or grade came out of either; both are void in the registry with their reasons, and trial 20 runs the same rules once.

## Trial 20: the EIA weekly reports, graded

Run once 2026-11-19 as pre-registered (trial 18's rules; specs b11b7f658189d4c8 and 3963a636b6dd6943, stoa-state 32fd2a5; graded entries 2337129b38cd and 14e649eb4e71, stoa-state 94c2bfe). The known-answer harness passed first. Window 2016-01-04 to 2026-11-13, $100,000 in two sleeves (UNG for gas, USO for oil), against holding both funds (-13.4%; UNG alone -92.6%, USO +65.7%). Both fail.

| | 20a: next open, hold | 20b: 10:35 am to the close | Holding both |
|---|---|---|---|
| Total return | -59.8% | -24.1% | -13.4% |
| Sharpe | -0.54 | -0.70 | 0.14 |
| Max drawdown | 63.6% | 26.6% | 74.9% |
| Trades | 181 | 160 | |
| Made money after costs | 47.0% | 38.1% | |
| Average trade after costs | -0.78% | -0.35% | |
| Deflated Sharpe | 0.000 | 0.000 | |
| Tune windows beaten | 0 of 3 | 0 of 3 | |

Each passes only drawdown against holding both funds (it holds the funds a third and a twentieth of the time) and the trade count; it fails Sharpe, Sortino, beating cash, the deflated Sharpe, the 25% drawdown cap, the tune windows, the 54% hit rate and the average trade. Both fuels lose on their own (20a: gas -1.06% a trade, oil -0.63%; 20b: gas -0.25%, oil -0.40%). Diagnostics, not graded: BOIL on bullish gas surprises -0.76% a trade over 56, KOLD on bearish ones +0.30% over 32 (median -0.37%).

**In plain words.** A bigger draw than the rebuilt 5-year average does not lead UNG or USO higher, not the next morning and not from 10:35 am on the day; by 10:35 am the report has been out five minutes and what is left does not pay the spread. Nothing is wired into Stoa. Trying again with changes is a new trial.

## Big paper's Linux runs pinned to ubuntu-24.04 (2026-11-30)

GitHub moved ubuntu-latest to Ubuntu 26.04, which has no Python 3.12.10 build, so every big paper run on Linux (EXECUTE, SUMMARY, scoreboard, nightly learning) failed at Set up Python from at least 2026-11-26. The Linux side of bigpaper.yml now runs on ubuntu-24.04, so both sides keep 3.12.10 as the rolling state was built with. Windows runs are unchanged.

## Trial 21: the same brain, spread out

Decided 2026-12-30 by the owner, after the big paper account lost six days in a row. Rules: `stoa/newsbrain/trial21.py`, `spec()`, spec hash `712a18c91e04938c`, registry `trial21:preregistration`. The 9:00 am picks run writes them to the registry before the first trial 21 order, once (`python -m stoa.newsbrain preregister21` does the same by hand).

**Why.** Through the 2026-12-29 close trial 15 held about 20% of the account in each of 5 stocks. Of its 155 graded picks, 98 were Information Technology, and on 16 of 31 graded days at least 4 of the 5 came from one sector. 86 of the 155 beat SPY after costs (55.5%): average edge +0.35% a pick, average win +3.69%, average loss -3.80%. The day's 5 together swung 3.94% a day against SPY after costs (standard deviation over the 31 days). The account closed at $104,257.95, 10.5% under its 2026-12-18 high of $116,524.30. An edge that small cannot be told from luck through swings that large, and five stocks from one theme make the swings.

**What changes.** `big_paper.strategy: trial21`. Every trading day the 9:00 am job ranks every stock the brain scores, as before, walks down that ranking and takes a stock unless 4 already taken share its sector, until it has 20. At 9:45 am what is held and not picked is sold and the 20 are bought at (equity x 0.98) / 20 each, so 2% stays in cash. A stock picked again is kept and resized. A stock's sector is the one in `stoa/reference` (11 sectors), else the sector of its SEC industry code, else Unknown, which is capped at 4 like any sector. The account's position limit is 20 and its order limit 40 a day, so neither decides which picks are held.

**What does not change.** The brain: its model, its nightly learner and takeover rule, its nightly review and rules, its reader and Claude's second reading, all as registered for trial 15 (spec `557c95176a137379`). Nothing is retrained or tuned. The rails are trial 15's: the 25% kill switch and the price sanity check stay; the regime filter, the correlation limit, the daily loss stop and the stops stay off. Trial 15's top 5 is still listed, locked and graded every day in `big-paper/trial15/`, and the $100 account still mirrors it; each pick's 9:00 am price is now kept beside the pick, because the big account's plan no longer lists every one of the top 5.

**The line, read once.** Each pick is graded as in trial 15 (9:45 am to 9:45 am against SPY after costs). A list's edge for a day is the mean over its graded picks; its swing is the standard deviation of that daily edge. On the first 20 sessions graded for both lists, the spread stays if its swing is smaller than the top 5's and its average daily edge divided by its swing is at least the top 5's. Otherwise `big_paper.strategy` goes back to `trial15`, as its own recorded decision. The 5:15 pm summary and the dashboard show both lists every day and the outcome on the day the 20th session is graded.

**What this cannot show.** Twenty sessions cannot say whether the brain has an edge; the line only decides which of the two lists the paper account follows. No top 20 list was graded before the rules were written: 20 and 4 were set from the concentration above, not from any result.

**Records.** `big-paper/trial21/picks/<session>.json` (the 20, each with its sector and what it saw) and `big-paper/trial21/days.jsonl` (grades) on the state branch, beside trial 15's.

**Undo.** `big_paper.strategy: trial15` puts the account back on the top 5 at its next 9:00 am run, as its own recorded decision. Nothing of trial 15's was removed.
