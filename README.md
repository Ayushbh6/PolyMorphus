# Polymarket research
GOTCHA!

## Objective
Test whether high-implied-probability outcomes (favorites, e.g. `>= 0.90`) are systematically mispriced versus realized outcomes (favorite/longshot bias hypothesis).

## Current Status (What Is Already Built)
- Python project scaffold + reproducible environment
- Public Polymarket API integration (Gamma + CLOB access paths)
- Production snapshot pipeline (`src/daily_snapshot.py`) writing Parquet-first datasets
- Signal extraction pipeline (`src/extract_candidates.py`) for threshold/day-window strategies
- Demo notebook (`analysis/polymarket_backtest_demo.ipynb`) for EDA and workflow demonstration
- Git repository initialized and collaboration-ready

## Important PIT (Point-in-Time) Note
For research-quality backtests, the reliable approach is forward snapshot collection.

- We can query live implied probabilities from API now.
- Reconstructing exact historical full-market snapshots later is not reliably guaranteed.
- Operational reliability (automation + monitoring) is therefore core to research quality.

## Next steps one could tackle

- Implement LLM scoring pipeline onto daily shapshots to assess bias and tail risk (see further for more details for template suggestion)
- Automate daily snapshot generation/storage (Windows task sheduler? Server??? (prolly not))
- add top X comments from the markets for later sentiment analysis
- Write code aggregates all daily snapshot -> merge with resolved markets -> we have comparison possible of implied vs realized probabilites (and a target for a machine learning algo)
- build backtest engine
- Websearch considerations: Do we allow the LLM to do websearch to better forecast probabilities? if so, under all conditions, for all bets? How can we maximise predictive power but also save tokens? Maybe we can force the gpt only to make websearch when it is uncertain?



## Project Structure
- `src/api_client.py` — API wrapper helpers
- `src/daily_snapshot.py` — market snapshot collection job
- `src/extract_candidates.py` — strategy candidate extraction from snapshots
- `src/analysis.py` — analysis helpers (placeholder)
- `analysis/polymarket_backtest_demo.ipynb` — notebook walkthrough
- `data/snapshots/` — raw PIT snapshots
- `data/signals/` — filtered strategy candidate datasets

## Setup
1. Create and activate virtual environment
2. Install dependencies from `requirements.txt`
3. Optional: copy `.env.example` to `.env` for custom base URLs

## Runbook (Daily)
### 1) Capture snapshot (Parquet default)
```powershell
C:/myPython/Polymarket/venv/Scripts/python.exe -m src.daily_snapshot --timezone Europe/Paris
```

### 2) Extract strategy candidates (`>=90%`, `<=30 days`)
```powershell
C:/myPython/Polymarket/venv/Scripts/python.exe -m src.extract_candidates --threshold 0.90 --max-days 30
```

Optional: add `--write-csv` to either command.

## Main Outputs
- `data/snapshots/snapshot_YYYYMMDD_HHMM_Europe-Paris.parquet`
- `data/signals/candidates_90pct_30d.parquet`
- `data/signals/candidates_90pct_30d_first_hit.parquet`

## Feature Library (Meaning + Why It Can Be Predictive)

### Core Target/Timing Features
- `implied_probability`: market-implied outcome probability; baseline predictor and calibration anchor.
- `days_to_resolution`: time remaining until resolution; mispricing often changes with horizon.
- `snapshot_ts_utc`, `snapshot_date`, `snapshot_tz`: PIT reference for all features; required for leakage-safe modeling.

### Outcome Mapping / Keys
- `condition_id`, `market_id`, `token_id`, `outcome`: join keys for outcome-level modeling and later label attachment.
- `question_id`, `market_slug`, `ticker`: stable identifiers and dedup controls across snapshots.

### Market Type / Domain Features
- `category`, `subcategory`, `market_type`: primary topic regime (sports, politics, crypto, etc.); bias may differ by domain.
- `event_subcategory`, `event_country_name`, `event_election_type`: richer segmentation of market context.

### Price & Microstructure Features
- `best_bid`, `best_ask`, `spread`: order-book state and frictions; larger spreads can indicate lower efficiency.
- `last_trade_price`: most recent execution price; captures current consensus shift.
- `one_hour_price_change`, `one_day_price_change`, `one_week_price_change`, `one_month_price_change`, `one_year_price_change`: momentum/reversal signals.

### Volume / Liquidity / Attention Features
- `volume`, `volume_num`, `volume_24hr`, `volume_1wk`, `volume_1mo`, `volume_1yr`: participation intensity and information flow proxies.
- `volume_24hr_clob`, `volume_1wk_clob`, `volume_1mo_clob`, `volume_1yr_clob`, `volume_clob`: CLOB-specific activity, useful for microstructure-driven strategies.
- `liquidity`, `liquidity_num`, `liquidity_clob`, `open_interest`: depth and crowd commitment; often linked to calibration quality.
- `event_volume`, `event_volume_24hr`, `event_volume_1wk`, `event_volume_1mo`, `event_volume_1yr`: event-level market-wide activity context.
- `event_liquidity`, `event_liquidity_clob`, `event_open_interest`: event-level depth/open-interest regime.
- `event_comment_count`: discussion/attention proxy.

### Incentive / Fee / Structure Features
- `fees_enabled`, `fee_type`, `rewards_min_size`, `rewards_max_spread`: fee/reward settings can alter execution behavior.
- `clob_rewards_json`, `holding_rewards_enabled`: incentive programs can skew flow and temporary prices.
- `enable_order_book`, `event_enable_order_book`: market mechanism flag (order-book effects).

### Risk / Resolution / Mechanism Features
- `neg_risk`, `neg_risk_market_id`, `neg_risk_other`: structural market mechanics that can alter pricing relations.
- `event_neg_risk`, `event_neg_risk_augmented`, `event_neg_risk_market_id`, `event_enable_neg_risk`: event-level negative-risk context.
- `custom_liveness`: timing/resolution window customization; can affect end-game behavior.
- `resolution_source`, `event_resolution_source`: source reliability and latency differences can affect pricing confidence.
- `uma_resolution_statuses_json`, `uma_bond`, `uma_reward`: dispute/resolution process parameters relevant near close.

### Lifecycle / Quality / Regime Features
- `active`, `closed`, `accepting_orders`: current tradability state.
- `approved`, `restricted`, `archived`, `featured`, `manual_activation`, `ready`, `funded`: listing quality/visibility and access regime flags.
- `new`: newly listed market flag; new listings often have different calibration/liquidity behavior.
- `created_at`, `updated_at`, `accepting_orders_timestamp`: age and maintenance state.
- `start_date_iso`, `end_date_iso`, `game_start_time`: lifecycle timing anchors.
- `event_active`, `event_closed`, `event_archived`, `event_featured`, `event_featured_order`, `event_new`, `event_restricted`: event-level lifecycle/visibility regime.
- `event_start_date`, `event_end_date`, `event_start_time`, `event_event_date`: event timing context.

### Text / Context Features
- `question`, `description`, `outcomes_json`, `outcome_prices_json`: semantic context and outcome framing (useful for NLP features).
- `event_title`, `event_slug`, `event_ticker`, `event_series_slug`, `event_series_json`: broader event identity and hierarchy context.

## Suggested Evaluation Metrics
- Calibration curve and reliability by probability bins
- Brier score
- Mean edge: `realized_rate - implied_probability`
- Subgroup calibration by category / time-to-resolution / liquidity regime

## LLM Scoring Roadmap (Proposed)

### Current Plan
For daily candidates (`implied_probability >= 0.90`), run an LLM scoring layer that produces two independent outputs:

1. `bias_score` (pricing signal)
	- Goal: estimate mispricing direction and magnitude
	- Concept: `bias_score = true_probability_estimate - market_probability`

2. `rail_risk_score` (settlement/structure risk)
	- Goal: estimate risk from ambiguity, oracle dependencies, or resolution fragility
	- Not an outcome probability

Final ranking is computed downstream:

`adjusted_score = bias_score - (penalty_weight * rail_risk_score)`

### Team Opinion and Recommendations
- Keep `bias_score` and `rail_risk_score` separate inside the model
- Use strict structured JSON outputs and schema validation (no free-form production outputs).
- Validate with forward PIT data only and strict time-based splits.

### LLM Re-Scoring Policy (Approved)
To control cost and improve consistency, do **not** re-run the LLM for unchanged markets every day.

Re-score a market only when one of these triggers occurs:

1. Probability moved materially
	- Example threshold: `abs(new_implied_probability - last_scored_probability) >= 0.01` (or `0.02`)
2. Time-to-resolution crossed a regime boundary
	- Example boundaries: `30d`, `14d`, `7d`, `3d`, `1d`
3. Market text/rules changed
	- Re-score if hash of `question + description + resolution_source (+ outcomes)` changed

If no trigger fires:
- Reuse previous scores
- Mark record as `carried_forward=true`
- Keep full audit trail (`score_source=carry_forward`, `previous_score_timestamp`, `trigger_flags`)

Note: periodic forced re-scoring cadence is intentionally excluded.

### Suggested Rail Risk Prompt Template
just an idea: Use this template for production scoring (structured JSON output only).

System prompt:

```text
You are a market-structure risk analyst.
Task: score settlement/rail risk only (not outcome probability, not expected return).
Return strict JSON only, matching schema.
Be conservative: unclear resolution mechanics increase risk.
```

User prompt template:

```text
Evaluate rail risk for this market.

Market:
- title: {title}
- description: {description}
- resolution_source: {resolution_source}
- rules_text: {rules_text}
- category: {category}
- subcategory: {subcategory}
- time_to_expiry_days: {days_to_expiry}

Scoring rubric (0 to 1):
- 0.00-0.20: very clear, objective, measurable, public source
- 0.21-0.40: mostly clear, small ambiguity
- 0.41-0.60: meaningful ambiguity/dependency
- 0.61-0.80: high fragility, unclear definitions/oracles
- 0.81-1.00: severe settlement uncertainty/dispute risk

Risk flags allowed:
["ambiguous_wording","oracle_dependency","conditional_resolution","missing_definition","admin_discretion","other"]

Return JSON:
{
	"rail_risk_score": float,
	"confidence": float,
	"risk_flags": [string],
	"reasoning_summary": string
}
```

Recommended post-processing:
- Validate schema and numeric bounds (`rail_risk_score` and `confidence` in `[0,1]`)
- If invalid JSON, retry once with repair instruction
- Persist `model_version`, `prompt_version`, `input_hash`, `timestamp_utc`

### Suggested Bias Prompt Template 
This is a practical way to reduce anchoring bias in the model.

Idea: run **two passes** per market.

1. **Blind pass**: do not show market probability
2. **Anchored pass**: show market probability

Then combine both outputs.

#### Pass A — Blind (no market probability shown)

System prompt:

```text
You are a skeptical prediction-market analyst.
Task: estimate the true probability of the specified outcome using only text/rules/context.
Do not give trading advice.
Return strict JSON only.
Be conservative and penalize vague wording, conditionality, and narrative hype.
```

User prompt template:

```text
Estimate the true probability for this exact outcome.

Market data:
- title: {title}
- description: {description}
- resolution_rules: {rules_text}
- category: {category}
- subcategory: {subcategory}
- time_to_expiry_days: {days_to_expiry}
- outcome_label: {outcome_label}

Return JSON:
{
	"true_probability_estimate": float,
	"confidence": float,
	"reasoning_summary": string,
	"key_assumptions": [string]
}
```

#### Pass B — Anchored (market probability shown)
Use the same prompt as Pass A, but add:

```text
Current market implied probability for this outcome: {market_probability}
Use this as one input, but do not assume it is correct.
```

Return the same JSON schema.

#### Combine Rule (Simple)
Let:
- `p_blind`, `c_blind` = probability/confidence from blind pass
- `p_anchor`, `c_anchor` = probability/confidence from anchored pass
- `p_market` = market implied probability

Compute:

1. Combined probability:
`p_combined = 0.6 * p_blind + 0.4 * p_anchor`

2. Disagreement:
`disagreement = abs(p_blind - p_anchor)`

3. Raw confidence:
`c_raw = 0.5 * c_blind + 0.5 * c_anchor`

4. Confidence penalty:
`c_final = max(0, c_raw - 1.0 * disagreement)`

5. Bias score:
`bias_score = p_combined - p_market`

6. Optional safer score for ranking:
`bias_effective = bias_score * c_final`

Why this helps:
- Blind pass reduces price anchoring.
- Anchored pass still uses market information.
- If the two passes disagree strongly, confidence is reduced automatically.


