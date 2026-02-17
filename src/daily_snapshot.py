from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

from src.api_client import PolymarketClient


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_json_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _safe_json_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_snapshot_rows(markets: List[Dict[str, Any]], as_of_utc: datetime, timezone_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for market in markets:
        end_date_raw = market.get("endDate") or market.get("endDateIso")
        if not end_date_raw:
            continue

        event = (market.get("events") or [None])[0]

        try:
            end_date_utc = datetime.fromisoformat(end_date_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue

        days_to_resolution = (end_date_utc - as_of_utc).total_seconds() / 86400

        outcomes = _safe_json_list(market.get("outcomes"))
        outcome_prices = _safe_json_list(market.get("outcomePrices"))
        token_ids = _safe_json_list(market.get("clobTokenIds"))

        token_count = min(len(outcomes), len(outcome_prices))
        if token_count == 0:
            continue

        for index in range(token_count):
            implied_probability = _safe_float(outcome_prices[index])
            if implied_probability is None:
                continue

            rows.append(
                {
                    "snapshot_ts_utc": as_of_utc.isoformat(),
                    "snapshot_date": as_of_utc.date().isoformat(),
                    "snapshot_tz": timezone_name,
                    "market_id": market.get("id"),
                    "condition_id": market.get("conditionId"),
                    "question": market.get("question"),
                    "description": market.get("description"),
                    "resolution_source": market.get("resolutionSource"),
                    "category": market.get("category"),
                    "subcategory": market.get("subcategory"),
                    "market_type": market.get("marketType"),
                    "market_slug": market.get("slug"),
                    "ticker": market.get("ticker"),
                    "question_id": market.get("questionID"),
                    "new": bool(market.get("new", False)),
                    "token_id": token_ids[index] if index < len(token_ids) else None,
                    "outcome": outcomes[index],
                    "outcomes_json": json.dumps(outcomes, ensure_ascii=False),
                    "outcome_prices_json": json.dumps(outcome_prices, ensure_ascii=False),
                    "implied_probability": implied_probability,
                    "enable_order_book": bool(market.get("enableOrderBook", False)),
                    "order_min_size": _safe_float(market.get("orderMinSize")),
                    "order_price_min_tick_size": _safe_float(market.get("orderPriceMinTickSize")),
                    "rfq_enabled": bool(market.get("rfqEnabled", False)),
                    "best_bid": _safe_float(market.get("bestBid")),
                    "best_ask": _safe_float(market.get("bestAsk")),
                    "spread": _safe_float(market.get("spread")),
                    "last_trade_price": _safe_float(market.get("lastTradePrice")),
                    "one_day_price_change": _safe_float(market.get("oneDayPriceChange")),
                    "one_hour_price_change": _safe_float(market.get("oneHourPriceChange")),
                    "one_week_price_change": _safe_float(market.get("oneWeekPriceChange")),
                    "one_month_price_change": _safe_float(market.get("oneMonthPriceChange")),
                    "one_year_price_change": _safe_float(market.get("oneYearPriceChange")),
                    "game_start_time": market.get("gameStartTime"),
                    "volume": _safe_float(market.get("volume")),
                    "volume_num": _safe_float(market.get("volumeNum")),
                    "volume_24hr": _safe_float(market.get("volume24hr")),
                    "volume_24hr_clob": _safe_float(market.get("volume24hrClob")),
                    "volume_1wk": _safe_float(market.get("volume1wk")),
                    "volume_1mo": _safe_float(market.get("volume1mo")),
                    "volume_1yr": _safe_float(market.get("volume1yr")),
                    "volume_1wk_clob": _safe_float(market.get("volume1wkClob")),
                    "volume_1mo_clob": _safe_float(market.get("volume1moClob")),
                    "volume_1yr_clob": _safe_float(market.get("volume1yrClob")),
                    "volume_clob": _safe_float(market.get("volumeClob")),
                    "liquidity": _safe_float(market.get("liquidity")),
                    "liquidity_num": _safe_float(market.get("liquidityNum")),
                    "liquidity_clob": _safe_float(market.get("liquidityClob")),
                    "open_interest": _safe_float(market.get("openInterest")),
                    "fee_type": market.get("feeType"),
                    "fees_enabled": bool(market.get("feesEnabled", False)),
                    "clob_rewards_json": _safe_json_str(market.get("clobRewards")),
                    "holding_rewards_enabled": bool(market.get("holdingRewardsEnabled", False)),
                    "rewards_min_size": _safe_float(market.get("rewardsMinSize")),
                    "rewards_max_spread": _safe_float(market.get("rewardsMaxSpread")),
                    "neg_risk": bool(market.get("negRisk", False)),
                    "neg_risk_market_id": market.get("negRiskMarketID"),
                    "neg_risk_other": bool(market.get("negRiskOther", False)),
                    "custom_liveness": _safe_float(market.get("customLiveness")),
                    "uma_resolution_statuses_json": _safe_json_str(market.get("umaResolutionStatuses")),
                    "uma_bond": _safe_float(market.get("umaBond")),
                    "uma_reward": _safe_float(market.get("umaReward")),
                    "clear_book_on_start": bool(market.get("clearBookOnStart", False)),
                    "end_date_iso": end_date_utc.isoformat(),
                    "start_date_iso": market.get("startDate") or market.get("startDateIso"),
                    "days_to_resolution": days_to_resolution,
                    "approved": bool(market.get("approved", False)),
                    "restricted": bool(market.get("restricted", False)),
                    "archived": bool(market.get("archived", False)),
                    "featured": bool(market.get("featured", False)),
                    "manual_activation": bool(market.get("manualActivation", False)),
                    "ready": bool(market.get("ready", False)),
                    "funded": bool(market.get("funded", False)),
                    "created_at": market.get("createdAt"),
                    "updated_at": market.get("updatedAt"),
                    "accepting_orders_timestamp": market.get("acceptingOrdersTimestamp"),
                    "resolved_by": market.get("resolvedBy"),
                    "submitted_by": market.get("submitted_by"),
                    "closed": bool(market.get("closed", False)),
                    "active": bool(market.get("active", False)),
                    "accepting_orders": bool(market.get("acceptingOrders", False)),
                    "event_id": event.get("id") if isinstance(event, dict) else None,
                    "event_title": event.get("title") if isinstance(event, dict) else None,
                    "event_slug": event.get("slug") if isinstance(event, dict) else None,
                    "event_ticker": event.get("ticker") if isinstance(event, dict) else None,
                    "event_subcategory": event.get("subcategory") if isinstance(event, dict) else None,
                    "event_active": bool(event.get("active", False)) if isinstance(event, dict) else None,
                    "event_closed": bool(event.get("closed", False)) if isinstance(event, dict) else None,
                    "event_archived": bool(event.get("archived", False)) if isinstance(event, dict) else None,
                    "event_featured": bool(event.get("featured", False)) if isinstance(event, dict) else None,
                    "event_featured_order": _safe_float(event.get("featuredOrder")) if isinstance(event, dict) else None,
                    "event_new": bool(event.get("new", False)) if isinstance(event, dict) else None,
                    "event_restricted": bool(event.get("restricted", False)) if isinstance(event, dict) else None,
                    "event_country_name": event.get("countryName") if isinstance(event, dict) else None,
                    "event_election_type": event.get("electionType") if isinstance(event, dict) else None,
                    "event_enable_neg_risk": bool(event.get("enableNegRisk", False)) if isinstance(event, dict) else None,
                    "event_enable_order_book": bool(event.get("enableOrderBook", False)) if isinstance(event, dict) else None,
                    "event_event_date": event.get("eventDate") if isinstance(event, dict) else None,
                    "event_start_time": event.get("startTime") if isinstance(event, dict) else None,
                    "event_open_interest": _safe_float(event.get("openInterest")) if isinstance(event, dict) else None,
                    "event_comment_count": _safe_float(event.get("commentCount")) if isinstance(event, dict) else None,
                    "event_competitive": _safe_float(event.get("competitive")) if isinstance(event, dict) else None,
                    "event_series_slug": event.get("seriesSlug") if isinstance(event, dict) else None,
                    "event_series_json": _safe_json_str(event.get("series")) if isinstance(event, dict) else None,
                    "event_start_date": event.get("startDate") if isinstance(event, dict) else None,
                    "event_end_date": event.get("endDate") if isinstance(event, dict) else None,
                    "event_resolution_source": event.get("resolutionSource") if isinstance(event, dict) else None,
                    "event_volume": _safe_float(event.get("volume")) if isinstance(event, dict) else None,
                    "event_volume_24hr": _safe_float(event.get("volume24hr")) if isinstance(event, dict) else None,
                    "event_volume_1wk": _safe_float(event.get("volume1wk")) if isinstance(event, dict) else None,
                    "event_volume_1mo": _safe_float(event.get("volume1mo")) if isinstance(event, dict) else None,
                    "event_volume_1yr": _safe_float(event.get("volume1yr")) if isinstance(event, dict) else None,
                    "event_liquidity": _safe_float(event.get("liquidity")) if isinstance(event, dict) else None,
                    "event_liquidity_clob": _safe_float(event.get("liquidityClob")) if isinstance(event, dict) else None,
                    "event_neg_risk": bool(event.get("negRisk", False)) if isinstance(event, dict) else None,
                    "event_neg_risk_augmented": bool(event.get("negRiskAugmented", False)) if isinstance(event, dict) else None,
                    "event_neg_risk_market_id": event.get("negRiskMarketID") if isinstance(event, dict) else None,
                }
            )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture a daily Polymarket snapshot")
    parser.add_argument("--timezone", type=str, default="Europe/Paris", help="IANA timezone name")
    parser.add_argument("--max-pages", type=int, default=10, help="Max pages to fetch from /markets")
    parser.add_argument("--limit", type=int, default=200, help="Rows per page for /markets")
    parser.add_argument("--output-dir", type=str, default="data/snapshots", help="Snapshot output directory")
    parser.add_argument("--write-csv", action="store_true", help="Also write CSV alongside parquet")
    args = parser.parse_args()

    tz = ZoneInfo(args.timezone)
    as_of_local = datetime.now(tz)
    as_of_utc = as_of_local.astimezone(timezone.utc)
    now_utc_iso = as_of_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z")

    client = PolymarketClient()

    markets = client.get_gamma_markets(
        {
            "closed": "false",
            "active": "true",
            "end_date_min": now_utc_iso,
            "limit": args.limit,
            "max_pages": args.max_pages,
        }
    )

    rows = build_snapshot_rows(markets, as_of_utc, args.timezone)
    df = pd.DataFrame(rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = as_of_local.strftime("%Y%m%d_%H%M")
    tz_slug = args.timezone.replace("/", "-")
    parquet_path = output_dir / f"snapshot_{stamp}_{tz_slug}.parquet"
    df.to_parquet(parquet_path, index=False)

    csv_path = output_dir / f"snapshot_{stamp}_{tz_slug}.csv"
    if args.write_csv:
        df.to_csv(csv_path, index=False)

    print(f"Timezone: {args.timezone}")
    print(f"Snapshot local time: {as_of_local.isoformat()}")
    print(f"Markets fetched: {len(markets)}")
    print(f"Rows saved: {len(df)}")
    print(f"Saved parquet: {parquet_path}")
    if args.write_csv:
        print(f"Saved csv: {csv_path}")


if __name__ == "__main__":
    main()
