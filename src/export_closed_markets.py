import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.api_client import PolymarketClient


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_high_probability_rows(markets: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for market in markets:
        tokens = market.get("tokens", [])
        if not tokens:
            continue

        for token in tokens:
            implied_probability = _safe_float(token.get("price"))
            winner = token.get("winner")

            if implied_probability is None or implied_probability < threshold:
                continue
            if not isinstance(winner, bool):
                continue

            rows.append(
                {
                    "condition_id": market.get("condition_id"),
                    "question": market.get("question"),
                    "market_slug": market.get("market_slug"),
                    "end_date_iso": market.get("end_date_iso"),
                    "closed": market.get("closed"),
                    "active": market.get("active"),
                    "token_id": token.get("token_id"),
                    "outcome": token.get("outcome"),
                    "implied_probability": implied_probability,
                    "realized": 1 if winner else 0,
                }
            )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export high-probability closed Polymarket outcomes")
    parser.add_argument("--threshold", type=float, default=0.90, help="Minimum implied probability")
    parser.add_argument("--max-pages", type=int, default=20, help="Max pages to fetch from CLOB /markets")
    parser.add_argument("--limit", type=int, default=200, help="Page size for each markets request")
    parser.add_argument(
        "--output",
        type=str,
        default="data/high_prob_closed_markets.csv",
        help="Output CSV file",
    )
    args = parser.parse_args()

    client = PolymarketClient()

    markets = client.get_markets(
        {
            "closed": "true",
            "limit": args.limit,
            "max_pages": args.max_pages,
        }
    )

    rows = build_high_probability_rows(markets, args.threshold)
    df = pd.DataFrame(rows)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Fetched markets: {len(markets)}")
    print(f"Rows exported (threshold >= {args.threshold:.2f}): {len(df)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
