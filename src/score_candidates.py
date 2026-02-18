"""
CLI to score candidate markets using LLM.
Reads from data/signals/ and outputs to data/scored/
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.llm_scorer import LLMScorer


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _row_to_dict(row: pd.Series) -> Dict[str, Any]:
    return row.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidate markets using LLM")
    parser.add_argument(
        "--input",
        type=str,
        default="data/signals/candidates_90pct_30d_first_hit.parquet",
        help="Input parquet or CSV path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/scored",
        help="Output directory for scored files",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen/qwen3.5-397b-a17b:nitro",
        help="OpenRouter model ID",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=80000,
        help="Maximum input tokens before truncation",
    )
    parser.add_argument(
        "--combined-threshold",
        type=int,
        default=70000,
        help="Token threshold for combined vs separate calls",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of rows to score (for testing)",
    )
    parser.add_argument(
        "--write-csv",
        action="store_true",
        dest="write_csv",
        help="Also write CSV alongside parquet (default: enabled)",
    )
    parser.add_argument(
        "--no-write-csv",
        action="store_false",
        dest="write_csv",
        help="Disable CSV output and write parquet only",
    )
    parser.set_defaults(write_csv=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    print(f"Loading input: {input_path}")
    df = _read_table(input_path)

    if args.limit:
        df = df.head(args.limit)

    print(f"Rows to score: {len(df)}")

    scorer = LLMScorer(
        model=args.model,
        max_input_tokens=args.max_input_tokens,
        combined_threshold=args.combined_threshold,
    )

    score_columns = [
        "rail_risk_score",
        "rail_risk_confidence",
        "risk_flags",
        "bias_direction",
        "bias_confidence",
        "reasoning_summary",
        "tokens_used",
        "call_mode",
        "was_truncated",
        "llm_timestamp_utc",
        "error",
    ]

    for col in score_columns:
        df[col] = None

    total_tokens = 0
    errors = 0

    for idx, row in df.iterrows():
        row_dict = _row_to_dict(row)

        print(
            f"Scoring {idx + 1}/{len(df)}: {row_dict.get('question', 'Unknown')[:60]}..."
        )

        try:
            score_result = scorer.score_market(row_dict)

            for col in score_columns:
                df.at[idx, col] = score_result.get(col)

            total_tokens += score_result.get("tokens_used", 0)

            if score_result.get("error"):
                errors += 1
                print(f"  Error: {score_result.get('error')}")

        except Exception as e:
            errors += 1
            df.at[idx, "error"] = str(e)
            print(f"  Exception: {e}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parquet_path = output_dir / f"scored_{stamp}.parquet"
    df.to_parquet(parquet_path, index=False)

    csv_path = output_dir / f"scored_{stamp}.csv"
    if args.write_csv:
        df.to_csv(csv_path, index=False)

    print(f"\n=== Summary ===")
    print(f"Rows scored: {len(df)}")
    print(f"Total tokens used: {total_tokens:,}")
    print(f"Errors: {errors}")
    print(f"Saved parquet: {parquet_path}")
    if args.write_csv:
        print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
