from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract high-probability candidates from snapshot files")
    parser.add_argument("--snapshot-glob", type=str, default="data/snapshots/snapshot_*.parquet", help="Glob for snapshot files")
    parser.add_argument("--threshold", type=float, default=0.90, help="Minimum implied probability")
    parser.add_argument("--max-days", type=float, default=30.0, help="Maximum days-to-resolution")
    parser.add_argument("--output", type=str, default="data/signals/candidates_90pct_30d.parquet", help="Output parquet path")
    parser.add_argument("--write-csv", action="store_true", help="Also write CSV alongside parquet")
    args = parser.parse_args()

    files = sorted(Path().glob(args.snapshot_glob))
    if not files:
        print(f"No snapshot files found for pattern: {args.snapshot_glob}")
        return

    frames = [_read_table(path) for path in files]
    data = pd.concat(frames, ignore_index=True)

    filtered = data[
        (data["implied_probability"] >= args.threshold)
        & (data["days_to_resolution"] >= 0)
        & (data["days_to_resolution"] <= args.max_days)
        & (~data["closed"])
        & (data["active"])
    ].copy()

    filtered = filtered.sort_values(["snapshot_ts_utc", "days_to_resolution", "implied_probability"], ascending=[True, True, False])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(output_path, index=False)

    csv_output_path = output_path.with_suffix(".csv")
    if args.write_csv:
        filtered.to_csv(csv_output_path, index=False)

    first_hits = (
        filtered.sort_values(["token_id", "snapshot_ts_utc"]).groupby("token_id", as_index=False).first()
    )
    first_hits_path = output_path.with_name(output_path.stem + "_first_hit.parquet")
    first_hits.to_parquet(first_hits_path, index=False)

    first_hits_csv_path = first_hits_path.with_suffix(".csv")
    if args.write_csv:
        first_hits.to_csv(first_hits_csv_path, index=False)

    print(f"Snapshots loaded: {len(files)}")
    print(f"Total rows scanned: {len(data)}")
    print(f"Candidates found: {len(filtered)}")
    print(f"Distinct token first-hits: {len(first_hits)}")
    print(f"Saved parquet: {output_path}")
    print(f"Saved parquet: {first_hits_path}")
    if args.write_csv:
        print(f"Saved csv: {csv_output_path}")
        print(f"Saved csv: {first_hits_csv_path}")


if __name__ == "__main__":
    main()
