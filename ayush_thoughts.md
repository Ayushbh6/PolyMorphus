## POINTERS :

1) Where data is stored

Raw snapshots: snapshots (written by daily_snapshot.py:228-247).

Filtered candidates/signals: signals (written by extract_candidates.py:45-63).

LLM-scored outputs: scored (written by score_candidates.py:129-151).
Each run writes a new timestamped file, so nothing is overwritten by default.

Pinpoint bad rows in any scored file:

venv/bin/python - <<'PY'\nimport pandas as pd\np='data/scored/scored_YYYYMMDD_HHMMSS.parquet'\ndf=pd.read_parquet(p)\nprint(df[df['error'].notna()][['question','token_id','error']])\nPY


Re-score only bad rows:
filter [df[df['error'].notna()]](http://vscodecontentref/10), save as a retry parquet in signals, then run python -m src.score_candidates --input <retry_file>.



## RUN THE FULL PIPELINE

python -m src.daily_snapshot            


python -m src.extract_candidates        

python -m src.score_candidates --limit {num}

---------

Run the full pipeline with these commands:

venv/bin/python -m src.daily_snapshot --timezone Europe/Paris
venv/bin/python -m src.extract_candidates --threshold 0.90 --max-days 30
venv/bin/python -m src.score_candidates
Optional (if you want to score a specific input file):

venv/bin/python -m src.score_candidates --input data/signals/candidates_90pct_30d_first_hit.parquet