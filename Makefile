run_api:
	uv run uvicorn ragdologist.main:app

run_eval:
	uv run eval

test:
	uv run pytest -vv tests/

synthetic_logs:
	uv run python -m ragdologist.evaluation.generate_eval_logs \
	--incidents evaluation/datasets/synthetic_logs/incidents.jsonl \
	--golden evaluation/datasets/synthetic_logs/golden_dataset.json \
	--hard-negatives evaluation/datasets/synthetic_logs/hard_negatives_template.json \
	--output evaluation/datasets/synthetic_logs/corpus.jsonl \
	--total 800 \
	--hard-negative-ratio 0.15 \
	--seed 42

eval_retrieval:
	uv run python -m ragdologist.evaluation.evaluate_logs_retrieval \
	--corpus evaluation/datasets/synthetic_logs/corpus.jsonl \
	--golden evaluation/datasets/synthetic_logs/golden_dataset_retrieval.json \
	--output evaluation/results/retrieval.json

eval_golden:
	uv run python -m ragdologist.evaluation.evaluate_queries_from_golden \
	--corpus evaluation/datasets/synthetic_logs/corpus.jsonl \
	--golden evaluation/datasets/synthetic_logs/golden_dataset_diagnosis.json \
	--output evaluation/results/diagnosis_golden.json \
	--max-concurrency 4 \
	--delay 0.0 \
	--no-use-agent

tree:
	tree -P "*.py" --prune -I "__pycache__|.venv|venv|.git"

drop_query_records:
	sqlite3 storage/registry.sqlite3 "DROP TABLE IF EXISTS query_records;"

drop_storage:
	rm -r storage/*

eval_to_csv:
	sqlite3 -header -markdown storage/registry.sqlite3 "SELECT * FROM query_records;" > draft/records.csv


