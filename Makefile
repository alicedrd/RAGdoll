run_api:
	uv run uvicorn ragdoll.main:app

run_eval:
	uv run eval

test:
	uv run pytest -vv tests/

tree:
	tree -P "*.py" --prune -I "__pycache__|.venv|venv|.git"

drop_query_records:
	sqlite3 storage/registry.sqlite3 "DROP TABLE IF EXISTS query_records;"

eval_to_csv:
	sqlite3 -header -markdown storage/registry.sqlite3 "SELECT * FROM query_records;" > draft/records.csv


