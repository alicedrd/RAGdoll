run_api:
	uv run uvicorn ragdoll.main:app

run_eval:
	uv run eval

drop_query_records:
	python -c "import sqlite3; conn = sqlite3.connect('storage/registry.sqlite3'); conn.execute('DROP TABLE IF EXISTS query_records'); conn.commit()"

eval_to_csv:
	sqlite3 -header -markdown storage/registry.sqlite3 "SELECT * FROM query_records;" > draft/records.csv
	
