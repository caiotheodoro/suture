PY ?= uv run

.PHONY: sync validate validate-all study bench numeric-slice numeric-local limithi-local ded-local dedhi-local

sync:
	cd forge && uv sync --no-editable --extra dev && chflags -R nohidden .venv

validate:
	cd forge && uv run python -m pytest -q

validate-all:
	cd forge && uv run python -m pytest -q
	cd model && PYTHONPATH=src:../forge/src uv run pytest -q

study:
	cd forge && $(PY) python -m suture_forge.cli pilot --seed 7 --n 400

bench:
	cd model && $(PY) python -m suture_model.benchmark_eval --tasks-file data/benchmark.jsonl

numeric-slice:
	cd forge && PYTHONPATH=src uv run python -m suture_forge.cli numeric-slice \
	  --gold data/benchmark.jsonl \
	  --pred data/eval-sft-limithi-bench777.jsonl

numeric-local:
	bash cloud/local_numeric.sh

limithi-local:
	bash cloud/local_limithi.sh

ded-local:
	bash cloud/local_ded.sh

dedhi-local:
	bash cloud/local_dedhi.sh
