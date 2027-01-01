SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
SNAPSHOT := f9602b2b66a7980bef3c7630a283bb78468338ea
UV ?= uv
PY := .venv/bin/python
export PYTHONPATH := src
export NEXT_PUBLIC_BASE_PATH := /recall-lens
export NEXT_TELEMETRY_DISABLED := 1
export TOKENIZERS_PARALLELISM := false
export OMP_NUM_THREADS := 3

.PHONY: assets up down setup test web browser integration train archive audit tour
assets:
	@git cat-file -e $(SNAPSHOT)^{commit} 2>/dev/null || git fetch --depth=1 https://github.com/AdwaiT-ctrl/recall-lens.git $(SNAPSHOT)
	mkdir -p state/site/recall-lens web/public
	git archive $(SNAPSHOT) | tar -x -C state/site/recall-lens
	@python3 -c 'import json,pathlib; p=pathlib.Path; exit(json.loads(p("docs/benchmark.json").read_bytes()) != json.loads(p("state/site/recall-lens/index/release.json").read_bytes()))' || { echo "Local report differs from the published release. Use a clean checkout for make up."; exit 1; }
	cp -R state/site/recall-lens/{models,index,photos,ort} web/public/
	cp docs/recall-lens.mp4 web/public/demo.mp4
	python3 scripts/verify.py

up: assets
	docker compose up --build --wait --wait-timeout 180 -d
	@echo "Review desk http://127.0.0.1:8096/recall-lens/   API http://127.0.0.1:8095/docs"

down:
	docker compose --profile archive down

setup: assets
	$(UV) sync --locked
	cd web && npm ci

test:
	$(PY) scripts/verify.py
	.venv/bin/ruff format --check src tests scripts dags
	.venv/bin/ruff check src tests scripts dags
	$(PY) -m pytest -q
	cd web && npm run check && npm test

web:
	cd web && npm run build

browser: web
	cd web && node tests/browser.mjs

tour: web
	cd web && TOUR=1 node tests/browser.mjs

integration: up
	$(PY) scripts/integration.py

archive: up
	docker compose --profile archive up -d --wait --build objects
	docker compose exec -T api python -m recall.archive

train:
	$(UV) sync --locked --group training
	cd web && npm ci
	$(PY) -m recall.source --images
	$(PY) -m recall.encoders export
	$(PY) -m recall.encoders images
	$(PY) -m recall.train train
	$(PY) -m recall.train release
	$(PY) -m recall.triage
	$(PY) scripts/web_assets.py
	$(PY) scripts/verify.py

audit:
	$(UV) venv --allow-existing --python 3.12 state/orchestration
	$(UV) pip install --python state/orchestration/bin/python -r orchestration.txt
	sh scripts/audit.sh
