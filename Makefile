.PHONY: setup up down nuke health sandbox data ask api ui eval eval-offline lint fmt typecheck test check

# Make's built-in AS is the assembler ("as"). A plain assignment overrides that
# default and still lets `make ask AS=emea.sales` win from the command line.
AS := finance.admin
SUITE := all

setup:
	uv sync
	@test -f .env || cp .env.example .env

up:
	docker compose up -d
	@echo "Oracle takes ~1 minute on first start. Run 'make health' to check."

down:
	docker compose down

nuke:
	docker compose down -v

health:
	uv run python -m analytics_platform.healthcheck

sandbox:
	docker build -t aeap-sandbox:latest -f infra/sandbox/Dockerfile .

data:
	uv run python -m data_gen
	uv run python -m analytics_platform.tools.rag.ingest

ask:  # make ask Q="Why did revenue drop last quarter?" AS=emea.sales
	uv run python -m analytics_platform.agent "$(Q)" --user $(AS)

api:  # the agent API on http://127.0.0.1:8000 (docs at /docs)
	uv run python -m analytics_platform.api

ui:  # the Streamlit chat on http://localhost:8501; needs `make api` running
	uv run streamlit run src/analytics_platform/ui/app.py --server.headless true

eval:  # make eval SUITE=routing; uses LLM calls (free tiers allow ~50 a day)
	uv run python -m analytics_platform.evals --suite $(SUITE)

eval-offline:  # retrieval and access-control eval; no LLM calls
	uv run python -m analytics_platform.evals --suite documents --retrieval-only

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src tests

test:
	uv run pytest

check: lint typecheck test
