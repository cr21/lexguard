# Common tasks. Run `make` or `make help` to list them.
.DEFAULT_GOAL := help
.PHONY: help setup up down logs lint format typecheck test test-integration check

UV := uv run

help: ## List the available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## Install all dependencies and the pre-commit hooks
	uv sync --all-groups
	$(UV) pre-commit install

up: ## Start Postgres and Redis and wait until they are healthy
	docker compose up -d --wait

down: ## Stop the services (data is kept)
	docker compose down

logs: ## Follow the service logs
	docker compose logs -f

lint: ## Check lint and formatting (no changes made)
	$(UV) ruff check .
	$(UV) ruff format --check .

format: ## Fix lint issues and format the code
	$(UV) ruff check --fix .
	$(UV) ruff format .

typecheck: ## Run mypy in strict mode
	$(UV) mypy

test: ## Run the unit tests
	$(UV) pytest

test-integration: ## Run the tests that need the services (run `make up` first)
	$(UV) pytest -m integration --no-cov

check: lint typecheck test ## Lint, type check and unit tests in one go
