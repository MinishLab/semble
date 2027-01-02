.PHONY: help install install-no-pre-commit install-base test test-no-git lint typecheck fix pre-commit

help:
	@echo "Available targets:"
	@echo "  install                Install all dependencies and pre-commit hooks"
	@echo "  install-no-pre-commit  Install all dependencies"
	@echo "  install-base           Install dev and mcp dependencies only"
	@echo "  test                   Run tests with coverage"
	@echo "  test-no-git            Run tests, skipping the git tests"
	@echo "  lint                   Run ruff and pydoclint"
	@echo "  typecheck              Run mypy"
	@echo "  fix                    Auto-fix lint issues and format"
	@echo "  pre-commit             Run all pre-commit hooks"

install: install-no-pre-commit
	uv run pre-commit install

install-no-pre-commit:
	uv sync --all-extras

install-base:
	uv sync --extra mcp

test:
	uv run pytest

test-no-git:
	uv run pytest --ignore=tests/test_git.py

lint:
	uv run ruff check src/ tests/
	uv run pydoclint src/

typecheck:
	uv run mypy src/

fix:
	uv run ruff check --fix src/ tests/
	uv run ruff format src/ tests/

pre-commit:
	uv run pre-commit run --all-files
