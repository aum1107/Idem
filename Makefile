.PHONY: install install-dev lint format typecheck test check

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps
	pre-commit install

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy

test:
	pytest

check: lint typecheck test
