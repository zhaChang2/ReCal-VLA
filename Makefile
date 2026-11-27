# Code style of ReCal-VLA (ruff: formatter + linter, line length 100; settings in pyproject.toml).

CODE_DIRS = recal_vla tests

.PHONY: help format check test

help:
	@echo "make format  - format and sort imports"
	@echo "make check   - check formatting and lint without changing files"
	@echo "make test    - run the unit tests"

format:
	ruff check --select I --fix $(CODE_DIRS)
	ruff format $(CODE_DIRS)

check:
	ruff format --check $(CODE_DIRS)
	ruff check $(CODE_DIRS)
	for f in scripts/*.sh; do bash -n $$f; done

test:
	pytest -q tests
