.PHONY: install run debug clean lint lint-strict

# 42 machines have a small /home quota: keep the uv cache and the Hugging
# Face model cache in /goinfre. Both use ?= so an existing environment
# value always wins.
export UV_CACHE_DIR ?= /goinfre/$(USER)/.cache/uv
export HF_HOME ?= /goinfre/$(USER)/.cache/huggingface

MYPY_FLAGS = --warn-return-any --warn-unused-ignores \
             --ignore-missing-imports --disallow-untyped-defs \
             --check-untyped-defs

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports
