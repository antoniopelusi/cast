# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

VENV := .venv
PYTHON_VERSION := 3.13.15
PY_DIRS := cast.py cast

.PHONY: all setup reset_venv lock format
.SILENT: all setup reset_venv lock format

all:
	echo "===========================| No target selected. Abort."

reset_venv:
	echo "===========================| ResetVenv started..."
	echo "  cleaning old virtual environment..."
	rm -rf $(VENV)
	echo "===========================| ResetVenv completed."

setup:
	echo "===========================| Setup started..."
	$(MAKE) --no-print-directory reset_venv
	echo "  installing Python $(PYTHON_VERSION)..."
	uv python install $(PYTHON_VERSION)
	echo "  creating virtual environment with Python $(PYTHON_VERSION)..."
	uv venv $(VENV) --python $(PYTHON_VERSION)
	echo "  installing requirements..."
	uv pip install -r requirements.txt --python $(VENV)
	echo "===========================| Setup completed."

lock:
	echo "===========================| Lock started..."
	echo "  compiling requirements.in into requirements.txt..."
	uv pip compile requirements.in -o requirements.txt --python-version $(PYTHON_VERSION)
	echo "===========================| Lock completed."

format:
	echo "===========================| Format started..."
	echo "  sorting python imports..."
	$(VENV)/bin/ruff check --select I --fix $(PY_DIRS)
	echo "  formatting python code..."
	$(VENV)/bin/ruff format $(PY_DIRS)
	echo "===========================| Format completed."
