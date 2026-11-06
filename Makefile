PYTHON ?= python

.PHONY: check test compile lint

check: test compile

test:
	$(PYTHON) -m pytest

compile:
	$(PYTHON) -m compileall -q mango tests

lint:
	$(PYTHON) -m ruff check mango tests
