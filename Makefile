.PHONY: install install-editable test smoke run-cdnow clean

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

install:
	$(PYTHON) -m pip install -r requirements.txt

install-editable:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m unittest discover -s tests -v

smoke:
	$(PYTHON) experiments/cdnow_smoke.py

run-cdnow:
	$(PYTHON) experiments/cdnow_temp_visualization.py

clean:
	rm -rf __pycache__ experiments/__pycache__ tests/__pycache__ .pytest_cache build dist *.egg-info
