.PHONY: install install-editable test smoke run-cdnow route-validation demo clean

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

install:
	$(PYTHON) -m pip install -r requirements.txt

install-editable:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m unittest discover -s tests -v

smoke:
	$(PYTHON) experiments/cdnow/smoke.py

run-cdnow:
	$(PYTHON) experiments/cdnow/visualization.py

route-validation:
	$(PYTHON) experiments/route_validation/real_data_route_validation.py

demo:
	$(PYTHON) demo/run_project_demo.py --recording

clean:
	rm -rf __pycache__ experiments/__pycache__ tests/__pycache__ .pytest_cache build dist *.egg-info
