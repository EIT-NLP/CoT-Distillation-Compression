.PHONY: test demo check build
test:
	python -m pytest -q
demo:
	bash scripts/demo.sh
check:
	python scripts/check_release.py
build:
	python -m build
