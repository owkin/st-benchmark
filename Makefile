.PHONY: clean clean-test clean-docs clean-pyc clean-build docs help
.DEFAULT_GOAL := help

define BROWSER_PYSCRIPT
import os, webbrowser, sys

from urllib.request import pathname2url

webbrowser.open("file://" + pathname2url(os.path.abspath(sys.argv[1])))
endef
export BROWSER_PYSCRIPT

define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-20s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT

BROWSER := python -c "$$BROWSER_PYSCRIPT"

ifeq (, $(shell which snakeviz))
	PROFILE = pytest --profile-svg
	PROFILE_RESULT = prof/combined.svg
	PROFILE_VIEWER = $(BROWSER)
else
    PROFILE = pytest --profile
    PROFILE_RESULT = prof/combined.prof
	PROFILE_VIEWER = snakeviz
endif

help:
	@python -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

lock: ## Generate a new uv.lock file (To be done after adding new requirements to pyproject.toml)
	uv lock

install-uv: ## Install UV package manager
	curl -LsSf https://astral.sh/uv/install.sh | sh

install-python: clean ## Install all package and development dependencies for testing to the active Python's site-packages
	uv sync --all-extras --group testing --group linting --group docs --group external-repos

MINIFORGE_DIR ?= $(HOME)/miniforge3

install-miniforge: ## Install Miniforge if not present
	@if [ -f "$(MINIFORGE_DIR)/bin/mamba" ]; then \
		echo "Miniforge already installed at $(MINIFORGE_DIR)"; \
	else \
		echo "This will remove ~/.local/conda if it exists. Continue? [y/N]"; \
		read -r response; \
		if [ "$$response" = "y" ] || [ "$$response" = "Y" ]; then \
			echo "Cleaning up old conda installation..."; \
			rm -rf ~/.local/conda; \
		else \
			echo "Skipping cleanup of ~/.local/conda"; \
		fi; \
		if [ -d "$(MINIFORGE_DIR)" ]; then \
			echo "Removing incomplete Miniforge installation at $(MINIFORGE_DIR)..."; \
			rm -rf $(MINIFORGE_DIR); \
		fi; \
		echo "Installing Miniforge..."; \
		cd /tmp && \
		OS=$$(uname -s | tr '[:upper:]' '[:lower:]') && \
		ARCH=$$(uname -m) && \
		if [ "$$ARCH" = "x86_64" ]; then \
			ARCH="x86_64"; \
		elif [ "$$ARCH" = "arm64" ] || [ "$$ARCH" = "aarch64" ]; then \
			if [ "$$OS" = "darwin" ]; then \
				ARCH="arm64"; \
			else \
				ARCH="aarch64"; \
			fi; \
		fi && \
		if [ "$$OS" = "darwin" ]; then \
			OS_NAME="MacOSX"; \
		else \
			OS_NAME="Linux"; \
		fi && \
		INSTALLER="Miniforge3-$$OS_NAME-$$ARCH.sh" && \
		echo "Downloading $$INSTALLER..." && \
		wget -q https://github.com/conda-forge/miniforge/releases/latest/download/$$INSTALLER && \
		bash $$INSTALLER -b -p $(MINIFORGE_DIR) && \
		rm $$INSTALLER && \
		$(MINIFORGE_DIR)/bin/conda init zsh && \
		source $(MINIFORGE_DIR)/etc/profile.d/conda.sh && \
		echo "Miniforge installed successfully"; \
	fi

mamba: ## Create mamba alias in shell
	@echo 'alias mamba="$(MINIFORGE_DIR)/bin/mamba"' >> ~/.zshrc

set-library-path:
	@echo 'export LD_LIBRARY_PATH="$(MINIFORGE_DIR)/lib:$$LD_LIBRARY_PATH"' >> ~/.zshrc

setup-environment: install-miniforge mamba set-library-path
	@echo "Environment variables added to ~/.zshrc. Run 'source ~/.zshrc' or restart your shell to use them."

install-R: ## Install system dependencies (conda + R packages)
	mamba install -y -c conda-forge r-base>=4.3; \
	bash install_dependencies.sh

install-all: install-uv install-python install-R ## Install UV along with all package and development dependencies

external-repos: ## Clone repositories and install them using uv
	@echo "Creating repos directory if it doesn't exist..."
	@mkdir -p ../repos
	@cd ../repos && \
	if [ ! -d "SEDR" ]; then \
		echo "Cloning SEDR..." && \
		git clone https://github.com/JinmiaoChenLab/SEDR.git && \
		cd SEDR && python setup.py build && python setup.py install --user && cd ..; \
	fi && \
	if [ ! -d "STAGATE_pyG" ]; then \
		echo "Cloning STAGATE_pyG..." && \
		git clone https://github.com/QIFEIDKN/STAGATE_pyG.git && \
		cd STAGATE_pyG && python setup.py build && python setup.py install --user && cd ..; \
	fi && \
	if [ ! -d "SPIRAL" ]; then \
		echo "Cloning SPIRAL..." && \
		git clone https://github.com/lludington/SPIRAL.git && \
		cd SPIRAL && python setup.py build && python setup.py install --user && cd ..; \
	fi && \
	cd ../st-benchmark && \
	echo "All repositories cloned successfully"

clean: clean-build clean-pyc clean-test clean-docs ## Remove all build, test, coverage and Python artifacts

clean-build: ## Remove build artifacts
	rm -fr build/
	rm -fr dist/
	rm -fr .eggs/
	find . -path ./.venv -prune -false -o -name '*.egg-info' -exec rm -fr {} +
	find . -path ./.venv -prune -false -o -name '*.egg' -exec rm -f {} +

clean-pyc: ## Remove Python file artifacts
	find . -path ./.venv -prune -false -o -name '*.pyc' -exec rm -f {} +
	find . -path ./.venv -prune -false -o -name '*.pyo' -exec rm -f {} +
	find . -path ./.venv -prune -false -o -name '*~' -exec rm -f {} +
	find . -path ./.venv -prune -false -o -name '__pycache__' -exec rm -fr {} +

clean-test: ## Remove test and coverage artifacts
	rm -f .coverage
	rm -f coverage.xml
	rm -fr htmlcov/
	rm -fr .pytest_cache
	rm -fr .mypy_cache
	rm -fr prof/
	rm -fr .ruff_cache

clean-docs: ## Remove docs artifacts
	rm -fr docs/_build
	rm -fr docs/api

format: ## format code docformatter and ruff formatter
	docformatter st-benchmark tests --in-place
	ruff format st-benchmark tests

lint: ## Check style with ruff linter
	ruff check --fix st-benchmark tests

typing: ## Check static typing with mypy
	mypy st-benchmark

check-imports: ## Check for import errors using pyright (Pylance CLI)
	uv run pyright src/st_benchmark

check-imports-all: ## Check for import errors in all Python files
	uv run pyright .

pre-commit-checks: ## Run pre-commit checks on all files
	pre-commit run --hook-stage manual --all-files

lint-all: pre-commit-checks lint typing check-imports ## Run all linting checks including import validation.

test: ## Run tests quickly with the default Python
	pytest

test-docs: docs-api ## Check docs using doc8
	pydocstyle st-benchmark
	doc8 docs
	$(MAKE) -C docs doctest

coverage: ## Check code coverage quickly with the default Python
	coverage run --source st-benchmark -m pytest
	coverage report -m
	coverage html
	$(BROWSER) htmlcov/index.html

profile:  ## Create a profile from test cases
	$(PROFILE) $(TARGET)
	$(PROFILE_VIEWER) $(PROFILE_RESULT)

docs-api:  ## Generate the API documentation for Sphinx
	rm -rf docs/api
	sphinx-apidoc -e -M -o docs/api st-benchmark

docs: docs-api ## Generate Sphinx HTML documentation, including API docs
	$(MAKE) -C docs clean
	$(MAKE) -C docs html
	$(MAKE) open-docs

.SILENT:
open-docs: ## Open the generated Sphinx HTML documentation
	@if [ "$$port" != "" ]; then\
		python3 -m http.server --directory docs/_build/html/ "$$port";\
	else\
		echo "No port was specified as a make argument. Trying a local run...";\
		$(BROWSER) docs/_build/html/index.html;\
	fi

servedocs: docs ## Compile the docs watching for changes
	watchmedo shell-command -p '*.rst' -c '$(MAKE) -C docs html' -R -D .
