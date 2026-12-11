DOCKER_COMPOSE_DEV = docker compose
DOCKER_COMPOSE_CI = docker compose -f docker-compose.yml
DOCKER_COMPOSE = $(DOCKER_COMPOSE_DEV)

VENV = .venv
UV = VIRTUAL_ENV=$(VENV) uv
PIP = $(UV) pip
PYTHON = PATH=$(VENV)/bin:$$PATH $(VENV)/bin/python

ARGS =

# The modules whose subject is delft or torch, and which therefore import one at
# collection: four seconds whether or not their tests are selected.
UNIT_PYTEST_IGNORE = \
	--ignore=tests/cv_models \
	--ignore=tests/models/delft_model_impl_test.py \
	--ignore=tests/service/api/models_router_test.py \
	--ignore=tests/training/cli/generate_delft_data_test.py \
	--ignore=tests/training/cli/generate_delft_data_quality_test.py

UNIT_PYTEST_ARGS = -m 'not slow and not integration' $(UNIT_PYTEST_IGNORE)

UI_TESTS = tests/service/static

# More than four workers loses to the delft import each one pays; 0 runs in this
# process, which is what names each file as it goes.
PYTEST_WORKERS ?= 4
ifeq ($(PYTEST_WORKERS),0)
PYTEST_PARALLEL_ARGS =
else
PYTEST_PARALLEL_ARGS = -n $(PYTEST_WORKERS) --dist worksteal
endif

PYTEST_DURATIONS_ARGS = --durations=20 --durations-min=0.2

SCIENCEBEAM_PARSER_PORT = 8080

# Phoenix renders the llm engine's OpenInference spans. 6006 serves both its UI
# and its OTLP collector.
# Phoenix is the collector used in development; the engine only knows OTLP.
PHOENIX_PORT = 6006
OTEL_EXPORTER_OTLP_ENDPOINT = http://localhost:$(PHOENIX_PORT)

# The llm engine's response cache, on for a development server and off in the
# shipped config: here a repeated document is the normal case and a frozen answer
# is what makes a decoder change measurable, where a deployment parses documents
# that are all different and would only accumulate manuscript text. Under data/,
# which is gitignored and shared between worktrees. Empty it to turn this off,
# and delete the directory to clear it.
LLM_RESPONSE_CACHE_DIR ?= data/llm-response-cache

# Seconds to wait for the parser API on startup. Cold starts re-download
# GROBID lexicons, so allow several minutes.
API_WAIT_TIMEOUT ?= 300

PDFALTO_CONVERT_API_URL = http://localhost:$(SCIENCEBEAM_PARSER_PORT)/api/pdfalto
EXAMPLE_PDF_DOCUMENT = test-data/minimal-example.pdf
EXAMPLE_DOCX_DOCUMENT = test-data/minimal-office-open.docx


SCIENCEBEAM_DELFT_MAX_SEQUENCE_LENGTH = 2000
SCIENCEBEAM_DELFT_INPUT_WINDOW_STRIDE = 1800
SCIENCEBEAM_DELFT_BATCH_SIZE = 1
SCIENCEBEAM_DELFT_STATEFUL = false


DOCKER_SCIENCEBEAM_PARSER_HOST = sciencebeam-parser
DOCKER_SCIENCEBEAM_PARSER_URL = http://$(DOCKER_SCIENCEBEAM_PARSER_HOST):8070
DOCKER_PDFALTO_CONVERT_API_URL = $(DOCKER_SCIENCEBEAM_PARSER_URL)/api/pdfalto
DOCKER_CONVERT_API_URL = $(DOCKER_SCIENCEBEAM_PARSER_URL)/api/convert
DOCKER_DEV_RUN = $(DOCKER_COMPOSE) run --rm sciencebeam-parser-dev
DOCKER_DEV_PYTHON = $(DOCKER_DEV_RUN) python


GROBID_URL = http://localhost:8070
SCIENCEBEAM_PARSER_URL = http://localhost:$(SCIENCEBEAM_PARSER_PORT)

BENCHMARK_CONFIG ?= benchmarks/eval.yml
BENCHMARK_MODE ?= smoke
BENCHMARK_SPLIT ?= train
BENCHMARK_RUNS ?= benchmarks/runs
BENCHMARK_RUN ?= $(BENCHMARK_RUNS)/$(BENCHMARK_SPLIT)

# GROBID baseline version and the path benchmarks.run writes it to (note the
# 'default' profile segment). The baseline (run-b) is produced by benchmarks.run on
# the host; see docker-benchmark-with-baselines.
GROBID_BASELINE_VERSION ?= 0.9.1-crf
GROBID_BASELINE_RUN_LOCAL ?= benchmarks/runs/baselines/grobid/$(GROBID_BASELINE_VERSION)/default/$(BENCHMARK_SPLIT)
# GROBID instance for docker-compare-model-data (run on the host at GROBID_URL).
GROBID_IMAGE ?= grobid/grobid:$(GROBID_BASELINE_VERSION)
GROBID_CONTAINER_NAME ?= grobid-compare
GROBID_WAIT_RETRIES ?= 120
GROBID_WAIT_INTERVAL ?= 5
BENCHMARK_PARSER_URL ?= $(SCIENCEBEAM_PARSER_URL)
BENCHMARK_CONCURRENCY ?= 0
BENCHMARK_RETRY_PASSES ?= 1

TRAINING_DATA_OUTPUT ?= data/generated-training-data
TRAINING_DATA_NUM_WORKERS ?= 1
# Per-document timeout in seconds; 0 disables. Skips outlier PDFs (e.g. 73-page, 38 MB)
# that cause the JATS aligner to run for many minutes.
TRAINING_DATA_DOCUMENT_TIMEOUT ?= 120
# Where dev-generate-delft-training-data writes, and which model it converts.
# It converts one model at a time, because the delft CLI takes one model's paths.
# It writes beside the corpus it assembled, which that repo ignores: derived from
# what it commits rather than part of it, like the review's own output.
DELFT_TRAINING_DATA_OUTPUT ?= $(TRAINING_DATA_OUTPUT)/delft
DELFT_TRAINING_DATA_MODEL ?= segmentation

# Source training data (PDF + JATS XML) downloaded from the HF dataset.
# TRAINING_DATA_OUTPUT must point to a checkout of the output repo; create a
# symlink at data/generated-training-data or override the variable directly:
#   make dev-generate-training-data TRAINING_DATA_OUTPUT=/path/to/output-repo
# The config lives in the generated data repo, beside the corpus it describes.
SOURCE_TRAINING_CONFIG ?= $(TRAINING_DATA_OUTPUT)/training-source.yml
SOURCE_TRAINING_MODE ?= smoke
# One source tree per mode, since a corpus may want two of them: its references at
# medium and its segmentation at smoke are two fetches and two generation runs.
SOURCE_TRAINING_ROOT ?= data/source-training-data
SOURCE_TRAINING_DATA ?= $(SOURCE_TRAINING_ROOT)/$(SOURCE_TRAINING_MODE)
SOURCE_TRAINING_SPLIT ?= train

# A comparison file under benchmarks/comparisons/, by name. It names its own
# variants, so the only thing it needs from here is where to resolve them.
COMPARISON ?=
# Deliberately not under BENCHMARK_RUNS: the runs are an input and may be read from
# another checkout, while what a comparison produces belongs in the tree being worked in.
COMPARISON_OUT_DIR ?= benchmarks/runs/$(BENCHMARK_SPLIT)
COMPARISON_OUT ?= $(COMPARISON_OUT_DIR)/comparison-$(COMPARISON).md
# Where a comparison's named variants are resolved from. A git worktree has no
# benchmarks/runs of its own -- it is gitignored and stays in the checkout that
# produced it -- so point this at that checkout when comparing from one.
BENCHMARK_DATA ?= benchmarks/data
# A checked-out sciencebeam-eval-predictions. Set it to compare the variants CI sees
# rather than only those predicted on this machine; unset falls back to the local runs.
BENCHMARK_PREDICTIONS_REPO ?=
# Where a comparison's `current: true` variant resolves to, if it declares one. The
# run under test writes its summary here, so a local run satisfies it without being named.
COMPARISON_CURRENT_RUN ?= $(BENCHMARK_RUN)

SHOW_FIELD ?=
SHOW_METHOD ?= edit_sim
SHOW_CORPUS ?= biorxiv
SHOW_LIMIT ?= 10
SHOW_RUN_A ?= $(BENCHMARK_RUN)
SHOW_RUN_B ?= $(shell python3 -c "import yaml; b=yaml.safe_load(open('benchmarks/eval.yml')).get('baselines',[]); print('benchmarks/runs/baselines/'+b[0]['tool']+'/'+b[0]['version']+'/'+(b[0].get('profile') or 'default')+'/$(BENCHMARK_SPLIT)') if b else print('')" 2>/dev/null)
SHOW_PARSER_URL ?=

COMPARE_MODEL ?= segmentation
# The parser profile to take the model data from, e.g. delft_hub; empty for the default.
COMPARE_PROFILE ?=
COMPARE_DOC_ID ?= $(basename $(notdir $(COMPARE_PDF)))
COMPARE_DOC_DIR = .temp/compare-with-grobid/by-doc/$(COMPARE_DOC_ID)


.require-%:
	@if [ -z "$($(*))" ]; then \
		echo "Error: $* is required. Usage: make $(or $(firstword $(MAKECMDGOALS)),<target>) $*=<value>"; \
		exit 1; \
	fi

venv-clean:
	@if [ -d "$(VENV)" ]; then \
		rm -rf "$(VENV)"; \
	fi


venv-create:
	$(UV) venv $(VENV)


dev-install:
	$(UV) sync --active --frozen \
		--group benchmark \
		--dev \
		--extra cpu \
		--extra delft \
		--extra telemetry


dev-venv: venv-create dev-install


# Lightweight host venv for running the benchmark scripts (incl. benchmarks.run)
# directly on the host. Installs only the benchmark group + light core deps, NOT the
# cpu/delft extras (torch), so it works where dev-install can't (e.g. Mac Intel).
# benchmarks.run orchestrates the GROBID/parser containers via the host docker CLI.
benchmark-install:
	$(UV) sync --active --frozen --no-dev --group benchmark


benchmark-venv: venv-create benchmark-install


dev-flake8:
	$(PYTHON) -m flake8 sciencebeam_parser tests benchmarks


dev-pylint:
	$(PYTHON) -m pylint sciencebeam_parser tests benchmarks


dev-mypy:
	$(PYTHON) -m mypy


dev-lint: dev-flake8 dev-pylint dev-mypy


dev-pytest:
	$(PYTHON) -m pytest -p no:cacheprovider $(PYTEST_PARALLEL_ARGS) $(PYTEST_DURATIONS_ARGS) \
		--ignore=$(UI_TESTS) $(ARGS)


dev-ui-tests:
	$(PYTHON) -m pytest -p no:cacheprovider $(PYTEST_DURATIONS_ARGS) $(UI_TESTS) $(ARGS)


dev-pytest-unit:
	$(PYTHON) -m pytest -p no:cacheprovider $(PYTEST_PARALLEL_ARGS) $(PYTEST_DURATIONS_ARGS) $(UNIT_PYTEST_ARGS) $(ARGS)


dev-watch:
	$(PYTHON) -m pytest_watcher \
		--patterns='*.py,*.xsl' \
		--runner=$(VENV)/bin/python \
		. \
		-m pytest \
		$(UNIT_PYTEST_ARGS) $(PYTEST_PARALLEL_ARGS) $(PYTEST_DURATIONS_ARGS) \
		-p no:cacheprovider -p no:warnings $(ARGS)


dev-watch-slow:
	$(PYTHON) -m pytest_watcher \
		--patterns='*.py,*.xsl' \
		--runner=$(VENV)/bin/python \
		. \
		-m pytest \
		$(PYTEST_PARALLEL_ARGS) $(PYTEST_DURATIONS_ARGS) \
		-p no:cacheprovider -p no:warnings $(ARGS)


dev-test: dev-lint dev-pytest dev-ui-tests


BAKED_ARTEFACTS_DIR = data/baked-artefacts

dev-update-baked-artefacts:
	$(PYTHON) -m sciencebeam_parser.baking.bake update-manifest \
		--download-dir "$(BAKED_ARTEFACTS_DIR)/downloads" \
		--hf-home "$(BAKED_ARTEFACTS_DIR)/huggingface" \
		--licence-dir "$(BAKED_ARTEFACTS_DIR)/licences"


dev-start:
	SCIENCEBEAM_DELFT_MAX_SEQUENCE_LENGTH=$(SCIENCEBEAM_DELFT_MAX_SEQUENCE_LENGTH) \
	SCIENCEBEAM_DELFT_INPUT_WINDOW_STRIDE=$(SCIENCEBEAM_DELFT_INPUT_WINDOW_STRIDE) \
	SCIENCEBEAM_DELFT_BATCH_SIZE=$(SCIENCEBEAM_DELFT_BATCH_SIZE) \
	SCIENCEBEAM_DELFT_STATEFUL=$(SCIENCEBEAM_DELFT_STATEFUL) \
	SCIENCEBEAM_PARSER__LLM_RESPONSE_CACHE_DIR=$(LLM_RESPONSE_CACHE_DIR) \
		$(PYTHON) -m sciencebeam_parser.service.server --port=$(SCIENCEBEAM_PARSER_PORT)


# The host parser with tracing pointed at the collector. Which profile is active
# is separate and set the usual way, with SCIENCEBEAM_PARSER__PROFILE. Start the
# collector first with docker-start-telemetry.
dev-start-with-telemetry:
	OTEL_EXPORTER_OTLP_ENDPOINT=$(OTEL_EXPORTER_OTLP_ENDPOINT) \
	$(MAKE) dev-start


dev-start-debug:
	FLASK_ENV=development \
	SCIENCEBEAM_PARSER__LOGGING__HANDLERS__LOG_FILE__LEVEL=DEBUG \
	$(MAKE) dev-start


dev-start-no-debug-logging-auto-reload:
	$(PYTHON) -m uvicorn \
		sciencebeam_parser.service.server:create_app \
		--reload \
		--factory \
		--host 127.0.0.1 \
		--port $(SCIENCEBEAM_PARSER_PORT)


dev-end-to-end:
	curl --fail --show-error \
		--form "file=@$(EXAMPLE_PDF_DOCUMENT);filename=$(EXAMPLE_PDF_DOCUMENT)" \
		--silent "$(PDFALTO_CONVERT_API_URL)" \
		> /dev/null


dev-script-start-and-run-end-to-end-tests:
	./scripts/dev/start-and-run-end-to-end-tests.sh


dev-script-end-to-end-tests:
	./scripts/dev/end-to-end-tests.sh


dev-build-python-readme:
	$(PYTHON) scripts/dev/update_readme.py \
		--source=./docs/python_library.md \
		--target=./docs/generated_python_library.md \
		--source-base-path=docs \
		--link-prefix=https://github.com/eLifePathways/sciencebeam-parser/blob/main


run:
	$(PYTHON) -m sciencebeam_parser $(ARGS)


dev-benchmark-predict:
	$(PYTHON) -m benchmarks.predict \
		--config $(BENCHMARK_CONFIG) \
		--mode $(BENCHMARK_MODE) \
		--split $(BENCHMARK_SPLIT) \
		--out $(BENCHMARK_RUN) \
		--parser-url $(BENCHMARK_PARSER_URL) \
		--concurrency $(BENCHMARK_CONCURRENCY) \
		--retry-passes $(BENCHMARK_RETRY_PASSES) \
		$(ARGS)


dev-benchmark-score:
	$(PYTHON) -m benchmarks.score \
		--config $(BENCHMARK_CONFIG) \
		--run $(BENCHMARK_RUN) \
		$(ARGS)


dev-benchmark-compare:
	$(PYTHON) -m benchmarks.report \
		$(ARGS)


# Shows what each dataset repo's newest release changes; APPLY=1 writes the new pins.
dev-benchmark-update-dataset:
	$(PYTHON) -m benchmarks.update_dataset_cli \
		--config $(BENCHMARK_CONFIG) \
		$(if $(filter 1,$(APPLY)),--apply) \
		$(ARGS)


# Renders a named comparison and its charts from summaries that already exist, so it
# needs no parser and no network -- run it as often as the question changes.
dev-comparison: .require-COMPARISON
	$(PYTHON) -m benchmarks.report \
		--comparison $(COMPARISON) \
		--runs $(BENCHMARK_RUNS) \
		--split $(BENCHMARK_SPLIT) \
		--current-run $(BENCHMARK_RUN) \
		--out $(COMPARISON_OUT) \
		$(ARGS)
	@echo
	@echo "Wrote $(COMPARISON_OUT)"
	@ls $(COMPARISON_OUT_DIR)/charts/*.png 2>/dev/null || true


# The end-to-end one: fetches each named variant's predictions from the store, scores
# them and renders the comparison. No parser and no docker -- predictions are the
# expensive part and they are already kept, so a question asked after the fact costs
# only the scoring.
dev-comparison-with-baselines: .require-COMPARISON
	$(PYTHON) -m benchmarks.run \
		--config $(BENCHMARK_CONFIG) \
		--mode $(BENCHMARK_MODE) \
		--split $(BENCHMARK_SPLIT) \
		--data $(BENCHMARK_DATA) \
		--runs $(BENCHMARK_RUNS) \
		--comparison $(COMPARISON) \
		--comparison-only \
		--comparison-out $(COMPARISON_OUT_DIR) \
		--concurrency $(BENCHMARK_CONCURRENCY) \
		$(if $(BENCHMARK_PREDICTIONS_REPO),--predictions-repo $(BENCHMARK_PREDICTIONS_REPO),) \
		$(if $(COMPARISON_CURRENT_RUN),--current-run $(COMPARISON_CURRENT_RUN),) \
		$(ARGS)
	@echo
	@echo "Wrote $(COMPARISON_OUT)"
	@ls $(COMPARISON_OUT_DIR)/charts/*.png 2>/dev/null || true


dev-comparisons-list:
	@ls benchmarks/comparisons/*.yml 2>/dev/null \
		| sed -e 's|benchmarks/comparisons/||' -e 's|\.yml$$||' \
		|| echo "No comparisons yet - add one under benchmarks/comparisons/"


dev-benchmark: dev-benchmark-predict dev-benchmark-score


dev-show-regressions: .require-SHOW_FIELD
	$(PYTHON) -m benchmarks.show_cases \
		--run-a $(SHOW_RUN_A) \
		--run-b $(SHOW_RUN_B) \
		--field $(SHOW_FIELD) \
		--method $(SHOW_METHOD) \
		--corpus $(SHOW_CORPUS) \
		--mode regression \
		--data benchmarks/data \
		--split $(BENCHMARK_SPLIT) \
		--limit $(SHOW_LIMIT) \
		$(if $(SHOW_PARSER_URL),--parser-url $(SHOW_PARSER_URL),)


dev-show-improvements: .require-SHOW_FIELD
	$(PYTHON) -m benchmarks.show_cases \
		--run-a $(SHOW_RUN_A) \
		--run-b $(SHOW_RUN_B) \
		--field $(SHOW_FIELD) \
		--method $(SHOW_METHOD) \
		--corpus $(SHOW_CORPUS) \
		--mode improvement \
		--data benchmarks/data \
		--split $(BENCHMARK_SPLIT) \
		--limit $(SHOW_LIMIT) \
		$(if $(SHOW_PARSER_URL),--parser-url $(SHOW_PARSER_URL),)


dev-benchmark-with-baselines:
	$(PYTHON) -m benchmarks.run \
		--config $(BENCHMARK_CONFIG) \
		--mode $(BENCHMARK_MODE) \
		--split $(BENCHMARK_SPLIT) \
		--runs benchmarks/runs \
		--parser-url $(BENCHMARK_PARSER_URL) \
		--concurrency $(BENCHMARK_CONCURRENCY) \
		--retry-passes $(BENCHMARK_RETRY_PASSES) \
		$(ARGS)


## Fetch the source documents the config declares, one tree per mode. This is the
## command that reads the dataset: dev-generate-training-data builds from the trees
## these leave and asks the Hub for nothing it already has.
## Usage: make dev-fetch-training-source [ARGS="--mode smoke --corpus ore"]
dev-fetch-training-source:
	$(PYTHON) -m benchmarks.fetch_training_source_cli \
		--config $(SOURCE_TRAINING_CONFIG) \
		--split $(SOURCE_TRAINING_SPLIT) \
		--source-root $(SOURCE_TRAINING_ROOT) \
		$(ARGS)


## Generate from the one source tree at SOURCE_TRAINING_MODE, for the models the
## config declares. It neither fetches nor clears, and it takes no notice of which
## mode each model is declared at -- it generates from the tree it is given.
## Use dev-generate-training-data unless that is what you want.
dev-generate-training-data-from-tree:
	@test -d "$(TRAINING_DATA_OUTPUT)" || { \
		echo "ERROR: TRAINING_DATA_OUTPUT='$(TRAINING_DATA_OUTPUT)' does not exist."; \
		echo "       Clone the output repo and symlink it to data/generated-training-data,"; \
		echo "       or pass TRAINING_DATA_OUTPUT=/path/to/repo on the command line."; \
		exit 1; }
	TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0 \
	$(PYTHON) -m benchmarks.generate_training_data_from_tree_cli \
		--config $(SOURCE_TRAINING_CONFIG) \
		--source-data $(SOURCE_TRAINING_DATA) \
		--output-path $(TRAINING_DATA_OUTPUT) \
		--split $(SOURCE_TRAINING_SPLIT) \
		--num-workers $(TRAINING_DATA_NUM_WORKERS) \
		--document-timeout $(TRAINING_DATA_DOCUMENT_TIMEOUT) \
		--debug \
		$(ARGS)


## Build the corpus the config declares: fetches each mode it names and generates
## each declared pair at it, clearing the pair first so that a lowered mode takes
## effect. This is the one to reach for.
## Usage: make dev-generate-training-data [ARGS="--corpus ore --model segmentation"]
dev-generate-training-data:
	@test -d "$(TRAINING_DATA_OUTPUT)" || { \
		echo "ERROR: TRAINING_DATA_OUTPUT='$(TRAINING_DATA_OUTPUT)' does not exist."; \
		echo "       Clone the output repo and symlink it to data/generated-training-data,"; \
		echo "       or pass TRAINING_DATA_OUTPUT=/path/to/repo on the command line."; \
		exit 1; }
	TF_CPP_MIN_LOG_LEVEL=3 TF_ENABLE_ONEDNN_OPTS=0 \
	$(PYTHON) -m benchmarks.generate_training_data_cli \
		--config $(SOURCE_TRAINING_CONFIG) \
		--source-root $(SOURCE_TRAINING_ROOT) \
		--output-path $(TRAINING_DATA_OUTPUT) \
		--split $(SOURCE_TRAINING_SPLIT) \
		--num-workers $(TRAINING_DATA_NUM_WORKERS) \
		--document-timeout $(TRAINING_DATA_DOCUMENT_TIMEOUT) \
		--debug \
		$(ARGS)


## List what the generated corpus holds against what the config declares.
## Usage: make dev-training-data-state [ARGS=--check]
dev-training-data-state:
	$(PYTHON) -m benchmarks.training_data_state_cli \
		--config $(SOURCE_TRAINING_CONFIG) \
		--training-data $(TRAINING_DATA_OUTPUT) \
		--split $(SOURCE_TRAINING_SPLIT) \
		$(ARGS)


## Assemble one model's delft training data from the generated corpus.
## The quality gate applies: a document the thresholds exclude, or that the
## corpus requires a review for and has not got one, is left out, and assembly
## refuses a corpus it would lose too much of.  ARGS=--no-quality-filter records
## the counts without acting on them.
## Usage: make dev-generate-delft-training-data [DELFT_TRAINING_DATA_MODEL=header]
##        [TRAINING_DATA_OUTPUT=/path/to/data-repo] [DELFT_TRAINING_DATA_OUTPUT=...]
dev-generate-delft-training-data:
	@test -d "$(TRAINING_DATA_OUTPUT)/$(SOURCE_TRAINING_SPLIT)" || { \
		echo "ERROR: no '$(SOURCE_TRAINING_SPLIT)' under TRAINING_DATA_OUTPUT='$(TRAINING_DATA_OUTPUT)'."; \
		echo "       Run dev-generate-training-data first, with the same variables."; \
		exit 1; }
	@mkdir -p "$(DELFT_TRAINING_DATA_OUTPUT)"
	@for corpus in $$(ls "$(TRAINING_DATA_OUTPUT)/$(SOURCE_TRAINING_SPLIT)"); do \
		model_dir="$(TRAINING_DATA_OUTPUT)/$(SOURCE_TRAINING_SPLIT)/$$corpus/$(DELFT_TRAINING_DATA_MODEL)"; \
		test -d "$$model_dir/corpus/tei" || continue; \
		echo "converting $$corpus"; \
		$(PYTHON) -m sciencebeam_parser.training.cli.generate_delft_data \
			--model-name $(DELFT_TRAINING_DATA_MODEL) \
			--tei-source-path "$$model_dir/corpus/tei/*.tei.xml*" \
			--raw-source-path "$$model_dir/corpus/raw" \
			--quality-record-path "$$model_dir/quality/*.quality.json" \
			--require-config-path "$(SOURCE_TRAINING_CONFIG)" \
			--delft-output-path \
			"$(DELFT_TRAINING_DATA_OUTPUT)/$$corpus-$(DELFT_TRAINING_DATA_MODEL).data" \
			$(ARGS) || exit 1; \
	done


docker-buildx-bake-build-all:
	docker buildx bake \
		--file docker-bake.hcl \
		--set python-dist.args.python_package_version="$(VERSION)" \
		lint-flake8 \
		lint-pylint \
		lint-mypy \
		pytest \
		end-to-end-tests \
		python-dist \
		sciencebeam-parser


docker-buildx-python-dist:
	docker buildx build \
		--target python-dist \
		--output type=local,dest=./build/dist-export \
		--build-arg python_package_version="$(VERSION)" \
		--debug \
		.


docker-build-all:
	$(DOCKER_COMPOSE) build


docker-lint:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-lint


docker-pytest:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-pytest


docker-benchmark-predict:
	$(MAKE) \
		PYTHON="$(DOCKER_DEV_PYTHON)" \
		BENCHMARK_PARSER_URL="$(DOCKER_SCIENCEBEAM_PARSER_URL)" \
		dev-benchmark-predict


docker-benchmark-score:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-benchmark-score


docker-benchmark-compare:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-benchmark-compare


docker-benchmark-update-dataset:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-benchmark-update-dataset


docker-comparison:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-comparison


docker-comparison-with-baselines:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-comparison-with-baselines


docker-benchmark: docker-benchmark-predict docker-benchmark-score


# Full local benchmark: run-a (primary) from the local containerized parser via
# docker-benchmark, run-b (GROBID baseline) from benchmarks.run on the host
# (--baseline-only), then build the comparison table from the two summaries.
# Requires the host benchmark venv (make benchmark-venv). The order keeps memory
# bounded on small Docker hosts: parser up -> run-a -> parser down -> GROBID.
docker-benchmark-with-baselines:
	$(MAKE) docker-start-and-wait-for-api
	$(MAKE) docker-benchmark
	$(MAKE) docker-stop
	$(MAKE) dev-benchmark-with-baselines ARGS=--baseline-only
	$(PYTHON) -m benchmarks.report \
		--summary "grobid $(GROBID_BASELINE_VERSION)=$(GROBID_BASELINE_RUN_LOCAL)/summary.json" \
		--summary "local=$(BENCHMARK_RUN)/summary.json" \
		--out $(BENCHMARK_RUN)/comparison.md
	@echo "Comparison written to $(BENCHMARK_RUN)/comparison.md"
	@echo "Per-doc debug: make dev-show-regressions SHOW_FIELD=<field> SHOW_RUN_B=$(GROBID_BASELINE_RUN_LOCAL)"


# Optional: to enrich cases with pdfalto output, pass
# SHOW_PARSER_URL=$(DOCKER_SCIENCEBEAM_PARSER_URL) (parser must be running).
docker-show-regressions:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-show-regressions


docker-show-improvements:
	$(MAKE) PYTHON="$(DOCKER_DEV_PYTHON)" dev-show-improvements


docker-show-api-logs-and-fail:
	$(DOCKER_COMPOSE) logs "$(DOCKER_SCIENCEBEAM_PARSER_HOST)" && exit 1


docker-wait-for-api:
	$(DOCKER_COMPOSE) run --rm wait-for-it \
		"$(DOCKER_SCIENCEBEAM_PARSER_HOST):8070" \
		--timeout=$(API_WAIT_TIMEOUT) \
		--strict \
		-- echo "ScienceBeam Parser API is up" \
		|| $(MAKE) docker-show-api-logs-and-fail


docker-start:
	$(DOCKER_COMPOSE) up -d


docker-stop:
	$(DOCKER_COMPOSE) down


docker-start-and-wait-for-api:
	$(MAKE) docker-start
	$(MAKE) docker-wait-for-api


docker-logs:
	$(DOCKER_COMPOSE) logs -f


# Phoenix renders the llm engine's OpenInference spans. Behind a compose profile,
# so a plain docker-start does not bring an observability server up with it.
docker-start-telemetry:
	$(DOCKER_COMPOSE) --profile telemetry up -d phoenix
	@echo "Phoenix UI: $(OTEL_EXPORTER_OTLP_ENDPOINT)"


# stop + rm rather than `down`, which would take the rest of the stack with it.
# The named volume survives either way, so traces persist across restarts.
docker-stop-telemetry:
	$(DOCKER_COMPOSE) --profile telemetry stop phoenix
	$(DOCKER_COMPOSE) --profile telemetry rm -f phoenix


docker-logs-telemetry:
	$(DOCKER_COMPOSE) --profile telemetry logs -f phoenix


docker-end-to-end-pdfalto: docker-start-and-wait-for-api
	$(DOCKER_DEV_RUN) curl --fail --show-error --silent \
		--form "file=@$(EXAMPLE_PDF_DOCUMENT);filename=$(EXAMPLE_PDF_DOCUMENT)" \
		--output /dev/null \
		"$(DOCKER_PDFALTO_CONVERT_API_URL)"


docker-end-to-end-doc-to-jats: docker-start-and-wait-for-api
	$(DOCKER_DEV_RUN) curl --fail --show-error --silent \
		--form "file=@$(EXAMPLE_DOCX_DOCUMENT);filename=$(EXAMPLE_DOCX_DOCUMENT)" \
		--output /dev/null \
		"$(DOCKER_CONVERT_API_URL)"


docker-end-to-end: docker-end-to-end-pdfalto docker-end-to-end-doc-to-jats

docker-end-to-end-cv: docker-start-and-wait-for-api
	$(DOCKER_DEV_RUN) curl --fail --show-error --silent \
		--form "file=@$(EXAMPLE_PDF_DOCUMENT);filename=$(EXAMPLE_PDF_DOCUMENT)" \
		--output /dev/null \
		"$(DOCKER_CONVERT_API_URL)?profile=recommended_cv"


ci-build-all:
	$(MAKE) DOCKER_COMPOSE="$(DOCKER_COMPOSE_CI)" docker-build-all


fetch-grobid-model-data: .require-COMPARE_PDF
	mkdir -p $(COMPARE_DOC_DIR)/grobid
	curl --fail --show-error \
		--form input=@$(COMPARE_PDF) \
		--form debugMode=true \
		--form models=$(COMPARE_MODEL) \
		$(GROBID_URL)/api/processFulltextDocument \
		| grep -v '^=== model:' \
		| tr '\t' ' ' \
		> $(COMPARE_DOC_DIR)/grobid/$(COMPARE_MODEL).data


fetch-parser-model-data: .require-COMPARE_PDF
	mkdir -p $(COMPARE_DOC_DIR)/sciencebeam-parser
	curl -X POST \
		--fail --show-error \
		-H 'accept: application/json' \
		-H 'Content-Type: multipart/form-data' \
		-F "input=@$(COMPARE_PDF);type=application/pdf" \
		'$(SCIENCEBEAM_PARSER_URL)/api/models/$(COMPARE_MODEL)?output_format=data$(if $(COMPARE_PROFILE),&profile=$(COMPARE_PROFILE))' \
		> $(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data
	curl --fail --show-error \
		'$(SCIENCEBEAM_PARSER_URL)/api/models/$(COMPARE_MODEL)/feature-names' \
		> $(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json


diff-model-data:
	$(PYTHON) scripts/compare_model_data.py \
		--sbeam=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data \
		--feature-names=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json \
		--grobid=$(COMPARE_DOC_DIR)/grobid/$(COMPARE_MODEL).data \
		> $(COMPARE_DOC_DIR)/$(COMPARE_MODEL).diff
	@echo "diff written to $(COMPARE_DOC_DIR)/$(COMPARE_MODEL).diff"


compare-model-data: fetch-grobid-model-data fetch-parser-model-data diff-model-data


# Start a long-lived GROBID instance on the host (at GROBID_URL) for model-data
# comparison. Start it once, then run fetch-*/diff-model-data repeatedly.
docker-grobid-start:
	-docker rm -f $(GROBID_CONTAINER_NAME)
	docker run -d --name $(GROBID_CONTAINER_NAME) -p 8070:8070 $(GROBID_IMAGE)
	@echo "Waiting for GROBID at $(GROBID_URL)/api/isalive ..."
	@for i in $$(seq 1 $(GROBID_WAIT_RETRIES)); do \
		curl -sf "$(GROBID_URL)/api/isalive" >/dev/null && { echo "GROBID is up"; break; }; \
		echo "  waiting ($$i/$(GROBID_WAIT_RETRIES))"; sleep $(GROBID_WAIT_INTERVAL); \
		if [ $$i -eq $(GROBID_WAIT_RETRIES) ]; then echo "GROBID did not become ready"; docker rm -f $(GROBID_CONTAINER_NAME); exit 1; fi; \
	done


docker-grobid-stop:
	-docker rm -f $(GROBID_CONTAINER_NAME)


# One-shot convenience: bring up the parser stack (published on :8080) + a host
# GROBID (:8070), run compare-model-data on the host (curl + host benchmark venv),
# then stop GROBID. For iterating, prefer docker-grobid-start once + repeated
# fetch-*/diff-model-data. Requires COMPARE_PDF and the host venv.
docker-compare-model-data: .require-COMPARE_PDF
	$(MAKE) docker-start-and-wait-for-api
	$(MAKE) docker-grobid-start
	$(MAKE) compare-model-data
	$(MAKE) docker-grobid-stop
	@echo "Diff written under $(COMPARE_DOC_DIR)/"


OVERRIDE ?=

dev-diff-feature-override: .require-COMPARE_DOC_ID .require-OVERRIDE
	$(PYTHON) scripts/diff_feature_override.py \
		--data=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data \
		--feature-names=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json \
		--model=$(COMPARE_MODEL) \
		--override="$(OVERRIDE)"


SWAP_FEATURES ?=

dev-diff-feature-swap: .require-COMPARE_DOC_ID
	$(PYTHON) scripts/diff_feature_swap.py \
		--data=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data \
		--alt-data=$(COMPARE_DOC_DIR)/grobid/$(COMPARE_MODEL).data \
		--feature-names=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json \
		--model=$(COMPARE_MODEL) \
		$(if $(SWAP_FEATURES),--swap-features=$(SWAP_FEATURES)) \
		--output=$(COMPARE_DOC_DIR)/$(COMPARE_MODEL).feature_swap.txt
	@echo "output written to $(COMPARE_DOC_DIR)/$(COMPARE_MODEL).feature_swap.txt"

dev-find-important-features: .require-COMPARE_DOC_ID
	$(PYTHON) scripts/diff_feature_swap.py \
		--data=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data \
		--alt-data=$(COMPARE_DOC_DIR)/grobid/$(COMPARE_MODEL).data \
		--feature-names=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json \
		--model=$(COMPARE_MODEL) \
		--find-important \
		--output=$(COMPARE_DOC_DIR)/$(COMPARE_MODEL).find_important.txt
	@echo "output written to $(COMPARE_DOC_DIR)/$(COMPARE_MODEL).find_important.txt"

dev-binary-search-features: .require-COMPARE_DOC_ID
	$(PYTHON) scripts/diff_feature_swap.py \
		--data=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).data \
		--alt-data=$(COMPARE_DOC_DIR)/grobid/$(COMPARE_MODEL).data \
		--feature-names=$(COMPARE_DOC_DIR)/sciencebeam-parser/$(COMPARE_MODEL).feature_names.json \
		--model=$(COMPARE_MODEL) \
		--binary-search \
		--output=$(COMPARE_DOC_DIR)/$(COMPARE_MODEL).binary_search.txt
	@echo "output written to $(COMPARE_DOC_DIR)/$(COMPARE_MODEL).binary_search.txt"


ANALYZE_FIELD ?=
ANALYZE_CORPUS ?=
ANALYZE_LIMIT ?=
ANALYZE_CONCURRENCY ?=
ANALYZE_OUT ?= $(SHOW_RUN_A)/field-analysis/$(ANALYZE_FIELD)/$(SHOW_METHOD)
GOLD_FAILURE_OUT ?= $(SHOW_RUN_A)/gold-failure-analysis/$(ANALYZE_FIELD)/$(SHOW_METHOD)

# What the layout noise filter removes. Thresholds are passed through ARGS, e.g.
#   make dev-analyze-noise-filter ARGS="--repetition-fraction 0.3"
NOISE_SOURCE_PATH ?= benchmarks/data/$(BENCHMARK_SPLIT)/*/*.pdf
NOISE_SOURCE_XML_PATH ?= benchmarks/data/$(BENCHMARK_SPLIT)/*/*.jats.xml
NOISE_LIMIT ?=
NOISE_FILTER_OUT ?= .temp/noise-filter/$(BENCHMARK_SPLIT)

dev-analyze-gold-failures: .require-ANALYZE_FIELD
	$(PYTHON) -m benchmarks.analyze_gold_failures \
		--field $(ANALYZE_FIELD) \
		--run $(SHOW_RUN_A) \
		--data benchmarks/data \
		--split $(BENCHMARK_SPLIT) \
		--method $(SHOW_METHOD) \
		--out $(GOLD_FAILURE_OUT) \
		$(if $(ANALYZE_CORPUS),--corpus $(ANALYZE_CORPUS),) \
		$(if $(ANALYZE_LIMIT),--limit $(ANALYZE_LIMIT),) \
		$(if $(BENCHMARK_PARSER_URL),--parser-url $(BENCHMARK_PARSER_URL),)
	@echo "Report written to $(GOLD_FAILURE_OUT)/report.md"


dev-analyze-field-regressions: .require-ANALYZE_FIELD
	$(PYTHON) -m benchmarks.analyze_field_regressions \
		--field $(ANALYZE_FIELD) \
		--run-a $(SHOW_RUN_A) \
		--run-b $(SHOW_RUN_B) \
		--data benchmarks/data \
		--split $(BENCHMARK_SPLIT) \
		--method $(SHOW_METHOD) \
		--grobid-url $(GROBID_URL) \
		--parser-url $(SCIENCEBEAM_PARSER_URL) \
		--out $(ANALYZE_OUT) \
		$(if $(ANALYZE_CORPUS),--corpus $(ANALYZE_CORPUS),) \
		$(if $(ANALYZE_LIMIT),--limit $(ANALYZE_LIMIT),) \
		$(if $(ANALYZE_CONCURRENCY),--concurrency $(ANALYZE_CONCURRENCY),)
	@echo "Report written to $(ANALYZE_OUT)/report.md"


dev-analyze-noise-filter:
	$(PYTHON) -m benchmarks.analyze_noise_filter \
		--source-path '$(NOISE_SOURCE_PATH)' \
		--source-xml-path '$(NOISE_SOURCE_XML_PATH)' \
		--out $(NOISE_FILTER_OUT) \
		$(if $(NOISE_LIMIT),--limit $(NOISE_LIMIT),) \
		$(ARGS)
	@echo "Report written to $(NOISE_FILTER_OUT)/report.md"


ci-lint:
	$(MAKE) DOCKER_COMPOSE="$(DOCKER_COMPOSE_CI)" docker-lint


ci-pytest:
	$(MAKE) DOCKER_COMPOSE="$(DOCKER_COMPOSE_CI)" docker-pytest


ci-end-to-end:
	$(MAKE) DOCKER_COMPOSE="$(DOCKER_COMPOSE_CI)" docker-end-to-end
	$(MAKE) DOCKER_COMPOSE="$(DOCKER_COMPOSE_CI)" docker-end-to-end-cv


ci-clean:
	$(DOCKER_COMPOSE_CI) down -v
