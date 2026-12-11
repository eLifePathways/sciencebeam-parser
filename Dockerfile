FROM ghcr.io/astral-sh/uv:python3.11-bookworm AS base


# shared between builder and runtime image
RUN apt-get update \
    && apt-get install --assume-yes --no-install-recommends \
        dumb-init \
        libgl1 \
        build-essential \
        # install LibreOffice Write to convert Word to PDF
        # also install fonts and fontconfig to provide common fonts
        # or configuration to their alternatives
        libreoffice-writer \
        python3-uno \
        fonts-liberation \
        fonts-liberation2 \
        fonts-crosextra-carlito \
        fonts-crosextra-caladea \
        fontconfig \
    && rm -rf /var/lib/apt/lists/*

# set and check UNO_PATH, UNO_PYTHON_PATH and UNO_OFFICE_BINARY_PATH
ENV UNO_PATH=/usr/lib/python3/dist-packages
ENV UNO_PYTHON_PATH=/usr/local/bin/python3.11
ENV UNO_OFFICE_BINARY_PATH=/usr/lib/libreoffice/program/soffice.bin
RUN \
  echo "UNO_PATH: ${UNO_PATH}" \
  && ls -l "${UNO_PATH}" \
  && echo "UNO_PYTHON_PATH: ${UNO_PYTHON_PATH}" \
  && PYTHONPATH="${UNO_PATH}" "${UNO_PYTHON_PATH}" -c 'import uno, unohelper' \
  && echo "UNO_OFFICE_BINARY_PATH: ${UNO_OFFICE_BINARY_PATH}" \
  && ls -l "${UNO_OFFICE_BINARY_PATH}"

RUN groupadd --gid 10001 sciencebeam \
    && useradd --uid 10001 --gid 10001 --no-log-init --create-home --home-dir /home/sciencebeam sciencebeam

WORKDIR /opt/sciencebeam_parser

ENV VENV=/opt/venv
ENV VIRTUAL_ENV=${VENV} PYTHONUSERBASE=${VENV} PATH=${VENV}/bin:$PATH


# builder
FROM base AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
    && rm -rf /var/lib/apt/lists/*

ENV UV_HTTP_TIMEOUT=120

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --active --frozen \
    --no-dev \
    --extra cpu \
    --extra delft


# dev image
FROM builder AS dev

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --active --frozen \
    --group benchmark \
    --dev \
    --extra cpu \
    --extra delft \
    --extra telemetry

COPY sciencebeam_parser ./sciencebeam_parser
COPY delft ./delft

COPY tests ./tests
COPY test-data ./test-data
COPY benchmarks ./benchmarks
COPY scripts/dev ./scripts/dev
COPY docs ./docs
COPY .flake8 .pylintrc README.md ./


# python-dist-builder
FROM dev AS python-dist-builder

ARG python_package_version
RUN echo "Setting version to: $python_package_version" && \
    if [ -n "$python_package_version" ]; then uv version "$python_package_version"; fi
RUN python scripts/dev/update_readme.py \
    --source=./docs/python_library.md \
    --target=./docs/generated_python_library.md \
    --source-base-path=docs \
    --link-prefix=https://github.com/elifesciences/sciencebeam-parser/blob/main
RUN ls -lR sciencebeam_parser/resources &&\
    uv build --verbose && \
    ls -l dist


# python-dist
FROM scratch AS python-dist

WORKDIR /dist

COPY --from=python-dist-builder /opt/sciencebeam_parser/dist /dist


# lint-flake8
FROM dev AS lint-flake8

RUN python -m flake8 sciencebeam_parser tests benchmarks


# lint-pylint
FROM dev AS lint-pylint

RUN python -m pylint sciencebeam_parser tests benchmarks


# lint-mypy
FROM dev AS lint-mypy

RUN python -m mypy


# pytest
FROM dev AS pytest

RUN python -m pytest -p no:cacheprovider --ignore=tests/service/static


# ui-tests
FROM dev AS ui-tests

COPY --from=node:24-bookworm-slim /usr/local/bin/node /usr/local/bin/node

RUN python -m pytest -p no:cacheprovider tests/service/static


# end-to-end-tests
FROM dev AS end-to-end-tests

RUN ./scripts/dev/start-and-run-end-to-end-tests.sh


# baked-artefacts-list
FROM builder AS baked-artefacts-list

COPY sciencebeam_parser ./sciencebeam_parser
RUN python -m sciencebeam_parser.baking.bake list --output /opt/baked-artefacts-list/artefacts.json


# baked-artefacts-fetch
# Takes the list and the one module that fetches it, not the package: the list
# is copied by content, so the fetch is reused until the artefacts change.
FROM builder AS baked-artefacts-fetch

ENV BAKED_ARTEFACTS_DIR=/opt/sciencebeam_parser/artefacts

COPY docker/baked-artefact-licences.json sciencebeam_parser/baking/fetch.py /opt/baked-artefacts-fetch/
COPY --from=baked-artefacts-list /opt/baked-artefacts-list/artefacts.json /opt/baked-artefacts-fetch/
RUN python /opt/baked-artefacts-fetch/fetch.py \
    --artefacts /opt/baked-artefacts-fetch/artefacts.json \
    --licences /opt/baked-artefacts-fetch/baked-artefact-licences.json \
    --download-dir "${BAKED_ARTEFACTS_DIR}/downloads" \
    --hf-home "${BAKED_ARTEFACTS_DIR}/huggingface" \
    --licence-dir "${BAKED_ARTEFACTS_DIR}/licences"


# baked-artefacts
FROM baked-artefacts-fetch AS baked-artefacts

COPY sciencebeam_parser ./sciencebeam_parser
COPY delft ./delft

ENV SCIENCEBEAM_PARSER__DOWNLOAD_DIR=${BAKED_ARTEFACTS_DIR}/downloads
ENV HF_HOME=${BAKED_ARTEFACTS_DIR}/huggingface
RUN --network=none python -m sciencebeam_parser.baking.bake warm \
    --artefacts-dir "${BAKED_ARTEFACTS_DIR}" \
    --written-files-dir /opt/baked-artefacts-written


# runtime image
FROM base AS runtime

# whole, because pypdfium2's dist-info carries PDFium's licence and those of its
# dependencies, which have to ship with a binary distribution of them
COPY --from=builder /opt/venv /opt/venv

ENV BAKED_ARTEFACTS_DIR=/opt/sciencebeam_parser/artefacts
COPY --from=baked-artefacts-fetch --chown=sciencebeam:sciencebeam \
    /opt/sciencebeam_parser/artefacts /opt/sciencebeam_parser/artefacts
# what loading the models built, such as the wapiti binary
COPY --from=baked-artefacts --chown=sciencebeam:sciencebeam \
    /opt/baked-artefacts-written /opt/sciencebeam_parser/artefacts
ENV SCIENCEBEAM_PARSER__DOWNLOAD_DIR=${BAKED_ARTEFACTS_DIR}/downloads
ENV HF_HOME=${BAKED_ARTEFACTS_DIR}/huggingface

COPY sciencebeam_parser ./sciencebeam_parser
COPY delft ./delft

COPY docker/entrypoint.sh ./docker/entrypoint.sh

ENV SCIENCEBEAM_DELFT_MAX_SEQUENCE_LENGTH=2000
ENV SCIENCEBEAM_DELFT_INPUT_WINDOW_STRIDE=1800
# torch would otherwise pick CUDA whenever the host happens to expose a GPU
ENV SCIENCEBEAM_DELFT_DEVICE=cpu

# `logs/server.log` in the logging config is relative to this directory, and
# the caches follow HOME
ENV HOME=/home/sciencebeam
RUN mkdir -p "${HOME}/.cache" logs \
    && chown -R sciencebeam:sciencebeam "${HOME}" logs

USER sciencebeam

RUN test -w logs && test -w "${HOME}/.cache" && python --version

CMD [ "--port=8070", "--host=0.0.0.0" ]
ENTRYPOINT ["/usr/bin/dumb-init", "--", "/opt/sciencebeam_parser/docker/entrypoint.sh"]


# runtime-check
# Loads every baked model the way the deployment would: offline, as the
# service user, with no home directory to write to.
FROM runtime AS runtime-check

RUN --network=none HOME=/nonexistent python -m sciencebeam_parser.baking.bake warm \
    --artefacts-dir "${BAKED_ARTEFACTS_DIR}" \
    --fail-if-written

