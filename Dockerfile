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
        tesseract-ocr-eng \
        libtesseract-dev \
        libleptonica-dev \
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

# temporary workaround for tesserocr https://github.com/sirfz/tesserocr/issues/165
ENV LC_ALL=C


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


# runtime image
FROM base AS runtime

# whole, because pypdfium2's dist-info carries PDFium's licence and those of its
# dependencies, which have to ship with a binary distribution of them
COPY --from=builder /opt/venv /opt/venv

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


# runtime-cv image
# The cv models run in the plain runtime image, so this differs from it only by
# the tesseract system libraries the ocr matcher would need. The tags are kept
# so that whoever pulls `:latest-cv` keeps getting a working image.
FROM base AS runtime-cv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libtesseract-dev \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# whole, because pypdfium2's dist-info carries PDFium's licence and those of its
# dependencies, which have to ship with a binary distribution of them
COPY --from=builder /opt/venv /opt/venv

COPY sciencebeam_parser ./sciencebeam_parser
COPY delft ./delft

COPY docker/entrypoint.sh ./docker/entrypoint.sh

ENV SCIENCEBEAM_DELFT_MAX_SEQUENCE_LENGTH=2000
ENV SCIENCEBEAM_DELFT_INPUT_WINDOW_STRIDE=1800
# torch would otherwise pick CUDA whenever the host happens to expose a GPU
ENV SCIENCEBEAM_DELFT_DEVICE=cpu

# temporary workaround for tesserocr https://github.com/sirfz/tesserocr/issues/165
ENV LC_ALL=C

# `logs/server.log` in the logging config is relative to this directory, and
# the caches follow HOME
ENV HOME=/home/sciencebeam
RUN mkdir -p "${HOME}/.cache" logs \
    && chown -R sciencebeam:sciencebeam "${HOME}" logs

USER sciencebeam

RUN test -w logs && test -w "${HOME}/.cache" && python --version

CMD [ "--port=8070", "--host=0.0.0.0" ]
ENTRYPOINT ["/usr/bin/dumb-init", "--", "/opt/sciencebeam_parser/docker/entrypoint.sh"]
