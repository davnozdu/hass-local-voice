#!/usr/bin/with-contenv bashio
# Startup of the local intent model. Nothing is published outside the add-on network:
# Home Assistant reaches this container as http://local-llm:8080, the LAN cannot.
set -e

MODEL_URL="$(bashio::config 'model_url')"
MODEL_SHA="$(bashio::config 'model_sha256')"
THREADS="$(bashio::config 'threads')"
CONTEXT="$(bashio::config 'context')"
PARALLEL="$(bashio::config 'parallel')"

FILE="/data/$(basename "${MODEL_URL}")"

if [ ! -f "${FILE}" ]; then
    bashio::log.info "Downloading ${MODEL_URL}"
    curl -fL --retry 3 -o "${FILE}.part" "${MODEL_URL}"
    mv "${FILE}.part" "${FILE}"
fi

if [ -n "${MODEL_SHA}" ]; then
    ACTUAL="$(sha256sum "${FILE}" | cut -d' ' -f1)"
    if [ "${ACTUAL}" != "${MODEL_SHA}" ]; then
        bashio::log.error "Checksum mismatch: ${ACTUAL}"
        exit 1
    fi
fi

bashio::log.info "Starting llama-server on :8080 (${THREADS} threads, ctx ${CONTEXT})"
exec llama-server \
    --model "${FILE}" \
    --host 0.0.0.0 \
    --port 8080 \
    --ctx-size "${CONTEXT}" \
    --threads "${THREADS}" \
    --parallel "${PARALLEL}" \
    --jinja \
    --no-webui \
    --log-colors off
