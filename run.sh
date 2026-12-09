#!/usr/bin/env bash
# Convenience wrapper: run any pipeline command with the ec-wsi environment's python.
# Set EC_PYTHON to the interpreter of that environment if it is not the active one.
#   ./run.sh src/revision_analysis.py
export PY="${EC_PYTHON:-python}"
exec "$PY" "$@"
