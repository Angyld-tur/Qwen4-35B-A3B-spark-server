#!/bin/sh
# Starts the server with config.toml; arguments are passed on:  ./start.sh user add NAME
cd "$(dirname "$0")"
exec build/qwen4-spark --config "${QWEN4_CONFIG:-config.toml}" "$@"
