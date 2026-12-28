#!/usr/bin/env bash
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# UI ratchet wrapper: runs the gate tests, the frontend's unit tests, then scripts/check-ui.mjs. Needs `pnpm -C frontend install`.
set -euo pipefail
cd "$(dirname "$0")/.."
node --test --test-reporter=dot scripts/check-ui.test.mjs
pnpm -C frontend --silent test > /dev/null || pnpm -C frontend test
node scripts/check-ui.mjs
