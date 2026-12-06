#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# Inkling-2-Mini (inkling2_loop, its own device pass, one conversation): DSpark.
. "$(dirname "$0")/_common.sh"
exec "$BIN" -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL "${args[@]}" "$@"
