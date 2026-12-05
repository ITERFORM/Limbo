// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// limbo/home_path.hpp — default model paths of tests and tools are written home-relative and resolved here.
#pragma once

#include <cstdlib>
#include <string>

namespace limbo {

// "~/x" becomes "$HOME/x"; every other path, and every path when HOME is unset, is returned as it is.
inline std::string home_path(const std::string& p) {
    if (p.rfind("~/", 0) != 0) return p;
    const char* home = std::getenv("HOME");
    return home && *home ? home + p.substr(1) : p;
}

}  // namespace limbo
