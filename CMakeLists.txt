cmake_minimum_required(VERSION 3.18)
project(mc_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Release build by default ──────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

# ── Find Python & pybind11 ────────────────────────────────────────────────────
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# pybind11 via pip (python -m pip install pybind11)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 REQUIRED)

# ── Core library (static, reused by tests) ────────────────────────────────────
add_library(mc_core STATIC
  src/monte_carlo.cpp
)
target_include_directories(mc_core PUBLIC src)
target_compile_options(mc_core PRIVATE -Wall -Wextra -O3 -march=native)

# ── Python extension ──────────────────────────────────────────────────────────
pybind11_add_module(mc_engine src/bindings.cpp)
target_link_libraries(mc_engine PRIVATE mc_core)

# Output .so next to python/ so `import mc_engine` works from project root
set_target_properties(mc_engine PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python"
)

# ── Install target (optional: pip install -e .) ───────────────────────────────
install(TARGETS mc_engine DESTINATION .)
