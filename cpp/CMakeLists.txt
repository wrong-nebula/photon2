cmake_minimum_required(VERSION 3.16)

project(photon2_ggml
    VERSION 0.1.0
    DESCRIPTION "Zero-dependency C++17 llama.cpp / GGML ABI bridge for IPC-PHOTON v1"
    LANGUAGES C CXX
)

option(PHOTON2_BUILD_SHARED "Build shared libphoton2_ggml alongside static library" ON)
option(PHOTON2_BUILD_TESTS  "Build C++17 test_ggml_adapter CTest target" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

set(PHOTON2_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")
set(PHOTON2_CORE_C      "${CMAKE_CURRENT_SOURCE_DIR}/../csrc/photon2_core.c")

# Compile the portable C11 compute kernels (k8v4, RoPE, Semigroup, Zero-Breaker,
# 64-bit byte-engram hash). Rename the minimal C placeholder lifecycle stubs so
# photon2_ggml_adapter.cpp provides the full thread-safe C ABI lifecycle symbols.
add_library(photon2_core_kernels OBJECT "${PHOTON2_CORE_C}")
set_target_properties(photon2_core_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)
target_include_directories(photon2_core_kernels PRIVATE "${PHOTON2_INCLUDE_DIR}")
target_compile_definitions(photon2_core_kernels PRIVATE
    p2_cache_open=p2_core_stub_cache_open
    p2_cache_close=p2_core_stub_cache_close
    p2_radix_match=p2_core_stub_radix_match
    p2_scratchpad_fork=p2_core_stub_scratchpad_fork
    p2_scratchpad_promote_k8v4=p2_core_stub_scratchpad_promote_k8v4
    p2_scratchpad_release=p2_core_stub_scratchpad_release
)

if (MSVC)
    target_compile_options(photon2_core_kernels PRIVATE /W4 /WX)
else()
    target_compile_options(photon2_core_kernels PRIVATE -Wall -Wextra -Werror)
endif()

# Static library: libphoton2_ggml.a
add_library(photon2_ggml STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/photon2_ggml_adapter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/llama_photon2_hook.cpp"
    $<TARGET_OBJECTS:photon2_core_kernels>
)
set_target_properties(photon2_ggml PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
target_include_directories(photon2_ggml PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PHOTON2_INCLUDE_DIR}"
)
target_link_libraries(photon2_ggml PUBLIC Threads::Threads)
if (UNIX AND NOT APPLE)
    target_link_libraries(photon2_ggml PUBLIC m)
endif()
if (MSVC)
    target_compile_options(photon2_ggml PRIVATE /W4 /WX)
else()
    target_compile_options(photon2_ggml PRIVATE -Wall -Wextra -Werror)
endif()

add_library(photon2::ggml ALIAS photon2_ggml)

# Optional shared library: libphoton2_ggml.{so,dylib,dll}
if (PHOTON2_BUILD_SHARED)
    add_library(photon2_ggml_shared SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/photon2_ggml_adapter.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/llama_photon2_hook.cpp"
        $<TARGET_OBJECTS:photon2_core_kernels>
    )
    set_target_properties(photon2_ggml_shared PROPERTIES
        OUTPUT_NAME photon2_ggml
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(photon2_ggml_shared PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${PHOTON2_INCLUDE_DIR}"
    )
    target_link_libraries(photon2_ggml_shared PUBLIC Threads::Threads)
    if (UNIX AND NOT APPLE)
        target_link_libraries(photon2_ggml_shared PUBLIC m)
    endif()
    if (MSVC)
        target_compile_options(photon2_ggml_shared PRIVATE /W4 /WX)
    else()
        target_compile_options(photon2_ggml_shared PRIVATE -Wall -Wextra -Werror)
    endif()
    add_library(photon2::ggml_shared ALIAS photon2_ggml_shared)
endif()

# Standalone CTest verification binaries
if (PHOTON2_BUILD_TESTS)
    include(CTest)
    add_executable(test_ggml_adapter
        "${CMAKE_CURRENT_SOURCE_DIR}/test_ggml_adapter.cpp"
    )
    target_link_libraries(test_ggml_adapter PRIVATE photon2::ggml)
    if (MSVC)
        target_compile_options(test_ggml_adapter PRIVATE /W4 /WX)
    else()
        target_compile_options(test_ggml_adapter PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_ggml_adapter COMMAND test_ggml_adapter)

    add_executable(test_llama_hook
        "${CMAKE_CURRENT_SOURCE_DIR}/test_llama_hook.cpp"
    )
    target_link_libraries(test_llama_hook PRIVATE photon2::ggml)
    if (MSVC)
        target_compile_options(test_llama_hook PRIVATE /W4 /WX)
    else()
        target_compile_options(test_llama_hook PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_llama_hook COMMAND test_llama_hook)
endif()
