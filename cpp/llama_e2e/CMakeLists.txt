# End-to-end check of the llama.cpp patch against a real GGUF model.
#
# Not part of the standalone photon2 build: the patch adds this directory to a
# patched llama.cpp tree (src/CMakeLists.txt, under LLAMA_PHOTON2), where the
# `llama` target and its private headers exist. Build it on request:
#
#   cmake --build <build dir> --target photon2-llama-e2e --parallel 4
#   <build dir>/bin/photon2-llama-e2e -m stories15M-q4_0.gguf

if (NOT TARGET llama)
    message(FATAL_ERROR "cpp/llama_e2e is built from inside a patched llama.cpp tree only")
endif()

add_executable(photon2-llama-e2e EXCLUDE_FROM_ALL photon2_llama_e2e.cpp)

# the photon2 code itself comes with libllama, only the headers are needed here
get_target_property(PHOTON2_E2E_LLAMA_SRC llama SOURCE_DIR)
target_include_directories(photon2-llama-e2e PRIVATE
    "${PHOTON2_E2E_LLAMA_SRC}"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

# llama_context has members that exist with this definition only
target_compile_definitions(photon2-llama-e2e PRIVATE LLAMA_USE_PHOTON2=1)
target_compile_features(photon2-llama-e2e PRIVATE cxx_std_17)
target_link_libraries(photon2-llama-e2e PRIVATE llama)
