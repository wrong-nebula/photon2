# End-to-end check of the llama.cpp patch against a real GGUF model.
#
# Not part of the standalone photon2 build: the patch adds this directory to a
# patched llama.cpp tree (src/CMakeLists.txt, under LLAMA_PHOTON2), where the
# `llama` target and its private headers exist. Build it on request:
#
#   cmake --build <build dir> --target photon2-llama-e2e photon2-llama-needle --parallel 4
#   <build dir>/bin/photon2-llama-e2e -m stories15M-q4_0.gguf
#   <build dir>/bin/photon2-llama-needle -m chat-model.gguf --doc-file data/needle_doc.txt --qa-file data/needle_qa.tsv

if (NOT TARGET llama)
    message(FATAL_ERROR "cpp/llama_e2e is built from inside a patched llama.cpp tree only")
endif()

# photon2-llama-e2e:    self-contained check on a tiny model (CI)
# photon2-llama-needle: needle question answering on a chat model, with a document and questions from files
foreach(PHOTON2_E2E_NAME e2e needle)
    set(PHOTON2_E2E_TARGET photon2-llama-${PHOTON2_E2E_NAME})

    add_executable(${PHOTON2_E2E_TARGET} EXCLUDE_FROM_ALL photon2_llama_${PHOTON2_E2E_NAME}.cpp)

    # the photon2 code itself comes with libllama, only the headers are needed here
    get_target_property(PHOTON2_E2E_LLAMA_SRC llama SOURCE_DIR)
    target_include_directories(${PHOTON2_E2E_TARGET} PRIVATE
        "${PHOTON2_E2E_LLAMA_SRC}"
        "${CMAKE_CURRENT_SOURCE_DIR}/.."
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    )

    # llama_context has members that exist with this definition only
    target_compile_definitions(${PHOTON2_E2E_TARGET} PRIVATE LLAMA_USE_PHOTON2=1)
    target_compile_features(${PHOTON2_E2E_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${PHOTON2_E2E_TARGET} PRIVATE llama)
endforeach()
