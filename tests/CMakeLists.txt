if (GGML_INDEXEXEC_NATIVE)
    set(INDEXEXEC_TEST_ASM)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        list(APPEND INDEXEXEC_TEST_ASM
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu/native-asm/indexed_mask32_avx2.S
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu/native-asm/indexed_struct32_qr128.S)
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        list(APPEND INDEXEXEC_TEST_ASM
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu/native-asm/indexed_mask32_neon.S
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu/native-asm/indexed_struct32_neon.S)
    endif()

    add_executable(test-indexexec-native
        test-indexexec-native.cpp
        ${INDEXEXEC_TEST_ASM})
    target_include_directories(test-indexexec-native PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu)
    target_compile_features(test-indexexec-native PRIVATE cxx_std_17)
    target_compile_definitions(test-indexexec-native PRIVATE IX_NATIVE_EXISTING_ASM=1)
    add_test(NAME test-indexexec-native COMMAND test-indexexec-native)

endif()
