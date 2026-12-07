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

    add_executable(test-indexexec-stock-parity test-indexexec-stock-parity.cpp)
    if (TARGET ggml-cpu)
        set(INDEXEXEC_TEST_CPU_TARGET ggml-cpu)
    elseif (TARGET ggml::ggml-cpu)
        set(INDEXEXEC_TEST_CPU_TARGET ggml::ggml-cpu)
    else()
        message(FATAL_ERROR "IndexExec stock parity test requires the GGML CPU backend target")
    endif()
    target_link_libraries(test-indexexec-stock-parity PRIVATE ${INDEXEXEC_TEST_CPU_TARGET} ggml)
    target_include_directories(test-indexexec-stock-parity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu)
    target_compile_features(test-indexexec-stock-parity PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-indexexec-stock-parity PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME test-indexexec-stock-parity COMMAND test-indexexec-stock-parity)

    add_executable(test-indexexec-graph test-indexexec-graph.cpp)
    target_link_libraries(test-indexexec-graph PRIVATE ${INDEXEXEC_TEST_CPU_TARGET} ggml)
    target_compile_features(test-indexexec-graph PRIVATE cxx_std_17)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test-indexexec-graph PRIVATE -ffp-contract=off -fno-fast-math)
        target_compile_options(test-indexexec-native PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    add_test(NAME test-indexexec-graph COMMAND test-indexexec-graph)
    set_tests_properties(test-indexexec-graph PROPERTIES
        ENVIRONMENT "GGML_CPU_INDEXEXEC_ACT_PREFILL=q8;GGML_CPU_INDEXEXEC_ACT_DECODE=q8;GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2=0;GGML_CPU_INDEXEXEC_MASK32_PAIR=0;LLAMA_CPU_GPU_MOE_EXPERT_SPLIT=0")
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
        EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../src/ggml-cpu/indexexec-q8-prepare-avx2.h")
        add_test(NAME test-indexexec-graph-fast-q8 COMMAND test-indexexec-graph)
        set_tests_properties(test-indexexec-graph-fast-q8 PROPERTIES
            ENVIRONMENT "GGML_CPU_INDEXEXEC_ACT_PREFILL=q8;GGML_CPU_INDEXEXEC_ACT_DECODE=q8;GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2=1;GGML_CPU_INDEXEXEC_MASK32_PAIR=0;LLAMA_CPU_GPU_MOE_EXPERT_SPLIT=0")
        add_test(NAME test-indexexec-graph-pair COMMAND test-indexexec-graph)
        set_tests_properties(test-indexexec-graph-pair PROPERTIES
            ENVIRONMENT "GGML_CPU_INDEXEXEC_ACT_PREFILL=q8;GGML_CPU_INDEXEXEC_ACT_DECODE=q8;GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2=0;GGML_CPU_INDEXEXEC_MASK32_PAIR=1;LLAMA_CPU_GPU_MOE_EXPERT_SPLIT=0")
    endif()

endif()
