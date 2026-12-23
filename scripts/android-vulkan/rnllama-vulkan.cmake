# Adapter for llama.rn's existing monolithic core. No second ggml runtime.
include_guard(GLOBAL)

function(rnllama_add_vulkan target_name)
    if (NOT ANDROID OR NOT ANDROID_ABI STREQUAL "arm64-v8a")
        message(FATAL_ERROR "The Vulkan experiment requires Android arm64-v8a")
    endif()
    if (NOT CMAKE_HOST_SYSTEM_NAME MATCHES "^(Windows|Linux)$")
        message(FATAL_ERROR "Initial Vulkan host-tool setup is Windows or Linux only")
    endif()
    # AGP invokes Ninja directly; Gradle's worker limit does not constrain it.
    # Each generator can start up to 16 glslc children of its own.
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS
        pocketpal_vulkan_shaders=1 pocketpal_vulkan_compile=2)
    set_property(TARGET ${target_name} PROPERTY JOB_POOL_COMPILE pocketpal_vulkan_compile)
    set(vk_dir "${RNLLAMA_LLAMA_CPP_DIR}/ggml/src/ggml-vulkan")
    set(shader_dir "${vk_dir}/vulkan-shaders")
    set(prepared_file "${RNLLAMA_ROOT_DIR}/android-vulkan-prepared.json")
    if (NOT EXISTS "${prepared_file}" OR NOT EXISTS "${vk_dir}/ggml-vulkan.cpp")
        message(FATAL_ERROR "Run node scripts/prepare-android-vulkan.js first")
    endif()
    file(READ "${prepared_file}" prepared)
    string(JSON host_c GET "${prepared}" hostC)
    string(JSON host_cxx GET "${prepared}" hostCxx)
    string(JSON glslc GET "${prepared}" glslc)
    set(integer_dot OFF)
    if (DEFINED RNLLAMA_VULKAN_DOT_GLSLC AND NOT RNLLAMA_VULKAN_DOT_GLSLC STREQUAL "")
        if (NOT EXISTS "${RNLLAMA_VULKAN_DOT_GLSLC}")
            message(FATAL_ERROR "Experimental integer-dot glslc not found")
        endif()
        file(SHA256 "${RNLLAMA_VULKAN_DOT_GLSLC}" dot_glslc_sha256)
        if (NOT dot_glslc_sha256 STREQUAL "644fe20877b3f54bc8ec7b421632db56f04555f3251bd053919d87e157ad856f")
            message(FATAL_ERROR "Experimental integer-dot glslc SHA256 mismatch")
        endif()
        set(glslc "${RNLLAMA_VULKAN_DOT_GLSLC}")
        execute_process(
            COMMAND "${glslc}" -fshader-stage=compute --target-env=vulkan1.3
                -o "${CMAKE_CURRENT_BINARY_DIR}/${target_name}-integer-dot-feature.spv"
                "${shader_dir}/feature-tests/integer_dot.comp"
            RESULT_VARIABLE dot_probe_result ERROR_VARIABLE dot_probe_error)
        if (NOT "${dot_probe_result}" STREQUAL "0")
            message(FATAL_ERROR "Experimental integer-dot glslc feature test failed: ${dot_probe_error}")
        endif()
        set(integer_dot ON)
    endif()
    foreach(tool IN ITEMS "${host_c}" "${host_cxx}" "${glslc}")
        if (NOT EXISTS "${tool}")
            message(FATAL_ERROR "Missing Vulkan host tool: ${tool}")
        endif()
    endforeach()
    set(cooperative_matrix OFF)
    if (RNLLAMA_VULKAN_COOPERATIVE_MATRIX)
        if (NOT integer_dot)
            message(FATAL_ERROR "Cooperative matrix Probe requires the pinned integer-dot shader compiler")
        endif()
        execute_process(
            COMMAND "${glslc}" -fshader-stage=compute --target-env=vulkan1.2
                -o "${CMAKE_CURRENT_BINARY_DIR}/${target_name}-coopmat-feature.spv"
                "${shader_dir}/feature-tests/coopmat.comp"
            RESULT_VARIABLE coopmat_probe_result ERROR_VARIABLE coopmat_probe_error)
        if (NOT "${coopmat_probe_result}" STREQUAL "0")
            message(FATAL_ERROR "Cooperative matrix glslc feature test failed: ${coopmat_probe_error}")
        endif()
        set(cooperative_matrix ON)
    endif()
    find_library(vulkan_loader vulkan REQUIRED)
    # Vulkan C and Hpp headers come from the same pinned 1.3.275 checkout.
    target_include_directories(${target_name} BEFORE PRIVATE
        "${RNLLAMA_ROOT_DIR}/vendor/Vulkan-Headers/include"
        "${RNLLAMA_ROOT_DIR}/vendor/SPIRV-Headers/include")
    target_compile_definitions(${target_name} PRIVATE GGML_USE_VULKAN)
    if (integer_dot)
        target_compile_definitions(${target_name} PRIVATE GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT)
    endif()
    if (cooperative_matrix)
        target_compile_definitions(${target_name} PRIVATE GGML_VULKAN_COOPMAT_GLSLC_SUPPORT)
    endif()
    target_link_libraries(${target_name} PRIVATE ${vulkan_loader} ${CMAKE_DL_LIBS})

    # Keep the host compiler out of the Android toolchain.
    include(ExternalProject)
    set(host_build "${CMAKE_CURRENT_BINARY_DIR}/vulkan-host")
    ExternalProject_Add(pocketpal-vulkan-shaders-gen
        SOURCE_DIR "${shader_dir}"
        BINARY_DIR "${host_build}"
        CMAKE_ARGS
            "-DCMAKE_BUILD_TYPE=Release"
            "-DCMAKE_C_COMPILER=${host_c}"
            "-DCMAKE_CXX_COMPILER=${host_cxx}"
            "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DCMAKE_EXE_LINKER_FLAGS=$<IF:$<BOOL:${CMAKE_HOST_WIN32}>,-static,>"
            "-DGGML_VULKAN_COOPMAT_GLSLC_SUPPORT=${cooperative_matrix}"
            "-DGGML_VULKAN_COOPMAT2_GLSLC_SUPPORT=OFF"
            "-DGGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT=OFF"
            "-DGGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT=${integer_dot}"
            "-DGGML_VULKAN_BFLOAT16_GLSLC_SUPPORT=OFF"
            "-DGGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT=OFF"
            "-DGGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT=OFF"
        BUILD_COMMAND ${CMAKE_COMMAND} --build . --parallel 2
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS "${host_build}/vulkan-shaders-gen${CMAKE_HOST_EXECUTABLE_SUFFIX}")
    
    set(generator "${host_build}/vulkan-shaders-gen${CMAKE_HOST_EXECUTABLE_SUFFIX}")
    set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan-generated")
    set(header "${generated_dir}/ggml-vulkan-shaders.hpp")
    set(spv_dir "${generated_dir}/spv")
    file(MAKE_DIRECTORY "${generated_dir}" "${spv_dir}")
    file(GLOB generator_sources CONFIGURE_DEPENDS "${shader_dir}/*.cpp" "${shader_dir}/*.h")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${generator}" --output-dir "${spv_dir}" --target-hpp "${header}"
        DEPENDS "${generator}" ${generator_sources} pocketpal-vulkan-shaders-gen
        JOB_POOL pocketpal_vulkan_shaders
        VERBATIM)
    target_sources(${target_name} PRIVATE
        "${vk_dir}/ggml-vulkan.cpp"
        "${vk_dir}/ggml-vulkan-buffers.cpp"
        "${vk_dir}/ggml-vulkan-comm.cpp"
        "${vk_dir}/ggml-vulkan-debug.cpp"
        "${header}")
    file(GLOB shader_sources CONFIGURE_DEPENDS "${shader_dir}/*.comp")
    foreach(shader IN LISTS shader_sources)
        get_filename_component(name "${shader}" NAME)
        set(output "${generated_dir}/${name}.cpp")
        add_custom_command(OUTPUT "${output}"
            COMMAND "${generator}" --glslc "${glslc}" --source "${shader}"
                --output-dir "${spv_dir}" --target-hpp "${header}" --target-cpp "${output}"
            DEPENDS "${shader}" "${header}" "${glslc}" "${generator}" ${generator_sources} pocketpal-vulkan-shaders-gen
            DEPFILE "${output}.d"
            JOB_POOL pocketpal_vulkan_shaders
            VERBATIM)
        target_sources(${target_name} PRIVATE "${output}")
    endforeach()
    target_include_directories(${target_name} PRIVATE "${generated_dir}")
    message(STATUS "PocketPal GGML_VULKAN=ON in ${target_name}; CPU retained; integer-dot=${integer_dot}; cooperative-matrix=${cooperative_matrix}")
endfunction()
