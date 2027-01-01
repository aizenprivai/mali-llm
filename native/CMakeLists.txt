cmake_minimum_required(VERSION 3.22.1)
project(mali_llm_jni LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

get_filename_component(MALI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_library(mali_llm_jni SHARED
    "${MALI_ROOT}/src/vk_ctx.c"
    "${MALI_ROOT}/src/ufs_stream.c"
    "${MALI_ROOT}/src/engram_stream.c"
    "${MALI_ROOT}/src/expert_cache.c"
    "${MALI_ROOT}/src/sampler.c"
    "${MALI_ROOT}/src/tokenizer.c"
    "${MALI_ROOT}/src/model_qwen3.c"
    "${MALI_ROOT}/src/model_qwen4.c"
    "${MALI_ROOT}/src/model_minicpm5.c"
    "${MALI_ROOT}/src/model_manager.c"
    "${MALI_ROOT}/jni/mali_llm_jni.c"
)

target_include_directories(mali_llm_jni PRIVATE
    "${MALI_ROOT}/src"
)

target_compile_options(mali_llm_jni PRIVATE
    -O3
    -Wall
    -Wextra
    -fvisibility=hidden
)

if(ANDROID)
    find_library(VULKAN_LIB vulkan REQUIRED)
    find_library(LOG_LIB log REQUIRED)
    target_link_options(mali_llm_jni PRIVATE -Wl,-z,max-page-size=16384)
    target_link_libraries(mali_llm_jni PRIVATE
        ${VULKAN_LIB}
        ${LOG_LIB}
        m
    )
else()
    target_link_libraries(mali_llm_jni PRIVATE vulkan m pthread)
endif()
