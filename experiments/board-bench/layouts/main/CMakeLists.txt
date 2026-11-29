# The engine is the one the Mac checks against MLX: micro-qwen4/esp (mq4.c, mq4_build.c), with the PIE kernels.
set(MQ4 ${CMAKE_CURRENT_SOURCE_DIR}/../../../../esp)
idf_component_register(SRCS "main.c" "${MQ4}/mq4.c" "${MQ4}/mq4_build.c"
                       INCLUDE_DIRS "." "${MQ4}"
                       PRIV_REQUIRES esp_timer heap)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)
