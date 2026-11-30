# The engine the Mac checks against MLX (micro-qwen4/esp), with the PIE kernels, and the board image loader.
set(MQ4 ${CMAKE_CURRENT_SOURCE_DIR}/../../../../esp)
idf_component_register(SRCS "main.c" "${MQ4}/mq4.c" "${MQ4}/mq4_image.c"
                       INCLUDE_DIRS "." "${MQ4}"
                       PRIV_REQUIRES esp_timer heap esp_partition)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)
