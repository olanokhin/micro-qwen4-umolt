# The W4R row kernel is the one the board runs: micro-qwen3-esp32/firmware/microqwen.c with the PIE path.
set(MQ ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../micro-qwen3-esp32/firmware)
idf_component_register(SRCS "main.c" "${MQ}/microqwen.c"
                       INCLUDE_DIRS "." "${MQ}"
                       PRIV_REQUIRES esp_partition esp_timer spi_flash heap)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function -ffp-contract=off)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)
