set(MQ ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../micro-qwen3-esp32/firmware)
# The same microqwen.c that runs on the Mac (firmware/microqwen.c). On the ESP32-S3: PIE vector kernel (MQ_PIE),
# aligned buffers in internal SRAM (MQ_ESP32). Web demo: Wi-Fi access point + HTTP + SSE,
# the index.html page is embedded in the firmware.
idf_component_register(SRCS "main.c" "${MQ}/microqwen.c"
                       INCLUDE_DIRS "." "${MQ}"
                       EMBED_TXTFILES "index.html"
                       PRIV_REQUIRES esp_partition esp_timer driver esp_driver_usb_serial_jtag vfs spi_flash heap
                                     esp_wifi esp_http_server esp_netif esp_event nvs_flash)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function -ffp-contract=off)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)

# Home Wi-Fi (station mode) for lab tests: if ../.env exists (it is git-ignored), the board joins that network instead
# of starting its own access point. .env holds two lines: WIFI_SSID=... and WIFI_PASS=... (see .env.example).
# The values end up inside the firmware image, so a build made with .env must not be published.
set(MQ_ENV ${CMAKE_CURRENT_SOURCE_DIR}/../.env)
if(DEFINED ENV{MQ_ENV_FILE})            # another file, for build checks with made-up values
    set(MQ_ENV $ENV{MQ_ENV_FILE})
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${MQ_ENV})
if(EXISTS ${MQ_ENV})
    foreach(KEY WIFI_SSID WIFI_PASS)
        file(STRINGS ${MQ_ENV} LINE REGEX "^${KEY}=" LIMIT_COUNT 1)
        string(REGEX REPLACE "^${KEY}=" "" VAL "${LINE}")
        string(STRIP "${VAL}" VAL)
        string(REPLACE "\\" "\\\\" VAL "${VAL}")
        string(REPLACE "\"" "\\\"" VAL "${VAL}")
        set(MQ_${KEY} "${VAL}")
    endforeach()
    if(MQ_WIFI_SSID)
        target_compile_definitions(${COMPONENT_LIB} PRIVATE "MQ_STA_SSID=\"${MQ_WIFI_SSID}\"" "MQ_STA_PASS=\"${MQ_WIFI_PASS}\"")
        message(STATUS "micro-qwen: station mode, joins the network from .env")
    endif()
endif()
