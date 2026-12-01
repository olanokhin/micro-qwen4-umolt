# micro-qwen4 with Wi-Fi on, as in the demo: the engine (micro-qwen4/esp) and the board image loader, plus Wi-Fi,
# HTTP with a token stream (SSE) and mDNS.
set(MQ4 ${CMAKE_CURRENT_SOURCE_DIR}/../../../../esp)
idf_component_register(SRCS "main.c" "${MQ4}/mq4.c" "${MQ4}/mq4_image.c"
                       INCLUDE_DIRS "." "${MQ4}"
                       PRIV_REQUIRES esp_timer heap esp_partition esp_wifi esp_http_server esp_netif esp_event nvs_flash)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)

# Home Wi-Fi (station mode) from the git-ignored experiments/board-bench/wifi/.env, the same file as the P1 firmware
# (WIFI_SSID=..., WIFI_PASS=...). The values end up inside the firmware image: a build made with .env must not be
# published. Without .env the board starts its own network "micro-qwen4".
set(MQ_ENV ${CMAKE_CURRENT_SOURCE_DIR}/../../wifi/.env)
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
        message(STATUS "micro-qwen4: station mode, joins the network from .env")
    endif()
endif()
