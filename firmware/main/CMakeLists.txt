# micro-qwen4-UMoLT web demo: the engine (../../esp), the board image loader, the text side of micro-qwen3's engine
# (components/mqtext), Wi-Fi, HTTP with a token stream (SSE) and the USB console. The page is embedded.
set(MQ4 ${CMAKE_CURRENT_SOURCE_DIR}/../../esp)
idf_component_register(SRCS "main.c" "${MQ4}/mq4.c" "${MQ4}/mq4_image.c"
                       INCLUDE_DIRS "." "${MQ4}"
                       EMBED_TXTFILES "index.html"
                       PRIV_REQUIRES mqtext esp_timer heap esp_partition esp_wifi esp_http_server esp_netif esp_event
                                     nvs_flash driver esp_driver_usb_serial_jtag vfs)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function)
target_compile_definitions(${COMPONENT_LIB} PRIVATE MQ_ESP32=1 MQ_PIE=1)

# Optional home Wi-Fi (station mode) from the git-ignored firmware/.env (WIFI_SSID=..., WIFI_PASS=...). The values end
# up inside the firmware image: a build made with .env must never be published. Without .env (the default, and the
# only way release.sh builds) the board starts its own network "micro-qwen4".
set(MQ_ENV ${CMAKE_CURRENT_SOURCE_DIR}/../.env)
# reconfigure when .env changes, and also when it appears or goes away (the folder's time changes then)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${MQ_ENV} ${CMAKE_CURRENT_SOURCE_DIR}/..)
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
        message(WARNING "micro-qwen4: station mode from firmware/.env. This build holds your Wi-Fi password: do not publish it.")
    endif()
endif()
