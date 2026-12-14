# The text side of micro-qwen3's engine (microqwen.c): BPE encoding, word bias, spelling automaton, sampling.
# Its own component, so it builds as plain C without the engine flags of main (MQ_ESP32, MQ_PIE).
idf_component_register(SRCS "microqwen.c" INCLUDE_DIRS ".")
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function -ffp-contract=off)
