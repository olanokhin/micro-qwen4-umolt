#!/bin/sh
# The release image: one .bin with the bootloader, the partition table, the firmware and the model, for
# esptool write_flash 0x0 and for tensorlupa.com/flash. Always the default build: the board starts its own network.
#
#   . ~/esp/esp-idf/export.sh
#   sh firmware/release.sh path/to/micro-qwen4-umolt-4bit.mq4w 1.0.0
#
# It refuses to run while firmware/.env exists (a build with .env holds a Wi-Fi password), builds from a clean folder,
# and checks that the firmware has none of the home Wi-Fi code before it writes the image.
set -eu
MODEL=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")   # before the cd: the path may be relative to here
VERSION=$2
cd "$(dirname "$0")"
OUT=build/micro-qwen4-umolt-esp32s3-v$VERSION.bin

if [ -e .env ]; then
    echo "firmware/.env exists: a release must not carry Wi-Fi credentials. Move it away and run again." >&2
    exit 1
fi
head -c 4 "$MODEL" | grep -q MQ4W || { echo "$MODEL is not a micro-qwen4 board image" >&2; exit 1; }
SIZE=$(wc -c < "$MODEL")
[ "$SIZE" -le $((0x7C0000)) ] || { echo "the image ($SIZE bytes) does not fit the model partition" >&2; exit 1; }

rm -rf build
idf.py build
if strings build/micro_qwen4.bin | grep -q "joined your network\|micro-qwen.local"; then
    echo "the firmware has the home Wi-Fi code in it: not a release build" >&2
    exit 1
fi
strings build/micro_qwen4.bin | grep -q 'network "%s", password "%s"' || { echo "no access point code in the firmware" >&2; exit 1; }

# the offsets and flash settings of the build (build/flash_args), then the model at its partition
(cd build && esptool.py --chip esp32s3 merge_bin -o "../$OUT" @flash_args 0x210000 "$MODEL")
echo "$OUT: $(wc -c < "$OUT") bytes"
shasum -a 256 "$OUT"
