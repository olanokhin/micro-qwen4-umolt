"""The console of the generate firmware to a log: resets the board, reads until "=== generate done" or the timeout.

    python read_console.py /dev/cu.usbmodemXXXX out.log [timeout_s]
"""
import sys
import time

import serial

port, out_path = sys.argv[1], sys.argv[2]
timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 300
s = serial.Serial()
s.port = port; s.baudrate = 115200; s.timeout = 0.5; s.dtr = False; s.rts = False   # opening must not reset or hold
s.open()
s.rts = True; time.sleep(0.1); s.rts = False                                         # reset
t0, buf = time.time(), b""
with open(out_path, "wb") as out:
    while time.time() - t0 < timeout:
        b = s.read(4096)
        if b:
            out.write(b); out.flush(); buf += b
        if b"=== generate done" in buf:
            break
print("done" if b"=== generate done" in buf else "timeout", f"{time.time() - t0:.0f} s, {len(buf)} bytes")
