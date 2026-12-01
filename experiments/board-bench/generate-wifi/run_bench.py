"""Speed of micro-qwen4 on the board with Wi-Fi on (experiments/board-bench/generate-wifi): resets the board, reads
the console, and when the firmware is ready for the web run, reads GET http://<board>/api/generate to the end from
this Mac (the page's token stream, batches of 50 ms). Writes the console log, plus what the client saw.

    python run_bench.py /dev/cu.usbmodemXXXX out.log [timeout_s]
"""
import re
import sys
import threading
import time
import urllib.request

import serial

port, out_path = sys.argv[1], sys.argv[2]
timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 300
s = serial.Serial()
s.port = port; s.baudrate = 115200; s.timeout = 0.5; s.dtr = False; s.rts = False
s.open()
s.rts = True; time.sleep(0.1); s.rts = False                     # reset
out = open(out_path, "w")
buf, ip, client = "", None, {}


def fetch(url):
    t0 = time.time(); n = 0; first = None; events = 0
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            for line in r:
                if line.startswith(b"data: ["):
                    events += 1; first = first or time.time() - t0
                    m = re.search(rb",(\d+)\]$", line.strip()); n += int(m.group(1)) if m else 0
                elif line.startswith(b"data: {"):
                    client["done"] = line.decode().strip()
        client.update(tokens=n, events=events, seconds=time.time() - t0, first_event=first)
    except Exception as e:
        client["error"] = repr(e)


t0 = time.time(); th = None
while time.time() - t0 < timeout:
    b = s.read(4096).decode("utf-8", "replace")
    if not b:
        if th and not th.is_alive() and "=== generate-wifi done" in buf:
            break
        continue
    b = re.sub(r"\x1b\[[0-9;]*m", "", b); out.write(b); out.flush(); buf += b
    m = re.search(r"Wi-Fi: joined -> http://([\d.]+)", buf)
    if m: ip = m.group(1)
    if ip and th is None and "ready for the web run" in buf:
        th = threading.Thread(target=fetch, args=(f"http://{ip}/api/generate",)); th.start()
    if "=== generate-wifi done" in buf and (th is None or not th.is_alive()):
        break
if th: th.join(5)
out.write(f"\n[client on the Mac] {client}\n")
print(f"client: {client}")
