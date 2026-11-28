#!/bin/bash
# Start the live-session viewer. Then open http://127.0.0.1:8804/ in a browser on this machine. Stop it with Ctrl-C.
#   PORT=8810 bash run.sh          another port
#   BIND=0.0.0.0 bash run.sh       let other machines open the page (it has no password: only on a network you trust)
#   PY=/path/to/python bash run.sh the Python to run it with (default: python3). With torch in it, a click on a picture
#                                  decodes a mask at that point (/api/mask, on the CPU); without, the rest works as it is.
cd "$(dirname "$0")" || exit 1
CUDA_VISIBLE_DEVICES= exec "${PY:-python3}" server.py --bind "${BIND:-127.0.0.1}" --port "${PORT:-8804}"
