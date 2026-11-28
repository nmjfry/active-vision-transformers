#!/bin/bash
# Start the viewer. Then open http://127.0.0.1:8803/ in a browser on this machine. Stop it with Ctrl-C.
#   DEVICE=cuda bash run.sh        run the models on the GPU (default: cpu)
#   PORT=8810 bash run.sh          another port
#   BIND=0.0.0.0 bash run.sh       let other machines open the page (it has no password: only on a network you trust)
#   PY=/path/to/python bash run.sh a Python with the packages of requirements.txt (default: python3)
#   TEASER3D_ASSETS=/path bash run.sh   the folder of the weights and example clips, laid out as assets/ (default: assets/ here)
#   TEASER3D_PYLIB=/path bash run.sh    a folder of packages put on the path for transformers (default: none, the Python's own)
cd "$(dirname "$0")" || exit 1
exec "${PY:-python3}" server.py --bind "${BIND:-127.0.0.1}" --port "${PORT:-8803}" --device "${DEVICE:-cpu}" --threads "${THREADS:-$(nproc)}"
