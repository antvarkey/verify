"""Write notebooks/free_gpu.ipynb, pinned to a pushed commit: python scripts/make_notebook.py COMMIT"""

import json
import sys
from pathlib import Path

REF = sys.argv[1]
MD, CODE = "markdown", "code"
CELLS = [
    (MD, """# Verify a model on free GPUs
Open this notebook in **Kaggle and Colab at the same time**. Each one does its own half of the checks.

1. Turn on the GPU. **Kaggle:** Settings > Accelerator > GPU T4 x2, and Internet on. **Colab:** Runtime > Change runtime type > T4 GPU.
2. Keep the settings below **the same in both**, then run all cells.
3. Download the Kaggle zip from its Output tab, and use the last cell in Colab to merge.

If a session stops, run it again. Finished checks are kept while the machine is still there."""),
    (CODE, """import os

MODEL = "google/gemma-4-12B-it-qat-q4_0-gguf"  #@param {type:"string"}
FILE = "gemma-4-12b-it-qat-q4_0.gguf"  #@param {type:"string"}
SAMPLE = 0.1  #@param {type:"number"}
# 0.1 is a quick look that cannot ALLOW a model. Use 1.0 for the full run.

PART = "kaggle" if os.path.exists("/kaggle") else "colab"
# PART = "all"  # uncomment to do everything on this one machine
HOME = "/kaggle/working" if os.path.exists("/kaggle") else "/content"
print("This machine runs the", PART, "part")"""),
    (CODE, f"""%%bash
set -e
mkdir -p /tmp/mv && cd /tmp/mv
curl -fsSL https://github.com/antvarkey/verify/archive/{REF}.tar.gz | tar xz --strip-components=1
pip install -q uv
uv venv -q --allow-existing --python 3.13 .venv
uv pip install -q --python .venv/bin/python --require-hashes -r requirements.lock
uv pip install -q --python .venv/bin/python --no-deps .
uv pip install -q --python .venv/bin/python nvidia-cublas-cu12==12.8.5.5 nvidia-cuda-runtime-cu12==12.8.90
echo ready"""),
    (CODE, """!cd /tmp/mv && OMP_NUM_THREADS=1 .venv/bin/modelverify gguf "{MODEL}" "{FILE}" --part {PART} --sample {SAMPLE} --work /tmp/mv/work --out {HOME}/{PART}"""),
    (CODE, """# Save this half. On Kaggle it is already in the Output tab as kaggle.zip.
if PART != "kaggle" and not os.path.exists("/kaggle"):
    from google.colab import files
    files.download(f"{HOME}/{PART}.zip")"""),
    (MD, "## Merge\nRun this in Colab once Kaggle has finished. It asks for `kaggle.zip`."),
    (CODE, """if not os.path.exists("/kaggle"):
    from pathlib import Path

    from google.colab import files
    Path("/content/kaggle.zip").write_bytes(next(iter(files.upload().values())))
    !cd /tmp/mv && .venv/bin/modelverify merge /content/colab.zip /content/kaggle.zip --out /content/merged"""),
]
cells = []
for i, (kind, text) in enumerate(CELLS):
    c = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": text.splitlines(keepends=True)}
    cells.append(c | ({"execution_count": None, "outputs": []} if kind == CODE else {}))
nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
    "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"}}}
out = Path(__file__).parent.parent / "notebooks/free_gpu.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1) + "\n")
