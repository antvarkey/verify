"""Write notebooks/free_gpu.ipynb, pinned to a pushed commit: python scripts/make_notebook.py COMMIT"""

import json
import sys
from pathlib import Path

from modelverify.kaggle import SETUP

REF = sys.argv[1]
MD, CODE = "markdown", "code"
CELLS = [
    (MD, """# Verify a model on free GPUs
Choose **Runtime > Run all**. This tab runs half of the checks, starts the other half on Kaggle, waits, and merges both into one scorecard.

**Once only, to connect Kaggle:**
1. On [Kaggle settings](https://www.kaggle.com/settings/api), verify your phone number, then create an API token and copy it.
2. Here, click the **key icon** on the left, add a secret named `KAGGLE_API_TOKEN`, paste the token, and turn on notebook access.

Without this, everything still runs here, only slower. Keep this tab open. If it stops, choose Run all again."""),
    (CODE, """MODEL = "google/gemma-4-12B-it-qat-q4_0-gguf"  #@param {type:"string"}
FILE = "gemma-4-12b-it-qat-q4_0.gguf"  #@param {type:"string"}
SAMPLE = 0.1  #@param {type:"number"}
# 0.1 is a quick look that cannot ALLOW a model. Use 1.0 for the full run.

import os

from google.colab import userdata
for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        os.environ[name] = userdata.get(name).strip()
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        os.environ.pop(name, None)"""),
    (CODE, "%%bash\n" + SETUP.format(ref=REF)),
    (CODE, f"""!cd /tmp/mv && OMP_NUM_THREADS=1 .venv/bin/modelverify free "{{MODEL}}" "{{FILE}}" --sample {{SAMPLE}} --ref {REF} --work /tmp/mv/work --out /content/results"""),
    (CODE, """import shutil

from google.colab import files
if os.path.exists("/content/results/merged/scorecard.md"):
    files.download(shutil.make_archive("/content/modelverify-results", "zip", "/content/results"))"""),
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
