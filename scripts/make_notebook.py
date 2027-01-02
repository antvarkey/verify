"""Write notebooks/free_gpu.ipynb, pinned to a pushed commit: python scripts/make_notebook.py COMMIT"""

import json
import sys
from pathlib import Path

from modelverify.kaggle import SETUP

REF = sys.argv[1]
MD, CODE = "markdown", "code"
CELLS = [
    (MD, """# Verify models on free GPUs
List your models below, then choose **Runtime > Run all**. They are tested one after another. This tab runs half of the checks and Kaggle runs the other half. Each finished model is added to your dashboard.

**Once only, to connect Kaggle:**
1. On [Kaggle settings](https://www.kaggle.com/settings/api), verify your phone number, then create an API token and copy it.
2. Here, click the **key icon** on the left, add a secret named `KAGGLE_API_TOKEN`, paste the token, and turn on notebook access.

Without this, everything still runs here, only slower.

**If Colab disconnects:** choose Run all again, with the same list. Progress is saved to your Google Drive every two minutes, so finished models are skipped and the current check continues where it stopped. The Kaggle half keeps running while Colab is away.

Colab asks to open your Google Drive, to keep results in a `modelverify` folder. Colab can only ask for the whole Drive; this notebook uses that folder alone. If you untick `SAVE_TO_DRIVE`, a disconnect loses the progress."""),
    (CODE, """# One model per line: owner/name picks the largest file that fits a free GPU.
# owner/name/file.gguf picks that file. Lines starting with # are ignored.
MODELS = '''
mistralai/Ministral-3-3B-Instruct-2512-GGUF
unsloth/Qwen3.5-4B-GGUF
# Muse only fits in a heavily compressed version, which can behave differently from the original:
# ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf
'''

MODE = "auto"  #@param ["auto", "quick", "full"]
# quick: 10% of the probes. full: all of them, which a partial pass needs.
# auto: quick first, then full unless a check already failed.
SAVE_TO_DRIVE = True  #@param {type:"boolean"}

import os
import shlex

from google.colab import drive, userdata
LIST = shlex.join(m.strip() for m in MODELS.splitlines() if m.strip() and not m.strip().startswith("#"))
SAVED = "/content/modelverify"
if SAVE_TO_DRIVE:
    drive.mount("/content/drive")
    SAVED = "/content/drive/MyDrive/modelverify"
for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        os.environ[name] = userdata.get(name).strip()
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        os.environ.pop(name, None)"""),
    (CODE, "%%bash\n" + SETUP.format(ref=REF)),
    (CODE, f"""!cd /tmp/mv && OMP_NUM_THREADS=1 .venv/bin/modelverify batch {{LIST}} --mode {{MODE}} --ref {REF} --work /tmp/mv/work --local /content/results --saved "{{SAVED}}" """),
    (CODE, """import shutil

from google.colab import files
from IPython.display import HTML, display
if os.path.exists(f"{SAVED}/dashboard.html"):
    display(HTML(filename=f"{SAVED}/dashboard.html"))
    if not SAVE_TO_DRIVE:
        files.download(shutil.make_archive("/content/modelverify-results", "zip", SAVED))
else:
    print("Nothing finished yet. Choose Run all again to continue.")"""),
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
