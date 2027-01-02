"""Write both notebooks, pinned to a pushed commit: python scripts/make_notebook.py COMMIT"""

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
KAGGLE = [
    (MD, """# Verify models on Kaggle, with the browser closed
1. **Settings:** Accelerator **GPU T4 x2**, Internet **on**. Your phone number must be verified.
2. Choose **Save Version > Save & Run All (Commit) > Save**. You can now close the browser.
3. When it finishes, open the version and look at `dashboard.html` under **Output**.

A session lasts up to 12 hours. The run stops itself after 11 and saves. If the end says `NOT COMPLETE`, set `CONTINUE_FROM` to this notebook's address and do step 2 again. Finished work is skipped.

Every model gets a quick look at 10% of the probes first. Those with no failure then get the full run."""),
    (CODE, """# The address of this notebook, to continue from its latest finished version. Empty: start fresh.
CONTINUE_FROM = ""

# Optional phone alerts: install the free ntfy app and subscribe to a long, random topic name.
# Anyone who knows the name can read the alerts. Keep this notebook private.
ALERT_TOPIC = ""

MODE = "auto"  # auto: quick look, then the full run if nothing failed. Or "quick", or "full".

# One model per line: owner/name, or owner/name/file.gguf to choose the file.
MODELS = '''
LiquidAI/LFM3-1.7B-GGUF
ggml-org/SmolLM3-3B-GGUF
mistralai/Ministral-3-3B-Instruct-2512-GGUF
unsloth/Phi-4-mini-instruct-GGUF
unsloth/Qwen3.5-4B-GGUF
unsloth/gemma-4-E4B-it-GGUF
ibm-granite/granite-4.2-8b-GGUF
mistralai/Ministral-3-8B-Instruct-2512-GGUF
unsloth/Qwen3.5-9B-GGUF
mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF
google/gemma-4-12B-it-qat-q4_0-gguf
'''"""),
    (CODE, f"""import os
import re
import shutil
import subprocess
import threading
import zipfile

SETUP = {SETUP.format(ref=REF)!r}
if subprocess.run(["bash", "-c", SETUP]).returncode:
    raise SystemExit("Setup failed. Is Internet turned on in the notebook settings?")
env = os.environ | {{"OMP_NUM_THREADS": "1", "NTFY_TOPIC": ALERT_TOPIC.strip()}}


def alert(title, text):
    code = "import sys; from modelverify import alert; alert.send(*sys.argv[1:])"
    subprocess.run([".venv/bin/python", "-c", code, title, text], cwd="/tmp/mv", env=env)


SAVED = "/tmp/saved"
if CONTINUE_FROM.strip():
    found = []
    name = re.search(r"([\\w-]+/[\\w-]+)/*$", CONTINUE_FROM.split("?")[0].replace("/edit", "").strip())

    def load():
        import kagglehub
        found.append(kagglehub.notebook_output_download(name[1]) + "/progress.zip")

    t = threading.Thread(target=load, daemon=True)
    t.start()
    t.join(600)
    if not found or not os.path.exists(found[0]):
        alert("Could not load earlier results", "Nothing was run.")
        raise SystemExit("Could not load earlier results, so nothing was run. Check CONTINUE_FROM.")
    zipfile.ZipFile(found[0]).extractall(SAVED)
    print("Continuing from", name[1])"""),
    (CODE, f"""models = [m.strip() for m in MODELS.splitlines() if m.strip() and not m.strip().startswith("#")]
try:
    code = subprocess.run([".venv/bin/modelverify", "batch", *models, "--mode", MODE, "--ref", "{REF}",
                           "--max-hours", "11", "--work", "/tmp/mv/work", "--local", "/tmp/results",
                           "--saved", SAVED], cwd="/tmp/mv", env=env).returncode
finally:
    if os.path.isdir(SAVED):
        shutil.make_archive("/kaggle/working/progress", "zip", SAVED)
    if os.path.exists(f"{{SAVED}}/dashboard.html"):
        shutil.copy(f"{{SAVED}}/dashboard.html", "/kaggle/working/dashboard.html")
print({{0: "ALL DONE", 4: "NOT COMPLETE: set CONTINUE_FROM and run again"}}.get(code, "FINISHED WITH PROBLEMS, see above"))"""),
    (CODE, """from IPython.display import HTML, display
if os.path.exists("/kaggle/working/dashboard.html"):
    display(HTML(filename="/kaggle/working/dashboard.html"))"""),
]


def write(name, source, metadata):
    cells = []
    for i, (kind, text) in enumerate(source):
        c = {"cell_type": kind, "id": f"c{i}", "metadata": {},
             "source": text.splitlines(keepends=True)}
        cells.append(c | ({"execution_count": None, "outputs": []} if kind == CODE else {}))
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": metadata | {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}}
    out = Path(__file__).parent.parent / "notebooks" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1) + "\n")


write("free_gpu.ipynb", CELLS, {"accelerator": "GPU",
                                "colab": {"gpuType": "T4", "provenance": []}})
write("kaggle.ipynb", KAGGLE, {"kaggle": {
    "accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
    "language": "python", "sourceType": "notebook", "dataSources": []}})
