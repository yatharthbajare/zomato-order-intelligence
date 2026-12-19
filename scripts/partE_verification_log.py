"""Re-run every reproduction command in order and paste the commands and their outputs verbatim into docs/verification_log.md.

Run from the repository root:  PYTHONPATH=. python scripts/partE_verification_log.py
Anything after the line '<!-- docker-evidence -->' in the existing log (the Docker build/run evidence, which needs a
Docker daemon) is preserved unchanged.
"""
import os
import platform
import subprocess
import sys
import time

MARKER = "<!-- docker-evidence -->"
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": ".", "PYTHONWARNINGS": "ignore", "TRANSFORMERS_VERBOSITY": "error",
       "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"}
STEPS = [
    ("Generate the data", "python data/generate_data.py"),
    ("Part A: clean, audit, split", "PYTHONPATH=. python scripts/partA_clean_and_audit.py"),
    ("Part B Stage 1: ETA model", "PYTHONPATH=. python scripts/partB_eta.py"),
    ("Part B Stage 2: cancellation risk", "PYTHONPATH=. python scripts/partB_cancel.py"),
    ("Part B Stage 3: neural challenger", "PYTHONPATH=. python scripts/partB_neural.py"),
    ("Part C: customer intelligence", "PYTHONPATH=. python scripts/partC_customer_intelligence.py"),
    ("Part D: rebuild the Chroma index", "PYTHONPATH=. python scripts/partD_build_index.py"),
    ("Part D: support assistant evaluation", "PYTHONPATH=. python scripts/partD_support_assistant.py"),
    ("Part E task 1: API checks", "PYTHONPATH=. python tests/api_checks.py"),
    ("Part E task 3: release gates, passing run", "PYTHONPATH=. python -m mlops.pipeline_gates"),
    ("Part E task 3: release gates, deliberately failing run (distance_km made constant)",
     "PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km"),
    ("Part E task 3: release gates, failing run with the minority-share threshold set above the natural cancel rate",
     "PYTHONPATH=. python -m mlops.pipeline_gates --min-minority-share 0.08"),
    ("Part E task 4: 200 simulated requests, latency and 20 log lines", "PYTHONPATH=. python scripts/partE_load_test.py"),
    ("Part E tasks 5-6: drift, fairness, privacy, oversight, model cards", "PYTHONPATH=. python scripts/partE_responsible_ai.py"),
]

old_tail = ""
if os.path.exists("docs/verification_log.md"):
    txt = open("docs/verification_log.md", encoding="utf-8").read()
    if MARKER in txt:
        old_tail = txt[txt.index(MARKER):]

parts = [f"""# Verification log

Every command below was run from the repository root, in this order, by `scripts/partE_verification_log.py`, which pastes each command's
output (stdout and stderr) verbatim together with its exit status. Environment: Python {platform.python_version()} on {platform.system()} {platform.machine()},
`PYTHONWARNINGS=ignore`, `TRANSFORMERS_VERBOSITY=error` and progress bars disabled to keep library noise out of the log. Run date: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.
"""]
for title, cmd in STEPS:
    t0 = time.time()
    argv = cmd.replace("PYTHONPATH=. ", "").split()
    argv[0] = PY
    proc = subprocess.run(argv, env=ENV, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).rstrip()
    print(f"[{proc.returncode}] {cmd}  ({time.time() - t0:.0f}s)")
    parts.append(f"## {title}\n\n```\n$ {cmd}\n{out}\n$ echo $?\n{proc.returncode}\n```\n")
    if title.startswith("Part E task 1") and proc.returncode != 0:
        sys.exit("API checks failed")

parts.append(old_tail or f"{MARKER}\n")
with open("docs/verification_log.md", "w", encoding="utf-8") as f:
    f.write("\n".join(parts).rstrip() + "\n")
print("wrote docs/verification_log.md")
