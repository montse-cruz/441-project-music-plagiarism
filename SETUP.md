# Setup Guide (from zero)

This guide gets you from a fresh computer to running the project in VS Code.
Follow the steps in order. Commands are shown for **Windows** and **macOS**;
type them in a terminal (on Windows, use the terminal inside VS Code, see step 5).

---

## 1. Install Python 3.12

**Windows**
1. Go to https://www.python.org/downloads/ and download **Python 3.12.x**
   (not 3.13 — some of our libraries may not support it yet).
2. Run the installer. On the first screen, **check "Add python.exe to PATH"**,
   then click *Install Now*.

**macOS**
1. Download the Python 3.12.x macOS installer from the same page and run it.

**Check it worked** (open a new terminal):
```bash
python --version      # Windows   -> Python 3.12.x
python3 --version     # macOS     -> Python 3.12.x
```

## 2. Install Git

**Windows:** download from https://git-scm.com/download/win and install with the
default options.
**macOS:** run `git --version` in Terminal; if it isn't installed, macOS will
offer to install it.

Then tell Git who you are (use the email of your GitHub account):
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## 3. Get access to the repository

1. Create a GitHub account if you don't have one: https://github.com
2. Send your username to the repo owner so they can add you as a collaborator
   (repo → *Settings* → *Collaborators*). Accept the email invitation.

## 4. Install VS Code and extensions

1. Download and install VS Code: https://code.visualstudio.com
2. Open VS Code, click the **Extensions** icon in the left sidebar
   (or `Ctrl+Shift+X` / `Cmd+Shift+X`) and install:
   - **Python** (by Microsoft)

## 5. Clone the project

1. In VS Code: `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac) → type **Git: Clone** → Enter.
2. Paste the repo URL:
   ```
   https://github.com/montse-cruz/441-project-music-plagiarism.git
   ```
3. Pick a folder to save it in, then click **Open** when VS Code asks.
4. If a browser window opens asking you to sign in to GitHub, allow it.

From now on, open the integrated terminal with **Terminal → New Terminal**
(`` Ctrl+` ``). It opens directly in the project folder.

> **Windows:** VS Code's terminal defaults to PowerShell, which is fine.

## 6. Create a virtual environment

A virtual environment (`.venv`) keeps this project's libraries separate from the
rest of your computer. Everyone creates their own; it is **not** pushed to GitHub.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If you get an error about *running scripts is disabled*, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

When it is active, your terminal prompt starts with `(.venv)`.
You need to activate it every time you open a new terminal
(VS Code usually does it for you after step 8).

## 7. Install the project libraries

With `(.venv)` active:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This downloads PyTorch and other libraries and can take several minutes.

## 8. Point VS Code to the virtual environment

1. `Ctrl+Shift+P` → **Python: Select Interpreter**.
2. Choose the one that shows `.venv` (e.g. `Python 3.12.x ('.venv')`).

## 9. Check everything works

```bash
python -c "import torch, torchaudio, transformers, librosa; print('torch', torch.__version__); print('All good!')"
```
If you see `All good!`, you're set up.

## 10. (Optional) Use an NVIDIA GPU

`requirements.txt` installs the CPU-only PyTorch. If your computer has an NVIDIA
GPU, the MERT feature extraction and training run much faster on it:

1. Update your NVIDIA driver: https://www.nvidia.com/Download/index.aspx
   (pick your card, install, restart).
2. With `(.venv)` active, replace PyTorch with the CUDA build (same version, ~2.5 GB):
   ```bash
   pip install --force-reinstall torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
   ```
3. Check that the GPU is found (should print `True` and your GPU name):
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
The scripts use the GPU automatically when it is available.

---

## Daily workflow with Git

```bash
git pull                       # 1. ALWAYS get your teammates' changes first
# ... work on your files ...
git status                     # 2. see what you changed
git add <files>                # 3. stage the files you want to save
git commit -m "Short message"  # 4. save a snapshot locally
git push                       # 5. upload to GitHub
```
You can also do all of this from the **Source Control** tab in VS Code
(the branch icon on the left sidebar).

Tips to avoid conflicts:
- Pull before you start working, and push when you finish.
- Avoid two people editing the same file at the same time; coordinate in the
  group chat.
- If `requirements.txt` changes after a pull, run `pip install -r requirements.txt` again.

## Project structure

```
test/              our test set: labels, MIDI clips, scripts used to build it
wav/               test WAVs from the release testset_wav.zip (NOT on GitHub)
data/processed/    training data, cached features (NOT on GitHub, regenerate locally)
src/data.py        builds the MelodySim-style training data (Slakh2100 + POP909)
src/features.py    WAV -> cached MERT features
src/model.py       our similarity model
src/train.py       training loop
src/evaluate.py    model metrics on the test set
src/baselines.py   training-free baselines (DTW, MERT cosine) on the test set
src/metrics.py     metric helpers shared by the scripts
results/           metrics and plots we want to keep
```

Run scripts from the project root folder with `python -m src.<name>` so that
imports between files in `src/` work. Every script explains its options with
`python -m src.<name> --help`.

## Running the pipeline

**Data you need first**
- Test WAVs: download `testset_wav.zip` from the repo's **Releases** page and
  put the 282 `.wav` files directly in `wav/` (e.g. `wav/001_a.wav`).
- Training data: unzip all `melodysim5_part_*.zip` files AND `metadata.zip`
  into `data/processed/melodysim5/`. You should then have folders `train/` and
  `validation/` plus `triplets_train.csv` and `pairs_validation.csv` there.

**Steps** (try small first: add `--pattern "00[1-6]_*.wav"` or `--songs 20`)
```bash
# 1. MERT features for the test set (~20 min on CPU, a few min on GPU)
python -m src.features --wav-dir wav --out data/processed/features/test --hop 5

# 2. Baselines on the test set (~30 min, CPU only, no training data needed)
python -m src.baselines

# 3. MERT features for N training songs per split (the full set is too big)
python -m src.features --wav-dir data/processed/melodysim5 --out data/processed/features/train --songs 200

# 4. Train (keeps the best checkpoint by validation AUC)
python -m src.train --dataset data/processed/melodysim5 --features data/processed/features/train --out results/run1

# 5. Evaluate the trained model on the test set
python -m src.evaluate --checkpoint results/run1/best.pt
```
Results land in `results/` (`history.csv`, `test_metrics.json`,
`baseline_metrics.csv`, ...). Checkpoints (`*.pt`) are not pushed to GitHub.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized (Windows) | Reinstall Python and check **"Add python.exe to PATH"**, then restart VS Code. |
| `ModuleNotFoundError` | Your `.venv` isn't active, or VS Code is using another interpreter. Redo steps 6 and 8. |
| `git push` rejected | Someone pushed before you. Run `git pull`, fix any conflicts, then push again. |
