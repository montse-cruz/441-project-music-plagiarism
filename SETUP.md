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

## 2. Install Git and Git LFS

**Windows:** download from https://git-scm.com/download/win and install with the
default options (Git LFS is included in this installer).
**macOS:** run `git --version` in Terminal; if it isn't installed, macOS will
offer to install it. Then install Git LFS: `brew install git-lfs`
(or download it from https://git-lfs.com).

Then tell Git who you are (use the email of your GitHub account) and switch Git LFS on:
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git lfs install
```

**Why Git LFS?** The dataset in `dataset/train_val/` is about 5.4 GB of audio. GitHub does not
accept such big files in a normal repository, so `.wav`, `.mid` and `.sf2` files are stored with
Git LFS. In the repo they are only small text "pointers"; `git lfs pull` (step 5) downloads the
real files. Without it the audio files contain text like `version https://git-lfs.github.com/spec/v1`.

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
5. Download the real dataset files (about 5.4 GB, one time; needs Git LFS from step 2):
   ```bash
   git lfs pull
   ```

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

## 10. (Strongly recommended) Use an NVIDIA GPU

`requirements.txt` installs the CPU-only PyTorch. If your computer has an NVIDIA
GPU, training runs much faster on it. The alignment model (our final approach, see
"Running the pipeline") builds many 200 x 200 similarity images per training step and is
only practical on a GPU (about 30 s per epoch on an RTX 4060 Ti; the MERT feature
extraction also needs one to be fast):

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

## 11. (Only to regenerate training pairs) Install FluidSynth

Training pairs are rendered to audio with FluidSynth. You only need it to run
`dataset/train_val/code/generate_*.py`; you do not need it to train or evaluate if you already have the pairs.
- **Linux:** `sudo apt install libfluidsynth3`
- **macOS:** `brew install fluid-synth`
- **Windows:** hard to set up; generate the pairs on a Linux machine, or ask the repo owner for the
  generated folder.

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
- After a pull that adds dataset files, run `git lfs pull` to download them.

## Project structure

```
test/                   our test set: labels, MIDI clips, scripts used to build it
wav/                    test WAVs from the release testset_wav.zip (NOT on GitHub)
dataset/                POP909 training pairs and the scripts that generate them
  train_val/            the first dataset (audio in Git LFS), see dataset/train_val/README.md
    code/
      generate_train_val_dataset.py   builds dataset/train_val
      generate_hard_pairs.py          harder pairs: partial overlap, any key, hard negatives
      generate_balanced_pairs.py      pairs WITHOUT the register / note-count shortcuts (use this one)
data/processed/         generated pairs, features, chroma (NOT on GitHub, regenerate locally)

src/chroma.py               WAV -> GPU chroma features (200 frames x 12 pitch classes per 20 s clip)
src/align_model.py          alignment model: 12-key similarity images + a small CNN   [final approach]
src/train_align.py          trains the alignment model and evaluates it on the test set
src/baselines.py            training-free baselines (DTW, MERT cosine) on the test set
src/metrics.py              metric helpers shared by the scripts
# MRT_* = the earlier MERT pipeline (not used by the final alignment model)
src/MRT_features.py         WAV -> cached MERT features                                [earlier approach]
src/MRT_pack_features.py    packs MERT feature files into one fast memory-mapped file
src/MRT_model.py            pooled-vector similarity model on MERT features
src/MRT_train.py            training loop for that model
src/MRT_evaluate.py         evaluates that model on the test set
src/MRT_report.py           train / validation / test error of an MRT_ checkpoint

results/                metrics and plots we want to keep
```

Run scripts from the project root folder with `python -m src.<name>` (or
`python -m dataset.train_val.code.<name>`) so that imports between files work. Every script explains its
options with `--help`.

## What we found, in one paragraph

The first training pairs (`dataset/train_val`) contain shortcuts: no positive pair differs by 5 or
more semitones in average pitch while 53 % of the negatives do, and positives have almost the same
note count as their partner while negatives do not. A model can reach AUC about 0.9 from register
or density alone, which is useless on real borrowing (59 % of test positives differ by 3 or more
semitones in average pitch, i.e. they are in another key or register).
Pooled-vector models on MERT features trained on it scored test AUC 0.71, and 0.76 on the
shortcut-free pairs. The alignment model (similarity images for all 12 transpositions + a small
CNN) trained on the shortcut-free pairs scores **test AUC 0.982, F1 0.94, error 3.5 %**
(best training-free baseline: `chroma_keyinv`, AUC 0.878).

## Running the pipeline

**Data you need first**
- Test WAVs: download `testset_wav.zip` from the repo's **Releases** page and
  put the 282 `.wav` files directly in `wav/` (e.g. `wav/001_a.wav`).
- `dataset/train_val`: run `git lfs pull` once (step 5).

### A. Alignment model (final approach, GPU)

```bash
# 1. Training pairs without shortcuts (needs FluidSynth, step 11; ~15 min; ~16 000 clips).
#    Skip this if you were given the generated folder.
python -m dataset.train_val.code.generate_balanced_pairs --output data/processed/balanced

# 2. Chroma features: the test set and the training clips (GPU, a few minutes in total)
python -m src.chroma --wav-dir wav --out data/processed/chroma/test.pt
python -m src.chroma --wav-dir data/processed/balanced/clips --out data/processed/chroma/balanced.pt

# 3. Train (about 30 s per epoch on a mid-range GPU), keep the best epoch by validation AUC,
#    then score the test set at the validation threshold and at 0.5
python -m src.train_align --dataset data/processed/balanced --chroma data/processed/chroma/balanced.pt \
    --test-chroma data/processed/chroma/test.pt --out results/align
```
Results land in `results/align/` (`history.csv`, `test_metrics.json`, `test_scores.csv`). The
checkpoint `best.pt` is not pushed to GitHub. The trained model needs no MERT features.

### B. Baselines (training-free, CPU, ~30 min)

```bash
# MERT features of the test set are needed for the MERT-cosine baseline
python -m src.MRT_features --wav-dir wav --out data/processed/features/test --hop 5
python -m src.baselines
```

### C. Earlier approach: pooled MERT features (kept for comparison)

```bash
# MERT features of the training clips (try --songs 100 first; the full set is ~8 GB)
python -m src.MRT_features --wav-dir dataset/train_val/clips --out data/processed/features/train --hop 5
python -m src.MRT_train --dataset dataset/train_val --features data/processed/features/train --out results/run1
python -m src.MRT_evaluate --checkpoint results/run1/best.pt
```
Optional, for the shortcut-free pairs: extract their features into the same folder
(`--wav-dir data/processed/balanced/clips`), then pack them for fast loading and train with
`--pair-only`:
```bash
python -m src.MRT_pack_features --features data/processed/features/train --pattern "bal_*.pt" --out data/processed/packed_balanced
python -m src.MRT_train --dataset data/processed/balanced --features data/processed/packed_balanced \
    --pair-only --workers 4 --out results/run2
```
`python -m src.MRT_report --checkpoint results/run1/best.pt --features data/processed/features/train --test-features data/processed/features/test`
prints train / validation / test error rates side by side.

Try small first: add `--limit 12` to the generators, `--songs 20` to `src.MRT_features`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized (Windows) | Reinstall Python and check **"Add python.exe to PATH"**, then restart VS Code. |
| `ModuleNotFoundError` | Your `.venv` isn't active, or VS Code is using another interpreter. Redo steps 6 and 8. |
| `git push` rejected | Someone pushed before you. Run `git pull`, fix any conflicts, then push again. |
| `.wav` / `.mid` files are tiny text files starting with `version https://git-lfs` | Git LFS did not download them. Run `git lfs install` then `git lfs pull`. |
| `This repository is over its data quota` during `git lfs pull` | GitHub's free Git LFS bandwidth is used up; ask the repo owner. |
| `CUDA out of memory` | Lower `--batch-size` (alignment model default 48), close other GPU programs. |
| FluidSynth library not found when generating pairs | Install it (step 11); on Linux check `python -c "import ctypes.util; print(ctypes.util.find_library('fluidsynth'))"`. |
| Everything is very slow | Check `python -c "import torch; print(torch.cuda.is_available())"`; if `False`, redo step 10. |
