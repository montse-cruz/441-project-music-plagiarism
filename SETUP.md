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
   - **Jupyter** (by Microsoft)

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
3. In any notebook (`.ipynb`), click **Select Kernel** (top right) and choose
   the same `.venv` interpreter.

## 9. Check everything works

```bash
python -c "import torch, torchaudio, transformers, librosa; print('torch', torch.__version__); print('All good!')"
```
If you see `All good!`, you're set up.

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
- Avoid two people editing the same notebook at the same time. Notebooks are
  hard to merge; coordinate in the group chat.
- If `requirements.txt` changes after a pull, run `pip install -r requirements.txt` again.

## Project structure

```
data/raw/          audio dataset (WAV files, versioned on GitHub)
data/processed/    generated features/embeddings (NOT on GitHub, regenerate locally)
notebooks/         exploration and experiments
src/data.py        load audio, build pairs, train/val/test split
src/features.py    audio -> embeddings (pretrained MERT encoder)
src/model.py       our similarity model
src/train.py       training loop        (run: python -m src.train)
src/evaluate.py    metrics on test set  (run: python -m src.evaluate)
results/           metrics and plots we want to keep
```

Run scripts from the project root folder with `python -m src.<name>` so that
imports between files in `src/` work.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized (Windows) | Reinstall Python and check **"Add python.exe to PATH"**, then restart VS Code. |
| `ModuleNotFoundError` | Your `.venv` isn't active, or VS Code is using another interpreter. Redo steps 6 and 8. |
| Notebook can't find libraries | Select the `.venv` kernel in the notebook (step 8.3). |
| `git push` rejected | Someone pushed before you. Run `git pull`, fix any conflicts, then push again. |
