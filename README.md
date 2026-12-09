# A1_RW organ-selective LNP design tool

Frozen Part 6 production models + Streamlit web UI for manuscript demonstration.

Version: `a1rw-tool-20261209`

## What this repo contains

```
streamlit_app.py          # Streamlit entrypoint (set this in Streamlit Cloud)
design_ops.py             # Part 5/6 SMARTS operators
requirements.txt          # Cloud / local Python deps
.streamlit/config.toml    # Theme
model_package/            # Offline predictor + *_a1rw.joblib weights
data/
  Table4_candidate_master_60.csv
  TableS22_virtual_screen_all.csv
```

**Input:** ionizable-lipid SMILES (standard formulation fixed at IL/helper/Chol/PEG = 50/10/38.5/1.5, N/P = 6).  
**Output:** liver / selectivity / spleen / RAW264.7 predictions, applicability domain, `TS`, `TS_LCB`, liver GPR uncertainty; plus mechanism redesign and landscape tabs.

## Deploy on Streamlit Community Cloud

1. Create a **new empty GitHub repository**.
2. Push **this folder as the repository root** (not the parent Part6 directory):

```bash
cd streamlit_deploy
git init
git add .
git commit -m "Add A1_RW LNP Streamlit tool"
git branch -M main
git remote add origin https://github.com/<USER>/<REPO>.git
git push -u origin main
```

3. Open [share.streamlit.io](https://share.streamlit.io) → **New app**
   - Repository: `<USER>/<REPO>`
   - Branch: `main`
   - Main file path: `streamlit_app.py`
4. Deploy. First build installs `requirements.txt` (RDKit + scikit-learn).

Total package size is ~27 MB; GitHub LFS is not required.

## Local smoke test (optional)

```bash
cd streamlit_deploy
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

CLI predictor (no UI):

```bash
python3 model_package/predictor.py --examples model_package/examples.csv
python3 model_package/verify_golden.py
```

## Notes for the paper

- Models match Part 2/4 endpoint-optimal `A1_RW` architectures and Part 3 interval half-widths.
- Helper / cholesterol / PEG are **not** free inputs by design (library-collinear in the public in-vivo corpus).
- Cite the manuscript Part 6 methods for `TS` / `TS_LCB` definitions.
