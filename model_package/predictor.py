#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone predictor for multiscale pure-structure LNP models (A1_RW).

Frozen endpoint-optimal production models:
  - liver       : GPR-Matern       (T1_liver,       130-d, 95% CI ±1.1526 z)
  - selectivity : ExtraTrees       (T1_selectivity, 130-d, 95% CI ±1.2193 z)
  - spleen      : Convex Stacking  (T1_spleen,      130-d, 95% CI ±1.4645 z)
  - raw264      : GPR-Matern       (T2_RAW264.7,     93-d, 95% CI ±1.7086 z)

Also reports Part 6 multi-objective scores TS / TS_LCB and liver GPR uncertainty.

Usage:
    python3 predictor.py --smiles "SMILES1" "SMILES2"
    python3 predictor.py --examples examples.csv --out predictions.csv
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

PKG = Path(__file__).resolve().parent
CFG = json.loads((PKG / "config" / "reference_settings.json").read_text(encoding="utf-8"))
FROZEN = pd.read_csv(PKG / "config" / "frozen_descriptors.csv", encoding="utf-8-sig")
FROZEN_MAP = {str(r["inchikey"]): dict(r) for _, r in FROZEN.iterrows()}

DESC_NAMES = CFG["desc_names"]
SMARTS_FEATS = CFG["smarts_feats"]
TERT_SMARTS = CFG["tert_smarts"]
F0_COLS = CFG["f0_cols"]
RAW_CD_COLS = CFG["raw264_cd_cols"]
HW_MAP = CFG["interval_half_width"]
RHO_MIN = float(CFG["rho_min"])
RHO_MAX = float(CFG["rho_max"])

ELEMS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
HYB = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]


def det_hash(obj_str: str, n_bins: int = 512) -> int:
    digest = hashlib.blake2b(obj_str.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n_bins


def atom_features_t1(mol) -> np.ndarray:
    rows = []
    for a in mol.GetAtoms():
        v = [0.0] * 20
        sym = a.GetSymbol()
        if sym in ELEMS:
            v[ELEMS.index(sym)] = 1.0
        else:
            v[9] = 1.0
        v[10] = a.GetDegree() / 4.0
        v[11] = a.GetFormalCharge() / 2.0
        v[12] = a.GetTotalNumHs() / 4.0
        h = str(a.GetHybridization())
        if h in HYB:
            v[13 + HYB.index(h)] = 1.0
        v[18] = 1.0 if a.GetIsAromatic() else 0.0
        v[19] = a.GetMass() / 100.0
        rows.append(v)
    return np.asarray(rows, dtype=np.float32)


def wl_counts_t1(smiles_list: list[str], n_bins: int = 512) -> np.ndarray:
    out = np.zeros((len(smiles_list), n_bins * 2), dtype=float)
    for m_idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        af = atom_features_t1(mol)
        n_atoms = mol.GetNumAtoms()
        adj: list[list[int]] = [[] for _ in range(n_atoms)]
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            adj[u].append(v)
            adj[v].append(u)
        atom_tok = [",".join(f"{val:.2f}" for val in row) for row in af]
        wl1, c1 = {}, Counter()
        for i in range(n_atoms):
            nb = "|".join(sorted(atom_tok[j] for j in adj[i]))
            h1 = det_hash(f"1:{atom_tok[i]}:{nb}", n_bins)
            wl1[i] = h1
            c1[h1] += 1
        for k, v in c1.items():
            out[m_idx, k] = np.log1p(v)
        c2 = Counter()
        for i in range(n_atoms):
            nb2 = ",".join(str(x) for x in sorted(wl1[j] for j in adj[i]))
            h2 = det_hash(f"2:{wl1[i]}:{nb2}", n_bins)
            c2[h2] += 1
        for k, v in c2.items():
            out[m_idx, n_bins + k] = np.log1p(v)
    return out


def wl_counts_raw264(smiles_list: list[str], n_bins: int = 512) -> np.ndarray:
    out = np.zeros((len(smiles_list), n_bins * 2), dtype=float)
    for m_idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        n_atoms = mol.GetNumAtoms()
        atom_tok = [
            f"{a.GetAtomicNum()},{a.GetTotalDegree()},{a.GetFormalCharge()},"
            f"{int(a.GetHybridization())},{int(a.GetIsAromatic())},"
            f"{a.GetTotalNumHs()},{int(a.IsInRing())}"
            for a in mol.GetAtoms()
        ]
        adj: list[list[int]] = [[] for _ in range(n_atoms)]
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            adj[u].append(v)
            adj[v].append(u)
        wl1, c1 = {}, Counter()
        for i in range(n_atoms):
            nb = "|".join(sorted(atom_tok[j] for j in adj[i]))
            h1 = det_hash(f"1:{atom_tok[i]}:{nb}", n_bins)
            wl1[i] = h1
            c1[h1] += 1
        for k, v in c1.items():
            out[m_idx, k] = np.log1p(v)
        c2 = Counter()
        for i in range(n_atoms):
            nb2 = ",".join(str(x) for x in sorted(wl1[j] for j in adj[i]))
            h2 = det_hash(f"2:{wl1[i]}:{nb2}", n_bins)
            c2[h2] += 1
        for k, v in c2.items():
            out[m_idx, n_bins + k] = np.log1p(v)
    return out


def compute_cd_and_rho(smi: str) -> dict:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return {}
    out = {}
    for name in DESC_NAMES:
        try:
            val = float(getattr(Descriptors, name)(mol))
            if np.isfinite(val) and abs(val) > 1e6:
                val = float(np.sign(val) * np.log1p(abs(val)))
            out[f"cd_{name}"] = val
        except Exception:
            out[f"cd_{name}"] = np.nan
    for name, pat in SMARTS_FEATS.items():
        out[f"cd_{name}"] = float(len(mol.GetSubstructMatches(Chem.MolFromSmarts(pat))))
    out["n_tert"] = float(len(mol.GetSubstructMatches(Chem.MolFromSmarts(TERT_SMARTS))))
    out["mw"] = float(Descriptors.MolWt(mol))
    out["rho"] = out["n_tert"] / out["mw"] if out["mw"] > 0 else np.nan
    out["inchikey"] = Chem.MolToInchiKey(mol)
    return out


def compute_r_block(d: dict) -> np.ndarray:
    mw = float(d.get("cd_MolWt", np.nan))
    mw = max(mw, 1.0) if np.isfinite(mw) else np.nan
    ha = float(d.get("cd_HeavyAtomCount", np.nan))
    ha = max(ha, 1.0) if np.isfinite(ha) else np.nan
    tpsa = float(d.get("cd_TPSA", np.nan))
    logp = float(d.get("cd_MolLogP", np.nan))
    rho = float(d.get("rho", np.nan))
    n_tert = float(d.get("n_tert", np.nan))
    rot = float(d.get("cd_NumRotatableBonds", np.nan))
    het = float(d.get("cd_NumHeteroatoms", np.nan))
    hba = float(d.get("cd_NumHAcceptors", np.nan))
    hbd = float(d.get("cd_NumHDonors", np.nan))
    ester = float(d.get("cd_n_ester", np.nan))
    ether = float(d.get("cd_n_ether", np.nan))
    mr = float(d.get("cd_MolMR", np.nan))
    fsp3 = float(d.get("cd_FractionCSP3", np.nan))
    asa = float(d.get("cd_LabuteASA", np.nan))
    return np.array([
        tpsa / mw,
        logp / (tpsa + 10.0),
        logp * rho * 100.0,
        tpsa * rho * 100.0,
        rot / ha,
        het / ha,
        hba / mw,
        hbd / mw,
        ester / mw,
        ether / mw,
        (ester + ether) / mw,
        mr / mw,
        asa / mw,
        logp / (mw / 100.0),
        n_tert / (het + 1.0),
        fsp3 * logp,
        np.log1p(mw),
        np.sqrt(max(rho, 0.0)) if np.isfinite(rho) else np.nan,
    ], dtype=float)


def predict_mlp_np(bundle: dict, X: np.ndarray) -> np.ndarray:
    X_s = bundle["sc"].transform(bundle["imp"].transform(X)).astype(np.float64)
    sd = bundle["state_dict_np"]
    h = np.maximum(X_s @ sd["net.0.weight"].T + sd["net.0.bias"], 0.0)
    h = np.maximum(h @ sd["net.3.weight"].T + sd["net.3.bias"], 0.0)
    return (h @ sd["net.6.weight"].T + sd["net.6.bias"]).ravel()


def _assemble_features(art: dict, X_tab: np.ndarray, X_wl: np.ndarray) -> np.ndarray:
    W = art["svd"].transform(X_wl)
    X_full = np.hstack([X_tab, W]).astype(float)
    mask = art["log_mask"]
    if np.any(mask):
        X_full[:, mask] = np.sign(X_full[:, mask]) * np.log1p(np.abs(X_full[:, mask]))
    return X_full


def predict_artifact(art: dict, X_tab: np.ndarray, X_wl: np.ndarray) -> np.ndarray:
    X_full = _assemble_features(art, X_tab, X_wl)
    model = art["model"]
    if isinstance(model, dict) and model.get("kind") == "stack_convex":
        pred = np.zeros(len(X_full), dtype=float)
        for name, w in zip(model["member_names"], model["weights"]):
            if w <= 1e-9:
                continue
            m = model["members"][name]
            pred += w * (predict_mlp_np(m, X_full) if name == "mlp" else m.predict(X_full))
        return pred
    return model.predict(X_full)


def liver_gpr_uncertainty(art: dict, X_tab: np.ndarray, X_wl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Native GPR-Matern posterior std and sigma_post / sigma_prior ratio."""
    X_full = _assemble_features(art, X_tab, X_wl)
    pipe = art["model"]
    Xt = pipe.named_steps["sc"].transform(pipe.named_steps["imp"].transform(X_full))
    _mu, sd = pipe.named_steps["m"].predict(Xt, return_std=True)
    kern = pipe.named_steps["m"].kernel_
    prior_ceiling = float(np.sqrt(kern.k1.k1.constant_value + kern.k2.noise_level))
    sd = np.asarray(sd, dtype=float)
    return sd, sd / prior_ceiling


def load_artifacts() -> dict:
    return {
        ep: joblib.load(PKG / "models" / f"{ep}_a1rw.joblib")
        for ep in ("liver", "selectivity", "spleen", "raw264")
    }


def predict(smiles_list: list[str], arts: dict | None = None) -> pd.DataFrame:
    if arts is None:
        arts = load_artifacts()
    t1_rows, raw_rows, metas = [], [], []
    for smi in smiles_list:
        f = compute_cd_and_rho(smi)
        if not f:
            t1_rows.append(np.full(98, np.nan))
            raw_rows.append(np.full(61, np.nan))
            metas.append({"smiles": smi, "inchikey": "PARSE_ERROR", "descriptor_source": "none", "n_tert": np.nan, "rho": np.nan})
            continue
        ik = f["inchikey"]
        if ik in FROZEN_MAP:
            frd = FROZEN_MAP[ik]
            src = "frozen_lookup"
            d_use = {k: frd[k] for k in frd if k.startswith("cd_")}
            d_use["n_tert"] = float(frd["n_tert"])
            d_use["rho"] = float(frd["rho"])
        else:
            src = "computed_now"
            d_use = dict(f)

        f0_vec = np.zeros(len(F0_COLS), dtype=float)
        for j, col in enumerate(F0_COLS):
            if col in d_use:
                f0_vec[j] = float(d_use[col])
            elif col in ("role_known_il", "role_known_hl", "frac_sum_core4", "frac_sum_recomputed", "frac_closure_ok"):
                f0_vec[j] = 1.0
            elif col == "frac_ionizable":
                f0_vec[j] = 0.500
            elif col == "frac_helper":
                f0_vec[j] = 0.100
            elif col == "frac_cholesterol":
                f0_vec[j] = 0.385
            elif col == "frac_peg":
                f0_vec[j] = 0.015
            elif col.startswith("ctx_"):
                f0_vec[j] = 1.0 if col in (
                    "ctx_payload=mRNA", "ctx_route=intravenous",
                    "ctx_species=mouse", "ctx_assay_family=log luminescence",
                    "ctx_cell_line=NA", "ctx_in_vitro_in_vivo=in_vivo",
                    "ctx_dataset_name=NA",
                ) else 0.0
            else:
                f0_vec[j] = np.nan
        r_vec = compute_r_block(d_use)
        t1_rows.append(np.concatenate([f0_vec, [float(d_use["rho"])], r_vec]))
        raw_base = np.array([float(d_use.get(c, np.nan)) for c in RAW_CD_COLS], dtype=float)
        raw_rows.append(np.concatenate([raw_base, [float(d_use["rho"])], r_vec]))
        metas.append({"smiles": smi, "inchikey": ik, "descriptor_source": src, "n_tert": float(d_use["n_tert"]), "rho": float(d_use["rho"])})

    X_t1 = np.vstack(t1_rows)
    X_raw = np.vstack(raw_rows)
    wl_t1 = wl_counts_t1(smiles_list)
    wl_raw = wl_counts_raw264(smiles_list)

    preds = {
        "liver": predict_artifact(arts["liver"], X_t1, wl_t1),
        "selectivity": predict_artifact(arts["selectivity"], X_t1, wl_t1),
        "spleen": predict_artifact(arts["spleen"], X_t1, wl_t1),
        "raw264": predict_artifact(arts["raw264"], X_raw, wl_raw),
    }
    liver_std, liver_ratio = liver_gpr_uncertainty(arts["liver"], X_t1, wl_t1)

    out_rows = []
    for i, m in enumerate(metas):
        n_t, rh = m["n_tert"], m["rho"]
        in_d = bool(np.isfinite(rh) and (n_t > 0) and (RHO_MIN <= rh <= RHO_MAX))
        if not np.isfinite(n_t):
            reason = "SMILES 无法解析"
        elif n_t <= 0:
            reason = "无叔胺（n_tert=0）"
        elif not np.isfinite(rh):
            reason = "rho 无效"
        elif rh < RHO_MIN or rh > RHO_MAX:
            reason = f"rho={rh:.6f} 超出训练范围 [{RHO_MIN:.6f}, {RHO_MAX:.6f}]"
        else:
            reason = f"rho={rh:.6f} 在训练范围 [{RHO_MIN:.6f}, {RHO_MAX:.6f}]"
        row = dict(m)
        row["domain_status"] = "域内" if in_d else "域外"
        row["domain_reason"] = reason
        for ep in ("liver", "selectivity", "spleen", "raw264"):
            v = float(preds[ep][i])
            hw = float(HW_MAP[ep])
            row[f"pred_{ep}"] = round(v, 6)
            row[f"interval95_{ep}"] = f"[{v - hw:.3f}, {v + hw:.3f}]"
        pl = float(preds["liver"][i])
        psel = float(preds["selectivity"][i])
        psp = float(preds["spleen"][i])
        sd = float(liver_std[i]) if np.isfinite(liver_std[i]) else np.nan
        row["delta_spleen_minus_liver"] = round(psp - pl, 6)
        row["TS"] = round(psel + psp - max(pl, 0.0), 6)
        row["liver_gpr_std"] = round(sd, 6) if np.isfinite(sd) else np.nan
        row["liver_gpr_std_ratio"] = round(float(liver_ratio[i]), 6) if np.isfinite(liver_ratio[i]) else np.nan
        row["TS_LCB"] = round(psel + psp - max(pl + sd, 0.0), 6) if np.isfinite(sd) else np.nan
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone A1_RW LNP predictor (in vivo 3 endpoints + RAW264.7)")
    ap.add_argument("--smiles", nargs="*", help="One or more SMILES strings")
    ap.add_argument("--examples", type=str, help="CSV file containing a `smiles` column")
    ap.add_argument("--out", type=str, help="Optional output CSV path")
    args = ap.parse_args()

    if args.examples:
        df_in = pd.read_csv(args.examples)
        smiles_list = df_in["smiles"].astype(str).tolist()
    elif args.smiles:
        smiles_list = list(args.smiles)
    else:
        ap.error("Provide --smiles or --examples")

    res = predict(smiles_list)
    if args.out:
        res.to_csv(args.out, index=False)
    else:
        print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
