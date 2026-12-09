#!/usr/bin/env python3
"""Regression test for standalone A1_RW model_package against 10 Golden Cases."""
from pathlib import Path
import numpy as np
import pandas as pd
import predictor

PKG = Path(__file__).resolve().parent


def main() -> None:
    ex = pd.read_csv(PKG / "examples.csv")
    exp = pd.read_csv(PKG / "golden_expected.csv")
    got = predictor.predict(ex["smiles"].astype(str).tolist())

    assert (got["inchikey"].values == exp["inchikey"].values).all(), "InChIKey mismatch"
    assert (got["descriptor_source"].values == exp["descriptor_source"].values).all(), "descriptor_source mismatch"
    assert (got["domain_status"].values == exp["domain_status"].values).all(), "domain_status mismatch"

    for ep in ("liver", "selectivity", "spleen", "raw264"):
        diff = float(np.max(np.abs(got[f"pred_{ep}"].values - exp[f"pred_{ep}"].values)))
        print(f"  [{ep:11s}] max |diff| = {diff:.2e}")
        assert diff < 1e-5, f"{ep} prediction mismatch: {diff}"

    print("ALL 10 GOLDEN CASES PASSED (4 A1_RW endpoints, max diff < 1e-5)!")


if __name__ == "__main__":
    main()
