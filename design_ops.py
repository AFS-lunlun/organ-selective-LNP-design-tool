"""Mechanism SMARTS operators used by the Streamlit design tab (Part 5/6)."""
from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, rdFingerprintGenerator

RXNS: dict[str, Chem.rdChemReactions.ChemicalReaction] = {
    "Amide_to_Ester": AllChem.ReactionFromSmarts("[C:1](=O)[NH][C:2]>>[C:1](=O)O[C:2]"),
    "OH_to_OMe": AllChem.ReactionFromSmarts("[C:1][OH]>>[C:1]OC"),
    "Tail_C-2": AllChem.ReactionFromSmarts("[CH2:1][CH2:2][CH2:3][CH3:4]>>[CH2:1][CH3:2]"),
    "Tail_C+2": AllChem.ReactionFromSmarts("[CH2:1][CH3:2]>>[CH2:1][CH2:2]CC"),
    "Tail_C+4": AllChem.ReactionFromSmarts("[CH2:1][CH3:2]>>[CH2:1][CH2:2]CCCC"),
    "Add_OH_tail": AllChem.ReactionFromSmarts("[CH2:1][CH3:2]>>[CH2:1][CH2:2]O"),
    "Ester_to_Amide": AllChem.ReactionFromSmarts("[C:1](=O)O[C:2]>>[C:1](=O)N[C:2]"),
    "H_alkene": AllChem.ReactionFromSmarts("[C:1]=[C:2]>>[C:1]-[C:2]"),
    "Add_alkene_tail": AllChem.ReactionFromSmarts(
        "[CH2:1][CH2:2][CH2:3][CH3:4]>>[CH2:1][CH:2]=[CH:3][CH3:4]"
    ),
}

OP_HELP = {
    "Amide_to_Ester": "Remove amide HBD → often ↑lipophilicity / liver window",
    "OH_to_OMe": "Methylate OH → ↓TPSA; enriched in high-TS virtual screen",
    "Tail_C-2": "Shorten terminal alkyl by 2C → tune ρ upward",
    "Tail_C+2": "Extend terminal alkyl by 2C → tune ρ / MW",
    "Tail_C+4": "Extend terminal alkyl by 4C → lower ρ",
    "Add_OH_tail": "Add terminal OH → ↑HBD/TPSA; spleen-targeting motif",
    "Ester_to_Amide": "Introduce amide HBD → depleted in high-TS pool",
    "H_alkene": "Saturate alkene",
    "Add_alkene_tail": "Introduce unsaturation in tail",
}


def enumerate_operator(smiles: str, op_name: str, max_prod: int = 8) -> list[dict]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or op_name not in RXNS:
        return []
    parent_fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
    parent_ik = Chem.MolToInchiKey(mol)
    rows: list[dict] = []
    seen: set[str] = set()
    try:
        products = RXNS[op_name].RunReactants((mol,))
    except Exception:
        return []
    for prod_tuple in products:
        if len(rows) >= max_prod:
            break
        for pm in prod_tuple:
            try:
                Chem.SanitizeMol(pm)
                vsmi = Chem.MolToSmiles(pm)
                ik = Chem.MolToInchiKey(pm)
            except Exception:
                continue
            if not vsmi or ik in seen or ik == parent_ik:
                continue
            seen.add(ik)
            vmol = Chem.MolFromSmiles(vsmi)
            if vmol is None:
                continue
            vfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(vmol)
            tani = float(DataStructs.TanimotoSimilarity(parent_fp, vfp))
            rows.append(
                {
                    "operator": op_name,
                    "var_smiles": vsmi,
                    "var_inchikey": ik,
                    "tanimoto_to_parent": round(tani, 4),
                }
            )
            if len(rows) >= max_prod:
                break
    return rows
