"""Tests for IUPAC carbene (-ylidene) and carbon monoradical (-yl) naming."""

from __future__ import annotations

import pytest
from rdkit import Chem

from openclatura import name as name_one
from openclatura import name_mol


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        # Acyclic & substituted carbenes
        ("[CH2]", "methylidene"),
        ("Cl[C]Cl", "dichloromethylidene"),
        ("F[C]F", "difluoromethylidene"),
        ("C[CH]", "ethylidene"),
        ("C[C]C", "propan-2-ylidene"),
        ("C=C[CH]", "prop-2-en-1-ylidene"),
        ("C#C[CH]", "prop-2-yn-1-ylidene"),
        ("[C]=C=C", "propa-1,2-dien-1-ylidene"),
        ("O=C(C)[CH]", "2-oxopropylidene"),
        ("CO[C]OC", "dimethoxymethylidene"),
        ("CN(C)[C]N(C)C", "bis(dimethylamino)methylidene"),
        ("C1=CC=C([C]C2=CC=CC=C2)C=C1", "diphenylmethylidene"),
        # Cyclic, heterocyclic, fused & bridged carbenes
        ("[C]1CC1", "cyclopropylidene"),
        ("[C]1C=C1", "cycloprop-2-en-1-ylidene"),
        ("C#CC1=C[C]1", "2-ethynylcycloprop-2-en-1-ylidene"),
        ("[C]1CCCCC1", "cyclohexylidene"),
        ("O=C1CC[C]C1", "3-oxocyclopentylidene"),
        ("CN1C=CN(C)[C]1", "1,3-dimethyl-1H,3H-imidazol-2-ylidene"),
        ("CN1CCN(C)[C]1", "1,3-dimethylimidazolidin-2-ylidene"),
        ("C1CC2CC1[C]2", "bicyclo[2.1.1]hexan-5-ylidene"),
        ("c1ccc2c(c1)[C]c1ccccc1-2", "9H-fluoren-9-ylidene"),
        # Acyclic, vinyl, alkynyl, halo & acyl carbon monoradicals
        ("[CH3]", "methyl"),
        ("C[CH2]", "ethyl"),
        ("CC[CH]C", "butan-2-yl"),
        ("C[C](C)C", "tert-butyl"),
        ("C=C[CH2]", "prop-2-en-1-yl"),
        ("C#C[CH2]", "prop-2-yn-1-yl"),
        ("[CH]=C", "ethenyl"),
        ("[C]#C", "ethynyl"),
        ("F[C](F)F", "trifluoromethyl"),
        ("CC(=O)[CH2]", "2-oxopropyl"),
        ("C[C]=O", "acetyl"),
        # Aryl, heteroaryl, cyclic, bridged & multi-component carbon monoradicals
        ("c1ccccc1[CH2]", "benzyl"),
        ("c1ccc([C](c2ccccc2)c2ccccc2)cc1", "triphenylmethyl"),
        ("[c]1ccccc1", "phenyl"),
        ("[c]1ccncc1", "pyridin-4-yl"),
        ("[c]1cccs1", "thiophen-2-yl"),
        ("[c]1ccco1", "furan-2-yl"),
        ("C1CC2CC1[CH]2", "bicyclo[2.1.1]hexan-5-yl"),
        ("c1ccc2c(c1)[CH]c1ccccc1-2", "9H-fluoren-9-yl"),
        ("[CH3].[Na+].[Cl-]", "sodium chloride methyl"),
        # Spiro, fused, chiral, E/Z, sulfonyl, silyl & heterocyclyl carbenes/radicals
        ("C1CC2(C1)CC[C]C2", "spiro[3.4]octan-6-ylidene"),
        ("C1CC2(C1)CC[CH]C2", "spiro[3.4]octan-6-yl"),
        ("[c]1ccc2ccccc2c1", "naphthalen-2-yl"),
        ("[c]1cccc2ccccc12", "naphthalen-1-yl"),
        ("[c]1ccc2ncccc2c1", "quinolin-6-yl"),
        ("C[C@H](O)[CH2]", "(2R)-2-hydroxypropyl"),
        ("C[C@H](F)[CH]", "(2R)-2-fluoropropylidene"),
        ("C/C=C/[CH2]", "(2E)-but-2-en-1-yl"),
        ("C/C=C/[CH]", "(2E)-but-2-en-1-ylidene"),
        ("CS(=O)(=O)[CH2]", "(methylsulfonyl)methyl"),
        ("CS(=O)(=O)[CH]", "(methylsulfonyl)methylidene"),
        ("C[Si](C)(C)[CH2]", "(trimethylsilyl)methyl"),
        ("C[Si](C)(C)[CH]", "(trimethylsilyl)methylidene"),
        ("O=C1CCC(=O)N1[CH]", "(2,5-dioxopyrrolidin-1-yl)methylidene"),
        ("c1ccc(O[C]c2ccccc2)cc1", "(phenoxy)(phenyl)methylidene"),
        ("c1ccc2[nH]c(c3ccc[c]c3)cc2c1", "3-(1H-indol-2-yl)phenyl"),
    ],
)
def test_carbon_carbenes_and_monoradicals_name_accurately(smiles: str, expected: str) -> None:
    result = name_one(smiles)
    assert result.ok, (smiles, result.error)
    assert result.name == expected

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    reversed_result = name_mol(reversed_mol)
    assert reversed_result.ok, (smiles, reversed_result.error)
    assert reversed_result.name == expected


@pytest.mark.parametrize(
    "smiles",
    [
        "[CH2][S](C)C",
        "[CH2][P](C)(C)C",
        "[CH2]C[S](C)C",
        "[13CH3]",
        "[CH2]C[18O]C",
        "[CH2][B-](F)(F)F",
        "C[O]",
        "[CH2][CH2]",
        "[CH3-]",
        "[CH3+]",
        "[BH4-]",
    ],
)
def test_unsupported_radicals_and_charges_still_fail_explicitly(smiles: str) -> None:
    result = name_one(smiles)
    assert not result.ok, (smiles, result.name)
    assert result.name == ""
    assert result.error
