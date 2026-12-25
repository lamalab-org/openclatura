"""Hydroxy groups on skeletal ring nitrogen participate in suffix selection."""

import pytest
from rdkit import Chem

from openclatura import name, name_mol, opsin_available
from openclatura.opsin_verify import verify_with_opsin

CASES = [
    ("C1CN1O", "aziridin-1-ol"),
    ("ON1CCC1", "azetidin-1-ol"),
    ("ON1CCCC1", "pyrrolidin-1-ol"),
    ("ON1[C@H](C)CCC1", "(2R)-2-methylpyrrolidin-1-ol"),
    ("ON1CCN(O)CC1", "piperazine-1,4-diol"),
    ("ON1CCC(O)CC1", "piperidine-1,4-diol"),
    ("ON1C=CC=C1", "1H-pyrrol-1-ol"),
    # Senior suffixes still turn N-OH into a prefix.
    ("O=C(O)C1CCN(O)C1", "1-hydroxypyrrolidine-3-carboxylic acid"),
    ("ON1CC(=O)CC1", "1-hydroxypyrrolidin-3-one"),
    ("[O-][N+]1(C)CCCC1", "1-methyl-1-oxidopyrrolidinium"),
    ("CON1CCCC1", "1-methoxypyrrolidine"),
    ("[OH2+]N1CCCC1", "1-oxidaniumylpyrrolidine"),
    ("ON(C)C", "N-hydroxy-N-methylmethanamine"),
]


@pytest.mark.parametrize("smiles,expected", CASES)
def test_ring_n_hydroxy_suffix_selection(smiles, expected):
    mol = Chem.MolFromSmiles(smiles)
    for variant in (mol, Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))):
        result = name_mol(variant, include_trace=True)
        assert result.error is None
        assert result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,expected", CASES)
def test_generated_hydroxy_names_roundtrip(smiles, expected):
    result = name(smiles)
    assert result.error is None
    check = verify_with_opsin(result.name, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
