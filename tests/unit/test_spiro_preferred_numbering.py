"""P-24.2: skeleton numbering precedes combined heteroatom locants.

References: https://iupac.qmul.ac.uk/BlueBook/P2.html#P-24.2.4
"""

import random

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available, verify_with_opsin

CASES = [
    ("C1CCCC12NCCOC2", "9-oxa-6-azaspiro[4.5]decane"),
    ("C1CCCC12CSCNC2", "7-thia-9-azaspiro[4.5]decane"),
    ("C1CCCC12CC1(CCCC1)CC2", "dispiro[4.1.4^{7}.2^{5}]tridecane"),
    ("C1CCCC12OOC1(CCCC1)OO2", "6,7,13,14-tetraoxadispiro[4.2.4^{8}.2^{5}]tetradecane"),
    ("C1CC12CCC1(CCC1)CC2", "dispiro[2.2.3^{6}.2^{3}]undecane"),
    ("C1CC12CC1(OCC1)C2", "6-oxadispiro[2.1.3^{5}.1^{3}]nonane"),
    ("CC1CC12CC1(CC1)C2", "1-methyldispiro[2.1.2^{5}.1^{3}]octane"),
    ("C1CC12CC1(NCCOC1)C2", "9-oxa-6-azadispiro[2.1.5^{5}.1^{3}]undecane"),
    ("C1CC12CC1(CC3(NCCOC3)C1)C2", "11-oxa-8-azatrispiro[2.1.1.5^{7}.1^{5}.1^{3}]tetradecane"),
]


@pytest.mark.parametrize("smiles,expected", CASES)
def test_preferred_spiro_numbering_is_atom_order_independent(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    for seed in range(4):
        order = list(range(graph.GetNumAtoms()))
        random.Random(seed).shuffle(order)
        result = name_mol(Chem.RenumberAtoms(graph, order), include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,expected", CASES)
def test_preferred_spiro_numbering_roundtrips(smiles, expected):
    check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
