"""P-24.2.2–4 monocyclic polyspiro parents, including issue #123.

The hydrocarbon/heterocycle references are the worked examples in
https://iupac.qmul.ac.uk/BlueBook/P2.html#P-24.2.2 and P-24.2.3/4.
SMILES were independently decoded from those names with OPSIN.
"""

import random

import pytest
from rdkit import Chem

from openclatura import name, name_mol, opsin_available
from openclatura.chains import find_ring_systems
from openclatura.graph_io import read_smiles
from openclatura.opsin_verify import verify_with_opsin
from openclatura.polyspiro import descriptor_edges, polyspiro_descriptor_and_numberings

CASES = [
    ("C1=CC12CCC1(CCC3(CC3)CC1)CC2", "trispiro[2.2.2.2^{9}.2^{6}.2^{3}]pentadec-1-ene"),
    ("CC1CC12CCC1(CCC3(CC3)CC1)CC2", "1-methyltrispiro[2.2.2.2^{9}.2^{6}.2^{3}]pentadecane"),
    (
        "O=C1C2(COC3(CCCC3)OC2)CCC21COC1(CCCC1)OC2",
        "6,12,18,23-tetraoxatetraspiro[4.2.1.2.4^{13}.2^{10}.2^{8}.2^{5}]tricosan-9-one",
    ),
    ("C1CC12CCC1(CCC3(CC3)CC1)CC2", "trispiro[2.2.2.2^{9}.2^{6}.2^{3}]pentadecane"),
    ("C1CC12CCC1(CC1)CCC1(CC1)CC2", "trispiro[2.2.2^{6}.2.2^{11}.2^{3}]pentadecane"),
    (
        "C1CC12CCC1(CCC3(CC3)CCC3(CC3)CC1)CC2",
        "tetraspiro[2.2.2.2^{9}.2.2^{14}.2^{6}.2^{3}]icosane",
    ),
    (
        "C1CC12C1(CC1)CC1(CC3(CC3)C3(CC3)C1)CC2",
        "pentaspiro[2.0.2^{4}.1.1.2^{10}.0.2^{13}.1^{8}.2^{3}]octadecane",
    ),
    ("C1CC12CCC1(CCC3(CC3)CC1)CCC2", "trispiro[2.2.2.2^{9}.2^{6}.3^{3}]hexadecane"),
    (
        "C1CC12C1(OOC3(C4(CC4)CCC34CC4)OO1)C1(CC1)CC2",
        "5,6,16,17-tetraoxahexaspiro[2.0.2.0.2^{8}.2.2^{13}.0^{7}.2^{4}.0.2^{18}.2^{3}]docosane",
    ),
]


@pytest.mark.parametrize("smiles,expected", CASES)
def test_polyspiro_names_and_atom_order(smiles, expected):
    mol = Chem.MolFromSmiles(smiles)
    for seed in range(4):
        order = list(range(mol.GetNumAtoms()))
        random.Random(seed).shuffle(order)
        result = name_mol(Chem.RenumberAtoms(mol, order), include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


@pytest.mark.parametrize("smiles,expected", CASES)
def test_polyspiro_parent_carries_audited_numberings(smiles, expected):
    mol = read_smiles(smiles)
    (system,) = find_ring_systems(mol)
    parent = system.ring_parent
    assert parent.kind == "polyspiro"
    assert parent.audit_ok
    assert parent.numbering_candidates
    for numbering in parent.numbering_candidates:
        assert len(numbering.path) == len(set(numbering.path)) == len(system.atoms)
        assert numbering.audit_ok
        decoded = descriptor_edges(parent.descriptor)
        source = {
            tuple(sorted((numbering.atom_to_locant[b.u], numbering.atom_to_locant[b.v])))
            for b in mol.bonds.values()
            if b.u in system.atoms and b.v in system.atoms
        }
        assert decoded == source


def test_distinct_linear_and_branched_closures_are_not_interchangeable():
    assert descriptor_edges("trispiro[2.2.2.2^{9}.2^{6}.2^{3}]") != descriptor_edges(
        "trispiro[2.2.2^{6}.2.2^{11}.2^{3}]"
    )


@pytest.mark.parametrize("descriptor", ["trispiro[2.2.2.2^{99}.2^{6}.2^{3}]", "trispiro[2.2.x]"])
def test_invalid_closures_are_rejected(descriptor):
    with pytest.raises(ValueError):
        descriptor_edges(descriptor)


@pytest.mark.parametrize("smiles", ["C1C2C1C1(CC1)C21CC1", "C1CC2CCC3CCC4CCCCC4C3C2C1"])
def test_fused_and_bridged_components_are_not_monocyclic_polyspiro(smiles):
    mol = read_smiles(smiles)
    atoms = set(mol.atoms)
    edges = {tuple(sorted((b.u, b.v))) for b in mol.bonds.values()}
    assert polyspiro_descriptor_and_numberings(mol, atoms, edges) is None


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,expected", CASES)
def test_generated_polyspiro_names_roundtrip(smiles, expected):
    result = name(smiles)
    assert result.error is None
    check = verify_with_opsin(result.name, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
