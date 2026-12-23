"""Linear P-24.6 assemblies with fused/bridged components.

These tests establish structural naming support, not universal PIN selection
for mixed assemblies. In particular, component numbering is still selected
locally and may not minimize junction locants in final citation order.
"""

import pytest
from rdkit import Chem
from test_spiro_composed_parent_families import _permuted

from openclatura import name_mol, opsin_available, verify_with_opsin
from openclatura.chains import find_ring_systems
from openclatura.graph_io import read_smiles

CASES = [
    ("C12(CC1)C1CC3(C(C2)N1)CC1(C3)CCCC1", "trispiro[", "bicyclo[2.2.1]heptane"),
    ("C[C@@H]1CCCC12CC1(C3CC4(CC4)C(C1)C3)C2", "trispiro[", "bicyclo[2.2.1]heptane"),
    ("O1C2(C1)C1CC3(C(C2)C1)CC1(C3)CCCC1", "trispiro[", "bicyclo[2.2.1]heptane"),
    ("C12(CC1)CC1(C2)CCC2(CC1)C1CC3(C(C2)C1)CC1(CC3)CCC1", "pentaspiro[", "bicyclo[2.2.1]heptane"),
    ("C12(CC1)C1CC3(C(C2)C1)CC1(C3)CCCC1", "trispiro[", "bicyclo[2.2.1]heptane"),
    ("C12(CC1)CC1(C3=CC=CC=C32)CC3(CC1)CCC3", "trispiro[", "indene"),
    ("C12(CC1)CCC1(CC2)C2CC3(C(C1)C2)CC2(CC3)CCC2", "tetraspiro[", "bicyclo[2.2.1]heptane"),
    ("C12(CC1)C1CC3(C(C2)C1)CC1(C3)CC(CC1)=O", "trispiro[", "bicyclo[2.2.1]heptane"),
    ("CC1CCCC12CC1(C3CC4(CC4)C(C1)C3)C2", "trispiro[", "bicyclo[2.2.1]heptane"),
]


@pytest.mark.parametrize("smiles,prefix,component", CASES)
def test_extended_assemblies_are_traced_and_atom_bond_order_independent(smiles, prefix, component):
    graph = Chem.MolFromSmiles(smiles)
    names = []
    for permutation in (graph, _permuted(graph, "reverse"), _permuted(graph, 17)):
        result = name_mol(permutation, include_trace=True)
        assert result.error is None, result.error
        assert prefix in result.name
        assert component in result.name
        assert "(spiro[" not in result.name
        assert "'''" in result.name
        names.append(result.name)
    assert len(set(names)) == 1


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,prefix,component", CASES)
def test_extended_assemblies_roundtrip_without_standardization(smiles, prefix, component):
    result = name_mol(Chem.MolFromSmiles(smiles))
    assert result.error is None, result.error
    check = verify_with_opsin(result.name, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()


def test_mixed_ring_system_does_not_absorb_monocyclic_arms():
    mol = read_smiles("C12(CC1)C1CC3(C(C2)C1)CC1(C3)CCCC1")
    systems = find_ring_systems(mol)
    assert sorted(len(system.atoms) for system in systems) == [3, 4, 5, 7]
    assert sum(system.is_bicycle for system in systems) == 1
