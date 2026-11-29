"""P-24.3, P-24.4 and P-24.6 polycyclic-component spiro names."""

import random

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available, verify_with_opsin

CASES = (
    (
        "C1CCC2C(C1)C21C2CCCCC21",
        "7,7'-spirobi[bicyclo[4.1.0]heptane]",
    ),
    (
        "C1CC2C(C1)C21C2CC3(CC4CC4C3)CC21",
        "3,3':6',6''-dispiroter[bicyclo[3.1.0]hexane]",
    ),
    (
        "C1=CC2(CCC3(CC2)c2ccccc2-c2ccccc23)c2ccccc21",
        "dispiro[fluorene-9,1'-cyclohexane-4',1''-indene]",
    ),
)


def _orders(size: int) -> tuple[list[int], ...]:
    shuffled = list(range(size))
    random.Random(24).shuffle(shuffled)
    return list(range(size)), list(reversed(range(size))), shuffled


@pytest.mark.parametrize(("smiles", "expected"), CASES)
def test_polycyclic_spiro_pin_is_exact_and_atom_order_invariant(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(graph)
    for order in _orders(graph.GetNumAtoms()):
        permuted = Chem.RenumberAtoms(graph, order)
        assert Chem.MolToSmiles(permuted) == canonical
        result = name_mol(permuted, include_trace=True, verify_self=True)
        assert result.error is None, result
        assert result.name == expected
        assert result.self_audit is not None
        assert result.self_audit.coverage is not None
        assert not result.self_audit.coverage.unnamed_atoms


@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize(("smiles", "expected"), CASES)
def test_polycyclic_spiro_pin_round_trips_through_opsin(smiles, expected):
    check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
