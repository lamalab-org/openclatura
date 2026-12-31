"""Tests for charged boron/silicon/halogen substituents (#201): no silent charge drops."""

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available
from openclatura.heteroatom_subgraphs import _name_supported_heteroatom_subgraph
from openclatura.molecule import Molecule
from openclatura.opsin_verify import verify_with_opsin

ANIONIC_SUBSTITUENT_CASES = (
    pytest.param("CC[BH3-]", "boranuidylethane", id="ethylborate"),
    pytest.param("CC[SiH4-]", "silanuidylethane", id="ethylsilicate"),
    pytest.param("CC[GeH4-]", "germanuidylethane", id="ethylgermanate"),
    pytest.param("CC[SnH4-]", "stannanuidylethane", id="ethylstannate"),
    pytest.param("CC[PbH4-]", "plumbanuidylethane", id="ethylplumbate"),
    pytest.param(
        "COCCCn1nccc1[B-](F)(F)F",
        "1-(3-methoxypropyl)-5-(trifluoroboranuidyl)-1H-pyrazole",
        id="pyrazole-bf3",
    ),
    pytest.param(
        "FC(F)c1cccc([B-](F)(F)F)c1Cl.[K+]",
        "potassium 2-chloro-1-(difluoromethyl)-3-(trifluoroboranuidyl)benzene",
        id="k-aryl-bf3",
    ),
    pytest.param(
        "c1ccc([B-](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
        "(triphenylboranuidyl)benzene",
        id="tetraphenylborate",
    ),
    pytest.param(
        "Cc1ccc([B-](c2ccccc2)(c2ccccc2)c2ccc(C)cc2)cc1",
        "1-methyl-4-((4-methylphenyl)diphenylboranuidyl)benzene",
        id="tolyl-triphenylborate",
    ),
    pytest.param(
        "FC(F)(F)c1ccc([B-](c2ccc(C(F)(F)F)cc2)(c2ccc(C(F)(F)F)cc2)c2ccc(C(F)(F)F)cc2)cc1.[Na+]",
        "sodium 1-(trifluoromethyl)-4-(tris(4-(trifluoromethyl)phenyl)boranuidyl)benzene",
        id="na-tetrakis-cf3-phenylborate",
    ),
    pytest.param(
        "N#C[BH3-]",
        "boranuidylmethanenitrile",
        id="cyanoborohydride",
    ),
    pytest.param(
        "C[B-](C)(C)c1ccccc1",
        "(trimethylboranuidyl)benzene",
        id="trimethylphenylborate",
    ),
)


@pytest.mark.parametrize(("smiles", "expected"), ANIONIC_SUBSTITUENT_CASES)
def test_anionic_boron_substituents_preserve_charge_and_atom_order(smiles: str, expected: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = name_mol(mol)
    assert result.ok, (smiles, result.error)
    assert result.name == expected

    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    reversed_result = name_mol(reversed_mol)
    assert reversed_result.ok, (smiles, reversed_result.error)
    assert reversed_result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN is unavailable")
@pytest.mark.parametrize(("smiles", "expected"), ANIONIC_SUBSTITUENT_CASES)
def test_anionic_boron_substituents_roundtrip_through_opsin(smiles: str, expected: str) -> None:
    check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
    assert check.canonical_original == check.canonical_roundtrip


@pytest.mark.parametrize(
    "smiles",
    [
        "CC[BH2-2]",
        "CC[SiH-2]",
        "CC[SiH2-]",
        "CC[GeH2-]",
        "CC[SnH2-]",
        "CC[PbH2-]",
        "CNCC(C)(C)[I-]CC[I-]C",
        "O=C(C=C[C+](c1ccccc1)c1ccccc1)NO",
    ],
)
def test_unhandled_charged_substituents_do_not_silently_drop_charge(smiles: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = name_mol(mol)
    assert not result.ok, (smiles, result.name)
    assert result.name == ""


@pytest.mark.parametrize(("element", "prefix"), [("Al", "alumanuidyl"), ("Ga", "gallanuidyl")])
@pytest.mark.parametrize("order", [1, 2])
def test_intact_group_13_subgraphs(element, prefix, order):
    # RDKit sanitization may disconnect metal-carbon bonds. Exercise the
    # actual dispatch with the intact graph for both attachment orders.
    mol = Molecule()
    parent = mol.add_atom("C").idx
    atom = mol.add_atom(element, charge=-1, total_h_count=4 - order).idx
    mol.add_bond(parent, atom, order=order)
    result = _name_supported_heteroatom_subgraph(mol, atom, {parent}, parent, pytest.fail)
    assert result == prefix + ("idene" if order == 2 else "")
