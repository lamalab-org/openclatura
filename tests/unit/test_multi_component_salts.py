"""Tests for multi-component salts, hydrates, hydrohalide adducts, and transition-metal counterions."""

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available
from openclatura.opsin_verify import verify_with_opsin

MULTI_COMPONENT_CASES = (
    pytest.param("O.O.[Na+].[Cl-]", "sodium chloride dihydrate", id="nacl-dihydrate"),
    pytest.param("O.O.O.CC(=O)[O-].[Na+]", "sodium acetate trihydrate", id="na-acetate-trihydrate"),
    pytest.param("O.O.[Mg+2].[Cl-].[Cl-]", "magnesium dichloride dihydrate", id="mgcl2-dihydrate"),
    pytest.param("[Cu+2].[O-]S(=O)(=O)[O-].O.O.O.O.O", "copper(2+) sulfate pentahydrate", id="cuso4-pentahydrate"),
    pytest.param("Cl.Cl.C1CCNCC1", "piperidine dihydrochloride", id="piperidine-2hcl"),
    pytest.param("Cl.Cl.c1ccc(CN)cc1", "1-phenylmethanamine dihydrochloride", id="benzylamine-2hcl"),
    pytest.param("Br.Br.CCN", "ethanamine dihydrobromide", id="ethanamine-2hbr"),
    pytest.param("[Fe+2].CC(=O)[O-].CC(=O)[O-]", "iron(2+) diacetate", id="fe2-diacetate"),
    pytest.param("[Zn+2].CC(=O)[O-].CC(=O)[O-]", "zinc diacetate", id="zn-acetate"),
    pytest.param("[Ag+].[O-][N+](=O)[O-]", "silver nitrate", id="agno3"),
    pytest.param("[Ba+2].[O-]S(=O)(=O)[O-]", "barium sulfate", id="baso4"),
    pytest.param("[Na+].[Na+].[O-]C(=O)C(=O)[O-]", "disodium ethanedioate", id="na2-oxalate"),
    pytest.param("[Na+].CS(=O)(=O)[O-].O.O", "sodium methanesulfonate dihydrate", id="na-mesylate-dihydrate"),
    pytest.param("[Li+].CC(=O)[O-].O.O", "lithium acetate dihydrate", id="li-acetate-dihydrate"),
    pytest.param("[Mn+2].[Cl-].[Cl-].O.O.O.O", "manganese(2+) dichloride tetrahydrate", id="mncl2-tetrahydrate"),
    pytest.param("I.I.c1ccncc1", "pyridine dihydroiodide", id="pyridine-2hi"),
    pytest.param("F.F.CCN", "ethanamine dihydrofluoride", id="ethanamine-2hf"),
    pytest.param("Cl.Cl.Cl.CN1CCNCC1", "1-methylpiperazine trihydrochloride", id="methylpiperazine-3hcl"),
    pytest.param("O.O.O.O.O.O.O.[Mg+2].[O-]S(=O)(=O)[O-]", "magnesium sulfate heptahydrate", id="mgso4-heptahydrate"),
    pytest.param("c1ccccc1.CCO", "benzene ethanol", id="benzene-ethanol"),
)

NON_OPSIN_SALTS = (
    pytest.param("[Fe+2].[Cl-].[Cl-]", "iron(2+) dichloride", id="fecl2"),
    pytest.param("[Fe+3].[Cl-].[Cl-].[Cl-]", "iron(3+) trichloride", id="fecl3"),
)


@pytest.mark.parametrize(("smiles", "expected"), MULTI_COMPONENT_CASES + NON_OPSIN_SALTS)
def test_multi_component_salts_and_atom_order_invariance(smiles: str, expected: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = name_mol(mol)
    assert result.ok, result.error
    assert result.name == expected

    reversed_mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    reversed_result = name_mol(reversed_mol)
    assert reversed_result.ok, reversed_result.error
    assert reversed_result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN is unavailable")
@pytest.mark.parametrize(("smiles", "expected"), MULTI_COMPONENT_CASES)
def test_multi_component_salts_roundtrip_through_opsin(smiles: str, expected: str) -> None:
    check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
    assert check.canonical_original == check.canonical_roundtrip
