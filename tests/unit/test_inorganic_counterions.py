"""Tests for inorganic salt counterions (#199): haloborates, halopnictogenates, and oxohalates."""

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available
from openclatura.opsin_verify import verify_with_opsin

COUNTERION_CASES = (
    pytest.param("F[B-](F)(F)F", "tetrafluoroborate", id="tetrafluoroborate"),
    pytest.param("[Na+].F[B-](F)(F)F", "sodium tetrafluoroborate", id="na-bf4"),
    pytest.param("Cl[B-](Cl)(Cl)Cl", "tetrachloroborate", id="tetrachloroborate"),
    pytest.param("[K+].F[P-](F)(F)(F)(F)F", "potassium hexafluorophosphate", id="k-pf6"),
    pytest.param("F[Sb-](F)(F)(F)(F)F", "hexafluoroantimonate", id="sbf6"),
    pytest.param("[O-][Cl+3]([O-])([O-])[O-]", "perchlorate", id="perchlorate-charge-sep"),
    pytest.param("Cl(=O)(=O)(=O)[O-]", "perchlorate", id="perchlorate-hypervalent"),
    pytest.param("[Na+].[O-][Cl+3]([O-])([O-])[O-]", "sodium perchlorate", id="na-clo4-charge-sep"),
    pytest.param("[Na+].Cl(=O)(=O)(=O)[O-]", "sodium perchlorate", id="na-clo4-hypervalent"),
    pytest.param("O=Cl(=O)[O-]", "chlorate", id="chlorate-hypervalent"),
    pytest.param("[O-][Cl+2]([O-])[O-]", "chlorate", id="chlorate-charge-sep"),
    pytest.param("O=Cl[O-]", "chlorite", id="chlorite-hypervalent"),
    pytest.param("[O-][Cl+][O-]", "chlorite", id="chlorite-charge-sep"),
    pytest.param("Cl[O-]", "hypochlorite", id="hypochlorite"),
    pytest.param("O=Br(=O)[O-]", "bromate", id="bromate"),
    pytest.param("O=I(=O)[O-]", "iodate", id="iodate"),
    pytest.param("O=I(=O)(=O)[O-]", "periodate", id="periodate"),
    pytest.param("O=S(=S)([O-])[O-]", "thiosulfate", id="thiosulfate"),
    pytest.param("[Na+].[Na+].O=S(=S)([O-])[O-]", "disodium thiosulfate", id="na2-thiosulfate"),
    pytest.param("[K+].O=[Mn](=O)(=O)[O-]", "potassium permanganate", id="kmno4"),
    pytest.param("[K+].[K+].O=[Cr](=O)([O-])[O-]", "dipotassium chromate", id="k2cro4"),
    pytest.param("[K+].[K+].O=[Cr](=O)([O-])O[Cr](=O)(=O)[O-]", "dipotassium dichromate", id="k2cr2o7"),
    pytest.param("O=S(=O)(O)[O-]", "hydrogen sulfate", id="hydrogen-sulfate"),
    pytest.param("[Na+].O=S(=O)(O)[O-]", "sodium hydrogen sulfate", id="nahso4"),
    pytest.param("O=P(O)(O)[O-]", "dihydrogen phosphate", id="dihydrogen-phosphate"),
    pytest.param("O=P(O)([O-])[O-]", "hydrogen phosphate", id="hydrogen-phosphate"),
    pytest.param("O=C(O)[O-]", "hydrogen carbonate", id="hydrogen-carbonate"),
    pytest.param("[Na+].O=C(O)[O-]", "sodium hydrogen carbonate", id="nahco3"),
    pytest.param("O=S(O)[O-]", "hydrogen sulfite", id="hydrogen-sulfite"),
    pytest.param(
        "[Mg+2].[O-][Cl+3]([O-])([O-])[O-].[O-][Cl+3]([O-])([O-])[O-]", "magnesium diperchlorate", id="mg-clo4-2"
    ),
    pytest.param("O.[Na+].[O-][Cl+3]([O-])([O-])[O-]", "sodium perchlorate water", id="na-clo4-water"),
    pytest.param(
        "O.O.[Mg+2].Cl(=O)(=O)(=O)[O-].Cl(=O)(=O)(=O)[O-]", "magnesium diperchlorate dihydrate", id="mg-clo4-2-2h2o"
    ),
    pytest.param(
        "O=C(CN1CCCCC1)[NH+]1CCCCC1.[O-][Cl+3]([O-])([O-])[O-]",
        "2-(piperidin-1-yl)-1-(piperidinium-1-yl)ethan-1-one perchlorate",
        id="lit-piperidinium-perchlorate",
    ),
    pytest.param(
        "C[Si](C)(C)C#C[P+](c1ccccc1)(c1ccccc1)c1ccccc1.F[B-](F)(F)F",
        "triphenyl(2-(trimethylsilyl)ethynyl)phosphanium tetrafluoroborate",
        id="lit-phosphanium-bf4",
    ),
    pytest.param(
        "CN(C=N)C(=O)[NH+](C)C.F[B-](F)(F)F",
        "N-(iminomethyl(methyl)carbamoyl)-N-methylmethanaminium tetrafluoroborate",
        id="lit-amidinourea-bf4",
    ),
)

NON_OPSIN_COUNTERIONS = (
    pytest.param("F[P-](F)(F)(F)(F)F", "hexafluorophosphate", id="pf6"),
    pytest.param("F[As-](F)(F)(F)(F)F", "hexafluoroarsenate", id="asf6"),
    pytest.param("[Ca+2].F[B-](F)(F)F.F[B-](F)(F)F", "calcium ditetrafluoroborate", id="ca-bf4-2"),
    pytest.param("[O-]S(=O)(=O)[S-]", "thiosulfate", id="thiosulfate-s-anion"),
    pytest.param("[Na+].[Na+].[O-]S(=O)(=O)[S-]", "disodium thiosulfate", id="na2-thiosulfate-s-anion"),
)


@pytest.mark.parametrize(("smiles", "expected"), COUNTERION_CASES + NON_OPSIN_COUNTERIONS)
def test_inorganic_counterions_and_atom_order_invariance(smiles: str, expected: str) -> None:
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
@pytest.mark.parametrize(("smiles", "expected"), COUNTERION_CASES)
def test_inorganic_counterions_roundtrip_through_opsin(smiles: str, expected: str) -> None:
    check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()
    assert check.canonical_original == check.canonical_roundtrip


def test_connectivity_counterexample_is_not_named_thiosulfate() -> None:
    # Same atom/charge/bond multiset as thiosulfate (O=S(=S)([O-])[O-]), but
    # the oxo and oxido ligands are distributed across two sulfur centres.
    mol = Chem.MolFromSmiles("O=S=S([O-])[O-]")
    assert mol is not None
    result = name_mol(mol)
    assert result.name != "thiosulfate"
    assert not result.ok


@pytest.mark.parametrize(
    "smiles",
    [
        "[15NH2]O",
        "[18OH]O",
        "[18O-]S(=O)(=O)[O-]",
        "[13C](=O)=O",
    ],
)
def test_isotopic_small_inorganic_parents_fail_explicitly(smiles: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = name_mol(mol)
    assert not result.ok
    assert result.name == ""
    assert "Isotopic labels are not supported" in (result.error or "")
