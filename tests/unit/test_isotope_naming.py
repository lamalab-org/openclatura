"""Tests for IUPAC P-82 (Boughton system) isotopic nomenclature."""

import warnings

import pytest
from rdkit import Chem

from openclatura import name_mol, opsin_available
from openclatura.opsin_verify import verify_with_opsin

ISOTOPE_CASES = (
    pytest.param("[2H]C", "(2H1)methane", id="deuteromethane"),
    pytest.param("[3H]C", "(3H1)methane", id="tritiomethane"),
    pytest.param("C([2H])([2H])([2H])C(=O)O", "(2,2,2-2H3)acetic acid", id="acetic-acid-d3"),
    pytest.param("[2H]c1ccccc1", "(2H1)benzene", id="monodeuterobenzene"),
    pytest.param("c1([2H])c([2H])c([2H])c([2H])c([2H])c1[2H]", "(1,2,3,4,5,6-2H6)benzene", id="benzene-d6"),
    pytest.param("[13CH4]", "(13C)methane", id="methane-13c"),
    pytest.param("[13CH3]C(=O)O", "(2-13C)acetic acid", id="acetic-acid-2-13c"),
    pytest.param("C[13C](=O)O", "(1-13C)acetic acid", id="acetic-acid-1-13c"),
    pytest.param("ClC[13C](=O)O", "2-chloro(1-13C)acetic acid", id="chloroacetic-acid-1-13c"),
    pytest.param("C[15NH2]", "(15N)methanamine", id="methanamine-15n"),
    pytest.param("CN([2H])[2H]", "(N,N-2H2)methanamine", id="methanamine-nd2"),
    pytest.param("CC[18OH]", "(18O)ethanol", id="ethanol-18o"),
    pytest.param("[18F]CC", "1-((18F)fluoro)ethane", id="fluoroethane-18f"),
    pytest.param("CC([18F])CO", "2-((18F)fluoro)propan-1-ol", id="fluoropropanol-18f"),
    pytest.param("[18F]c1ccccc1", "(18F)fluorobenzene", id="fluorobenzene-18f"),
    pytest.param("[123I]c1ccccc1", "(123I)iodobenzene", id="iodobenzene-123i"),
    pytest.param("O=[15N+]([O-])c1ccccc1", "(15N)nitrobenzene", id="nitrobenzene-15n"),
    pytest.param("C([2H])([2H])([2H])c1ccccc1", "(2H3)methylbenzene", id="toluene-d3"),
    pytest.param("CC(=O)C([2H])([2H])[2H]", "(1,1,1-2H3)propan-2-one", id="acetone-d3"),
    pytest.param("C([2H])([2H])([2H])S(=O)(=O)C([2H])([2H])[2H]", "((2H3)methylsulfonyl)(2H3)methane", id="dmso2-d6"),
    pytest.param("[2H]OCC(=O)O", "2-((2H1)hydroxy)acetic acid", id="glycolic-acid-od"),
    pytest.param("[13CH3][13CH2]C", "(1,2-13C2)propane", id="propane-13c2"),
    pytest.param("[13CH2]1[13CH2][13CH2]1", "(1,2,3-13C3)cyclopropane", id="cyclopropane-13c3"),
    pytest.param("C([2H])([2H])([2H])[13C](=O)O", "(2,2,2-2H3,1-13C)acetic acid", id="acetic-acid-d3-13c"),
    pytest.param("[13CH3]C[18OH]", "(2-13C,18O)ethanol", id="ethanol-13c-18o"),
    pytest.param("[15N]#Cc1ccccc1", "(15N)benzonitrile", id="benzonitrile-15n"),
    pytest.param("[13CH]1=CCCCC1", "(1-13C)cyclohexene", id="cyclohexene-1-13c"),
    pytest.param("C1=C[13CH2]CCC1", "(3-13C)cyclohexene", id="cyclohexene-3-13c"),
    pytest.param("C1=CC[13CH2]CC1", "(4-13C)cyclohexene", id="cyclohexene-4-13c"),
    pytest.param("[13CH3]C[14CH3]", "(1-13C,3-14C)propane", id="propane-13c-14c"),
    pytest.param("C[18O]C", "(18O)methoxymethane", id="dimethylether-18o"),
    pytest.param("[34S](C)C", "dimethyl(34S)sulfane", id="dimethylsulfane-34s"),
    pytest.param("C[32P](C)C", "trimethyl(32P)phosphane", id="trimethylphosphane-32p"),
    pytest.param("C[29Si](C)(C)C", "tetramethyl(29Si)silane", id="tetramethylsilane-29si"),
    pytest.param("[37Cl]c1ccccc1", "(37Cl)chlorobenzene", id="chlorobenzene-37cl"),
    pytest.param("[79Br]CCBr", "1-((79Br)bromo)-2-bromoethane", id="dibromoethane-79br"),
    pytest.param("[125I]c1ccc(C)cc1", "1-((125I)iodo)-4-methylbenzene", id="iodotoluene-125i"),
    pytest.param("C([2H])([2H])([2H])Oc1ccccc1", "(((2H3)methyl)oxy)benzene", id="anisole-d3"),
    pytest.param("C([2H])([2H])([2H])C(=O)Nc1ccccc1", "N-phenyl(2,2,2-2H3)acetamide", id="acetanilide-d3"),
    pytest.param("c1cc[15n]cc1", "(1-15N)pyridine", id="pyridine-15n"),
    pytest.param("[2H]c1ccc2ccccc2c1", "(2-2H1)naphthalene", id="naphthalene-d1"),
    pytest.param("[2H]c1ccncc1", "(4-2H1)pyridine", id="pyridine-d1"),
    pytest.param("C[C@H]([2H])O", "(1S)-(1-2H1)ethanol", id="ethanol-chiral-d1"),
    pytest.param("C[15N+](C)(C)C", "N,N,N-trimethyl(15N)methanaminium", id="tetramethylammonium-15n"),
    pytest.param(
        "[2H]C([2H])([2H])[15N+](C)(C)C", "N,N,N-trimethyl(2H3,15N)methanaminium", id="tetramethylammonium-d3-15n"
    ),
    pytest.param("C1C[13CH2]CC1", "(13C)cyclopentane", id="cyclopentane-13c"),
)


@pytest.mark.parametrize(("smiles", "expected"), ISOTOPE_CASES)
def test_isotope_naming_and_atom_order_invariance(smiles: str, expected: str) -> None:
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
@pytest.mark.parametrize(("smiles", "expected"), ISOTOPE_CASES)
def test_isotope_names_roundtrip_through_opsin(smiles: str, expected: str) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check = verify_with_opsin(expected, smiles, standardize_smiles=False)
    opsin_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not opsin_warnings, [str(w.message) for w in opsin_warnings]
    assert check.status == "matched", check.to_dict()
    assert check.canonical_original == check.canonical_roundtrip


@pytest.mark.parametrize(
    "smiles",
    [
        "CC(=O)[18OH]",
        "CC(=[18O])O",
        "[15N]#[13C]c1ccccc1",
    ],
)
def test_ambiguous_principal_group_isotopes_fail_explicitly(smiles: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    result = name_mol(mol)
    assert not result.ok, (smiles, result.name)
    assert result.name == ""
    assert result.error is not None
    assert result.error.startswith("UnsupportedIsotopeError:")
