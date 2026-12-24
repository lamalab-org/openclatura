"""P-24.7 published PIN examples and invariance under graph serialization.

Source: https://iupac.qmul.ac.uk/BlueBook/P2.html#P-24.7
The last example normalizes the orientation of its second junction pair to
lower-prime-first, as in the book's P-24.7.3 example. Both identify the same
atoms. OPSIN cannot read bis/tris groups here; the separate expanded names
below provide an independent structural oracle instead.
"""

import pytest
from rdkit import Chem
from test_spiro_composed_parent_families import _permuted

from openclatura import name_mol, opsin_available, verify_with_opsin

CASES = [
    [
        "C12C3(CC(CC1)C2)SC2(C1CCC(C2)C1)SC1(C2CCC(C1)C2)S3",
        "trispiro[[1,3,5]trithiane-2,2':4,2'':6,2'''-tris(bicyclo[2.2.1]heptane)]",
    ],
    [
        "O1C2(OCC1)CC1(OCCO1)C1(CC2)OC2=C(O1)C=CC=C2",
        "trispiro[[1,3]benzodioxole-2,1'-cyclohexane-2',2'':4',2'''-bis([1,3]dioxolane)]",
    ],
    [
        "C12(C=CC3=CC=CC=C13)CC1(SCCC3(CCCC3)S2)CCCCC1",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]",
    ],
    [
        "C12(CCCC1)CC1(CCCC1)CC1(CC2)COC2=C(O1)C=CC=C2",
        "3H-trispiro[[1,4]benzodioxine-2,1'-cycloheptane-3',1'':5',1'''-bis(cyclopentane)]",
    ],
    [
        "C12(C=CC3=CC=CC=C13)CC1(N=CC=N1)CC1(C2)CCCC1",
        "trispiro[cyclopentane-1,1'-cyclohexane-3',2''-imidazole-5',1'''-indene]",
    ],
    [
        "C=1C2(C=C3C=CC=CC13)CC1(SCCC3(CCCCC3)S2)CCCCC1",
        "trispiro[bis(cyclohexane)-1,2':6',1''-[1,5]dithiocane-4',2'''-indene]",
    ],
    [
        "C12C3C4(C5C2C5C31)CC3(OC31C3C5C3C3C5C13)C41C4C3C4C4C3C14",
        "trispiro{1-oxaspiro[2.3]hexane-2,3':4,3'':5,3'''-tris(tetracyclo[3.2.0.0^{2,7}.0^{4,6}]heptane)}",
    ],
    [
        "C1CCCCC12OC1(CCCCC1)C1(C2)OC2=C(S1)C1(OC23CCCCC3)CCCCC1",
        "trispiro{bis(cyclohexane)-1,4':6',1''-furo[3,4-d][1,3]oxathiole-2',14'''-[7]oxadispiro[5.1.5^{8}.2^{6}]pentadecane}",
    ],
]


@pytest.mark.parametrize("smiles,expected", CASES)
def test_published_branched_preferred_names(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    for permutation in (graph, _permuted(graph, "reverse"), _permuted(graph, 17)):
        result = name_mol(permutation, include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


EXPANDED = [
    [
        "C12C3(CC(CC1)C2)SC2(C1CCC(C2)C1)SC1(C2CCC(C1)C2)S3",
        "trispiro[[1,3,5]trithiane-2,2'-bicyclo[2.2.1]heptane-4,2''-bicyclo[2.2.1]heptane-6,2'''-bicyclo[2.2.1]heptane]",
    ],
    [
        "O1C2(OCC1)CC1(OCCO1)C1(CC2)OC2=C(O1)C=CC=C2",
        "trispiro[[1,3]benzodioxole-2,1'-cyclohexane-2',2''-[1,3]dioxolane-4',2'''-[1,3]dioxolane]",
    ],
    [
        "C12(CCCC1)CC1(CCCC1)CC1(CC2)COC2=C(O1)C=CC=C2",
        "3H-trispiro[[1,4]benzodioxine-2,1'-cycloheptane-3',1''-cyclopentane-5',1'''-cyclopentane]",
    ],
    [
        "C=1C2(C=C3C=CC=CC13)CC1(SCCC3(CCCCC3)S2)CCCCC1",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclohexane-4',2'''-indene]",
    ],
    [
        "C12C3C4(C5C2C5C31)CC3(OC31C3C5C3C3C5C13)C41C4C3C4C4C3C14",
        "trispiro[1-oxaspiro[2.3]hexane-2,3'-tetracyclo[3.2.0.0^{2,7}.0^{4,6}]heptane-4,3''-tetracyclo[3.2.0.0^{2,7}.0^{4,6}]heptane-5,3'''-tetracyclo[3.2.0.0^{2,7}.0^{4,6}]heptane]",
    ],
    [
        "C1CCCCC12OC1(CCCCC1)C1(C2)OC2=C(S1)C1(OC23CCCCC3)CCCCC1",
        "trispiro[cyclohexane-1,4'-furo[3,4-d][1,3]oxathiole-6',1''-cyclohexane-2',14'''-7-oxadispiro[5.1.5^{8}.2^{6}]pentadecane]",
    ],
]


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,expanded", EXPANDED)
def test_reference_connectivity_with_independent_expanded_names(smiles, expanded):
    check = verify_with_opsin(expanded, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()


RECURSIVE = [
    (
        "C1CCC2(C1)CC1CCC2CC12CC1C3(CC4CCC3CC43CCCC3)CC2CC12CC1CCC2CC12CCCC2",
        "dispiro{cyclopentane-1,2'-bicyclo[2.2.2]octane-5',7''''-tetraspiro[cyclopentane-1'',2'''-bicyclo[2.2.2]octane-5''',2''''-bicyclo[2.2.2]octane-5'''',2'''''-bicyclo[2.2.2]octane-5''''',1''''''-cyclopentane]}",
    ),
    (
        "C1CCC2(C1)CC1C3(CCCC3)CC2CC12CC1CC3(CCCC3)C2CC12CCCC2",
        "dispiro{cyclopentane-1,5'-trispiro[bicyclo[2.2.2]octane-2',2''-bicyclo[2.2.2]octane-5'',1''':7'',1''''-bis(cyclopentane)]-7',1'''''-cyclopentane}",
    ),
    (
        "C1CCC2(C1)CC1CCC2CC12CC1CCC2CC12CC1CC3(CCCC3)C2CC12CCCC2",
        "spiro{cyclopentane-1,7''''-tetraspiro[cyclopentane-1',2''-bicyclo[2.2.2]octane-5'',2'''-bicyclo[2.2.2]octane-5''',2''''-bicyclo[2.2.2]octane-5'''',1'''''-cyclopentane]}",
    ),
    (
        "c1ccc2c(c1)-c1ccccc1C21CC2(C1)C1CCC(C23CC2(C3)c3ccccc3-c3ccccc32)C2(CC3(C2)c2ccccc2-c2ccccc23)C12CC1(C2)c2ccccc2-c2ccccc21",
        "tetraspiro{tetraspiro[bicyclo[2.2.2]octane-2,1':3,1'':5,1''':6,1''''-tetrakis(cyclobutane)]-3',9''''':3'',9'''''':3''',9''''''':3'''',9''''''''-tetrakis(fluorene)}",
    ),
]


@pytest.mark.parametrize("smiles,expected", RECURSIVE)
def test_recursive_units_continue_prime_scopes(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    for permutation in (graph, _permuted(graph, "reverse"), _permuted(graph, 17), _permuted(graph, 41)):
        result = name_mol(permutation, include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


DERIVATIVES = [
    (
        "FC1CSC2(CCCCC2)CC2(C=Cc3ccccc32)SC12CCCC2",
        "7'-fluorotrispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]",
    ),
    (
        "OC1CSC2(CCCCC2)CC2(C=Cc3ccccc32)SC12CCCC2",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]-7'-ol",
    ),
    (
        "O=C1CSC2(CCCCC2)CC2(C=Cc3ccccc32)SC12CCCC2",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]-7'-one",
    ),
    (
        "FC1CCC2(CCSC3(CCCCC3)CC3(C=Cc4ccccc43)S2)C1",
        "3''-fluorotrispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]",
    ),
    (
        "OC1CCC2(CCSC3(CCCCC3)CC3(C=Cc4ccccc43)S2)C1",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]-3''-ol",
    ),
    (
        "O=C1CCC2(CCSC3(CCCCC3)CC3(C=Cc4ccccc43)S2)C1",
        "trispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]-3''-one",
    ),
]


@pytest.mark.parametrize("smiles,expected", DERIVATIVES)
def test_detachable_groups_and_suffixes_follow_component_renumbering(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    for permutation in (graph, _permuted(graph, "reverse"), _permuted(graph, 17)):
        result = name_mol(permutation, include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
@pytest.mark.parametrize("smiles,expected", DERIVATIVES + [CASES[2], CASES[4]])
def test_ungrouped_outputs_roundtrip_without_standardization(smiles, expected):
    result = name_mol(Chem.MolFromSmiles(smiles))
    assert result.error is None, result.error
    check = verify_with_opsin(result.name, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()


@pytest.mark.parametrize(
    "smiles,expected",
    [
        (
            "FC1C2CCC(C2)C12SC1(CC3CCC1C3)SC1(CC3CCC1C3)S2",
            "3'-fluorotrispiro[[1,3,5]trithiane-2,2':4,2'':6,2'''-tris(bicyclo[2.2.1]heptane)]",
        ),
        (
            "OC1C2CCC(C2)C12SC1(CC3CCC1C3)SC1(CC3CCC1C3)S2",
            "trispiro[[1,3,5]trithiane-2,2':4,2'':6,2'''-tris(bicyclo[2.2.1]heptane)]-3'-ol",
        ),
        (
            "F[C@H]1CSC2(CCCCC2)CC2(C=Cc3ccccc32)SC12CCCC2",
            "(7'S)-7'-fluorotrispiro[cyclohexane-1,2'-[1,5]dithiocane-6',1''-cyclopentane-4',1'''-indene]",
        ),
    ],
)
def test_equivalent_arms_and_stereo_follow_complete_derivative(smiles, expected):
    graph = Chem.MolFromSmiles(smiles)
    for permutation in (graph, _permuted(graph, "reverse"), _permuted(graph, 17)):
        result = name_mol(permutation, include_trace=True)
        assert result.error is None, result.error
        assert result.name == expected


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
def test_recursive_reference_connectivity_with_independent_expanded_name():
    expanded = "octaspiro[bicyclo[2.2.2]octane-2,1'-cyclobutane-3',9''-fluorene-3,1'''-cyclobutane-3''',9''''-fluorene-5,1'''''-cyclobutane-3''''',9''''''-fluorene-6,1'''''''-cyclobutane-3''''''',9''''''''-fluorene]"
    check = verify_with_opsin(expanded, RECURSIVE[-1][0], standardize_smiles=False)
    assert check.status == "matched", check.to_dict()


@pytest.mark.opsin
@pytest.mark.skipif(not opsin_available(), reason="OPSIN and Java are required")
def test_stereochemistry_survives_component_renumbering():
    smiles = "F[C@H]1CSC2(CCCCC2)CC2(C=Cc3ccccc32)SC12CCCC2"
    result = name_mol(Chem.MolFromSmiles(smiles), include_trace=True)
    assert result.error is None, result.error
    check = verify_with_opsin(result.name, smiles, standardize_smiles=False)
    assert check.status == "matched", check.to_dict()


@pytest.mark.parametrize("seed", range(12))
def test_recursive_citation_preserves_every_component_and_junction(seed):
    import random
    from collections import Counter

    from openclatura.spiro_tree_citation import citation_order, connecting_edge, tree_citation_candidates

    rng = random.Random(seed)
    count = 6 + seed % 4
    names = ["bicyclo[2.2.2]octane", "indene", "cyclopentane"] * 3
    edges = [(rng.randrange(i), i, str(2 * i), "1") for i in range(1, count)]
    expected = Counter(frozenset((a, b)) for a, b, _, _ in edges)
    plans = tree_citation_candidates(names[:count], edges)
    assert plans
    for plan in plans:
        assert sorted(citation_order(plan)) == list(range(count))
        actual = []

        def visit(unit, actual=actual):
            if unit.node is not None:
                return
            if unit.center is None:
                pairs = [(left[0], right[0]) for left, right in zip(unit.groups, unit.groups[1:])]
            else:
                central = unit.groups[unit.center][0]
                pairs = [(central, child) for i, group in enumerate(unit.groups) if i != unit.center for child in group]
            for left, right in pairs:
                a, b, _, _ = connecting_edge(left, right, edges)
                actual.append(frozenset((a, b)))
            for group in unit.groups:
                for child in group:
                    visit(child)

        visit(plan)
        assert Counter(actual) == expected
