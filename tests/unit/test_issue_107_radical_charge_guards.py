"""Regression tests for Issue #107: unsupported radicals, carbenes, and charges
must fail explicitly rather than silently naming saturated/neutral counterparts."""

from __future__ import annotations

import pytest

from openclatura import name as name_one


@pytest.mark.parametrize(
    "smiles",
    [
        "Cl[C]Cl",
        "[C]1C=C1",
        "[C]=C=C",
        "C#CC1=C[C]1",
        "[CH3]",
        "C[O]",
    ],
)
def test_unsupported_radicals_and_carbenes_report_unsupported_radical_error(smiles: str) -> None:
    result = name_one(smiles)
    assert not result.ok, f"Expected failure for {smiles!r}, got {result.name!r}"
    assert result.name == ""
    assert result.error
    assert result.error.startswith("UnsupportedRadicalError:")


@pytest.mark.parametrize(
    "smiles",
    [
        "[CH3-]",
        "[CH3+]",
        "[BH4-]",
        "[CH+]1CC[NH2+]CC1",
    ],
)
def test_unsupported_charges_do_not_return_neutral_or_partial_names(smiles: str) -> None:
    result = name_one(smiles)
    assert not result.ok, f"Expected failure for {smiles!r}, got {result.name!r}"
    assert result.name == ""
    assert result.error
    assert result.error.startswith("UnnamedAtomError:")


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("[NH4+]", "ammonium"),
        ("[O-]C(=O)C", "acetate"),
        ("C[N+](C)(C)C", "N,N,N-trimethylmethanaminium"),
        ("c1cc[nH+]cc1", "pyridin-1-ium"),
        ("[NH2+]1CCCCC1", "piperidinium"),
        ("C[B-]1(C)CCCCCCCCCC1", "1,1-dimethyl-1-boranuidacycloundecane"),
        ("C[NH2+]C1C[C-](C#N)C1=O", "3-cyano-N-methyl-2-oxocyclobutan-3-ide-1-aminium"),
        ("C[NH2+]C1C[C-](C=O)C1=O", "3-formyl-N-methyl-2-oxocyclobutan-3-ide-1-aminium"),
    ],
)
def test_supported_ionic_species_still_name_cleanly(smiles: str, expected: str) -> None:
    result = name_one(smiles)
    assert result.ok, (smiles, result.error)
    assert result.name == expected
