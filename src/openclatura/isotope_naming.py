"""IUPAC P-82 (Boughton system) isotopic descriptor collection, formatting, and preservation guards.

Supported isotopic locations:
- Parent skeleton heavy-atom isotopes (e.g. ``[13C]``, ``[15N]``) and explicit
  ``[2H]`` / ``[3H]`` hydrogens on parent atoms.
- Unique principal-group heteroatom isotopes (e.g. ``[15N]`` in ``methanamine``,
  ``[18O]`` in ``ethanol``) and ``[2H]`` / ``[3H]`` on principal-group heteroatoms
  (e.g. ``(N,N-2H2)methanamine``).
- Functional-prefix and heteroatom-subgraph substituents (e.g. ``(18F)fluoro``,
  ``(15N)nitro``, ``(2H1)hydroxy``, ``((18O)methoxy)methane``) and mononuclear
  central-hydride shortcuts (e.g. ``dimethyl(34S)sulfane``).

Limitations:
- Multiple non-equivalent heteroatoms of the same element inside a single
  principal group (e.g. ``=18O`` vs ``-18OH`` in carboxylic acids) and other
  unrepresented shortcut routes raise ``UnsupportedIsotopeError`` rather than
  silently dropping or emitting an ambiguous label.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .canonical_ranks import canonical_ranks
from .molecule import Molecule
from .rules import elements

if TYPE_CHECKING:
    from .assembly_parts import AssemblyParts


class UnsupportedIsotopeError(ValueError):
    """Raised when an isotopic label cannot be unambiguously represented in the generated name."""


@dataclass(frozen=True)
class IsotopeEntry:
    """One isotopically modified atom on a parent or principal-group site."""

    locant: str
    mass_number: int
    symbol: str
    atom_id: int
    is_principal_group_heteroatom: bool = False


def _locant_sort_key(locant: str) -> tuple[int, int, str]:
    digits = ""
    rest = locant
    for i, ch in enumerate(locant):
        if ch.isdigit():
            digits += ch
        else:
            rest = locant[i:]
            break
    else:
        rest = ""
    if digits:
        return (0, int(digits), rest)
    return (1, 0, locant)


def _unlabeled_molecule(mol: Molecule) -> Molecule:
    """Return a copy of ``mol`` with all atom isotopes cleared for structural symmetry checks."""

    copy = Molecule()
    for atom in mol.atoms.values():
        copy.add_atom(
            atom.symbol,
            idx=atom.idx,
            charge=atom.charge,
            isotope=None,
            stereo=atom.stereo,
            raw_stereo=atom.raw_stereo,
            cip=atom.cip,
            is_aromatic=atom.is_aromatic,
            explicit_h_count=atom.explicit_h_count,
            total_h_count=atom.total_h_count,
            radical_electrons=atom.radical_electrons,
        )
    for bond in mol.bonds.values():
        copy.add_bond(
            bond.u,
            bond.v,
            order=bond.order,
            idx=bond.idx,
            stereo=bond.stereo,
            in_small_ring=bond.in_small_ring,
            cip=bond.cip,
        )
    return copy


def _parent_sites_are_symmetric(mol: Molecule, parts: AssemblyParts, numbered_path: list[int]) -> bool:
    """Return True only if all parent sites are graph-equivalent under the unlabeled bond graph."""

    if len(numbered_path) <= 1:
        return True
    if (
        not parts.omit_redundant_locants
        or not parts.is_ring
        or parts.is_bicycle
        or parts.is_spiro
        or parts.is_polycycle
        or parts.substituents
        or parts.principal_group is not None
        or parts.a_prefixes
        or parts.parent_charges
    ):
        return False
    unlabeled = _unlabeled_molecule(mol)
    ranks = canonical_ranks(unlabeled, set(numbered_path))
    return len(set(ranks.values())) == 1


def collect_component_isotopes(
    mol: Molecule,
    parts: AssemblyParts,
    numbered_path: list[int],
    get_loc,
) -> list[IsotopeEntry]:
    """Collect heavy-atom and explicit hydrogen ([2H]/[3H]) isotopes on parent and principal-group atoms."""

    entries: list[IsotopeEntry] = []
    seen_atoms: set[int] = set()
    symbol_counts: dict[str, int] = defaultdict(int)

    for atom_idx in numbered_path:
        atom = mol.atoms[atom_idx]
        symbol_counts[atom.symbol] += 1
        locant = str(get_loc(atom_idx))
        if atom.isotope is not None:
            entries.append(
                IsotopeEntry(
                    locant=locant,
                    mass_number=atom.isotope,
                    symbol=atom.symbol,
                    atom_id=atom_idx,
                )
            )
            seen_atoms.add(atom_idx)
        for nb in mol.get_neighbors(atom_idx):
            nb_atom = mol.atoms[nb]
            if nb_atom.symbol == "H" and nb_atom.isotope is not None and nb not in seen_atoms:
                entries.append(
                    IsotopeEntry(
                        locant=locant,
                        mass_number=nb_atom.isotope,
                        symbol="H",
                        atom_id=nb,
                    )
                )
                seen_atoms.add(nb)

    pg_symbol_counts: dict[str, int] = defaultdict(int)
    if parts.principal_group is not None:
        pg_atoms = sorted(parts.principal_group.atom_ids - set(numbered_path))
        for g_idx in pg_atoms:
            g_atom = mol.atoms[g_idx]
            symbol_counts[g_atom.symbol] += 1
            pg_symbol_counts[g_atom.symbol] += 1
        for g_idx in pg_atoms:
            g_atom = mol.atoms[g_idx]
            if g_atom.isotope is not None and g_idx not in seen_atoms:
                if symbol_counts[g_atom.symbol] > 1:
                    raise UnsupportedIsotopeError(
                        f"Isotope {g_atom.isotope}{g_atom.symbol} on principal-group atom {g_idx} "
                        f"is ambiguous among {symbol_counts[g_atom.symbol]} {g_atom.symbol} atoms."
                    )
                entries.append(
                    IsotopeEntry(
                        locant=g_atom.symbol,
                        mass_number=g_atom.isotope,
                        symbol=g_atom.symbol,
                        atom_id=g_idx,
                        is_principal_group_heteroatom=True,
                    )
                )
                seen_atoms.add(g_idx)
            for nb in mol.get_neighbors(g_idx):
                nb_atom = mol.atoms[nb]
                if nb_atom.symbol == "H" and nb_atom.isotope is not None and nb not in seen_atoms:
                    if pg_symbol_counts[g_atom.symbol] > 1:
                        raise UnsupportedIsotopeError(
                            f"Hydrogen isotope {nb_atom.isotope}H on principal-group atom {g_idx} "
                            f"is ambiguous among {pg_symbol_counts[g_atom.symbol]} {g_atom.symbol} atoms."
                        )
                    entries.append(
                        IsotopeEntry(
                            locant=g_atom.symbol,
                            mass_number=nb_atom.isotope,
                            symbol="H",
                            atom_id=nb,
                            is_principal_group_heteroatom=True,
                        )
                    )
                    seen_atoms.add(nb)

    parts.isotope_parent_symmetric = _parent_sites_are_symmetric(mol, parts, numbered_path)
    parts.isotope_unique_pg_symbols = {
        sym for sym, count in symbol_counts.items() if count == 1 and pg_symbol_counts.get(sym, 0) == 1
    }
    return entries


def _can_omit_locants(group: list[IsotopeEntry], parts: AssemblyParts, total_groups: int) -> bool:
    if not group:
        return False
    all_pg_heteroatom = all(entry.is_principal_group_heteroatom for entry in group)
    if all_pg_heteroatom:
        return group[0].symbol != "H" and group[0].symbol in parts.isotope_unique_pg_symbols

    if len(parts.parent_atom_ids) == 1:
        return True

    return parts.isotope_parent_symmetric and total_groups == 1 and len(group) == 1


def format_isotope_descriptor(entries: list[IsotopeEntry], parts: AssemblyParts) -> str:
    """Format IUPAC P-82 Boughton isotopic descriptor like ``(2,2,2-2H3)`` or ``(2-13C)``."""

    if not entries:
        return ""

    grouped: dict[tuple[int, str], list[IsotopeEntry]] = defaultdict(list)
    for entry in entries:
        grouped[(entry.mass_number, entry.symbol)].append(entry)

    def _group_sort_key(key: tuple[int, str]) -> tuple[int, int]:
        mass_number, symbol = key
        elem = elements.get(symbol)
        atomic_no = elem.atomic_number if elem is not None else 999
        return (atomic_no, mass_number)

    tokens: list[str] = []
    total_groups = len(grouped)
    for mass_number, symbol in sorted(grouped, key=_group_sort_key):
        group = sorted(grouped[(mass_number, symbol)], key=lambda e: _locant_sort_key(e.locant))
        count = len(group)
        # Always include count '1' for hydrogen isotopes (e.g. 2H1, 3H1) so OPSIN
        # does not misread '(2H)' as an indicated-hydrogen descriptor.
        count_str = str(count) if (symbol == "H" or count > 1) else ""
        nuclide = f"{mass_number}{symbol}{count_str}"
        if _can_omit_locants(group, parts, total_groups):
            tokens.append(nuclide)
        else:
            locants_str = ",".join(entry.locant for entry in group)
            tokens.append(f"{locants_str}-{nuclide}")

    return f"({','.join(tokens)})"


def format_functional_prefix_isotopes(mol: Molecule, atom_ids: set[int]) -> str:
    """Format an unlocanted isotopic descriptor for a functional prefix subgraph (e.g. ``(18F)`` or ``(2H1)``)."""

    entries: list[IsotopeEntry] = []
    seen: set[int] = set()
    for atom_idx in sorted(atom_ids):
        atom = mol.atoms[atom_idx]
        if atom.isotope is not None and atom_idx not in seen:
            entries.append(IsotopeEntry(locant="", mass_number=atom.isotope, symbol=atom.symbol, atom_id=atom_idx))
            seen.add(atom_idx)
        for nb in mol.get_neighbors(atom_idx):
            nb_atom = mol.atoms[nb]
            if nb_atom.symbol == "H" and nb_atom.isotope is not None and nb not in seen:
                entries.append(IsotopeEntry(locant="", mass_number=nb_atom.isotope, symbol="H", atom_id=nb))
                seen.add(nb)
    if not entries:
        return ""

    grouped: dict[tuple[int, str], int] = defaultdict(int)
    for entry in entries:
        grouped[(entry.mass_number, entry.symbol)] += 1

    def _group_sort_key(key: tuple[int, str]) -> tuple[int, int]:
        mass_number, symbol = key
        elem = elements.get(symbol)
        atomic_no = elem.atomic_number if elem is not None else 999
        return (atomic_no, mass_number)

    tokens = []
    for mass_number, symbol in sorted(grouped, key=_group_sort_key):
        count = grouped[(mass_number, symbol)]
        count_str = str(count) if (symbol == "H" or count > 1) else ""
        tokens.append(f"{mass_number}{symbol}{count_str}")
    return f"({','.join(tokens)})"


def assert_isotopes_preserved(mol: Molecule, component_atoms: set[int], generated_name: str) -> None:
    """Verify every isotopic atom in ``component_atoms`` has its nuclide token represented in ``generated_name``."""

    for idx in sorted(component_atoms):
        atom = mol.atoms[idx]
        if atom.isotope is None:
            continue
        token = f"{atom.isotope}{atom.symbol}"
        if token not in generated_name:
            raise UnsupportedIsotopeError(
                f"Generated name {generated_name!r} omitted isotopic label {token} on atom {idx}:{atom.symbol}."
            )
