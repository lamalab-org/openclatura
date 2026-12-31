"""Special component naming shortcuts."""

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from .assembly_parts import NameAtomBinding, NameTokenBinding, rendered_substituent_text
from .assembly_prefixes import substituent_sort_key
from .canonical_ranks import canonical_ranks
from .chains import get_cyclic_atoms
from .chalcogen_roles import (
    DerivativeKind,
    FunctionalFamily,
    FunctionalGroupDescriptor,
    NitrogenChalcogenideCitation,
    chalcogen_for_symbol,
    classify_chalcogen_ligand,
    classify_peroxide_linkage,
)
from .chalcogen_vocabulary import (
    anhydride_class_name,
    chalcogenide_class_name,
    nitrogen_chalcogenide_citation,
    peroxide_class_name,
    uses_existing_chalcogen_citation,
)
from .charge_pair_roles import NitrogenChalcogenideKind, charge_pair_roles
from .formatting import (
    count_names,
    format_center_ligands,
    format_multiplier,
    oxy_prefix_from_branch,
    strip_outer_parentheses,
)
from .molecule import (
    Molecule,
    bond_ids_within,
    charged_atoms,
    component_atoms_until_blocked,
)
from .naming_audit import UnnamedAtomError
from .naming_protocols import RecursiveSubgraphNamer
from .nitrogen_roles import azine_roles
from .nomenclature import RULES, ChalcogenCitationContext, FunctionalGroupCapability, PrincipalCitationMode
from .oxoacid_roles import CentralOxoRole, OxoLigandRole, central_oxo_roles
from .oxoacid_templates import OxoacidTemplateKind, oxoacid_role_template
from .perception import PerceivedGroup, perceive_groups
from .retained_specs import retained_parent_spec
from .rules import multipliers, retained, stems
from .subgraph_tools import subgraph_component

ComponentNamer = Callable[..., str]


@dataclass(frozen=True)
class AnhydrideComponentName:
    """Final anhydride name with graph-bound acid halves and bridge core."""

    name: str
    bindings: tuple[NameAtomBinding, ...]
    descriptor: FunctionalGroupDescriptor


@dataclass(frozen=True)
class ChainAuditPlan:
    """A homonuclear chain parent, as the audit needs to rebuild it."""

    element: str
    length: int
    bond_orders: tuple[int, ...]
    ligands: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class SpecialComponentName:
    """A complete special component name with graph-bound renderer metadata."""

    name: str
    role: str
    bindings: tuple[NameAtomBinding, ...]
    # Optional plan letting the reconstruction audit rebuild this shortcut: the
    # backbone as a chain of ``element``, each ligand grafted at its locant.
    # Without it a shortcut name is unauditable and can only abstain.
    audit_chain: ChainAuditPlan | None = None
    descriptor: FunctionalGroupDescriptor | None = None


def _component_name_result(
    mol: Molecule,
    component_atoms: set[int],
    name: str,
    role: str,
    *,
    bindings: tuple[NameAtomBinding, ...] = (),
    descriptor: FunctionalGroupDescriptor | None = None,
) -> SpecialComponentName:
    """Build a typed special-name result, using full-component binding as the fallback."""

    if not bindings:
        bindings = (
            NameAtomBinding(
                stage="shortcut",
                role=role,
                term=name,
                atom_ids=set(component_atoms),
                bond_ids=bond_ids_within(mol, component_atoms),
                charge_atom_ids=charged_atoms(mol, component_atoms),
            ),
        )
    return SpecialComponentName(name=name, role=role, bindings=bindings, descriptor=descriptor)


def _center_stereo_bindings(mol: Molecule, center: int) -> tuple[NameAtomBinding, ...]:
    descriptor = mol.atoms[center].stereo
    if descriptor not in {"R", "S"}:
        return ()
    return (
        NameAtomBinding(
            stage="shortcut",
            role="absolute_stereo",
            term=descriptor,
            atom_ids={center},
            emitted_tokens=(
                NameTokenBinding(
                    text=descriptor,
                    token_kind="stereo",
                    source="renderer_stereo",
                    grammar_role="absolute_stereo",
                    binding_key="shortcut:absolute_stereo",
                    atom_ids={center},
                ),
            ),
        ),
    )


_VARIABLE_VALENCE_METAL_CATIONS = frozenset(
    {"Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Pd", "Pt", "Au", "Hg", "Sn", "Pb", "Bi"}
)


def single_atom_component_name(mol: Molecule, component_atoms: set[int]) -> str:
    """Return the name for a one-atom ionic component, when supported."""

    if len(component_atoms) != 1:
        return ""
    atom = mol.atoms[list(component_atoms)[0]]
    if atom.symbol in RULES.ions.single_atom_cations and atom.charge > 0:
        if atom.symbol in _VARIABLE_VALENCE_METAL_CATIONS:
            return f"{atom.element.name}({atom.charge}+)"
        return atom.element.name
    if atom.symbol in RULES.ions.single_atom_anions and atom.charge < 0:
        return RULES.ions.single_atom_anions[atom.symbol]
    ion_name = SINGLE_ATOM_HYDRIDE_IONS.get((atom.symbol, atom.charge, atom.total_h_count))
    if ion_name:
        return ion_name
    if (
        atom.charge == 0
        and atom.symbol in RETAINED_MONONUCLEAR_HYDRIDE_NAMES
        and atom.total_h_count == atom.element.standard_valence
    ):
        # P-21.1.1.1: ammonia, water and the hydrogen halides are the
        # retained names of the unsubstituted hydrides -- only when the atom
        # actually carries its full complement of hydrogens (a bare, H-less
        # "[N]"/"[Cl]" is not a real, complete molecule and must not match).
        return RETAINED_MONONUCLEAR_HYDRIDE_NAMES[atom.symbol]
    if atom.charge == 0 and atom.total_h_count == atom.element.standard_valence:
        # Same reasoning as the retained-name branch above: a bare, H-less
        # atom (e.g. "[Si]") is not a real silane and must not match.
        hydride_name = RULES.components.mononuclear_parent_hydrides.get(atom.symbol)
        if hydride_name:
            return hydride_name
    return ""


RETAINED_MONONUCLEAR_HYDRIDE_NAMES = {
    "N": "ammonia",
    "O": "water",
    "F": "hydrogen fluoride",
    "Cl": "hydrogen chloride",
    "Br": "hydrogen bromide",
    "I": "hydrogen iodide",
}

# P-72/P-73: mononuclear hydride ions, keyed by (element, charge, hydrogen count).
SINGLE_ATOM_HYDRIDE_IONS = {
    ("N", 1, 4): "ammonium",
    ("N", -1, 2): "azanide",
    ("O", -1, 1): "hydroxide",
    ("O", -2, 0): "oxide",
    ("O", 1, 3): "oxonium",
    ("S", -1, 1): "sulfanide",
    ("S", -2, 0): "sulfide",
    ("P", 1, 4): "phosphanium",
    ("H", 1, 0): "hydron",
    ("H", -1, 0): "hydride",
    ("Se", -2, 0): "selenide",
}

# P-21.1.1.1, P-67.1.1.1, P-68.3.1.1.1, P-72.2: small inorganic parents and common
# salt counterions with retained names, matched as whole graphs.
#
# Supported families & representations:
# - Retained small hydrides/acids/oxides/pseudohalides: hydroxylamine, hydrogen peroxide,
#   phosphonic/phosphinic/diphosphoric acid, sulfuric diamide, carbon oxides/sulfides/halides,
#   cyanate/thiocyanate (both -O-/-S- and -N= resonance forms), cyanide, azide, nitrate,
#   nitrite, peroxide.
# - Haloborates & halopnictogenates: tetrafluoroborate, tetrachloroborate,
#   hexafluorophosphate, hexafluoroarsenate, hexafluoroantimonate.
# - Oxohalates (both charge-separated [Cl+3]([O-])4 and hypervalent Cl(=O)3[O-] forms):
#   perchlorate, chlorate, chlorite, hypochlorite, bromate, iodate, periodate.
# - Thiosulfate (both O=S(=S)([O-])[O-] and [O-]S(=O)(=O)[S-] resonance forms) and
#   transition-metal oxoanions: permanganate, chromate (both hypervalent and charge-separated),
#   dichromate.
#
# Verification limits:
# - OPSIN cannot parse hexafluorophosphate, hexafluoroarsenate, or calcium ditetrafluoroborate
#   (verified via unit tests without OPSIN roundtrip).
# - Isotopically labelled small inorganic parents are explicitly rejected rather than
#   silently dropping their nuclide labels.
SmallAtomSpec = tuple[str, int, int]  # (symbol, formal_charge, total_h_count)
SmallBondSpec = tuple[int, int, int]  # (atom_u, atom_v, bond_order)
SmallHistogramKey = tuple[tuple[SmallAtomSpec, ...], tuple[tuple[str, str, int], ...]]
SmallCanonicalGraphKey = tuple[tuple[SmallAtomSpec, ...], tuple[SmallBondSpec, ...]]

RETAINED_SMALL_INORGANIC_PARENTS: dict[SmallHistogramKey, list[tuple[SmallCanonicalGraphKey, str]]] = {}


def _canonical_small_graph_key(
    atoms: tuple[SmallAtomSpec, ...],
    bonds: tuple[SmallBondSpec, ...],
) -> SmallCanonicalGraphKey:
    """Return a canonical (node-labels, reindexed-edges) key for a small graph (n <= 9)."""

    n = len(atoms)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, order in bonds:
        adj[u].append((v, order))
        adj[v].append((u, order))
    for nbrs in adj:
        nbrs.sort()

    # 1-WL color refinement breaks most symmetries in 2-3 passes.
    colors: list[object] = list(atoms)
    for _ in range(3):
        refined = [(colors[idx], tuple((colors[nb], order) for nb, order in adj[idx])) for idx in range(n)]
        palette = {sig: rank for rank, sig in enumerate(sorted(set(refined)))}
        colors = [palette[sig] for sig in refined]

    # Group vertices by color; collapse true twins (identical color + exact neighbor list)
    # so symmetric ligands like F6 around P do not trigger factorial permutations.
    by_color: dict[int, list[int]] = {}
    for idx, col in enumerate(colors):
        by_color.setdefault(int(col), []).append(idx)

    group_choices: list[list[tuple[int, ...]]] = []
    for col in sorted(by_color):
        verts = by_color[col]
        if len(verts) == 1:
            group_choices.append([(verts[0],)])
            continue
        twin_buckets: dict[tuple[tuple[int, int], ...], list[int]] = {}
        for v in verts:
            twin_buckets.setdefault(tuple(adj[v]), []).append(v)
        if len(twin_buckets) == 1:
            # All vertices in this color class are true twins -> single canonical order.
            group_choices.append([tuple(verts)])
        else:
            bucket_lists = list(twin_buckets.values())
            perms: list[tuple[int, ...]] = []
            for bucket_order in itertools.permutations(range(len(bucket_lists))):
                merged: list[int] = []
                for b_idx in bucket_order:
                    merged.extend(bucket_lists[b_idx])
                perms.append(tuple(merged))
            group_choices.append(perms)

    best: SmallCanonicalGraphKey | None = None
    for choice in itertools.product(*group_choices):
        order = [v for chunk in choice for v in chunk]
        inv = {old: new for new, old in enumerate(order)}
        cand_atoms = tuple(atoms[idx] for idx in order)
        cand_edges = tuple(sorted((min(inv[u], inv[v]), max(inv[u], inv[v]), w) for u, v, w in bonds))
        cand = (cand_atoms, cand_edges)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def _small_inorganic_histogram(
    atoms: tuple[SmallAtomSpec, ...],
    bonds: tuple[SmallBondSpec, ...],
) -> SmallHistogramKey:
    return (
        tuple(sorted(atoms)),
        tuple(sorted((min(atoms[u][0], atoms[v][0]), max(atoms[u][0], atoms[v][0]), order) for u, v, order in bonds)),
    )


def _register_small_parent(
    name: str,
    atoms: list[SmallAtomSpec],
    bonds: list[SmallBondSpec],
) -> None:
    atom_tuple = tuple(atoms)
    bond_tuple = tuple(bonds)
    hist = _small_inorganic_histogram(atom_tuple, bond_tuple)
    canon = _canonical_small_graph_key(atom_tuple, bond_tuple)
    RETAINED_SMALL_INORGANIC_PARENTS.setdefault(hist, []).append((canon, name))


def _star_bonds(center: int, count: int, order: int = 1, start: int = 1) -> list[SmallBondSpec]:
    return [(center, start + idx, order) for idx in range(count)]


for _name, _atoms, _bonds in (
    ("hydroxylamine", [("N", 0, 2), ("O", 0, 1)], [(0, 1, 1)]),
    ("hydrogen peroxide", [("O", 0, 1), ("O", 0, 1)], [(0, 1, 1)]),
    ("phosphonic acid", [("O", 0, 0), ("P", 0, 1), ("O", 0, 1), ("O", 0, 1)], [(0, 1, 2), (1, 2, 1), (1, 3, 1)]),
    ("phosphinic acid", [("O", 0, 0), ("P", 0, 2), ("O", 0, 1)], [(0, 1, 2), (1, 2, 1)]),
    (
        "sulfuric diamide",
        [("N", 0, 2), ("S", 0, 0), ("O", 0, 0), ("O", 0, 0), ("N", 0, 2)],
        [(0, 1, 1), (1, 2, 2), (1, 3, 2), (1, 4, 1)],
    ),
    (
        "diphosphoric acid",
        [
            ("O", 0, 0),
            ("P", 0, 0),
            ("O", 0, 1),
            ("O", 0, 1),
            ("O", 0, 0),
            ("P", 0, 0),
            ("O", 0, 0),
            ("O", 0, 1),
            ("O", 0, 1),
        ],
        [(0, 1, 2), (1, 2, 1), (1, 3, 1), (1, 4, 1), (4, 5, 1), (5, 6, 2), (5, 7, 1), (5, 8, 1)],
    ),
    # P-65.2.1.3 / P-65.2.2: carbonic acid halides and the carbon oxides and sulfides.
    ("carbon dioxide", [("O", 0, 0), ("C", 0, 0), ("O", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("carbon disulfide", [("S", 0, 0), ("C", 0, 0), ("S", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("carbonyl sulfide", [("O", 0, 0), ("C", 0, 0), ("S", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("carbon monoxide", [("C", -1, 0), ("O", 1, 0)], [(0, 1, 3)]),
    (
        "carbonyl dichloride",
        [("O", 0, 0), ("C", 0, 0), ("Cl", 0, 0), ("Cl", 0, 0)],
        [(0, 1, 2), (1, 2, 1), (1, 3, 1)],
    ),
    (
        "carbonyl difluoride",
        [("O", 0, 0), ("C", 0, 0), ("F", 0, 0), ("F", 0, 0)],
        [(0, 1, 2), (1, 2, 1), (1, 3, 1)],
    ),
    (
        "carbonyl dibromide",
        [("O", 0, 0), ("C", 0, 0), ("Br", 0, 0), ("Br", 0, 0)],
        [(0, 1, 2), (1, 2, 1), (1, 3, 1)],
    ),
    ("thiocyanic acid", [("N", 0, 0), ("C", 0, 0), ("S", 0, 1)], [(0, 1, 3), (1, 2, 1)]),
    ("isocyanic acid", [("N", 0, 1), ("C", 0, 0), ("O", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("isothiocyanic acid", [("N", 0, 1), ("C", 0, 0), ("S", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("cyanate", [("N", 0, 0), ("C", 0, 0), ("O", -1, 0)], [(0, 1, 3), (1, 2, 1)]),
    ("cyanate", [("N", -1, 0), ("C", 0, 0), ("O", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("thiocyanate", [("N", 0, 0), ("C", 0, 0), ("S", -1, 0)], [(0, 1, 3), (1, 2, 1)]),
    ("thiocyanate", [("N", -1, 0), ("C", 0, 0), ("S", 0, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("cyanide", [("C", -1, 0), ("N", 0, 0)], [(0, 1, 3)]),
    ("azide", [("N", -1, 0), ("N", 1, 0), ("N", -1, 0)], [(0, 1, 2), (1, 2, 2)]),
    ("nitrate", [("O", -1, 0), ("N", 1, 0), ("O", 0, 0), ("O", -1, 0)], [(0, 1, 1), (1, 2, 2), (1, 3, 1)]),
    ("nitrite", [("O", 0, 0), ("N", 0, 0), ("O", -1, 0)], [(0, 1, 2), (1, 2, 1)]),
    ("peroxide", [("O", -1, 0), ("O", -1, 0)], [(0, 1, 1)]),
    # P-72.2 / inorganic salt counterions (haloborates, halopnictogenates, oxohalates).
    ("tetrafluoroborate", [("B", -1, 0)] + [("F", 0, 0)] * 4, _star_bonds(0, 4)),
    ("tetrachloroborate", [("B", -1, 0)] + [("Cl", 0, 0)] * 4, _star_bonds(0, 4)),
    ("hexafluorophosphate", [("P", -1, 0)] + [("F", 0, 0)] * 6, _star_bonds(0, 6)),
    ("hexafluoroarsenate", [("As", -1, 0)] + [("F", 0, 0)] * 6, _star_bonds(0, 6)),
    ("hexafluoroantimonate", [("Sb", -1, 0)] + [("F", 0, 0)] * 6, _star_bonds(0, 6)),
    ("perchlorate", [("Cl", 3, 0)] + [("O", -1, 0)] * 4, _star_bonds(0, 4)),
    ("perchlorate", [("Cl", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 3, [(0, 1, 1), (0, 2, 2), (0, 3, 2), (0, 4, 2)]),
    ("chlorate", [("Cl", 2, 0)] + [("O", -1, 0)] * 3, _star_bonds(0, 3)),
    ("chlorate", [("Cl", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 2, [(0, 1, 1), (0, 2, 2), (0, 3, 2)]),
    ("chlorite", [("Cl", 1, 0)] + [("O", -1, 0)] * 2, _star_bonds(0, 2)),
    ("chlorite", [("Cl", 0, 0), ("O", -1, 0), ("O", 0, 0)], [(0, 1, 1), (0, 2, 2)]),
    ("hypochlorite", [("Cl", 0, 0), ("O", -1, 0)], [(0, 1, 1)]),
    ("bromate", [("Br", 2, 0)] + [("O", -1, 0)] * 3, _star_bonds(0, 3)),
    ("bromate", [("Br", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 2, [(0, 1, 1), (0, 2, 2), (0, 3, 2)]),
    ("iodate", [("I", 2, 0)] + [("O", -1, 0)] * 3, _star_bonds(0, 3)),
    ("iodate", [("I", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 2, [(0, 1, 1), (0, 2, 2), (0, 3, 2)]),
    ("periodate", [("I", 3, 0)] + [("O", -1, 0)] * 4, _star_bonds(0, 4)),
    ("periodate", [("I", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 3, [(0, 1, 1), (0, 2, 2), (0, 3, 2), (0, 4, 2)]),
    (
        "thiosulfate",
        [("O", 0, 0), ("S", 0, 0), ("S", 0, 0), ("O", -1, 0), ("O", -1, 0)],
        [(0, 1, 2), (1, 2, 2), (1, 3, 1), (1, 4, 1)],
    ),
    (
        "thiosulfate",
        [("O", -1, 0), ("S", 0, 0), ("O", 0, 0), ("O", 0, 0), ("S", -1, 0)],
        [(0, 1, 1), (1, 2, 2), (1, 3, 2), (1, 4, 1)],
    ),
    ("permanganate", [("Mn", 0, 0), ("O", -1, 0)] + [("O", 0, 0)] * 3, [(0, 1, 1), (0, 2, 2), (0, 3, 2), (0, 4, 2)]),
    ("permanganate", [("Mn", 3, 0)] + [("O", -1, 0)] * 4, _star_bonds(0, 4)),
    (
        "chromate",
        [("Cr", 0, 0)] + [("O", -1, 0)] * 2 + [("O", 0, 0)] * 2,
        [(0, 1, 1), (0, 2, 1), (0, 3, 2), (0, 4, 2)],
    ),
    ("chromate", [("Cr", 2, 0)] + [("O", -1, 0)] * 4, _star_bonds(0, 4)),
    (
        "dichromate",
        [
            ("O", -1, 0),
            ("Cr", 0, 0),
            ("O", 0, 0),
            ("O", 0, 0),
            ("O", 0, 0),
            ("Cr", 0, 0),
            ("O", 0, 0),
            ("O", 0, 0),
            ("O", -1, 0),
        ],
        [(0, 1, 1), (1, 2, 2), (1, 3, 2), (1, 4, 1), (4, 5, 1), (5, 6, 2), (5, 7, 2), (5, 8, 1)],
    ),
):
    _register_small_parent(_name, _atoms, _bonds)


def _component_small_graph(
    mol: Molecule,
    component_atoms: set[int],
) -> tuple[tuple[SmallAtomSpec, ...], tuple[SmallBondSpec, ...]]:
    ordered = sorted(component_atoms)
    remap = {idx: pos for pos, idx in enumerate(ordered)}
    atoms = tuple(
        (mol.atoms[idx].symbol, int(mol.atoms[idx].charge), int(mol.atoms[idx].total_h_count)) for idx in ordered
    )
    bonds = tuple(
        sorted(
            (min(remap[bond.u], remap[bond.v]), max(remap[bond.u], remap[bond.v]), int(bond.order))
            for bond in mol.bonds.values()
            if bond.u in component_atoms and bond.v in component_atoms
        )
    )
    return atoms, bonds


def small_inorganic_parent_result(mol: Molecule, component_atoms: set[int]) -> SpecialComponentName | None:
    """Whole-graph retained names for the small inorganic parents (hydroxylamine, hydrogen peroxide, ...)."""

    if len(component_atoms) < 2 or len(component_atoms) > 9:
        return None
    if any(mol.atoms[idx].total_h_count for idx in component_atoms if mol.atoms[idx].symbol == "C"):
        return None
    atoms, bonds = _component_small_graph(mol, component_atoms)
    candidates = RETAINED_SMALL_INORGANIC_PARENTS.get(_small_inorganic_histogram(atoms, bonds))
    if not candidates:
        return None
    canon = _canonical_small_graph_key(atoms, bonds)
    name = next((candidate_name for candidate_key, candidate_name in candidates if candidate_key == canon), None)
    if name is None:
        return None
    if any(mol.atoms[idx].isotope is not None for idx in component_atoms):
        labelled = ", ".join(
            f"{idx}:{mol.atoms[idx].isotope}{mol.atoms[idx].symbol}"
            for idx in sorted(component_atoms)
            if mol.atoms[idx].isotope is not None
        )
        raise UnnamedAtomError(f"Isotopic labels are not supported for retained inorganic parent {name!r}: {labelled}")
    return _component_name_result(mol, component_atoms, name, "small_inorganic_parent")


def structural_replacement_parent_name(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> str:
    """Return a replacement-parent hydride name from graph-derived specs."""

    result = structural_replacement_parent_result(mol, component_atoms, branch_namer)
    return result.name if result is not None else ""


def structural_replacement_parent_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Return a graph-bound replacement-parent hydride name result."""

    renderers = (
        ("small_inorganic_parent", lambda: small_inorganic_parent_result(mol, component_atoms)),
        ("biphenyl_parent", lambda: biphenyl_parent_result(mol, component_atoms)),
        ("diazo_lambda_heteroring_parent", lambda: diazo_lambda_heteroring_parent_name(mol, component_atoms)),
        ("simple_azine_parent", lambda: simple_azine_parent_name(mol, component_atoms, branch_namer)),
        ("phosphane_borane_zwitterion", lambda: phosphane_borane_zwitterion_result(mol, component_atoms, branch_namer)),
        ("sulfonium_ylide", lambda: sulfonium_ylide_result(mol, component_atoms, branch_namer)),
        (
            "nitrogen_chalcogenide",
            lambda: nitrogen_chalcogenide_result(mol, component_atoms, branch_namer),
        ),
        ("peroxide_linkage", lambda: peroxide_linkage_result(mol, component_atoms, branch_namer)),
        ("hydroxyurea_parent", lambda: hydroxyurea_parent_result(mol, component_atoms, branch_namer)),
        ("sulfamic_acid", lambda: sulfamic_acid_result(mol, component_atoms, branch_namer)),
        ("azinic_acid", lambda: azinic_acid_result(mol, component_atoms, branch_namer)),
        ("oxoacid_ester", lambda: oxoacid_ester_result(mol, component_atoms, branch_namer)),
        ("oxoacid_parent", lambda: oxoacid_parent_result(mol, component_atoms)),
        ("organophosphinic_acid", lambda: organophosphinic_acid_result(mol, component_atoms, branch_namer)),
        ("organophosphonic_acid", lambda: organophosphonic_acid_result(mol, component_atoms, branch_namer)),
        ("organoboronic_acid", lambda: organoboronic_acid_result(mol, component_atoms, branch_namer)),
        ("sulfoxide_parent", lambda: sulfoxide_parent_result(mol, component_atoms)),
        ("homonuclear_chain_parent", lambda: homonuclear_chain_parent_result(mol, component_atoms, branch_namer)),
        (
            "simple_central_parent_hydride",
            lambda: simple_central_parent_hydride_result(mol, component_atoms, branch_namer),
        ),
    )
    for role, render in renderers:
        rendered = render()
        if isinstance(rendered, SpecialComponentName):
            return rendered
        if rendered:
            return _component_name_result(mol, component_atoms, rendered, role)
    return None


def nitrogen_chalcogenide_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name one amine/imine N+-E- pair by P-62.5 functional-class nomenclature."""

    matches = [
        role
        for role in charge_pair_roles(mol, component_atoms)
        if role.nitrogen_kind in {NitrogenChalcogenideKind.AMINE, NitrogenChalcogenideKind.IMINE}
        and role.chalcogen is not None
        and nitrogen_chalcogenide_citation(role.chalcogen) is NitrogenChalcogenideCitation.FUNCTIONAL_CLASS
    ]
    if len(matches) != 1:
        return None
    role = matches[0]
    nitrogen = role.positive_atom
    chalcogen = role.negative_atom
    class_name = chalcogenide_class_name(role.chalcogen)
    reduced_atoms = component_atoms - {chalcogen}
    reduced = mol.subgraph(reduced_atoms)
    reduced.set_atom_charge(nitrogen, 0)
    from .namer import name_component

    parent_name = name_component(reduced, reduced_atoms)
    if not parent_name:
        return None
    template = (
        "amine_chalcogenide_parent"
        if role.nitrogen_kind is NitrogenChalcogenideKind.AMINE
        else "imine_chalcogenide_parent"
    )
    name = RULES.chalcogens.templates[template].format(parent=parent_name, class_name=class_name)
    ligand = classify_chalcogen_ligand(mol, nitrogen, chalcogen)
    if ligand is None:
        return None
    organic_neighbors = tuple(
        neighbor for neighbor in mol.get_neighbors(nitrogen) if neighbor != chalcogen and mol.atoms[neighbor].is_carbon
    )
    descriptor = FunctionalGroupDescriptor(
        family=FunctionalFamily.NITROGEN_CHALCOGENIDE,
        derivative=DerivativeKind.ZWITTERION,
        centers=(nitrogen,),
        ligands=(ligand,),
        attachment_atom=organic_neighbors[0] if organic_neighbors else nitrogen,
    )
    return _component_name_result(
        mol,
        component_atoms,
        name,
        "nitrogen_chalcogenide",
        descriptor=descriptor,
    )


def peroxide_linkage_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name one R-E-E-R' component without collapsing either linkage site."""

    descriptor = classify_peroxide_linkage(mol, component_atoms)
    if descriptor is None or branch_namer is None:
        return None
    left_attachment, left, right, right_attachment = descriptor.linker_paths[0]
    left_element = chalcogen_for_symbol(mol.atoms[left].symbol)
    right_element = chalcogen_for_symbol(mol.atoms[right].symbol)
    if left_element is None or right_element is None:
        return None
    elements = (left_element, right_element)
    if uses_existing_chalcogen_citation(
        ChalcogenCitationContext.PEROXIDE,
        elements,
        bridge_atom_count=2,
    ):
        return None
    if elements[0] is elements[1]:
        return None
    names = []
    for attachment, linker in ((left_attachment, left), (right_attachment, right)):
        rendered = branch_namer(
            mol,
            attachment,
            (set(mol.atoms) - component_atoms) | {left, right},
            upstream_atom=linker,
        )
        rendered = strip_outer_parentheses(rendered_substituent_text(rendered))
        if not rendered:
            return None
        names.append(rendered)
    class_name = peroxide_class_name(elements)
    if names[0] == names[1]:
        counts = count_names(names)
        ligand_text = " ".join(
            format_multiplier(name, counts[name]) for name in sorted(counts, key=substituent_sort_key)
        )
    else:
        located = sorted(
            (f"{element.value}-{name}" for element, name in zip(elements, names, strict=True)),
            key=substituent_sort_key,
        )
        ligand_text = " ".join(located)
    return _component_name_result(
        mol,
        component_atoms,
        f"{ligand_text} {class_name}",
        "peroxide_linkage",
        descriptor=descriptor,
    )


def biphenyl_parent_result(mol: Molecule, component_atoms: set[int]) -> SpecialComponentName | None:
    """Return retained biphenyl from a graph-proven pair of benzene rings."""

    if len(component_atoms) != 12 or any(not mol.atoms[idx].is_carbon for idx in component_atoms):
        return None
    inter_ring_bonds = []
    for atom_idx in component_atoms:
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor not in component_atoms or atom_idx >= neighbor:
                continue
            bond = mol.get_bond(atom_idx, neighbor)
            if bond and not bond.in_small_ring:
                inter_ring_bonds.append((atom_idx, neighbor, bond.idx))
    if len(inter_ring_bonds) != 1:
        return None
    left_root, right_root, bridge_bond = inter_ring_bonds[0]
    ring_components = []
    for root, blocked in ((left_root, right_root), (right_root, left_root)):
        atoms = component_atoms_until_blocked(mol, component_atoms, root, {blocked})
        if len(atoms) != 6:
            return None
        ring_path = _ordered_simple_ring(mol, atoms)
        if not ring_path:
            return None
        retained_match = retained.get_retained_ring(mol, ring_path)
        if retained_match is None or retained_match[0] != "benzene":
            return None
        ring_components.append(atoms)
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="biphenyl_parent",
            term="biphenyl",
            atom_ids=set(component_atoms),
            bond_ids=bond_ids_within(mol, component_atoms),
            locants=("1", "1'"),
            emitted_tokens=(
                NameTokenBinding(
                    text="1",
                    token_kind="locant",
                    source="shortcut_renderer",
                    grammar_role="biphenyl_attachment",
                    binding_key="shortcut:biphenyl_attachment:left",
                    atom_ids={left_root},
                    bond_ids={bridge_bond},
                    locants=("1",),
                    render_order=0,
                ),
                NameTokenBinding(
                    text="1",
                    token_kind="locant",
                    source="shortcut_renderer",
                    grammar_role="biphenyl_attachment",
                    binding_key="shortcut:biphenyl_attachment:right",
                    atom_ids={right_root},
                    bond_ids={bridge_bond},
                    locants=("1'",),
                    render_order=1,
                ),
                NameTokenBinding(
                    text="biphenyl",
                    token_kind="parent",
                    source="shortcut_renderer",
                    grammar_role="biphenyl_parent",
                    binding_key="shortcut:biphenyl_parent",
                    atom_ids=set(component_atoms),
                    bond_ids=bond_ids_within(mol, component_atoms),
                    render_order=2,
                ),
            ),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="biphenyl_ring",
            term="phenyl",
            atom_ids=ring_components[0],
            bond_ids=bond_ids_within(mol, ring_components[0]),
            locants=("1",),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="biphenyl_ring",
            term="phenyl",
            atom_ids=ring_components[1],
            bond_ids=bond_ids_within(mol, ring_components[1]),
            locants=("1'",),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="biphenyl_bridge",
            term="biphenyl",
            atom_ids={left_root, right_root},
            bond_ids={bridge_bond},
            locants=("1", "1'"),
        ),
    )
    return _component_name_result(mol, component_atoms, "1,1'-biphenyl", "biphenyl_parent", bindings=bindings)


def diazo_lambda_heteroring_parent_name(mol: Molecule, component_atoms: set[int]) -> str:
    """Name audited N(-)=N(+)=E monocyclic lambda parents as diazo rings."""

    match = _diazo_lambda_ring_match(mol, component_atoms)
    if match is None:
        return ""
    hetero, n_pos, n_neg, ring_atoms = match
    ring_path = _preferred_lambda_ring_path(mol, hetero, ring_atoms)
    if not ring_path:
        return ""
    lambda_value = sum(mol.get_bond(hetero, n).order for n in mol.get_neighbors(hetero)) + (
        mol.atoms[hetero].total_h_count or mol.atoms[hetero].explicit_h_count
    )
    replacement_prefixes = _lambda_ring_replacement_prefixes(mol, ring_path, hetero, lambda_value)
    if not replacement_prefixes:
        return ""
    unsaturation = _lambda_ring_unsaturation_suffix(mol, ring_path)
    replacement_text = (
        "-".join(replacement_prefixes[:-1]) + "-" + replacement_prefixes[-1]
        if len(replacement_prefixes) > 1
        else replacement_prefixes[0]
    )
    return f"1-diazo-{replacement_text}cyclo{stems.stem_for(len(ring_path))}{unsaturation}"


def _diazo_lambda_ring_match(
    mol: Molecule,
    component_atoms: set[int],
) -> tuple[int, int, int, set[int]] | None:
    for hetero in component_atoms:
        if mol.atoms[hetero].symbol not in {"P", "S", "Se", "B"}:
            continue
        n_pos_candidates = [
            n
            for n in mol.get_neighbors(hetero)
            if n in component_atoms
            and mol.atoms[n].symbol == "N"
            and mol.atoms[n].charge > 0
            and (bond := mol.get_bond(hetero, n)) is not None
            and bond.order == 2
        ]
        if len(n_pos_candidates) != 1:
            continue
        n_pos = n_pos_candidates[0]
        n_neg_candidates = [
            n
            for n in mol.get_neighbors(n_pos)
            if n in component_atoms
            and n != hetero
            and mol.atoms[n].symbol == "N"
            and mol.atoms[n].charge < 0
            and (bond := mol.get_bond(n_pos, n)) is not None
            and bond.order == 2
        ]
        if len(n_neg_candidates) != 1:
            continue
        n_neg = n_neg_candidates[0]
        if any(n != n_pos for n in mol.get_neighbors(n_neg) if n in component_atoms):
            continue
        ring_atoms = set(component_atoms) - {n_pos, n_neg}
        if hetero not in ring_atoms or not _is_single_simple_ring(mol, ring_atoms):
            continue
        return hetero, n_pos, n_neg, ring_atoms
    return None


def _is_single_simple_ring(mol: Molecule, ring_atoms: set[int]) -> bool:
    if len(ring_atoms) < 3:
        return False
    edge_count = 0
    for atom in ring_atoms:
        degree = sum(1 for neighbor in mol.get_neighbors(atom) if neighbor in ring_atoms)
        if degree != 2:
            return False
        edge_count += degree
    return edge_count // 2 == len(ring_atoms)


def _preferred_lambda_ring_path(mol: Molecule, hetero: int, ring_atoms: set[int]) -> list[int]:
    neighbors = [n for n in mol.get_neighbors(hetero) if n in ring_atoms]
    if len(neighbors) != 2:
        return []
    candidates = [_lambda_ring_path_from(mol, hetero, start, ring_atoms) for start in neighbors]
    candidates = [path for path in candidates if path]
    if not candidates:
        return []
    return min(
        candidates, key=lambda path: (_hetero_locants_for_path(mol, path), _double_bond_locants_for_path(mol, path))
    )


def _lambda_ring_path_from(mol: Molecule, hetero: int, start: int, ring_atoms: set[int]) -> list[int]:
    path = [hetero]
    previous = hetero
    current = start
    while current != hetero:
        if current in path:
            return []
        path.append(current)
        next_atoms = [n for n in mol.get_neighbors(current) if n in ring_atoms and n != previous]
        if len(next_atoms) != 1:
            return []
        previous, current = current, next_atoms[0]
    return path if set(path) == ring_atoms else []


def _hetero_locants_for_path(mol: Molecule, path: list[int]) -> tuple[int, ...]:
    return tuple(i + 1 for i, atom in enumerate(path) if mol.atoms[atom].symbol not in {"C", "H"})


def _double_bond_locants_for_path(mol: Molecule, path: list[int]) -> tuple[int, ...]:
    locants = []
    for i, atom in enumerate(path):
        nxt = path[(i + 1) % len(path)]
        bond = mol.get_bond(atom, nxt)
        if bond is not None and bond.order == 2:
            locants.append(i + 1)
    return tuple(locants)


def _lambda_ring_replacement_prefixes(mol: Molecule, path: list[int], hetero: int, lambda_value: int) -> list[str]:
    replacement_names = {
        "B": "bora",
        "N": "aza",
        "O": "oxa",
        "P": "phospha",
        "S": "thia",
        "Se": "selena",
    }
    prefixes = []
    for i, atom in enumerate(path, start=1):
        symbol = mol.atoms[atom].symbol
        if symbol == "C":
            continue
        replacement = replacement_names.get(symbol)
        if replacement is None:
            return []
        if atom == hetero:
            prefixes.append((i, f"{i}lambda^{lambda_value}-{replacement}"))
        else:
            prefixes.append((i, f"{i}-{replacement}"))
    noncentral = [prefix for atom, prefix in prefixes if path[atom - 1] != hetero]
    central = [prefix for atom, prefix in prefixes if path[atom - 1] == hetero]
    return noncentral + central


def _lambda_ring_unsaturation_suffix(mol: Molecule, path: list[int]) -> str:
    locants = _double_bond_locants_for_path(mol, path)
    if not locants:
        return "ane"
    count = len(locants)
    infix = "ene" if count == 1 else f"{multipliers.basic(count)}ene"
    stem_joiner = "" if infix.startswith("e") else "a"
    return f"{stem_joiner}-{','.join(str(locant) for locant in locants)}-{infix}"


def _is_amidino_carbon(mol: Molecule, carbon: int, nitrogen: int) -> bool:
    """Whether ``carbon`` is an amidino/guanidino centre, ``=C(N)(N)``."""

    others = [n for n in mol.get_neighbors(carbon) if n != nitrogen]
    return len(others) == 2 and all(
        mol.atoms[n].symbol == "N" and (bond := mol.get_bond(carbon, n)) is not None and bond.order == 1 for n in others
    )


def _is_aldehyde_side_carbon(mol: Molecule, carbon: int, nitrogen: int) -> bool:
    """Whether ``carbon`` carries at most one other heavy neighbour.

    Such a side is an aldehyde, and its amidinohydrazone already has a suffix.
    """

    return len([n for n in mol.get_neighbors(carbon) if n != nitrogen and mol.atoms[n].symbol != "H"]) <= 1


def simple_azine_parent_name(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> str:
    """Name simple acyclic ketazines/aldazines from a graph C=N-N=C role."""

    for role in azine_roles(mol, component_atoms):
        n1 = role.left.nitrogen_atom
        n2 = role.right.nitrogen_atom
        c1 = role.left.carbon_atom
        c2 = role.right.carbon_atom
        side1 = set(role.left.side_atoms)
        side2 = set(role.right.side_atoms)
        parent1 = _carbonyl_equivalent_side_name(mol, side1, c1, as_ylidene=False, branch_namer=branch_namer)
        parent2 = _carbonyl_equivalent_side_name(mol, side2, c2, as_ylidene=False, branch_namer=branch_namer)
        ylidene1 = _carbonyl_equivalent_side_name(mol, side1, c1, as_ylidene=True, branch_namer=branch_namer)
        ylidene2 = _carbonyl_equivalent_side_name(mol, side2, c2, as_ylidene=True, branch_namer=branch_namer)
        if not parent1 or not parent2 or not ylidene1 or not ylidene2:
            if branch_namer is None:
                continue
            if parent1:
                branch_ylidene2 = strip_outer_parentheses(
                    branch_namer(mol, c2, set(mol.atoms) - component_atoms | {n2}, upstream_atom=n2)
                )
                if branch_ylidene2 and branch_ylidene2.endswith("ylidene"):
                    stereo = _hydrazone_stereo_prefix(mol, c1, n1, parent1)
                    return f"{stereo}{parent1} {branch_ylidene2}hydrazone"
            if parent2:
                branch_ylidene1 = strip_outer_parentheses(
                    branch_namer(mol, c1, set(mol.atoms) - component_atoms | {n1}, upstream_atom=n1)
                )
                if branch_ylidene1 and branch_ylidene1.endswith("ylidene"):
                    stereo = _hydrazone_stereo_prefix(mol, c2, n2, parent2)
                    return f"{stereo}{parent2} {branch_ylidene1}hydrazone"
            amidino = [_is_amidino_carbon(mol, c1, n1), _is_amidino_carbon(mol, c2, n2)]
            aldehyde = [_is_aldehyde_side_carbon(mol, c1, n1), _is_aldehyde_side_carbon(mol, c2, n2)]
            substituted_amidino = any(
                is_amidino
                and any(
                    mol.atoms[ligand].symbol == "N"
                    and ligand != nitrogen
                    and any(other != carbon and mol.atoms[other].symbol != "H" for other in mol.get_neighbors(ligand))
                    for ligand in mol.get_neighbors(carbon)
                )
                for carbon, nitrogen, is_amidino in ((c1, n1, amidino[0]), (c2, n2, amidino[1]))
            )
            if sum(amidino) == 1 and (
                substituted_amidino
                or not any(is_aldehyde and not is_amidino for is_aldehyde, is_amidino in zip(aldehyde, amidino))
            ):
                ylidenes = [
                    strip_outer_parentheses(
                        branch_namer(mol, carbon, set(mol.atoms) - component_atoms | {nitrogen}, upstream_atom=nitrogen)
                    )
                    for carbon, nitrogen in ((c1, n1), (c2, n2))
                ]
                if all(name and name.endswith("ylidene") for name in ylidenes):
                    first, second = sorted(ylidenes, key=substituent_sort_key)
                    return f"1-({first})-2-({second})hydrazine"
            continue
        ranks = canonical_ranks(mol)
        left_bond = mol.get_bond(c1, n1)
        right_bond = mol.get_bond(c2, n2)
        if (
            ranks[c1] == ranks[c2]
            and ranks[n1] == ranks[n2]
            and left_bond is not None
            and right_bond is not None
            and left_bond.stereo == right_bond.stereo
        ):
            stereo = f"({left_bond.stereo})-" if left_bond.stereo in {"E", "Z"} else ""
            cited_side = f"{stereo}{ylidene1}"
            return f"1,2-bis[{cited_side}]hydrazine" if stereo else f"1,2-bis({cited_side})hydrazine"
        # Prefer the longer carbonyl parent; this follows parent-size
        # preference and keeps the shorter side as the ylidene hydrazone
        # modifier.  Between two sides of the same name, the parent is the
        # one whose C=N is Z, then E, so the name does not follow atom order.
        stereo_rank = {"E": 1, "Z": 2}
        left_rank = stereo_rank.get(left_bond.stereo if left_bond is not None else None, 0)
        right_rank = stereo_rank.get(right_bond.stereo if right_bond is not None else None, 0)
        if (len(side2), parent2, right_rank) > (len(side1), parent1, left_rank):
            parent_name, parent_carbon, parent_n = parent2, c2, n2
            modifier = _ylidene_with_stereo(mol, c1, n1, ylidene1)
        else:
            parent_name, parent_carbon, parent_n = parent1, c1, n1
            modifier = _ylidene_with_stereo(mol, c2, n2, ylidene2)
        stereo = _hydrazone_stereo_prefix(mol, parent_carbon, parent_n, parent_name)
        return f"{stereo}{parent_name} {modifier}hydrazone"
    return ""


def phosphane_borane_zwitterion_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name graph-proven B(-)(H)3-P(+) zwitterions with bound ligands and charges."""

    role = next(
        (role for role in charge_pair_roles(mol, component_atoms) if role.key == "phosphane_borane_zwitterion"), None
    )
    if role is None or not role.template_supported or not role.template_audit(mol).ok:
        return None
    phosphorus = role.positive_atom
    boron = role.negative_atom
    if mol.atoms[phosphorus].stereo or mol.atoms[phosphorus].raw_stereo:
        # A configured P+ (three distinct carbon ligands plus the boranuide)
        # needs a descriptor this spelling has no machinery to carry.
        return None
    ligand_roots = [
        neighbor
        for neighbor in mol.get_neighbors(phosphorus)
        if neighbor in component_atoms and neighbor != boron and mol.atoms[neighbor].is_carbon
    ]
    if len(ligand_roots) != 3:
        return None
    ligand_atoms_seen: set[int] = set()
    ligands: list[tuple[str, set[int]]] = []
    core_atoms = {phosphorus, boron}
    for root in ligand_roots:
        ligand_atoms = component_atoms_until_blocked(mol, component_atoms, root, core_atoms)
        if not ligand_atoms or ligand_atoms & ligand_atoms_seen:
            return None
        ligand_atoms_seen.update(ligand_atoms)
        name = ""
        if branch_namer is not None:
            rendered = branch_namer(mol, root, set(mol.atoms) - component_atoms | core_atoms, upstream_atom=phosphorus)
            if isinstance(rendered, tuple):
                rendered = rendered[0]
            name = strip_outer_parentheses(rendered)
        if not name:
            name = _alkyl_ligand_name(mol, component_atoms, root, phosphorus)
        if not name:
            return None
        ligands.append((name, ligand_atoms))
    if ligand_atoms_seen | core_atoms != component_atoms:
        return None
    ligand_names = [name for name, _atoms in ligands]
    prefix = format_center_ligands(ligand_names, sort_key=substituent_sort_key)
    name = f"({prefix}phosphaniumyl)boranuide"
    bindings = tuple(
        NameAtomBinding(
            stage="shortcut",
            role="phosphane_borane_ligand",
            term=ligand_name,
            atom_ids=set(ligand_atoms),
            bond_ids=bond_ids_within(mol, ligand_atoms),
        )
        for ligand_name, ligand_atoms in ligands
    ) + (
        NameAtomBinding(
            stage="shortcut",
            role="phosphane_borane_zwitterion_core",
            term="phosphaniumyl boranuide",
            atom_ids=core_atoms,
            bond_ids=bond_ids_within(mol, core_atoms),
            charge_atom_ids={phosphorus, boron},
        ),
    )
    return _component_name_result(mol, component_atoms, name, "phosphane_borane_zwitterion", bindings=bindings)


def _carbonyl_equivalent_side_name(
    mol: Molecule,
    side_atoms: set[int],
    carbonyl_carbon: int,
    *,
    as_ylidene: bool,
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> str:
    return (
        _retained_ring_carbaldehyde_side_name(
            mol, side_atoms, carbonyl_carbon, as_ylidene=as_ylidene, branch_namer=branch_namer
        )
        or _simple_ring_carbaldehyde_side_name(mol, side_atoms, carbonyl_carbon, as_ylidene=as_ylidene)
        or _simple_ring_ylidene_side_name(mol, side_atoms, carbonyl_carbon, as_ylidene=as_ylidene)
        or _simple_carbonyl_side_name(mol, side_atoms, carbonyl_carbon, as_ylidene=as_ylidene)
    )


def _simple_carbonyl_side_name(mol: Molecule, side_atoms: set[int], carbonyl_carbon: int, *, as_ylidene: bool) -> str:
    if any(not mol.atoms[idx].is_carbon for idx in side_atoms):
        return ""
    internal_edges = [(a, b) for a in side_atoms for b in mol.get_neighbors(a) if b in side_atoms and a < b]
    if any(mol.get_bond(a, b).order not in {1, 2, 3} for a, b in internal_edges):
        return ""
    if len(internal_edges) != len(side_atoms) - 1:
        return ""
    path = _longest_carbon_path_through(mol, side_atoms, carbonyl_carbon)
    if not path:
        return ""
    if len(path) != len(side_atoms):
        return ""
    loc = path.index(carbonyl_carbon) + 1
    reverse_loc = len(path) - loc + 1
    if reverse_loc < loc:
        loc = reverse_loc
    stem = stems.stem_for(len(path))
    if not stem:
        return ""
    unsaturation = _simple_path_unsaturation(mol, path)
    if as_ylidene:
        if len(path) == 1:
            return "methylidene"
        return f"{stem}{unsaturation or 'an'}-{loc}-ylidene"
    if len(path) == 1:
        return "formaldehyde"
    if loc == 1:
        return f"{stem}{unsaturation or 'an'}al"
    return f"{stem}{unsaturation or 'an'}-{loc}-one"


def _carbaldehyde_side_ring(mol: Molecule, side_atoms, carbonyl_carbon: int) -> tuple[set[int], int] | None:
    """Return the side ring and its sole single-bonded attachment, if well formed."""

    if carbonyl_carbon not in side_atoms or not mol.atoms[carbonyl_carbon].is_carbon:
        return None
    ring_atoms = set(side_atoms) - {carbonyl_carbon}
    if len(ring_atoms) < 3:
        return None
    neighbors = [
        neighbor
        for neighbor in mol.get_neighbors(carbonyl_carbon)
        if neighbor in ring_atoms and (bond := mol.get_bond(carbonyl_carbon, neighbor)) is not None and bond.order == 1
    ]
    if len(neighbors) != 1:
        return None
    if any(neighbor in side_atoms and neighbor not in ring_atoms for neighbor in mol.get_neighbors(carbonyl_carbon)):
        return None
    return ring_atoms, neighbors[0]


def _retained_ring_carbaldehyde_side_name(
    mol: Molecule,
    side_atoms: set[int],
    carbonyl_carbon: int,
    *,
    as_ylidene: bool,
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> str:
    """Name Ar-CH=N sides as retained-ring carbaldehyde/ylidene roles."""

    ring = _carbaldehyde_side_ring(mol, side_atoms, carbonyl_carbon)
    if ring is None:
        return ""
    ring_atoms, ring_attachment = ring
    ring_path = _ordered_simple_ring(mol, ring_atoms)
    if not ring_path:
        return ""
    retained_match = retained.get_retained_ring(mol, ring_path)
    if retained_match is None:
        return ""
    retained_name, locant_maps = retained_match
    locant_map = _choose_retained_map_for_attachment(locant_maps, ring_attachment)
    if locant_map is not None:
        locant = locant_map.get(ring_attachment, "")
    elif _is_homocyclic(mol, ring_path):
        locant = "1"
    elif branch_namer is not None:
        yl_name = branch_namer(mol, ring_attachment, set(mol.atoms) - ring_atoms, upstream_atom=carbonyl_carbon)
        match = re.search(r"-(\d+[a-z]?)-yl$", strip_outer_parentheses(yl_name) or "")
        locant = match.group(1) if match else ""
    else:
        locant = ""
    if not locant:
        return ""
    if as_ylidene:
        return _retained_ring_methylidene_name(retained_name, locant)
    if retained_name == "benzene":
        return "benzaldehyde"
    return f"{retained_name}-{locant}-carbaldehyde"


def _is_homocyclic(mol: Molecule, ring_path: list[int]) -> bool:
    """Whether every atom of ``ring_path`` is the same element."""

    symbols = {mol.atoms[idx].symbol for idx in ring_path}
    return len(symbols) == 1


def _ordered_simple_ring(mol: Molecule, ring_atoms: set[int]) -> list[int]:
    """Return an ordered monocyclic ring path, or empty for fused/bridged rings."""

    internal_neighbors = {
        atom_idx: sorted(neighbor for neighbor in mol.get_neighbors(atom_idx) if neighbor in ring_atoms)
        for atom_idx in ring_atoms
    }
    if any(len(neighbors) != 2 for neighbors in internal_neighbors.values()):
        return []
    edge_count = sum(len(neighbors) for neighbors in internal_neighbors.values()) // 2
    if edge_count != len(ring_atoms):
        return []
    start = min(ring_atoms)
    path = [start]
    previous = None
    current = start
    while True:
        candidates = [neighbor for neighbor in internal_neighbors[current] if neighbor != previous]
        if not candidates:
            return []
        nxt = candidates[0]
        if nxt == start:
            return path if len(path) == len(ring_atoms) else []
        if nxt in path:
            return []
        previous, current = current, nxt
        path.append(current)


def _choose_retained_map_for_attachment(
    locant_maps: list[dict[int, str]] | None,
    attachment_atom: int,
) -> dict[int, str] | None:
    if not locant_maps:
        return None
    return min(
        (locants for locants in locant_maps if attachment_atom in locants),
        key=lambda locants: _retained_locant_sort_key(locants[attachment_atom]),
        default=None,
    )


def _retained_locant_sort_key(locant: str) -> tuple[int, str]:
    match = re.match(r"(\d+)", locant)
    return (int(match.group(1)) if match else 999, locant)


def _retained_ring_methylidene_name(retained_name: str, locant: str) -> str:
    if retained_name == "benzene":
        return "benzylidene"
    spec = retained_parent_spec(retained_name)
    stem = spec.substituent_stem if spec and spec.substituent_stem else retained_name.rstrip("e")
    return f"{stem}-{locant}-ylmethylidene"


def _simple_ring_carbaldehyde_side_name(
    mol: Molecule,
    side_atoms: set[int],
    carbonyl_carbon: int,
    *,
    as_ylidene: bool,
) -> str:
    """Name cycloalkenyl-CH=N sides as cyclo...carbaldehyde roles."""

    ring = _carbaldehyde_side_ring(mol, side_atoms, carbonyl_carbon)
    if ring is None:
        return ""
    ring_atoms, ring_start = ring
    # A heterocycle is named by its retained or Hantzsch-Widman name, never by
    # replacement prefixes numbered from the attachment atom.
    if not _is_homocyclic(mol, sorted(ring_atoms)):
        return ""
    ring_path = _ordered_simple_ring_from_start(mol, ring_atoms, ring_start)
    if not ring_path:
        return ""
    ring_name = _simple_replacement_cycle_name(mol, ring_path)
    if not ring_name:
        return ""
    return f"{ring_name}-1-ylmethylidene" if as_ylidene else f"{ring_name}-1-carbaldehyde"


def _ordered_simple_ring_from_start(mol: Molecule, ring_atoms: set[int], start: int) -> list[int]:
    path = _ordered_simple_ring(mol, ring_atoms)
    if not path or start not in path:
        return []
    pos = path.index(start)
    forward = path[pos:] + path[:pos]
    reverse = [forward[0], *reversed(forward[1:])]
    return min((forward, reverse), key=lambda ordered: (_simple_cycle_unsaturation_locants(mol, ordered), ordered))


def _simple_ring_ylidene_side_name(
    mol: Molecule,
    side_atoms: set[int],
    carbonyl_carbon: int,
    *,
    as_ylidene: bool,
) -> str:
    """Name simple monocyclic C=N azine sides as cyclo...ylidene roles."""

    if not as_ylidene or carbonyl_carbon not in side_atoms:
        return ""
    ring_path = _ordered_simple_ring(mol, set(side_atoms))
    if not ring_path:
        return ""
    if any(mol.atoms[idx].symbol != "C" and not mol.atoms[idx].element.hw_stem for idx in ring_path):
        return ""
    variants = []
    for offset in range(len(ring_path)):
        rotated = ring_path[offset:] + ring_path[:offset]
        for oriented in (rotated, [rotated[0], *reversed(rotated[1:])]):
            score = _simple_ring_numbering_score(mol, oriented, carbonyl_carbon)
            if score is None:
                continue
            name = _simple_replacement_cycle_name(mol, oriented)
            if name:
                locant = oriented.index(carbonyl_carbon) + 1
                variants.append((score, f"{name}-{locant}-ylidene"))
    return min(variants)[1] if variants else ""


def _simple_ring_numbering_score(mol: Molecule, oriented: list[int], attachment_atom: int) -> tuple | None:
    hetero_priorities = [
        mol.atoms[idx].element.hw_priority
        for idx in oriented
        if mol.atoms[idx].symbol != "C" and mol.atoms[idx].element.hw_priority is not None
    ]
    if hetero_priorities:
        first = mol.atoms[oriented[0]]
        if first.symbol == "C" or first.element.hw_priority != min(hetero_priorities):
            return None
    hetero_locants = tuple(pos for pos, idx in enumerate(oriented, start=1) if mol.atoms[idx].symbol != "C")
    attachment_locant = oriented.index(attachment_atom) + 1
    return (hetero_locants, attachment_locant, tuple(oriented))


def _simple_replacement_cycle_name(mol: Molecule, oriented: list[int]) -> str:
    hetero = [
        (pos, mol.atoms[idx].element.hw_priority or 999, mol.atoms[idx].element.hw_stem or "")
        for pos, idx in enumerate(oriented, start=1)
        if mol.atoms[idx].symbol != "C"
    ]
    stem = stems.stem_for(len(oriented))
    if not stem:
        return ""
    unsaturation = _simple_cycle_unsaturation(mol, oriented)
    parent_stem = f"{stem}a" if unsaturation else stem
    parent = f"cyclo{parent_stem}{unsaturation or 'an'}"
    if not hetero:
        return parent
    groups: dict[tuple[int, str], list[int]] = {}
    for locant, priority, prefix in hetero:
        if not prefix:
            return ""
        groups.setdefault((priority, prefix), []).append(locant)
    prefix_parts = []
    for (_priority, prefix), locants in sorted(groups.items()):
        locant_text = ",".join(str(locant) for locant in sorted(locants))
        prefix_text = prefix if len(locants) == 1 else f"{multipliers.basic(len(locants))}{prefix}"
        prefix_parts.append(f"{locant_text}-{prefix_text}")
    return "".join(prefix_parts) + parent


def _simple_cycle_unsaturation(mol: Molecule, oriented: list[int]) -> str:
    double_locs = _simple_cycle_unsaturation_locants(mol, oriented)
    if not double_locs:
        return ""
    suffix = "en" if len(double_locs) == 1 else f"{multipliers.basic(len(double_locs))}en"
    return f"-{','.join(str(locant) for locant in double_locs)}-{suffix}"


def _simple_cycle_unsaturation_locants(mol: Molecule, oriented: list[int]) -> tuple[int, ...]:
    double_locs = []
    for pos, (left, right) in enumerate(zip(oriented, oriented[1:] + oriented[:1]), start=1):
        bond = mol.get_bond(left, right)
        if bond is not None and bond.order == 2:
            double_locs.append(pos)
    return tuple(double_locs)


def _longest_carbon_path_through(mol: Molecule, side_atoms: set[int], required: int) -> list[int]:
    endpoints = [idx for idx in side_atoms if sum(1 for n in mol.get_neighbors(idx) if n in side_atoms) <= 1] or list(
        side_atoms
    )
    best: list[int] = []

    def walk(curr: int, path: list[int], seen: set[int]) -> None:
        nonlocal best
        next_nodes = [n for n in mol.get_neighbors(curr) if n in side_atoms and n not in seen]
        if not next_nodes:
            if required in path and len(path) > len(best):
                best = path
            return
        for nxt in next_nodes:
            walk(nxt, path + [nxt], seen | {nxt})

    for endpoint in endpoints:
        walk(endpoint, [endpoint], {endpoint})
    return best


def _simple_path_unsaturation(mol: Molecule, path: list[int]) -> str:
    double_locs = []
    triple_locs = []
    for idx, (a, b) in enumerate(zip(path, path[1:]), start=1):
        order = mol.get_bond(a, b).order
        if order == 2:
            double_locs.append(idx)
        elif order == 3:
            triple_locs.append(idx)
    if not double_locs and not triple_locs:
        return ""
    parts = []
    if double_locs:
        suffix = "ene" if len(double_locs) == 1 else f"{multipliers.basic(len(double_locs))}ene"
        parts.append(f"{','.join(str(loc) for loc in double_locs)}-{suffix}")
    if triple_locs:
        suffix = "yne" if len(triple_locs) == 1 else f"{multipliers.basic(len(triple_locs))}yne"
        parts.append(f"{','.join(str(loc) for loc in triple_locs)}-{suffix}")
    return "-" + "-".join(parts)


def _hydrazone_stereo_prefix(mol: Molecule, carbon: int, nitrogen: int, parent_name: str) -> str:
    bond = mol.get_bond(carbon, nitrogen)
    if bond is None or bond.stereo not in {"E", "Z"}:
        return ""
    # Only a ketone or chain-aldehyde parent numbers the C=N carbon;
    # benzaldehyde and ...carbaldehyde have no locant for it, and OPSIN
    # rejects one, so their descriptor is unlocanted.
    match = re.search(r"-(\d+)-one$", parent_name)
    if match:
        loc = match.group(1)
    elif parent_name.endswith("al"):
        loc = "1"
    else:
        loc = ""
    return f"({loc}{bond.stereo})-"


def _ylidene_with_stereo(mol: Molecule, carbon: int, nitrogen: int, ylidene: str) -> str:
    """Cite the ylidene side's own C=N descriptor, as ``[(E)-benzylidene]``."""

    bond = mol.get_bond(carbon, nitrogen)
    if bond is None or bond.stereo not in {"E", "Z"}:
        return ylidene
    return f"[({bond.stereo})-{ylidene}]"


def sulfonium_ylide_name(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> str:
    """Name graph-proven sulfonium/carbanion ylides as full components."""

    sulfurs = [idx for idx in component_atoms if mol.atoms[idx].symbol == "S" and mol.atoms[idx].charge > 0]
    carbanions = [idx for idx in component_atoms if mol.atoms[idx].is_carbon and mol.atoms[idx].charge < 0]
    if len(sulfurs) != 1 or len(carbanions) != 1:
        return ""
    sulfur = sulfurs[0]
    ylide_carbon = carbanions[0]
    if mol.atoms[sulfur].stereo or mol.atoms[sulfur].raw_stereo:
        # A configured sulfonium S+ (two distinct carbon ligands plus the
        # ylide carbon) needs a descriptor this spelling has no machinery to
        # carry -- defer to whatever the general pipeline does for it.
        return ""
    role = next(
        (
            role
            for role in charge_pair_roles(mol, component_atoms)
            if role.key == "sulfonium_ylide_single_bond"
            and role.positive_atom == sulfur
            and role.negative_atom == ylide_carbon
            and role.template_supported
        ),
        None,
    )
    if role is None:
        return ""
    if not role.template_audit(mol).ok:
        return ""
    if mol.atoms[sulfur].total_h_count or mol.atoms[sulfur].explicit_h_count:
        return ""
    s_c_bond = mol.get_bond(sulfur, ylide_carbon)
    if s_c_bond is None or s_c_bond.order != 1:
        return ""
    sulfur_ligand_roots = [
        neighbor
        for neighbor in mol.get_neighbors(sulfur)
        if neighbor != ylide_carbon and neighbor in component_atoms and mol.atoms[neighbor].is_carbon
    ]
    if len(sulfur_ligand_roots) != 2:
        return ""
    sulfur_ligand_atoms: set[int] = set()
    sulfur_ligand_names = []
    for root in sulfur_ligand_roots:
        ligand_atoms = _carbon_ligand_atoms(mol, component_atoms, root, sulfur)
        if not ligand_atoms or sulfur_ligand_atoms & ligand_atoms:
            return ""
        sulfur_ligand_atoms.update(ligand_atoms)
        ligand_name = _alkyl_ligand_name(mol, component_atoms, root, sulfur)
        if not ligand_name:
            return ""
        sulfur_ligand_names.append(ligand_name)
    ylide_sub_roots = [
        neighbor
        for neighbor in mol.get_neighbors(ylide_carbon)
        if neighbor != sulfur and neighbor in component_atoms and mol.atoms[neighbor].symbol != "H"
    ]
    if len(ylide_sub_roots) > 1:
        return ""
    ylide_sub_atoms: set[int] = set()
    ylide_sub_root: int | None = None
    ylide_sub_name = ""
    if ylide_sub_roots:
        root = ylide_sub_roots[0]
        ylide_sub_root = root
        blocked = {sulfur, ylide_carbon} | sulfur_ligand_atoms
        ylide_sub_atoms = component_atoms_until_blocked(mol, component_atoms, root, blocked)
        if not ylide_sub_atoms or ylide_sub_atoms & sulfur_ligand_atoms:
            return ""
        if branch_namer is not None:
            ylide_sub_name = strip_outer_parentheses(
                branch_namer(mol, root, set(mol.atoms) - component_atoms | blocked, upstream_atom=ylide_carbon)
            )
        if not ylide_sub_name:
            ylide_sub_name = _alkyl_ligand_name(mol, component_atoms, root, ylide_carbon)
        if not ylide_sub_name:
            return ""
    represented_atoms = {sulfur, ylide_carbon} | sulfur_ligand_atoms | ylide_sub_atoms
    if represented_atoms != component_atoms:
        return ""
    sulfur_prefix = format_center_ligands(sulfur_ligand_names, sort_key=substituent_sort_key)
    sulfaniumyl = f"{sulfur_prefix}sulfaniumyl"
    ylide_parent = _sulfonium_ylide_carbanion_parent_name(
        mol,
        ylide_carbon,
        ylide_sub_atoms,
        ylide_sub_root,
        ylide_sub_name,
    )
    if not ylide_parent:
        return ""
    locant, parent = ylide_parent
    prefix = f"{locant}-" if locant else ""
    return f"{prefix}({sulfaniumyl}){parent}"


def sulfonium_ylide_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Return a typed sulfonium ylide result for the graph-proven renderer."""

    name = sulfonium_ylide_name(mol, component_atoms, branch_namer)
    if not name:
        return None
    sulfurs = {idx for idx in component_atoms if mol.atoms[idx].symbol == "S" and mol.atoms[idx].charge > 0}
    carbanions = {idx for idx in component_atoms if mol.atoms[idx].is_carbon and mol.atoms[idx].charge < 0}
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="sulfonium_ylide",
            term=name,
            atom_ids=set(component_atoms),
            bond_ids=bond_ids_within(mol, component_atoms),
            charge_atom_ids=sulfurs | carbanions,
        ),
    )
    return _component_name_result(mol, component_atoms, name, "sulfonium_ylide", bindings=bindings)


def _sulfonium_ylide_carbanion_parent_name(
    mol: Molecule,
    ylide_carbon: int,
    ylide_sub_atoms: set[int],
    ylide_sub_root: int | None,
    ylide_sub_name: str,
) -> tuple[str, str] | None:
    """Return locant and parent suffix for the carbon-anion side of an ylide.

    Preferred ylide wording uses a sulfaniumyl substituent on the carbon
    anion parent, e.g. ``1-(dimethylsulfaniumyl)ethan-1-ide``.  The local
    implementation keeps the supported grammar conservative: graph-proven
    linear alkyl substituents form an alkane-1-ide parent, aryl substituents
    form arylmethanide, and the unsubstituted center forms methanide.
    """

    if ylide_sub_root is None:
        return "", "methanide"
    alkyl_parent = _linear_alkyl_carbanion_parent_name(mol, ylide_sub_atoms, ylide_sub_root)
    if alkyl_parent:
        stem = stems.stem_for(alkyl_parent + 1)
        return "1", f"{stem}an-1-ide"
    if ylide_sub_name.endswith("yl"):
        return "", f"{ylide_sub_name[:-2]}ylmethanide"
    return "", f"({ylide_sub_name})methanide"


def _linear_alkyl_carbanion_parent_name(mol: Molecule, carbon_atoms: set[int], root: int) -> int:
    """Return the ylide-side alkyl length when it is a graph-proven chain."""

    if not carbon_atoms or root not in carbon_atoms:
        return 0
    if any(not mol.atoms[idx].is_carbon for idx in carbon_atoms):
        return 0
    carbon_degrees = {
        atom_idx: sum(1 for neighbor in mol.get_neighbors(atom_idx) if neighbor in carbon_atoms)
        for atom_idx in carbon_atoms
    }
    if not _is_acyclic_carbon_tree(carbon_degrees):
        return 0
    if any(degree > 2 for degree in carbon_degrees.values()):
        return 0
    for atom_idx in carbon_atoms:
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor in carbon_atoms and (bond := mol.get_bond(atom_idx, neighbor)) is not None and bond.order != 1:
                return 0
    return len(carbon_atoms)


def hydroxyurea_parent_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name graph-proven N-hydroxyureas with core/hydroxy/ligand bindings."""

    carbonyl_carbons = [
        idx
        for idx in component_atoms
        if mol.atoms[idx].is_carbon
        and len(
            [
                n
                for n in mol.get_neighbors(idx)
                if n in component_atoms and mol.atoms[n].symbol == "O" and mol.get_bond(idx, n).order == 2
            ]
        )
        == 1
        and len(
            [
                n
                for n in mol.get_neighbors(idx)
                if n in component_atoms and mol.atoms[n].symbol == "N" and mol.get_bond(idx, n).order == 1
            ]
        )
        == 2
    ]
    if len(carbonyl_carbons) != 1:
        return None
    carbonyl = carbonyl_carbons[0]
    carbonyl_oxygen = next(
        n for n in mol.get_neighbors(carbonyl) if n in component_atoms and mol.atoms[n].symbol == "O"
    )
    nitrogens = [
        n
        for n in mol.get_neighbors(carbonyl)
        if n in component_atoms and mol.atoms[n].symbol == "N" and mol.get_bond(carbonyl, n).order == 1
    ]
    if any((bond := mol.get_bond(carbonyl, nitrogen)) is not None and bond.in_small_ring for nitrogen in nitrogens):
        return None
    hydroxy_nitrogens = []
    hydroxy_oxygens = {}
    for nitrogen in nitrogens:
        oxygen_neighbors = [
            n
            for n in mol.get_neighbors(nitrogen)
            if n in component_atoms
            and n != carbonyl
            and mol.atoms[n].symbol == "O"
            and (bond := mol.get_bond(nitrogen, n)) is not None
            and bond.order == 1
        ]
        if oxygen_neighbors:
            if len(oxygen_neighbors) != 1:
                return None
            oxygen = oxygen_neighbors[0]
            if any(n != nitrogen for n in mol.get_neighbors(oxygen) if n in component_atoms):
                return None
            hydroxy_nitrogens.append(nitrogen)
            hydroxy_oxygens[nitrogen] = oxygen
    if len(hydroxy_nitrogens) != 1:
        return None
    hydroxy_n = hydroxy_nitrogens[0]
    other_n = next(n for n in nitrogens if n != hydroxy_n)
    core_atoms = {carbonyl, carbonyl_oxygen, *nitrogens, hydroxy_oxygens[hydroxy_n]}
    n_ligands = _urea_n_ligand_names(mol, component_atoms, other_n, core_atoms, branch_namer)
    n_prime_ligands = _urea_n_ligand_names(mol, component_atoms, hydroxy_n, core_atoms, branch_namer)
    if n_ligands is None or n_prime_ligands is None:
        return None
    represented = set(core_atoms)
    for ligand_atoms, _name in n_ligands + n_prime_ligands:
        represented.update(ligand_atoms)
    if represented != component_atoms:
        return None
    prefixes = [f"N-{format_multiplier(name, 1)}" for _atoms, name in n_ligands]
    prefixes.extend(f"N'-{format_multiplier(name, 1)}" for _atoms, name in n_prime_ligands)
    prefixes.append("N'-hydroxy")
    name = f"{'-'.join(prefixes)}urea"
    bindings = []
    for ligand_atoms, ligand_name in n_ligands:
        bindings.append(
            NameAtomBinding(
                stage="shortcut",
                role="urea_n_ligand",
                term=ligand_name,
                atom_ids=set(ligand_atoms),
                bond_ids=bond_ids_within(mol, set(ligand_atoms)),
                locants=("N",),
            )
        )
    for ligand_atoms, ligand_name in n_prime_ligands:
        bindings.append(
            NameAtomBinding(
                stage="shortcut",
                role="urea_n_prime_ligand",
                term=ligand_name,
                atom_ids=set(ligand_atoms),
                bond_ids=bond_ids_within(mol, set(ligand_atoms)),
                locants=("N'",),
            )
        )
    hydroxy_atoms = {hydroxy_n, hydroxy_oxygens[hydroxy_n]}
    bindings.extend(
        [
            NameAtomBinding(
                stage="shortcut",
                role="hydroxyurea_hydroxy",
                term="hydroxy",
                atom_ids=hydroxy_atoms,
                bond_ids=bond_ids_within(mol, hydroxy_atoms),
                locants=("N'",),
            ),
            NameAtomBinding(
                stage="shortcut",
                role="urea_core",
                term="urea",
                atom_ids={carbonyl, carbonyl_oxygen, *nitrogens},
                bond_ids=bond_ids_within(mol, {carbonyl, carbonyl_oxygen, *nitrogens}),
            ),
        ]
    )
    return _component_name_result(mol, component_atoms, name, "hydroxyurea_parent", bindings=tuple(bindings))


def sulfamic_acid_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name sulfamic acid and its N-substituted derivatives.

    A sulfonic sulfur bonded to nitrogen rather than carbon has no carbon
    skeleton to hang ``…sulfonic acid`` on, so the acid used to be demoted to a
    ``hydroxysulfonyl`` prefix and some weaker group became the suffix.
    ``H2N-SO3H`` is the retained functional parent, and its nitrogen carries the
    substituents.
    """

    # A ring nitrogen keeps its ring as the parent -- 1H-imidazole-1-sulfonic
    # acid is not a sulfamic acid whose ring has been dissolved into prefixes.
    cyclic_atoms = get_cyclic_atoms(mol)
    centers = []
    for idx in component_atoms:
        atom = mol.atoms[idx]
        if atom.symbol != "S" or atom.charge != 0:
            continue
        neighbors = [n for n in mol.get_neighbors(idx) if n in component_atoms]
        oxygens = [n for n in neighbors if mol.atoms[n].symbol == "O"]
        nitrogens = [n for n in neighbors if mol.atoms[n].symbol == "N"]
        if len(neighbors) != 4 or len(oxygens) != 3 or len(nitrogens) != 1:
            continue
        if nitrogens[0] in cyclic_atoms:
            continue
        double_o = [o for o in oxygens if (bond := mol.get_bond(idx, o)) is not None and bond.order == 2]
        single_o = [o for o in oxygens if o not in double_o]
        if len(double_o) != 2 or len(single_o) != 1:
            continue
        hydroxyl = single_o[0]
        if mol.atoms[hydroxyl].charge != 0 or mol.degree(hydroxyl) != 1:
            continue
        centers.append((idx, nitrogens[0], oxygens))
    if len(centers) != 1:
        return None
    sulfur, nitrogen, oxygens = centers[0]
    if mol.atoms[nitrogen].charge != 0:
        return None

    core_atoms = {sulfur, nitrogen, *oxygens}
    ligands: list[tuple[set[int], str]] = []
    for root in mol.get_neighbors(nitrogen):
        if root in core_atoms or root not in component_atoms or mol.atoms[root].symbol == "H":
            continue
        if branch_namer is None:
            return None
        name = branch_namer(mol, root, (set(mol.atoms) - component_atoms) | core_atoms, upstream_atom=nitrogen)
        if isinstance(name, tuple):
            name = name[0]
        if not name:
            return None
        ligand_atoms = component_atoms_until_blocked(mol, component_atoms, root, core_atoms)
        if not ligand_atoms:
            return None
        ligands.append((set(ligand_atoms), strip_outer_parentheses(name)))

    represented = set(core_atoms)
    for ligand_atoms, _name in ligands:
        represented.update(ligand_atoms)
    if represented != component_atoms:
        return None

    prefix = format_center_ligands([name for _atoms, name in ligands], sort_key=substituent_sort_key) if ligands else ""
    name = f"{prefix}sulfamic acid"
    bindings = [
        NameAtomBinding(
            stage="shortcut",
            role="sulfamic_acid_core",
            term="sulfamic acid",
            atom_ids=set(core_atoms),
            bond_ids=bond_ids_within(mol, set(core_atoms)),
        )
    ]
    bindings.extend(
        NameAtomBinding(
            stage="shortcut",
            role="sulfamic_acid_n_ligand",
            term=ligand_name,
            atom_ids=set(ligand_atoms),
            bond_ids=bond_ids_within(mol, set(ligand_atoms) | {nitrogen}),
            locants=("N",),
        )
        for ligand_atoms, ligand_name in ligands
    )
    return _component_name_result(mol, component_atoms, name, "sulfamic_acid", bindings=tuple(bindings))


def azinic_acid_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name azinic acid derivatives, ``HN(=O)OH`` substituted at nitrogen.

    The nitrogen carries an oxido and a hydroxy oxygen, which distinguishes it
    from a nitro group -- the two differ by a hydrogen.  Its remaining bond is
    either single, giving ``N-phenylazinic acid``, or double, giving the
    ylidene form.
    """

    centers = []
    for idx in component_atoms:
        atom = mol.atoms[idx]
        if atom.symbol != "N" or atom.charge != 1:
            continue
        neighbors = [n for n in mol.get_neighbors(idx) if n in component_atoms]
        oxygens = [n for n in neighbors if mol.atoms[n].symbol == "O"]
        others = [n for n in neighbors if n not in oxygens]
        if len(oxygens) != 2 or len(others) != 1:
            continue
        oxido = [o for o in oxygens if mol.atoms[o].charge == -1 and mol.degree(o) == 1]
        hydroxy = [
            o for o in oxygens if mol.atoms[o].charge == 0 and mol.degree(o) == 1 and mol.atoms[o].total_h_count > 0
        ]
        if len(oxido) != 1 or len(hydroxy) != 1:
            continue
        centers.append((idx, others[0], oxygens))
    if len(centers) != 1:
        return None
    nitrogen, ligand_root, oxygens = centers[0]
    bond = mol.get_bond(nitrogen, ligand_root)
    if bond is None or bond.order not in {1, 2}:
        return None
    if branch_namer is None:
        return None

    core_atoms = {nitrogen, *oxygens}
    ligand_name = branch_namer(
        mol, ligand_root, (set(mol.atoms) - component_atoms) | core_atoms, upstream_atom=nitrogen
    )
    if isinstance(ligand_name, tuple):
        ligand_name = ligand_name[0]
    if not ligand_name:
        return None
    ligand_atoms = component_atoms_until_blocked(mol, component_atoms, ligand_root, core_atoms)
    if not ligand_atoms or set(ligand_atoms) | core_atoms != component_atoms:
        return None

    ligand_name = strip_outer_parentheses(ligand_name)
    if bond.order == 2:
        name = f"{format_multiplier(ligand_name, 1, safe_enclose=True)}azinic acid"
    else:
        name = f"N-{format_multiplier(ligand_name, 1)}azinic acid"
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="azinic_acid_core",
            term="azinic acid",
            atom_ids=set(core_atoms),
            bond_ids=bond_ids_within(mol, set(core_atoms)),
            charge_atom_ids={a for a in core_atoms if mol.atoms[a].charge},
        ),
        NameAtomBinding(
            stage="shortcut",
            role="azinic_acid_ligand",
            term=ligand_name,
            atom_ids=set(ligand_atoms),
            bond_ids=bond_ids_within(mol, set(ligand_atoms) | {nitrogen}),
            locants=("N",),
        ),
    )
    return _component_name_result(mol, component_atoms, name, "azinic_acid", bindings=bindings)


def _urea_n_ligand_names(
    mol: Molecule,
    component_atoms: set[int],
    nitrogen: int,
    core_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None,
) -> list[tuple[set[int], str]] | None:
    ligands = []
    for root in mol.get_neighbors(nitrogen):
        if root in core_atoms:
            continue
        if root not in component_atoms or mol.atoms[root].symbol == "H":
            continue
        if not mol.atoms[root].is_carbon:
            return None
        ligand_atoms = component_atoms_until_blocked(mol, component_atoms, root, core_atoms)
        if not ligand_atoms:
            return None
        if any(not mol.atoms[atom_idx].is_carbon for atom_idx in ligand_atoms):
            return None
        if any(
            (bond := mol.get_bond(atom_idx, neighbor)) is not None and bond.order != 1
            for atom_idx in ligand_atoms
            for neighbor in mol.get_neighbors(atom_idx)
            if neighbor in ligand_atoms and atom_idx < neighbor
        ):
            return None
        name = ""
        if branch_namer is not None:
            name = branch_namer(mol, root, set(mol.atoms) - component_atoms | core_atoms, upstream_atom=nitrogen)
            if isinstance(name, tuple):
                name = name[0]
            name = strip_outer_parentheses(name)
        if not name:
            name = _alkyl_ligand_name(mol, component_atoms, root, nitrogen)
        if not name:
            return None
        ligands.append((ligand_atoms, name))
    return sorted(ligands, key=lambda item: item[1])


def oxoacid_parent_result(mol: Molecule, component_atoms: set[int]) -> SpecialComponentName | None:
    """Match functional parent hydrides with central-oxo role bindings."""

    roles = central_oxo_roles(mol, component_atoms)
    if len(roles) != 1:
        return None
    role = roles[0]
    if role.has_organic_ester() or role.has_peroxy():
        return None
    if {role.central, *role.oxygen_atoms} != component_atoms:
        return None
    # NOTE: a mixed hydroxy/oxido sulfurous/selenous-acid-type anion centre
    # CAN genuinely be a stereocentre (confirmed: mol.atoms[role.central].stereo
    # is perceived for e.g. O=[S@](O)[O-]), and this fixed spec name has no
    # machinery to carry that descriptor -- matching the same gap already
    # fixed in the sibling oxoacid_ester_result. While formal charge on this
    # anion shape is now preserved via _oxoacid_ester_suffix (e.g. "hydrogen
    # sulfite"), deferring here (returning None) still produces NO name at all
    # because the general pipeline has no other mechanism for this shape.
    # Left as a documented, confirmed-but-deferred stereo finding.
    spec = _matching_oxoacid_spec_for_role(mol, role)
    if spec is None:
        return None
    if any(mol.atoms[idx].isotope is not None for idx in component_atoms):
        labelled = ", ".join(
            f"{idx}:{mol.atoms[idx].isotope}{mol.atoms[idx].symbol}"
            for idx in sorted(component_atoms)
            if mol.atoms[idx].isotope is not None
        )
        raise UnnamedAtomError(f"Isotopic labels are not supported for oxoacid parent {spec['name']!r}: {labelled}")
    if role.has_anion() and spec.get("ester_suffix"):
        name = _oxoacid_ester_suffix(spec, role)
    else:
        name = spec["name"]
    bindings = _central_oxo_role_bindings(mol, role, name, "oxoacid_parent")
    return _component_name_result(mol, component_atoms, name, "oxoacid_parent", bindings=bindings)


def oxoacid_ester_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name organic esters with separate modifier and central-oxo suffix bindings."""

    matches = []
    for role in central_oxo_roles(mol, component_atoms):
        if mol.atoms[role.central].stereo or mol.atoms[role.central].raw_stereo:
            # A configured centre (e.g. an unsymmetric phosphate/phosphonate
            # diester with two different alkoxy ligands) needs a descriptor
            # this fixed spec name has no machinery to carry.
            continue
        spec = _matching_oxoacid_spec_for_role(mol, role)
        template = oxoacid_role_template(mol, role)
        if template is not None and template.kind == OxoacidTemplateKind.UNSUPPORTED:
            continue
        if role.has_peroxy():
            if template is None or template.kind != OxoacidTemplateKind.ESTER_SUFFIX:
                continue
            rendered = _peroxy_oxoacid_ester_result(mol, component_atoms, role, template.suffix, branch_namer)
            if rendered is not None:
                matches.append(rendered)
            continue
        ester_ligands = [ligand for ligand in role.ligands if ligand.role == OxoLigandRole.ALKOXY]
        if not ester_ligands or any(ligand.attachment_atom is None for ligand in ester_ligands):
            continue
        if spec is None or not spec.get("ester_suffix"):
            continue
        oxoacid_atoms = {role.central, *role.oxygen_atoms}
        ester_groups: list[tuple[str, set[int]]] = []
        covered: set[int] = set()
        for ligand in ester_ligands:
            ligand_atoms = component_atoms_until_blocked(mol, component_atoms, ligand.attachment_atom, oxoacid_atoms)
            if not ligand_atoms or ligand_atoms & covered:
                break
            ester_name = _ester_modifier_name(
                mol, component_atoms, ligand.attachment_atom, ligand.oxygen, oxoacid_atoms, branch_namer
            )
            if not ester_name:
                break
            ester_groups.append((ester_name, ligand_atoms))
            covered |= ligand_atoms
        if len(ester_groups) != len(ester_ligands) or covered | oxoacid_atoms != component_atoms:
            continue
        suffix = _oxoacid_ester_suffix_from_template_or_spec(mol, spec, role)
        if not suffix:
            continue
        # P-65.6.3.3: several ester groups are cited alphabetically, identical ones multiplied.
        ester_name = _ester_modifier_phrase([name for name, _ in ester_groups])
        stereo_bindings = _center_stereo_bindings(mol, role.central)
        stereo = f"({stereo_bindings[0].term})-" if stereo_bindings else ""
        name = f"{ester_name} {stereo}{suffix}"
        bindings = (
            *stereo_bindings,
            *(
                NameAtomBinding(
                    stage="shortcut",
                    role="oxoacid_ester_modifier",
                    term=group_name,
                    atom_ids=group_atoms,
                    bond_ids=bond_ids_within(mol, group_atoms),
                    charge_atom_ids=charged_atoms(mol, group_atoms),
                )
                for group_name, group_atoms in ester_groups
            ),
            *_central_oxo_role_bindings(mol, role, suffix, "oxoacid_ester_suffix"),
        )
        matches.append(_component_name_result(mol, component_atoms, name, "oxoacid_ester", bindings=bindings))
    return matches[0] if len(matches) == 1 else None


def _peroxy_oxoacid_ester_result(
    mol: Molecule,
    component_atoms: set[int],
    role: CentralOxoRole,
    suffix: str,
    branch_namer: RecursiveSubgraphNamer | None,
) -> SpecialComponentName | None:
    peroxy_ligands = [ligand for ligand in role.ligands if ligand.role == OxoLigandRole.PEROXY]
    if len(peroxy_ligands) != 1 or not suffix:
        return None
    ligand = peroxy_ligands[0]
    if ligand.attachment_atom is None:
        return None
    distal_oxygen = ligand.attachment_atom
    modifier_roots = [
        neighbor
        for neighbor in mol.get_neighbors(distal_oxygen)
        if neighbor in component_atoms and neighbor not in {role.central, ligand.oxygen}
    ]
    if len(modifier_roots) != 1:
        return None
    oxoacid_atoms = {role.central, *role.oxygen_atoms, distal_oxygen}
    modifier_atoms = component_atoms_until_blocked(mol, component_atoms, modifier_roots[0], oxoacid_atoms)
    if not modifier_atoms or modifier_atoms | oxoacid_atoms != component_atoms:
        return None
    modifier = _ester_modifier_name(
        mol,
        component_atoms,
        modifier_roots[0],
        distal_oxygen,
        oxoacid_atoms,
        branch_namer,
    )
    if not modifier:
        return None
    name = f"{modifier} {suffix}"
    peroxy_atoms = {ligand.oxygen, distal_oxygen}
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="oxoacid_ester_modifier",
            term=modifier,
            atom_ids=modifier_atoms,
            bond_ids=bond_ids_within(mol, modifier_atoms),
            charge_atom_ids=charged_atoms(mol, modifier_atoms),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="peroxy_bridge",
            term="peroxy",
            atom_ids=peroxy_atoms,
            bond_ids=bond_ids_within(mol, peroxy_atoms),
        ),
        *_central_oxo_role_bindings(mol, role, suffix, "oxoacid_ester_suffix"),
    )
    return _component_name_result(mol, component_atoms, name, "oxoacid_ester", bindings=bindings)


def _central_oxo_role_bindings(
    mol: Molecule,
    role: CentralOxoRole,
    term: str,
    parent_role: str,
) -> tuple[NameAtomBinding, ...]:
    """Return graph-role bindings for a central oxoacid parent or suffix."""

    oxygen_atoms = set(role.oxygen_atoms)
    core_atoms = {role.central, *oxygen_atoms}
    bindings: list[NameAtomBinding] = [
        NameAtomBinding(
            stage="shortcut",
            role=parent_role,
            term=term,
            atom_ids=core_atoms,
            bond_ids=bond_ids_within(mol, core_atoms),
            charge_atom_ids=charged_atoms(mol, core_atoms),
        )
    ]
    for ligand in role.ligands:
        ligand_atoms = {role.central, ligand.oxygen}
        if ligand.attachment_atom is not None:
            ligand_atoms.add(ligand.attachment_atom)
        bindings.append(
            NameAtomBinding(
                stage="shortcut",
                role=f"oxoacid_ligand_{ligand.role.value}",
                term=f"oxoacid_ligand_{ligand.role.value}",
                atom_ids=ligand_atoms,
                bond_ids=bond_ids_within(mol, ligand_atoms),
                charge_atom_ids={ligand.oxygen} if mol.atoms[ligand.oxygen].charge else set(),
            )
        )
    return tuple(bindings)


def _oxoacid_ester_suffix_from_template_or_spec(mol: Molecule, spec: dict, role: CentralOxoRole) -> str:
    template = oxoacid_role_template(mol, role)
    if template is not None and template.kind == OxoacidTemplateKind.ESTER_SUFFIX:
        if template.suffix:
            return template.suffix
        return spec.get("ester_suffix", "")
    return _oxoacid_ester_suffix(spec, role)


def _oxoacid_ester_suffix(spec: dict, role: CentralOxoRole) -> str:
    """Return an ester suffix that preserves remaining acid/anion oxygen roles."""

    base = spec["ester_suffix"]
    hydroxy_count = role.count(OxoLigandRole.HYDROXY)
    if hydroxy_count == 0 or "charge" in spec:
        return base
    hydrogen = "hydrogen" if hydroxy_count == 1 else f"{multipliers.basic(hydroxy_count)}hydrogen"
    return f"{hydrogen} {base}"


def _ester_modifier_phrase(names: list[str]) -> str:
    """``ethyl dimethyl``: ester modifiers cited alphabetically, identical ones multiplied, space-separated."""

    counts = count_names(names)
    words = []
    for name in sorted(counts, key=substituent_sort_key):
        count = counts[name]
        if count == 1:
            words.append(name)
        else:
            words.append(format_multiplier(name, count))
    return " ".join(words)


def _ester_modifier_name(
    mol: Molecule,
    component_atoms: set[int],
    root: int,
    ester_oxygen: int,
    acid_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None,
) -> str:
    if branch_namer is not None:
        name = branch_namer(mol, root, set(mol.atoms) - component_atoms | acid_atoms, upstream_atom=ester_oxygen)
        if isinstance(name, tuple):
            name = name[0]
        if name:
            return strip_outer_parentheses(name)
    return _alkyl_ligand_name(mol, component_atoms, root, ester_oxygen)


def _matching_oxoacid_spec(central_symbol: str, single_o: int, double_o: int, charge: int) -> dict | None:
    for spec in RULES.components.replacement_parent_oxoacid_specs:
        if spec["central"] != central_symbol:
            continue
        if int(spec["single_o"]) != single_o or int(spec["double_o"]) != double_o:
            continue
        if "charge" in spec and int(spec["charge"]) != charge:
            continue
        return spec
    return None


def _matching_oxoacid_spec_for_role(mol: Molecule, role: CentralOxoRole) -> dict | None:
    central = mol.atoms[role.central]
    if central.total_h_count:
        # HP(OR)3 is a lambda4-phosphane and HP(=O)(OH)2 phosphonic acid, not oxoacid derivatives.
        return None
    single_o, double_o = role.spec_counts()
    return _matching_oxoacid_spec(role.central_symbol, single_o, double_o, mol.atoms[role.central].charge)


def organophosphinic_acid_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name R(H)P(=O)(OH) and R(R')P(=O)(OH) phosphinic acids and their esters.

    P-67.1.1.2: phosphinic acid's parent H2P(=O)(OH) is substituted at the
    central phosphorus's remaining hydrogens by one or two organyl groups --
    (C2H5)2P(=O)(OH) is diethylphosphinic acid, not P,P-diethyl... or
    ethyl(ethyl).... Two DIFFERENT substituents are cited as
    methyl(phenyl)phosphinic acid (P-16.5.1.3.1): the second and later ones
    parenthesised, first one bare, no P-locants either way -- exactly the
    citation order/enclosure format_center_ligands already implements
    elsewhere. Esters (P-67.1.3.2) replace the single acid oxygen with an
    O-organyl group and are named the same way phosphonate esters are: the
    O-bound group as a leading separate word, e.g. methyl diethylphosphinate.
    """

    phosphorus = [idx for idx in component_atoms if mol.atoms[idx].symbol == "P"]
    if len(phosphorus) != 1:
        return None
    central = phosphorus[0]
    if central in get_cyclic_atoms(mol):
        return None
    if mol.atoms[central].charge or mol.atoms[central].stereo or mol.atoms[central].raw_stereo:
        return None
    # Phosphinic acid only names the component when nothing outranks it; an
    # amide or a more senior acid keeps the parent and leaves phosphorus a prefix.
    if any(
        group.is_principal_candidate and group.attachment_carbon in component_atoms
        for group in perceive_groups(mol)
        if not (set(group.atoms_involved) | {group.attachment_carbon}) & {central}
    ):
        return None
    double_oxygen = []
    hydroxy_oxygen = []
    ester_oxygen = []
    carbon_roots = []
    for neighbor in mol.get_neighbors(central):
        if neighbor not in component_atoms:
            return None
        symbol = mol.atoms[neighbor].symbol
        bond = mol.get_bond(central, neighbor)
        charge = mol.atoms[neighbor].charge
        if symbol == "O" and bond and bond.order == 2:
            double_oxygen.append(neighbor)
        elif symbol == "O" and bond and bond.order == 1 and charge == 0 and mol.degree(neighbor) == 1:
            hydroxy_oxygen.append(neighbor)
        elif symbol == "O" and bond and bond.order == 1 and charge == 0 and mol.degree(neighbor) == 2:
            ester_oxygen.append(neighbor)
        elif symbol == "C" and bond and bond.order == 1:
            carbon_roots.append(neighbor)
        else:
            return None
    if len(double_oxygen) != 1 or len(carbon_roots) not in (1, 2):
        return None
    if len(hydroxy_oxygen) + len(ester_oxygen) != 1:
        return None
    expected_h = 2 - len(carbon_roots)
    if (mol.atoms[central].total_h_count or mol.atoms[central].explicit_h_count) != expected_h:
        return None

    acid_atoms = {central, *double_oxygen, *hydroxy_oxygen, *ester_oxygen}
    ligand_names = []
    ligand_atoms: set[int] = set()
    for root in carbon_roots:
        ligand = _phosphorus_ligand_name(mol, component_atoms, root, central, acid_atoms, branch_namer)
        if not ligand:
            return None
        ligand_names.append(ligand)
        ligand_atoms |= _carbon_ligand_atoms(mol, component_atoms, root, central) or subgraph_component(
            mol, root, (set(mol.atoms) - component_atoms) | {central}
        )
    ligand_prefix = format_center_ligands(ligand_names, sort_key=substituent_sort_key)

    modifier_atoms: set[int] = set()
    modifier_binding = None
    if ester_oxygen:
        [oxygen] = ester_oxygen
        ester_root = next((n for n in mol.get_neighbors(oxygen) if n != central), None)
        if ester_root is None:
            return None
        modifier = _ester_modifier_name(mol, component_atoms, ester_root, oxygen, acid_atoms, branch_namer)
        if not modifier:
            return None
        modifier_atoms = {oxygen} | (
            _carbon_ligand_atoms(mol, component_atoms, ester_root, oxygen)
            or subgraph_component(mol, ester_root, (set(mol.atoms) - component_atoms) | {oxygen})
        )
        modifier_binding = NameAtomBinding(
            stage="shortcut",
            role="organophosphinic_ester_modifier",
            term=modifier,
            atom_ids=modifier_atoms,
            bond_ids=bond_ids_within(mol, modifier_atoms),
        )
        core_term = "phosphinate"
        name = f"{modifier} {ligand_prefix}phosphinate"
    else:
        core_term = "phosphinic acid"
        name = f"{ligand_prefix}phosphinic acid"

    core_atoms = {central, *double_oxygen, *hydroxy_oxygen}
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="organophosphinic_ligand",
            term=ligand_prefix,
            atom_ids=ligand_atoms,
            bond_ids=bond_ids_within(mol, ligand_atoms),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="organophosphinic_acid_core",
            term=core_term,
            atom_ids=core_atoms,
            bond_ids=bond_ids_within(mol, core_atoms),
        ),
        *((modifier_binding,) if modifier_binding is not None else ()),
    )
    return _component_name_result(mol, component_atoms, name, "organophosphinic_acid", bindings=bindings)


def organophosphonic_acid_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name R-P(=O)(OH)2 phosphonic acids and their esters.

    Phosphonic acid is a functional parent, so the carbon ligand is a prefix on
    it -- phenylphosphonic acid, dimethyl phenylphosphonate -- rather than the
    acid being a suffix on a carbon parent.
    """

    phosphorus = [idx for idx in component_atoms if mol.atoms[idx].symbol == "P"]
    if len(phosphorus) != 1:
        return None
    central = phosphorus[0]
    if mol.atoms[central].total_h_count:
        return None
    # A cyclic phosphonate is a ring parent; naming it here would open the ring.
    if central in get_cyclic_atoms(mol):
        return None
    # A configured phosphorus needs a descriptor this spelling cannot carry.
    if mol.atoms[central].stereo or mol.atoms[central].raw_stereo:
        return None
    # Phosphonic acid only names the component when nothing outranks it; an
    # amide or an acid keeps the parent and leaves the phosphorus a prefix.
    if any(
        group.is_principal_candidate and group.attachment_carbon in component_atoms
        for group in perceive_groups(mol)
        if not (set(group.atoms_involved) | {group.attachment_carbon}) & {central}
    ):
        return None
    double_oxygen = []
    hydroxy_oxygen = []
    ester_oxygen = []
    carbon_roots = []
    for neighbor in mol.get_neighbors(central):
        if neighbor not in component_atoms:
            return None
        symbol = mol.atoms[neighbor].symbol
        bond = mol.get_bond(central, neighbor)
        charge = mol.atoms[neighbor].charge
        if symbol == "O" and bond and bond.order == 2:
            double_oxygen.append(neighbor)
        elif symbol == "O" and bond and bond.order == 1 and charge == -1 and mol.degree(neighbor) == 1:
            # A charge-separated P(+)-O(-) is the same centre as P=O.
            double_oxygen.append(neighbor)
        elif symbol == "O" and bond and bond.order == 1 and charge == 0 and mol.degree(neighbor) == 1:
            hydroxy_oxygen.append(neighbor)
        elif symbol == "O" and bond and bond.order == 1 and charge == 0 and mol.degree(neighbor) == 2:
            ester_oxygen.append(neighbor)
        elif symbol == "C" and bond and bond.order == 1:
            carbon_roots.append(neighbor)
        else:
            return None
    if len(double_oxygen) != 1 or len(carbon_roots) != 1:
        return None
    if len(hydroxy_oxygen) + len(ester_oxygen) != 2:
        return None
    charge = mol.atoms[central].charge
    if charge and not (charge == 1 and any(mol.atoms[o].charge == -1 for o in double_oxygen)):
        return None

    acid_atoms = {central, *double_oxygen, *hydroxy_oxygen, *ester_oxygen}
    ligand = _phosphorus_ligand_name(mol, component_atoms, carbon_roots[0], central, acid_atoms, branch_namer)
    if not ligand:
        return None
    modifiers = []
    modifier_bindings = []
    for oxygen in ester_oxygen:
        root = next((n for n in mol.get_neighbors(oxygen) if n != central), None)
        if root is None:
            return None
        modifier = _ester_modifier_name(mol, component_atoms, root, oxygen, acid_atoms, branch_namer)
        if not modifier:
            return None
        modifiers.append(modifier)
        modifier_atoms = {oxygen} | (
            _carbon_ligand_atoms(mol, component_atoms, root, oxygen)
            or subgraph_component(mol, root, (set(mol.atoms) - component_atoms) | {oxygen})
        )
        modifier_bindings.append(
            NameAtomBinding(
                stage="shortcut",
                role="organophosphonic_ester_modifier",
                term=modifier,
                atom_ids=modifier_atoms,
                bond_ids=bond_ids_within(mol, modifier_atoms),
            )
        )

    ligand_atoms = _carbon_ligand_atoms(mol, component_atoms, carbon_roots[0], central) or (
        subgraph_component(mol, carbon_roots[0], (set(mol.atoms) - component_atoms) | {central})
    )
    if not modifiers:
        name = f"{ligand}phosphonic acid"
        core_term = "phosphonic acid"
    else:
        counts: dict[str, int] = {}
        for modifier in modifiers:
            counts[modifier] = counts.get(modifier, 0) + 1
        words = [
            format_multiplier(modifier, count, safe_enclose=True) if count > 1 else modifier
            for modifier, count in sorted(counts.items())
        ]
        if hydroxy_oxygen:
            words.append(
                "hydrogen" if len(hydroxy_oxygen) == 1 else f"{multipliers.basic(len(hydroxy_oxygen))}hydrogen"
            )
        core_term = "phosphonate"
        name = f"{' '.join(words)} {ligand}phosphonate"
    core_atoms = {central, *double_oxygen, *hydroxy_oxygen}
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="organophosphonic_ligand",
            term=ligand,
            atom_ids=set(ligand_atoms),
            bond_ids=bond_ids_within(mol, set(ligand_atoms)),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="organophosphonic_acid_core",
            term=core_term,
            atom_ids=core_atoms,
            bond_ids=bond_ids_within(mol, core_atoms),
        ),
        *modifier_bindings,
    )
    return _component_name_result(mol, component_atoms, name, "organophosphonic_acid", bindings=bindings)


def organoboronic_acid_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """P-67.1.1.1: R-B(OH)2 is a boronic acid and R2B-OH a borinic acid, the carbon a prefix."""

    borons = [idx for idx in component_atoms if mol.atoms[idx].symbol == "B"]
    if len(borons) != 1:
        return None
    central = borons[0]
    if mol.atoms[central].charge or mol.atoms[central].total_h_count or central in get_cyclic_atoms(mol):
        return None
    if any(
        group.is_principal_candidate and group.attachment_carbon in component_atoms
        for group in perceive_groups(mol)
        if not (set(group.atoms_involved) | {group.attachment_carbon}) & {central}
    ):
        return None
    hydroxy_oxygen = []
    carbon_roots = []
    for neighbor in mol.get_neighbors(central):
        if neighbor not in component_atoms:
            return None
        atom = mol.atoms[neighbor]
        bond = mol.get_bond(central, neighbor)
        if bond is None or bond.order != 1:
            return None
        if atom.symbol == "O" and atom.charge == 0 and mol.degree(neighbor) == 1:
            hydroxy_oxygen.append(neighbor)
        elif atom.is_carbon:
            carbon_roots.append(neighbor)
        else:
            return None
    if (len(hydroxy_oxygen), len(carbon_roots)) not in {(2, 1), (1, 2)}:
        return None
    acid_atoms = {central, *hydroxy_oxygen}
    ligands = []
    ligand_atoms: set[int] = set()
    for root in carbon_roots:
        ligand = _phosphorus_ligand_name(mol, component_atoms, root, central, acid_atoms, branch_namer)
        if not ligand:
            return None
        ligands.append(ligand)
        ligand_atoms |= _carbon_ligand_atoms(mol, component_atoms, root, central) or subgraph_component(
            mol, root, (set(mol.atoms) - component_atoms) | {central}
        )
    word = "boronic acid" if len(carbon_roots) == 1 else "borinic acid"
    ligand_prefix = format_center_ligands(ligands, sort_key=substituent_sort_key)
    name = f"{ligand_prefix}{word}"
    bindings = (
        NameAtomBinding(
            stage="shortcut",
            role="organoboronic_ligand",
            term=ligand_prefix,
            atom_ids=set(ligand_atoms),
            bond_ids=bond_ids_within(mol, set(ligand_atoms)),
        ),
        NameAtomBinding(
            stage="shortcut",
            role="organoboronic_acid_core",
            term=word,
            atom_ids=acid_atoms,
            bond_ids=bond_ids_within(mol, acid_atoms),
        ),
    )
    return _component_name_result(mol, component_atoms, name, "organoboronic_acid", bindings=bindings)


def _phosphorus_ligand_name(
    mol: Molecule,
    component_atoms: set[int],
    root: int,
    central: int,
    acid_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None,
) -> str:
    """Name the carbon ligand of a phosphorus functional parent."""

    alkyl = _alkyl_ligand_name(mol, component_atoms, root, central)
    if alkyl:
        return alkyl
    if branch_namer is None:
        return ""
    name = branch_namer(mol, root, (set(mol.atoms) - component_atoms) | acid_atoms, upstream_atom=central)
    if isinstance(name, tuple):
        name = name[0]
    return strip_outer_parentheses(name) if name else ""


def sulfoxide_parent_result(mol: Molecule, component_atoms: set[int]) -> SpecialComponentName | None:
    """Name simple dialkyl sulfoxides with ligand/core/stereo bindings."""

    sulfurs = [idx for idx in component_atoms if mol.atoms[idx].symbol == "S"]
    if len(sulfurs) != 1:
        return None
    central = sulfurs[0]
    oxygens = []
    carbon_roots = []
    for neighbor in mol.get_neighbors(central):
        if neighbor not in component_atoms:
            return None
        symbol = mol.atoms[neighbor].symbol
        bond = mol.get_bond(central, neighbor)
        if symbol == "O" and bond and (bond.order == 2 or mol.atoms[neighbor].charge == -1):
            oxygens.append(neighbor)
        elif symbol == "C" and bond and bond.order == 1:
            carbon_roots.append(neighbor)
        else:
            return None
    if len(oxygens) != 1 or len(carbon_roots) != 2:
        return None
    left_atoms = _carbon_ligand_atoms(mol, component_atoms, carbon_roots[0], central)
    right_atoms = _carbon_ligand_atoms(mol, component_atoms, carbon_roots[1], central)
    if not left_atoms or not right_atoms or left_atoms & right_atoms:
        return None
    ligands = [_alkyl_ligand_name(mol, component_atoms, root, central) for root in carbon_roots]
    if any(not ligand for ligand in ligands):
        return None
    stereo = f"({mol.atoms[central].stereo})-" if mol.atoms[central].stereo else ""
    if ligands[0] == ligands[1]:
        name = f"{stereo}{multipliers.basic(2)}{ligands[0]} sulfoxide"
        ligand_bindings = (
            NameAtomBinding(
                stage="shortcut",
                role="sulfoxide_ligand",
                term=ligands[0],
                atom_ids=left_atoms | right_atoms,
                bond_ids=bond_ids_within(mol, left_atoms | right_atoms),
            ),
        )
    else:
        ordered = sorted(zip(ligands, (left_atoms, right_atoms), strict=True), key=lambda item: item[0])
        name = f"{stereo}{' '.join(ligand for ligand, _atoms in ordered)} sulfoxide"
        ligand_bindings = tuple(
            NameAtomBinding(
                stage="shortcut",
                role="sulfoxide_ligand",
                term=ligand,
                atom_ids=set(atoms),
                bond_ids=bond_ids_within(mol, set(atoms)),
            )
            for ligand, atoms in ordered
        )
    core_atoms = {central, *oxygens}
    core_binding = NameAtomBinding(
        stage="shortcut",
        role="sulfoxide_core",
        term="sulfoxide",
        atom_ids=core_atoms,
        bond_ids=bond_ids_within(mol, core_atoms),
        charge_atom_ids=charged_atoms(mol, core_atoms),
    )
    return _component_name_result(
        mol, component_atoms, name, "sulfoxide_parent", bindings=ligand_bindings + (core_binding,)
    )


def _carbon_ligand_atoms(mol: Molecule, component_atoms: set[int], root: int, central: int) -> set[int]:
    atoms = set()
    queue = [root]
    while queue:
        atom_idx = queue.pop(0)
        if atom_idx in atoms:
            continue
        if atom_idx not in component_atoms or mol.atoms[atom_idx].symbol != "C":
            return set()
        atoms.add(atom_idx)
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor == central:
                continue
            if neighbor in component_atoms:
                queue.append(neighbor)
    return atoms


def _alkyl_ligand_name(mol: Molecule, component_atoms: set[int], root: int, central: int) -> str:
    carbon_atoms = _carbon_ligand_atoms(mol, component_atoms, root, central)
    if not carbon_atoms:
        return ""
    for atom_idx in carbon_atoms:
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor in component_atoms and neighbor != central:
                bond = mol.get_bond(atom_idx, neighbor)
                if bond is None or bond.order != 1:
                    return ""
    if any(
        neighbor in component_atoms and neighbor != central and mol.atoms[neighbor].symbol != "C"
        for atom_idx in carbon_atoms
        for neighbor in mol.get_neighbors(atom_idx)
    ):
        return ""
    carbon_degrees = {
        atom_idx: sum(1 for neighbor in mol.get_neighbors(atom_idx) if neighbor in carbon_atoms)
        for atom_idx in carbon_atoms
    }
    if not _is_acyclic_carbon_tree(carbon_degrees):
        return ""
    return _systematic_alkyl_ligand_name(mol, carbon_atoms, root)


def _is_acyclic_carbon_tree(carbon_degrees: dict[int, int]) -> bool:
    """Return true for an acyclic alkyl ligand skeleton."""

    if not carbon_degrees:
        return False
    edge_count = sum(carbon_degrees.values()) // 2
    return edge_count == len(carbon_degrees) - 1


def _systematic_alkyl_ligand_name(mol: Molecule, carbon_atoms: set[int], root: int) -> str:
    """Name a rooted acyclic alkyl ligand by parent path and side branches."""

    if len(carbon_atoms) == 1:
        return "methyl"
    parent_path = _alkyl_parent_path(mol, carbon_atoms, root)
    if not parent_path:
        return ""
    path_set = set(parent_path)
    root_locant = parent_path.index(root) + 1
    branch_prefix = _alkyl_branch_prefixes(mol, carbon_atoms, parent_path, path_set)
    if branch_prefix is None:
        return ""
    stem = stems.stem_for(len(parent_path))
    parent = f"{stem}yl" if root_locant == 1 else f"{stem}an-{root_locant}-yl"
    return f"{branch_prefix}{parent}"


def _alkyl_parent_path(mol: Molecule, carbon_atoms: set[int], root: int) -> list[int]:
    paths = []
    atom_list = sorted(carbon_atoms)
    for left_index, left in enumerate(atom_list):
        for right in atom_list[left_index:]:
            path = _carbon_path_between(mol, carbon_atoms, left, right)
            if path and root in path:
                paths.append(path)
    if not paths:
        return []
    oriented = []
    for path in paths:
        variants = [path, list(reversed(path))]
        for variant in variants:
            root_locant = variant.index(root) + 1
            substituent_locants = _off_path_branch_locants(mol, carbon_atoms, variant)
            oriented.append((-len(variant), root_locant, substituent_locants, variant))
    return min(oriented)[3]


def _carbon_path_between(mol: Molecule, carbon_atoms: set[int], start: int, end: int) -> list[int]:
    queue: list[tuple[int, list[int]]] = [(start, [start])]
    visited = set()
    while queue:
        current, path = queue.pop(0)
        if current == end:
            return path
        if current in visited:
            continue
        visited.add(current)
        for neighbor in sorted(n for n in mol.get_neighbors(current) if n in carbon_atoms):
            if neighbor not in path:
                queue.append((neighbor, path + [neighbor]))
    return []


def _off_path_branch_locants(mol: Molecule, carbon_atoms: set[int], path: list[int]) -> tuple[int, ...]:
    path_set = set(path)
    locants = []
    for locant, atom_idx in enumerate(path, start=1):
        if any(neighbor in carbon_atoms and neighbor not in path_set for neighbor in mol.get_neighbors(atom_idx)):
            locants.append(locant)
    return tuple(locants)


def _alkyl_branch_prefixes(
    mol: Molecule,
    carbon_atoms: set[int],
    parent_path: list[int],
    path_set: set[int],
) -> str | None:
    names_by_locant: list[tuple[int, str]] = []
    for locant, atom_idx in enumerate(parent_path, start=1):
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor not in carbon_atoms or neighbor in path_set:
                continue
            branch_atoms = _carbon_ligand_atoms(mol, carbon_atoms, neighbor, atom_idx)
            branch_name = _alkyl_ligand_name(mol, branch_atoms, neighbor, atom_idx) if branch_atoms else ""
            if not branch_name:
                return None
            names_by_locant.append((locant, branch_name))
    if not names_by_locant:
        return ""
    locants_by_name: dict[str, list[str]] = {}
    for locant, name in names_by_locant:
        locants_by_name.setdefault(name, []).append(str(locant))
    parts = []
    for name in sorted(locants_by_name):
        locants = ",".join(locants_by_name[name])
        parts.append(f"{locants}-{format_multiplier(name, len(locants_by_name[name]))}")
    return "".join(parts)


def homonuclear_chain_parent_result(
    mol: Molecule,
    component_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer | None = None,
) -> SpecialComponentName | None:
    """Name acyclic same-element parent hydride chains and their ligands.

    Each ligand is named by its own recursive call, so how big it is cannot
    affect whether the chain's locants are right.  Only the backbone element
    decides whether the chain outranks a carbon skeleton as the parent, and
    ``ethyl`` has no more say in that than ``methyl``.
    """

    backbone = _homonuclear_backbone(mol, component_atoms)
    if backbone is None:
        return None
    symbol, chain = backbone
    # NOTE: a non-terminal chain atom (e.g. a trisilane's middle Si with two
    # different chain arms and two different substituents) CAN genuinely be a
    # stereocentre (confirmed perceived for Cl[SiH2][Si@H](C)[SiH2]F), and this
    # fixed backbone-numbering scheme has no machinery to carry that
    # descriptor -- the same class of gap already fixed in several sibling
    # functions. Unlike those siblings, deferring here (returning None) was
    # tried and does NOT help: the general pipeline's own fallback for this
    # shape (picking the lone methyl substituent as parent instead) ALSO
    # fails to express the silicon stereocentre, while additionally choosing
    # a much less natural parent -- confirmed both @ and @@ still collapse to
    # an identical, still stereo-blind name either way. Left unguarded,
    # documented as a confirmed-but-currently-unfixable-by-deferral finding.
    chain_set = set(chain)
    oxide_oxygens = _chain_oxide_oxygens(mol, chain, component_atoms)

    if any(mol.atoms[idx].charge for idx in chain) and oxide_oxygens is None:
        return None
    oxide_oxygens = oxide_oxygens or {}
    # The oxide oxygens belong to the parent, not to a branch hanging off it.
    oxide_atoms = set(oxide_oxygens.values())
    if any(mol.atoms[idx].isotope is not None for idx in chain_set | oxide_atoms):
        labelled = ", ".join(
            f"{idx}:{mol.atoms[idx].isotope}{mol.atoms[idx].symbol}"
            for idx in sorted(chain_set | oxide_atoms)
            if mol.atoms[idx].isotope is not None
        )
        raise UnnamedAtomError(f"Isotopic labels are not supported for homonuclear chain parent: {labelled}")
    ligand_atoms = component_atoms - oxide_atoms

    if any(
        group.is_principal_candidate and (set(group.atoms_involved) & ligand_atoms) - chain_set
        for group in perceive_groups(mol)
    ):
        return None
    forward_orders = [mol.get_bond(chain[idx], chain[idx + 1]).order for idx in range(len(chain) - 1)]
    ligands = _homonuclear_chain_ligands(mol, ligand_atoms, chain_set, branch_namer)
    if ligands is None:
        return None

    # Both directions describe the same chain, so the numbering rule decides
    # between them rather than the order the backbone happened to be walked in.
    best: tuple[tuple, str, list[tuple[int, _ChainLigand]], list[int], list[int]] | None = None
    for oriented, orders in ((chain, forward_orders), (chain[::-1], forward_orders[::-1])):
        parent = _same_element_parent_name(symbol, len(oriented), orders)
        if not parent:
            continue
        placed = sorted(
            ((oriented.index(ligand.attachment) + 1, ligand) for ligand in ligands),
            key=lambda item: (substituent_sort_key(item[1].name), item[0]),
        )
        oxide_locants = sorted(oriented.index(idx) + 1 for idx in oxide_oxygens)
        key = (
            next((idx for idx, order in enumerate(orders) if order > 1), len(orders)),
            # Oxides are cited before the detachable prefixes.
            oxide_locants,
            sorted(locant for locant, _ligand in placed),
            [locant for locant, _ligand in placed],
        )
        if best is None or key < best[0]:
            best = (key, parent, placed, oriented, orders)
    if best is None:
        return None
    _key, parent, placed, placed_chain, oriented_orders = best

    prefixes = _locanted_ligand_prefix([(locant, ligand.name) for locant, ligand in placed])
    name = f"{prefixes}{parent}" if prefixes else parent
    name = _with_chain_oxide_suffix(name, placed_chain, oxide_oxygens)
    stereo_bindings = tuple(
        NameAtomBinding(
            stage="shortcut",
            role="bond_stereo",
            term=f"{locant}{bond.stereo}",
            atom_ids={left, right},
            bond_ids={bond.idx},
            locants=(str(locant),),
        )
        for locant, (left, right) in enumerate(zip(placed_chain, placed_chain[1:]), 1)
        if (bond := mol.get_bond(left, right)).order == 2 and bond.stereo in {"E", "Z"}
    )
    if stereo_bindings:
        name = f"({','.join(binding.term for binding in stereo_bindings)})-{name}"
    parent_binding = NameAtomBinding(
        stage="shortcut",
        role="homonuclear_chain_parent",
        term=parent,
        atom_ids=set(chain),
        bond_ids=bond_ids_within(mol, set(chain)),
    )
    oxide_bindings = tuple(
        NameAtomBinding(
            stage="shortcut",
            role="homonuclear_chain_oxide",
            term="oxide",
            atom_ids={central, oxygen},
            bond_ids={mol.get_bond(central, oxygen).idx},
            charge_atom_ids={central, oxygen},
            locants=(str(placed_chain.index(central) + 1),),
        )
        for central, oxygen in oxide_oxygens.items()
    )
    ligand_bindings = tuple(
        NameAtomBinding(
            stage="shortcut",
            role="homonuclear_chain_ligand",
            term=ligand.name,
            atom_ids=set(ligand.atoms),
            bond_ids={ligand.bond_id},
            locants=(str(locant),),
        )
        for locant, ligand in placed
    )
    result = _component_name_result(
        mol,
        component_atoms,
        name,
        "homonuclear_chain_parent",
        bindings=(parent_binding, *oxide_bindings, *ligand_bindings, *stereo_bindings),
    )
    return replace(
        result,
        audit_chain=ChainAuditPlan(
            element=symbol,
            length=len(chain),
            bond_orders=tuple(oriented_orders),
            ligands=tuple((locant, ligand.name) for locant, ligand in placed),
        ),
    )


@dataclass(frozen=True)
class _ChainLigand:
    """One recursively named substituent hanging off a homonuclear chain."""

    attachment: int
    name: str
    atoms: frozenset[int]
    bond_id: int


def _homonuclear_chain_ligands(
    mol: Molecule,
    component_atoms: set[int],
    chain_set: set[int],
    branch_namer: RecursiveSubgraphNamer | None,
) -> list[_ChainLigand] | None:
    """Name every branch hanging off the chain, or give up on the whole parent.

    A branch is a connected component of everything off the chain, and it has
    to touch the chain exactly once.  A component that touches twice is a ring
    closed through the chain -- 1,2-dithiolane, not a substituted disulfane --
    and naming it as a substituent would open the ring and cite it twice.
    """

    ligands: list[_ChainLigand] = []
    covered = set(chain_set)
    for branch_atoms in _connected_branches(mol, component_atoms - chain_set):
        links = [
            (chain_atom, atom)
            for atom in sorted(branch_atoms)
            for chain_atom in sorted(mol.get_neighbors(atom))
            if chain_atom in chain_set
        ]
        if len(links) != 1:
            return None
        attachment, root = links[0]
        bond = mol.get_bond(attachment, root)
        if bond is None or bond.order not in (1, 2):
            return None

        if bond.order == 2 and len(chain_set) <= 2:
            return None
        name = "" if bond.order == 2 else _terminal_ligand_name(mol, root, attachment)
        if not name:
            if branch_namer is None:
                return None
            rendered = branch_namer(mol, root, (set(mol.atoms) - component_atoms) | chain_set, upstream_atom=attachment)
            if isinstance(rendered, tuple):
                rendered = rendered[0]
            if not rendered:
                return None
            name = str(rendered)
        if bond.order == 2 and not strip_outer_parentheses(name).endswith("ylidene"):
            return None
        covered.update(branch_atoms)
        ligands.append(_ChainLigand(attachment, name, frozenset(branch_atoms), bond.idx))
    if covered != component_atoms:
        return None
    return ligands


def _connected_branches(mol: Molecule, atoms: set[int]) -> list[set[int]]:
    """Split ``atoms`` into connected components, ignoring bonds outside the set."""

    branches: list[set[int]] = []
    seen: set[int] = set()
    for start in sorted(atoms):
        if start in seen:
            continue
        branch = {start}
        seen.add(start)
        stack = [start]
        while stack:
            for neighbor in mol.get_neighbors(stack.pop()):
                if neighbor in atoms and neighbor not in seen:
                    seen.add(neighbor)
                    branch.add(neighbor)
                    stack.append(neighbor)
        branches.append(branch)
    return branches


def _locanted_ligand_prefix(items: list[tuple[int, str]]) -> str:
    """Assemble ``1-ethyl-3-methyl`` from locant/name pairs."""

    locants_by_name: dict[str, list[int]] = {}
    for locant, name in items:
        locants_by_name.setdefault(name, []).append(locant)
    parts = []
    for name in sorted(locants_by_name, key=substituent_sort_key):
        locants = sorted(locants_by_name[name])
        text = format_multiplier(name, len(locants))
        parts.append(f"{','.join(str(locant) for locant in locants)}-{text}")
    return "-".join(parts)


# P-41: these parent hydrides outrank carbon rings and chains, so their hydrocarbyl
# derivatives are named on the heteroatom: triphenylphosphane, trimethyl(phenyl)silane.
_SENIOR_HYDRIDE_CENTRES = frozenset({"P", "As", "Sb", "Bi", "Si", "Ge", "Sn", "Pb", "B", "Al", "Ga", "In", "Tl"})

# P-41, P-70.2: cations are senior to acids and to every neutral class, so an onium
# centre stays in the parent even when the rest of the molecule has a suffix:
# (4-hydroxyphenyl)dimethylsulfanium, not 4-(dimethylsulfaniumyl)phenol. Nitrogen
# gets this from its -aminium suffix; these centres have none and are named on the
# cationic parent hydride (P-73.1.1.2), with their standard bonding number.
_ONIUM_CENTRE_BONDING = {"P": 4, "As": 4, "Sb": 4, "Bi": 4, "O": 3, "S": 3, "Se": 3, "Te": 3}


def _sole_onium_centre(mol: Molecule, component_atoms: set[int]) -> int | None:
    """The component's only charged atom, when it is an onium centre bonded only to carbon."""

    charged = [idx for idx in component_atoms if mol.atoms[idx].charge]
    if len(charged) != 1:
        return None
    atom = mol.atoms[charged[0]]
    neighbors = mol.get_neighbors(atom.idx)
    if (
        atom.charge != 1
        or _ONIUM_CENTRE_BONDING.get(atom.symbol) != len(neighbors) + atom.total_h_count
        or not all(mol.atoms[n].is_carbon for n in neighbors)
    ):
        return None
    return atom.idx


def simple_central_parent_hydride_result(
    mol: Molecule, component_atoms: set[int], branch_namer: RecursiveSubgraphNamer | None = None
) -> SpecialComponentName | None:
    """Name simple mononuclear parent hydrides with halogen/alkoxy/hydrocarbyl ligands."""

    onium_centre = _sole_onium_centre(mol, component_atoms)
    central_candidates = (
        [onium_centre]
        if onium_centre is not None
        else [
            idx
            for idx in component_atoms
            if mol.atoms[idx].symbol in RULES.components.mononuclear_parent_hydrides
            and mol.atoms[idx].symbol not in {"O", "F", "Cl", "Br", "I"}
            and mol.degree(idx) >= 2
        ]
    )
    if len(central_candidates) != 1:
        return None
    central = central_candidates[0]
    if central != onium_centre and (mol.atoms[central].stereo or mol.atoms[central].raw_stereo):
        # A configured centre (e.g. a chiral phosphine oxide) needs a
        # stereo-descriptor this "phosphane oxide"-style spelling has no
        # machinery to carry -- organophosphonic_acid_result refuses to fire
        # for the exact same reason. Falling through lets the general
        # substituent-prefix pipeline express it instead (e.g.
        # "(R)-(chloro)(ethyl)oxophosphanyl" as a prefix on the O-alkyl
        # chain), rather than silently dropping the configuration.
        return None
    # NOTE: a ring-containing ligand (e.g. cyclopropyl or phenyl on silicon
    # or phosphorus) does NOT disqualify this shortcut. An earlier version of
    # this guard assumed P-44.1.1's "a ring is senior to a chain" extends to
    # a mononuclear parent hydride with a ring SUBSTITUENT, and added a check
    # here to defer to the ring as parent instead. That premise was wrong,
    # proven by extremely well-established, universally-accepted nomenclature
    # this guard silently broke: triphenylphosphine (not
    # "(diphenylphosphanyl)benzene"), phenylsilane (not "silylbenzene"),
    # phenylphosphine, dimethylphenylphosphine, etc. are all standard,
    # correct names with the mononuclear hydride as parent regardless of an
    # attached ring. This is also consistent with the sibling
    # homonuclear_chain_parent_result, which likewise keeps a homonuclear
    # element chain (e.g. disulfane, disilane) as parent even with ring
    # ligands on it -- confirmed for both symmetric (1,2-diphenyldisulfane,
    # a pre-existing test) and asymmetric cases (1-cyclopropyl-2-
    # phenyldisulfane). P-44.1.1's ring-vs-chain seniority evidently governs
    # choices among candidate organic (all-carbon) parent structures, not a
    # heteroatom mononuclear/homonuclear element hydride versus a ring
    # substituent on it.
    central_symbol = mol.atoms[central].symbol
    charge_separated_oxide = (
        mol.atoms[central].charge == 1
        and central_symbol in {"P", "As", "Sb"}
        and any(
            mol.atoms[n].symbol == "O" and mol.atoms[n].charge == -1 and mol.degree(n) == 1
            for n in mol.get_neighbors(central)
        )
    )
    onium = central == onium_centre or (
        mol.atoms[central].charge == 1
        and central_symbol in _SENIOR_HYDRIDE_CENTRES
        and not charge_separated_oxide
        and mol.atoms[central].total_h_count == 0
        and all(mol.atoms[n].is_carbon for n in mol.get_neighbors(central))
    )
    if mol.atoms[central].charge and not charge_separated_oxide and not onium:
        # A charged nitrogen centre is an -ium/-ide parent named on its carbon (methanaminium).
        return None
    hydrocarbyl_allowed = branch_namer is not None and (
        central == onium_centre
        or (central_symbol in _SENIOR_HYDRIDE_CENTRES and not _has_principal_group(mol, component_atoms))
    )
    ligand_names = []
    ligand_bindings = []
    oxide_oxygen = None
    for neighbor in mol.get_neighbors(central):
        if neighbor not in component_atoms:
            continue
        bond = mol.get_bond(central, neighbor)
        if (
            hydrocarbyl_allowed
            and oxide_oxygen is None
            and central_symbol in {"P", "As", "Sb"}
            and mol.atoms[central].total_h_count == 0
            and mol.atoms[neighbor].symbol == "O"
            and mol.degree(neighbor) == 1
            and bond is not None
            and (bond.order == 2 or (bond.order == 1 and mol.atoms[neighbor].charge == -1))
        ):
            # R3P=O is a phosphane oxide (P-68.3.2.3), its ligands cited on the phosphane.
            oxide_oxygen = neighbor
            continue
        ligand = _central_ligand_name(mol, component_atoms, central, neighbor)
        if not ligand and hydrocarbyl_allowed and mol.atoms[neighbor].is_carbon:
            ligand = _hydrocarbyl_ligand_name(mol, component_atoms, central, neighbor, branch_namer)
        if not ligand:
            return None
        ligand_names.append(ligand)
        ligand_atoms = component_atoms_until_blocked(mol, component_atoms, neighbor, {central})
        ligand_atoms = ligand_atoms or {neighbor}
        bond = mol.get_bond(central, neighbor)
        ligand_bindings.append(
            NameAtomBinding(
                stage="shortcut",
                role="central_parent_hydride_ligand",
                term=ligand,
                atom_ids=set(ligand_atoms),
                bond_ids={bond.idx} if bond else set(),
            )
        )
    if not ligand_names:
        return None
    prefix = _grouped_ligand_prefix(ligand_names)
    lambda_text = "" if (oxide_oxygen is not None or onium) else _lambda_text(mol, central)
    parent = f"{lambda_text}{RULES.components.mononuclear_parent_hydrides[central_symbol]}"
    if oxide_oxygen is not None:
        parent = f"{parent} oxide"
    elif onium:
        # P-73.1.1.1: tetramethylphosphanium -- the cation of the senior hydride.
        parent = f"{parent[:-1]}ium" if parent.endswith("e") else f"{parent}ium"

    name = f"{prefix}-{parent}" if prefix and lambda_text else f"{prefix}{parent}"
    stereo_bindings = _center_stereo_bindings(mol, central)
    if stereo_bindings:
        name = f"({stereo_bindings[0].term})-{name}"
    core_atoms = {central} if oxide_oxygen is None else {central, oxide_oxygen}
    core_binding = NameAtomBinding(
        stage="shortcut",
        role="central_parent_hydride_core",
        term=parent,
        atom_ids=core_atoms,
        bond_ids=bond_ids_within(mol, core_atoms),
        charge_atom_ids={a for a in core_atoms if mol.atoms[a].charge},
    )
    return _component_name_result(
        mol,
        component_atoms,
        name,
        "simple_central_parent_hydride",
        bindings=(core_binding, *ligand_bindings, *stereo_bindings),
    )


def _homonuclear_backbone(mol: Molecule, component_atoms: set[int]) -> tuple[str, list[int]] | None:
    """
    Return the parent-hydride element and its ordered backbone chain.
    """

    # Oxygen forms parent-hydride chains like the others -- dioxidane,
    # trioxidane, tetraoxidane (P-21.1.1) -- so it is not excluded here the way
    # the halogens are. It is far more common than they are as a lone
    # substituent atom, though, so a candidate element has to actually carry a
    # chain before it counts: a methoxy oxygen beside a hydrazine must not make
    # the parent ambiguous and cost the molecule its N-N chain.
    chains = {}
    for symbol in {
        mol.atoms[idx].symbol
        for idx in component_atoms
        if mol.atoms[idx].symbol in RULES.components.mononuclear_parent_hydrides
        and mol.atoms[idx].symbol not in {"F", "Cl", "Br", "I"}
    }:
        backbone = [idx for idx in component_atoms if mol.atoms[idx].symbol == symbol]
        if len(backbone) < 2:
            continue
        chain = _ordered_backbone_chain(mol, backbone)
        if chain is not None:
            chains[symbol] = chain
    if chains:
        # More than one element can carry a chain -- HOO-NH-NH2 has both a
        # peroxide and a hydrazine. The parent hydride is the senior element's
        # (P-41), which is the same order parent selection already uses.
        from .parent_selection import ELEMENT_SENIORITY

        symbol = min(chains, key=lambda element: (ELEMENT_SENIORITY.get(element, len(ELEMENT_SENIORITY) + 1), element))
        return symbol, chains[symbol]

    return _oxide_backbone(mol, component_atoms)


def _oxide_backbone(mol: Molecule, component_atoms: set[int]) -> tuple[str, list[int]] | None:
    """
    Return the backbone chain around a lone charge-separated oxide centre.
    """

    centres = [
        idx
        for idx in component_atoms
        if mol.atoms[idx].symbol in RULES.components.mononuclear_parent_hydrides
        and mol.atoms[idx].symbol not in {"O", "F", "Cl", "Br", "I"}
        and mol.atoms[idx].charge == 1
        and _chain_oxide_oxygens(mol, [idx], component_atoms)
    ]
    if len(centres) != 1:
        return None
    centre = centres[0]
    symbol = mol.atoms[centre].symbol
    backbone = _connected_same_element_atoms(mol, centre, component_atoms)
    if len(backbone) < 2:
        return None
    chain = _ordered_backbone_chain(mol, backbone)
    return None if chain is None else (symbol, chain)


def _connected_same_element_atoms(mol: Molecule, idx: int, component_atoms: set[int]) -> list[int]:
    """
    Return the atoms of ``idx``'s element reachable through that element.
    """

    symbol = mol.atoms[idx].symbol
    seen = {idx}
    stack = [idx]
    while stack:
        current = stack.pop()
        for neighbor in mol.get_neighbors(current):
            if neighbor in seen or neighbor not in component_atoms:
                continue
            if mol.atoms[neighbor].symbol != symbol:
                continue
            seen.add(neighbor)
            stack.append(neighbor)
    return sorted(seen)


def _chain_oxide_oxygens(mol: Molecule, chain: list[int], component_atoms: set[int]) -> dict[int, int] | None:
    """
    Map each chain atom carrying a charge-separated oxide to its oxygen.
    """

    oxides: dict[int, int] = {}
    for idx in chain:
        atom = mol.atoms[idx]
        if not atom.charge:
            continue
        if atom.charge != 1:
            return None
        oxygens = [
            n
            for n in mol.get_neighbors(idx)
            if n in component_atoms
            and mol.atoms[n].symbol == "O"
            and mol.atoms[n].charge == -1
            and mol.degree(n) == 1
            and mol.get_bond(idx, n).order == 1
        ]
        if len(oxygens) != 1:
            return None
        oxides[idx] = oxygens[0]
    return oxides or None


def _with_chain_oxide_suffix(name: str, chain: list[int], oxide_oxygens: dict[int, int]) -> str:
    """Append the functional-class oxide term to a homonuclear chain name."""

    if not oxide_oxygens:
        return name
    locants = sorted(chain.index(idx) + 1 for idx in oxide_oxygens)
    multiplier = multipliers.basic(len(locants)) if len(locants) > 1 else ""
    return f"{name} {','.join(str(locant) for locant in locants)}-{multiplier}oxide"


def _ordered_backbone_chain(mol: Molecule, atoms: list[int]) -> list[int] | None:
    atom_set = set(atoms)
    degrees = {idx: sum(1 for n in mol.get_neighbors(idx) if n in atom_set) for idx in atoms}
    if any(degree > 2 for degree in degrees.values()):
        return None
    ends = [idx for idx, degree in degrees.items() if degree <= 1]
    if len(ends) != 2:
        return None
    chain = [min(ends)]
    previous = None
    while len(chain) < len(atoms):
        current = chain[-1]
        next_atoms = [n for n in mol.get_neighbors(current) if n in atom_set and n != previous]
        if len(next_atoms) != 1:
            return None
        previous = current
        chain.append(next_atoms[0])
    return chain


def _same_element_parent_name(symbol: str, length: int, bond_orders: list[int]) -> str:
    parent = RULES.components.mononuclear_parent_hydrides.get(symbol, "")
    if not parent or length < 2 or not parent.endswith("ane"):
        return ""
    # ``hydrazine`` is the retained preferred name; ``diazane`` describes the
    # same chain but is only acceptable in general nomenclature.  Longer
    # nitrogen chains have no retained name and stay ``triazane``.
    retained = RULES.components.retained_homonuclear_chain_names.get(f"{symbol}{length}")
    if retained and not any(order > 1 for order in bond_orders):
        return retained
    base = f"{multipliers.basic(length)}{parent}"
    unsaturated = [order for order in bond_orders if order > 1]
    if not unsaturated:
        return base
    if len(unsaturated) != 1:
        return ""
    stem = base[:-3]
    order = unsaturated[0]
    if order == 2:
        return f"{stem}ene" if length == 2 else f"{stem}-{bond_orders.index(order) + 1}-ene"
    if order == 3:
        return f"{stem}yne" if length == 2 else f"{stem}-{bond_orders.index(order) + 1}-yne"
    return ""


def _has_principal_group(mol: Molecule, component_atoms: set[int]) -> bool:
    """Whether the component carries a characteristic group that would take a suffix.

    Must check the per-instance ``is_principal_candidate`` flag, not merely
    whether the group's KEY is registered with role "principal" in the
    functional-groups table: "ether" is registered that way (it needs a
    seniority/suffix entry for other purposes) but its perception detector
    always marks every actual ether instance ``is_principal_candidate=False``,
    since IUPAC substitutive nomenclature never cites a simple ether as a
    suffix. Checking the registry role instead of the instance flag made any
    ether-containing ligand (e.g. methoxymethyl) wrongly look like it had a
    competing principal group, disabling hydrocarbyl_allowed below and
    silently falling through to a materially worse fallback name for the
    whole molecule -- see test_group14_ether_ligand_parent_selection.py.
    """

    from .perception import perceive_groups

    return any(
        group.is_principal_candidate and group.attachment_carbon in component_atoms for group in perceive_groups(mol)
    )


def _hydrocarbyl_ligand_name(
    mol: Molecule, component_atoms: set[int], central: int, neighbor: int, branch_namer: RecursiveSubgraphNamer
) -> str:
    """A hydrocarbyl ligand on a senior heteroatom parent, named as a substituent (phenyl, ethyl...)."""

    bond = mol.get_bond(central, neighbor)
    if bond is None or bond.order != 1:
        return ""
    ligand_atoms = component_atoms_until_blocked(mol, component_atoms, neighbor, {central})
    if not ligand_atoms or any(mol.atoms[a].charge for a in ligand_atoms):
        return ""
    if any(other != neighbor and other in ligand_atoms for other in mol.get_neighbors(central)):
        return ""  # the ligand closes a ring on the centre (a spiro side ring, not a hydrocarbyl group)
    name = branch_namer(mol, neighbor, set(mol.atoms) - ligand_atoms, upstream_atom=central)
    if isinstance(name, tuple):
        name = name[0]
    # Recursive branch naming already decides whether a substituted ligand
    # needs a protective boundary.  Preserve that decision here: stripping it
    # turns two ``(chloromethyl)`` ligands into the structurally different
    # ``dichloromethyl`` when the central-atom formatter applies a multiplier.
    return str(name) if name else ""


def _terminal_ligand_name(mol: Molecule, atom_idx: int, parent_idx: int) -> str:
    atom = mol.atoms[atom_idx]
    halogens = {"F": "fluoro", "Cl": "chloro", "Br": "bromo", "I": "iodo"}
    if atom.symbol in halogens:
        return halogens[atom.symbol]
    if atom.symbol == "C" and mol.degree(atom_idx) == 1:
        return "methyl"
    return ""


def _central_ligand_name(mol: Molecule, component_atoms: set[int], central: int, neighbor: int) -> str:
    bond = mol.get_bond(central, neighbor)
    if bond is None or bond.order != 1:
        return ""
    name = _terminal_ligand_name(mol, neighbor, central)
    if name:
        return name
    if mol.atoms[neighbor].symbol == "O":
        return _alkoxy_ligand_name(mol, component_atoms, neighbor, central)
    return ""


def _alkoxy_ligand_name(mol: Molecule, component_atoms: set[int], oxygen: int, central: int) -> str:
    carbon_neighbors = [n for n in mol.get_neighbors(oxygen) if n in component_atoms and n != central]
    if len(carbon_neighbors) != 1:
        return ""
    oxygen_atom = mol.atoms[oxygen]
    if oxygen_atom.charge != 0:
        return ""
    alkyl = _alkyl_ligand_name(mol, component_atoms, carbon_neighbors[0], oxygen)
    return oxy_prefix_from_branch(alkyl) if alkyl else ""


def _grouped_ligand_prefix(names: list[str]) -> str:
    return format_center_ligands(names, sort_key=substituent_sort_key)


def _lambda_text(mol: Molecule, atom_idx: int) -> str:
    bond_order_sum = sum(
        (mol.get_bond(atom_idx, n).order if mol.get_bond(atom_idx, n) else 0) for n in mol.get_neighbors(atom_idx)
    )
    hydrogens = mol.atoms[atom_idx].total_h_count or mol.atoms[atom_idx].explicit_h_count
    bonding_number = bond_order_sum + hydrogens
    standard = mol.atoms[atom_idx].element.standard_valence
    if bonding_number == standard:
        return ""
    return f"lambda{bonding_number}-"


def _anhydride_half_atoms(mol: Molecule, start_c: int, bridge_atoms: set[int] | int) -> set[int]:
    """
    Return original atoms belonging to one acid half of an anhydride.
    """

    half_atoms = set()
    queue = [start_c]
    visited = {bridge_atoms} if isinstance(bridge_atoms, int) else set(bridge_atoms)
    while queue:
        curr = queue.pop(0)
        if curr not in half_atoms:
            half_atoms.add(curr)
            visited.add(curr)
            queue.extend([x for x in mol.get_neighbors(curr) if x not in visited])
    return half_atoms


def anhydride_half_name(
    mol: Molecule, start_c: int, bridge_atoms: set[int] | int, component_namer: ComponentNamer
) -> str:
    """Name one acid half of an anhydride component."""

    original_half_atoms = _anhydride_half_atoms(mol, start_c, bridge_atoms)
    half_atoms = set(original_half_atoms)
    sub_mol = mol.subgraph(half_atoms)
    oh_idx = max(mol.atoms.keys()) + 100
    sub_mol.add_atom(symbol="O", idx=oh_idx, total_h_count=1)
    sub_mol.add_bond(u=start_c, v=oh_idx, order=1)
    half_atoms.add(oh_idx)

    return component_namer(
        sub_mol,
        half_atoms,
        principal_citation_mode=PrincipalCitationMode.ANHYDRIDE_HALF,
    )


def _bond_ids_between(mol: Molecule, atom_pairs: set[tuple[int, int]]) -> set[int]:
    bond_ids = set()
    for a, b in atom_pairs:
        bond = mol.get_bond(a, b)
        if bond:
            bond_ids.add(bond.idx)
    return bond_ids


def _anhydride_core_atoms(mol: Molecule, bridge_o: int, carbonyl_carbons: list[int]) -> set[int]:
    core_atoms = {bridge_o, *carbonyl_carbons}
    for carbon in carbonyl_carbons:
        for neighbor in mol.get_neighbors(carbon):
            bond = mol.get_bond(carbon, neighbor)
            if bond and bond.order == 2 and mol.atoms[neighbor].symbol == "O":
                core_atoms.add(neighbor)
    return core_atoms


def _anhydride_core_bond_ids(
    mol: Molecule, bridge_o: int, carbonyl_carbons: list[int], core_atoms: set[int]
) -> set[int]:
    link_bonds = _bond_ids_between(mol, {(bridge_o, carbon) for carbon in carbonyl_carbons})
    carbonyl_bonds = set()
    for carbon in carbonyl_carbons:
        for neighbor in mol.get_neighbors(carbon):
            if neighbor not in core_atoms:
                continue
            bond = mol.get_bond(carbon, neighbor)
            if bond and bond.order == 2 and mol.atoms[neighbor].symbol == "O":
                carbonyl_bonds.add(bond.idx)
    return link_bonds | carbonyl_bonds


def try_name_anhydride_component_result(
    mol: Molecule,
    perceived_groups: list[PerceivedGroup],
    principal_key: str | None,
    component_namer: ComponentNamer,
) -> AnhydrideComponentName | None:
    """Return a graph-bound anhydride component name when supported."""

    for group in perceived_groups:
        if (
            group.key != principal_key
            or group.resolved_rule is None
            or not group.resolved_rule.has_capability(FunctionalGroupCapability.ANHYDRIDE)
        ):
            continue
        descriptor = group.descriptor
        if descriptor is None or len(descriptor.centers) != 2 or not descriptor.linker_paths:
            continue
        c_neighbors = list(descriptor.centers)
        bridge_path = descriptor.linker_paths[0]
        bridge_atoms = set(bridge_path[1:-1])
        if not bridge_atoms:
            continue

        halves = []
        for carbon in c_neighbors:
            half_atoms = _anhydride_half_atoms(mol, carbon, bridge_atoms)
            halves.append(
                {
                    "name": anhydride_half_name(mol, carbon, bridge_atoms, component_namer),
                    "atoms": half_atoms,
                    "bonds": bond_ids_within(mol, half_atoms),
                }
            )

        class_name = anhydride_class_name(descriptor)
        if halves[0]["name"] == halves[1]["name"]:
            name = f"{halves[0]['name']} {class_name}"
            half_bindings = (
                NameAtomBinding(
                    stage="shortcut",
                    role="anhydride_half",
                    term=halves[0]["name"],
                    atom_ids=set(halves[0]["atoms"]) | set(halves[1]["atoms"]),
                    bond_ids=set(halves[0]["bonds"]) | set(halves[1]["bonds"]),
                ),
            )
        else:
            half_order = tuple(str(half["name"]) for half in halves)
            bridge_symbols = tuple(mol.atoms[atom].symbol for atom in bridge_path[1:-1])
            if len(bridge_symbols) == 2 and bridge_symbols[0] != bridge_symbols[1]:
                halves[0]["name"] = f"{mol.atoms[bridge_path[1]].symbol}-{halves[0]['name']}"
                halves[1]["name"] = f"{mol.atoms[bridge_path[2]].symbol}-{halves[1]['name']}"
            ordered_halves = [half for _name, half in sorted(zip(half_order, halves, strict=True))]
            name = f"{ordered_halves[0]['name']} {ordered_halves[1]['name']} {class_name}"
            half_bindings = tuple(
                NameAtomBinding(
                    stage="shortcut",
                    role="anhydride_half",
                    term=str(half["name"]),
                    atom_ids=set(half["atoms"]),
                    bond_ids=set(half["bonds"]),
                )
                for half in ordered_halves
            )

        core_atoms = set(descriptor.atom_ids)
        core_bonds = bond_ids_within(mol, core_atoms)
        core_binding = NameAtomBinding(
            stage="shortcut",
            role="anhydride_core",
            term=class_name,
            atom_ids=core_atoms,
            bond_ids=core_bonds,
        )
        return AnhydrideComponentName(
            name=name,
            bindings=half_bindings + (core_binding,),
            descriptor=descriptor,
        )
    return None
