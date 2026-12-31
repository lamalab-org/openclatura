"""Heteroatom-starting recursive substituent naming."""

from .assembly_parts import split_rendered_substituent_name
from .assembly_prefixes import substituent_sort_key
from .formatting import (
    count_names,
    format_center_ligands,
    format_counted_prefixes,
    format_element_substituent,
    format_multiplier,
    is_complex_prefix,
    oxy_prefix_from_branch,
    strip_outer_parentheses,
)
from .heteroatom_substituent_specs import (
    central_oxo_substituent_prefix,
    ligand_deficient_prefix,
    unsubstituted_prefix,
)
from .heterocumulene_roles import nitrogen_heterocumulene_role
from .hypervalent_roles import HypervalentCenterRole, HypervalentLigandRole, hypervalent_center_role
from .ionic_naming import ammonio_prefix
from .isotope_naming import format_functional_prefix_isotopes
from .molecule import Molecule
from .namer_config import (
    HALOGEN_LAMBDA_SUFFIXES,
    HALOGEN_PREFIXES,
    SIMPLE_SELANYL_PREFIXES,
    SIMPLE_SULFANYL_PREFIXES,
)
from .naming_protocols import RecursiveSubgraphNamer
from .naming_style import styled_thiol_prefix
from .nitrogen_roles import terminal_n3_substituent_role
from .nomenclature import RULES
from .oxoacid_roles import OxoLigandRole, central_oxo_substituent_role
from .rules import elision, multipliers


class _UnnamedBranch(Exception):
    """A ligand branch of the heteroatom has no name, so the heteroatom substituent has none either."""


def _branch_name_text(
    branch_namer: RecursiveSubgraphNamer,
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int,
) -> str:
    """Render a nested branch as text, consuming its boundary metadata."""

    rendered = branch_namer(
        mol,
        start_idx,
        exclude_atoms,
        upstream_atom=upstream_atom,
    )
    name, _ = split_rendered_substituent_name(rendered)
    # The renderers below read an empty name as "no ligand here" (``hydroxy``
    # for an ``oxy`` with nothing to name), which would drop the branch's atoms.
    # An explicit hydrogen (deuterium, say) is the one ligand that has no name.
    if not name and mol.atoms[start_idx].symbol != "H":
        raise _UnnamedBranch
    return name


def upstream_bond_order(mol: Molecule, start_idx: int, upstream_atom: int | None) -> int:
    if upstream_atom is None:
        return 0
    bond = mol.get_bond(start_idx, upstream_atom)
    return bond.order if bond else 0


def subgraph_neighbors(
    mol: Molecule, start_idx: int, exclude_atoms: set[int], upstream_atom: int | None, extra_exclude=None
) -> list[int]:
    blocked = set(extra_exclude or [])
    return [
        n for n in mol.get_neighbors(start_idx) if n not in exclude_atoms and n != upstream_atom and n not in blocked
    ]


def double_bonded_neighbors(mol: Molecule, center_idx: int, symbol: str) -> list[int]:
    return [
        n
        for n in mol.get_neighbors(center_idx)
        if mol.atoms[n].symbol == symbol and mol.get_bond(center_idx, n).order == 2
    ]


def first_substituent_neighbor(mol: Molecule, center_idx: int, excluded: set[int], require_carbon=False) -> int | None:
    for n in mol.get_neighbors(center_idx):
        if n in excluded:
            continue
        if require_carbon and not mol.atoms[n].is_carbon:
            continue
        return n
    return None


def _is_charge_normalized_chalcogenido(mol: Molecule, center_idx: int | None, ligand_idx: int) -> bool:
    """Whether a terminal anionic ligand is a double bond drawn charge-separated."""

    if center_idx is None or mol.atoms[center_idx].charge <= 0:
        return False
    if mol.atoms[center_idx].symbol not in {"P", "S", "Se", "Te", "Cl", "Br", "I"}:
        return False
    bond = mol.get_bond(center_idx, ligand_idx)
    return (
        bond is not None
        and bond.order == 1
        and mol.atoms[ligand_idx].charge < 0
        and mol.degree(ligand_idx) == 1
        and mol.atoms[ligand_idx].total_h_count == 0
    )


def _has_at_most_one_further_ligand(mol: Molecule, center_idx: int, excluded: set[int]) -> bool:
    """Whether ``center_idx`` keeps at most one ligand once ``excluded`` is spent."""

    return len([n for n in mol.get_neighbors(center_idx) if n not in excluded]) <= 1


def stereo_prefix(atom) -> str:
    return f"({atom.stereo})-" if atom.stereo else ""


def sulfur_oxo_suffix(oxo_count: int) -> str:
    return "sulfonyl" if oxo_count == 2 else "sulfinyl"


def retained_sulfonyl_group(branch: str, suffix: str) -> str | None:
    """The retained shorthand for a branch on a sulfonyl -- ``tosyl`` -- if there is one."""

    return RULES.heteroatoms.retained_sulfonyl_groups.get((strip_outer_parentheses(branch), suffix))


def contracted_sulfonyl_group(branch: str, suffix: str) -> str | None:
    """The one-word contraction for a sulfonyl ligand -- an amino ligand makes ``sulfamoyl``."""

    for ligand_ending, group_suffix, name in RULES.heteroatoms.sulfonyl_ligand_contractions:
        if group_suffix == suffix and branch.endswith(ligand_ending):
            return f"{branch[: -len(ligand_ending)]}{name}"
    return None


def sulfonyl_group_name(branch: str, suffix: str) -> str:
    """The retained shorthand or contraction for a branch on a sulfonyl, else the systematic spelling."""

    retained = retained_sulfonyl_group(branch, suffix) or contracted_sulfonyl_group(branch, suffix)
    return retained if retained is not None else f"{branch}{suffix}"


def _single_imino_n_substituent_name(
    mol: Molecule,
    nitrogen: int,
    exclude_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    roots = [
        neighbor
        for neighbor in mol.get_neighbors(nitrogen)
        if neighbor not in exclude_atoms and mol.atoms[neighbor].symbol != "H"
    ]
    if len(roots) != 1:
        return ""
    branch = name_branch_or_none(mol, roots[0], exclude_atoms | {nitrogen}, nitrogen, branch_namer)
    if not branch:
        return ""
    return f"N-{format_multiplier(strip_outer_parentheses(branch), 1)}-"


def _imino_ligand_name(
    mol: Molecule,
    nitrogen: int,
    exclude_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    """Return an imino ligand while retaining every nitrogen substituent."""

    branches = [
        branch
        for root in mol.get_neighbors(nitrogen)
        if root not in exclude_atoms
        and mol.atoms[root].symbol != "H"
        and (branch := name_branch_or_none(mol, root, exclude_atoms | {nitrogen}, nitrogen, branch_namer))
    ]
    return format_amino_from_branches(branches, is_double=True)


def central_oxo_ligand_atoms(mol: Molecule, atom_idx: int, exclude_atoms: set[int]) -> list[int]:
    """Return graph-classified oxo/oxido ligand atoms for a substituent center."""

    hypervalent = hypervalent_substituent_role_for_center(mol, atom_idx, exclude_atoms)
    if hypervalent is not None and hypervalent.template_audit(mol).ok:
        return [
            ligand.atom
            for ligand in hypervalent.ligands
            if ligand.role in {HypervalentLigandRole.OXO, HypervalentLigandRole.OXIDO}
        ]
    role = central_oxo_substituent_role_for_center(mol, atom_idx, exclude_atoms)
    if role is None:
        return []
    return [ligand.oxygen for ligand in role.ligands if ligand.role in {OxoLigandRole.OXO, OxoLigandRole.OXIDO}]


def central_oxo_substituent_role_for_center(mol: Molecule, atom_idx: int, exclude_atoms: set[int]):
    component_atoms = set(mol.atoms) - set(exclude_atoms)
    component_atoms.add(atom_idx)
    return central_oxo_substituent_role(mol, component_atoms, atom_idx)


def hypervalent_substituent_role_for_center(
    mol: Molecule,
    atom_idx: int,
    exclude_atoms: set[int],
) -> HypervalentCenterRole | None:
    component_atoms = set(mol.atoms) - set(exclude_atoms)
    component_atoms.add(atom_idx)
    return hypervalent_center_role(mol, component_atoms, atom_idx)


def central_oxo_substituent_excluded_ligand_atoms(mol: Molecule, atom_idx: int, exclude_atoms: set[int]) -> list[int]:
    """Return oxygen ligands represented by an exact class prefix."""

    role = central_oxo_substituent_role_for_center(mol, atom_idx, exclude_atoms)
    if role is not None and central_oxo_substituent_prefix(role) is not None:
        return role.oxygen_atoms
    hypervalent = hypervalent_substituent_role_for_center(mol, atom_idx, exclude_atoms)
    if hypervalent is not None and hypervalent.template_audit(mol).ok:
        oxygen_roles = {HypervalentLigandRole.OXO, HypervalentLigandRole.OXIDO}
        return [ligand.atom for ligand in hypervalent.ligands if ligand.role in oxygen_roles]
    if role is None:
        return central_oxo_ligand_atoms(mol, atom_idx, exclude_atoms)
    return role.oxygen_atoms


def central_oxo_substituent_prefix_for_center(mol: Molecule, atom_idx: int, exclude_atoms: set[int]) -> str | None:
    """Return a data-backed oxo-substituent class prefix for a center."""

    role = central_oxo_substituent_role_for_center(mol, atom_idx, exclude_atoms)
    if role is None:
        return None
    return central_oxo_substituent_prefix(role)


def name_branch_or_none(
    mol: Molecule,
    branch_idx: int | None,
    exclude_atoms: set[int],
    upstream_atom: int,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    if branch_idx is None:
        return ""
    return strip_outer_parentheses(_branch_name_text(branch_namer, mol, branch_idx, exclude_atoms, upstream_atom))


def name_carbonyl_like_fragment(
    mol: Molecule,
    center_idx: int,
    attach_idx: int,
    double_atoms: list[int],
    exclude_atoms: set[int],
    branch_suffix: str,
    fallback: str,
    branch_namer: RecursiveSubgraphNamer,
    amino_base: str | None = None,
    wrap_result: bool = False,
) -> str:
    local_exclude = exclude_atoms | {attach_idx, center_idx} | set(double_atoms)
    branch_idx = first_substituent_neighbor(mol, center_idx, {attach_idx, *double_atoms}, require_carbon=True)
    if branch_idx is None:
        branch_idx = first_substituent_neighbor(mol, center_idx, {attach_idx, *double_atoms})

    branch = name_branch_or_none(mol, branch_idx, local_exclude, upstream_atom=center_idx, branch_namer=branch_namer)
    if not branch:
        return fallback
    if amino_base and branch.endswith("amino"):
        return f"({branch[:-5]}{amino_base})"
    result = f"{branch}{branch_suffix}"
    return f"({result})" if wrap_result else result


def format_amino_from_branches(
    branches: list[str],
    is_double: bool,
    is_cation: bool = False,
    is_anion: bool = False,
    stereo_prefix_text: str = "",
) -> str:
    if is_double:
        if is_cation:
            iminio = charged_heteroatom_prefix("N", 1, "double") or "iminio"
            if branches:
                branch_names = [strip_outer_parentheses(branch) for branch in branches]
                if len(branch_names) > 1:
                    return f"({format_center_ligands(branch_names, sort_key=substituent_sort_key)}{iminio})"
                branch = branch_names[0]
                if is_complex_prefix(branch):
                    return f"(({branch}){iminio})"
                return f"({branch}{iminio})"
            return iminio
        if len(branches) == 1:
            branch = strip_outer_parentheses(branches[0])
            if is_complex_prefix(branch):
                return f"(({branch})imino)"
            return f"({branch}imino)"
        return "imino"

    if is_cation:
        prefix = charged_heteroatom_prefix("N", 1, "single") or "ammonio"
        if prefix == "ammonio":
            return ammonio_prefix([strip_outer_parentheses(branch) for branch in branches], stereo_prefix_text)
        return prefix
    if is_anion:
        if not branches:
            return charged_heteroatom_prefix("N", -1, "single") or "azanidyl"
        branch_names = [strip_outer_parentheses(branch) for branch in branches]
        prefix = charged_heteroatom_prefix("N", -1, "single") or "azanidyl"
        return f"({format_center_ligands(branch_names, sort_key=substituent_sort_key)}{prefix})"

    counts = count_names(branches)
    if len(counts) == 1 and list(counts.values())[0] == 1:
        branch = strip_outer_parentheses(branches[0])
        if branch.endswith(("carbonyl", "sulfonyl", "sulfinyl", "carbonothioyl")) and not branch.startswith("("):
            return f"{branch}amino"
        if is_complex_prefix(branch):
            return f"(({branch})amino)"
        return f"({branch}amino)"

    return f"({format_n_substituted_amino_prefix(branches)}amino)"


def format_n_substituted_amino_prefix(branches: list[str]) -> str:
    """Format multiple substituents attached directly to one amino nitrogen."""

    branch_names = [strip_outer_parentheses(branch) for branch in branches]
    if len(branch_names) > 1 and len(set(branch_names)) == 1 and branch_names[0] == "formyl":
        locants = ",".join("N" for _ in branch_names)
        return f"{locants}-{format_counted_prefixes(branch_names)}"
    return format_center_ligands(branches, sort_key=substituent_sort_key)


def format_lambda_substituent(
    mol: Molecule,
    start_idx: int,
    branches: list[str],
    stereo_prefix_text: str,
    base_suffix: str,
) -> str:
    valence = substituent_bonding_number(mol, start_idx)
    return f"({stereo_prefix_text}{format_center_ligands(branches, sort_key=substituent_sort_key)}-lambda^{valence}-{base_suffix})"


def substituent_bonding_number(mol: Molecule, atom_idx: int) -> int:
    """Return sigma/bond-order valence including explicit hydrogens."""

    bond_order_sum = sum(mol.get_bond(atom_idx, n).order for n in mol.get_neighbors(atom_idx))
    hydrogens = mol.atoms[atom_idx].total_h_count or mol.atoms[atom_idx].explicit_h_count
    if _is_resonance_encoded_sulfur_ylide_center(mol, atom_idx):
        hydrogens = 0
    return bond_order_sum + hydrogens


def _is_resonance_encoded_sulfur_ylide_center(mol: Molecule, atom_idx: int) -> bool:
    """Return true for S(+)=C(-) ylide resonance drawings, which fall back to a lambda-sulfanylidene
    name: an explicit sulfur hydrogen in the charged drawing is not part of that neutral form."""

    atom = mol.atoms[atom_idx]
    if atom.symbol != "S" or atom.charge <= 0:
        return False
    return any(
        mol.atoms[neighbor].is_carbon
        and mol.atoms[neighbor].charge < 0
        and (bond := mol.get_bond(atom_idx, neighbor)) is not None
        and bond.order == 2
        for neighbor in mol.get_neighbors(atom_idx)
    )


def name_oxygen_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    upstream_order = upstream_bond_order(mol, start_idx, upstream_atom)
    is_double = upstream_order == 2
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom)
    start_atom = mol.atoms[start_idx]
    if start_atom.charge == 1 and upstream_order in {1, 2}:
        prefix = charged_heteroatom_prefix("O", 1, "double" if is_double else "single")
        branches = [
            _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx) for nxt in next_atoms
        ]
        if prefix is not None and all(branches):
            return f"({format_counted_prefixes(branches)}{prefix})" if branches else prefix
    if not next_atoms:
        if is_double:
            prefix = "oxo"
        elif start_atom.charge == -1:
            prefix = charged_heteroatom_prefix("O", -1, "single") or "oxido"
        else:
            prefix = unsubstituted_prefix("O") or "hydroxy"
        return f"({start_atom.isotope}O){prefix}" if start_atom.isotope is not None else prefix
    if len(next_atoms) == 1 and mol.atoms[next_atoms[0]].symbol == "H":
        h_iso = mol.atoms[next_atoms[0]].isotope
        base = "oxo" if is_double else (unsubstituted_prefix("O") or "hydroxy")
        if h_iso is not None and start_atom.isotope is not None:
            return f"({h_iso}H1,{start_atom.isotope}O){base}"
        if h_iso is not None:
            return f"({h_iso}H1){base}"
        if start_atom.isotope is not None:
            return f"({start_atom.isotope}O){base}"
        return base

    nxt = next_atoms[0]
    s_oxygens = double_bonded_neighbors(mol, nxt, "O")
    if (
        mol.atoms[nxt].symbol == "S"
        and s_oxygens
        and _has_at_most_one_further_ligand(mol, nxt, {start_idx, *s_oxygens})
    ):
        # These words spell exactly one ligand besides the oxo group and this
        # oxygen; a hypervalent sulfur goes to the general namer instead.
        branch_idx = first_substituent_neighbor(mol, nxt, {start_idx, *s_oxygens})
        branch = name_branch_or_none(
            mol,
            branch_idx,
            exclude_atoms | {start_idx, nxt} | set(s_oxygens),
            nxt,
            branch_namer,
        )
        if branch:
            group = sulfonyl_group_name(branch, sulfur_oxo_suffix(len(s_oxygens)))
            return f"({stereo_prefix(mol.atoms[nxt])}{group}oxy)"
        return "sulfooxy"

    c_oxygens = double_bonded_neighbors(mol, nxt, "O")
    c_sulfurs = double_bonded_neighbors(mol, nxt, "S")
    if mol.atoms[nxt].is_carbon and len(c_oxygens) == 1:
        # An acyloxy prefix is the acyl group's own name plus ``oxy``:
        # ``acetyloxy``, ``benzoyloxy``, not ``methylcarbonyloxy``.
        acyl = name_branch_or_none(mol, nxt, exclude_atoms | {start_idx}, start_idx, branch_namer)
        return oxy_prefix_from_branch(acyl) if acyl else "formyloxy"
    if mol.atoms[nxt].is_carbon and len(c_sulfurs) == 1:
        return name_carbonyl_like_fragment(
            mol,
            nxt,
            start_idx,
            c_sulfurs,
            exclude_atoms,
            "carbonothioyloxy",
            "methanethioyloxy",
            branch_namer,
            wrap_result=True,
        )
    if mol.atoms[nxt].symbol == "O":
        branch_idx = first_substituent_neighbor(mol, nxt, {start_idx})
        branch = name_branch_or_none(mol, branch_idx, exclude_atoms | {start_idx, nxt}, nxt, branch_namer)
        return f"({branch}peroxy)" if branch else "hydroperoxy"

    branch = _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx)
    if branch:
        oxy_name = oxy_prefix_from_branch(branch)
        if start_atom.isotope is not None:
            return f"({start_atom.isotope}O){oxy_name}"
        return oxy_name
    return f"({start_atom.isotope}O)hydroxy" if start_atom.isotope is not None else "hydroxy"


def name_nitrogen_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    upstream_order = upstream_bond_order(mol, start_idx, upstream_atom)
    is_double = upstream_order == 2
    is_triple = upstream_order == 3
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom)
    is_cation = mol.atoms[start_idx].charge > 0
    is_anion = mol.atoms[start_idx].charge < 0
    if is_triple and mol.atoms[start_idx].charge == 1:
        prefix = charged_heteroatom_prefix("N", 1, "triple")
        if (
            prefix is not None
            and len(next_atoms) <= 1
            and all(mol.get_bond(start_idx, nxt).order == 1 for nxt in next_atoms)
        ):
            branches = [
                _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx) for nxt in next_atoms
            ]
            if all(branches):
                return f"({format_counted_prefixes(branches)}{prefix})" if branches else prefix
    terminal_n3 = terminal_n3_prefix(mol, start_idx, exclude_atoms, upstream_atom)
    if terminal_n3:
        return terminal_n3
    heterocumulene = nitrogen_heterocumulene_role(mol, start_idx, exclude_atoms, upstream_atom)
    if heterocumulene is not None:
        return heterocumulene.prefix
    if (
        not is_double
        and not is_triple
        and next_atoms
        and mol.atoms[start_idx].total_h_count == 0
        and all(
            mol.atoms[nxt].symbol == "O" and mol.degree(nxt) == 1 and mol.atoms[nxt].total_h_count == 0
            for nxt in next_atoms
        )
    ):
        # N-nitroso / N-nitro on a nitrogen parent: the oxygens are the group, not ``oxoamino``.
        orders = sorted(mol.get_bond(start_idx, nxt).order for nxt in next_atoms)
        if orders == [2]:
            return "nitroso"
        if len(orders) == 2 and (mol.atoms[start_idx].charge == 1 or 2 in orders):
            return "nitro"
    if not next_atoms:
        if is_double:
            if is_cation or is_anion:
                prefix = charged_heteroatom_prefix("N", 1 if is_cation else -1, "double")
                if prefix is not None:
                    return prefix
            return "imino"
        if is_triple:
            return "nitrilo"
        if is_cation:
            return charged_heteroatom_prefix("N", 1, "single") or "ammonio"
        if is_anion:
            return charged_heteroatom_prefix("N", -1, "single") or "azanidyl"
        return unsubstituted_prefix("N") or "amino"

    upstream_supports_diazenyl = upstream_atom is not None and (
        mol.atoms[upstream_atom].is_carbon
        or (
            mol.atoms[upstream_atom].symbol == "N"
            and any(
                neighbor != start_idx and mol.get_bond(upstream_atom, neighbor).order == 2
                for neighbor in mol.get_neighbors(upstream_atom)
            )
        )
    )
    if upstream_order == 1 and upstream_supports_diazenyl and not is_cation and not is_anion and len(next_atoms) == 1:
        terminal = next_atoms[0]
        bond = mol.get_bond(start_idx, terminal)
        if mol.atoms[terminal].symbol == "N" and mol.atoms[terminal].charge == 0 and bond.order == 2:
            ligands = [n for n in mol.get_neighbors(terminal) if n != start_idx and mol.atoms[n].symbol != "H"]
            if len(ligands) <= 1 and all(mol.get_bond(terminal, n).order == 1 for n in ligands):
                branch = (
                    _branch_name_text(branch_namer, mol, ligands[0], exclude_atoms | {start_idx, terminal}, terminal)
                    if ligands
                    else ""
                )
                if branch or not ligands:
                    stereo = f"({bond.stereo})-" if bond.stereo in {"E", "Z"} else ""
                    modifier = format_multiplier(strip_outer_parentheses(branch), 1) if branch else ""
                    return f"({stereo}{modifier}diazenyl)"

    guanidino = _guanidino_prefix(mol, start_idx, next_atoms, exclude_atoms, branch_namer)
    if guanidino:
        return guanidino

    branches = []
    for nxt in next_atoms:
        c_oxygens = double_bonded_neighbors(mol, nxt, "O")
        c_sulfurs = double_bonded_neighbors(mol, nxt, "S")
        if mol.atoms[nxt].is_carbon and len(c_oxygens) == 1:
            # An acyl ligand is named as the acyl group it is: ``acetyl``, not
            # ``methylcarbonyl``.
            acyl = name_branch_or_none(mol, nxt, exclude_atoms | {start_idx}, start_idx, branch_namer)
            branches.append(acyl or "formyl")
        elif mol.atoms[nxt].is_carbon and len(c_sulfurs) == 1:
            branches.append(
                name_carbonyl_like_fragment(
                    mol,
                    nxt,
                    start_idx,
                    c_sulfurs,
                    exclude_atoms,
                    "carbonothioyl",
                    "methanethioyl",
                    branch_namer,
                    amino_base="carbamothioyl",
                )
            )
        else:
            # A charge-separated sulfonyl looks like a sulfinyl to the oxo count, so fall
            # back to the general namer, which classifies the oxido ligand too.
            s_oxygens = double_bonded_neighbors(mol, nxt, "O")
            sulfur_imide = ""
            if mol.atoms[nxt].symbol == "S" and s_oxygens and not _has_oxido_ligand(mol, nxt):
                sulfur_imide = _sulfur_imide_branch_name(mol, start_idx, nxt, exclude_atoms, s_oxygens, branch_namer)
            if sulfur_imide:
                branches.append(sulfur_imide)
            else:
                branch = _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx)
                if branch:
                    branches.append(branch)

    # A quaternary ammonio nitrogen cites its R/S inside the prefix, as a sulfaniumyl does.
    nitrogen = mol.atoms[start_idx]
    stereo_prefix_text = stereo_prefix(nitrogen) if is_cation and nitrogen.total_h_count == 0 else ""
    return format_amino_from_branches(branches, is_double, is_cation, is_anion, stereo_prefix_text)


def terminal_n3_prefix(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
) -> str:
    """Render terminal N-N-N charge-separated chains from ordered graph roles."""

    role = terminal_n3_substituent_role(mol, start_idx, exclude_atoms, upstream_atom)
    return role.key if role is not None else ""


def _has_oxido_ligand(mol: Molecule, atom_idx: int) -> bool:
    """Whether ``atom_idx`` is a four-coordinate centre whose oxo is a charge pair.
    Four ligands make ``[S+](=O)[O-]`` a charge-separated sulfonyl; three make it a real sulfinate."""

    if mol.degree(atom_idx) != 4:
        return False
    return any(
        mol.atoms[neighbor].symbol == "O"
        and mol.atoms[neighbor].charge == -1
        and mol.degree(neighbor) == 1
        and (bond := mol.get_bond(atom_idx, neighbor)) is not None
        and bond.order == 1
        for neighbor in mol.get_neighbors(atom_idx)
    )


def _sulfur_imide_branch_name(
    mol: Molecule,
    nitrogen: int,
    sulfur: int,
    exclude_atoms: set[int],
    s_oxygens: list[int],
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    """Render an N=S(=O)n branch without collapsing it to sulfo-amino acid wording."""

    n_s_bond = mol.get_bond(nitrogen, sulfur)
    if n_s_bond is None:
        return ""
    local_exclude = exclude_atoms | {nitrogen, sulfur} | set(s_oxygens)
    next_atoms = subgraph_neighbors(mol, sulfur, exclude_atoms, nitrogen, s_oxygens)
    stereo_prefix_text = stereo_prefix(mol.atoms[sulfur])

    if n_s_bond.order == 2:
        cyclic_name = _cyclic_sulfur_imide_ligand_name(mol, sulfur, nitrogen, next_atoms, s_oxygens)
        if cyclic_name:
            return cyclic_name
        branches = [
            br for nxt in next_atoms if (br := _branch_name_text(branch_namer, mol, nxt, local_exclude, sulfur))
        ]
        branches.extend(["oxo"] * len(s_oxygens))
        if not branches:
            return "sulfanylidene"
        if len(branches) == len(s_oxygens):
            return f"{format_counted_prefixes(branches)}sulfanylidene"
        return strip_outer_parentheses(
            format_lambda_substituent(mol, sulfur, branches, stereo_prefix_text, "sulfanylidene")
        )

    if not _has_at_most_one_further_ligand(mol, sulfur, {nitrogen, *s_oxygens}):
        return ""
    branch_idx = first_substituent_neighbor(mol, sulfur, {nitrogen, *s_oxygens})
    branch = name_branch_or_none(mol, branch_idx, local_exclude, sulfur, branch_namer)
    if branch:
        return f"{stereo_prefix_text}{sulfonyl_group_name(branch, sulfur_oxo_suffix(len(s_oxygens)))}"
    return "sulfo"


def _cyclic_sulfur_imide_ligand_name(
    mol: Molecule,
    sulfur: int,
    nitrogen: int,
    ring_roots: list[int],
    oxo_atoms: list[int],
) -> str:
    """Return a single cyclic S=N ligand name for simple saturated S-rings, which are one ring ligand
    rather than two alkyls.  Hetero and unsaturated variants are left to the general path."""

    if len(ring_roots) != 2:
        return ""
    path = _simple_carbon_path_between(mol, ring_roots[0], ring_roots[1], blocked={sulfur, nitrogen, *oxo_atoms})
    if not path:
        return ""
    ring_size = len(path) + 1
    parent = {
        3: "thiirane",
        4: "thietane",
        5: "thiolane",
        6: "thiane",
        7: "thiepane",
        8: "thiocane",
    }.get(ring_size)
    if not parent:
        return ""
    valence = substituent_bonding_number(mol, sulfur)
    prefixes = []
    if oxo_atoms:
        prefixes.append("oxo" if len(oxo_atoms) == 1 else f"{multipliers.basic(len(oxo_atoms))}oxo")
    prefix = "".join(f"1-{item}-" for item in prefixes)
    return f"{prefix}1lambda^{valence}-{elision.elide_terminal_e(parent, '-1-ylidene')}"


def _simple_carbon_path_between(mol: Molecule, start: int, end: int, blocked: set[int]) -> list[int]:
    queue: list[tuple[int, list[int]]] = [(start, [start])]
    seen = {start}
    while queue:
        atom_idx, path = queue.pop(0)
        if atom_idx == end:
            if all(mol.atoms[idx].is_carbon for idx in path) and all(
                mol.get_bond(a, b).order == 1 for a, b in zip(path, path[1:])
            ):
                return path
            return []
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor in blocked or neighbor in seen:
                continue
            bond = mol.get_bond(atom_idx, neighbor)
            if bond is None or bond.order != 1 or not mol.atoms[neighbor].is_carbon:
                continue
            seen.add(neighbor)
            queue.append((neighbor, path + [neighbor]))
    return []


def charged_heteroatom_prefix(symbol: str, charge: int, bond_kind: str) -> str | None:
    sign = "+" if charge > 0 else "-"
    return RULES.charges.heteroatom_charge_prefixes.get(f"{symbol}:{sign}:{bond_kind}")


def name_sulfur_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    is_double = upstream_bond_order(mol, start_idx, upstream_atom) == 2
    s_oxygens = central_oxo_substituent_excluded_ligand_atoms(mol, start_idx, exclude_atoms)
    s_nitrogens = [n for n in double_bonded_neighbors(mol, start_idx, "N") if n != upstream_atom]
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom, s_oxygens + s_nitrogens)
    stereo_prefix_text = stereo_prefix(mol.atoms[start_idx])
    class_prefix = central_oxo_substituent_prefix_for_center(mol, start_idx, exclude_atoms)

    if len(s_oxygens) == 1 and len(s_nitrogens) == 1:
        suffix = "sulfonimidoyl" + ("idene" if is_double else "")
        n_substituent = _single_imino_n_substituent_name(
            mol,
            s_nitrogens[0],
            exclude_atoms | {start_idx} | set(s_oxygens),
            branch_namer,
        )
        if not next_atoms:
            return f"{stereo_prefix_text}{n_substituent}{suffix}"
        if len(next_atoms) == 1:
            branch = name_branch_or_none(
                mol,
                next_atoms[0],
                exclude_atoms | {start_idx} | set(s_oxygens) | set(s_nitrogens),
                start_idx,
                branch_namer,
            )
            if branch and n_substituent:
                return f"({stereo_prefix_text}{n_substituent}S-{strip_outer_parentheses(branch)}{suffix})"
            return f"({stereo_prefix_text}{branch}{suffix})" if branch else f"{stereo_prefix_text}{suffix}"
        branches = [
            br
            for nxt in next_atoms
            if (
                br := _branch_name_text(
                    branch_namer, mol, nxt, exclude_atoms | {start_idx} | set(s_oxygens) | set(s_nitrogens), start_idx
                )
            )
        ]
        branches.extend(["oxo"] * len(s_oxygens))
        branches.extend(["imino"] * len(s_nitrogens))
        return format_lambda_substituent(
            mol, start_idx, branches, stereo_prefix_text, "sulfanylidene" if is_double else "sulfanyl"
        )

    if s_oxygens:
        suffix = (class_prefix or sulfur_oxo_suffix(len(s_oxygens))) + ("idene" if is_double else "")
        if not next_atoms:
            return f"{stereo_prefix_text}{suffix}"
        if len(next_atoms) == 1:
            branch = name_branch_or_none(
                mol, next_atoms[0], exclude_atoms | {start_idx} | set(s_oxygens), start_idx, branch_namer
            )
            if not branch:
                return f"{stereo_prefix_text}{suffix}"
            # A retained one-word shorthand (``tosyl``) reads unambiguously bare;
            # a composed ``methylsulfonyl`` still needs its parentheses.
            retained = retained_sulfonyl_group(branch, suffix)
            if retained is not None:
                return f"{stereo_prefix_text}{retained}"
            contracted = contracted_sulfonyl_group(branch, suffix)
            if contracted is not None:
                # One retained word reads bare; a ligand in front of it needs the enclosure back,
                # or ``dimethylsulfamoyl`` reads as two methyls on the nitrogen.
                bare = any(contracted == name for _, _, name in RULES.heteroatoms.sulfonyl_ligand_contractions)
                return f"{stereo_prefix_text}{contracted}" if bare else f"({stereo_prefix_text}{contracted})"
            return f"({stereo_prefix_text}{branch}{suffix})"
        branches = [
            br
            for nxt in next_atoms
            if (
                br := _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx} | set(s_oxygens), start_idx)
            )
        ]
        branches.extend(["oxo"] * len(s_oxygens))
        return format_lambda_substituent(
            mol, start_idx, branches, stereo_prefix_text, "sulfanylidene" if is_double else "sulfanyl"
        )

    if s_nitrogens:
        base = "sulfanylidene" if is_double else "sulfanyl"
        imino_ligands = [
            _imino_ligand_name(
                mol,
                nitrogen,
                exclude_atoms | {start_idx} | set(s_nitrogens),
                branch_namer,
            )
            for nitrogen in s_nitrogens
        ]
        if not next_atoms:
            return f"{stereo_prefix_text}{format_center_ligands(imino_ligands, sort_key=substituent_sort_key)}{base}"
        branches = [
            br
            for nxt in next_atoms
            if (
                br := _branch_name_text(
                    branch_namer, mol, nxt, exclude_atoms | {start_idx} | set(s_nitrogens), start_idx
                )
            )
        ]
        branches = [*imino_ligands, *branches]
        if not is_double and len(next_atoms) == 1 and len(s_nitrogens) == 1:
            return f"({stereo_prefix_text}{format_center_ligands(branches, sort_key=substituent_sort_key)}{base})"
        return format_lambda_substituent(mol, start_idx, branches, stereo_prefix_text, base)

    if not next_atoms:
        if not is_double and mol.atoms[start_idx].charge > 0:
            return f"{stereo_prefix_text}sulfaniumyl"

        if is_double or _is_charge_normalized_chalcogenido(mol, upstream_atom, start_idx):
            return "thioxo"
        if mol.atoms[start_idx].charge == -1:
            return charged_heteroatom_prefix("S", -1, "single") or "sulfido"
        return f"{stereo_prefix_text}{styled_thiol_prefix(unsubstituted_prefix('S') or 'sulfanyl')}"

    if len(next_atoms) == 1:
        branch = _branch_name_text(branch_namer, mol, next_atoms[0], exclude_atoms | {start_idx}, start_idx)
        if not is_double and mol.atoms[start_idx].charge > 0:
            return f"({stereo_prefix_text}{branch}sulfaniumyl)" if branch else f"{stereo_prefix_text}sulfaniumyl"
        if branch in SIMPLE_SULFANYL_PREFIXES:
            return f"({stereo_prefix_text}{branch}sulfanyl)"
        if branch:
            return format_element_substituent(stereo_prefix_text, branch, "sulfanyl", is_double=is_double)
        return f"{stereo_prefix_text}{'sulfanylidene' if is_double else styled_thiol_prefix('sulfanyl')}"

    branches = [
        br
        for nxt in next_atoms
        if (br := _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx))
    ]
    if not is_double and mol.atoms[start_idx].charge > 0:
        return f"({stereo_prefix_text}{format_center_ligands(branches, sort_key=substituent_sort_key)}sulfaniumyl)"
    return format_lambda_substituent(
        mol, start_idx, branches, stereo_prefix_text, "sulfanylidene" if is_double else "sulfanyl"
    )


def name_chalcogen_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    simple_prefixes: set[str],
    element_suffix: str,
    oxo_prefix: str,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    is_double = upstream_bond_order(mol, start_idx, upstream_atom) == 2
    oxo_ligands = central_oxo_substituent_excluded_ligand_atoms(mol, start_idx, exclude_atoms)
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom, oxo_ligands)
    stereo_prefix_text = stereo_prefix(mol.atoms[start_idx])
    if oxo_ligands:
        suffix = (
            central_oxo_substituent_prefix_for_center(mol, start_idx, exclude_atoms)
            or unsubstituted_prefix(mol.atoms[start_idx].symbol, len(oxo_ligands))
            or element_suffix
        )
        if not next_atoms:
            return f"{stereo_prefix_text}{suffix}"
        branches = [
            br
            for nxt in next_atoms
            if (
                br := _branch_name_text(
                    branch_namer, mol, nxt, exclude_atoms | {start_idx} | set(oxo_ligands), start_idx
                )
            )
        ]
        branches.extend(["oxo"] * len(oxo_ligands))
        return format_lambda_substituent(
            mol, start_idx, branches, stereo_prefix_text, element_suffix + ("idene" if is_double else "")
        )
    if not next_atoms:
        if not is_double and mol.atoms[start_idx].charge < 0:
            anion_prefix = {"Se": "selenido", "Te": "tellurido"}.get(mol.atoms[start_idx].symbol)
            if anion_prefix:
                return f"{stereo_prefix_text}{anion_prefix}"
        return (
            oxo_prefix
            if is_double
            else f"{stereo_prefix_text}{unsubstituted_prefix(mol.atoms[start_idx].symbol) or element_suffix}"
        )
    if len(next_atoms) == 1:
        branch = _branch_name_text(branch_namer, mol, next_atoms[0], exclude_atoms | {start_idx}, start_idx)
        if branch and substituent_bonding_number(mol, start_idx) != mol.atoms[start_idx].element.standard_valence:
            return format_lambda_substituent(
                mol, start_idx, [branch], stereo_prefix_text, element_suffix + ("idene" if is_double else "")
            )
        if branch in simple_prefixes:
            return f"({stereo_prefix_text}{branch}{element_suffix})"
        if branch:
            return format_element_substituent(stereo_prefix_text, branch, element_suffix, is_double=is_double)
        return f"{stereo_prefix_text}{element_suffix + ('idene' if is_double else '')}"
    branches = [
        br
        for nxt in next_atoms
        if (br := _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx))
    ]
    return format_lambda_substituent(
        mol, start_idx, branches, stereo_prefix_text, element_suffix + ("idene" if is_double else "")
    )


def name_pnictogen_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
    symbol: str = "P",
) -> str:
    """Name a group-15 centre and its ligands.  Arsenic and antimony take phosphorus's shape and share
    this path, differing only in the prefixes the tables give back."""
    upstream_order = upstream_bond_order(mol, start_idx, upstream_atom)
    multiple_bond_suffix = {2: "idene", 3: "idyne"}.get(upstream_order, "")
    p_oxygens = central_oxo_substituent_excluded_ligand_atoms(mol, start_idx, exclude_atoms)
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom, p_oxygens)
    stereo_prefix_text = stereo_prefix(mol.atoms[start_idx])
    named_class = central_oxo_substituent_prefix_for_center(mol, start_idx, exclude_atoms)

    deficient = None if named_class else ligand_deficient_prefix(symbol, len(p_oxygens) or 0)
    if deficient is None and not named_class and p_oxygens:
        deficient = ligand_deficient_prefix(symbol, 1)
    if deficient is not None and len(next_atoms) >= 2:
        deficient = None
    suffix = (
        named_class
        or deficient
        or unsubstituted_prefix(symbol, len(p_oxygens))
        or unsubstituted_prefix(symbol, 1 if p_oxygens else 0)
    ) + multiple_bond_suffix
    if not next_atoms:
        return f"{stereo_prefix_text}{suffix}"
    branches = [
        br
        for nxt in next_atoms
        if (br := _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx} | set(p_oxygens), start_idx))
    ]
    atom = mol.atoms[start_idx]

    all_single = all(mol.get_bond(start_idx, n).order == 1 for n in mol.get_neighbors(start_idx))
    bond_kind = {1: "single", 2: "double", 3: "triple"}.get(upstream_order, "single")
    charge_is_locally_balanced = any(
        _is_charge_normalized_chalcogenido(mol, start_idx, neighbor) for neighbor in mol.get_neighbors(start_idx)
    )
    charged_suffix = (
        charged_heteroatom_prefix(symbol, atom.charge, bond_kind)
        if atom.charge and not charge_is_locally_balanced
        else None
    )
    if charged_suffix is not None:
        suffix = charged_suffix
    if (
        all_single
        and not p_oxygens
        and atom.charge == 0
        and substituent_bonding_number(mol, start_idx) > atom.element.standard_valence
    ):
        return format_lambda_substituent(mol, start_idx, branches, stereo_prefix_text, suffix)
    return f"({stereo_prefix_text}{format_center_ligands(branches, sort_key=substituent_sort_key)}{suffix})"


def name_group_13_14_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    is_double = upstream_bond_order(mol, start_idx, upstream_atom) == 2
    base_suffix = unsubstituted_prefix(mol.atoms[start_idx].symbol) or (
        "silyl" if mol.atoms[start_idx].symbol == "Si" else "boryl"
    )
    suffix = base_suffix + ("idene" if is_double else "")
    iso_prefix = format_functional_prefix_isotopes(mol, {start_idx})
    labeled_suffix = f"{iso_prefix}{suffix}"
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom)
    if not next_atoms:
        return labeled_suffix
    branches = [
        br
        for nxt in next_atoms
        if (br := _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx))
    ]
    if not branches:
        return labeled_suffix
    return f"({format_center_ligands(branches, sort_key=substituent_sort_key)}{labeled_suffix})"


def name_halogen_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    symbol = mol.atoms[start_idx].symbol
    charge = mol.atoms[start_idx].charge
    next_atoms = subgraph_neighbors(mol, start_idx, exclude_atoms, upstream_atom)
    if not next_atoms:
        if charge != 0:
            return ""
        prefix = HALOGEN_PREFIXES[symbol]
        isotope = mol.atoms[start_idx].isotope
        return f"({isotope}{symbol}){prefix}" if isotope is not None else prefix
    # An oxohalogen's charge-separated terminal oxygens are oxo ligands in
    # the neutral lambda hydride. Convert only a completely balanced set.
    oxo_atoms = {
        nxt
        for nxt in next_atoms
        if mol.atoms[nxt].symbol == "O" and _is_charge_normalized_chalcogenido(mol, start_idx, nxt)
    }
    if len(oxo_atoms) != charge:
        oxo_atoms = set()
    if charge != 0 and len(oxo_atoms) != charge:
        return ""
    branches = [
        br
        for nxt in next_atoms
        if (
            br := "oxo"
            if nxt in oxo_atoms
            else _branch_name_text(branch_namer, mol, nxt, exclude_atoms | {start_idx}, start_idx)
        )
    ]
    # Each oxo ligand replaced a charge-separated bond, so it still counts
    # toward the neutral hydride's bonding number even though the bond order
    # no longer says so.
    valence = sum(mol.get_bond(start_idx, n).order for n in mol.get_neighbors(start_idx)) + len(oxo_atoms)
    return f"({format_center_ligands(branches, sort_key=substituent_sort_key)}lambda^{valence}-{HALOGEN_LAMBDA_SUFFIXES[symbol]})"


def name_heteroatom_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str | None:
    """Name supported heteroatom-starting recursive fragments.
    Return None for an unsupported heteroatom and "" when a ligand branch cannot be named."""

    try:
        return _name_supported_heteroatom_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    except _UnnamedBranch:
        return ""


def _name_supported_heteroatom_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    upstream_atom: int | None,
    branch_namer: RecursiveSubgraphNamer,
) -> str | None:
    symbol = mol.atoms[start_idx].symbol
    if symbol in HALOGEN_PREFIXES:
        return name_halogen_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    if symbol == "O":
        return name_oxygen_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    if symbol == "N":
        return name_nitrogen_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    if symbol == "S":
        return name_sulfur_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    if symbol == "Se":
        return name_chalcogen_subgraph(
            mol, start_idx, exclude_atoms, upstream_atom, SIMPLE_SELANYL_PREFIXES, "selanyl", "selenoxo", branch_namer
        )
    if symbol == "Te":
        return name_chalcogen_subgraph(
            mol, start_idx, exclude_atoms, upstream_atom, set(), "tellanyl", "telluroxo", branch_namer
        )
    if symbol in {"P", "As", "Sb"}:
        return name_pnictogen_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer, symbol)
    if symbol in {"Si", "Ge", "Sn", "Pb", "B"}:
        return name_group_13_14_subgraph(mol, start_idx, exclude_atoms, upstream_atom, branch_namer)
    return None


def _guanidino_prefix(
    mol: Molecule,
    start_idx: int,
    next_atoms: list[int],
    exclude_atoms: set[int],
    branch_namer: RecursiveSubgraphNamer,
) -> str:
    """``R-NH-C(=NR')-NR''2`` hanging off the parent by its amine nitrogen: ``guanidino``.

    P-66.4.1.2.1.3 numbers guanidine 1,2,3 with the imino nitrogen at 2; the attachment nitrogen
    is 1.  ChemDraw and OPSIN both read this form, unlike a spelled-out ``(imino)(amino)methyl)amino``.
    """

    if mol.atoms[start_idx].charge:
        return ""
    carbons = [
        n
        for n in next_atoms
        if mol.atoms[n].is_carbon
        and mol.degree(n) == 3
        and mol.get_bond(start_idx, n).order == 1
        and all(mol.atoms[x].symbol == "N" for x in mol.get_neighbors(n))
    ]
    if len(carbons) != 1:
        return ""
    carbon = carbons[0]
    neighbors = [n for n in mol.get_neighbors(carbon) if n != start_idx]
    if len(neighbors) != 2 or any(mol.atoms[n].charge for n in neighbors):
        return ""
    from .chains import get_cyclic_atoms

    cyclic = get_cyclic_atoms(mol)
    if carbon in cyclic or start_idx in cyclic or any(n in cyclic for n in neighbors):
        return ""
    imino = next((n for n in neighbors if mol.get_bond(carbon, n).order == 2), None)
    amine = next((n for n in neighbors if mol.get_bond(carbon, n).order == 1), None)
    if imino is None or amine is None or imino in exclude_atoms or amine in exclude_atoms:
        return ""
    # Ring nitrogens and N-N / N-O nitrogens keep the systematic spelling.
    for nitrogen in (start_idx, imino, amine):
        for x in mol.get_neighbors(nitrogen):
            if x == carbon:
                continue
            if not mol.atoms[x].is_carbon and mol.atoms[x].symbol != "H":
                return ""
            if mol.get_bond(nitrogen, x).order != 1:
                return ""
    locants_by_name: dict[str, list[str]] = {}
    blocked = exclude_atoms | {start_idx, carbon, imino, amine}
    for nitrogen, locant in ((start_idx, "1"), (imino, "2"), (amine, "3")):
        for x in mol.get_neighbors(nitrogen):
            if x == carbon or x in exclude_atoms or mol.atoms[x].symbol == "H":
                continue
            if nitrogen == start_idx and x not in next_atoms:
                continue
            name = branch_namer(mol, x, blocked, upstream_atom=nitrogen)
            if isinstance(name, tuple):
                name = name[0]
            if not name:
                return ""
            locants_by_name.setdefault(str(name), []).append(locant)
    if not locants_by_name:
        return "guanidino"

    parts = []
    for name in sorted(locants_by_name, key=substituent_sort_key):
        locants = locants_by_name[name]
        parts.append(
            f"{','.join(locants)}-{format_multiplier(name, len(locants), safe_enclose=is_complex_prefix(name))}"
        )
    bond = mol.get_bond(carbon, imino)
    stereo = f"({bond.stereo})-" if bond.stereo in {"E", "Z"} else ""
    return f"({stereo}{'-'.join(parts)}guanidino)"
