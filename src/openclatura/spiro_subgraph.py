"""Graph-backed adaptation of numbered component parents to spiro sides."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace

from .assembly_parts import AssemblyParts, SubstituentItem, rendered_substituent_text
from .fusion.context import reset_fusion_mode, set_fusion_mode
from .fusion.model import FusionMode
from .graph_kernel import biconnected_edge_components
from .molecule import Molecule, edges_within_atoms
from .spiro_assembly import SpiroAssembly


class _UnavailableSpiroParent(Exception):
    """The selected component cannot prove the requested spiro junction."""


def _plan_spiro_parent(mol, selection, intent, substituents, *, junction, required_core, **parent_options):
    from .component_namer import build_component_parent_plan
    from .fusion.context import current_fusion_mode
    from .fusion.wrappers import plan_fusion_spiro_side
    from .parent_pipeline import build_parent_assembly_plan

    core = selection.atom_set
    if junction not in core:
        raise _UnavailableSpiroParent
    if required_core is not None:
        if core != required_core:
            raise _UnavailableSpiroParent
        proof = plan_fusion_spiro_side(mol, core, junction, mode=current_fusion_mode())
        if proof is None:
            raise _UnavailableSpiroParent
        return build_parent_assembly_plan(mol, selection, intent, substituents, parent_hydride=proof.parent.hydride)

    # A spiro atom may carry the relocated indicated hydrogen of the isolated
    # retained hydride. Preserve that audited identity before fusion fallback.
    if not parent_options.get("retained_name"):
        import re

        from .retained_graph_templates import match_retained_graph_templates
        from .rules.retained import parent_metadata

        matches = [
            match
            for match in match_retained_graph_templates(
                mol, core, allow_nonaromatic=True, allow_relocated_indicated_h=True
            )
            if match.indicated_h and all(match.locant_to_atom[locant] == junction for locant in match.indicated_h)
        ]
        if matches:
            first = matches[0]
            base = re.sub(r"^(?:\d+[a-z]?H,)*\d+[a-z]?H-", "", first.template.name)
            name = ",".join(locant + "H" for locant in first.indicated_h) + "-" + base
            metadata = parent_metadata(first.template.name)
            if metadata is not None:
                metadata = replace(metadata, default_indicated_h=first.indicated_h, relocated_indicated_h=True)
            parent_options.update(
                retained_name=name,
                locant_maps=[
                    m.atom_to_locant
                    for m in matches
                    if m.template.name == first.template.name and m.indicated_h == first.indicated_h
                ],
                retained_parent_metadata=metadata,
            )

    # The junction outranks detachable groups. Include the latter in the
    # tie-break without adding fictitious substituents to the assembled parts.
    numbering_substituents = {atom: list(items) for atom, items in substituents.items()}
    for atom in intent.principal_atoms:
        numbering_substituents.setdefault(atom, []).append(SubstituentItem(name="", locants=[]))
    intent = replace(intent, principal_atoms=(junction,))
    # Saturated multiheteroatom sides cite primed skeletal replacement prefixes
    # on the carbon ring, instead of an independently named heterocycle.
    if (
        selection.is_ring
        and not (selection.is_bicycle or selection.is_polycycle or selection.is_spiro)
        and sum(not mol.atoms[atom].is_carbon for atom in core) > 1
        and all(bond.order == 1 for bond in mol.bonds.values() if bond.u in core and bond.v in core)
    ):
        parent_options.update(retained_name=None, locant_maps=None, retained_parent_metadata=None)
    return build_component_parent_plan(mol, selection, intent, numbering_substituents, **parent_options)


def plan_graph_spiro_side(
    mol: Molecule,
    side_atoms: set[int],
    junction: int,
    *,
    required_core: set[int] | None = None,
    _prefix_only: bool = False,
) -> SpiroAssembly | None:
    """Project one shared component pipeline with junction-aware numbering."""
    from .assembly_spiro import spiro_assembly_from_parts
    from .chains import find_ring_systems
    from .component_namer import name_component
    from .namer import _assemble_parent_name, _spiro_subgraph_assembly, name_subgraph
    from .parent_selection import select_principal_parent

    if junction not in side_atoms:
        return None

    captured: AssemblyParts | None = None
    render_parent: Callable[[AssemblyParts], str] | None = None

    def select_parent(component_mol, exclude_atoms, principal_atoms):
        systems = find_ring_systems(component_mol, exclude_atoms, separate_spiro_components=True)
        candidates = [system for system in systems if junction in system.atoms]
        selection = select_principal_parent(component_mol, [], candidates, [junction])
        return selection.with_fixed_start(selection.requires_fixed_substituent_start) if selection else None

    def plan_parent(component_mol, selection, intent, substituents, **options):
        return _plan_spiro_parent(
            component_mol,
            selection,
            intent,
            substituents,
            junction=junction,
            required_core=required_core,
            **options,
        )

    def capture(component_mol, parts, path, get_loc, **kwargs):
        nonlocal captured, render_parent
        # Assembly mutates parts. Keep the component-local proof before any
        # rendering, not the parts of a recursively assembled acid fragment.
        # The enclosing spiro numbers its components against the name this
        # projection returns, so the name must not be re-ordered here (P-24.5.1
        # applies to the completed assembly, not to a component of one).
        parts.is_spiro_side_projection = True
        if set(component_mol.atoms) == side_atoms:
            captured = deepcopy(parts)

            def render_parent(local):
                return rendered_substituent_text(
                    _assemble_parent_name(component_mol, local, path, get_loc, emit_metadata=False)
                )

        return _assemble_parent_name(component_mol, parts, path, get_loc, **kwargs)

    side_mol = _project_spiro_side_molecule(mol, side_atoms, junction)
    try:
        name_component(
            side_mol,
            set(side_atoms),
            is_substituent=_prefix_only
            or required_core is not None
            or _polycyclic_side_core(side_mol, side_atoms, junction) is not None,
            name_subgraph=name_subgraph,
            name_spiro_subgraph=_spiro_subgraph_assembly,
            assemble_parent_name=capture,
            parent_plan_builder=plan_parent,
            parent_selector=select_parent,
            return_tree=True,
            omit_redundant_locants=False,
        )
    except _UnavailableSpiroParent:
        return None
    parts = captured
    # A shortcut without structured numbering is not a junction-locant proof.
    if parts is None:
        return None
    locants = parts.parent_atom_ids_by_locant
    if set(locants.values()) != parts.parent_atom_ids or len(locants) != len(parts.parent_atom_ids):
        return None
    junction_locant = next((locant for locant, atom in locants.items() if atom == junction), None)
    if junction_locant is None:
        return None
    for item in parts.substituents:
        if item.spiro is None or item.spiro.side_parts is not None or len(item.locants) != 1:
            continue
        nested_junction = locants.get(str(item.locants[0]))
        if nested_junction is None:
            return None
        nested = plan_graph_spiro_side(side_mol, set(item.atom_ids) | {nested_junction}, nested_junction)
        if nested is None:
            return None
        item.spiro = replace(nested, parent_locant=str(item.locants[0]))
    result = spiro_assembly_from_parts(parts, junction_locant, render_parent=render_parent)
    if result is None and parts.principal_group is not None and not _prefix_only:
        # A side suffix that cannot join the whole spiro suffix set must be
        # re-perceived as prefixes, including its attached ligands and H state.
        return plan_graph_spiro_side(mol, side_atoms, junction, required_core=required_core, _prefix_only=True)
    return result


def _project_spiro_side_molecule(mol: Molecule, side_atoms: set[int], junction: int) -> Molecule:
    """Cap the isolated parent at a neutral carbon spiro boundary."""

    side = mol.subgraph(side_atoms)
    atom = mol.atoms[junction]
    neighbors = set(mol.get_neighbors(junction))
    if (
        atom.is_carbon
        and not atom.charge
        and not atom.is_aromatic
        and not atom.total_h_count
        and not atom.explicit_h_count
        and len(neighbors & side_atoms) == 2
        and len(neighbors - side_atoms) == 2
        and all(mol.get_bond(junction, other).order == 1 for other in neighbors)
    ):
        # The isolated hydride owns two H in place of the other spiro ring.
        # Keeping the original zero H would invalidate its bond-state proof.
        side.update_atom(junction, total_h_count=2)
    return side


def _polycyclic_side_core(mol: Molecule, side_atoms: set[int], junction: int) -> set[int] | None:
    edges = edges_within_atoms(mol, set(side_atoms))
    cores = []
    for block in biconnected_edge_components(side_atoms, edges):
        atoms = {atom for edge in block for atom in edge}
        if junction in atoms and len(block) > len(atoms):
            cores.append(atoms)
    return cores[0] if len(cores) == 1 else None


def _has_retained_fused_parent(mol: Molecule, core: set[int]) -> bool:
    """Whether the ring system carries a retained parent of its own.

    A retained fused parent outranks a name assembled from fusion components,
    so a side that has one is named by the ordinary component pipeline rather
    than from a fusion proof. Only a template whose own name carries no fusion
    descriptor counts: the registry also holds constructed parents such as
    5H-cyclopenta[b]pyridine, which this proof is precisely what names.
    """

    from .retained_fused_templates import match_retained_graph_templates

    return any(
        "[" not in match.template.name
        for match in match_retained_graph_templates(mol, core, allow_nonaromatic=True, allow_relocated_indicated_h=True)
    )


def plan_substituted_fusion_spiro_side(
    mol: Molecule, side_atoms: set[int], junction: int, *, mode: FusionMode | str
) -> SpiroAssembly | None:
    """Accept a complete fusion proof selected by the shared parent pipeline."""
    if FusionMode(mode) in {FusionMode.DISABLED, FusionMode.LEGACY}:
        return None
    core = _polycyclic_side_core(mol, side_atoms, junction)
    if core is None:
        return None
    if _has_retained_fused_parent(mol, core):
        return None
    token = set_fusion_mode(mode)
    try:
        return plan_graph_spiro_side(mol, side_atoms, junction, required_core=core)
    finally:
        reset_fusion_mode(token)
