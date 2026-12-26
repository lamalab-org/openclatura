"""Connected-component naming pipeline."""

from collections.abc import Callable

from .additive import add_indicated_hydrogens
from .assembly_parts import (
    AssemblyParts,
    NameAtomBinding,
    SubstituentItem,
    UnsaturationItem,
    split_rendered_substituent_name,
)
from .chains import find_all_carbon_paths, find_ring_systems, get_cyclic_atoms
from .chalcogen_roles import FunctionalFamily
from .component_group_rules import (
    exclude_nonparent_group_atoms,
    principal_involved_atoms,
    retarget_external_carbonyl_groups,
)
from .component_modifiers import add_component_front_modifiers, add_component_n_substituents
from .functional_prefixes import collect_component_prefix_substituents
from .locant_elision import apply_redundant_locant_elision
from .molecule import DecisionTrace, Molecule, TracePhase, bond_ids_within, charged_atoms
from .name_assembly import NameAssemblyResult, assert_final_name_assembly, token_span_trace_data
from .name_bindings import binding_trace_data, refresh_name_atom_bindings
from .naming_audit import UnnamedAtomError, assert_component_fully_named
from .naming_context import ComponentNamingState, NamingIntent
from .naming_protocols import RecursiveSubgraphNamer
from .nomenclature import FunctionalGroupCapability, PrincipalCitationMode
from .parent_pipeline import (
    build_parent_assembly_plan,
    resolve_parent_hydride_plan,
    resolve_retained_parent,
)
from .parent_selection import select_principal_parent
from .perception import PerceivedGroup
from .principal_groups import (
    add_component_principal_group,
    component_groups,
    component_principal_key,
    filter_component_groups_to_parent,
    partition_principal_and_prefix_groups,
)
from .retained_fused_production import production_retained_fused_parent
from .retained_name_policy import retained_parent_output_name
from .rules import elements as _elements
from .special_cases import (
    SpecialComponentName,
    single_atom_component_name,
    structural_replacement_parent_result,
    try_name_anhydride_component_result,
)
from .spiro_assembly import SpiroAssembly
from .stereo_audit import audit_stereochemistry
from .subgraph_tools import (
    add_parent_features,
    emit_bond_stereo,
    find_spiro_side_pair,
    spiro_side_component,
    subgraph_component,
)
from .substituent_tokens import graph_bound_substituent_tokens
from .trace_helpers import (
    add_substituent_traces,
    assembly_substituent_tree,
    assembly_trace_segments,
    build_shortcut_tree_node,
    decision_trace_data,
    functional_group_descriptor_data,
    functional_group_trace_data,
    trace_decision,
)

SpiroSubgraphNamer = Callable[[Molecule, int, set[int]], SpiroAssembly]
ParentAssembler = Callable[..., str]

# Opt-in observer invoked with (mol, component_atoms, parts) after name-atom
# bindings are refreshed for a component.  Default ``None`` means zero overhead;
# the OPSIN-free reconstruction self-audit installs one via
# ``openclatura.audit.capture_component_audits``.
COMPONENT_AUDIT_HOOK: Callable[[Molecule, set[int], object], None] | None = None


def _functional_class_linkage_defers_to_principal_group(
    groups: list[PerceivedGroup], principal_key: str | None
) -> bool:
    """Keep composable linkage classes below a renderable principal group.

    Whole-component functional-class names are useful fallbacks, but a
    non-principal descriptor must not bypass the ordinary principal-group
    pipeline.
    """

    if principal_key is None:
        return False
    principal_groups = [group for group in groups if group.is_principal_candidate]
    functional_classes = [
        group
        for group in groups
        if not group.is_principal_candidate
        and group.descriptor is not None
        and group.descriptor.family
        in {
            FunctionalFamily.PEROXIDE,
            FunctionalFamily.NITROGEN_CHALCOGENIDE,
        }
    ]
    return any(
        principal.atom_ids.isdisjoint(functional_class.atom_ids)
        for principal in principal_groups
        for functional_class in functional_classes
    )


def _blocking_suffix_defers_to_chain_parent(
    mol: Molecule,
    component_atoms: set[int],
    principal_groups: list[PerceivedGroup],
    structural_parent_result: SpecialComponentName | None,
) -> bool:
    """Keep a senior heteroatom-chain parent when the suffix is only one part of the skeleton."""

    if structural_parent_result is None or structural_parent_result.audit_chain is None:
        return False
    characteristic_atoms = {
        atom_idx
        for group in principal_groups
        if group.resolved_rule is not None
        and group.resolved_rule.has_capability(FunctionalGroupCapability.BLOCKS_STRUCTURAL_PARENT)
        for atom_idx in (group.descriptor.atom_ids if group.descriptor is not None else group.atom_ids)
    }
    return any(
        atom_idx not in characteristic_atoms
        and not mol.atoms[atom_idx].is_carbon
        and mol.atoms[atom_idx].symbol != "H"
        and mol.degree(atom_idx) > 1
        for atom_idx in component_atoms
    )


def select_component_parent(mol: Molecule, exclude_atoms: set[int], principal_carbons: list[int]):
    """Select the parent chain or ring system for a connected component."""

    chains = find_all_carbon_paths(mol, exclude_atoms)
    ring_systems = find_ring_systems(mol, exclude_atoms)
    if not chains and not ring_systems:
        return None
    return select_principal_parent(mol, chains, ring_systems, principal_carbons)


def build_component_parent_plan(mol, selection, intent, substituents, **parent_options):
    """Resolve and number the parent before perceiving its assembly features."""
    parent = resolve_parent_hydride_plan(mol, selection, **parent_options)
    return build_parent_assembly_plan(mol, selection, intent, substituents, parent_hydride=parent)


def collect_component_branch_substituents(
    mol: Molecule,
    parent_path: list[int],
    subst_mapping: dict[int, list[SubstituentItem]],
    handled_prefix_atoms: set[int],
    principal_involved_atom_ids: set[int],
    base_exclude: set[int],
    sub_exclude: set[int],
    *,
    name_subgraph: RecursiveSubgraphNamer,
    name_spiro_subgraph: SpiroSubgraphNamer,
    emit_metadata: bool = True,
) -> None:
    """Collect ordinary branch and spiro substituents from the component parent."""

    main_set = set(parent_path)
    for c_idx in parent_path:
        n_subs = [
            n_idx
            for n_idx in mol.get_neighbors(c_idx)
            if n_idx not in main_set
            and n_idx not in principal_involved_atom_ids
            and n_idx not in handled_prefix_atoms
            and n_idx not in base_exclude
        ]

        spiro_pair = find_spiro_side_pair(mol, c_idx, n_subs, main_set, base_exclude)
        if spiro_pair:
            sub_comp = spiro_side_component(mol, c_idx, spiro_pair[0], main_set, base_exclude)
            subst_mapping.setdefault(c_idx, []).append(
                SubstituentItem(
                    name="",
                    locants=[],
                    atom_ids=sub_comp - {c_idx},
                    bond_ids=bond_ids_within(mol, sub_comp),
                    charge_atom_ids=charged_atoms(mol, sub_comp - {c_idx}),
                    spiro=name_spiro_subgraph(mol, c_idx, sub_comp),
                )
            )
            handled_prefix_atoms.update(sub_comp - {c_idx})
            n_subs = [n for n in n_subs if n not in sub_comp]

        for n_idx in n_subs:
            if n_idx not in main_set and n_idx not in principal_involved_atom_ids and n_idx not in handled_prefix_atoms:
                branch_decisions = DecisionTrace() if emit_metadata else None
                if emit_metadata:
                    branch_name, branch_trace, branch_tree = name_subgraph(
                        mol,
                        n_idx,
                        sub_exclude | main_set,
                        upstream_atom=c_idx,
                        return_trace=True,
                        return_tree=True,
                        decision_trace=branch_decisions,
                    )
                else:
                    branch_name = name_subgraph(
                        mol,
                        n_idx,
                        sub_exclude | main_set,
                        upstream_atom=c_idx,
                    )
                    branch_trace = []
                    branch_tree = None
                branch_name, outer_parentheses_optional = split_rendered_substituent_name(branch_name)
                if branch_name:
                    branch_exclude = sub_exclude | main_set
                    branch_atoms = subgraph_component(mol, n_idx, branch_exclude)
                    subst_mapping.setdefault(c_idx, []).append(
                        SubstituentItem(
                            name=branch_name,
                            locants=[],
                            outer_parentheses_optional=outer_parentheses_optional,
                            atom_ids=branch_atoms,
                            bond_ids=bond_ids_within(mol, branch_atoms | {c_idx}),
                            charge_atom_ids=charged_atoms(mol, branch_atoms),
                            emitted_tokens=(
                                graph_bound_substituent_tokens(
                                    mol,
                                    n_idx,
                                    branch_atoms,
                                    branch_name,
                                    c_idx,
                                    branch_exclude,
                                    name_subgraph,
                                )
                                if emit_metadata
                                else ()
                            ),
                            trace_segments=branch_trace if emit_metadata else [],
                            nested_decisions=decision_trace_data(branch_decisions) if emit_metadata else [],
                            substituent_tree=branch_tree if emit_metadata else None,
                        )
                    )


def add_component_substituents(
    parts: AssemblyParts, subst_mapping: dict[int, list[SubstituentItem]], numbered_path: list[int], get_loc
) -> None:
    """Add collected component substituents to assembly parts."""

    add_substituent_traces(parts, subst_mapping, get_loc, only_atoms=set(numbered_path))


def _chain_audit_parts(plan, component_atoms: set[int]) -> AssemblyParts:
    """Express a homonuclear chain as a carbon chain plus skeletal replacement.

    The audit already rebuilds `oxa`/`thia`/`aza` replacement onto a carbon
    backbone, so a trisulfane is a three-atom chain with three thia positions
    and needs no new machinery.
    """

    stem = next((k for k, v in _elements.SYMBOLS_BY_HW_STEM.items() if v == plan.element), None)
    if stem is None:
        raise ValueError(f"no replacement stem for {plan.element}")
    locants = [str(i) for i in range(1, plan.length + 1)]
    parts = AssemblyParts(parent_length=plan.length, parent_atom_ids=set(component_atoms))
    parts.a_prefixes = [SubstituentItem(name=stem, locants=locants)]
    parts.unsaturations = [
        UnsaturationItem(bond_key="double" if order == 2 else "triple", locants=[str(idx + 1)])
        for idx, order in enumerate(plan.bond_orders)
        if order > 1
    ]
    parts.substituents = [SubstituentItem(name=ligand, locants=[str(locant)]) for locant, ligand in plan.ligands]
    return parts


def _shortcut_component_result(
    mol: Molecule,
    component_atoms: set[int],
    name: str,
    *,
    stage: str,
    role: str,
    bindings: list[NameAtomBinding] | tuple[NameAtomBinding, ...] | None = None,
    audit_chain=None,
    emit_metadata: bool = True,
    token_debug: bool = False,
) -> tuple[str, list[dict], list[dict], list[dict]]:
    """Build audited metadata for a component shortcut name."""

    if audit_chain is not None and COMPONENT_AUDIT_HOOK is not None:
        # A shortcut returns before the usual audit point, so its name is
        # unauditable unless the renderer hands over a plan the reconstruction
        # can rebuild.  This runs ahead of the metadata early-return because the
        # audited run does not ask for metadata.  Only renderers supplying a
        # plan are offered here; the rest still abstain rather than be checked
        # against a stub parent.
        try:
            COMPONENT_AUDIT_HOOK(mol, set(component_atoms), _chain_audit_parts(audit_chain, component_atoms))
        except Exception:  # pragma: no cover - audit must never disrupt naming
            pass
    if not emit_metadata:
        return name, [], [], []
    parts = AssemblyParts(parent_length=max(1, len(component_atoms)), parent_atom_ids=set(component_atoms))
    parts.name_atom_bindings = (
        list(bindings)
        if bindings is not None
        else [
            NameAtomBinding(
                stage=stage,
                role=role,
                term=name,
                atom_ids=set(component_atoms),
                bond_ids=bond_ids_within(mol, component_atoms),
                charge_atom_ids=charged_atoms(mol, component_atoms),
            )
        ]
    )
    result = NameAssemblyResult.from_final_name(name, parts.name_atom_bindings)
    parts.name_atom_bindings = list(result.bindings)
    parts.name_token_spans = token_span_trace_data(result)
    assert_final_name_assembly(mol, component_atoms, parts, result)
    return (
        name,
        binding_trace_data(parts.name_atom_bindings, include_emitted_tokens=token_debug),
        parts.name_token_spans if token_debug else [],
        parts.name_rewrite_history,
    )


def name_component(
    mol: Molecule,
    component_atoms: set[int],
    *,
    is_substituent: bool = False,
    return_trace: bool = False,
    return_tree: bool = False,
    decision_trace: DecisionTrace | None = None,
    name_subgraph: RecursiveSubgraphNamer,
    name_spiro_subgraph: SpiroSubgraphNamer,
    assemble_parent_name: ParentAssembler,
    token_debug: bool = False,
    omit_redundant_locants: bool = True,
    parent_plan_builder: Callable | None = None,
    parent_selector: Callable | None = None,
    principal_citation_mode: PrincipalCitationMode | None = None,
):
    """Name one connected component or recursive component of a molecule."""

    emit_metadata = return_trace or return_tree or decision_trace is not None

    single_atom_name = single_atom_component_name(mol, component_atoms)
    if single_atom_name:
        name, bindings, token_spans, rewrite_history = _shortcut_component_result(
            mol,
            component_atoms,
            single_atom_name,
            stage="shortcut",
            role="single_atom_component",
            emit_metadata=emit_metadata,
            token_debug=token_debug,
        )
        trace_decision(
            decision_trace,
            TracePhase.COMPONENT,
            "named single-atom component",
            "A one-atom ionic component is named directly before parent selection.",
            atoms=component_atoms,
            data={
                "name": name,
                "name_atom_bindings": bindings,
                "name_token_spans": token_spans,
                "name_rewrite_history": rewrite_history,
            },
        )
        if return_trace and return_tree:
            return (
                name,
                [],
                _component_shortcut_tree(name, component_atoms, bindings, token_spans, role="single_atom_component"),
            )
        if return_trace:
            return name, []
        if return_tree:
            return name, _component_shortcut_tree(
                name, component_atoms, bindings, token_spans, role="single_atom_component"
            )
        return name

    if not is_substituent:
        rad_atoms = [mol.atoms[idx] for idx in sorted(component_atoms) if mol.atoms[idx].radical_electrons]
        if (
            len(rad_atoms) == 1
            and rad_atoms[0].symbol == "C"
            and rad_atoms[0].charge == 0
            and rad_atoms[0].radical_electrons in (1, 2)
        ):
            rad_atom = rad_atoms[0]
            aug_mol = Molecule()
            for atom in mol.atoms.values():
                aug_mol.add_atom(
                    atom.symbol,
                    idx=atom.idx,
                    charge=atom.charge,
                    isotope=atom.isotope,
                    stereo=atom.stereo,
                    raw_stereo=atom.raw_stereo,
                    cip=atom.cip,
                    is_aromatic=atom.is_aromatic,
                    explicit_h_count=atom.explicit_h_count,
                    total_h_count=atom.total_h_count,
                    radical_electrons=0 if atom.idx == rad_atom.idx else atom.radical_electrons,
                )
            for bond in mol.bonds.values():
                aug_mol.add_bond(
                    bond.u,
                    bond.v,
                    order=bond.order,
                    idx=bond.idx,
                    stereo=bond.stereo,
                    in_small_ring=bond.in_small_ring,
                    cip=bond.cip,
                )
            anchor = aug_mol.add_atom("C")
            aug_mol.add_bond(rad_atom.idx, anchor.idx, order=rad_atom.radical_electrons)
            raw_rad_name = name_subgraph(
                aug_mol,
                rad_atom.idx,
                {anchor.idx},
                upstream_atom=anchor.idx,
                omit_redundant_locants=omit_redundant_locants,
            )
            rad_name, _ = split_rendered_substituent_name(raw_rad_name)
            if rad_name.startswith("(") and rad_name.endswith(")"):
                depth = 0
                wrapped = True
                for pos, ch in enumerate(rad_name):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0 and pos < len(rad_name) - 1:
                            wrapped = False
                            break
                if wrapped and depth == 0:
                    rad_name = rad_name[1:-1]
            if not (rad_name.endswith("yl") or rad_name.endswith("ylidene")):
                from .engine import UnsupportedRadicalError

                raise UnsupportedRadicalError(
                    f"Radical/carbene nomenclature is not supported for atoms: "
                    f"{rad_atom.idx}:{rad_atom.symbol}(rad={rad_atom.radical_electrons})"
                )
            role_name = "carbene_ylidene" if rad_atom.radical_electrons == 2 else "carbon_radical_yl"
            name, bindings, token_spans, rewrite_history = _shortcut_component_result(
                mol,
                component_atoms,
                rad_name,
                stage="radical",
                role=role_name,
                emit_metadata=emit_metadata,
                token_debug=token_debug,
            )
            if return_trace and return_tree:
                return (
                    name,
                    [],
                    _component_shortcut_tree(name, component_atoms, bindings, token_spans, role=role_name),
                )
            if return_trace:
                return name, []
            if return_tree:
                return name, _component_shortcut_tree(name, component_atoms, bindings, token_spans, role=role_name)
            return name

    def name_component_again(
        next_mol: Molecule,
        next_atoms: set[int],
        is_substituent: bool = False,
        *,
        principal_citation_mode: PrincipalCitationMode | None = None,
    ):
        return name_component(
            next_mol,
            next_atoms,
            is_substituent=is_substituent,
            name_subgraph=name_subgraph,
            name_spiro_subgraph=name_spiro_subgraph,
            assemble_parent_name=assemble_parent_name,
            token_debug=token_debug,
            omit_redundant_locants=omit_redundant_locants,
            principal_citation_mode=principal_citation_mode,
        )

    early_groups = component_groups(mol, component_atoms)
    early_principal_key = component_principal_key(early_groups, is_substituent)
    principal_groups = [group for group in early_groups if group.key == early_principal_key]
    blocks_structural_parent = any(
        group.resolved_rule is not None
        and group.resolved_rule.has_capability(FunctionalGroupCapability.BLOCKS_STRUCTURAL_PARENT)
        for group in principal_groups
    )
    structural_parent_result = (
        None
        if _functional_class_linkage_defers_to_principal_group(early_groups, early_principal_key)
        else structural_replacement_parent_result(mol, component_atoms, name_subgraph)
    )
    if blocks_structural_parent and not _blocking_suffix_defers_to_chain_parent(
        mol,
        component_atoms,
        principal_groups,
        structural_parent_result,
    ):
        structural_parent_result = None
    if structural_parent_result is not None:
        descriptor_data = functional_group_descriptor_data(structural_parent_result.descriptor, mol)
        if descriptor_data is not None:
            trace_decision(
                decision_trace,
                TracePhase.PERCEPTION,
                "identified shortcut functional group",
                "A typed graph descriptor covers the functional group used by the whole-component citation.",
                atoms=set(structural_parent_result.descriptor.atom_ids),
                data={"descriptor": descriptor_data},
            )
            trace_decision(
                decision_trace,
                TracePhase.PRIORITY,
                "selected whole-component citation route",
                "The typed functional group has a complete graph-backed functional-class renderer.",
                atoms=component_atoms,
                data={"shortcut_role": structural_parent_result.role, "descriptor": descriptor_data},
            )
        name, bindings, token_spans, rewrite_history = _shortcut_component_result(
            mol,
            component_atoms,
            structural_parent_result.name,
            stage="shortcut",
            role=structural_parent_result.role,
            bindings=structural_parent_result.bindings,
            audit_chain=structural_parent_result.audit_chain,
            emit_metadata=emit_metadata,
            token_debug=token_debug,
        )
        trace_decision(
            decision_trace,
            TracePhase.COMPONENT,
            "named structural replacement parent",
            "A graph-derived replacement-parent hydride class matched the full component graph.",
            atoms=component_atoms,
            data={
                "name": name,
                "name_atom_bindings": bindings,
                "name_token_spans": token_spans,
                "name_rewrite_history": rewrite_history,
                "shortcut_role": structural_parent_result.role,
                "descriptor": descriptor_data,
            },
        )
        if return_trace and return_tree:
            return (
                name,
                [],
                _component_shortcut_tree(
                    name,
                    component_atoms,
                    bindings,
                    token_spans,
                    role=structural_parent_result.role,
                    descriptor=descriptor_data,
                ),
            )
        if return_trace:
            return name, []
        if return_tree:
            return name, _component_shortcut_tree(
                name,
                component_atoms,
                bindings,
                token_spans,
                role=structural_parent_result.role,
                descriptor=descriptor_data,
            )
        return name

    state = ComponentNamingState(component_atoms=set(component_atoms), is_substituent=is_substituent)
    state.perceived_groups = early_groups
    trace_decision(
        decision_trace,
        TracePhase.PERCEPTION,
        "identified functional groups",
        "Functional-group perception binds matched subgroups to graph atoms before priority selection.",
        atoms=state.component_atoms,
        data={"groups": functional_group_trace_data(state.perceived_groups, mol)},
    )
    state.principal_key = component_principal_key(state.perceived_groups, state.is_substituent)
    trace_decision(
        decision_trace,
        TracePhase.PRIORITY,
        "selected principal group",
        "Principal candidates are ranked with the functional-group registry seniority order.",
        atoms={group.attachment_carbon for group in state.perceived_groups if group.key == state.principal_key},
        data={"principal_key": state.principal_key, "is_substituent": state.is_substituent},
    )

    anhydride_result = try_name_anhydride_component_result(
        mol, state.perceived_groups, state.principal_key, name_component_again
    )
    if anhydride_result is not None:
        descriptor_data = functional_group_descriptor_data(anhydride_result.descriptor, mol)
        name, bindings, token_spans, rewrite_history = _shortcut_component_result(
            mol,
            state.component_atoms,
            anhydride_result.name,
            stage="shortcut",
            role="anhydride_component",
            bindings=anhydride_result.bindings,
            emit_metadata=emit_metadata,
            token_debug=token_debug,
        )
        trace_decision(
            decision_trace,
            TracePhase.ASSEMBLY,
            "used anhydride component shortcut",
            "Anhydrides are split into acid halves and assembled before normal parent selection.",
            atoms=state.component_atoms,
            data={
                "name": name,
                "name_atom_bindings": bindings,
                "name_token_spans": token_spans,
                "name_rewrite_history": rewrite_history,
                "descriptor": descriptor_data,
            },
        )
        if return_trace and return_tree:
            return (
                name,
                [],
                _component_shortcut_tree(
                    name,
                    state.component_atoms,
                    bindings,
                    token_spans,
                    role="anhydride_component",
                    descriptor=descriptor_data,
                ),
            )
        if return_trace:
            return name, []
        if return_tree:
            return name, _component_shortcut_tree(
                name,
                state.component_atoms,
                bindings,
                token_spans,
                role="anhydride_component",
                descriptor=descriptor_data,
            )
        return name

    state.exclude_atoms = set(mol.atoms.keys()) - state.component_atoms
    state.cyclic_atoms_all = get_cyclic_atoms(mol, set())
    retarget_external_carbonyl_groups(
        mol,
        state.perceived_groups,
        state.principal_key,
        state.exclude_atoms,
        state.cyclic_atoms_all,
    )
    state.principal_carbons, _ = partition_principal_and_prefix_groups(state.perceived_groups, state.principal_key)
    exclude_nonparent_group_atoms(mol, state.perceived_groups, state.exclude_atoms, state.cyclic_atoms_all)

    state.parent_selection = (parent_selector or select_component_parent)(
        mol, state.exclude_atoms, state.principal_carbons
    )
    if state.parent_selection is None:
        trace_decision(
            decision_trace,
            TracePhase.PARENT_SELECTION,
            "failed parent selection",
            "No supported chain or ring parent was found after exclusions.",
            atoms=state.component_atoms,
            data={"excluded_atoms": sorted(state.exclude_atoms)},
        )
        details = ", ".join(f"{idx}:{mol.atoms[idx].symbol}" for idx in sorted(state.component_atoms))
        raise UnnamedAtomError(f"No supported parent skeleton for component atoms: {details}")

    trace_decision(
        decision_trace,
        TracePhase.PARENT_SELECTION,
        "selected parent skeleton",
        "The parent is chosen after splitting ring systems/chains and scoring principal-group coverage and parent size.",
        atoms=state.parent_set,
        bonds=bond_ids_within(mol, state.parent_set),
        data={
            "parent_atoms": state.parent_path,
            "is_ring": state.parent_selection.is_ring,
            "is_bicycle": state.parent_selection.is_bicycle,
            "is_spiro": state.parent_selection.is_spiro,
            "is_polycycle": state.parent_selection.is_polycycle,
            "polycycle_descriptor": state.parent_selection.polycycle_descriptor,
            "ring_parent_kind": (
                state.parent_selection.ring_parent.kind if state.parent_selection.ring_parent is not None else None
            ),
            "ring_parent_proof_source": (
                state.parent_selection.ring_parent.proof_source
                if state.parent_selection.ring_parent is not None
                else None
            ),
            "ring_parent_audit_ok": (
                state.parent_selection.ring_parent.audit_ok if state.parent_selection.ring_parent is not None else None
            ),
        },
    )

    state.perceived_groups, state.principal_key, state.principal_carbons, state.prefix_groups = (
        filter_component_groups_to_parent(state.perceived_groups, state.parent_set, state.is_substituent)
    )
    state.retained_name, state.locant_maps = resolve_retained_parent(
        mol,
        state.parent_path,
        state.parent_selection.is_ring,
        state.parent_selection.is_bicycle,
        state.parent_selection.is_polycycle,
    )
    if state.retained_name:
        trace_decision(
            decision_trace,
            TracePhase.PARENT_SELECTION,
            "used retained parent name",
            "The selected ring parent matched a retained ring table with locant maps.",
            atoms=state.parent_set,
            data={"retained_name": state.retained_name, "locant_map_count": len(state.locant_maps or [])},
        )

    state.principal_involved_atoms = principal_involved_atoms(
        mol,
        state.perceived_groups,
        state.principal_key,
        state.parent_path,
    )
    state.base_exclude = set(mol.atoms.keys()) - state.component_atoms
    state.sub_exclude = state.base_exclude | state.parent_set | state.principal_involved_atoms

    subst_mapping, handled_prefix_atoms = collect_component_prefix_substituents(
        mol,
        state.prefix_groups,
        state.parent_path,
        state.sub_exclude,
        name_subgraph,
    )
    collect_component_branch_substituents(
        mol,
        state.parent_path,
        subst_mapping,
        handled_prefix_atoms,
        state.principal_involved_atoms,
        state.base_exclude,
        state.sub_exclude,
        name_subgraph=name_subgraph,
        name_spiro_subgraph=name_spiro_subgraph,
        emit_metadata=emit_metadata,
    )
    retained_fused = production_retained_fused_parent(
        mol,
        state.parent_path,
        state.component_atoms,
        state.perceived_groups,
        state.principal_key,
        subst_mapping,
    )
    if retained_fused is not None:
        state.retained_name = retained_fused.name
        state.locant_maps = retained_fused.locant_maps
        state.retained_parent_metadata = retained_fused.metadata
    elif state.retained_name:
        output_context = (
            "unsubstituted_parent"
            if not state.is_substituent and not subst_mapping and state.principal_key is None
            else "composite_parent"
        )
        state.retained_name = retained_parent_output_name(state.retained_name, output_context)
    if (
        state.retained_name
        and state.locant_maps is None
        and state.parent_selection.is_polycycle
        and (subst_mapping or state.perceived_groups)
    ):
        state.retained_name = None

    parent_plan = (parent_plan_builder or build_component_parent_plan)(
        mol,
        state.parent_selection,
        NamingIntent.component(state.principal_carbons, omit_redundant_locants=omit_redundant_locants),
        subst_mapping,
        retained_name=state.retained_name,
        locant_maps=state.locant_maps,
        retained_parent_metadata=state.retained_parent_metadata,
        decision_trace=decision_trace,
        retained_proof_source=("retained_graph_template" if retained_fused is not None else "retained_template"),
    )
    state.parent_hydride = parent_plan.parent_hydride
    numbered_path = parent_plan.numbered_path
    locant_map = parent_plan.locant_map
    get_loc = parent_plan.get_loc
    trace_decision(
        decision_trace,
        TracePhase.NUMBERING,
        "selected numbering",
        "Numbering minimizes principal-group, heteroatom, substituent, and unsaturation locants.",
        atoms=set(numbered_path),
        bonds=bond_ids_within(mol, set(numbered_path)),
        data={
            "numbered_path": numbered_path,
            "locants": locant_map or {atom: i + 1 for i, atom in enumerate(numbered_path)},
            "atom_to_locant": {atom: get_loc(atom) for atom in numbered_path},
            "locant_map_source": parent_plan.locant_map_source.value,
            "parent_hydride_kind": (
                parent_plan.parent_hydride.hydride_kind.value if parent_plan.parent_hydride is not None else None
            ),
            "parent_nomenclature": (
                parent_plan.parent_hydride.parent_nomenclature if parent_plan.parent_hydride is not None else "legacy"
            ),
        },
    )
    parts = parent_plan.parts
    parts.principal_citation_mode = principal_citation_mode
    emit_bond_stereo(mol, parts, numbered_path, get_loc, state.base_exclude)
    add_component_front_modifiers(
        mol,
        parts,
        state.perceived_groups,
        state.principal_key,
        state.sub_exclude,
        name_subgraph,
        get_loc,
        include_trace=emit_metadata,
    )
    add_component_n_substituents(
        mol,
        parts,
        state.perceived_groups,
        state.principal_key,
        numbered_path,
        get_loc,
        state.sub_exclude,
        name_subgraph,
    )
    add_parent_features(
        mol,
        parts,
        numbered_path,
        get_loc,
        state.parent_selection.is_bicycle,
        state.parent_selection.is_spiro,
        state.parent_selection.is_polycycle,
    )
    add_component_principal_group(
        mol,
        parts,
        state.perceived_groups,
        state.principal_key,
        state.principal_carbons,
        numbered_path,
        get_loc,
    )
    add_indicated_hydrogens(mol, parts, numbered_path, get_loc)
    add_component_substituents(parts, subst_mapping, numbered_path, get_loc)

    apply_redundant_locant_elision(parts)

    refresh_name_atom_bindings(parts)
    parts.stereo_audit_issues = list(audit_stereochemistry(mol, parts).issues)
    if COMPONENT_AUDIT_HOOK is not None:
        # Optional, opt-in observer for the OPSIN-free reconstruction self-audit.
        # Guarded so a self-check can never break name generation.
        try:
            COMPONENT_AUDIT_HOOK(mol, set(state.component_atoms), parts)
        except Exception:  # pragma: no cover - audit must never disrupt naming
            pass
    assert_component_fully_named(mol, state.component_atoms, parts, "<component>")
    name = assemble_parent_name(mol, parts, numbered_path, get_loc, emit_metadata=emit_metadata)
    if parts.parent_charges and not parts.is_spiro_side_projection:
        from .assembly_charge import (
            has_ionic_retained_parent,
            inferred_ionic_retained_parent,
            parent_charge_name_operations,
            positive_parent_n_charges,
            single_charged_replacement_locants,
        )
        from .charge_pair_roles import charge_pair_roles

        pair_atoms = {
            atom_id
            for role in charge_pair_roles(mol, set(state.component_atoms))
            if role.template_supported
            for atom_id in role.atom_ids
        }
        handled_charge_atoms: set[int] = set()
        for ap in parts.a_prefixes:
            handled_charge_atoms.update(ap.charge_atom_ids)
        if parts.principal_group is not None:
            handled_charge_atoms.update(parts.principal_group.charge_atom_ids)
        for sub in parts.substituents:
            handled_charge_atoms.update(sub.charge_atom_ids)

        handled_pos_locs = set(single_charged_replacement_locants(parts))
        handled_neg_locs: set[str] = set()
        if has_ionic_retained_parent(parts) or inferred_ionic_retained_parent(parts):
            handled_pos_locs.update(c.locant for c in positive_parent_n_charges(parts))
        for op in parent_charge_name_operations(parts):
            target_locs = handled_pos_locs if op.charge > 0 else handled_neg_locs
            target_locs.update(str(loc) for loc in op.locants)

        unhandled_charges: list[str] = []
        for pc in parts.parent_charges:
            if pc.atom_id in pair_atoms or pc.atom_id in handled_charge_atoms:
                continue
            if pc.charge > 0:
                is_cationic_imino_n = (
                    pc.symbol == "N"
                    and ("iminium" in name or "iminio" in name)
                    and any(
                        (bond := mol.get_bond(pc.atom_id, nb)) is not None
                        and bond.order == 2
                        and mol.atoms[nb].is_carbon
                        for nb in mol.get_neighbors(pc.atom_id)
                    )
                )
                if pc.locant not in handled_pos_locs and not is_cationic_imino_n:
                    unhandled_charges.append(f"{pc.atom_id}:{pc.symbol}({pc.charge:+d})")
            elif pc.charge < 0:
                if pc.locant in handled_neg_locs:
                    continue
                if not any(tok in name for tok in ("ide", "ate", "ite", "ylide", "uida")):
                    unhandled_charges.append(f"{pc.atom_id}:{pc.symbol}({pc.charge:+d})")
        if unhandled_charges:
            raise UnnamedAtomError(
                f"Generated name {name!r} omitted formal charge on atom(s): {', '.join(unhandled_charges)}"
            )
    if emit_metadata:
        final_result = NameAssemblyResult.from_final_name(name, parts.name_atom_bindings)
        parts.name_token_spans = token_span_trace_data(final_result)
        assert_final_name_assembly(mol, state.component_atoms, parts, final_result)
    trace_decision(
        decision_trace,
        TracePhase.ASSEMBLY,
        "assembled component name",
        "AssemblyParts combines parent, suffix group, prefixes, unsaturation, stereochemistry, and retained-name replacements.",
        atoms=set(numbered_path),
        data={
            "name": name,
            "principal_key": state.principal_key,
            "substituent_count": len(parts.substituents),
            "unsaturation_count": len(parts.unsaturations),
            "stereo_audit_issues": parts.stereo_audit_issues,
            "name_atom_bindings": binding_trace_data(parts.name_atom_bindings, include_emitted_tokens=token_debug),
            "name_token_spans": parts.name_token_spans if token_debug else [],
            "name_rewrite_history": parts.name_rewrite_history,
            "locant_elisions": parts.locant_elision_decisions,
            "parent_nomenclature": (
                parts.parent_hydride.parent_nomenclature if parts.parent_hydride is not None else "legacy"
            ),
            "parent_hydride_proof_source": (
                parts.parent_hydride.proof_source if parts.parent_hydride is not None else ""
            ),
            "parent_hydride_kind": (
                parts.parent_hydride.hydride_kind.value if parts.parent_hydride is not None else None
            ),
        },
    )
    trace_segments = assembly_trace_segments(parts) if return_trace or return_tree else []
    tree = None
    if return_tree:
        tree = assembly_substituent_tree(
            parts,
            name=name,
            mol=mol,
            atom_ids=state.component_atoms,
            bond_ids=bond_ids_within(mol, state.component_atoms),
            trace_segments=trace_segments,
        )
        tree["kind"] = "component"
    if return_trace and return_tree:
        return name, trace_segments, tree
    if return_trace:
        return name, trace_segments
    if return_tree:
        return name, tree
    return name


def _component_shortcut_tree(
    name: str,
    component_atoms: set[int],
    bindings: list[dict],
    token_spans: list[dict],
    *,
    role: str,
    descriptor: dict | None = None,
) -> dict:
    """Return a minimal component tree for shortcut component names."""

    return build_shortcut_tree_node(
        kind="component",
        name=name,
        atom_ids=component_atoms,
        name_atom_bindings=bindings,
        name_token_spans=token_spans,
        shortcut={"role": role, "descriptor": descriptor},
    )
