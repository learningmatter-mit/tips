"""Experimental adapter: the per-atom raw outputs behind the corrections of query mode 4.

``experimental_terms`` in the head decodes the raw columns. Constant and composition rules are in ``adapter_rules``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .adapter_rules import CompositionRulesMixin
from .config import ModelConfig
from .constants import (
    ELEMENT_STRUCTURE_TYPES,
    EXPERIMENTAL_COMPOSITION_GROUPS,
    EXPERIMENTAL_CONSTANT_GROUPS,
    EXPERIMENTAL_CONTEXT_WIDTH,
    EXPERIMENTAL_ENERGY_TERMS,
    EXPERIMENTAL_GROUP_ORDER,
    EXPERIMENTAL_TERM_COLUMNS,
    EXPERIMENTAL_TERM_GROUPS,
    MAGNETIC_SITE_OFF_RAW,
)
from .elements import (
    ELECTRONIC_DOS_F_ELEMENTS,
    ELECTRONIC_DOS_MAGNETIC_IONS,
    ELECTRONIC_DOS_MAGNETIC_METALS,
    ELECTRONIC_DOS_MP_AFM_METALS,
    ELECTRONIC_DOS_MP_ANIONS,
    ELECTRONIC_DOS_MP_F_ELEMENTS,
    ELECTRONIC_DOS_MP_IONS,
    ELECTRONIC_DOS_UNSUPPORTED,
    ELEMENT_ELECTRONIC_ELEMENTS,
    HUBBARD_ANIONS,
    HUBBARD_ELEMENTS,
    MAGNETIC_FAMILIES,
    MAGNETIC_SITE_ELEMENTS,
    STATIC_SCALE_ANIONS,
    STATIC_SCALE_CLASSES,
    STATIC_SCALE_NONMETALS,
)
from .inputs import uma_invariant_count
from .layers import element_mask, graph_count, replaced_columns, structure_means, zero_output_mlp

# Groups with the sizes experimental_static_width and experimental_static_layers (0: the adapter's).
_STATIC_SIZE_GROUPS = ("static", "composition", "teacher_composition")


class ExperimentalAdapter(CompositionRulesMixin, nn.Module):
    """One MLP, or constants per element or chemistry class, for each group of terms (EXPERIMENTAL_TERM_GROUPS).

    An MLP takes the layer-normalized head state and the decoded coefficients (``context``) of an atom with their means
    over its structure, or over its cutoff sphere with experimental_local_means. Composition groups take the one-hot
    element and the composition. Output layers and constants start at zero, where every correction is zero.
    """

    def __init__(self, config: ModelConfig, input_width: int) -> None:
        super().__init__()
        self.input_width = input_width
        self.n_elements = config.max_atomic_number + 1
        self._set_options(config)
        self._set_columns(config)
        self._create_networks(config)
        self._create_constants(config)

    def _set_options(self, config: ModelConfig) -> None:
        self.terms = config.experimental_terms
        self.local_rules = config.experimental_local_rules
        self.local_means = config.experimental_local_means
        self.local_means_passes = config.experimental_local_means_passes
        self.local_means_weights = config.experimental_local_means_weights

        self.static_reads_uma = config.experimental_static_features == "uma"
        self.static_local = config.experimental_static_local
        self.spectral_composition = config.experimental_spectral_local_inputs == "composition"
        self.tstar_lattice = config.experimental_magnetic_tstar_inputs == "lattice"
        # UMA invariants: extra feature columns after the head state
        self.static_uma_width = config.embedding_dim * uma_invariant_count(config) if config.adapter_uma_inputs else 0

        self.structure_mask = config.experimental_structure_mask
        self.structure_mask_fill = config.experimental_structure_mask_fill
        self.structure_mask_bound_eV = config.experimental_structure_mask_bound_meV / 1000.0
        self.hubbard_fraction = float(config.experimental_hubbard_fraction)
        self.hubbard_fraction_start = float(config.experimental_hubbard_fraction_start)
        self.hubbard_nonmetal = (
            float(config.experimental_hubbard_nonmetal_start),
            float(config.experimental_hubbard_nonmetal_end),
        )
        self.offset_gates = config.experimental_offset_gates
        self.teacher_scope = config.experimental_teacher_scope
        self.dos_rule = config.experimental_electronic_dos_rule
        self.element_electronic_scope = config.experimental_element_electronic_scope
        self.magnetic_site_gate = config.experimental_magnetic_site_gate

    def _set_columns(self, config: ModelConfig) -> None:
        """Output slice of each term. The groups' outputs are concatenated in EXPERIMENTAL_GROUP_ORDER."""

        self.columns: dict[str, slice] = {}
        self.n_outputs = 0
        for term in self.terms:
            self.columns[term] = slice(self.n_outputs, self.n_outputs + EXPERIMENTAL_TERM_COLUMNS[term])
            self.n_outputs += EXPERIMENTAL_TERM_COLUMNS[term]
        if self.structure_mask != "none" and self.structure_mask_bound_eV > 0.0:
            # last column: 1 on the masked atoms, whose energies the head bounds
            self.columns["structure_mask"] = slice(self.n_outputs, self.n_outputs + 1)
            self.n_outputs += 1
        groups = {
            group: [term for term in self.terms if EXPERIMENTAL_TERM_GROUPS[term] == group]
            for group in EXPERIMENTAL_GROUP_ORDER
        }
        self.groups = {group: terms for group, terms in groups.items() if terms}

    def _create_networks(self, config: ModelConfig) -> None:
        self.networks = nn.ModuleDict()
        trained = [group for group in self.groups if group not in EXPERIMENTAL_CONSTANT_GROUPS]
        if trained:
            self.feature_norm = nn.LayerNorm(self.input_width, elementwise_affine=False)
        for group in trained:
            width, depth = config.experimental_adapter_width, config.experimental_adapter_layers
            if group in _STATIC_SIZE_GROUPS:
                width, depth = config.experimental_static_width or width, config.experimental_static_layers or depth
            outputs = sum(EXPERIMENTAL_TERM_COLUMNS[term] for term in self.groups[group])
            self.networks[group] = zero_output_mlp(self._group_inputs(group), width, depth, outputs)
        if self.static_uma_width:  # standardization of the UMA invariants, set by distillation
            self.register_buffer("static_uma_mean", torch.zeros(self.static_uma_width))
            self.register_buffer("static_uma_std", torch.ones(self.static_uma_width))

    def _create_constants(self, config: ModelConfig) -> None:
        """Per-element and per-class parameters, and the element tables of the rules (not saved)."""

        size, groups, classes = self.n_elements, self.groups, len(STATIC_SCALE_CLASSES)

        def table(name: str, values: Tensor) -> None:
            self.register_buffer(name, values, persistent=False)

        nonmetal = element_mask(STATIC_SCALE_NONMETALS, size)
        table("nonmetal_mask", nonmetal)
        table("hubbard_anion_mask", element_mask(HUBBARD_ANIONS, size))
        table("magnetic_site", element_mask(MAGNETIC_SITE_ELEMENTS, size))
        category = 5 * nonmetal.long()  # 1-4: the classes of STATIC_SCALE_ANIONS, 5: another nonmetal, 0: a metal
        for index, members in enumerate(STATIC_SCALE_ANIONS, start=1):
            category[element_mask(members, size)] = index
        table("static_scale_category", category)

        if "hubbard" in groups:
            self.hubbard_offset_eV = nn.Parameter(torch.zeros(size))
            table("hubbard_mask", element_mask(HUBBARD_ELEMENTS, size))
        if "metal" in groups:
            self.metal_offset_eV = nn.Parameter(torch.zeros(size))
            metal = ~nonmetal
            metal[0] = False
            table("metal_mask", metal)
        if "teacher_scale" in groups:
            self.teacher_scale = nn.Parameter(torch.zeros(classes))
        # Log factors: one per class (or element family), then a global one
        if "electronic_scale" in groups:
            self.electronic_scale_log = nn.Parameter(torch.zeros(classes + 1))
            for name, members in self._dos_elements().items():
                table(name, element_mask(members, size))
        if "anharmonic_scale" in groups:
            self.anharmonic_scale_log = nn.Parameter(torch.zeros(classes + 1))
        if "element_electronic" in groups:  # raw Sommerfeld constants
            self.element_gamma_raw = nn.Parameter(torch.zeros(size))
            table("element_gamma_table", element_mask(ELEMENT_ELECTRONIC_ELEMENTS, size))
        if "magnetic_scale" in groups:
            self.magnetic_scale_log = nn.Parameter(torch.zeros(len(MAGNETIC_FAMILIES) + 1))
            family = torch.full((size,), MAGNETIC_FAMILIES.index("other"), dtype=torch.long)
            for name, first, last in (("3d", 21, 30), ("4f", 57, 71), ("5f", 89, 103)):
                family[first : last + 1] = MAGNETIC_FAMILIES.index(name)
            table("magnetic_family", family)
        if config.experimental_element_references:
            self.element_reference_eV = nn.Parameter(torch.zeros(size))
            self.register_buffer("element_reference_mask", torch.zeros(size, dtype=torch.bool))

    def _dos_elements(self) -> dict[str, tuple[int, ...]]:
        """Element lists of the electronic DOS rule."""

        if self.dos_rule == "mp_atom":
            return {
                "dos_f_mask": ELECTRONIC_DOS_MP_F_ELEMENTS,
                "dos_metal_mask": ELECTRONIC_DOS_MP_AFM_METALS,
                "dos_ion_mask": ELECTRONIC_DOS_MP_IONS,
                "dos_anion_mask": ELECTRONIC_DOS_MP_ANIONS,
            }
        return {
            "dos_f_mask": ELECTRONIC_DOS_F_ELEMENTS + ELECTRONIC_DOS_UNSUPPORTED,
            "dos_metal_mask": ELECTRONIC_DOS_MAGNETIC_METALS,
            "dos_ion_mask": ELECTRONIC_DOS_MAGNETIC_IONS,
        }

    # Inputs of the MLPs

    def _uses_composition(self, group: str) -> bool:
        return group in EXPERIMENTAL_COMPOSITION_GROUPS or (group == "spectral_local" and self.spectral_composition)

    def _has_static_inputs(self, group: str) -> bool:
        """Whether a group uses ``static_inputs`` in place of the shared adapter inputs."""

        return group == "static" and (self.static_reads_uma or self.static_local)

    def _group_inputs(self, group: str) -> int:
        """Input width of a group's MLP."""

        shared = self.input_width + EXPERIMENTAL_CONTEXT_WIDTH
        if self._uses_composition(group):
            lattice = group == "magnetic_tstar" and self.tstar_lattice
            return 2 * self.n_elements + (len(ELEMENT_STRUCTURE_TYPES) if lattice else 0)
        if group == "spectral_local":
            return self.static_uma_width
        if self._has_static_inputs(group):
            width = self.static_uma_width if self.static_reads_uma else shared
            return width if self.static_local else 2 * width
        return 2 * shared

    @property
    def feature_width(self) -> int:
        """Columns of ``features``: the head state, then the UMA invariants if any network uses them."""

        return self.input_width + self.static_uma_width

    def static_inputs(self, features: Tensor, context: Tensor) -> Tensor:
        """Inputs of the static offset with its own features, before any means are added."""

        return self.standardized_invariants(features) if self.static_reads_uma else self._shared(features, context)

    def _shared(self, features: Tensor, context: Tensor) -> Tensor:
        """The layer-normalized head state and the decoded coefficients."""

        return torch.cat((self.feature_norm(features[:, : self.input_width]), context.to(features.dtype)), dim=1)

    def standardized_invariants(self, features: Tensor) -> Tensor:
        invariants = features[:, self.input_width :]
        return (invariants - self.static_uma_mean.to(features.dtype)) / self.static_uma_std.to(features.dtype)

    def lattice_inputs(self, atom_lattice: Tensor | None, like: Tensor) -> Tensor:
        """``[atoms, 3]`` one-hot of the lattice codes 1, 2, 3 (bcc, close packed, complex)."""

        if atom_lattice is None or atom_lattice.shape != like.shape[:1]:
            raise ValueError(
                "experimental_magnetic_tstar_inputs 'lattice' needs atom_lattice of shape [atoms] (ThermoModel.encode "
                "sets it)"
            )
        codes = atom_lattice.to(device=like.device, dtype=torch.long)
        if bool(((codes < 1) | (codes > len(ELEMENT_STRUCTURE_TYPES))).any()):
            raise ValueError("atom_lattice codes must be 1 + an index of ELEMENT_STRUCTURE_TYPES")
        return F.one_hot(codes - 1, len(ELEMENT_STRUCTURE_TYPES)).to(like.dtype)

    def _with_means(self, values: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None, name: str) -> Tensor:
        """``values`` and their means over each atom's structure, or the given sphere means ``local``."""

        if self.local_means:
            if local is None or local.shape != values.shape:
                raise ValueError(
                    f"experimental_local_means needs each atom's sphere means of its {name} ({list(values.shape)}): "
                    f"local_mean_{name}, which ThermoModel.encode sets"
                )
            return torch.cat((values, local.to(values.dtype)), dim=1)
        return torch.cat((values, structure_means(values, batch, n_graphs).index_select(0, batch)), dim=1)

    # Outputs

    @property
    def energy_terms(self) -> tuple[str, ...]:
        """The enabled static energy terms (EXPERIMENTAL_ENERGY_TERMS)."""

        return tuple(term for term in self.terms if term in EXPERIMENTAL_ENERGY_TERMS)

    def output_layer(self, term: str) -> tuple[nn.Linear, slice]:
        """The output layer holding a term's columns and their slice in it."""

        group = EXPERIMENTAL_TERM_GROUPS[term]
        if group not in self.networks:
            raise ValueError(f"the {term} term has no output layer")
        first = self.columns[self.groups[group][0]].start
        column = self.columns[term]
        return self.networks[group][-1], slice(column.start - first, column.stop - first)

    def forward(
        self,
        features: Tensor,
        context: Tensor,
        batch: Tensor,
        atomic_numbers: Tensor | None = None,
        local_composition: Tensor | None = None,
        local_mean_composition: Tensor | None = None,
        local_mean_inputs: Tensor | None = None,
        atom_lattice: Tensor | None = None,
    ) -> Tensor:
        """Raw outputs ``[atoms, n_outputs]``.

        The optional inputs are fields of ThermoCoefficients: ``local_composition`` (first-shell composition, for
        experimental_local_rules), ``local_mean_composition`` and ``local_mean_inputs`` (cutoff-sphere means, for
        experimental_local_means and the sphere gates) and ``atom_lattice`` (for the lattice input of T*)."""

        n_graphs = graph_count(batch)
        local = self._check_forward(features, batch, atomic_numbers, local_composition, local_mean_composition)
        shared = elements = None
        outputs = []
        for group in self.groups:
            if group not in self.networks:
                columns = self._constant_columns(group, atomic_numbers, batch, n_graphs, local, local_mean_composition)
                outputs.append(columns.to(features.dtype))
                continue
            if self._uses_composition(group):
                if elements is None:
                    one_hot = F.one_hot(atomic_numbers.long(), self.n_elements).to(features.dtype)
                    elements = self._with_means(one_hot, batch, n_graphs, local_mean_composition, "composition")
                inputs = elements
                if group == "magnetic_tstar" and self.tstar_lattice:
                    inputs = torch.cat((elements, self.lattice_inputs(atom_lattice, elements)), dim=1)
            elif self._has_static_inputs(group):
                inputs = self.static_inputs(features, context)
                if not self.static_local:
                    inputs = self._with_means(inputs, batch, n_graphs, None, "static inputs")
            elif group == "spectral_local":
                inputs = self.standardized_invariants(features)
            else:
                if shared is None:
                    shared = self._shared(features, context)
                    shared = self._with_means(shared, batch, n_graphs, local_mean_inputs, "inputs")
                inputs = shared
            outputs.append(self.networks[group](inputs))
        return self._mask_columns(torch.cat(outputs, dim=1), atomic_numbers, batch, n_graphs, local)

    def _check_forward(
        self,
        features: Tensor,
        batch: Tensor,
        atomic_numbers: Tensor | None,
        local_composition: Tensor | None,
        sphere: Tensor | None,
    ) -> Tensor | None:
        """Check the inputs that the options need and return the shell composition for the local rules."""

        needs_numbers = (
            len(self.networks) < len(self.groups)
            or any(self._uses_composition(group) for group in self.networks)
            or self.structure_mask != "none"
            or self.magnetic_site_gate
        )
        if atomic_numbers is None and needs_numbers:
            raise ValueError("the experimental adapter's composition terms, constants and masks need atomic_numbers")
        if features.shape[1] != self.feature_width:
            raise ValueError(
                f"the experimental adapter needs {self.feature_width} feature columns ({self.input_width} of the head "
                f"state, {self.static_uma_width} UMA invariants), got {features.shape[1]}"
            )
        shape = (batch.shape[0], self.n_elements)
        needs_sphere = self.offset_gates == "sphere" or ("hubbard" in self.groups and self.hubbard_fraction > 0.0)
        if needs_sphere and (sphere is None or sphere.shape != shape):
            raise ValueError(
                "experimental_offset_gates 'sphere' and experimental_hubbard_fraction need local_mean_composition of "
                f"shape {list(shape)}: each atom's sphere composition, which ThermoModel.encode sets"
            )
        if not self.local_rules:
            return None
        if local_composition is None or local_composition.shape != shape:
            raise ValueError(
                f"experimental_local_rules needs local_composition of shape {list(shape)}: each atom's neighborhood "
                "composition, which ThermoModel.encode sets"
            )
        return local_composition.to(torch.float32)

    def _constant_columns(
        self,
        group: str,
        atomic_numbers: Tensor,
        batch: Tensor,
        n_graphs: int,
        local: Tensor | None,
        sphere: Tensor | None,
    ) -> Tensor:
        """Columns of a group without a network."""

        where = (atomic_numbers, batch, n_graphs, local)
        if group == "electronic_scale":
            return self.electronic_scale_columns(*where)
        if group == "element_electronic":
            return self.element_electronic_columns(*where)
        if group == "magnetic_scale":
            return self.magnetic_scale_column(atomic_numbers).unsqueeze(1)
        rules = {
            "hubbard": self.hubbard_column,
            "metal": self.metal_column,
            "teacher_scale": self.teacher_scale_column,
            "anharmonic_scale": self.anharmonic_scale_column,
        }
        return rules[group](*where, sphere).unsqueeze(1)

    def _mask_columns(
        self, raw: Tensor, atomic_numbers: Tensor | None, batch: Tensor, n_graphs: int, local: Tensor | None
    ) -> Tensor:
        """Apply the structure mask, the teacher scope and the magnetic site gate."""

        scope = self.teacher_scope == "not_all_metal" and self.offset_gates != "sphere"
        if self.structure_mask == "all_metal" or scope:
            all_metal = self.all_metal(atomic_numbers, batch, n_graphs, local).unsqueeze(1)
        if self.structure_mask == "all_metal":
            if self.structure_mask_bound_eV > 0.0:
                raw = torch.cat((raw, all_metal.to(raw.dtype)), dim=1)
            else:
                raw = self._fill(raw, "static_offset", all_metal, 0.0)
                if self.structure_mask_fill == "teacher_composition":  # that term at factor 1
                    raw = self._fill(raw, "teacher_scale", all_metal, 1.0)
        if scope:
            raw = self._fill(raw, "teacher_scale", all_metal, 0.0)
        if self.magnetic_site_gate:
            outside = ~self.magnetic_site.index_select(0, atomic_numbers.long()).unsqueeze(1)
            raw = self._fill(raw, "magnetic", outside, MAGNETIC_SITE_OFF_RAW)
        return raw

    def _fill(self, raw: Tensor, term: str, mask: Tensor, value: float) -> Tensor:
        """Set a term's columns to ``value`` where ``mask`` is True, or blend with a soft mask."""

        values = raw[:, self.columns[term]]
        if mask.dtype == torch.bool:
            values = torch.where(mask, value, values)
        else:
            mask = mask.to(raw.dtype)
            values = mask * value + (1.0 - mask) * values
        return replaced_columns(raw, self.columns[term], values)
