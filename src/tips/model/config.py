"""ModelConfig, the serializable description of a model. The rules between its options are in config_rules."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from dataclasses import fields as dataclass_fields
from typing import Literal

from ..accelerated import BackendName
from .config_rules import check_config
from .constants import EXPERIMENTAL_TERMS, LEVELS


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture and options of a ThermoModel. The defaults leave every optional component off."""

    # Sizes and floors
    embedding_dim: int = 128
    hidden_dim: int = 64
    num_rbf: int = 16
    num_layers: int = 3
    cutoff_A: float = 6.0
    max_atomic_number: int = 100
    einstein_temperature_min: float = 1.0e-4
    temperature_scale_K: float = 4000.0
    volume_floor_A3: float = 1.0e-6
    bulk_floor_GPa: float = 1.0e-3
    bulk_init_offset_GPa: float = 100.0
    pressure_derivative_floor: float = 1.001
    backend: BackendName = "auto"
    radial_table_bins: int = 1024

    # Thermal basis and static volume
    # "reference" ties each atom's volume to an input reference volume (Voronoi).
    volume_anchor: Literal["none", "reference"] = "none"
    # Per atom, "polynomial" is an Einstein mode plus a cubic polynomial, "spectral" a Debye + two-Einstein spectrum.
    thermal_basis: Literal["polynomial", "spectral"] = "polynomial"
    anchor_log_volume_bound: float = 0.25
    # "include" keeps the zero-point energy in the quantum modes.
    zero_point: Literal["remove", "include"] = "remove"

    # Anharmonic term a2 phi^2 + a3 phi^3 + a0 of the physical query modes
    anharmonic: bool = False
    # Bound (eV) of |a2| and |a3|.
    anharmonic_bound_eV: float = 0.1
    # Adds the temperature-independent offset a0, for phases whose static reference is a saddle point.
    anharmonic_offset: bool = False
    # "any": a0 = 0.5 tanh(c / 0.5) eV. "nonpositive": a0 = -0.5 tanh(softplus(c + c_init) / 0.5) eV.
    anharmonic_offset_sign: Literal["any", "nonpositive"] = "any"
    # Multiplies a0 by the predicted probability that the structure is dynamically unstable, from the mean and maximum
    # of its trunk states.
    instability_gate: Literal["none", "structure"] = "none"
    # The offset takes the gate's value without its gradient.
    instability_gate_detach: bool = False
    # Evaluates the gate for each atom on the trunk states of its cutoff sphere.
    instability_gate_local: bool = False
    # Adds a volume factor ~(V / V0)^k to the anharmonic term, with k per atom.
    anharmonic_volume_coupling: bool = False
    # Initial value of k.
    anharmonic_volume_exponent_init: float = 0.0

    # Grueneisen equation of state
    # Smooth bound on |ln(theta(P) / theta(0))|.
    gruneisen_log_scale_bound: float | None = None
    # Lower bound m of a signed gamma in (-m, inf). 0 keeps gamma positive.
    gruneisen_negative_bound: float = 0.0
    # One gamma per spectral component (EOS columns 7, 2 and 5) with a common exponent q.
    gruneisen_spectral_components: bool = False
    # "polynomial": Murnaghan isotherms with temperature-dependent V0, B0 and B'. "gruneisen": a static Murnaghan
    # isotherm plus the spectrum at compression-scaled temperatures.
    eos_form: Literal["polynomial", "gruneisen"] = "polynomial"
    # Thermal expansion of each atom to second order, or of the structure to the exact minimum of its free energy in a
    # strain common to all atoms.
    thermal_relaxation: Literal["atom", "exact"] = "atom"
    # Range of the Grueneisen volume exponent q (both or neither).
    gruneisen_q_min: float | None = None
    gruneisen_q_max: float | None = None
    # Smooth cap on the log compression used by the thermal terms.
    gruneisen_compression_cap: float | None = None
    # Subtracts the zero-point value of the anharmonic term.
    anharmonic_zero_point: bool = False

    # Trunk and head inputs
    # Shifts the raw log vibrational temperatures by -ln(m / 40 u) / 2.
    mass_prior: bool = False
    # Adds norms of the l = 2 embedding channels to the PaiNN input.
    l2_features: Literal["none", "norms"] = "none"
    # "esen" uses fairchem's eSCN-MD blocks with lmax = mmax = 2 on the l <= 2 embedding channels.
    trunk: Literal["painn", "esen"] = "painn"
    # "joint" divides scalars and vectors by one RMS (UMA's rms_norm_sh), so vectors that vanish by symmetry stay zero.
    trunk_norm: Literal["separate", "joint"] = "separate"
    # False drops the term linear in phi, which can make S or C negative at low temperature.
    spectral_linear_correction: bool = True

    # Execution (no effect on predictions beyond rounding)
    response_derivatives: Literal["jvp", "reverse"] = "jvp"
    # Evaluates the queries of all modes in one pass.
    fused_query_modes: bool = False

    # Experimental adapter (query mode 4). Each option turns on one correction term of query mode 3.
    # Static energy per atom, and a pressure shift p: G(T, P) = G3(T, P + p) - [G3(0, p) - G3(0, 0)].
    experimental_static_offset: bool = False
    experimental_pressure_shift: bool = False
    # Sommerfeld term -gamma T^2 / 2.
    experimental_electronic: bool = False
    # Reference energy per element (not part of G).
    experimental_element_references: bool = False
    experimental_adapter_width: int = 64
    experimental_adapter_layers: int = 2
    # A second static offset that depends on composition only.
    experimental_composition_offset: bool = False
    # MP2020-type +U offset: a constant per HUBBARD_ELEMENTS atom in structures with O or F.
    experimental_hubbard_offset: bool = False
    # Size of the energy MLPs (0: the adapter's).
    experimental_static_width: int = 0
    experimental_static_layers: int = 0
    # Constant per metal atom in structures with a nonmetal.
    experimental_metal_offset: bool = False
    # Electronic free energy with gamma going from gamma0 to gamma1 with temperature, scaled per structure class.
    experimental_electronic_dos: bool = False
    experimental_electronic_scale: bool = False
    # Magnetic entropy k ln(beta + 1) per atom, scaled per element family.
    experimental_magnetic: bool = False
    experimental_magnetic_scale: bool = False
    # Factor on a2 and a3 per structure class.
    experimental_anharmonic_scale: bool = False
    # Input of the static offset: the head's input and coefficients, or the UMA invariants.
    experimental_static_features: Literal["head", "uma"] = "head"
    # The static offset uses each atom's own inputs, without structure means.
    experimental_static_local: bool = False
    # "all_metal" removes the static offset from structures without nonmetals.
    experimental_structure_mask: Literal["none", "all_metal"] = "none"
    # What replaces it there: nothing, or the teacher_composition term.
    experimental_structure_mask_fill: Literal["zero", "teacher_composition"] = "zero"
    # B > 0 (meV/atom) keeps the mean static offset of masked structures within B of that fill, as fill + B tanh(d / B).
    experimental_structure_mask_bound_meV: float = 0.0
    # x0 > 0: the +U offset times clip((x - start) / (x0 - start), 0, 1), x the O + F fraction of the atom's sphere.
    experimental_hubbard_fraction: float = 0.0
    experimental_hubbard_fraction_start: float = 0.0
    # Another such factor of the nonmetal fraction of the sphere, rising from start to end.
    experimental_hubbard_nonmetal_start: float = 0.0
    experimental_hubbard_nonmetal_end: float = 0.0
    # Composition offset copied from a teacher adapter, scaled per structure class.
    experimental_teacher_composition: bool = False
    experimental_teacher_scale: bool = False
    # Factor on each atom's spectrum temperatures, from its own UMA invariants, or from the composition and thus the
    # same for all polymorphs.
    experimental_spectral_local: bool = False
    experimental_spectral_local_inputs: Literal["uma", "composition"] = "uma"
    # g > 0: the electronic free energy varies as (V / V_ref)^g, which adds a thermal pressure -g G_el / V_ref.
    experimental_electronic_pressure_exponent: float = 0.0
    # Ordering temperature T* per atom from its element and the composition, with the Inden-Hillert-Jarl form of the
    # magnetic term. Without it the magnetic entropy does not depend on T.
    experimental_magnetic_tstar: bool = False
    # "lattice" adds each atom's lattice type to the input of the T* network.
    experimental_magnetic_tstar_inputs: Literal["", "lattice"] = ""
    # Zeroes the magnetic term outside MAGNETIC_SITE_ELEMENTS.
    experimental_magnetic_site_gate: Literal["", "open_shell"] = ""
    # Sommerfeld constant per element for the metals the electronic DOS term masks (ELEMENT_ELECTRONIC_ELEMENTS).
    experimental_element_electronic: bool = False
    # Where the electronic DOS term is masked: per structure by the lists for a DOS without spin polarization ("dos"),
    # or per atom by those for a spin-polarized one ("mp_atom").
    experimental_electronic_dos_rule: Literal["dos", "mp_atom"] = "dos"
    # Atoms with the per-element Sommerfeld term: all in metals, or only those that "mp_atom" masks.
    experimental_element_electronic_scope: Literal["metallic", "atom_masked"] = "metallic"
    # S_cap > 0 (J/(K mol-atom)): S = S_cap tanh(gamma T / S_cap) instead of gamma T.
    experimental_element_electronic_cap_J: float = 0.0
    # "not_all_metal" removes the teacher_composition term from structures without nonmetals.
    experimental_teacher_scope: Literal["all", "not_all_metal"] = "all"
    # "sphere" gates the composition terms by the O + F and nonmetal fractions of the atom's sphere (the
    # experimental_hubbard_* edges) instead of its first shell.
    experimental_offset_gates: Literal["shell", "sphere"] = "shell"
    # Evaluates every composition rule of the adapter in each atom's first shell (EXPERIMENTAL_LOCAL_SHELL) instead of
    # its structure, so distant atoms do not affect each other. The softest atom of the shell bounds the pressure shift.
    experimental_local_rules: bool = False
    # With local rules, the pressure shift that is bounded: the structure mean or the atom's own.
    experimental_local_request: Literal["structure", "atom"] = "structure"
    # Replaces the structure means in the adapter's inputs by averages over each atom's cutoff sphere, repeated `passes`
    # times. "balanced" weights are symmetric, so repeated passes converge to the plain structure mean.
    experimental_local_means: bool = False
    experimental_local_means_passes: int = 1
    experimental_local_means_weights: Literal["pooling", "balanced"] = "pooling"

    # UMA invariants in the thermal head
    # Adds an MLP of the standardized invariants (and the head's input) to the raw thermal columns.
    thermal_uma_features: bool = False
    # "harmonic" corrects the basis columns only, "all" also the anharmonic ones.
    thermal_uma_columns: Literal["harmonic", "all"] = "harmonic"
    thermal_uma_layers: int = 2

    # r2SCAN overlay (level "r2scan"): corrections of the base coefficients from MLPs of the UMA invariants
    # Factor on each atom's spectrum temperatures.
    r2scan_overlay: bool = False
    r2scan_overlay_width: int = 256
    r2scan_overlay_layers: int = 3
    # Pressure shift along the static isotherm, G(T, P + p) - [H_s(p) - H_s(0)].
    r2scan_pressure_shift: bool = False
    # Static energy terms: experimental_* options (JSON, STATIC_COMPONENT_FIELDS) of an adapter kept in the overlay.
    r2scan_static: str = ""
    # Shifts of ln B0 and B'.
    r2scan_eos_shift: bool = False
    # "kept" scales B0 and the pressure shift alike, so B changes at an unchanged volume.
    r2scan_eos_volume: Literal["", "kept"] = ""
    # Multiplies the spectral shift by 1 - P(metal).
    r2scan_metal_gate: Literal["", "spectral"] = ""
    # P(metal): 1 for compositions without nonmetals, 0 for all others.
    r2scan_metal_rule: Literal["", "composition"] = ""
    # Gives all-metal structures the composition mean of a per-element table of spectral shifts.
    r2scan_metal_spectral: Literal["", "composition"] = ""
    # P(metal) per atom, from the nonmetals in its first shell.
    r2scan_metal_local: bool = False
    # n > 0: the metal table value of an atom is t + f^n (a - t), f its own-element fraction and a the element's value.
    r2scan_metal_anchor: float = 0.0
    # Local rules and sphere means for the static terms, and their mask bound on sphere means.
    r2scan_static_local: bool = False
    r2scan_static_bound_sphere: bool = False
    # Pressure shift and B0 change per atom instead of per structure.
    r2scan_volume_local: bool = False
    # Sphere means instead of structure means in the overlay.
    r2scan_local_means: bool = False
    # The experimental_hubbard_* options of the static terms.
    r2scan_static_hubbard_fraction: float = 0.0
    r2scan_static_hubbard_fraction_start: float = 0.0
    r2scan_static_hubbard_nonmetal_start: float = 0.0
    r2scan_static_hubbard_nonmetal_end: float = 0.0
    # Averaging passes of the overlay's sphere means.
    r2scan_local_passes: int = 3

    # UMA invariants
    # e0 > 0 smooths the l = 1 and l = 2 norms h near zero: sqrt(h^2 + e0^2) - e0 or h^2 / sqrt(h^2 + e0^2).
    uma_invariant_smoothing: float = 0.0
    uma_invariant_smoothing_form: Literal["shifted", "ratio"] = "shifted"
    # e0 of the l = 1 norms (None: the same).
    uma_invariant_smoothing_l1: float | None = None

    def __post_init__(self) -> None:
        check_config(self)
        object.__setattr__(self, "r2scan_metal_anchor", float(self.r2scan_metal_anchor))
        if self.r2scan_static:
            unknown = sorted(set(json.loads(self.r2scan_static)) - set(STATIC_COMPONENT_FIELDS))
            if unknown:
                raise ValueError(f"r2scan_static holds fields of no static energy term: {unknown}")
            if not static_component_config(self).experimental_terms:
                raise ValueError("r2scan_static enables no static energy term")

    @property
    def neighborhood_inputs(self) -> bool:
        """Whether encoding needs each atom's first shell and cutoff sphere."""

        return bool(
            self.experimental_local_rules
            or self.r2scan_metal_local
            or self.r2scan_static_local
            or self.r2scan_local_means
        )

    @property
    def adapter_uma_inputs(self) -> bool:
        """Whether the experimental adapter reads the UMA invariants."""

        spectral = self.experimental_spectral_local and self.experimental_spectral_local_inputs == "uma"
        return self.experimental_static_features == "uma" or spectral

    @property
    def levels(self) -> tuple[str, ...]:
        """The levels of theory the model predicts, in the order of LEVELS."""

        present = (True, self.r2scan_overlay, self.has_experimental_adapter)
        return tuple(level for level, has in zip(LEVELS, present, strict=True) if has)

    @property
    def experimental_terms(self) -> tuple[str, ...]:
        """The enabled terms of the experimental adapter, in output-column order."""

        return tuple(term for term in EXPERIMENTAL_TERMS if getattr(self, f"experimental_{term}"))

    @property
    def has_experimental_adapter(self) -> bool:
        return bool(self.experimental_terms) or self.experimental_element_references

    @property
    def gruneisen_q_range(self) -> tuple[float, float] | None:
        """``(gruneisen_q_min, gruneisen_q_max)``, or None for the default bound."""

        if self.gruneisen_q_min is None or self.gruneisen_q_max is None:
            return None
        return float(self.gruneisen_q_min), float(self.gruneisen_q_max)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# Fields that select an execution path only. Checkpoints load under any of their values.
EXECUTION_FIELDS = ("backend", "response_derivatives", "fused_query_modes")
# The experimental_* fields that ModelConfig.r2scan_static may set: the static energy terms and their options.
STATIC_COMPONENT_FIELDS = tuple(
    f"experimental_{name}"
    for name in (
        "static_offset", "composition_offset", "hubbard_offset", "metal_offset", "teacher_composition", "teacher_scale",
        "adapter_width", "adapter_layers", "static_width", "static_layers", "static_features", "static_local",
        "structure_mask", "structure_mask_fill", "structure_mask_bound_meV",
    )
)


def static_component_config(config: ModelConfig) -> ModelConfig:
    """Configuration of the adapter that holds the overlay's static terms: only ``config.r2scan_static`` is enabled."""

    defaults = {
        field.name: field.default
        for field in dataclass_fields(ModelConfig)
        if field.name.startswith(("experimental_", "r2scan_"))
    }
    fields = {**defaults, **json.loads(config.r2scan_static)}
    if config.r2scan_static_local:
        fields.update(
            experimental_local_rules=True,
            experimental_local_request="atom",
            experimental_local_means=True,
            experimental_local_means_passes=int(config.r2scan_local_passes),
            experimental_local_means_weights="balanced",
        )
        if config.r2scan_static_hubbard_fraction > 0.0 and fields["experimental_hubbard_offset"]:
            for name in ("fraction", "fraction_start", "nonmetal_start", "nonmetal_end"):
                fields[f"experimental_hubbard_{name}"] = float(getattr(config, f"r2scan_static_hubbard_{name}"))
    return replace(config, **fields)
