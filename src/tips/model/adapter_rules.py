"""Composition rules of the experimental adapter: raw columns from stored per-element and per-class values.

By default a rule uses the elements of the atom's structure. With ``local`` (``[atoms, elements]`` soft element counts
of each atom's first shell, the atom included) it uses that shell, and yes/no answers become presences in [0, 1].
``sphere`` holds the element fractions of each atom's cutoff sphere, for the options that use them.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .elements import ELECTRONIC_DOS_DILUTE_PARTNERS, STATIC_SCALE_CLASSES


class CompositionRulesMixin:
    """Rules of ExperimentalAdapter, which holds the tables, masks and options."""

    @staticmethod
    def _local_count(local: Tensor, mask: Tensor) -> Tensor:
        """Soft count of the elements of ``mask`` in each atom's shell."""

        return local @ mask.to(local.dtype)

    def _local_presence(self, local: Tensor, mask: Tensor) -> Tensor:
        return self._local_count(local, mask).clamp(max=1.0)

    @staticmethod
    def _structure_count(mask: Tensor, numbers: Tensor, batch: Tensor, n_graphs: int) -> Tensor:
        """Number of atoms of each structure whose element is in ``mask``."""

        hits = mask.index_select(0, numbers).long()
        return torch.zeros(n_graphs, dtype=torch.long, device=numbers.device).index_add_(0, batch, hits)

    def all_metal(self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None) -> Tensor:
        """Per atom: whether its structure (or shell) has no nonmetal."""

        if local is not None:
            return 1.0 - self._local_presence(local, self.nonmetal_mask)
        count = self._structure_count(self.nonmetal_mask, atomic_numbers.long(), batch, n_graphs)
        return (count == 0).index_select(0, batch)

    # Sphere gates

    def sphere_presence(self, fraction: Tensor) -> Tensor:
        """clip((x - a) / (b - a), 0, 1) of a sphere fraction x, a = hubbard_fraction_start, b = hubbard_fraction."""

        start = self.hubbard_fraction_start
        return ((fraction - start) / (self.hubbard_fraction - start)).clamp(0.0, 1.0)

    def sphere_nonmetal_gate(self, sphere: Tensor) -> Tensor:
        """The same form for the nonmetal fraction, with the edges hubbard_nonmetal."""

        lower, upper = self.hubbard_nonmetal
        nonmetal = sphere @ self.nonmetal_mask.to(sphere.dtype)
        return ((nonmetal - lower) / (upper - lower)).clamp(0.0, 1.0)

    # Chemistry classes (STATIC_SCALE_CLASSES)

    def structure_classes(self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int) -> Tensor:
        """Class index of each structure."""

        present = self._present_elements(atomic_numbers, batch, n_graphs)
        category = self.static_scale_category
        has = [(present & (category == index).unsqueeze(0)).any(dim=1) for index in range(1, 6)]
        classes = torch.full((n_graphs,), 6, dtype=torch.long, device=present.device)
        nonmetal = has[0] | has[1] | has[2] | has[3] | has[4]
        classes = torch.where(~nonmetal, torch.full_like(classes, 5), classes)
        for index in (4, 3, 2, 1):  # the first match is written last
            classes = torch.where(has[index - 1], torch.full_like(classes, index), classes)
        return torch.where(present.sum(dim=1) == 1, torch.zeros_like(classes), classes)

    def _present_elements(self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int) -> Tensor:
        """``[graphs, elements]``: which elements each structure has."""

        one_hot = F.one_hot(atomic_numbers.long(), self.n_elements)
        counts = torch.zeros(n_graphs, self.n_elements, dtype=torch.long, device=one_hot.device)
        return counts.index_add_(0, batch, one_hot) > 0

    def local_class_weights(self, atomic_numbers: Tensor, local: Tensor) -> Tensor:
        """``[atoms, classes]`` soft class weights (sum 1) from each atom's shell."""

        presence = [self._local_presence(local, self.static_scale_category == index) for index in range(1, 6)]
        own = local.gather(1, atomic_numbers.long().unsqueeze(1)).squeeze(1)
        return self._class_weights(presence, (local.sum(dim=1) - own).clamp(max=1.0))

    def sphere_class_weights(self, atomic_numbers: Tensor, sphere: Tensor) -> Tensor:
        """``[atoms, classes]`` soft class weights from the sphere composition, with sphere_presence of each class."""

        category = self.static_scale_category
        presence = [self.sphere_presence(sphere @ (category == index).to(sphere.dtype)) for index in range(1, 6)]
        own = sphere.gather(1, atomic_numbers.long().unsqueeze(1)).squeeze(1)
        return self._class_weights(presence, self.sphere_presence(1.0 - own))

    @staticmethod
    def _class_weights(presence: list[Tensor], mixed: Tensor) -> Tensor:
        """First match in soft form: each class gets its presence times the absence of the classes before it.

        ``presence`` lists the four anion classes and the other nonmetals, ``mixed`` the presence of another element."""

        weights = mixed.new_zeros(mixed.shape[0], len(STATIC_SCALE_CLASSES))
        rest = torch.ones_like(mixed)
        for index, value in zip((1, 2, 3, 4, 6), presence, strict=True):
            weights[:, index] = rest * value
            rest = rest * (1.0 - value)
        weights[:, 5] = rest
        weights = weights * mixed.unsqueeze(1)
        weights[:, 0] = weights[:, 0] + (1.0 - mixed)
        return weights

    def class_values(
        self, values: Tensor, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> Tensor:
        """Each atom's entry of the per-class table ``values``."""

        if local is not None:
            return self.local_class_weights(atomic_numbers, local) @ values.to(local.dtype)
        classes = self.structure_classes(atomic_numbers, batch, n_graphs)
        return values.index_select(0, classes).index_select(0, batch)

    def class_log_scale(
        self, scale: Tensor, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> Tensor:
        """Each atom's class entry plus the global one, the last of ``scale``."""

        if local is not None:
            return scale[-1] + self.class_values(scale[:-1], atomic_numbers, batch, n_graphs, local)
        classes = self.structure_classes(atomic_numbers, batch, n_graphs)
        return (scale[-1] + scale.index_select(0, classes)).index_select(0, batch)

    # Static energy columns

    def hubbard_column(
        self,
        atomic_numbers: Tensor,
        batch: Tensor,
        n_graphs: int,
        local: Tensor | None = None,
        sphere: Tensor | None = None,
    ) -> Tensor:
        """+U offset (eV) of each atom: its element's constant if O or F is present, or times the sphere gates."""

        numbers = atomic_numbers.long()
        if self.hubbard_fraction > 0.0:
            present = self.sphere_presence(sphere @ self.hubbard_anion_mask.to(sphere.dtype))
            if self.hubbard_nonmetal[1] > 0.0:
                present = present * self.sphere_nonmetal_gate(sphere)
            active = self.hubbard_mask.index_select(0, numbers).to(present.dtype) * present
        elif local is not None:
            present = self._local_presence(local, self.hubbard_anion_mask)
            active = self.hubbard_mask.index_select(0, numbers).to(present.dtype) * present
        else:
            present = self._structure_count(self.hubbard_anion_mask, numbers, batch, n_graphs) > 0
            active = self.hubbard_mask.index_select(0, numbers) & present.index_select(0, batch)
        return self.hubbard_offset_eV.index_select(0, numbers) * active.to(self.hubbard_offset_eV.dtype)

    def metal_column(
        self,
        atomic_numbers: Tensor,
        batch: Tensor,
        n_graphs: int,
        local: Tensor | None = None,
        sphere: Tensor | None = None,
    ) -> Tensor:
        """Compound offset (eV) of each metal atom: its element's constant if a nonmetal is present."""

        numbers = atomic_numbers.long()
        if self.offset_gates == "sphere":
            gate = self.sphere_nonmetal_gate(sphere)
            active = self.metal_mask.index_select(0, numbers).to(gate.dtype) * gate
        elif local is not None:
            present = self._local_presence(local, self.nonmetal_mask)
            active = self.metal_mask.index_select(0, numbers).to(present.dtype) * present
        else:
            present = self._structure_count(self.nonmetal_mask, numbers, batch, n_graphs) > 0
            active = self.metal_mask.index_select(0, numbers) & present.index_select(0, batch)
        return self.metal_offset_eV.index_select(0, numbers) * active.to(self.metal_offset_eV.dtype)

    def teacher_scale_column(
        self,
        atomic_numbers: Tensor,
        batch: Tensor,
        n_graphs: int,
        local: Tensor | None = None,
        sphere: Tensor | None = None,
    ) -> Tensor:
        """Factor on the teacher_composition term, per class.

        With experimental_teacher_scope "not_all_metal" the sphere gate fades it. Without the sphere gate, forward
        removes it from all-metal compositions."""

        if self.offset_gates == "sphere":
            column = self.sphere_class_weights(atomic_numbers, sphere) @ self.teacher_scale.to(sphere.dtype)
            return column * self.sphere_nonmetal_gate(sphere) if self.teacher_scope == "not_all_metal" else column
        return self.class_values(self.teacher_scale, atomic_numbers, batch, n_graphs, local)

    # Thermal columns

    def anharmonic_scale_column(
        self,
        atomic_numbers: Tensor,
        batch: Tensor,
        n_graphs: int,
        local: Tensor | None = None,
        sphere: Tensor | None = None,
    ) -> Tensor:
        """Log factor on the anharmonic coefficients, global plus per class."""

        scale = self.anharmonic_scale_log
        if self.offset_gates == "sphere":
            return scale[-1] + self.sphere_class_weights(atomic_numbers, sphere) @ scale[:-1].to(sphere.dtype)
        return self.class_log_scale(scale, atomic_numbers, batch, n_graphs, local)

    def magnetic_scale_column(self, atomic_numbers: Tensor) -> Tensor:
        """Log factor on the magnetic term, global plus per element family."""

        scale = self.magnetic_scale_log
        return scale[-1] + scale.index_select(0, self.magnetic_family.index_select(0, atomic_numbers.long()))

    def electronic_dos_mask(
        self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> Tensor:
        """Per atom: where the electronic DOS term applies, by the lists of the rule (ELECTRONIC_DOS_*)."""

        if self.dos_rule == "mp_atom":
            return self.electronic_dos_atom_rule(atomic_numbers, batch, n_graphs, local)[0]
        if local is not None:
            f_shell = self._local_presence(local, self.dos_f_mask)
            nonmetal = self._local_presence(local, self.nonmetal_mask)
            ion = self._local_presence(local, self.dos_ion_mask)
            magnetic = nonmetal * ion + (1.0 - nonmetal) * self._local_presence(local, self.dos_metal_mask)
            return (1.0 - f_shell) * (1.0 - magnetic)

        def any_of(mask: Tensor) -> Tensor:
            return self._structure_count(mask, atomic_numbers.long(), batch, n_graphs) > 0

        magnetic = torch.where(any_of(self.nonmetal_mask), any_of(self.dos_ion_mask), any_of(self.dos_metal_mask))
        return (~(any_of(self.dos_f_mask) | magnetic)).index_select(0, batch)

    def electronic_dos_atom_rule(
        self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Per atom, for the rule "mp_atom": the mask (1 - f)(1 - Mn (1 - compound))(1 - ion ionic), and ``ionic``.

        f, Mn and ion are 1 for an atom of the f-shell list, for Mn and for V-Cu. ``ionic`` and ``compound``: whether
        the atom has an ionic (ELECTRONIC_DOS_MP_ANIONS) or a nonmetal partner besides itself, 0 or 1 by the structure,
        or with n partners in its shell min(1, max(0, n - ELECTRONIC_DOS_DILUTE_PARTNERS))."""

        numbers = atomic_numbers.long()
        dtype = self.electronic_scale_log.dtype if local is None else local.dtype

        def environment(mask: Tensor) -> Tensor:
            if local is not None:
                partners = self._local_count(local, mask) - mask.index_select(0, numbers).to(dtype)
                return (partners - ELECTRONIC_DOS_DILUTE_PARTNERS).clamp(0.0, 1.0)
            count = self._structure_count(mask, numbers, batch, n_graphs).index_select(0, batch)
            return ((count - mask.index_select(0, numbers).long()) > 0).to(dtype)

        def own(mask: Tensor) -> Tensor:
            return mask.index_select(0, numbers).to(dtype)

        ionic = environment(self.dos_anion_mask)
        compound = environment(self.nonmetal_mask)
        manganese = own(self.dos_metal_mask) * (1.0 - compound)
        mask = (1.0 - own(self.dos_f_mask)) * (1.0 - manganese) * (1.0 - own(self.dos_ion_mask) * ionic)
        return mask, ionic

    def electronic_scale_columns(
        self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> Tensor:
        """``[atoms, 2]``: log factor on the electronic DOS term (global plus per class) and its mask."""

        log_scale = self.class_log_scale(self.electronic_scale_log, atomic_numbers, batch, n_graphs, local)
        mask = self.electronic_dos_mask(atomic_numbers, batch, n_graphs, local)
        return torch.stack((log_scale, mask.to(log_scale.dtype)), dim=1)

    def element_electronic_columns(
        self, atomic_numbers: Tensor, batch: Tensor, n_graphs: int, local: Tensor | None = None
    ) -> Tensor:
        """``[atoms, 2]``: raw Sommerfeld constant of each atom's element and its weight.

        The weight is 1 for ELEMENT_ELECTRONIC_ELEMENTS in all-metal surroundings. Scope "atom_masked" is
        (1 - ionic)(1 - mask) of the per-atom rule."""

        numbers = atomic_numbers.long()
        raw = self.element_gamma_raw.index_select(0, numbers)
        table = self.element_gamma_table.index_select(0, numbers).to(raw.dtype)
        if self.element_electronic_scope == "atom_masked":
            mask, ionic = self.electronic_dos_atom_rule(atomic_numbers, batch, n_graphs, local)
            weight = table * (1.0 - ionic.to(raw.dtype)) * (1.0 - mask.to(raw.dtype))
        else:
            weight = table * self.all_metal(atomic_numbers, batch, n_graphs, local).to(raw.dtype)
        return torch.stack((raw, weight), dim=1)
