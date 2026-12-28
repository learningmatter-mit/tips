"""Element lists and composition classes used by the correction terms (atomic numbers throughout)."""

from __future__ import annotations

# Nonmetals: H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, Ge, As, Se, Br, Kr, Sb, Te, I, Xe, At, Rn.
STATIC_SCALE_NONMETALS = (1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86)
# A composition without any of these is all-metal.
METALLICITY_NONMETALS = STATIC_SCALE_NONMETALS
# Chemistry classes, first match wins: one element; O; F, Cl, Br, I; S, Se, Te; N, P, As, Sb; metals only; other
# (carbides, borides, silicides, hydrides).
STATIC_SCALE_CLASSES = ("element", "oxide", "halide", "chalcogenide", "pnictide", "intermetallic", "other")
STATIC_SCALE_ANIONS = ((8,), (9, 17, 35, 53), (16, 34, 52), (7, 15, 33, 51))

# The +U offset. The omat task of UMA follows the OMat24 / Materials Project settings, which use PBE+U for the oxides
# and fluorides of these elements.
HUBBARD_ELEMENTS = (23, 24, 25, 26, 27, 28, 42, 74)  # V, Cr, Mn, Fe, Co, Ni, Mo, W
HUBBARD_ANIONS = (8, 9)  # O, F

# Element families of the magnetic scale: Sc-Zn, La-Lu, Ac-Lr, everything else.
MAGNETIC_FAMILIES = ("3d", "4f", "5f", "other")
# Elements with a common oxidation state that leaves a 3d, 4f or 5f shell partially filled: Ti-Cu, Ce-Yb, Pa-Cm.
MAGNETIC_SITE_ELEMENTS = tuple(range(22, 30)) + tuple(range(58, 71)) + tuple(range(91, 97))

# Where a DOS without spin polarization is unreliable, so the electronic DOS term is masked (rule "dos"): open f shells,
# elements the DOS teacher does not support, all-metal structures with a magnetic metal, compounds with a magnetic ion.
ELECTRONIC_DOS_F_ELEMENTS = tuple(range(58, 71)) + tuple(range(89, 97))
ELECTRONIC_DOS_UNSUPPORTED = (85, 87, 88) + tuple(range(89, 95))
ELECTRONIC_DOS_MAGNETIC_METALS = (24, 25, 26, 27, 28) + tuple(range(58, 70))
ELECTRONIC_DOS_MAGNETIC_IONS = (23, 24, 25, 26, 27, 28) + tuple(range(58, 71)) + tuple(range(89, 97))
# Elements of the per-element Sommerfeld term: the metals that rule "dos" masks.
ELEMENT_ELECTRONIC_ELEMENTS = tuple(sorted(set(ELECTRONIC_DOS_MAGNETIC_METALS) | set(ELECTRONIC_DOS_F_ELEMENTS)))

# The same for a spin-polarized DFT DOS (rule "mp_atom"): an f shell at the Fermi level (Ce, Eu, Gd, Pa-Lr) or an
# uncovered element (At, Fr, Ra); Mn without a nonmetal around it (antiferromagnets computed as ferromagnets); V-Cu ions
# with an ionic partner (H, O, F, S, Cl, Se, Br, Te, I), magnetic insulators whose DOS is mostly metallic.
ELECTRONIC_DOS_MP_F_ELEMENTS = (58, 63, 64) + tuple(range(91, 104)) + (85, 87, 88)
ELECTRONIC_DOS_MP_AFM_METALS = (25,)
ELECTRONIC_DOS_MP_IONS = (23, 24, 25, 26, 27, 28, 29)
ELECTRONIC_DOS_MP_ANIONS = (1, 8, 9, 16, 17, 34, 35, 52, 53)
# Number c of partners an atom may have before its environment counts as ionic or compound, min(1, max(0, n - c)), so a
# metal atom next to one interstitial H or O stays metallic.
ELECTRONIC_DOS_DILUTE_PARTNERS = 1.0
