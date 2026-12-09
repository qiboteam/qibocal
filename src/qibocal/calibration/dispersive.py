r"""Dispersive regime relations between transmon and readout resonator.

All the relations are derived within the rotating-wave approximation, to the leading
order in :math:`g / \Delta`, following Koch et al., Phys. Rev. A 76, 042319 (2007)
(https://arxiv.org/abs/cond-mat/0703002).

Conventions:

- all quantities are expressed as ordinary frequencies [Hz], i.e. :math:`\omega / 2\pi`
- :math:`\Delta = \omega_{01} - \omega_r` is the detuning of the qubit from the bare
  resonator
- :math:`\alpha = \omega_{12} - \omega_{01}` is the anharmonicity, negative for a
  transmon
- :math:`\chi = (\omega_r^{(1)} - \omega_r^{(0)}) / 2` is the dispersive shift, i.e. half
  the separation of the dressed resonator frequencies, with the qubit in :math:`|1\rangle`
  and :math:`|0\rangle`

When the anharmonicity is not known (``None``), the two-level limit
:math:`|\alpha| \to \infty` is used.
"""

import numpy as np

__all__ = [
    "coupling_from_dispersive_shift",
    "dispersive_shift",
    "dressed_resonator_frequency",
]


def dressed_resonator_frequency(bare_frequency, qubit_frequency, coupling):
    r"""Resonator frequency, dressed by the qubit in :math:`|0\rangle`.

    .. math::

        \omega_r^{(0)} = \omega_r - \frac{g^2}{\Delta}

    Since the ground state only couples to :math:`|1\rangle`, the expression is the same
    for a transmon and a two-level system.

    It supports NumPy arrays, e.g. to model the flux dependence.
    """
    return bare_frequency - coupling**2 / (qubit_frequency - bare_frequency)


def _anharmonic_factor(detuning: float, anharmonicity: float | None) -> float:
    r"""Factor :math:`\alpha / (\Delta + \alpha)` relating transmon and two-level shifts."""
    if anharmonicity is None:
        return 1.0
    return anharmonicity / (detuning + anharmonicity)


def dispersive_shift(
    coupling: float, detuning: float, anharmonicity: float | None = None
) -> float:
    r"""Dispersive shift of a transmon.

    .. math::

        \chi = \frac{g^2}{\Delta} \frac{\alpha}{\Delta + \alpha}

    reducing to :math:`g^2 / \Delta` for a two-level system.
    """
    return coupling**2 / detuning * _anharmonic_factor(detuning, anharmonicity)


def coupling_from_dispersive_shift(
    chi: float, detuning: float, anharmonicity: float | None = None
) -> float:
    """Coupling from the dispersive shift.

    It is the inverse of :func:`dispersive_shift`. Only magnitudes are used, since the
    sign of the coupling is not physical.
    """
    return float(
        np.sqrt(np.abs(chi * detuning / _anharmonic_factor(detuning, anharmonicity)))
    )
