.. _residual_photons:

Residual photons
================

Photons left in the readout resonator after a measurement shift the frequency of the qubit (ac-Stark shift) and dephase it,
degrading any operation following the measurement.
This protocol measures them through a Ramsey experiment on the qubit, following
:cite:t:`McClure_2016`.

Theory
------

With the conventions of :ref:`dispersive_shift`, each photon in the resonator shifts the qubit frequency by :math:`2\chi`,
where :math:`\chi = (\omega_{r,1} - \omega_{r,0}) / 2`.
After the drive is switched off, the resonator population decays as :math:`n_0 e^{-\kappa t}`, where :math:`\kappa` is
the loaded linewidth.

The excited state probability measured after a Ramsey with delay :math:`t` between the two :math:`\pi/2` pulses is
(Eq. (1) of :cite:t:`McClure_2016`)

.. math::

	S(t) = \frac{1}{2} \left[ 1 - \operatorname{Im} \left(
		e^{-(\Gamma_2 + i\Delta) t + i(\phi_0 - 2 n_0 \chi \tau)} \right) \right],
	\qquad
	\tau = \frac{1 - e^{-(\kappa + 2i\chi) t}}{\kappa + 2i\chi}

where :math:`n_0` is the number of photons at the beginning of the Ramsey, :math:`\Delta` the detuning of the qubit from
the drive, and :math:`\Gamma_2 = 1 / T_2^*` the qubit dephasing rate of a Ramsey.
The real part of :math:`\chi\tau` describes the ac-Stark shift, and its imaginary part the measurement-induced dephasing.
Since the population decays during the Ramsey, both the amplitude and the frequency of the oscillation are modulated.

The model assumes a linear resonator, no drive during the Ramsey, and it excludes the thermal photons, which are absorbed
in :math:`\Gamma_2`.

Protocol description
^^^^^^^^^^^^^^^^^^^^

The qubit is prepared either in :math:`\ket{0}` or in :math:`\ket{1}`. Then

1. the native measurement populates the resonator, possibly with a different probe amplitude, duration, or envelope (e.g. rectangular, for a passive depletion, or a candidate depletion pulse), while the final measurement is always the native one;
2. after a wait time ``relax``, a detuned Ramsey is played, sweeping the delay between the :math:`\pi/2` pulses;
3. after a further ``buffer`` time, the qubit is measured.

.. warning::

	The first measurement is played at the native readout frequency :math:`f_{ro}`, shared with the final one, since
	they use the same probe channel.
	:cite:t:`McClure_2016` instead drive the resonator at the midpoint of the dressed frequencies,
	:math:`(f_r^{(0)} + f_r^{(1)}) / 2 = f_r^{(0)} + \chi`, such that the steady-state photon number is the same for both
	qubit states.
	Away from the midpoint, the two states are populated differently: in the linear regime,

	.. math::

		\frac{n_{ss}^{(1)}}{n_{ss}^{(0)}} = \frac{(f_{ro} - f_r^{(0)})^2 + (\kappa / 2)^2}{(f_{ro} - f_r^{(1)})^2 + (\kappa / 2)^2}

	e.g. 0.41, with the parameters of the paper, for a readout at :math:`f_r^{(0)}`.
	Thus, :math:`n_0` is expected to differ between the prepared states, and in an amplitude sweep the two states
	follow :math:`n_0 \propto A^2` with different slopes.
	Moreover, the ring-up of a detuned drive oscillates, before settling, such that a short first measurement may end
	far from the steady state.
	The ring-down rate :math:`\kappa`, and the model of the Ramsey, are instead unaffected.

For each prepared state, :math:`n_0` and :math:`\phi_0` are fitted, while :math:`\kappa` and :math:`\chi` are fixed,
from the platform calibration.
The readout imperfections are accounted for by fitting the offset and the amplitude of the oscillation as well.

:math:`\Delta` and :math:`\Gamma_2` are fitted too, starting from the drive frequency, the Ramsey detuning, and the
calibrated :math:`T_2^*`.
The decay is generalized to :math:`e^{-(\Gamma_2 t)^\beta}`, with the exponent :math:`\beta \in [1, 2]` fitted as well:
quasi-static noise, e.g. :math:`1/f` flux noise in flux-tunable qubits, gives a Gaussian decay (:math:`\beta = 2`),
which an exponential model would compensate with a spurious measurement-induced dephasing, i.e. biasing :math:`n_0`.
The photons only affect the transient within a few :math:`1/\kappa`, after which they leave a constant phase and
contrast, while :math:`\Delta` and :math:`\Gamma_2` are set by the whole trace.
Thus, fitting them costs little precision, while even a small error on fixed values would bias :math:`n_0`: e.g. a
residual detuning of 20 kHz hides 0.1 photons, which is the order of the typical target.
In simulations with qubit frequency and :math:`T_2^*` fluctuating between runs, as for flux-tunable qubits, fitting them
reduces the total error on :math:`n_0` by a factor 2-5, while costing up to 1.7 times the shots on a perfectly stable
qubit.
For the same reason, a delay range much longer than :math:`1/\kappa` should be used.

.. note::

	It is warmly recommended to run a :ref:`Ramsey <ramsey>` right before this protocol, to calibrate the drive
	frequency and :math:`T_2^*`, used as initial guesses of the fit.
	The fit is reliable as long as the residual detuning is small compared to the inverse of the delay range.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.readout.depletion.ramsey.ResidualPhotonsParameters
	:noindex:

Example
^^^^^^^

.. code-block:: yaml

    - id: residual photons
      operation: residual_photons
      parameters:
        delay: [0, 600, 4]
        detuning: 10_000_000
        relax: 0
        buffer: 400
        nshots: 1024

Requirements
^^^^^^^^^^^^

- :ref:`resonator_spectroscopy`, for the linewidth :math:`\kappa`
- :ref:`dispersive_shift`, for :math:`\chi`
- :ref:`ramsey`, for the drive frequency and :math:`T_2^*`
- :ref:`single-shot`
