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
2. after a wait time ``relax``, a detuned Ramsey is played, sweeping the delay between the :math:`\pi/2` pulses, with the
   detuning implemented by the phase of the second one, such that the drive frequency, and thus the preparation of
   :math:`\ket{1}`, stays calibrated;
3. after a further ``buffer`` time, the qubit is measured.

The ring-down before the Ramsey is ``relax``, plus the part of the first measurement following its probe, e.g. a longer
acquisition, reported as an offset.
The photons left right after the native measurement, i.e. without overrides and with ``relax = 0``, are stored in the
readout calibration, for each prepared state.

The Ramsey only measures a limited number of photons.
Once the resonator is empty, they leave the contrast reduced by :math:`e^{-d}`, with
:math:`d = 4 n_0 \chi^2 / (\kappa^2 + 4 \chi^2)`, i.e. about :math:`e^{-n_0 / 2}` for :math:`\kappa \approx 2|\chi|`.
With many photons, the contrast is lost within the first delays, and the few points before constrain :math:`n_0` only
loosely: the fit is then unreliable, even if its error looks reasonable.
Thus, photons with :math:`d > 3`, leaving less than 5% of the contrast, are not stored.
A lower probe amplitude, a shorter probe, or the ring-down below measure them instead.

.. warning::

	The first measurement is played at the native readout frequency, shared with the final one, since they use the same
	probe channel.
	:cite:t:`McClure_2016` instead drive the resonator at the midpoint of the dressed frequencies,
	:math:`f_r^{(0)} + \chi`, such that both qubit states reach the same number of photons.
	Away from the midpoint, the two states are populated differently, so that :math:`n_0` differs between them, unlike in
	the paper.

	The analysis is not affected.
	During the Ramsey, the field with the qubit in :math:`\ket{0}` and the one in :math:`\ket{1}` both start from the
	field left by the first measurement, and the qubit only senses their product, :math:`n_0 e^{-(\kappa + 2i\chi) t}`.
	Thus, only the number of photons :math:`n_0` enters Eq. (1), whatever frequency, envelope and duration produced it,
	and the ring-down rate is :math:`\kappa` in any case.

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
Thus, fitting them costs little precision, as long as the delays resolve them, while even a small error on fixed
values would bias :math:`n_0`: e.g. a residual detuning of 20 kHz hides 0.1 photons, which is the order of the typical
target.
For the same reason, fine steps over the first few :math:`1/\kappa` are more valuable than a long delay range.

The following table compares the RMS error on :math:`n_0`, from simulations with the parameters of the paper (600 ns
delay range, 4 ns steps, 1000 shots), fixing :math:`\Delta` and :math:`T_2^*` to the values of a preceding Ramsey, with
an exponential decay, or fitting them, together with :math:`\beta`.
The fluctuations are the spread between runs of the qubit frequency, and the relative one of :math:`T_2^*`, while a
Gaussian decay models quasi-static noise.

.. list-table::
	:header-rows: 1

	* - :math:`n_0`
	  - fluctuations
	  - decay
	  - fixed
	  - fitted
	* - 0.1
	  - none
	  - exponential
	  - 0.032
	  - 0.042
	* - 0.1
	  - 10 kHz, 20%
	  - exponential
	  - 0.053
	  - 0.042
	* - 0.1
	  - 30 kHz, 30%
	  - exponential
	  - 0.113
	  - 0.050
	* - 0.1
	  - none
	  - Gaussian
	  - 0.100
	  - 0.040
	* - 1.0
	  - none
	  - exponential
	  - 0.040
	  - 0.049
	* - 1.0
	  - 30 kHz, 30%
	  - Gaussian
	  - 0.227
	  - 0.045

Fitting costs up to 1.7 times the shots on a perfectly stable qubit, while fixing leaves an error that more shots can
not reduce.

The decay is the exception, when :math:`T_2^*` is much longer than the delay range.
Over the delays, it is then a slow, nearly constant envelope, which the fitted amplitude absorbs, such that even a
rough :math:`T_2^*` leaves a negligible bias.
Fitting :math:`\Gamma_2` and :math:`\beta` instead is not constrained by the data, and trades them with the
measurement-induced dephasing, increasing the error on :math:`n_0`.
Thus, the decay is fixed to the calibrated :math:`T_2^*`, with an exponential decay, if it exceeds ``freeze_decay``
times the delay range (20 by default), while :math:`\Delta` is always fitted.
The decay is only fixed to a Ramsey :math:`T_2^*`, not to the fallbacks of the initial guess.

The following table compares the RMS error on :math:`n_0`, fitting the decay or fixing it, from simulations with a
600 ns delay range, 12 ns steps, a 10 MHz detuning, :math:`n_0 = 0.3` and 300 shots, :math:`\kappa / 2\pi =` 642 kHz
and :math:`\chi / 2\pi = -` 323 kHz.
The ranges span exponential and Gaussian decays, with the fixed :math:`T_2^*` off by :math:`\pm` 30%.

.. list-table::
	:header-rows: 1

	* - :math:`T_2^*` / delay range
	  - fitted
	  - fixed
	* - 1
	  - 0.15 -- 0.18
	  - 0.08 -- 0.30
	* - 5
	  - 0.11 -- 0.14
	  - 0.09 -- 0.30
	* - 10
	  - 0.10 -- 0.12
	  - 0.07 -- 0.19
	* - 20
	  - 0.10 -- 0.11
	  - 0.06 -- 0.11
	* - 30
	  - 0.09 -- 0.12
	  - 0.05 -- 0.09
	* - 50
	  - 0.10
	  - 0.05 -- 0.07
	* - 100
	  - 0.09 -- 0.11
	  - 0.05 -- 0.06

Above 30, fixing the decay is never worse, and halves the error, which is worth four times the shots.
Below, the worst case is a Gaussian decay with an underestimated :math:`T_2^*`, against which the fixed exponential
decay is too fast.
At 20, fixing it is only slightly worse in that case, while it still halves the error otherwise.
On hardware, on a flux-tunable qubit with :math:`T_2^*` 24 times the delay range, it reduced the error on the
ring-down linewidth by more than three times.
For fixed-frequency qubits, whose decay is exponential, ``freeze_decay`` may be lowered to about 10.
A stale :math:`T_2^*` biases the photons instead, since their dephasing absorbs the missing decay, cf.
`Resonator depletion`_: the Ramsey should be recent.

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

Resonator depletion
-------------------

The ``resonator_depletion`` protocol sweeps ``relax`` as well, measuring the ring-down of the residual photons
(Fig. 2b of :cite:t:`McClure_2016`).
The photons fitted from each Ramsey decay as :math:`n e^{-\kappa t} + c`, which gives the linewidth :math:`\kappa`,
shared by the two qubit states, and the photons :math:`n` left right after the first measurement, for each state.

The constant offset :math:`c`, fitted for each state, is the part of the fitted photons which does not decay with the
relax time.
It is not asserted to be photons: any constant bias of the Ramsey fit appears in the same way, e.g. an offset
:math:`\delta` of the frequency reference of the Ramsey, which shifts the qubit as :math:`\delta / 2\chi` photons would,
or a distortion of its first delays.
On hardware, with the decay fixed to a stale :math:`T_2^*`, it was observed at 0.15–0.6 photons, flat from 2 to 4 µs
after the measurement, and the exponential alone underestimated :math:`\kappa` by a factor two.
The traces there, with the resonator empty, decayed as a Gaussian with a 1.6 µs time, against a calibrated 36 µs
one: the dephasing of the photons absorbed the missing decay.
Thus, unlike ``residual_photons``, ``resonator_depletion`` fits the decay of each trace by default (``freeze_decay``
is ``None``), which removed the offset, at the cost of about twice the error on :math:`\kappa`.
The offset is kept as a safeguard against other constant biases.
The relax times should extend well beyond the decay, to a few µs, such that the offset is resolved.
The reduced :math:`\chi^2` of the ring-down fit is reported: well above 1, the ring-down is not described by the model.
Photons too many to be measured are excluded (cf. ``SATURATION``), together with all the shorter relax times, whose
saturated Ramsey may alias to few photons.

This is a time-domain measurement of the rate which actually empties the resonator, independent of :math:`\chi`, which
only sets the scale of the photons.
Since the photons fitted from each Ramsey depend on :math:`\kappa` as well, the Ramsey fits start from the calibrated
one, and they are repeated with the one from the ring-down, until it converges.
This matters beyond a scale of the photons: on hardware, Ramsey fits with a :math:`\kappa` 40% low biased the
ring-down linewidth by 7–9%.
The sign of the detuning is chosen once for all the traces of a qubit, fitting them best together, since it is set by
the electronics, while a single trace determines it only through the ac-Stark shift of its photons, i.e. poorly after
long relax times.
The linewidth is then stored in the calibration, together with the photons, if the first measurement is the native one.

Together, :math:`n` and :math:`\kappa` give the photons left after any latency following the measurement.

The ring-down is a refinement of the linewidth measured in the frequency domain, by the :ref:`resonator_spectroscopy`,
and a validation of the photons measured by ``residual_photons``.
It is not needed for the calibration of the readout operations: the linewidth, from any source, and the photons left
by the measurement, from ``residual_photons``, are enough to compute the photons left after any latency.

.. autoclass:: qibocal.protocols.readout.depletion.ringdown.ResonatorDepletionParameters
	:noindex:

.. code-block:: yaml

    - id: resonator depletion
      operation: resonator_depletion
      parameters:
        delay: [0, 600, 4]
        detuning: 10_000_000
        relax: [0, 3000, 100]
        nshots: 1024
