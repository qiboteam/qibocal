.. _resonator_ringdown:

Resonator ring-down
===================

The linewidth :math:`\kappa` of the readout resonator can be measured directly in the time
domain, from the decay of the field it emits once the drive is off.

A rectangular probe drives the resonator on resonance, at the dressed frequency of the
prepared qubit state, and the transmitted field is acquired in
:attr:`qibolab.AcquisitionType.RAW`, well past the end of the probe. After the probe end
:math:`t_\text{end}`, the demodulated envelope is

.. math::

    z(t) = c + A \, e^{-(\kappa / 2 + i \Delta) (t - t_\text{end})},

i.e. the field decays at :math:`\kappa/2`, and the energy at :math:`\kappa`. :math:`\Delta` is the
residual detuning of the probe from the resonator, and :math:`c` a constant baseline.

Compared to the spectroscopy, the measurement is insensitive to the finite probe duration and to
the environment of the resonance (cable delay, background slope, Fano interference), while,
compared to a Ramsey ring-down, it needs no photon number calibration.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.readout.depletion.raw_ringdown.ResonatorRingdownParameters
  :noindex:

How to execute the experiment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: yaml

    - id: resonator ring-down
      operation: resonator_ringdown
      parameters:
        duration: 2000
        ringdown: 2500
        states: [0, 1]
        nshots: 20000
        relaxation_time: 50000

Acquisition
^^^^^^^^^^^

For each qubit and state, the qubit is prepared (with a :math:`\pi` pulse for :math:`|1\rangle`),
and a rectangular probe of the given ``duration`` is played at the corresponding dressed
resonator frequency. The trace is acquired from the smallest acquisition delay, to record the
probe arrival, until ``ringdown`` ns after the probe end. Traces are averaged in hardware. On Qblox,
the scope acquisition is module-wide, hence one execution is performed for each trace, and the
total acquisition length is limited to the scope memory (16384 samples, at 1 GSps).

With ``background``, a reference trace with a zero probe amplitude is acquired in the same way,
and subtracted. This removes offsets which are reproducible across executions. Spurious tones
whose phase is not locked across executions are instead removed by a ``window`` of one of
their periods. Subtracting a reference may even double such a tone, e.g. a DAC clock harmonic
whose phase at the sequence start changes by :math:`\pi` between executions: in that case, use
the ``window`` without ``background``.

Fit
^^^

- The probe arrival is detected from the step of the transmitted field at the probe front, and
  the probe end follows from its duration. This accounts for the time of flight and for the
  acquisition delay.
- The traces are demodulated at the intermediate frequency in software, without filtering, and
  then averaged over boxcar windows of an integer number of IF periods, which remove the residual
  ripple at multiples of the IF. A boxcar maps an exponential into an exponential with the same
  rate, hence it does not bias :math:`\kappa`, and the decimated samples are uncorrelated.
- The first ``skip`` ns after the probe end are excluded, to avoid the analog and digitizer
  response to the drive step.
- The whole trace is fitted, probe on and off. Normalized to the line, the transmitted field is
  :math:`o(t) = p(t) - R\,g(t)`: the probe :math:`p(t)`, 1 while it is on, minus the field emitted
  by the resonator, with :math:`g = 1 - e^{-s\tau}` during the probe and
  :math:`(1 - e^{-sT}) e^{-s(\tau - T)}` after it, :math:`s = \kappa/2 + i\Delta`, and
  :math:`R = (Q_l/|Q_c|) e^{i\phi} (\kappa/2)/s` the steady resonant term of the
  :ref:`resonator_scattering` model. This is the same model that the windowed s21 fit averages
  over the acquisition, hence the fitted :math:`\kappa`, :math:`Q_l/|Q_c|` and :math:`\phi` validate
  the spectroscopy in the time domain, independently of its environment. The edges are rounded
  by a fitted first-order response (rise time), and they determine the probe arrival, which is
  otherwise degenerate with the amplitudes.
- :math:`\kappa`, :math:`\Delta`, the arrival and the rise time are fitted by variable projection,
  the complex amplitudes being solved linearly. The uncertainties are scaled by the noise of the
  pre-arrival baseline, and the reduced :math:`\chi^2` is reported.
- The ring-down alone, from ``skip`` ns after the probe end, is also fitted as a cross-check, with
  :math:`z(t) = c + A e^{-s (t - t_\text{end})}`. It is sensitive to the edge response, if slower
  than ``skip``, which the fit of the whole trace models instead.
- With ``mixture``, a second component of the ring-down, rotating at :math:`\Delta \pm 2\chi`,
  accounts for the population of the other qubit state, e.g. from state preparation errors or
  qubit decay during the ring-down. Its two extra amplitudes are poorly constrained when
  :math:`2\chi \lesssim \kappa`. In this case, only the ring-down is fitted.

The linewidth of each qubit is the weighted mean over the prepared states. Since a
:math:`|1\rangle` trace is more affected by state mixing, the :math:`|0\rangle` one is usually
more reliable.

.. note::

    Use a probe amplitude in the linear regime of the resonator: at high power, the ring-up becomes
    non-monotonic, and the ring-down is no longer a single exponential.

Requirements
^^^^^^^^^^^^

- :ref:`Time Of Flight`
- :ref:`resonator_spectroscopy`, for the dressed frequencies
