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

.. autoclass:: qibocal.protocols.signal_experiments.resonator_ringdown.ResonatorRingdownParameters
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
their periods.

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
- :math:`\kappa` and :math:`\Delta` are fitted by variable projection, the complex amplitudes being
  solved linearly. The uncertainties are scaled by the noise of the pre-arrival baseline.
- With ``mixture``, a second component, rotating at :math:`\Delta \pm 2\chi`, accounts for the
  population of the other qubit state, e.g. from state preparation errors or qubit decay during the
  ring-down. Its two extra amplitudes are poorly constrained when :math:`2\chi \lesssim \kappa`.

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
