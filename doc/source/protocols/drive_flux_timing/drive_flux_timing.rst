Drive-flux timing
=================

The drive and flux lines of a qubit generally have different electrical
lengths, so pulses scheduled at the same time do not reach the qubit at the same time.
This experiment measures the arrival-time delay of the flux line with respect to the
drive line. The routine implementation follows the timing calibration described in
Sec. VI.B of the supplementary material of :cite:p:`Blueprint_18`.

A :math:`\pi` pulse is played on the drive line while a flux pulse of the same duration
is played on the flux line, shifted by :math:`\tau` with respect to the drive pulse.
:math:`\tau` is swept from ``-shift_max`` to ``shift_max``:

.. code-block:: text

    drive:   [ Delay(shift_max) ][ RX ]
    flux:    [ Delay(shift_max + tau) ][ flux (RX duration) ]
    readout:                                                  [ MZ ]

The flux delay is swept in real time, and the readout is played at the same time for
every :math:`\tau`, after the latest flux pulse. The resolution of :math:`\tau` is the
delay resolution of the instrument.

When the two pulses overlap at the qubit, the flux pulse detunes the qubit, the
:math:`\pi` pulse misses and the excited state probability dips. The dip is fitted with
a smoothed box

.. math::

    p(\tau) = p_0 - \frac{d}{2}\left[\mathrm{erf}\left(\frac{\tau - \tau_c + w/2}{\sigma}\right)
    - \mathrm{erf}\left(\frac{\tau - \tau_c - w/2}{\sigma}\right)\right]

and the flux delay is reported as :math:`-\tau_c`. A positive flux delay means that the
flux pulse reaches the qubit later than the drive pulse when both are scheduled at the
same time. The platform is not updated.

It is recommended to run this experiment before :ref:`cryoscope`.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.flux_dependence.drive_flux_timing.DriveFluxTimingParameters
  :noindex:

Example
^^^^^^^

.. code-block:: yaml

    - id: drive_flux_timing
      operation: drive_flux_timing
      parameters:
        shift_max: 50
        shift_step: 1
        flux_pulse_amplitude: 0.1
        nshots: 1000
        relaxation_time: 300_000

The expected output is the following:

.. image:: drive_flux_timing.png

Requirements
^^^^^^^^^^^^

- :ref:`single-shot`
