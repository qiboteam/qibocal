Drive-flux timing
=================

The drive and flux lines of a qubit generally have different electrical lengths, so
pulses scheduled at the same time do not reach the qubit at the same time. This
experiment measures the arrival-time delay of the flux line with respect to the drive
line. The routine implementation follows the timing calibration described in Sec. VI.B
of the supplementary material of :cite:p:`Blueprint_18`.

A :math:`\pi` pulse (RX) is played on the drive line while a flux pulse of the same
duration is played on the flux line, shifted by :math:`\tau` with respect to the RX
pulse. :math:`\tau` is swept from ``-shift_max`` to ``shift_max``:

.. code-block:: text

    drive:   [ Delay(shift_max) ][ RX ]
    flux:    [ Delay(shift_max + tau) ][ flux (RX duration) ]
    readout: [ Delay(2 shift_max + RX duration) ][ MZ ]

The readout always starts after the flux pulse with the largest :math:`\tau`, so the
time between the RX pulse and the readout is the same for every :math:`\tau`. This way
the qubit decays by the same amount before every measurement, and the decay does not
distort the shape of the dip.

When the two pulses overlap at the qubit, the flux pulse detunes the qubit, the RX
pulse misses and the excited state probability dips. The dip is fitted with a smoothed
box

.. math::

    p(\tau) = p_0 - \frac{d}{2}\left[
    \mathrm{erf}\left(\frac{\tau - \tau_c + w/2}{\sigma}\right)
    - \mathrm{erf}\left(\frac{\tau - \tau_c - w/2}{\sigma}\right)\right]

and the flux delay is reported as :math:`-\tau_c`. A positive flux delay means that
pulses on the flux line reach the qubit later than pulses on the drive line scheduled at
the same time. The latencies of the flux and drive lines are set to zero during the
experiment, so the result does not depend on the latencies already applied. The update
compensates the flux delay with the latencies of the flux and drive lines. Since latencies cannot be negative, a flux line arriving early is postponed
with the flux latency, and one arriving late by postponing the drive line instead.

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
