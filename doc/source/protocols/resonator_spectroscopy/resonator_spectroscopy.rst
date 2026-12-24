.. _resonator_spectroscopy:

Resonator spectroscopy
======================


When calibrating the readout pulse, the first step is to identify the resonator frequency.
At this frequency, we can observe a clear difference in the transmitted signal: for a 3D cavity resonator,
an amplified signal will be observed, whereas for a 2D resonator, higher absorption will be spotted.
In both cases, a Lorentzian peak is expected, which will be positive for 3D cavities and negative for 2D resonators.

.. image:: resonator_spectroscopy_simulation.png

In the experiment, we send a readout pulse with a fixed duration and amplitude.
After waiting for the time of flight, we acquire and average a waveform, resulting in a single point.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.resonator_spectroscopies.resonator_spectroscopy.ResonatorSpectroscopyParameters
  :noindex:

This experiment is highly dependent on the pulse amplitude. The primary goal is to determine the resonator frequency
without any readout optimization, which will be addressed later.
For this purpose, we can fix the pulse duration to the order of magnitude of microseconds.
The discussion regarding amplitude is more complex and involves several considerations:

* higher amplitudes usually correspond to a better signal-to-noise ratio;
* at high amplitudes the signal breaks superconductivity, therefore resonator is not effectively not coupled to the qubit (we talk of bare resonator frequency);
* at intermediate amplitudes the peak could completely disappear and is, in general, not Lorentzian;
* very high amplitudes could damage the components.

The bare resonator frequency can be found by setting a large value for the amplitude, e.g.:

Example
^^^^^^^

.. code-block:: yaml

      - id: resonator_spectroscopy high power

        operation: resonator_spectroscopy
        parameters:
            freq_width: 60_000_000
            freq_step: 200_000
            amplitude: 0.6
            power_level: high
            nshots: 1024
            relaxation_time: 100000

.. image:: resonator_spectroscopy_high.png

Lowering the amplitude we can see a shift in the peak, e.g.:

Example
^^^^^^^

.. code-block:: yaml

      - id: resonator_spectroscopy low power

        operation: resonator_spectroscopy
        parameters:
            freq_width: 60_000_000
            freq_step: 200_000
            amplitude: 0.03
            power_level: low
            nshots: 1024
            relaxation_time: 100000

.. image:: resonator_spectroscopy_low.png

Running the ``qibocal`` routines above produces outputs in the reports like the ones shown above.
The peaks are Lorentzian. For the linewidth and the quality factors of a notch resonator, from both the magnitude
and the phase of the signal, cf. :ref:`resonator_scattering`, which shares the same acquisition and parameters.

Example
^^^^^^^

As expected, at low power the resonator frequency shifts.
This is due to the Hamiltonian of the system :cite:p:`Blais_2004, wallraff2004strong`. Therefore, the dressed resonator
frequency is larger than the bare resonator frequency.

Lowering the amplitude value also reduces the height of the peak and increases the noise.

Another parameter connected to the amplitude, is also the relaxation time (in some
literature also referred to as repetition duration) and the number of shots.
The number of shots represents the number of repetitions of the same experiment (at the same
frequency), while the relaxation time is the waiting time between repetitions. A higher
number of shots will increase the S/N ratio by averaging the noise, but will also slow
down the acquisition.
As per the relaxation time, for this experiment in particular we
can leave it at zero: since we are not exciting the qubit we do not particularly care
about it. However note that, for 3D cavities, we could end up damaging the qubit if we
send too much energy over a small period of time so it could be worth increasing the
relaxation time. However, some electronics do not support zero relaxation times, therefore
a relaxation time greater than zero is a safer choice.

Last but not least, we have to choose which frequencies are probed during the scan:
a very wide scan can be useful if nothing is known about the studied resonator, but in
general, we have at least the design parameters. These are often not exact but can give
an idea of the region to scan (for standard cavities around 7 GHz). Also, a very small
step between two subsequent frequency points is not needed and could really slow down
the experiment (from seconds to tens of minutes) if chosen incorrectly. Usually, a step
of 200 MHz is fine enough.

Requirements
^^^^^^^^^^^^

- :ref:`Time Of Flight`
