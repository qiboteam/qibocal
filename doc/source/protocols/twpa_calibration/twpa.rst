.. _twpa:

Calibration of TWPA
===================

In this section we show how to run an experiment aimed at calibrating the parameters
of an amplifier, which in most cases is going to be a TWPA.

In this experiment the pulse sequence consists in just a single readout pulse for each qubit.
We sweep the readout frequency and we acquire the signal. Firstly we acquire the signal
when the ampifier is off, then we repeat the same measurement by changing the frequency and
the power of the pump.

We then evaluate the gain for each frequency and power of the pump as :cite:p:`shin2024inoperandomicrowavescatteringparametercalibrated`

.. math::

    G(f, p) = 10 \log_{10} \Bigg( \frac{S_{on}(f, p)}{S_{off}} \Bigg)

where :math:`S_{on}(f,p)` is the signal acquired with the amplifier on and :math:`S_{off}`
the signal acquired with the amplifier off. The signal is defined as  :math:`S` as the average
magnitude of the signal for each readout frequency value.

The best point is then selected as the one with the maximum gain. Given that different qubits
often share the same amplifier, it could non trivial to select the best point.


Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.twpa.twpa.TwpaCalibrationParameters
  :noindex:


Example
^^^^^^^

A possible runcard to launch a TWPA calibration experiment could be the following:

.. code-block:: yaml

    - id: twpa_calibration
      operation: twpa_calibration
      parameters:
        freq_step: 10000000
        freq_width: 50000000
        nshots: 300
        twpa_freq_step: 50000000
        twpa_freq_width: 300000000
        twpa_pow_step: 0.5
        twpa_pow_width: 5

The expected output is the following:

.. image:: twpa.png


TWPA Sweeper Protocol
---------------------

For instruments supporting hardware sweepers, the ``twpa_frequency_offset`` protocol
(aliased as ``twpa_sweep``) sweeps the TWPA pump frequency and amplitude (offset)
concurrently using an on-board 2D hardware sweep. Because hardware sweepers enforce
linear steps, the amplitude/power sweep is replaced by a linear offset sweep.
Offset values must lie in the inclusive interval [-1, 1]. A null offset leaves the
pump off, thus it is never selected as the operating point.

The probe is a rectangular pulse of ``probe_duration``, with the amplitude of the
calibrated readout of each target, unless ``probe_amplitude`` is given. A much stronger
probe may saturate the readout chain, especially with several targets multiplexed.

Before sweeping the pump parameters, a reference scan measures the readout signal
with the TWPA pump off (its power lowered to ``PUMP_OFF_POWER``, or to the
``off_power`` parameter). The reference uses the same probe
frequencies, pulse duration, amplitude, and acquisition settings as the subsequent
pump sweep: one reference measurement per target at its calibrated readout frequency
by default, or one per target for each frequency listed in ``probes``.
Since its signal is unamplified, and any fluctuation would shift the whole gain map,
the reference is acquired with ``reference_nshots`` shots (2000 by default), usually
more than the ``nshots`` of the sweep, at a small cost, being a single point per probe.
Its single shots are acquired, and normalized by their power, i.e. by their root mean
square :math:`|IQ_{\mathrm{off}, p}| = \langle |IQ|^2 \rangle^{1/2}`, rather than by the
magnitude of their average. The gain of each probe :math:`p` is computed with respect to
its own reference

.. math::

    G_p(f, o) = 20 \log_{10} \frac{|IQ_{\mathrm{on}, p}(f, o)|}{|IQ_{\mathrm{off}, p}|},

where :math:`f` and :math:`o` are the pump frequency and offset. This reference
normalizes the amplified signal to the unamplified readout signal.

The two references coincide if the pump-off readout is phase coherent across the shots,
as expected for a phase-insensitive amplifier. Otherwise, the average of the shots
underestimates the signal, and it fluctuates widely from one scan to the next, shifting
the whole gain map: the pump may then increase the coherence of the readout rather than
its power, and the map measures the former. The coherent fraction of the reference,
i.e. the magnitude of the average of the shots over their root mean square, is checked,
and a value below ``MIN_REFERENCE_COHERENCE`` is reported, since the gain then is not
the amplification. The map still locates the pump point improving the readout, but the
improvement is to be quantified by the signal-to-noise ratio of the single shots.

The probes' gains are then aggregated in a single map, as selected by the
``objective`` fit parameter:

- ``minimum`` (default): the minimum gain across the probes,
  :math:`\min_p G_p(f, o)`, i.e. the gain of the worst probe, which is the one limiting
  a multiplexed readout;
- ``average``: the ratio of the probe-averaged magnitudes,

  .. math::

      G(f, o) = 20 \log_{10} \left(
          \frac{\langle |IQ_{\mathrm{on}}(f, o)| \rangle_{\mathrm{probes}}}
               {\langle |IQ_{\mathrm{off}}| \rangle_{\mathrm{probes}}}
      \right),

  which is not the average of the probes' gains, and it is dominated by the probes
  with the largest signal.

With a single probe, the two coincide. The operating point maximizes the selected
map, over a neighbourhood of each point (cf. the ``neighbourhood`` fit parameter).
The report shows the selected map, and with several probes also the other aggregated
one, and the maps of each probe.

The probes aggregated are all the ones amplified by the same TWPA pump, i.e. those of
all the targets sharing it. This is the case also when ``probes`` is omitted: the
readout frequencies of the targets on a pump are aggregated together, and a single
operating point is selected for the pump, and applied to all of them. The gain maps
and the results are reported for the first of those targets only.

By default, when the ``probes`` parameter is omitted, the protocol performs only a
**single acquisition run** (a single execution for the reference scan, and a further
individual one for the 2D pump sweep). In this run, each target qubit is updated and
interrogated exclusively at its own calibrated readout resonator frequency, rather than
scanning across the readout frequencies of the other targets. This provides a fast,
multiplexed characterization at the operational frequencies of all selected targets.

When a discrete list of probe frequencies is provided in ``probes``, the protocol
instead evaluates each probe frequency in a loop, applying each frequency across all
target probe lines.
Gain computation raises an error if a target's TWPA-off reference magnitudes are
non-finite or close to zero, since they cannot provide a reliable normalization.

.. note::

    When defined, the probe frequencies are specified as a discrete list (``probes``) rather
    than a swept range, and evaluated via a software loop. The reason not to sweep the probe
    frequency continuously is that the TWPA gain oscillates rapidly with the probe frequency.
    Instead of obtaining the best gain on average across an arbitrary continuous range, the
    calibration is targeted specifically at the frequencies of the expected readout resonators.
    Because not all control electronics support sweeping an arbitrary non-equispaced list of values
    on-board, this is implemented as a loop over the probe frequencies, while the primary speed-up
    is achieved via the 2D hardware sweep over the pump signal parameters (amplitude and frequency).


Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.twpa.frequency_offset.TwpaFrequencyOffsetParameters
  :noindex:

Fit parameters, provided under ``fit_parameters`` in the runcard:

.. autoclass:: qibocal.protocols.twpa.frequency_offset.TwpaFrequencyOffsetFitParameters
  :noindex:


Example
^^^^^^^

.. code-block:: yaml

    - id: twpa_frequency_offset
      operation: twpa_frequency_offset
      parameters:
        probes: [7000000000, 7200000000]
        frequency: ["center", 300000000, 50000000]
        amplitude: [0.1, 0.5, 0.05]
        nshots: 300
        reference_nshots: 2000
      fit_parameters:
        objective: minimum
        neighbourhood: 1


TWPA SNR Protocol
-----------------

The ``twpa_snr`` protocol performs the same pump scan as ``twpa_frequency_offset``, but
it acquires the single shots of each pump point, and reduces them to their average
:math:`\langle IQ \rangle` and power :math:`\langle |IQ|^2 \rangle`. It then evaluates the
signal-to-noise ratio of the single shots of each probe,

.. math::

    \mathrm{SNR}_p(f, o) = 20 \log_{10}
        \frac{|\langle IQ_p \rangle|}{\sqrt{\langle |IQ_p|^2 \rangle - |\langle IQ_p \rangle|^2}},

i.e. the magnitude of their average over their spread, which is what the readout depends
on. Unlike the gain, it needs no reference, it accounts for the noise added by the
amplifier, and for any loss of phase coherence of the readout across the shots. The fit
selects the point maximizing the minimum SNR across the probes, within a plateau, as
``twpa_frequency_offset``. The ``objective`` fit parameter ``power`` optimizes instead the
power gain, i.e. the ratio of the powers of the shots with and without pump.

The report shows the selected map, the other one, and the SNR maps of each probe. The
table includes the SNR improvement, i.e. the SNR with the pump on over the one of the
pump-off reference, at the selected point.

Since the pump may change the phase coherence of the readout rather than its power, the
statistics of the single shots of each point are mapped as well, for the worst probe:

- the **coherent fraction**, i.e. the magnitude of the averaged shots over their root
  mean square;
- the **phase spread**, i.e. the circular standard deviation
  :math:`\sqrt{-2 \ln R}` of the phases of the shots, with :math:`R` the magnitude of
  the average of :math:`IQ / |IQ|`, independent of the magnitudes;
- the 10%, 50% and 90% **quantiles of the magnitude** of the shots, relative to the
  pump-off transmitting level, i.e. the 90% quantile of the pump-off shots, which may be
  partly blocked;
- the **phase coherence** :math:`R` itself, which only drops for a random phase;
- the **mean phase** of the averaged shots of the first probe, showing how the locked
  state rotates across the landscape;
- the **radial contrast**, i.e. the ratio of the 10% and 90% magnitude quantiles: low
  for partly blocked shots, as with the pump off, and close to 0 dB for shots all
  transmitting, even with a random phase.

A phase coherent point keeping the pump-off level has a coherent fraction close to 1, a
small phase spread, and quantiles close to 0 dB. The table reports them at the selected
point.

The single shots require the memory of ``nshots`` values for each point and probe: the
pump offsets are acquired in batches of at most ``max_values`` shots per target, and
reduced as soon as they are acquired. The averaged scan of ``twpa_frequency_offset``
remains the cheapest way to locate the pump region.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.twpa.snr.TwpaSnrParameters
  :noindex:

Fit parameters, provided under ``fit_parameters`` in the runcard:

.. autoclass:: qibocal.protocols.twpa.snr.TwpaSnrFitParameters
  :noindex:

Example
^^^^^^^

.. code-block:: yaml

    - id: twpa_snr
      operation: twpa_snr
      parameters:
        frequency: ["center", 30000000, 1000000]
        amplitude: [0.6, 0.98, 0.02]
        nshots: 200
      fit_parameters:
        objective: snr


TWPA Noise Diagnostic
---------------------

The gain measured by ``twpa_frequency_offset`` is the amplification only if:

- the readout is phase coherent across the shots, with and without pump;
- the pump does not compress the amplifiers following the TWPA, which would suppress
  the amplification of both signal and noise;
- the probe does not saturate the chain.

The ``twpa_noise`` protocol checks them from single shots. For each amplitude in
``probe_amplitude``, it acquires the shots with the pump off, and with the pump at each
of the ``pump_power`` values, at the configured pump frequency or at ``pump_frequency``.
The default amplitudes are the calibrated readout and ``0``, i.e. the probe off,
measuring the noise alone. The whole sequence is repeated ``repetitions`` times.

For each state, the report shows the single shots of the first target, and a table of the
average across the targets of:

- the **power gain**, i.e. the power of the probe net of the noise, with respect to the
  pump off: it is the amplification;
- the **coherent gain**, i.e. the ratio of the averaged shots, with respect to the pump
  off: it is the gain measured by the scans with an averaged reference;
- the **coherent fraction**, i.e. the magnitude of the averaged shots over their root
  mean square: ``1`` for a stable signal, ``0`` for a signal of random phase;
- the **SNR** of the single shots;
- the **noise rise** with the probe off, with respect to the pump off: an amplifier
  with gain :math:`G` raises it by a significant fraction of :math:`G`;
- the shape of the shots: the **phase coherence** :math:`R`, the **blocked fraction**,
  below 30% of the pump-off transmitting level of the same probe amplitude, and the
  **radial contrast** of the magnitude quantiles, as in ``twpa_snr``.

Typical diagnoses:

- coherent gain without power gain: the pump restores the coherence of the readout,
  rather than amplifying it, and the scans' gain is not the amplification;
- power gain without noise rise, or a probe loss with noise rise: the chain following
  the TWPA is compressed by the pump, or the TWPA is dissipative at that power. Moving the
  pump outside the TWPA band, at the same power (e.g. overriding the frequency of the
  pump and of its LO), tells the two apart;
- power gain decreasing with the probe amplitude: the probe saturates the chain.

With ``raw_target``, the raw traces of the input of the controller of that target are
also acquired, with the probe and the pump off and on: their spectra show every tone
reaching the input, and their peak how close it gets to its full scale. Demodulated in
slices at the probe frequency, located as the peak of their spectrum, they also resolve
each shot in time: blocked and switching shots, transients, and a phase drifting within
a shot, which would reveal a frequency offset of the transmitted probe.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.twpa.noise.TwpaNoiseParameters
  :noindex:

Example
^^^^^^^

.. code-block:: yaml

    - id: twpa_noise
      operation: twpa_noise
      parameters:
        pump_power: [-26, -23, -21, -19]
        probe_amplitude: [null, 0.02, 0]
        nshots: 5000
        raw_target: 0


TWPA Spectrum
-------------

The ``twpa_spectrum`` protocol characterizes the TWPA over a dense probe frequency
sweep, performed on the controller, around the readout frequency of each target. It
acquires the single shots of four states, the probe on and off, each with the pump off
and on, and reduces them to their average and power for each frequency. The pump is
played as a continuous tone, at the configured point, or at ``pump_power`` and
``pump_frequency``.

The report shows, over the probe frequency:

- the **noise rise**, i.e. the ratio of the noise power with and without pump, with the
  probe off: also known as noise visibility ratio, it maps the band amplified by the
  pump, without requiring a phase coherent readout, nor a reference;
- the **power gain** of the probe, net of the noise;
- the **coherent gain**, i.e. the ratio of the averaged shots, as measured by a vector
  network analyzer;
- the **SNR improvement** of the single shots;
- the **coherent fraction** of the probe, with and without pump.

The table reports them at the readout frequency. Where the TWPA amplifies, the noise
rise, the power gain and the coherent gain agree; a coherent gain without the others
reveals a pump changing the coherence of the readout, rather than amplifying it.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.twpa.spectrum.TwpaSpectrumParameters
  :noindex:

Example
^^^^^^^

.. code-block:: yaml

    - id: twpa_spectrum
      operation: twpa_spectrum
      parameters:
        frequency: ["center", 200000000, 1000000]
        nshots: 1000
