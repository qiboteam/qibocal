.. _avoided_crossing:

Avoided crossing
================

The avoided crossing experiment measures the interaction between a pair of qubits by
bringing their transition frequencies into resonance with a flux pulse.
A long spectroscopy pulse drives the lower-frequency qubit while a flux pulse of the same
duration is applied to the higher-frequency qubit, then both qubits are read out.
The drive frequency and the flux pulse amplitude :math:`x` are swept, producing a
two-dimensional spectroscopy map for each readout. Here :math:`x` is applied on top of the
existing DC flux offset, which is left unchanged.

Near a crossing both bare qubit frequencies are approximately linear in :math:`x`:
:math:`f_0 + m(x-x_c)` for the flux-tuned qubit and :math:`f_0 + k(x-x_c)` for the driven
qubit. Since the two qubits are coupled with strength :math:`g`, the measured eigenfrequencies are

.. math::

	f_{\pm}(x) = f_0 + \frac{(m+k)(x-x_c)}{2}
	    \pm \sqrt{\left[\frac{(m-k)(x-x_c)}{2}\right]^2 + g^2},

where :math:`x_c` is the crossing bias and :math:`f_0` the crossing frequency.
At :math:`x_c` the two branches are separated by :math:`2g`; all frequencies are expressed in Hz.

Without flux crosstalk the driven qubit frequency does not depend on :math:`x`, i.e. :math:`k = 0`
and its asymptote is horizontal. Flux crosstalk (see :ref:`qubit_crosstalk`) tilts this asymptote,
and its slope

.. math::

	k = \frac{\partial f_{\text{low}}}{\partial x}

measures the crosstalk of the higher-frequency qubit's flux line on the lower-frequency
qubit, in Hz per unit of flux pulse amplitude.

The I/Q data of each readout are projected onto their first principal component, and the two
projections are sign-aligned and averaged. At most two peaks per bias are extracted from the
mean map. The crosstalk :math:`k` is estimated with a robust linear fit of the brightest
branch away from the crossings, while the crossings are identified from the minima of the
branch separation or, if only one branch is visible, from jumps of the brightest branch.
Candidates are validated again with the final estimate of :math:`k`, and discarded if the
detuning slope :math:`m-k` becomes too small or inconsistent with the observed jump.
If exactly one crossing is detected, its parameters :math:`x_c`, :math:`f_0`, :math:`m`,
:math:`k` and :math:`g` are refined by fitting the model above with RANSAC on all extracted
peaks. If several crossings are detected the fit is skipped: all crossings are placed on the
same driven qubit line and share the median coupling.

Parameters
^^^^^^^^^^

.. autoclass:: qibocal.protocols.two_qubit_interaction.avoidedcrossing.AvoidedCrossingParameters
	:noindex:

Example
^^^^^^^

It follows a runcard example of this experiment.

.. code-block:: yaml

    - id: avoided crossing
      operation: avoided_crossing
      targets: [[0, 1]]
      parameters:
        bias: [-0.1, 0.1, 0.001]
        frequency: [center, 100000000, 500000]
        pulse_duration: 4000
        pulse_amplitude: 0.01
        nshots: 1024
        relaxation_time: 50000

``bias`` and ``frequency`` accept ``[start, stop, step]`` ranges; ``[center, width, step]``
centers the frequency sweep on the drive frequency of the lower-frequency qubit, and the
bias sweep on zero, i.e. on the existing DC flux offset.
At least seven bias points and five frequency points are required to detect a crossing.

The expected output is the following:

.. image:: avoided_crossing.png
    :alt: Avoided crossing spectroscopy report.

The top panel shows the mean of the two readouts with the extracted peaks, the estimated
crossings with their two asymptotes (the driven qubit one tilted by the crosstalk) and, when
the RANSAC fit succeeds, its inliers and fitted branches. The bottom panels show the two
individual readouts. A table reports, for each crossing, the bias, the frequency, the
coupling :math:`g`, the flux-tuned qubit slope :math:`m` and the crosstalk :math:`k`.

When the update is enabled, the coupling is stored in
``platform.calibration.two_qubits[pair].coupling`` as ``[g, 0.0]``.
The crosstalk is saved in the results but it is not written to the flux crosstalk matrix,
since :math:`k` is a frequency slope while the matrix elements are flux ratios.

Often a fainter line crossing the avoided crossing is visible as well: it is the two-photon
transition :math:`\ket{00} \rightarrow \ket{11}`, which lies approximately midway between the
two branches, at :math:`f_0 + (m+k)(x-x_c)/2`. It fades when lowering ``pulse_amplitude``; if
it is extracted instead of a real branch, reduce ``pulse_amplitude`` or narrow the frequency window.

Requirements
^^^^^^^^^^^^

- :ref:`qubit_spectroscopy`
- :ref:`qubit_flux`
