Chevron
=======

In order to implement a two-qubit gate in superconducting quantum computing, it is necessary to bring the two qubits near resonance using specific pulse sequences.
The Chevron protocol implemented in Qibocal can be used to calibrate both CZ and iSWAP gates.
See :ref:`two-qubit-gate-conventions` for how they are stored in the platform.

The pulse sequence used to calibrate the iSWAP gate consists of a :math:`\pi` pulse and then a flux pulse of varying amplitude and duration, both on the qubit with the highest frequency in the pair.
The initial :math:`\pi` pulse brings the qubit into the state :math:`\ket{1}` while the flux pulse detunes its frequency near resonance with the second qubit. The implementation of the iSWAP gate leverages the avoided crossing between the states :math:`\ket{10}` and :math:`\ket{01}`.

The expected population oscillation pattern follows:

.. math::

	p_e(t, \Delta) = \frac{\Delta^2}{\Delta^2 + 4g^2} + \frac{4g^2}{\Delta^2 + 4g^2}\cos^2\left(\frac{\sqrt{\Delta^2 + 4g^2}}{2}t + \phi \right)


where :math:`\Delta=\omega_1 - \omega_2`, :math:`g` is the coupling constant for the two qubits and :math:`\phi` takes into account flux distortions.

The gate parameters are extracted from the first population oscillation. The chevrons of
the two qubits are averaged, weighted by their signal-to-noise ratio (SNR). Among the
amplitudes where the population returns, the resonance amplitude is the centre of the
band with the deepest first exchange. A cosine fit versus duration at the resonance
amplitude yields the times of the first full exchange and of the first return. The gate
duration is the first return for CZ and the first exchange for iSWAP.

.. note::

    A binary :math:`\ket{0}`/:math:`\ket{1}` classifier may assign :math:`\ket{2}`
    to :math:`\ket{1}`, in which case the chevron of the qubit excited to
    :math:`\ket{2}` shows no population exchange. Its SNR then falls below threshold and
    it receives zero weight.

The pulse sequence used to calibrate the CZ gate is the same as the one for the iSWAP gate, with the addition of an
initial :math:`\pi` pulse applied to the qubit with the lower frequency so that both qubits are initially prepared
in the :math:`\ket{1}`.
With this sequence the CZ gate is implemented leveraging the avoided crossing between the state :math:`\ket{11}`
and one of the non-computational states :math:`\ket{02}` or :math:`\ket{20}`, where states are labelled as
:math:`\ket{n_L n_H}`, with :math:`L` and :math:`H` the qubits with lower and higher frequency, respectively.
There is no final :math:`\pi` pulse: whichever the interacting state, one qubit rotates in the
:math:`\ket{0}`/:math:`\ket{1}` subspace and shows the chevron, while the other one rotates in the
:math:`\ket{1}`/:math:`\ket{2}` subspace and, as explained in the note above, receives a low weight in the fit.

For some pairs the CZ gate is implemented by fluxing the qubit with the lower frequency instead, see the energy levels analysis below.
This is selected with ``flux_qubit: low``, while ``high`` selects the one with the higher frequency.
By default the chevron fluxes the same qubit as the gate in the platform, or the one with the higher frequency if there is no gate yet.
The update stores the gate with the flux pulse on the selected qubit, and creates it if it is missing.
The same applies to the iSWAP gate, although fluxing the qubit with the lower frequency is normally only needed for the CZ gate.

Energy levels analysis
^^^^^^^^^^^^^^^^^^^^^^

Before the chevron, the report shows the energies of the states involved in the interaction as a function of the flux pulse amplitude :math:`A`, analytically computed from the calibration data.
This analysis only helps choosing the amplitude sweep and interpreting the chevron: neither the pulse sequence nor the fit depend on it.

For the CZ gate it shows which state :math:`\ket{11}` interacts with.
If the higher-frequency qubit is fluxed, its frequency follows :math:`f_H(A)` as a function of the flux pulse amplitude :math:`A`, such that the two resonance conditions are

.. math::

	\ket{11} \leftrightarrow \ket{02}: \quad f_H(A) = f_L - \alpha_H, \qquad
	\ket{11} \leftrightarrow \ket{20}: \quad f_H(A) = f_L + \alpha_L,

with :math:`\alpha` the anharmonicities.
This system of equations gives up to four solutions, which are all the possible interaction points.
Moving the higher-frequency qubit away from its sweet spot, :math:`\ket{11}` meets the closest interaction point first, while operating at a farther one requires crossing it, losing population on the way.
If :math:`f_H + \alpha_H < f_L`, the lower-frequency qubit should be fluxed instead.
Lowering its frequency reaches :math:`\ket{11} \leftrightarrow \ket{02}` at :math:`f_L(A) = f_H + \alpha_H`, while lowering that of the higher-frequency qubit only reaches :math:`\ket{11} \leftrightarrow \ket{20}`, after crossing the :math:`\ket{01} \leftrightarrow \ket{10}` resonance.
For the CZ gate the analysis requires the ``frequency_01`` and ``frequency_12`` calibrations of both qubits, together with the ``flux_coefficients`` of the fluxed qubit.

For the iSWAP gate the analysis is simpler, since only the :math:`\ket{01} \leftrightarrow \ket{10}` interaction is involved.
The resonance condition :math:`f_H(A) = f_L` has two solutions, symmetric around the sweet spot, if the higher-frequency qubit is fluxed, since it starts above the lower-frequency one and is fluxed down.
For the iSWAP gate only the ``frequency_01`` of both qubits and the ``flux_coefficients`` of the fluxed qubit are needed.

If no interaction point is found, e.g. because of stale calibration values, the energy levels are plotted anyway and the plot title reports it.
If these calibrations are missing, a warning is logged and the report omits the analysis for that pair, whose chevron is still acquired.
With ``energy_levels_analysis_only: true``, which only performs this analysis, an error is raised instead.

Parameters
^^^^^^^^^^

.. autoclass::
    qibocal.protocols.two_qubit_interaction.chevron.chevron.ChevronParameters
    :noindex:

Example
^^^^^^^

Below is an example runcard for this experiment.

.. code-block:: yaml

    - id: chevron energy levels
      operation: chevron
      targets: [[2,3]]
      parameters:
        native: iSWAP
        energy_levels_analysis_only: true

The expected output is the following:

.. image:: 2q_interaction_analysis_iswap.png

The plot is centred on the sweet spot of the fluxed qubit and covers all the interaction points, independently of the sweep, while the swept amplitudes are shaded.
If present, the fitted gate amplitude is marked as well, to compare it with the interaction points.
Setting ``energy_levels_analysis_only: true`` performs only this analysis, without any acquisition, for example to choose the amplitude sweep of a following chevron.

We can repeat the same run with CZ gate and also executing the pulse sequence by keeping `energy_levels_analysis_only=False` (default value):

.. code-block:: yaml

    - id: chevron
      operation: chevron
      targets: [[2,4]]
      parameters:
        native: CZ
        amplitude: [0.245, 0.285, 0.0005]
        duration: [8, 100, 2]
        relaxation_time: 50000

In this case the report will generate first the energy levels analysis:

.. image:: 2q_interaction_analysis_cz.png

and then plot the measured data with the eventual fit:

.. image:: chevron.png

The plot represents the probability of measuring each qubit in the excited state as a function of the flux pulse parameters.
The dashed lines mark the fitted resonance amplitude and gate duration.
The characteristic shape of the plot, known as a Chevron pattern, appears as a consequence of the interaction of the two qubits through their coupling, leading to population exchange.

Before running the Chevron routine it may be useful to run a Cryoscope experiment in order to correct possible distortions in the flux pulse.


Chevron with signal
^^^^^^^^^^^^^^^^^^^

If the readout fidelity is not high enough, it is possible to run the experiment by measuring the acquired signal.
The data are later normalized between 0 and 1. Here is a possible runcard.


.. code-block:: yaml

    - id: chevron_signal
      operation: chevron_signal
      parameters:
        amplitude: [0.45, 0.48, 0.0005]
        duration: [5, 100, 4]
        relaxation_time: 50000
