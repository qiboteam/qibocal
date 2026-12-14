Chevron
=======

In order to implement a two-qubit gate in superconducting quantum computing, it is necessary to bring the two qubits near resonance using specific pulse sequences.
The Chevron protocol implemented in Qibocal can be used to calibrate both CZ and iSWAP gates.

The pulse sequence used to calibrate the iSWAP gate consists of a :math:`\pi` pulse followed by a flux pulse of varying amplitude and duration, applied to the qubit with the highest frequency in the pair.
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
A final :math:`\pi` pulse is applied before readout to the qubit occupying level 2 in the non-computational state.

The interaction is inferred from the calibration data.
Since only the higher-frequency qubit is fluxed, its frequency follows :math:`f_H(A)` as a function of the flux pulse amplitude :math:`A`, given by the calibrated flux coefficients, and the two resonance conditions are

.. math::

	\ket{11} \leftrightarrow \ket{02}: \quad f_H(A) = f_L - \alpha_H, \qquad
	\ket{11} \leftrightarrow \ket{20}: \quad f_H(A) = f_L + \alpha_L,

with :math:`\alpha` the anharmonicities.
Both are solved analytically, giving up to four interaction points, and the interaction probed by the amplitude sweep determines which qubit receives the final :math:`\pi` pulse.
If the sweep contains the interaction points of a single state, that state is selected; if it contains none, the state whose interaction point is closest to the sweep extremes is selected.
If the sweep contains interaction points of both states, or none and the closest ones are equidistant from it, the choice is ambiguous: a warning asks to change the sweep, and the pair is not acquired, showing only the energy levels analysis.
The readout of the qubit receiving the final :math:`\pi` pulse is inverted, so that both measured probabilities follow the :math:`\ket{11}` population.

This requires the ``frequency_01`` and ``frequency_12`` calibrations of both qubits, together with the ``flux_coefficients`` of the higher-frequency qubit.

Energy levels analysis
^^^^^^^^^^^^^^^^^^^^^^

Before the chevron, the report shows the energies of the states involved in the interaction as a function of the flux pulse amplitude :math:`A`, computed from the calibration data.
For the CZ gate these are :math:`\ket{11}`, :math:`\ket{02}` and :math:`\ket{20}`, with up to four interaction points given by the two resonance conditions above.
For the iSWAP gate they are :math:`\ket{01}` and :math:`\ket{10}`, with energies :math:`f_H(A)` and :math:`f_L`: the resonance condition :math:`f_H(A) = f_L` always has two solutions, symmetric around the sweet spot, since the higher-frequency qubit starts above the lower-frequency one and is fluxed down.
For the iSWAP gate only the ``frequency_01`` of both qubits and the ``flux_coefficients`` of the higher-frequency qubit are needed.

The plot is centred on the sweet spot of the higher-frequency qubit and covers all the interaction points, independently of the sweep, while the swept amplitudes are shaded.
Moving the higher-frequency qubit away from its sweet spot, :math:`\ket{11}` meets the closest interaction point first, while operating at a farther one requires crossing it, losing population on the way.
The interaction point with the smallest :math:`|A|` is therefore suggested as the optimal operating point, for both gates.
If the chevron is fitted, the fitted gate amplitude is marked as well.

Setting ``energy_levels_analysis_only: true`` performs only this analysis, without any acquisition, for example to choose the amplitude sweep of a following chevron.

Parameters
^^^^^^^^^^

.. autoclass::
    qibocal.protocols.two_qubit_interaction.chevron.chevron.ChevronParameters
    :noindex:

Example
^^^^^^^

Below is an example runcard for this experiment.

.. code-block:: yaml

    - id: chevron
      operation: chevron
      parameters:
        amplitude: [0.245, 0.285, 0.0005]
        duration: [8, 100, 2]
        relaxation_time: 50000

The same experiment can be written using the range syntax as

.. code-block:: yaml

    - id: chevron
      operation: chevron
      parameters:
        amplitude: [0.45, 0.48, 0.0005]
        duration: [5, 100, 4]
        relaxation_time: 50000

The energy levels analysis alone, without acquisition, is obtained with

.. code-block:: yaml

    - id: chevron energy levels
      operation: chevron
      parameters:
        amplitude: [0.45, 0.48, 0.0005]
        duration: [5, 100, 4]
        energy_levels_analysis_only: true

The expected output is the following:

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
