.. _resonator_scattering:

Resonator scattering
====================

The :ref:`resonator_spectroscopy` fits a Lorentzian to the magnitude of the signal, which is enough to
identify the resonance. A better description of the resonance profile of a 2D notch resonator is provided by
:cite:p:`Gao2008, Probst2015` where the complex signal is modeled as

.. math::

  S_{21}(f) = ae^{i\alpha}e^{-2\pi i (f - f_r) \tau}\left[ 1 - \frac{(Q_l/|Q_c|)e^{i\phi}}{1 + 2iQ_l(f/f_r -1)} \right]

This description gives insightful information, the first part describes the environment which involves:

* :math:`a`: amplitude resulting from the attenuation and gain in the measurement system;
* :math:`\alpha`: phase of the background at the resonance frequency, where it is determined best, independently of
  the frequency window (referenced to :math:`f = 0`, it would inherit the uncertainty :math:`2\pi f_r \sigma_\tau`);
* :math:`\tau`: cable delay caused by the length of the cable and the finite speed of light.

The second part describes the resonance of an ideal 2D notch resonator:

* :math:`Q_l`: loaded (total) quality factor;
* :math:`Q_c = |Q_c| e^{-i\phi}`: complex coupling (external) quality factor;
* :math:`\phi`: accounts for impedance mismatches or reflections in cables (Fano interferences);
* :math:`f_r`: resonance frequency.

The internal quality factor follows from :math:`1/Q_i = 1/Q_l - \cos\phi / |Q_c|` :cite:p:`Probst2015`. It is negative
if :math:`Q_l \cos\phi \ge |Q_c|`, when the steady-state circle encloses the origin, and its phase winds by :math:`2\pi`
across the resonance: such a fit is unphysical, and it is flagged in the report. The uncertainties of :math:`Q_i` and
:math:`\kappa` are propagated with the full covariance of the fit, since the quality factors are strongly correlated.

The routine should be preferred over the Lorentzian fit because it exploits all the information in a signal, including both magnitude and phase.
Nonetheless, performing a direct fit for all seven parameters simultaneously involves handling a nonlinear multi-parameter fitting problem,
which is non-robust and extremely sensitive to the initial values. Therefore, the problem is divided into several independent fitting tasks to
enhance robustness and accuracy:

* Cable delay correction: the cable delay titls the phase signal by a slope :math:`2\pi\tau` and to get a rough estimate, it is
  sufficient to fit a linear function to the phase signal. Without any cable delay, the resonance looks like a circle in the complex
  plane but the cable delay deforms this circle to a loop-like curve.
* Circle fit: the center and radius of the circle resulting from the previous step are evaluated. The routine expolits the methods
  described in :cite:p:`Chernov2005`. The data are shifted to the found center.
* Phase fit: the phase angle :math:`\theta` of the centered data as a function of frequency is fit with the following profile

.. math::

  \theta = \theta_0 - 2\pi \tau (f-f_r) + 2 \arctan \left[2 Q_r \left( 1 - \frac{f}{f_r} \right) \right]

The linear background slope accounts for an additional residual delay :math:`2\pi\tau(f - f_r)`, introducing an extra degree of freedom to the parameter set.
Parameter estimation is performed through an iterative least squares process to optimize the model parameters.

* Refinement: the algebraic estimate above is the starting point of a least-squares fit of the full complex model,
  with all its parameters free. Its Jacobian provides the uncertainties of the parameters, scaled by the variance of the
  residuals, since the data carry no point-wise errors. The refinement also removes the residual tilt of the phase, left
  by the estimate of :math:`\tau` from the edges of the window, which are still affected by the tails of the resonance.

The environment of the refined model includes a linear slope :math:`a_1` of the background magnitude, i.e.
:math:`a \to a \left[1 + a_1 (f - f_r)\right]`, as often found when the transmission of the line is not flat across the window.
The slope is partly degenerate with the Fano angle :math:`\phi` and with :math:`Q_l`, because the tails of an asymmetric resonance
are themselves antisymmetric in magnitude. Therefore, a Gaussian prior centered on :math:`a_1 = 0`, of width
:data:`~qibocal.protocols.resonator_spectroscopies.resonator_utils.S21_SLOPE_PRIOR` (a 10% change of the magnitude across the window),
favours a small slope: it is negligible when the data constrain the slope, and it keeps the fit stable when they do not.
No higher order is included, to avoid absorbing the resonance itself into the background.

* Acquisition window: the probe is rectangular, and it is acquired for its whole duration :math:`T`. Each point thus averages
  the transmitted field over the acquisition, including the ring-up transient of the resonator, rather than measuring its
  steady state. The transient relaxes at the complex rate :math:`s = \kappa/2 + 2\pi i (f - f_r)`, the same pole of the steady
  resonant term, and the final least-squares fit uses the model averaged over the window, in closed form:

  .. math::

    S_{21}(f) = \text{env}(f) \, \frac{1}{T} \int_{t_0}^{t_0 + T} o(t) \, dt, \qquad
    o(t) = p(t) - R \, g(t)

  where :math:`R` is the resonant term of the steady state, :math:`p(t)` the probe (1 while it is on, for
  :math:`0 \le t \le T`), and :math:`g(t)` the build-up and decay of the resonator, normalized to its steady state:
  :math:`1 - e^{-s t}` during the probe, and :math:`\left(1 - e^{-s T}\right) e^{-s (t - T)}` after it. :math:`t_0` is
  the start of the acquisition after the arrival of the probe front: the acquisition delay minus the calibrated time of
  flight, both recorded with the data (or zero, if the time of flight is not calibrated, which is flagged in the report).
  An error on :math:`t_0` acts mostly as an error on the probe duration, and it biases :math:`\kappa`, by about
  :math:`2 (\kappa_\text{steady}/\kappa - 1)\, \delta t_0/T`: a fraction of a percent for 10 ns, and probes of a few µs. Without this
  correction, a probe shorter than about :math:`20/\kappa` broadens the resonance, and overestimates :math:`\kappa`, e.g. by
  about 40% for :math:`\kappa/2\pi = 450` kHz and a 2 µs probe. The steady-state fit is used as the starting point, from
  several linewidths, since its own linewidth is biased. The time-domain :ref:`resonator_ringdown` provides an independent
  measurement of :math:`\kappa`, and of the time of flight.

.. image:: s12_fit.png

Example
^^^^^^^
.. code-block:: yaml

      - id: resonator scattering

        operation: resonator_scattering
        parameters:
            freq_width: 20_000_000
            freq_step: 100_000
            amplitude: 0.01
            duration: 4000
            power_level: low
            nshots: 1024
            relaxation_time: 100_000

The parameters are the ones of the :ref:`resonator_spectroscopy`.

Report
^^^^^^

The first figure shows the calibrated data, divided by the fitted environment, as the steady state that an infinitely
long probe would measure. The windowed response is linear in :math:`R`: :math:`N = a - R B`, with
:math:`a = \langle p \rangle` the fraction of the window inside the probe, and :math:`B = \langle g \rangle` the
average build-up of the resonator over the window. The estimate :math:`R = (a - N)/B` then lies on the steady-state
circle :math:`1 - R`, if the model holds. Dividing by :math:`B` scales the noise of each point by :math:`1/|B|`, with
respect to the normalized data: e.g. by about 1.2 on resonance, for a 4 µs probe and :math:`1/\kappa = 300` ns, and not
at all far from it, where :math:`B \to 1`. For probes much shorter than :math:`1/\kappa`, :math:`B` is too small to
divide out, and the windowed model is shown instead. The bottom panel shows the residuals of the windowed fit,
normalized to the environment only, whose noise is uniform, with their standard deviation.

The second figure shows the raw data with the windowed model, and the same model in the steady state, hidden until
selected in the legend, to show the effect of the window.

The table reports the probe duration, :math:`t_0`, and :math:`\kappa T`, which tells how far the measurement is from
the steady state, besides the model parameters.

Validity and reproducibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The model assumes a linear response of the resonator, and of the amplification chain. At high power, the resonance
frequency depends on the photon number, and amplifiers compress: the line shape is distorted, and the windowed fit is
biased. Signs of a nonlinear response are structured residuals around the resonance, and a resonance frequency or a
linewidth which change with the probe amplitude or duration. If so, lower the amplitude, until they disappear.

E.g. on ``qw5q_platinum``, with :math:`\kappa/2\pi \approx 450` to 550 kHz, an amplitude of 0.038 showed antisymmetric
residuals, a resonance frequency moving by up to 170 kHz with the probe duration, and a linewidth about 10% too low.
At 0.012 (-10 dB) the residuals were flat, and the linewidth was the same for probes of 1, 2 and 4 µs, and for
:math:`t_0` of 0 and 400 ns, within about 2%. It also agreed with the fit of the whole time trace by the
:ref:`resonator_ringdown`, for :math:`\kappa`, :math:`Q_l/|Q_c|` and :math:`\phi`.

The uncertainties are statistical. Repeated runs scatter by about 1-2% in :math:`\kappa`, consistently with them, plus
a slow drift of the resonator and of the gain of the chain. An effective delay of the probe edges, of a few ns, shifts
:math:`t_0`, with a bias of a few 0.1% on :math:`\kappa` for probes of a few µs.

A consistency check of the environment: the fitted cable delay :math:`\tau`, minus the calibrated time of flight, is
the same on all the lines of a setup, e.g. 339-342 ns on ``qw5q_platinum``. :math:`\alpha` is reproducible as long as
the instrument timing is: a one-sample shift between the probe and its demodulation rotates it by
:math:`2\pi f_\text{IF} \times 1` ns.

Requirements
^^^^^^^^^^^^

- :ref:`Time Of Flight`, for :math:`t_0`
- :ref:`resonator_spectroscopy`, to locate the resonance
