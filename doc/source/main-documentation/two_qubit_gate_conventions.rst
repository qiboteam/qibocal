.. _two-qubit-gate-conventions:

Two-qubit gate conventions
==========================

The protocols calibrating a two-qubit gate read it from the ``native_gates`` of the
platform ``parameters.json``, and update it there, following the conventions below.

Pair
----

``CZ`` and ``iSWAP`` are symmetric, so they are stored only once per pair, with the
qubit ids sorted: ``"0-2"``, not ``"2-0"``. Integer ids come before string ones. All
other natives are stored in their direction.

The pairs in the ``two_qubits`` section of ``calibration.json`` are sorted in the same
way.

Order of the pulses
-------------------

The first element of a ``CZ`` or ``iSWAP`` activated by a flux pulse must be the pulse
activating the interaction, since it is the one the protocols calibrate.

The other elements, e.g. virtual Z phases or pulses parking other qubits, can follow in
any order.

Example
-------

A ``CZ`` between qubits 0 and 2, activated by a flux pulse on qubit 2 while qubit 1 is
parked:

.. code-block:: json

    "two_qubit": {
      "0-2": {
        "CZ": [
          ["2/flux", {"kind": "pulse", "duration": 40.0, "amplitude": 0.38,
                      "envelope": {"kind": "rectangular"}}],
          ["1/flux", {"kind": "pulse", "duration": 40.0, "amplitude": 0.1,
                      "envelope": {"kind": "rectangular"}}],
          ["0/drive", {"kind": "virtualz", "phase": 0.15}],
          ["2/drive", {"kind": "virtualz", "phase": 3.73}]
        ]
      }
    }
