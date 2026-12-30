"""Conventions for the two-qubit natives calibrated by qibocal.

The first element of a flux-activated native, e.g. CZ or iSWAP, is the pulse activating
the interaction. The others, e.g. virtual Z phases or pulses parking other qubits, can
follow in any order.
"""

from qibolab import Platform
from qibolab._core.native import Native

from qibocal.auto.operation import QubitPairId

SYMMETRIC_NATIVES = ("CZ", "iSWAP")
"""Two-qubit natives symmetric under exchange of their qubits."""


def canonical(pair: QubitPairId) -> QubitPairId:
    """Canonical order of a qubit pair, with integer ids first, then strings, each
    sorted."""
    a, b = sorted(pair, key=lambda q: (isinstance(q, str), q))
    return a, b


def native_pair(pair: QubitPairId, native: str) -> QubitPairId:
    """Pair under which qibocal stores ``native`` acting on ``pair``.

    Symmetric natives are stored under the :func:`canonical` pair, the others in their
    direction.
    """
    return canonical(pair) if native in SYMMETRIC_NATIVES else pair


def stored_native(platform: Platform, pair: QubitPairId, native: str) -> Native | None:
    """Two-qubit ``native`` acting on ``pair``, stored under :func:`native_pair`.

    ``None`` if the platform does not define it.
    """
    key = native_pair(pair, native)
    natives = platform.natives.two_qubit.get(key, {})
    if native in natives:
        return natives[native]
    reverse = (key[1], key[0])
    stored_reversed = native in platform.natives.two_qubit.get(reverse, {})
    if native in SYMMETRIC_NATIVES and stored_reversed:
        raise KeyError(
            f"{native} is stored under {reverse}, but qibocal requires the canonical"
            f" pair {key}. Rename the key in the platform parameters."
        )
    return None


def two_qubit_native(platform: Platform, pair: QubitPairId, native: str) -> Native:
    """As :func:`stored_native`, for a ``native`` that must be defined."""
    gate = stored_native(platform, pair, native)
    if gate is None:
        raise KeyError(f"No {native} defined for qubits {native_pair(pair, native)}.")
    return gate
