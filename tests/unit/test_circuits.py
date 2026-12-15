import dataclasses

import pytest

from qmutation.circuits import Circuit, Gate


def test_valid_circuit() -> None:
    circuit = Circuit("c", 2, (Gate("H", (0,)), Gate("CNOT", (0, 1))))
    assert circuit.n_qubits == 2
    assert circuit.gates[1].wires == (0, 1)


def test_circuit_is_immutable() -> None:
    circuit = Circuit("c", 1, (Gate("H", (0,)),))
    with pytest.raises(dataclasses.FrozenInstanceError):
        circuit.name = "d"  # type: ignore[misc]


def test_unknown_gate_name() -> None:
    with pytest.raises(ValueError):
        Gate("Foo", (0,))


def test_repeated_wire() -> None:
    with pytest.raises(ValueError):
        Gate("CNOT", (0, 0))


def test_wrong_wire_count() -> None:
    with pytest.raises(ValueError):
        Gate("H", (0, 1))


def test_wrong_param_count() -> None:
    with pytest.raises(ValueError):
        Gate("Rz", (0,))
    with pytest.raises(ValueError):
        Gate("H", (0,), (0.1,))


def test_wire_out_of_range() -> None:
    with pytest.raises(ValueError):
        Circuit("c", 2, (Gate("H", (2,)),))
    with pytest.raises(ValueError):
        Circuit("c", 2, (Gate("H", (-1,)),))


def test_needs_a_qubit() -> None:
    with pytest.raises(ValueError):
        Circuit("c", 0, ())


def test_all_settings_counts_and_order() -> None:
    from qmutation.circuits import all_settings

    for n in range(1, 6):
        settings = all_settings(n)
        assert len(settings) == 3**n and len(set(settings)) == 3**n
        assert settings[:3] == ("Z", "X", "Y")
        assert list(settings[3:]) == sorted(settings[3:])
    assert all_settings(2) == ("Z", "X", "Y", "XY", "XZ", "YX", "YZ", "ZX", "ZY")
    with pytest.raises(ValueError):
        all_settings(0)


def test_setting_key_and_full_setting() -> None:
    from qmutation.circuits import full_setting, is_mixed, setting_key

    assert setting_key("XXX", 3) == "X" and setting_key("X", 3) == "X"
    assert setting_key("XYZ", 3) == "XYZ"
    assert full_setting("Y", 4) == "YYYY" and full_setting("XY", 2) == "XY"
    assert is_mixed("XY") and not is_mixed("Z") and not is_mixed("ZZ")
    for bad, n in (("XY", 3), ("XA", 2), ("", 2)):
        with pytest.raises(ValueError):
            setting_key(bad, n)
