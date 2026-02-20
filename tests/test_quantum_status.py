import unittest

from quantum_hybrid_autoencoders.quantum import check_quantum_dependencies


class QuantumStatusTests(unittest.TestCase):
    def test_status_object_has_expected_flags(self):
        status = check_quantum_dependencies()
        self.assertIsInstance(status.qiskit, bool)
        self.assertIsInstance(status.qiskit_machine_learning, bool)
        self.assertIsInstance(status.pennylane, bool)
        self.assertIsInstance(status.pennylane_qiskit, bool)


if __name__ == "__main__":
    unittest.main()
