from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantum_hybrid_autoencoders.config import ExperimentPaths, TrainingConfig


class ConfigTests(unittest.TestCase):
    def test_training_defaults_are_reasonable(self):
        config = TrainingConfig()
        self.assertGreater(config.epochs, 0)
        self.assertGreater(config.learning_rate, 0)
        self.assertLess(config.validation_size + config.test_size, 1)

    def test_experiment_paths_create_directories(self):
        with TemporaryDirectory() as temp_dir:
            paths = ExperimentPaths(root=Path(temp_dir))
            paths.create()
            self.assertTrue((Path(temp_dir) / "data/raw").exists())
            self.assertTrue((Path(temp_dir) / "data/processed").exists())
            self.assertTrue((Path(temp_dir) / "results").exists())
            self.assertTrue((Path(temp_dir) / "models").exists())


if __name__ == "__main__":
    unittest.main()
