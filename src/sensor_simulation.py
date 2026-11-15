"""Simulated results only. This module never receives an image or a change score."""
from collections import defaultdict
import math
import random

RESULTS = ("NEGATIVE", "POSITIVE", "INVALID")


class ConfigurableSensorSimulator:
    def __init__(self, config):
        self.mode = config.get("mode", "random")
        if self.mode not in {"random", "predefined"}:
            raise ValueError("sensor.mode must be random or predefined")
        self.rng = random.Random(config.get("seed", 7))
        self.probabilities = config.get("probabilities", {"NEGATIVE": .7, "POSITIVE": .25, "INVALID": .05})
        if set(self.probabilities) != set(RESULTS):
            raise ValueError(f"Sensor probabilities must specify exactly {RESULTS}")
        if any(not math.isfinite(p) or p < 0 for p in self.probabilities.values()) or not math.isclose(sum(self.probabilities.values()), 1, abs_tol=1e-6):
            raise ValueError("Sensor probabilities must be finite, nonnegative, and sum to 1")
        self.sequences = {label.strip().casefold(): values for label, values in config.get("sequences", {}).items()}
        for sequence in self.sequences.values():
            if not isinstance(sequence, list) or any(value not in RESULTS for value in sequence):
                raise ValueError(f"Sensor sequences must be lists containing only {RESULTS}")
        self.exhausted_result = config.get("exhausted_result", "INVALID")
        if self.exhausted_result not in RESULTS:
            raise ValueError("Invalid exhausted_result")
        self.cursors = defaultdict(int)

    def result(self, component_label):
        if self.mode == "random":
            return self.rng.choices(RESULTS, weights=[self.probabilities[r] for r in RESULTS], k=1)[0]
        label = component_label.strip().casefold()
        key = label if label in self.sequences else "*"
        sequence = self.sequences.get(key, [])
        index = self.cursors[key]
        self.cursors[key] += 1
        return sequence[index] if index < len(sequence) else self.exhausted_result
