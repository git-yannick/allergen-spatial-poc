"""Ports for future input/sensing replacements; no hardware adapters in V1."""
from typing import Protocol
import numpy as np
from .models import Frame, FoodComponent, ChangeResult


class VideoSource(Protocol):
    fps: float
    frame_count: int | None  # None for an unbounded future source
    supports_seeking: bool
    def read(self, index: int) -> Frame: ...
    def close(self) -> None: ...


class SamplePositionProvider(Protocol):
    def position(self) -> tuple[int, int] | None: ...


class SampleTrigger(Protocol):
    def action(self, key: int) -> str | None: ...


class FoodSegmenter(Protocol):
    def segment(self, frame: np.ndarray, labels: list[str]) -> list[FoodComponent]: ...
    def metadata(self) -> dict: ...


class FoodTracker(Protocol):
    def initialize(self, frame: Frame, components: list[FoodComponent]) -> None: ...
    def update(self, frame: Frame) -> list[FoodComponent]: ...


class SensorSimulator(Protocol):
    def result(self, component_label: str) -> str: ...


class ChangeDetector(Protocol):
    def compare(self, before: np.ndarray, after: np.ndarray,
                before_mask: np.ndarray, after_mask: np.ndarray) -> ChangeResult: ...
