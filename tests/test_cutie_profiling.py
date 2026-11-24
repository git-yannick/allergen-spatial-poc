"""Benchmark accounting checks; actual mask equality is checked on real MPS separately."""
from types import SimpleNamespace
import sys

import pytest

from benchmarks.cutie_timing import Probe, line, observe_forward
from benchmarks.profile_cutie import frame_stats
from src.cutie_tracking_experiment import CutieSmallTracker


class MPS:
    def __init__(self):
        self.syncs = 0
    def synchronize(self):
        self.syncs += 1
    def current_allocated_memory(self):
        return 123
    def driver_allocated_memory(self):
        return 456


def test_nested_timers_are_exclusive_and_synchronize(monkeypatch):
    ticks = iter([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])
    monkeypatch.setattr('benchmarks.cutie_timing.active_time', lambda: next(ticks))
    mps = MPS()
    probe = Probe(SimpleNamespace(mps=mps))
    probe.index = 5
    with probe.span('parent'):
        with probe.span('transfer', gpu=True):
            pass
    assert mps.syncs == 2
    assert probe.rows[5]['parent']+probe.rows[5]['transfer'] == 7.
    assert probe.peak_live == 123 and probe.peak_driver == 456


def test_observation_restores_global_hooks_on_failure():
    class Tensor:
        def to(self, *args, **kwargs):
            pass
    original = Tensor.to
    probe = Probe(SimpleNamespace(mps=MPS(), Tensor=Tensor))
    before = sys.gettrace()
    with pytest.raises(ValueError):
        with observe_forward(probe):
            raise ValueError('test exception')
    assert Tensor.to is original and sys.gettrace() is before


def test_source_boundary_and_frame_statistics():
    assert line(CutieSmallTracker._forward, 'probabilities = self.processor.step') > 0
    with pytest.raises(RuntimeError, match='boundary changed'):
        line(CutieSmallTracker._forward, 'nonexistent boundary')
    result = frame_stats([.1, .2, .3])
    assert result['effective_fps'] == pytest.approx(5.)
    assert result['p50_ms'] == pytest.approx(200.)
    assert result['p95_ms'] == pytest.approx(290.)
