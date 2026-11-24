"""Optional nested attribution of MemoryManager.read; never baseline FPS.

Run the same CLI as profile_cutie with --worker --detail --mode model-only.
All six baseline-block timers and configuration remain the original harness's.
Only this separate diagnostic additionally observes memory-read child operations.
"""
from contextlib import ExitStack
import functools
from unittest.mock import patch

from src.tracking_performance import active_time
from . import profile_cutie
from .cutie_timing import tracker_factory


def nested_factory(probe, masks, detailed=False):
    base = tracker_factory(probe, masks, detailed=True)

    class ReadObservedCutie(base):
        def _forward(self, frame, channels=None):
            if not hasattr(self, '_read_hooks'):
                from cutie.inference import memory_manager
                self._read_hooks = ExitStack()
                targets = [
                    (memory_manager, 'get_similarity', 'affinity_similarity'),
                    (memory_manager, 'do_softmax', 'affinity_topk_softmax'),
                    (self.processor.memory, '_get_visual_values_by_ids', 'assemble_values'),
                    (self.processor.memory, '_readout', 'dense_value_readout'),
                    (self.model, 'pixel_fusion', 'pixel_fusion'),
                    (self.model, 'readout_query', 'query_transformer'),
                ]
                for obj, name, label in targets:
                    original = getattr(obj, name)
                    def wrap(original, label):
                        @functools.wraps(original)
                        def measured(*args, **kwargs):
                            # Similarity is also used for occasional consolidation.
                            # Label these as operations, not additive exclusive read time.
                            probe.sync(); started = active_time()
                            try:
                                return original(*args, **kwargs)
                            finally:
                                probe.sync()
                                probe.detail[probe.index]['operation.'+label] += active_time()-started
                        return measured
                    self._read_hooks.enter_context(patch.object(obj, name, wrap(original, label)))
            return super()._forward(frame, channels)

        def close(self):
            if hasattr(self, '_read_hooks'):
                self._read_hooks.close()
            return super().close()

    return ReadObservedCutie


if __name__ == '__main__':
    with patch.object(profile_cutie, 'tracker_factory', nested_factory):
        profile_cutie.main()
