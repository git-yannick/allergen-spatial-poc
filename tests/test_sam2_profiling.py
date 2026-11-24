from concurrent.futures import ThreadPoolExecutor

from tools.profile_sam2_mps import StageProbe


def test_nested_timers_charge_completion_wait_once_and_subtract_children():
    now = [0.]
    def clock():
        return now[0]
    def synchronize():
        now[0] += 1
    probe = StageProbe(synchronize, clock)
    with probe.frame('track', 20), probe.span('frame'):
        now[0] += 2
        with probe.span('encoder', gpu=True):
            now[0] += 3
        now[0] += 4
    rows = {r['stage']: r for r in probe.export()}
    assert rows['encoder']['inclusive_seconds'] == 4  # work plus completion
    assert rows['frame']['inclusive_seconds'] == 11
    assert sum(r['exclusive_seconds'] for r in rows.values()) == 11
    assert rows['frame']['exclusive_seconds'] == 7  # includes prior-queue drain


def test_background_preprocessing_does_not_reduce_main_thread_exclusive_time():
    probe = StageProbe(clock=lambda: 0.)
    def prefetch():
        with probe.frame('prefetch', 21), probe.span('preprocess'):
            pass
    with probe.frame('track', 20), probe.span('frame'):
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(prefetch).result()
    rows = probe.export()
    main = next(r for r in rows if r['thread'] == 'main')
    background = next(r for r in rows if r['thread'] == 'prefetch_worker')
    assert main['range_frame_index'] == 20 and main['parent'] is None
    assert background['range_frame_index'] == 21 and background['parent'] is None
