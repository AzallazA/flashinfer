"""Screening and bounded confirmation preserve comparable winning scores.

The race protocol lives in ``b12x.preparation._measurement``; these cases drive
it with timers that report fixed latencies, so the survivor set, the round
budget and the reported medians are exact rather than device-dependent.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import _measurement
from b12x.preparation._measurement import (
    ELIMINATION_MARGIN,
    PreparedRace,
    SURVIVOR_ROUNDS,
    measure_race_steps,
)


class _Timer:
    """A timer whose successive replays report the given latencies in order."""

    def __init__(self, *latencies_us):
        self.latencies_us = latencies_us
        self.replays = 0
        self.repetitions = 1
        self.call = SimpleNamespace(capture_safe=False)

    def replay(self):
        self.replays += 1

    def samples(self):
        index = min(self.replays - 1, len(self.latencies_us) - 1)
        return (self.latencies_us[index],)

    def close(self):
        pass


@pytest.fixture
def host_timing(monkeypatch):
    """Run the protocol on the host: no device selection, no compilation guard."""

    @contextmanager
    def scope(*_args, **_kwargs):
        yield None

    monkeypatch.setattr(torch.cuda, "device", scope)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_args: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(_measurement, "no_compilation", scope)
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 0)


def _race(timers):
    return PreparedRace(tuple(timers), None, 1)


def _measure(prepared, *, eliminate=True, **kwargs):
    steps = measure_race_steps(
        prepared, device_ordinal=0, eliminate=eliminate, **kwargs
    )
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def _rounds(timer):
    return timer.replays


def test_stream_gate_rejects_blocking_launches_before_queuing_a_wait(monkeypatch):
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    with pytest.raises(RuntimeError, match="CUDA_LAUNCH_BLOCKING"):
        _measurement._StreamGate()


def test_scenario_score_minimizes_total_time_despite_geometric_speedup(host_timing):
    class ScenarioTimer(_Timer):
        def samples(self):
            return self.latencies_us

    baseline = ScenarioTimer(100.0, 1000.0)
    relative_gain = ScenarioTimer(80.0, 1100.0)
    measurement = _measure(_race((baseline, relative_gain)))
    assert measurement.latencies_us == (550.0, 590.0)


@pytest.mark.parametrize("rounds", (4, 5, 6, 7, 15))
def test_trailing_candidates_stop_after_one_round_and_keep_their_median(
    host_timing, rounds
):
    leader, near, behind, far = _Timer(10.0), _Timer(10.9), _Timer(12.0), _Timer(40.0)
    prepared = _race((leader, near, behind, far))

    measurement = _measure(prepared, rounds=rounds)

    assert [_rounds(timer) for timer in (leader, near, behind, far)] == [3, 3, 1, 1]
    assert measurement.latencies_us == (10.0, 10.9, 12.0, 40.0)
    assert prepared.completed_rounds == prepared.planned_rounds == SURVIVOR_ROUNDS
    assert prepared.active_count == 2
    assert measurement.scoring_start_round == 0


def test_a_candidate_at_the_margin_is_measured_to_the_last_round(host_timing):
    leader, edge = _Timer(10.0), _Timer(10.0 * ELIMINATION_MARGIN)
    prepared = _race((leader, edge))

    _measure(prepared, rounds=7)

    assert _rounds(edge) == SURVIVOR_ROUNDS
    assert prepared.active_count == 2


def test_an_improving_leader_removes_a_candidate_after_a_later_round(host_timing):
    improving, trailing = _Timer(10.0, 8.0, 8.0), _Timer(10.5)
    prepared = _race((improving, trailing))

    measurement = _measure(prepared, rounds=7)

    assert [_rounds(timer) for timer in (improving, trailing)] == [3, 2]
    assert measurement.latencies_us == (8.0, 10.5)
    assert prepared.active_count == 1


def test_stale_first_round_winner_is_remeasured_before_selection(host_timing):
    simt = _Timer(29.2256, 31.3344)
    tensor_core = _Timer(26.0736, 32.1888, 29.4432, 26.7712)

    measurement = _measure(_race((simt, tensor_core)), rounds=7)

    scores = dict(zip(("simt", "tc"), measurement.latencies_us, strict=True))
    assert min(scores, key=scores.get) == "tc"
    assert _rounds(simt) > 1
    assert _rounds(tensor_core) > 3


@pytest.mark.parametrize("rounds", (4, 5, 6, 15))
def test_confirmation_uses_only_fresh_scores_within_total_round_budget(
    host_timing, rounds
):
    stale = _Timer(29.2256, 31.3344)
    leader = _Timer(26.0736, 32.1888, 29.4432, 26.7712)
    prepared = _race((stale, leader))

    measurement = _measure(prepared, rounds=rounds)

    confirmation_rounds = min(3, rounds - 3)
    assert measurement.latencies_us == (31.3344, 26.7712)
    assert measurement.scoring_start_round == 3
    assert [_rounds(stale), _rounds(leader)] == [
        1 + confirmation_rounds,
        3 + confirmation_rounds,
    ]
    assert (
        prepared.completed_rounds == prepared.planned_rounds == 3 + confirmation_rounds
    )
    assert prepared.active_count == 2


@pytest.mark.parametrize("champion", (False, True))
@pytest.mark.parametrize("far_latency,winner", ((7.0, 2), (20.0, 1)))
def test_confirmation_includes_every_candidate_when_a_tied_minimum_is_stale(
    host_timing, champion, far_latency, winner
):
    measured = _Timer(10.0, 12.0, 12.0, 14.0)
    stale = _Timer(12.0, 9.0)
    far = _Timer(40.0, far_latency)
    prepared = _race((measured, stale, far))

    result = _measure(prepared, rounds=7, champion=champion)

    assert result.latencies_us == (14.0, 9.0, far_latency)
    assert min(range(3), key=result.latencies_us.__getitem__) == winner
    assert result.scoring_start_round == 3
    assert [_rounds(timer) for timer in prepared.timers] == [6, 4, 4]


def test_confirmation_preserves_observer_rounds_progress_and_overlap_counts(
    host_timing,
):
    timers = (_Timer(12.0, 15.0), _Timer(10.0, 14.0, 14.0, 8.0))
    prepared = PreparedRace(timers, None, 8)
    observed, progress = [], []

    def observe(index, turn, repetition, samples):
        observed.append((index, turn, repetition, samples))
        progress.append((prepared.completed_rounds, prepared.planned_rounds))

    result = _measure(
        prepared,
        rounds=7,
        compilation_active=lambda: True,
        sample_observer=observe,
    )

    assert result.latencies_us == (15.0, 8.0)
    assert result.overlapped_samples == 8 * sum(timer.replays for timer in timers)
    assert {turn for _, turn, _, _ in observed} == set(range(6))
    for turn in range(result.scoring_start_round, prepared.completed_rounds):
        assert {
            index for index, sampled_turn, _, _ in observed if sampled_turn == turn
        } == {0, 1}
    assert progress == sorted(progress)
    assert prepared.completed_rounds == prepared.planned_rounds == 6


def test_confirmation_recalibrates_replay_counts(host_timing, monkeypatch):
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 16)
    timers = (_Timer(12.0, 12.0, 4.0), _Timer(10.0, 10.0, 14.0, 14.0, 14.0, 14.0, 8.0))
    observed = []
    result = _measure(
        _race(timers),
        rounds=7,
        sample_observer=lambda index, turn, repetition, samples: observed.append(
            (index, turn)
        ),
    )

    assert result.latencies_us == (4.0, 8.0)
    assert result.scoring_start_round == 3
    for turn in range(3, 6):
        assert observed.count((0, turn)) == 4
        assert observed.count((1, turn)) == 2


def test_the_carried_champion_is_re_timed_against_every_batch(host_timing):
    champion, leader = _Timer(40.0), _Timer(10.0)
    prepared = _race((champion, leader))

    measurement = _measure(prepared, rounds=7, champion=True)

    assert _rounds(champion) == SURVIVOR_ROUNDS
    assert measurement.latencies_us == (40.0, 10.0)
    assert prepared.active_count == 2


def test_a_first_timer_that_is_not_a_champion_is_eliminated_like_any_other(host_timing):
    first, leader = _Timer(40.0), _Timer(10.0)
    prepared = _race((first, leader))

    _measure(prepared, rounds=7)

    assert [_rounds(timer) for timer in (first, leader)] == [1, 3]
    assert prepared.active_count == 1


@pytest.mark.parametrize("rounds", (1, 2, 3))
def test_low_round_budgets_measure_all_candidates_equally(host_timing, rounds):
    leader, far = _Timer(10.0), _Timer(40.0)
    prepared = _race((leader, far))

    result = _measure(prepared, rounds=rounds)

    assert prepared.completed_rounds == prepared.planned_rounds == rounds
    assert [_rounds(timer) for timer in (leader, far)] == [rounds, rounds]
    assert result.latencies_us == (10.0, 40.0)
    assert result.scoring_start_round == 0


def test_an_exhaustive_race_re_times_every_candidate_every_round(host_timing):
    """The acceptance recheck compares candidates over the rounds it asks for."""
    leader, far = _Timer(10.0), _Timer(40.0)
    prepared = _race((leader, far))

    measurement = _measure(prepared, rounds=5, eliminate=False)

    assert [_rounds(timer) for timer in (leader, far)] == [5, 5]
    assert prepared.planned_rounds == 5
    assert measurement.latencies_us == (10.0, 40.0)


def test_overlapping_compilation_counts_every_replayed_sample(host_timing):
    leader, behind = _Timer(10.0), _Timer(40.0)
    prepared = PreparedRace((leader, behind), None, 8)

    measurement = _measure(prepared, rounds=7, compilation_active=lambda: True)

    assert measurement.overlapped_samples == 8 * (_rounds(leader) + _rounds(behind))


class _QueuedTimer:
    def __init__(self, name, latency_us, queue, order, *, fail=False):
        self.name = name
        self.latency_us = latency_us
        self.queue = queue
        self.order = order
        self.fail = fail
        self.replays = 0
        self.completed = 0
        self.repetitions = 1
        self.call = SimpleNamespace(capture_safe=True)

    def replay(self):
        assert self not in self.queue, "timing events overwritten before completion"
        if self.fail:
            raise RuntimeError("replay failed")
        self.replays += 1
        self.queue.append(self)
        self.order.append(self.name)

    def samples(self):
        assert not self.queue, "elapsed time read before GPU work completed"
        assert self.completed == self.replays
        return (self.latency_us,) * 8


@pytest.fixture
def queued_timing(host_timing, monkeypatch):
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 256)
    queue, order, synchronizations = [], [], []

    def synchronize(*_args):
        synchronizations.append(tuple(timer.name for timer in queue))
        for timer in queue:
            timer.completed += 1
        queue.clear()

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_args: SimpleNamespace(synchronize=synchronize),
    )
    return queue, order, synchronizations


@pytest.mark.parametrize("capture_safe", [False, True])
def test_batched_replays_preserve_individual_timing_and_balanced_order(
    queued_timing, capture_safe
):
    queue, order, synchronizations = queued_timing
    timers = tuple(
        _QueuedTimer(name, latency, queue, order)
        for name, latency in (("fast", 8.0), ("middle", 15.0), ("slow", 50.0))
    )
    for timer in timers:
        timer.call.capture_safe = capture_safe

    measurement = _measure(PreparedRace(timers, None, 8), rounds=2, eliminate=False)

    assert measurement.latencies_us == (8.0, 15.0, 50.0)
    assert [timer.replays for timer in timers] == [8, 6, 2]
    assert order == [
        "fast",
        "middle",
        "slow",
        "middle",
        "fast",
        "fast",
        "middle",
        "fast",
        "slow",
        "middle",
        "fast",
        "fast",
        "middle",
        "middle",
        "fast",
        "fast",
    ]
    assert len(synchronizations) == 8
    assert not queue


def test_failed_replay_drains_preceding_gpu_work(queued_timing):
    queue, order, synchronizations = queued_timing
    first = _QueuedTimer("first", 8.0, queue, order)
    failing = _QueuedTimer("failing", 8.0, queue, order, fail=True)
    steps = measure_race_steps(
        PreparedRace((first, failing), None, 8), device_ordinal=0
    )

    with pytest.raises(RuntimeError, match="replay failed"):
        next(steps)

    assert first.completed == first.replays == 1
    assert synchronizations == [("first",)]
    assert not queue


def test_cancellation_yields_with_completed_gpu_work(queued_timing):
    queue, order, _ = queued_timing
    timers = tuple(_QueuedTimer(str(index), 8.0, queue, order) for index in range(3))
    prepared = PreparedRace(timers, None, 8)
    steps = measure_race_steps(prepared, device_ordinal=0)

    next(steps)
    steps.close()

    assert not queue
    assert all(timer.completed == timer.replays == 1 for timer in timers)
    assert prepared.completed_rounds == 0


def test_cancellation_during_confirmation_drains_replayed_work(
    queued_timing, monkeypatch
):
    queue, order, _ = queued_timing
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 0)

    class ChangingTimer(_QueuedTimer):
        def samples(self):
            self.latency_us = self.sequence[
                min(self.replays - 1, len(self.sequence) - 1)
            ]
            return super().samples()

    stale = ChangingTimer("stale", 12.0, queue, order)
    stale.sequence = (12.0, 15.0)
    leader = ChangingTimer("leader", 10.0, queue, order)
    leader.sequence = (10.0, 14.0, 14.0, 8.0)
    prepared = PreparedRace((stale, leader), None, 8)
    steps = measure_race_steps(prepared, device_ordinal=0, rounds=7, eliminate=True)

    while prepared.planned_rounds < 6:
        next(steps)
    steps.close()

    assert prepared.completed_rounds == 3
    assert not queue
    assert all(timer.completed == timer.replays for timer in prepared.timers)
    assert stale.replays == 2 and leader.replays == 4


@pytest.mark.parametrize("latency", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_first_measurement_is_rejected_before_sizing_replays(
    host_timing, latency
):
    timer = _Timer(latency)
    timer.call.capture_safe = True
    with pytest.raises(RuntimeError, match="invalid latency"):
        _measure(_race((timer,)))
    assert timer.replays == 1


def test_reduction_chain_budget_uses_complete_graph_duration(host_timing, monkeypatch):
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 256)
    timer = _Timer(2.0)
    timer.repetitions = 100
    prepared = _race((timer,))
    result = _measure(prepared, rounds=3, eliminate=False)
    assert result.latencies_us == (2.0,)
    assert timer.replays == 6


def test_timer_reports_per_reduction_latency():
    from b12x.preparation import PreparedCall

    timer = object.__new__(_measurement._TimedCall)
    timer.call = PreparedCall(run=lambda: None, benchmark_repetitions=100)
    timer.repetitions = 100
    timer.events = ((SimpleNamespace(elapsed_time=lambda end: 0.25), object()),)
    assert timer.samples() == (2.5,)


def test_capture_repeats_only_operation_and_retains_live_producer(monkeypatch):
    from b12x.preparation import PreparedCall

    operations, producers = [], []
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    graph = SimpleNamespace(reset=lambda: None, replay=lambda: None)

    @contextmanager
    def scope(*args, **kwargs):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "graph", scope)
    call = PreparedCall(
        run=lambda: operations.append(1), produce=lambda: producers.append(1)
    )
    captured = _measurement.capture_benchmark_call(call, repetitions=100)
    assert len(operations) == 102
    assert len(producers) == 2
    assert captured.benchmark_repetitions == 100
    assert captured.produce is call.produce
    captured.close()


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_capture_rejects_invalid_repetition_count(count):
    from b12x.preparation import PreparedCall

    with pytest.raises(ValueError, match="positive integer"):
        _measurement.capture_benchmark_call(
            PreparedCall(run=lambda: None), repetitions=count
        )


def test_raw_timer_does_not_normalize_requested_capture_repetitions(monkeypatch):
    from b12x.preparation import PreparedCall

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def elapsed_time(self, end):
            return 0.25

    monkeypatch.setattr(torch.cuda, "Event", Event)
    timer = _measurement._TimedCall(
        PreparedCall(run=lambda: None, benchmark_repetitions=100), None, 1, None
    )
    assert timer.repetitions == 1
    assert timer.samples() == (250.0,)


def test_confirmation_margin_reraces_eliminated_candidate_within_tolerance(host_timing):
    # Candidate 0 (e.g. tm=32) runs cold in Round 0 at 102us (> 1.10 * 90 = 99us)
    # and is eliminated, while Candidate 1 (e.g. tm=128) warms up from 90us to 99us.
    # Under warm clocks, Candidate 0 is 115us. With confirmation_margin=1.05,
    # 102 <= 1.05 * 99 triggers fresh equal-round confirmation so stale cold scores
    # are discarded.
    cold_loser = _Timer(102.0, 115.0)
    warm_winner = _Timer(90.0, 99.0, 99.0, 99.0)
    prepared = _race((cold_loser, warm_winner))

    measurement = _measure(prepared, rounds=7, confirmation_margin=1.05)

    assert measurement.scoring_start_round == 3
    assert measurement.scored_rounds == (3, 3)
    assert measurement.latencies_us == (115.0, 99.0)
    assert [_rounds(cold_loser), _rounds(warm_winner)] == [4, 6]


def test_default_confirmation_margin_records_eliminated_scored_rounds(host_timing):
    cold_loser = _Timer(102.0, 115.0)
    warm_winner = _Timer(90.0, 99.0, 99.0, 99.0)
    prepared = _race((cold_loser, warm_winner))

    measurement = _measure(prepared, rounds=7)

    assert measurement.scoring_start_round == 0
    assert measurement.scored_rounds == (1, 3)
    assert measurement.latencies_us == (102.0, 99.0)


@pytest.mark.parametrize("expose_tolerance", (False, True))
def test_scratch_preference_never_chooses_eliminated_round0_cold_clock_candidate(
    tmp_path, monkeypatch, host_timing, expose_tolerance
):
    from .test_defaults import Config, contract
    from .test_scratch_limit import _request
    from .test_session import session

    seen_entries = []

    class Preference:
        def __init__(self):
            self.identity = (
                {"kind": "test", "tolerance": 0.05}
                if expose_tolerance
                else {"kind": "test"}
            )

        def choose(self, entries, reference):
            seen_entries.append(list(entries))
            fastest = min(latency for latency, _, _ in entries)
            if reference is not None:
                fastest = min(fastest, reference)
            within = [
                (scratch, latency, idx, pos)
                for pos, (latency, idx, scratch) in enumerate(entries)
                if latency <= fastest * 1.05
            ]
            return min(within)[3]

    # Candidate width=1 has smallest scratch (256B), eliminated in Round 0 at 102us
    # (cold clock), warm clock 115us.
    # Candidate width=2 has medium scratch (512B), survives all 3 rounds at 101us
    # (within 5% of winner -> eligible!).
    # Candidate width=4 has largest scratch (1024B), survives all 3 rounds at 99us
    # (90us in Round 0 so width=1 is > 1.10 * 90 = 99us and eliminated after Round 0).
    series_by_output = {
        3: (102.0, 115.0),
        6: (98.0, 101.0, 101.0, 101.0),
        12: (90.0, 99.0, 99.0, 99.0),
    }

    def prepare(calls, **_kwargs):
        yield
        timers = tuple(_Timer(*series_by_output[call.run()]) for call in calls)
        return PreparedRace(timers, None, 1)

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)

    item = _request(tuning=contract(values=(1, 2, 4)))
    with session(tmp_path) as engine:
        engine.configure_scratch_preference(Preference())
        result = engine.prepare((item,))
        # width=1 (eliminated Round-0 cold-clock 102us, lowest scratch) MUST NOT win;
        # width=2 (full-round survivor at 101us <= 1.05 * 99us, lower scratch than 4)
        # SHOULD win over width=4 (99us, larger scratch).
        assert result.selections["scratch"].config == Config(2)
        if not expose_tolerance:
            # Eliminated Round-0 candidate (index 0) was excluded from ScratchPreference.
            assert seen_entries and all(
                index != 0 for _, index, _ in seen_entries[-1]
            )
        else:
            # Confirmation re-raced width=1 at warm clock (115us), far above 1.05 * 99us.
            assert seen_entries
            by_index = {index: latency for latency, index, _ in seen_entries[-1]}
            assert by_index[0] == 115.0
            assert by_index[1] == 101.0
            assert by_index[2] == 99.0
