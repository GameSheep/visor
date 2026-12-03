import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from visor.games.supertuxkart.driver import STKPerception
from visor.games.supertuxkart.trials import SectorTrials


FRAME = np.zeros((150, 200, 3), np.uint8)
P = STKPerception(map_valid=True, map_route_valid=True, map_speed_px=6, road_conf=0.6,
                  map_steer_deg=20, road_dir_deg=-25)


def enter(trials):
    trials.observe(replace(P, map_lap_pct=4.7), 10, FRAME)
    trials.observe(replace(P, map_lap_pct=5.1), 10.4, FRAME)
    trials.observe(replace(P, map_lap_pct=5.4), 11.0, FRAME)


def complete(trials):
    trials.observe(replace(P, map_lap_pct=9.8, road_dir_deg=15), 12, FRAME)
    trials.observe(replace(P, map_lap_pct=10.2), 12.4, FRAME)
    return trials.finish(14)


def test_restart_try_retain_and_rollback(tmp_path):
    calls = []

    def review(*args, **kwargs):
        calls.append(kwargs['image_b64'])
        return '{"action":"coast","reason":"入口过快"}'

    directory = tmp_path / 'track'
    initial = SectorTrials(directory, endpoint=SimpleNamespace(model='deepseek-flash'), reviewer=review)
    enter(initial)
    initial.incident(11.05, 'off_track')
    assert complete(initial)['reviews'] == 1 and len(calls) == 1
    assert json.loads(initial.path.read_text(encoding='utf8'))['1']['status'] == 'trial'

    unused = SectorTrials(directory)
    enter(unused)
    assert unused.adjust(replace(P, map_banana_near=True), {'UP'}, 10.41) == {'UP'}
    complete(unused)
    assert SectorTrials(directory).rules['1']['passes'] == 0

    for expected in ('trial', 'retained'):
        trial = SectorTrials(directory)
        enter(trial)
        assert trial.adjust(P, {'UP', 'RIGHT', 'N'}, 11.14) == {'RIGHT'}
        trial.current.applied += 1
        assert complete(trial)['events'][0]['outcome'] == expected
    bad = SectorTrials(directory)
    enter(bad)
    bad.current.applied += 1
    bad.incident(11.1, 'crash')
    assert complete(bad)['events'][0]['outcome'] == 'rejected'
    restored = SectorTrials(directory)
    enter(restored)
    assert restored.adjust(P, {'UP'}, 11.14) == {'UP'}


def test_review_budget_counts_failed_requests_and_abstention(tmp_path):
    calls = []

    def review(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError('offline')
        return '{"action":"abstain","reason":"画面不清"}'

    trials = SectorTrials(tmp_path, endpoint=SimpleNamespace(model='deepseek-flash'), reviewer=review)
    for sector in range(5):
        now = 10 + sector
        trials.observe(replace(P, map_lap_pct=sector * 5 + 0.2), now, FRAME)
        trials.incident(now, 'off_track')
    assert trials.finish(16)['reviews'] == 3
    rules = SectorTrials(tmp_path).rules
    assert set(rules) == {'0', '3', '4'}
    assert rules['0']['source'] == 'local'


def test_failed_exit_cancels_trial_even_when_teleport_invalidates_position(tmp_path):
    trial = SectorTrials(tmp_path)
    enter(trial)
    trial.incident(11, 'off_track')
    complete(trial)
    trial = SectorTrials(tmp_path)
    enter(trial)
    trial.mark_applied(11.1)
    trial.observe(replace(P, map_lap_pct=47, map_teleported=True), 11.2, FRAME)
    trial.incident(11.2, 'off_track')
    assert trial.finish(12)['events'][0]['outcome'] == 'rejected'


def test_cross_track_prior_requires_two_independent_retained_tracks(tmp_path):
    for track in ('one', 'two'):
        path = tmp_path / track / 'sector_trials.json'
        path.parent.mkdir()
        path.write_text(json.dumps({'0': dict(trigger='wall_hit', action='coast', status='retained')}))
        trial = SectorTrials(tmp_path / 'three')
        assert bool(trial._shared_actions()) == (track == 'two')
    enter(trial)
    trial.incident(11, 'wall_hit')
    complete(trial)
    learned = SectorTrials(tmp_path / 'three').rules['1']
    assert learned['action'] == 'coast' and learned['source'] == 'cross_track'
    assert learned['status'] == 'trial'
