import json

import pytest

from visor.games.route_graph import NavGraph, RouteProgress


def test_blocked_leg_returns_to_last_observed_node_and_uses_another_route():
    graph = NavGraph(game="test-game", client_version="2")
    for x, y in ((0, 0), (1, 0), (0, 2), (2, 0)):
        graph.add_node(x, y)
    for a, b in ((0, 1), (1, 3), (0, 2), (2, 3)):
        graph.add_edge(a, b)
    trip = RouteProgress(graph.route_ids(0, 3), graph.route_ids, radius=.1,
                         progress_delta=.03, stall_seconds=3)
    assert trip.observe(lambda n: graph.dist(0, n), 0) == 1
    # Halfway to the blocked edge. Verify the return before advancing to node 2.
    for t in (1, 2, 3):
        assert trip.observe(lambda n: abs(graph.nodes[n].x - .5) + graph.nodes[n].y, t) == 1
    assert trip.observe(lambda n: abs(graph.nodes[n].x - .5) + graph.nodes[n].y, 4) == 0
    assert trip.observe(lambda n: graph.dist(0, n), 5) == 2
    assert trip.observe(lambda n: graph.dist(2, n), 6) == 3
    assert trip.observe(lambda n: graph.dist(3, n), 7) is None
    assert not trip.unreachable and trip.blocked == {(0, 1)}


def test_maps_are_scoped_by_game_and_version(tmp_path):
    path = tmp_path / "map.json"
    graph = NavGraph(game="other-game", client_version="2")
    graph.add_node(0, 0)
    graph.save(path)
    assert NavGraph.load(path, game="other-game", client_version="2").nodes
    for game, version in (("other-game", "1"), ("wow", "2")):
        with pytest.raises(ValueError):
            NavGraph.load(path, game=game, client_version=version)
    legacy = graph.to_dict()
    del legacy["game"], legacy["client_version"]
    path.write_text(json.dumps(legacy))
    assert NavGraph.load(path, game="wow", client_version="1.12").nodes
    with pytest.raises(ValueError):
        NavGraph.load(path, game="wow", client_version="3.3.5")
