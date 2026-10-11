import copy
import json

import numpy as np
import pytest
from PIL import Image

from recoverlab.capture import episode_animation
from recoverlab.replay import replay_observations
from recoverlab.simulator import ROOT, binary_digest


def test_capture_replays_real_damage_states_and_preserves_gif_frames(sim, tmp_path):
    scenario = {"force_limit": 100, "damage_step": 2}
    sim.reset(scenario)
    history = [{"action": "pull", "observation": sim.step("pull")["observation"]} for _ in range(3)]
    episode = {
        "scenario": scenario,
        "history": history,
        "scenario_id": "test-capture",
        "controller": "simulator",
        "budget": 1,
        "outcome": history[-1]["observation"]["outcome"],
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"worker_sha256": binary_digest(ROOT / "target/release/recoverlab-sim")})
    )
    observations = replay_observations(tmp_path, episode)
    assert len(observations) == len(history) + 1
    assert observations[0]["connected"] == [True, True]
    assert not all(observations[-1]["connected"])
    for observed, expected in zip(observations[1:], history, strict=True):
        np.testing.assert_allclose(observed["position"], expected["observation"]["position"])
    destination = tmp_path / "recording.gif"
    assert episode_animation(observations, episode, 0, destination) == 4
    with Image.open(destination) as gif:
        assert gif.n_frames == 4
        assert gif.info["duration"] == 250
        gif.seek(3)
        assert gif.info["duration"] == 1250
    corrupted = copy.deepcopy(episode)
    corrupted["history"][0]["observation"]["force"] += 10
    with pytest.raises(AssertionError):
        replay_observations(tmp_path, corrupted)
