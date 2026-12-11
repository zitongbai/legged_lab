"""Default-state policy playback resets stay isolated from training resets."""

import pytest

from isaaclab.envs.mdp import reset_scene_to_default

from legged_lab.tasks.amp.config.g1.env_cfg import AmpEnvCfg
from legged_lab.tasks.amp.config.g1.perceptive_env_cfg import PerceptiveAmpEnvCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.mark.parametrize(
    ("config_type", "old_reset_names"),
    [
        (AmpEnvCfg, ("reset_from_motion",)),
        (PerceptiveAmpEnvCfg, ("reset_from_motion",)),
    ],
)
def test_playback_uses_official_default_reset_without_changing_training(config_type, old_reset_names):
    cfg = config_type()
    training_events = cfg.events.to_dict()
    assert cfg.scene.num_envs == 4096
    for name in old_reset_names:
        assert getattr(cfg.events, name).mode == "reset"

    cfg.play_mode()
    cfg.validate()
    for name in old_reset_names:
        assert getattr(cfg.events, name) is None
    assert cfg.events.reset_default.func is reset_scene_to_default
    assert cfg.events.reset_default.mode == "reset"
    assert cfg.events.reset_default.params == {}
    assert config_type().events.to_dict() == training_events
