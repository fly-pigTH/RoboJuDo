"""Unitree G1 trampoline MuJoCo environment configuration."""

from robojudo.environment.env_cfgs import TrampolineMujocoEnvCfg
from robojudo.tools.tool_cfgs import ForwardKinematicCfg

from .g1_env_cfg import G1EnvCfg


class G1TrampolineMujocoEnvCfg(G1EnvCfg, TrampolineMujocoEnvCfg):
    """Unitree G1 29-DoF environment loading an exported ``dyad-loco`` trampoline scene."""

    env_type: str = TrampolineMujocoEnvCfg.model_fields["env_type"].default
    is_sim: bool = TrampolineMujocoEnvCfg.model_fields["is_sim"].default

    forward_kinematic: ForwardKinematicCfg | None = None
    update_with_fk: bool = False
    born_place_align: bool = False
    visualize_extras: bool = False
