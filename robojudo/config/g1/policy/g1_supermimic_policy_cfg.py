"""Unitree G1 configuration for SuperMimic / DynaMimic ONNX bundles."""

from robojudo.policy.policy_cfgs import SuperMimicPolicyCfg


class G1SuperMimicPolicyCfg(SuperMimicPolicyCfg):
    """Unitree G1 29-DoF SuperMimic / DynaMimic policy loaded from an exported bundle."""

    robot: str = "g1"
    clip: int | str = "seat_drop"
    joint_prefix: str = "robot/"
    ort_device: str = "cpu"
    align_heading: bool = True
    auto_play: bool = True
