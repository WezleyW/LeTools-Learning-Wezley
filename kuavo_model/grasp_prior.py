"""S400062 command-space supervision. Positions in metres, joint angles in radians."""

import torch
from torch import Tensor


# Joint and TCP origins from biped_s400062.urdf, starting at waist_yaw_link.
# All origin RPYs are zero. Offsets are ordered [joint or TCP, left/right, xyz].
_ORIGINS = (
    ((0.0, 0.2527, 0.242), (0.0, -0.2527, 0.242)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.02, 0.0, -0.2837), (0.02, 0.0, -0.2837)),
    ((-0.02, 0.0, -0.1195), (-0.02, 0.0, -0.1195)),
    ((0.0, 0.0, -0.114), (0.0, 0.0, -0.114)),
    ((0.0, 0.0, -0.0210004653879916), (0.0, 0.0, -0.0209999999999999)),
    ((0.000067, -0.016679, -0.132586), (0.000067, 0.016679, -0.132586)),
)
_AXES = ("y", "x", "z", "y", "z", "x", "y")

# From base_link to waist_yaw_link, with the fixed base_to_joint offset folded
# into the knee origin. Same URDF and TCP as STAND_erase_blackboard.
_LOWER_ORIGINS = (
    (0.098, 0.0, 0.4155),
    (-0.46521, 0.0, 0.18325),
    (0.48296, 0.0, 0.12941),
    (0.0, 0.0, 0.235),
)
_LOWER_AXES = ("y", "y", "y", "z")


def _axis_rotation(angle: Tensor, axis: str) -> Tensor:
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    if axis == "x":
        entries = (one, zero, zero, zero, c, -s, zero, s, c)
    elif axis == "y":
        entries = (c, zero, s, zero, one, zero, -s, zero, c)
    else:
        entries = (c, -s, zero, s, c, zero, zero, zero, one)
    return torch.stack(entries, dim=-1).reshape(*angle.shape, 3, 3)


def _arm_fk(joints: Tensor, origins: Tensor) -> tuple[Tensor, Tensor]:
    """TCP pose in waist_yaw_link for one arm or both arms in parallel."""
    position = origins[0]
    rotation = _axis_rotation(joints[..., 0], _AXES[0])
    for i in range(1, 7):
        if i >= 3:  # The second and third shoulder joint origins coincide with the first.
            position = position + (rotation @ origins[i].unsqueeze(-1)).squeeze(-1)
        rotation = rotation @ _axis_rotation(joints[..., i], _AXES[i])
    position = position + (rotation @ origins[7].unsqueeze(-1)).squeeze(-1)
    return position, rotation


def whole_body_fk(action_rad: Tensor) -> tuple[Tensor, Tensor]:
    """Return both TCP poses in base_link, shaped [..., 2, 3] and [..., 2, 3, 3].

    Kuavo 5W: left arm, grip, right arm, grip, knee, leg, waist pitch and yaw.
    The two grip commands do not move the wrist TCPs.
    """
    if action_rad.shape[-1] != 20:
        raise ValueError(f"Expected 20-D S400062 joint commands, got {action_rad.shape}.")
    with torch.autocast(device_type=action_rad.device.type, enabled=False):
        q = action_rad if action_rad.dtype == torch.float64 else action_rad.float()
        arms = torch.stack((q[..., :7], q[..., 8:15]), dim=-2)
        position, rotation = _arm_fk(arms, q.new_tensor(_ORIGINS))
        origins = q.new_tensor(_LOWER_ORIGINS)
        # Compose the shared parent transforms from waist_yaw_link back to base_link.
        for i in reversed(range(4)):
            parent = _axis_rotation(q[..., 16 + i], _LOWER_AXES[i]).unsqueeze(-3)
            position = origins[i] + (parent @ position.unsqueeze(-1)).squeeze(-1)
            rotation = parent @ rotation
        return position, rotation


def _right_in_left(position: Tensor, rotation: Tensor) -> tuple[Tensor, Tensor]:
    # Both base-frame poses include the torso; its common transform cancels here.
    left_inverse = rotation[..., 0, :, :].transpose(-1, -2)
    offset = position[..., 1, :] - position[..., 0, :]
    return (left_inverse @ offset.unsqueeze(-1)).squeeze(-1), left_inverse @ rotation[..., 1, :, :]


def right_tcp_in_left(action_rad: Tensor) -> tuple[Tensor, Tensor]:
    with torch.autocast(device_type=action_rad.device.type, enabled=False):
        return _right_in_left(*whole_body_fk(action_rad))


def right_tcp_in_base(action_rad: Tensor) -> Tensor:
    return whole_body_fk(action_rad)[0][..., 1, :]


def _rotation_angle(predicted: Tensor, target: Tensor) -> Tensor:
    """SO(3) geodesic angle; atan2 is differentiable at small residuals without an acos clamp."""
    rel = target.transpose(-1, -2) @ predicted
    twice_sin_axis = torch.stack(
        (rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]),
        dim=-1,
    )
    twice_cos = rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
    return torch.atan2(torch.linalg.vector_norm(twice_sin_axis, dim=-1), twice_cos)


def _pose_error(position, rotation, target_position, target_rotation):
    """Squared position norm (m²) plus squared SO(3) angle (rad²) per TCP."""
    return (position - target_position).square().sum(-1) + _rotation_angle(rotation, target_rotation).square()


def _masked_mean(error: Tensor, valid: Tensor) -> Tensor:
    return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1)


def absolute_pose_loss(poses: tuple[Tensor, Tensor], target_rad: Tensor, padding: Tensor) -> Tensor:
    """Mean over both hands and all non-padded command frames, including transitions."""
    position, rotation = poses
    if target_rad.shape != (*padding.shape, 20) or position.shape != (*padding.shape, 2, 3):
        raise ValueError("Both TCP poses, target commands and padding must share the action horizon.")
    with torch.autocast(device_type=position.device.type, enabled=False):
        with torch.no_grad():
            target = whole_body_fk(target_rad.to(position))
        error = _pose_error(position, rotation, *target).mean(dim=-1)
        return _masked_mean(error, ~padding.bool())


def _wipe_loss(position: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """TASK3: squared normal distance from the right TCP to the command plane."""
    frames = position.shape[:2]
    normal = batch["plane_normal"]
    target = batch["plane_target"]
    mask = batch["stable_wipe_mask"]
    padding = batch["action_is_pad"]
    if target.shape == (*frames, 1):
        target = target[..., 0]
    if mask.shape == (*frames, 1):
        mask = mask[..., 0]
    if normal.shape != (*frames, 3) or target.shape != frames or mask.shape != frames or padding.shape != frames:
        raise ValueError("Wipe plane, mask and padding must match the action horizon.")
    valid = mask.bool() & ~padding.bool()
    distance = (position[..., 1, :] * normal.to(position)).sum(-1) - target.to(position)
    return _masked_mean(distance.square(), valid)


def _grasp_loss(position: Tensor, rotation: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """TASK4: relative translation and orientation during lift, transfer and lower."""
    frames = position.shape[:2]
    stages = batch["stable_grasp_mask"]
    padding = batch["action_is_pad"]
    target = batch["command_reference_right_in_left"]
    if stages.shape != (*frames, 4) or padding.shape != frames or target.shape != (*frames, 4, 4):
        raise ValueError("Grasp supervision stages, padding and command references must match the action horizon.")
    valid = stages[..., 1:].bool().any(dim=-1) & ~padding.bool()
    target = target.to(position)
    error = _pose_error(*_right_in_left(position, rotation), target[..., :3, 3], target[..., :3, :3])
    return _masked_mean(error, valid)


def is_wipe_task(features):
    """The mask, not the dataset or run name, selects the STAND geometry."""
    wipe = "stable_wipe_mask" in features
    if wipe == ("stable_grasp_mask" in features):
        raise ValueError("Expected exactly one of stable_wipe_mask (TASK3) and stable_grasp_mask (TASK4).")
    return wipe


def task_geometry_loss(poses: tuple[Tensor, Tensor], batch: dict[str, Tensor]) -> Tensor:
    position, rotation = poses
    with torch.autocast(device_type=position.device.type, enabled=False):
        if is_wipe_task(batch):
            return _wipe_loss(position, batch)
        return _grasp_loss(position, rotation, batch)


def relative_pose_prior_loss(action_rad: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """Standalone geometry term for callers without a shared FK result."""
    return task_geometry_loss(whole_body_fk(action_rad), batch)
