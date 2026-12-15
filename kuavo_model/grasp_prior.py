"""S400062 command-space supervision. Positions in metres, joint angles in radians."""

import torch
from torch import Tensor
from torch.nn import functional as F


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


def right_tcp_in_left(action_rad: Tensor) -> tuple[Tensor, Tensor]:
    """Return translation and rotation of zarm_r7_end_effector in zarm_l7_end_effector.

    The 20-D Kuavo 5W array packs L7, left grip, R7, right grip, and four lower-body joints.
    Both arms share the same torso transform, which cancels in inverse(T_left) @ T_right.
    """
    if action_rad.shape[-1] != 20:
        raise ValueError(f"S400062 grasp prior expects a 20-D whole-body action, got {action_rad.shape}.")
    with torch.autocast(device_type=action_rad.device.type, enabled=False):
        joints = torch.stack((action_rad[..., :7], action_rad[..., 8:15]), dim=-2)
        if joints.dtype != torch.float64:
            joints = joints.float()
        position, rotation = _arm_fk(joints, joints.new_tensor(_ORIGINS))
        left_inverse = rotation[..., 0, :, :].transpose(-1, -2)
        right_offset = position[..., 1, :] - position[..., 0, :]
        return (left_inverse @ right_offset.unsqueeze(-1)).squeeze(-1), left_inverse @ rotation[..., 1, :, :]


def right_tcp_in_base(action_rad: Tensor) -> Tensor:
    """Position of zarm_r7_end_effector in base_link for a 20-D Kuavo 5W command."""
    if action_rad.shape[-1] != 20:
        raise ValueError(f"S400062 wipe prior expects a 20-D whole-body action, got {action_rad.shape}.")
    with torch.autocast(device_type=action_rad.device.type, enabled=False):
        q = action_rad if action_rad.dtype == torch.float64 else action_rad.float()
        position, _ = _arm_fk(q[..., 8:15], q.new_tensor(_ORIGINS)[:, 1])
        origins = q.new_tensor(_LOWER_ORIGINS)
        # Express the point in each parent frame, waist yaw back to the base.
        for i in reversed(range(4)):
            rotation = _axis_rotation(q[..., 16 + i], _LOWER_AXES[i])
            position = origins[i] + (rotation @ position.unsqueeze(-1)).squeeze(-1)
        return position


def wipe_prior_loss(action_rad: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """Mean squared right TCP distance to n.T @ p = plane_target over real wipe frames."""
    if action_rad.ndim != 3:
        raise ValueError(f"Expected physical action chunk [batch, time, 20], got {action_rad.shape}.")
    frames = action_rad.shape[:2]
    normal = batch["plane_normal"]
    target = batch["plane_target"]
    mask = batch["stable_wipe_mask"]
    padding = batch["action_is_pad"]
    # LeRobot may collate shape-(1,) features as scalars. Never squeeze the time axis.
    if target.shape == (*frames, 1):
        target = target[..., 0]
    if mask.shape == (*frames, 1):
        mask = mask[..., 0]
    if normal.shape != (*frames, 3) or target.shape != frames or mask.shape != frames or padding.shape != frames:
        raise ValueError("Wipe plane, mask and padding must match the action horizon.")
    valid = mask.bool() & ~padding.bool()
    position = right_tcp_in_base(action_rad)
    distance = (position * normal.to(position)).sum(dim=-1) - target.to(position)
    return torch.where(valid, distance, 0.0).square().sum() / valid.sum().clamp_min(1)


def _rotation_angle(predicted: Tensor, target: Tensor) -> Tensor:
    """SO(3) geodesic angle; atan2 is differentiable at small residuals without an acos clamp."""
    rel = target.transpose(-1, -2) @ predicted
    twice_sin_axis = torch.stack(
        (rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]),
        dim=-1,
    )
    twice_cos = rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
    return torch.atan2(torch.linalg.vector_norm(twice_sin_axis, dim=-1), twice_cos)


def grasp_prior_loss(
    action_rad: Tensor,
    batch: dict[str, Tensor],
    *,
    orientation: bool,
    tangential: bool,
    axial: bool,
) -> Tensor:
    """Mean squared geometric error for real action frames in lift/transfer/lower.

    action_rad contains predicted, unnormalized 20-D actions at the same [B, T] offsets
    as the two references and the four-channel stage mask. Returns an unweighted scalar.
    """
    if action_rad.ndim != 3:
        raise ValueError(f"Expected physical action chunk [batch, time, 20], got {action_rad.shape}.")
    if not (orientation or tangential or axial):
        return action_rad.reshape(-1)[:0].sum()
    stages = batch["stable_grasp_mask"]
    padding = batch["action_is_pad"]
    target = batch["command_reference_right_in_left"]
    frames = action_rad.shape[:2]
    if stages.shape != (*frames, 4) or padding.shape != frames or target.shape != (*frames, 4, 4):
        raise ValueError("Grasp supervision stages, padding and command references must match the action horizon.")
    # Channel 0 (grasp) includes the approach and closing motion, before stable contact.
    valid = stages[..., 1:].bool().any(dim=-1) & ~padding.bool()
    with torch.autocast(device_type=action_rad.device.type, enabled=False):
        p_pred, r_pred = right_tcp_in_left(action_rad)
        target = target.to(p_pred)
        error = p_pred.new_zeros(frames)
        if tangential or axial:
            delta = p_pred - target[..., :3, 3]
            if tangential and axial:
                error = delta.square().sum(dim=-1)
            else:
                # The measured wrist-to-wrist line approximates the box-side normal in the left TCP frame.
                measured = batch["reference_right_in_left"]
                if measured.shape != target.shape:
                    raise ValueError("Measured grasp references must match the action horizon.")
                normal = F.normalize(measured[..., :3, 3].to(p_pred), dim=-1)
                axial_delta = (delta * normal).sum(dim=-1)
                if axial:
                    error = axial_delta.square()
                else:
                    tangent_delta = delta - axial_delta.unsqueeze(-1) * normal
                    error = tangent_delta.square().sum(dim=-1)
        if orientation:
            error = error + _rotation_angle(r_pred, target[..., :3, :3]).square()
        return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1)
