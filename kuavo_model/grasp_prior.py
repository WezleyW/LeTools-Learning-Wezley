"""S400062 bimanual command-space supervision. Positions in metres, joint angles in radians."""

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
        origins = joints.new_tensor(_ORIGINS)
        position = origins[0]
        rotation = _axis_rotation(joints[..., 0], _AXES[0])
        for i in range(1, 7):
            if i >= 3:  # The second and third shoulder joint origins coincide with the first.
                position = position + (rotation @ origins[i].unsqueeze(-1)).squeeze(-1)
            rotation = rotation @ _axis_rotation(joints[..., i], _AXES[i])
        position = position + (rotation @ origins[7].unsqueeze(-1)).squeeze(-1)
        left_inverse = rotation[..., 0, :, :].transpose(-1, -2)
        right_offset = position[..., 1, :] - position[..., 0, :]
        return (left_inverse @ right_offset.unsqueeze(-1)).squeeze(-1), left_inverse @ rotation[..., 1, :, :]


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
    """Mean squared geometric error for real action frames in grasp/lift/transfer/lower.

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
    valid = stages.bool().any(dim=-1) & ~padding.bool()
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
