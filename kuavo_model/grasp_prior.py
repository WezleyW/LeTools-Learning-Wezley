"""S400062 command-space supervision. Positions in metres, joint angles in radians."""

import torch
from torch import Tensor


RAMP_SECONDS = 0.4  # STAND repair transition at each end of a stable segment.


def stable_core_mask(mask, padding, horizon):
    """Trim contiguous episode segments, not chunks or individual carry sub-stages."""
    grasp = mask.ndim == 3 and mask.shape[-1] == 4
    if grasp:
        stable = mask[..., 1:].bool().any(-1)  # lift + transfer + lower, not grasp
    elif mask.ndim == 3 and mask.shape[-1] == 1:
        stable = mask[..., 0].bool()
    else:
        stable = mask.bool()
    if stable.ndim != 2 or stable.shape != padding.shape:
        raise ValueError("Stage mask and its padding must have matching batch and time axes.")
    context = stable.shape[1] - horizon
    if context < 0 or context % 2:
        raise ValueError("Stage mask must have symmetric context around the action chunk.")
    real = stable & ~padding.bool()
    core = real.unfold(1, context + 1, 1).all(dim=-1)
    if grasp:
        start = context // 2
        return mask[:, start:start + horizon].bool() & core.unsqueeze(-1)
    return core


def unlock_core_masks(seat, turn, padding, horizon):
    """Effective 4- and 5-DoF windows; only the axial constraint ramps in at turn."""
    if seat.shape != turn.shape:
        raise ValueError("TASK1 needs aligned seat and turn masks.")
    active = stable_core_mask(seat.bool() | turn.bool(), padding, horizon)
    axial = stable_core_mask(turn, padding, horizon)
    return active & ~axial, axial


def unlock_axis_selection(mask: Tensor, four: Tensor, five: Tensor) -> tuple[Tensor, Tensor]:
    """Scheme D: choose one physical axis per supervised frame, not per chunk.

    The two-channel action-aligned mask is zero during the axis crossover.
    Keep the existing four-DoF constraint while the fifth ramps in.
    """
    if mask.shape != (*four.shape, 2):
        raise ValueError("key_axis_mask must have two channels per action.")
    insertion, shared = mask.bool().unbind(-1)
    return insertion & four, (insertion ^ shared) & (four | (shared & five))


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


def _pose_error(position, rotation, target_position, target_rotation, length):
    """Squared translation plus squared rotation scaled by a length in m/rad."""
    return (position - target_position).square().sum(-1) + (length * _rotation_angle(rotation, target_rotation)).square()


def _masked_mean(error: Tensor, valid: Tensor) -> Tensor:
    return torch.where(valid, error, 0.0).sum() / valid.sum().clamp_min(1)


def absolute_pose_loss(poses: tuple[Tensor, Tensor], target_rad: Tensor, padding: Tensor, *, length=1.0) -> Tensor:
    """Mean over both hands and all non-padded command frames, including transitions."""
    position, rotation = poses
    if target_rad.shape != (*padding.shape, 20) or position.shape != (*padding.shape, 2, 3):
        raise ValueError("Both TCP poses, target commands and padding must share the action horizon.")
    with torch.autocast(device_type=position.device.type, enabled=False):
        with torch.no_grad():
            target = whole_body_fk(target_rad.to(position))
        error = _pose_error(position, rotation, *target, length).mean(dim=-1)
        return _masked_mean(error, ~padding.bool())


def _key_shaft(rotation: Tensor, axis_tcp: Tensor) -> Tensor:
    """Rotate each episode's measured local shaft into base_link using the right TCP."""
    return (rotation[..., 1, :, :] @ axis_tcp.to(rotation).unsqueeze(-1)).squeeze(-1)


def _shaft_angle(shaft: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    sine = torch.linalg.vector_norm(torch.linalg.cross(shaft, target), dim=-1)
    cosine = (shaft * target).sum(-1)
    # A zero-filled padded axis must not trigger atan2(0, 0) in backward.
    return torch.atan2(sine, torch.where(valid, cosine, 1.))


def _insertion_tilt(rotation: Tensor, axis: Tensor, commands: Tensor, valid: Tensor) -> Tensor:
    """Swing angle (rad) of the right TCP's local +Y, independent of axial twist."""
    # The SVD line has no inherent sign. Repaired core commands encode the sign
    # chosen from measurements by STAND; use them only to orient the line.
    with torch.no_grad():
        reference = whole_body_fk(commands.to(axis))[1][..., 1, :, 1]
        alignment = (reference * axis).sum(-1)
        alignment = torch.where(valid, alignment, 0.).sum(dim=1, keepdim=True)
        target = torch.where(alignment.unsqueeze(-1) < 0, -axis, axis)
    shaft = rotation[..., 1, :, 1].to(axis)
    return _shaft_angle(shaft, target, valid)


def _right_tcp_loss(position: Tensor, rotation: Tensor, batch: dict[str, Tensor], mask_key: str, length: float) -> Tensor:
    """Single-arm STAND constraints in base_link."""
    frames = position.shape[:2]
    right = position[..., 1, :]
    padding = batch["action_is_pad"]

    def phase(key):
        mask = batch[key]
        if mask.shape == (*frames, 1):
            mask = mask[..., 0]
        if mask.shape != frames or padding.shape != frames:
            raise ValueError("Position mask and padding must match the action horizon.")
        return mask.bool() & ~padding.bool()

    def vector(key):
        if batch[key].shape != right.shape:
            raise ValueError(f"{key} must have one 3-vector per action.")
        return batch[key].to(position)

    valid = phase(mask_key)
    if mask_key == "stable_seat_mask":
        # Before the switch, use the insertion line through the measured centre,
        # not the press-offset turn target. Older bags have one common axis.
        turn = phase("stable_turn_mask")
        axis, local, anchor = vector("shaft_axis"), vector("shaft_axis_tcp"), vector("point_target")
        if "key_axis_mask" in batch:
            use_insertion, valid = unlock_axis_selection(batch["key_axis_mask"], valid, turn)
            choose = use_insertion.unsqueeze(-1)
            axis = torch.where(choose, vector("insertion_axis_base"), axis)
            local = torch.where(choose, vector("insertion_axis_tcp"), local)
            anchor = torch.where(choose, vector("insertion_anchor_m"), anchor)
        else:
            valid = valid | turn
        delta = right - anchor
        lateral = delta - (delta * axis).sum(-1, keepdim=True) * axis
        residual = torch.where(turn.unsqueeze(-1), delta, lateral)
        shaft = _key_shaft(rotation, local)
        tilt = _shaft_angle(shaft.to(axis), axis, valid)
        return _masked_mean(residual.square().sum(-1) + (length * tilt).square(), valid)
    elif mask_key == "stable_turn_mask":
        # Legacy TASK1 exports have no shaft direction or insertion labels.
        residual = right - vector("point_target")
    elif mask_key == "stable_insert_mask":
        # TASK2: two transverse translations and two tilt DOFs; depth and twist are free.
        axis = vector("line_axis")
        delta = right - vector("line_target")
        residual = delta - (delta * axis).sum(-1, keepdim=True) * axis
        tilt = _insertion_tilt(rotation, axis, batch["stand_command_rad"], valid)
        return _masked_mean(residual.square().sum(-1) + (length * tilt).square(), valid)
    else:
        target = batch["plane_target"]
        if target.shape == frames:
            target = target.unsqueeze(-1)
        if target.shape != (*frames, 1):
            raise ValueError("plane_target must have one scalar per action.")
        residual = (right * vector("plane_normal")).sum(-1, keepdim=True) - target.to(position)
    return _masked_mean(residual.square().sum(-1), valid)


def _grasp_loss(position: Tensor, rotation: Tensor, batch: dict[str, Tensor], length: float) -> Tensor:
    """TASK4: relative translation and orientation during lift, transfer and lower."""
    frames = position.shape[:2]
    stages = batch["stable_grasp_mask"]
    padding = batch["action_is_pad"]
    target = batch["command_reference_right_in_left"]
    if stages.shape != (*frames, 4) or padding.shape != frames or target.shape != (*frames, 4, 4):
        raise ValueError("Grasp supervision stages, padding and command references must match the action horizon.")
    valid = stages[..., 1:].bool().any(dim=-1) & ~padding.bool()
    target = target.to(position)
    error = _pose_error(*_right_in_left(position, rotation), target[..., :3, 3], target[..., :3, :3], length)
    return _masked_mean(error, valid)


PRIOR_LABELS = {
    "stable_seat_mask": {"point_target": (3,), "shaft_axis": (3,), "shaft_axis_tcp": (3,),
                         "stable_seat_mask": (1,), "stable_turn_mask": (1,)},
    "stable_turn_mask": {"point_target": (3,), "stable_turn_mask": (1,)},
    "stable_insert_mask": {"line_axis": (3,), "line_target": (3,), "stable_insert_mask": (1,)},
    "stable_wipe_mask": {"plane_normal": (3,), "plane_target": (1,), "stable_wipe_mask": (1,)},
    "stable_grasp_mask": {"command_reference_right_in_left": (4, 4), "stable_grasp_mask": (4,)},
}

KEY_AXIS_LABELS = {
    "insertion_axis_base": (3,), "insertion_axis_tcp": (3,),
    "insertion_anchor_m": (3,), "key_axis_mask": (2,),
}


def prior_mask_key(features):
    """The mask, not the dataset or run name, selects the STAND geometry."""
    keys = PRIOR_LABELS.keys() & features.keys()
    hybrid = bool(KEY_AXIS_LABELS.keys() & features.keys())
    if hybrid or "stable_seat_mask" in keys or "shaft_axis" in features or "shaft_axis_tcp" in features:
        required = PRIOR_LABELS["stable_seat_mask"]
        if hybrid:
            required = {**required, **KEY_AXIS_LABELS}
        missing = required.keys() - features.keys()
        if missing:
            raise ValueError(f"TASK1 two-phase TGW is missing {sorted(missing)}. Reconvert the repaired bags.")
        keys.remove("stable_turn_mask")  # Both phases belong to the same TASK1 prior.
    if len(keys) != 1:
        raise ValueError(f"Expected exactly one STAND mask from {list(PRIOR_LABELS)}, got {sorted(keys)}.")
    return next(iter(keys))


def task_geometry_loss(poses: tuple[Tensor, Tensor], batch: dict[str, Tensor], *, length=1.0) -> Tensor:
    position, rotation = poses
    with torch.autocast(device_type=position.device.type, enabled=False):
        key = prior_mask_key(batch)
        if key == "stable_grasp_mask":
            return _grasp_loss(position, rotation, batch, length)
        return _right_tcp_loss(position, rotation, batch, key, length)


def relative_pose_prior_loss(action_rad: Tensor, batch: dict[str, Tensor], *, length=1.0) -> Tensor:
    """Standalone geometry term for callers without a shared FK result."""
    return task_geometry_loss(whole_body_fk(action_rad), batch, length=length)
