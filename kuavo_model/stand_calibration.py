"""One-time calibration of STAND rotation lengths from the training split."""

from dataclasses import dataclass
import logging

import torch
from lerobot.configs.types import NormalizationMode

from kuavo_model.grasp_prior import (
    KEY_AXIS_LABELS, RAMP_SECONDS, _key_shaft, _right_in_left, _rotation_angle, prior_mask_key,
    stable_core_mask, unlock_axis_selection, unlock_core_masks, whole_body_fk,
)


@dataclass(frozen=True)
class OrientationLengths:
    """Metres per radian; only applied to losses containing an angle."""
    absolute: float = 1.0
    task_geometry: float = 1.0


def _core_frames(mask, margin):
    # Pad each episode separately, just like a chunk at an episode boundary.
    window = torch.nn.functional.pad(mask.reshape(1, len(mask), -1), (0, 0, margin, margin))
    padding = torch.zeros(window.shape[:2], dtype=torch.bool)
    core = stable_core_mask(window, padding, len(mask))[0]
    return core.any(-1) if core.ndim == 2 else core


def _sample_indices(data, margin, mask_key=None):
    """Equal weight per episode, with 64 evenly spaced samples (repeats for short runs)."""
    ids = data["episode_index"].flatten()
    _, counts = torch.unique_consecutive(ids, return_counts=True)
    samples = []
    start = 0
    for count in counts.tolist():
        frames = torch.arange(start, start + count)
        if mask_key is not None:
            frames = frames[_core_frames(data[mask_key][start:start + count], margin)]
        start += count
        if len(frames):
            samples.append(frames[torch.linspace(0, len(frames) - 1, 64, dtype=torch.float64).round().long()])
    if not samples:
        raise ValueError(f"No valid calibration frames for {mask_key or 'AW'} after stage trimming.")
    return torch.cat(samples)


def _energies(q, perturbations, key, axis, turn=None, axis_tcp=None):
    """Squared position and angle changes for one joint perturbation at a time."""
    pos, rot = whole_body_fk(q[:, None])
    shifted_pos, shifted_rot = whole_body_fk(q[:, None] + perturbations)
    if key in ("stable_insert_mask", "stable_seat_mask"):
        # Peg/seat permit axial translation. Turning the seated key does not.
        delta = shifted_pos[..., 1, :] - pos[..., 1, :]
        transverse = delta - (delta * axis).sum(-1, keepdim=True) * axis
        if key == "stable_seat_mask":
            delta = torch.where(turn[:, None, None], delta, transverse)
            before, after = _key_shaft(rot, axis_tcp), _key_shaft(shifted_rot, axis_tcp)
        else:
            delta = transverse
            before, after = rot[..., 1, :, 1], shifted_rot[..., 1, :, 1]
        angle = torch.atan2(torch.linalg.vector_norm(torch.linalg.cross(before, after), dim=-1),
                            (before * after).sum(-1))
    else:
        if key == "stable_grasp_mask":
            pos, rot = _right_in_left(pos, rot)
            shifted_pos, shifted_rot = _right_in_left(shifted_pos, shifted_rot)
        delta = shifted_pos - pos
        angle = _rotation_angle(shifted_rot, rot)
    return torch.stack((delta.square().sum(), angle.square().sum()))


def _estimate(data, actions, perturbations, margin, key=None):
    frames = _sample_indices(data, margin, key)
    energy = actions.new_zeros(2)
    for indices in frames.split(256):
        axis = turn = axis_tcp = None
        if key in ("stable_insert_mask", "stable_seat_mask"):
            name = "shaft_axis" if key == "stable_seat_mask" else "line_axis"
            axis = data[name][indices].double().unsqueeze(1)
            if not torch.allclose(axis.norm(dim=-1), torch.ones_like(axis[..., 0]), atol=1e-5):
                raise ValueError(f"STAND calibration requires unit {name} vectors.")
            if key == "stable_seat_mask":
                turn = data["stable_turn_mask"][indices]
                axis_tcp = data["shaft_axis_tcp"][indices].double().unsqueeze(1)
        energy += _energies(actions[indices], perturbations, key, axis, turn, axis_tcp)
    # The common frame, hand and perturbation counts cancel in the ratio.
    if not torch.isfinite(energy).all() or (energy <= 1e-24 * len(frames)).any():
        raise ValueError(f"Cannot calibrate {key or 'AW'}: degenerate translation or rotation sensitivity.")
    length = (energy[0] / energy[1]).sqrt().item()
    label = f"TGW ({key})" if key else "AW"
    logging.info("STAND %s rotation length = %.6f m/rad (%d samples)", label, length, len(frames))
    return length


@torch.no_grad()
def calibrate_lengths(dataset, options, mode):
    """Use the loaded, episode-filtered action table; never decode images or expand chunks."""
    key = prior_mask_key(dataset.meta.features) if options.task_geometry_weight > 0 else None
    geometry = key in ("stable_insert_mask", "stable_seat_mask", "stable_grasp_mask")
    if not options.absolute_weight and not geometry:
        return OrientationLengths()
    if not hasattr(dataset, "select_columns"):
        raise ValueError("STAND rotation calibration needs an offline LeRobot dataset (streaming=false).")
    columns = ["episode_index", "action"]
    if geometry:
        columns.append(key)
        if key == "stable_insert_mask":
            columns.append("line_axis")
        if key == "stable_seat_mask":
            columns.extend(("shaft_axis", "shaft_axis_tcp", "stable_turn_mask"))
            if "key_axis_mask" in dataset.meta.features:
                columns.extend(KEY_AXIS_LABELS)
    data = dataset.select_columns(columns).with_format("torch")[:]
    q = data["action"].double()
    if not len(q) or q.shape != (len(q), 20) or not torch.isfinite(q).all():
        raise ValueError("STAND calibration requires finite 20-D joint commands.")
    # Same normalized perturbation on each moving joint. Do not let excluded
    # episodes affect the scale through global dataset statistics.
    if mode == NormalizationMode.MIN_MAX:
        scale = (q.amax(0) - q.amin(0)) / 2
    elif mode == NormalizationMode.MEAN_STD:
        scale = q.std(dim=0, correction=0)
    elif mode == NormalizationMode.IDENTITY:
        scale = (q.amax(0) != q.amin(0)).double()
    else:
        raise ValueError(f"Unsupported STAND action normalization: {mode}")
    scale[[7, 15]] = 0  # grippers do not affect FK
    perturbations = torch.diag(1e-3 * scale)[scale > 1e-7]
    if not len(perturbations):
        raise ValueError("STAND calibration found no varying joints.")
    margin = round(RAMP_SECONDS * dataset.meta.fps)
    if key == "stable_seat_mask":
        # Match the two training windows without leaking across episode boundaries.
        ids = data["episode_index"].flatten()
        axes_to_check = ["shaft_axis", "shaft_axis_tcp"]
        if "key_axis_mask" in data:
            axes_to_check.extend(("insertion_axis_base", "insertion_axis_tcp"))
        for name in axes_to_check:
            axes = data[name].double()
            if axes.shape != (len(q), 3) or not torch.all((axes.norm(dim=-1) - 1.).abs() <= 1e-5):
                raise ValueError(f"TASK1 requires unit {name} vectors.")
            if ((ids[1:] == ids[:-1]) & (axes[1:] != axes[:-1]).any(-1)).any():
                raise ValueError(f"TASK1 requires constant {name} within each episode.")
        seat = data[key].bool().flatten()
        turn = data["stable_turn_mask"].bool().flatten()
        if (seat & turn).any():
            raise ValueError("TASK1 seat and turn masks cannot overlap.")
        _, counts = torch.unique_consecutive(ids, return_counts=True)
        windows = []
        for s, t in zip(seat.split(counts.tolist()), turn.split(counts.tolist())):
            pair = torch.nn.functional.pad(torch.stack((s, t)), (margin, margin))
            windows.append(unlock_core_masks(pair[:1], pair[1:], torch.zeros_like(pair[:1]), len(s)))
        core4, core5 = (torch.cat(rows, dim=1).flatten() for rows in zip(*windows))
        supervised = core4 | core5
        if "key_axis_mask" in data:
            anchor = data["insertion_anchor_m"]
            if (anchor.shape != (len(q), 3) or not torch.isfinite(anchor).all()
                    or ((ids[1:] == ids[:-1]) & (anchor[1:] != anchor[:-1]).any(-1)).any()):
                raise ValueError("TASK1 requires a constant finite insertion_anchor_m per episode.")
            mask = data["key_axis_mask"]
            selected, supervised = unlock_axis_selection(mask, core4, core5)
            insertion, shared = mask.bool().unbind(-1)
            if ((insertion & shared) | (insertion & ~seat) | (shared & ~(seat | turn))).any():
                raise ValueError("TASK1 key_axis_mask must be exclusive and aligned to the active stages.")
            # Select the same base and wrist axes as the loss, before sampling frames.
            for common, separate in (("shaft_axis", "insertion_axis_base"), ("shaft_axis_tcp", "insertion_axis_tcp")):
                data[common] = torch.where(selected[:, None], data[separate], data[common])
        data[key] = supervised
        data["stable_turn_mask"] = core5
        margin = 0  # The two masks above are already trimmed.
    return OrientationLengths(
        absolute=_estimate(data, q, perturbations, margin) if options.absolute_weight > 0 else 1.0,
        task_geometry=_estimate(data, q, perturbations, margin, key) if geometry else 1.0,
    )
