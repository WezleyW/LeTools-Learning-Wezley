"""LeTools ACT/DP training with optional STAND geometry on joint commands."""

from dataclasses import dataclass
from functools import wraps
import json
import logging
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.datasets import factory as dataset_factory
from lerobot.processor import NormalizerProcessorStep
from lerobot.scripts import lerobot_train as trainer
from lerobot.types import TransitionKey
from lerobot.utils.import_utils import register_third_party_plugins

from kuavo_model.grasp_prior import (
    KEY_AXIS_LABELS, PRIOR_LABELS, RAMP_SECONDS, absolute_pose_loss, prior_mask_key, stable_core_mask,
    task_geometry_loss, unlock_core_masks, whole_body_fk,
)
from kuavo_model.stand_calibration import OrientationLengths, calibrate_lengths


@dataclass
class StandExtraLossConfig:
    absolute_weight: float = 0.1
    task_geometry_weight: float = 0.1

    def __post_init__(self):
        for name in ("absolute_weight", "task_geometry_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"STAND_extra_loss.{name} must be finite and nonnegative.")


@dataclass
class RelativePosePriorConfig:
    """Existing diffusion.yaml interface, not used for new ACT runs."""
    enable: bool = False
    weight: float = 0.1

    def __post_init__(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("relative_pose_prior.weight must be finite and nonnegative.")


@dataclass
class GraspTrainConfig(TrainPipelineConfig):
    # Missing sections (e.g. a standard LeRobot checkpoint) do not enable extra losses.
    STAND_extra_loss: StandExtraLossConfig | None = None
    relative_pose_prior: RelativePosePriorConfig | None = None

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        path = Path(pretrained_name_or_path)
        if path.is_dir():
            path = path / "train_config.json"
        if path.name == "train_config.json" and path.is_file():
            data = json.loads(path.read_text())
            if any(data.get(k) for k in ("grasp_prior", "wipe_prior", "execution_prior")) or (
                data.get("relative_pose_prior") and data["policy"]["type"] == "act"
            ):
                migrate_checkpoint_prior(data)
                # Leave the original checkpoint and CLI config_path intact for resume.
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as tmp:
                    json.dump(data, tmp)
                    tmp.flush()
                    return super().from_pretrained(tmp.name, **kwargs)
        return super().from_pretrained(pretrained_name_or_path, **kwargs)


def migrate_checkpoint_prior(data):
    if data.pop("execution_prior", {}).get("enabled"):
        raise ValueError("Cannot resume a checkpoint with a removed execution head. Start a new run using policy.pretrained_path.")
    grasp = data.pop("grasp_prior", {})
    wipe = data.pop("wipe_prior", {})
    previous = data.pop("relative_pose_prior", None) or {}
    active = [p for p in (grasp, wipe) if p.get("enabled") and p.get("weight", 0.1) > 0]
    if previous.get("enable") and previous.get("weight", 0.1) > 0:
        active.append(previous)
    if data.get("STAND_extra_loss") is not None or len(active) > 1:
        raise ValueError("Conflicting STAND priors in legacy checkpoint.")
    if active and active[0] is grasp:
        if not all(grasp.get(k, True) for k in ("orientation", "tangential_position", "axial_distance")):
            raise ValueError("Cannot resume a partial TASK4 prior as a full relative pose loss.")
    weight = active[0].get("weight", 0.1) if active else 0.0
    if data["policy"]["type"] == "diffusion":
        data["relative_pose_prior"] = {"enable": bool(active), "weight": weight}
    else:
        data["STAND_extra_loss"] = {"absolute_weight": 0.0, "task_geometry_weight": weight}


def prior_labels(features):
    labels = PRIOR_LABELS[prior_mask_key(features)]
    return {**labels, **KEY_AXIS_LABELS} if "key_axis_mask" in features else labels


def validate_actions(meta):
    action = meta.features["action"]
    names = action.get("names")
    if isinstance(names, dict):
        names = names.get("action_names")
    expected = [f"zarm_{side}{i}_link" for side in ("l", "r") for i in range(1, 8)]
    if tuple(action["shape"]) != (20,) or not names or list(names[:7]) + list(names[8:15]) != expected:
        raise ValueError("FK requires the S400062 20-D absolute joint action with left/right arms at 0:7 and 8:15.")
    if list(names[16:20]) != [f"wheel_lower_joint_{i}" for i in range(4)]:
        raise ValueError("Whole-body FK requires the four Kuavo 5W lower-body joints at action indices 16:20.")


def prior_timestamps(meta, offsets):
    """Fetch episode context only for stage masks, never for action/pose labels."""
    validate_actions(meta)
    labels = prior_labels(meta.features)
    for key, shape in labels.items():
        if key not in meta.features or tuple(meta.features[key]["shape"]) != shape:
            raise ValueError(f"Geometric prior needs dataset feature {key!r} with shape {shape}. Check dataset.root.")
    if "stable_grasp_mask" in labels:
        if list(meta.features["stable_grasp_mask"].get("names") or ()) != ["grasp", "lift", "transfer", "lower"]:
            raise ValueError("stable_grasp_mask must use the order grasp, lift, transfer, lower.")
    if "key_axis_mask" in labels:
        names = meta.features["key_axis_mask"].get("names")
        if names is not None and list(names) != ["insertion", "shared"]:
            raise ValueError("key_axis_mask must use the order insertion, shared.")
    times = offsets["action"]
    windows = {**offsets, **{k: times for k in labels}}
    if prior_mask_key(labels) == "stable_turn_mask":
        logging.warning("Legacy TASK1 labels: turn position only. Reconvert with shaft_axis, shaft_axis_tcp "
                        "and stable_seat_mask for 4/5-DoF TGW.")
    margin = round(RAMP_SECONDS * meta.fps)
    start = round(times[0] * meta.fps)
    for key in labels:
        if key.endswith("_mask") and key != "key_axis_mask":
            windows[key] = [i / meta.fps for i in range(start - margin, start + len(times) + margin)]
    return windows


def clean_diffusion_action(model, noisy, timesteps, prediction):
    """Reconstruct the deployed scheduler's normalized clean sample from this training pass."""
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        clean = prediction.float()
        schedule = model.noise_scheduler
        if schedule.config.prediction_type == "epsilon":
            a = schedule.alphas_cumprod.to(device=prediction.device, dtype=torch.float32)[timesteps, None, None]
            clean = (noisy.float() - (1 - a).sqrt() * clean) / a.sqrt()
        elif schedule.config.prediction_type != "sample":
            raise ValueError(f"Unsupported diffusion prediction type: {schedule.config.prediction_type}")
        if schedule.config.clip_sample:
            clean = clean.clamp(-schedule.config.clip_sample_range, schedule.config.clip_sample_range)
        return clean


def attach_training_loss(policy, options, unnormalize, lengths=OrientationLengths()):
    """Reuse the same ACT sample or DP noise draw as the imitation loss."""
    base_forward = policy.forward
    act = policy.config.type == "act"
    prediction_layer = policy.model if act else policy.diffusion.unet

    @wraps(base_forward)
    def forward(batch, *args, **kwargs):
        actions = None

        def observe_prediction(module, inputs, output):
            nonlocal actions
            actions = output[0] if act else clean_diffusion_action(policy.diffusion, inputs[0], inputs[1], output)

        with prediction_layer.register_forward_hook(observe_prediction):
            loss, metrics = base_forward(batch, *args, **kwargs)
        if actions is None:
            raise RuntimeError("The policy forward did not produce an action for STAND.")
        metrics = dict(metrics or {})
        poses = whole_body_fk(unnormalize(actions.float()))
        if options.absolute_weight > 0:
            absolute = absolute_pose_loss(
                poses, batch["stand_command_rad"], batch["action_is_pad"], length=lengths.absolute
            )
            loss = loss + options.absolute_weight * absolute
            metrics["absolute_pose_loss"] = absolute.detach().item()
        if options.task_geometry_weight > 0:
            geometry = task_geometry_loss(poses, batch, length=lengths.task_geometry)
            loss = loss + options.task_geometry_weight * geometry
            metrics["task_geometry_loss" if act else "relative_pose_prior_loss"] = geometry.detach().item()
        return loss, metrics

    policy.forward = forward


@parser.wrap()
def train(cfg: GraspTrainConfig):
    run = trainer.train.__wrapped__
    options = cfg.STAND_extra_loss
    if cfg.relative_pose_prior is not None:
        if cfg.policy.type != "diffusion" or options is not None:
            raise ValueError("Use STAND_extra_loss for ACT; relative_pose_prior is for diffusion.yaml only.")
        dp = cfg.relative_pose_prior
        options = StandExtraLossConfig(0.0, dp.weight if dp.enable else 0.0)
    if options is None or (options.absolute_weight == 0 and options.task_geometry_weight == 0):
        return run(cfg)

    resolve = dataset_factory.resolve_delta_timestamps
    make_dataset = trainer.make_dataset
    make_policy = trainer.make_policy
    make_processors = trainer.make_pre_post_processors
    dataset = base = None

    def load_dataset(*args, **kwargs):
        nonlocal dataset
        dataset = make_dataset(*args, **kwargs)
        return dataset

    def create_policy(*args, **kwargs):
        nonlocal base
        policy = make_policy(*args, **kwargs)
        base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
        return policy

    def resolve_windows(policy_cfg, meta):
        offsets = resolve(policy_cfg, meta)
        if options.task_geometry_weight > 0:
            return prior_timestamps(meta, offsets)
        validate_actions(meta)
        return offsets

    def prepare_processors(*args, **kwargs):
        pre, post = make_processors(*args, **kwargs)
        normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
        mode = normalizer.norm_map.get(FeatureType.ACTION, NormalizationMode.IDENTITY)
        if mode != NormalizationMode.IDENTITY and "action" not in normalizer._tensor_stats:
            raise ValueError("Missing action normalization statistics for FK.")
        # LeRobot builds the dataset and model before the processors and optimizer.
        # Each rank sees the same unsharded split; never estimate from a minibatch.
        lengths = calibrate_lengths(dataset, options, mode)

        def unnormalize(action):
            return normalizer._normalize_action(action, inverse=True)

        attach_training_loss(base, options, unnormalize, lengths)
        convert = pre.to_transition

        def with_labels(raw):
            transition = convert(raw)
            if "action" not in raw:  # Observation-only calls during evaluation.
                return transition
            labels = transition[TransitionKey.COMPLEMENTARY_DATA]
            if options.absolute_weight > 0 or (options.task_geometry_weight > 0 and "stable_insert_mask" in raw):
                # TASK2 also needs the unnormalized command to orient its unsigned fitted line.
                labels["stand_command_rad"] = raw["action"]
            if options.task_geometry_weight > 0:
                labels.update({k: raw[k] for k in prior_labels(raw)})
                key = prior_mask_key(raw)
                horizon = raw["action"].shape[1]
                if key == "stable_seat_mask":
                    pad = raw["stable_seat_mask_is_pad"] | raw["stable_turn_mask_is_pad"]
                    labels[key], labels["stable_turn_mask"] = unlock_core_masks(
                        raw[key], raw["stable_turn_mask"], pad, horizon
                    )
                    labels["stable_turn_mask_is_pad"] = raw["action_is_pad"]
                else:
                    labels[key] = stable_core_mask(raw[key], raw[key + "_is_pad"], horizon)
                labels[key + "_is_pad"] = raw["action_is_pad"]
            return transition

        pre.to_transition = with_labels
        return pre, post

    with (
        patch.object(dataset_factory, "resolve_delta_timestamps", resolve_windows),
        patch.object(trainer, "make_dataset", load_dataset),
        patch.object(trainer, "make_pre_post_processors", prepare_processors),
        patch.object(trainer, "make_policy", create_policy),
    ):
        return run(cfg)


if __name__ == "__main__":
    register_third_party_plugins()
    train()
