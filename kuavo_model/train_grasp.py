"""LeTools ACT/DP training with optional offline Kuavo grasp or wipe supervision."""

from dataclasses import dataclass, field
from functools import wraps
import math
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

from kuavo_model.grasp_prior import grasp_prior_loss, wipe_prior_loss


# STAND_erase_blackboard blends the correction in and out over 0.4 s per side.
WIPE_RAMP_S = 0.4


@dataclass
class GraspPriorConfig:
    enabled: bool = False
    orientation: bool = True
    tangential_position: bool = True
    axial_distance: bool = True
    weight: float = 0.1

    def __post_init__(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("grasp_prior.weight must be finite and nonnegative.")

    @property
    def active(self):
        components = self.orientation or self.tangential_position or self.axial_distance
        return self.enabled and self.weight > 0 and components

    @property
    def label_shapes(self):
        labels = {"command_reference_right_in_left": (4, 4), "stable_grasp_mask": (4,)}
        if self.tangential_position != self.axial_distance:
            labels["reference_right_in_left"] = (4, 4)
        return labels


@dataclass
class WipePriorConfig:
    enabled: bool = False
    weight: float = 0.1

    def __post_init__(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("wipe_prior.weight must be finite and nonnegative.")

    @property
    def active(self):
        return self.enabled and self.weight > 0

    @property
    def label_shapes(self):
        return {"plane_normal": (3,), "plane_target": (1,), "stable_wipe_mask": (1,)}


@dataclass
class GraspTrainConfig(TrainPipelineConfig):
    grasp_prior: GraspPriorConfig = field(default_factory=GraspPriorConfig)
    wipe_prior: WipePriorConfig = field(default_factory=WipePriorConfig)


def prior_timestamps(options, meta, offsets):
    """Align labels with ACT/DP actions and read episode context for the wipe mask."""
    for key, shape in options.label_shapes.items():
        if key not in meta.features or tuple(meta.features[key]["shape"]) != shape:
            raise ValueError(f"Geometric prior needs dataset feature {key!r} with shape {shape}. Check dataset.root.")
    if isinstance(options, GraspPriorConfig):
        if list(meta.features["stable_grasp_mask"].get("names") or ()) != ["grasp", "lift", "transfer", "lower"]:
            raise ValueError("stable_grasp_mask must use the order grasp, lift, transfer, lower.")
    action = meta.features["action"]
    names = action.get("names")
    if isinstance(names, dict):
        names = names.get("action_names")
    expected = [f"zarm_{side}{i}_link" for side in ("l", "r") for i in range(1, 8)]
    if tuple(action["shape"]) != (20,) or not names or list(names[:7]) + list(names[8:15]) != expected:
        raise ValueError("FK requires the S400062 20-D absolute joint action with left/right arms at 0:7 and 8:15.")
    if isinstance(options, WipePriorConfig) and list(names[16:20]) != [f"wheel_lower_joint_{i}" for i in range(4)]:
        raise ValueError("Wipe FK requires the four Kuavo 5W lower-body joints at action indices 16:20.")
    times = offsets["action"]
    windows = {**offsets, **{k: times for k in options.label_shapes}}
    if isinstance(options, WipePriorConfig):
        # ACT and DP both use consecutive frames, but DP may start before time zero.
        margin = round(WIPE_RAMP_S * meta.fps)
        start = round(times[0] * meta.fps)
        windows["stable_wipe_mask"] = [
            i / meta.fps for i in range(start - margin, start + len(times) + margin)
        ]
    return windows


def wipe_core_mask(mask, padding, horizon):
    """Keep only frames whose full +/- ramp window is a real, uninterrupted wipe."""
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.ndim != 2 or mask.shape != padding.shape:
        raise ValueError("Wipe mask and its padding must have matching batch and time axes.")
    context = mask.shape[1] - horizon
    if context < 0 or context % 2:
        raise ValueError("Wipe mask must have symmetric context around the action chunk.")
    # LeRobot replicates boundary frames when a query falls outside the episode.
    real_wipe = mask.bool() & ~padding.bool()
    return real_wipe.unfold(1, context + 1, 1).all(dim=-1)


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


def attach_training_loss(policy, options, unnormalize):
    """Keep upstream imitation loss, using the exact forward pass that produced it (also under DDP).

    The inner forward hook observes the differentiable prediction only during this training call.
    No second VAE draw, diffusion timestep or noise sample is taken. Deployment uses the normal policy.
    """
    base_forward = policy.forward
    act = policy.config.type == "act"
    prediction_layer = policy.model if act else policy.diffusion.unet
    wipe = isinstance(options, WipePriorConfig)
    metric = "wipe_prior_loss" if wipe else "grasp_prior_loss"

    @wraps(base_forward)
    def forward(batch, *args, **kwargs):
        prior = None

        def observe_prediction(module, inputs, output):
            nonlocal prior
            actions = output[0] if act else clean_diffusion_action(policy.diffusion, inputs[0], inputs[1], output)
            physical = unnormalize(actions.float())
            if wipe:
                prior = wipe_prior_loss(physical, batch)
            else:
                prior = grasp_prior_loss(
                    physical, batch, orientation=options.orientation,
                    tangential=options.tangential_position, axial=options.axial_distance,
                )

        with prediction_layer.register_forward_hook(observe_prediction):
            base, metrics = base_forward(batch, *args, **kwargs)
        if prior is None:
            raise RuntimeError(f"The policy forward did not produce an action for {metric}.")
        return base + options.weight * prior, {**(metrics or {}), metric: prior.detach().item()}

    policy.forward = forward


@parser.wrap()
def train(cfg: GraspTrainConfig):
    # This entry point has already parsed the extended training config. The policy/checkpoint
    # format and inference processors remain the standard LeRobot ones.
    run = trainer.train.__wrapped__
    if cfg.grasp_prior.active and cfg.wipe_prior.active:
        raise ValueError("Enable only one of grasp_prior and wipe_prior for a dataset.")
    options = cfg.wipe_prior if cfg.wipe_prior.active else cfg.grasp_prior
    if not options.active:
        return run(cfg)

    resolve = dataset_factory.resolve_delta_timestamps
    make_policy = trainer.make_policy
    make_processors = trainer.make_pre_post_processors
    normalizer = None

    def resolve_windows(policy_cfg, meta):
        return prior_timestamps(options, meta, resolve(policy_cfg, meta))

    def prepare_processors(*args, **kwargs):
        nonlocal normalizer
        pre, post = make_processors(*args, **kwargs)
        normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
        mode = normalizer.norm_map.get(FeatureType.ACTION, NormalizationMode.IDENTITY)
        if mode != NormalizationMode.IDENTITY and "action" not in normalizer._tensor_stats:
            raise ValueError("Missing action normalization statistics for FK.")
        convert = pre.to_transition

        def with_labels(raw):
            transition = convert(raw)
            # Evaluation during training also calls 'pre' with observation-only batches.
            if "action" in raw:
                labels = transition[TransitionKey.COMPLEMENTARY_DATA]
                labels.update({k: raw[k] for k in options.label_shapes})
                if isinstance(options, WipePriorConfig):
                    labels["stable_wipe_mask"] = wipe_core_mask(
                        raw["stable_wipe_mask"], raw["stable_wipe_mask_is_pad"], raw["action"].shape[1]
                    )
                    labels["stable_wipe_mask_is_pad"] = raw["action_is_pad"]
            return transition

        pre.to_transition = with_labels
        return pre, post

    def unnormalize(action):
        return normalizer._normalize_action(action, inverse=True)

    def create_policy(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
        attach_training_loss(base, options, unnormalize)
        return policy

    # Adapt only training factories in this process; reuse upstream loading, optimizer,
    # checkpoint, resume, and Accelerate implementations.
    with (
        patch.object(dataset_factory, "resolve_delta_timestamps", resolve_windows),
        patch.object(trainer, "make_pre_post_processors", prepare_processors),
        patch.object(trainer, "make_policy", create_policy),
    ):
        return run(cfg)


if __name__ == "__main__":
    register_third_party_plugins()
    train()
