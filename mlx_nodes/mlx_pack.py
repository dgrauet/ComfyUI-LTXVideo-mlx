"""Model-generation helpers (LTX-2.3 vs LTX-2.5 packs) shared by the MLX nodes.

The nodes reimplement the ltx-2-mlx pipelines layer, so every place where
upstream branches on the pack generation has to be mirrored here. Keeping
those branches in one module makes the next ltx-2-mlx bump a single review.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_DISTILLED_LORA_CANDIDATES_25 = ("ltx-2.5-22b-distilled-lora-450-bf16.safetensors",)
_DISTILLED_LORA_CANDIDATES_23 = (
    "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
    "ltx-2.3-22b-distilled-lora-384.safetensors",
)
DISTILLED_LORA_AUTO = "auto"


def is_ltx25(model_dir: Path) -> bool:
    """Whether ``model_dir`` holds an LTX-2.5 weight pack."""
    from ltx_pipelines_mlx.utils.generation import is_ltx25_pack

    return is_ltx25_pack(model_dir)


def default_image_crf(model_dir: Path) -> int:
    """H.264 CRF image conditionings are re-compressed at for this pack (33 on 2.3, 18 on 2.5)."""
    from ltx_pipelines_mlx.utils.blocks import ImageConditioner

    return ImageConditioner(model_dir).default_image_crf


def load_upsampler(model_dir: Path):
    """Load the x2 spatial latent upsampler shipped with the pack.

    Raises:
        FileNotFoundError: when the pack has no upsampler weights. A randomly
            initialised upsampler decodes into a periodic mosaic with no other
            error, so a missing file must fail loud.
    """
    from ltx_pipelines_mlx.utils.blocks import VideoUpsampler

    names = ["spatial_upscaler_x2_v1_1"]
    if is_ltx25(model_dir):
        names.insert(0, "spatial_upscaler_x2_v1_0")
    for name in names:
        if (model_dir / f"{name}.safetensors").exists():
            return VideoUpsampler(model_dir, name=name).load()
    raise FileNotFoundError(
        f"Spatial upsampler weights not found in {model_dir} "
        f"(looked for {', '.join(f'{n}.safetensors' for n in names)})."
    )


def resolve_distilled_lora(model_dir: Path, name: str) -> Path:
    """Resolve the stage-2 distilled LoRA file for this pack.

    ``name`` is used as-is when the file exists. ``"auto"``, or a stock
    ``ltx-2.x-...`` filename that belongs to the other model generation (a
    workflow saved for a 2.3 pack and pointed at a 2.5 pack), resolves to the
    LoRA this pack ships.

    Raises:
        FileNotFoundError: when no usable distilled LoRA is present. Skipping
            the fusion would run stage 2 on the dev weights with a distilled
            schedule and silently degrade the output.
    """
    candidates = _DISTILLED_LORA_CANDIDATES_25 if is_ltx25(model_dir) else _DISTILLED_LORA_CANDIDATES_23
    if name and name != DISTILLED_LORA_AUTO:
        path = model_dir / name
        if path.exists():
            return path
        if not name.startswith("ltx-2."):
            raise FileNotFoundError(f"Distilled LoRA not found: {path}")
        logger.warning("Distilled LoRA %s is not in %s; using the pack's own distilled LoRA.", name, model_dir)
    for candidate in candidates:
        path = model_dir / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No distilled LoRA found in {model_dir} (looked for {', '.join(candidates)}). "
        "The two-stage samplers need it for stage 2."
    )


def distilled_sigmas(model_dir: Path, steps: int) -> list[float]:
    """Stage-1 distilled sigma schedule for this pack, shortened to ``steps`` steps.

    The shortened schedule always keeps the terminal 0.0, so a reduced step
    count still returns a fully denoised latent.
    """
    from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, LTX_2_5_DISTILLED_SIGMAS, shorten_schedule

    table = LTX_2_5_DISTILLED_SIGMAS if is_ltx25(model_dir) else DISTILLED_SIGMAS
    return shorten_schedule(table, steps, keep="start")


def stage2_sigmas(steps: int) -> list[float]:
    """Stage-2 refinement sigma schedule (same table on both generations), shortened to ``steps`` steps."""
    from ltx_pipelines_mlx.scheduler import STAGE_2_SIGMAS, shorten_schedule

    return shorten_schedule(STAGE_2_SIGMAS, steps, keep="tail")


def run_distilled_stage(
    model_dir: Path,
    *,
    seed: int,
    model,
    video_state,
    audio_state,
    video_text_embeds,
    audio_text_embeds,
    sigmas: list[float],
):
    """Run the unguided distilled stage 1 with the sampler the pack was trained for.

    LTX-2.5 distilled checkpoints are trained for the ancestral (SDE) Euler
    sampler; 2.3 checkpoints keep the deterministic Euler loop. Mirrors
    upstream ``DistilledPipeline._run_denoise_loop``.
    """
    if not is_ltx25(model_dir):
        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        return denoise_loop(
            model=model,
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_text_embeds,
            audio_text_embeds=audio_text_embeds,
            sigmas=sigmas,
        )

    from ltx_core_mlx.components.diffusion_steps import EulerAncestralDiffusionStep
    from ltx_pipelines_mlx.distilled import ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE
    from ltx_pipelines_mlx.utils.samplers import euler_ancestral_denoising_loop

    return euler_ancestral_denoising_loop(
        transformer=model,
        video_state=video_state,
        audio_state=audio_state,
        video_text_embeds=video_text_embeds,
        audio_text_embeds=audio_text_embeds,
        sigmas=sigmas,
        stepper=EulerAncestralDiffusionStep(eta=ANCESTRAL_ETA, s_noise=ANCESTRAL_S_NOISE),
        noise_seed=seed + ANCESTRAL_NOISE_SEED_OFFSET,
    )


def check_teacache_supported(model_dir: Path, enable_teacache: bool) -> None:
    """Reject TeaCache on LTX-2.5 packs: its coefficients are calibrated on LTX-2.3 only."""
    if enable_teacache and is_ltx25(model_dir):
        raise ValueError(
            "TeaCache is not calibrated for LTX-2.5 packs (the coefficients were fitted on "
            "LTX-2.3). Disable enable_teacache on the sampler for this model."
        )
