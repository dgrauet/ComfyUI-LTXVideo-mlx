"""MLX sampling nodes for LTX-2 video generation on Apple Silicon."""

from __future__ import annotations

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


def _materialize(*arrays):
    """Force MLX to materialize lazy computation graph.

    mx.eval() triggers MLX graph evaluation (similar to tf.Session.run()),
    this is NOT Python's eval() builtin.
    """
    mx.eval(*arrays)  # noqa: S307 - MLX graph evaluation, not Python eval


def _load_dev_transformer(model_dir, dev_transformer: str):
    """Load the dev (non-distilled) transformer the guided samplers run on.

    The config comes from the checkpoint so av_ca_timestep_scale_multiplier is
    1000 (not the dataclass default 1), which mis-weights audio cross-modal
    gating otherwise. See ltx-2-mlx#37/#39.

    Raises:
        FileNotFoundError: when the pack has no dev transformer. CFG guidance
            on the distilled weights runs but degrades the output.
    """
    from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.utils.weights import apply_quantization, load_split_safetensors

    dev_path = model_dir / dev_transformer
    if not dev_path.exists():
        raise FileNotFoundError(
            f"Dev transformer not found: {dev_path}. The guided samplers need the dev model for CFG guidance."
        )
    dit = LTXModel(LTXModelConfig.from_checkpoint_dir(model_dir))
    weights = load_split_safetensors(dev_path, prefix="transformer.")
    apply_quantization(dit, weights)
    dit.load_weights(list(weights.items()))
    # Keep no second reference to the weights: a lingering dict would pin a
    # copy that a later LoRA fusion is meant to replace.
    del weights
    aggressive_cleanup()
    return dit


def _encode_source_audio(model_dir, audio: dict, num_frames: int, frame_rate: float = 24.0):
    """Encode a ComfyUI AUDIO dict into ``(1, T, 128)`` audio tokens covering ``num_frames``.

    Mirrors upstream ``encode_source_audio_latent``: stereo, 16 kHz, cut to the
    clip duration. The result is padded with zeros or cut to exactly the audio
    token count of a ``num_frames`` clip, so it lines up with the video tokens.
    """
    import torchaudio.functional as AF

    from ltx_core_mlx.components.patchifiers import AudioPatchifier
    from ltx_core_mlx.model.audio_vae import encode_audio
    from ltx_core_mlx.utils.positions import compute_audio_token_count
    from ltx_pipelines_mlx.utils.blocks import AudioConditioner

    target_sr = 16000
    waveform = audio["waveform"][0].float().cpu()  # (channels, samples)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    waveform = waveform[:2]
    sample_rate = int(audio["sample_rate"])
    if sample_rate != target_sr:
        waveform = AF.resample(waveform, sample_rate, target_sr)
    waveform = waveform[:, : round(num_frames / frame_rate * target_sr)]

    def _encode(encoder, processor):
        latent = encode_audio(mx.array(waveform.numpy())[None], target_sr, encoder, processor)
        _materialize(latent)
        return latent

    latent = AudioConditioner(model_dir)(_encode, free_after=True)
    tokens, _ = AudioPatchifier().patchify(latent.astype(mx.bfloat16))

    target_T = compute_audio_token_count(num_frames, frame_rate=frame_rate)
    if tokens.shape[1] < target_T:
        pad = mx.zeros((1, target_T - tokens.shape[1], tokens.shape[2]), dtype=tokens.dtype)
        tokens = mx.concatenate([tokens, pad], axis=1)
    return tokens[:, :target_T]


class LTXVMLXBaseSampler:
    """Text-to-Video and Image-to-Video sampling using MLX on Apple Silicon."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LTXV_MLX_MODEL",),
                "conditioning": ("LTXV_MLX_CONDITIONING",),
                "vae": ("LTXV_MLX_VAE",),
                "width": ("INT", {"default": 704, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 32}),
                "num_frames": ("INT", {"default": 97, "min": 1, "max": 257, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
            },
            "optional": {
                "image": ("IMAGE",),
                "guider_config": ("LTXV_MLX_GUIDER_CONFIG",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "sample"
    CATEGORY = "Lightricks/MLX"

    def sample(
        self,
        model: dict,
        conditioning: dict,
        vae: dict,
        width: int = 704,
        height: int = 480,
        num_frames: int = 97,
        seed: int = 42,
        steps: int = 8,
        image=None,
        guider_config: dict | None = None,
    ):
        from ltx_core_mlx.components.patchifiers import (
            AudioPatchifier,
            VideoLatentPatchifier,
            compute_video_latent_shape,
        )
        from ltx_core_mlx.conditioning.types.latent_cond import (
            VideoConditionByLatentIndex,
            apply_conditioning,
            create_initial_state,
        )
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.positions import (
            compute_audio_positions,
            compute_audio_token_count,
            compute_video_positions,
        )

        from .mlx_pack import default_image_crf, distilled_sigmas, run_distilled_stage
        from .mlx_utils import mx_audio_to_torch, mx_video_frames_to_torch

        model_dir = model.model_dir
        video_embeds = conditioning["video_embeds"]
        audio_embeds = conditioning["audio_embeds"]
        neg_video_embeds = conditioning.get("neg_video_embeds")
        neg_audio_embeds = conditioning.get("neg_audio_embeds")

        video_patchifier = VideoLatentPatchifier()
        audio_patchifier = AudioPatchifier()

        # Compute latent shapes
        F, H, W = compute_video_latent_shape(num_frames, height, width)
        video_shape = (1, F * H * W, 128)
        audio_T = compute_audio_token_count(num_frames)
        audio_shape = (1, audio_T, 128)

        # Compute RoPE positions
        video_positions = compute_video_positions(F, H, W)
        audio_positions = compute_audio_positions(audio_T)

        # Create initial noise state
        # tokens_per_frame marks the first latent frame as a single-pixel-frame
        # token (keyframes_mask), which LTX-2.5 embeds; 2.3 models ignore it.
        video_state = create_initial_state(video_shape, seed, positions=video_positions, tokens_per_frame=H * W)
        audio_state = create_initial_state(audio_shape, seed + 1, positions=audio_positions)

        # Image-to-Video conditioning (needs VAE encoder)
        if image is not None:
            from ltx_core_mlx.utils.image import prepare_image_for_encoding

            from .mlx_utils import torch_image_to_pil

            vae.load_encoder()
            pil_image = torch_image_to_pil(image)
            img_tensor = prepare_image_for_encoding(pil_image, height, width, crf=default_image_crf(model_dir))
            ref_latent = vae.encoder.encode(img_tensor[:, :, None, :, :])
            _materialize(ref_latent)
            vae.unload_encoder()

            ref_tokens = ref_latent.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
            condition = VideoConditionByLatentIndex(frame_indices=[0], clean_latent=ref_tokens)
            video_state = apply_conditioning(video_state, [condition], (F, H, W))

        # --- Load transformer (after text encoder is freed by ComfyUI GC) ---
        model.load()
        dit = model.transformer

        # Sigma schedule
        sigmas = distilled_sigmas(model_dir, steps)

        # Build model
        x0_model = X0Model(dit)

        # Choose sampling path based on guidance config
        if guider_config is not None and neg_video_embeds is not None:
            from ltx_core_mlx.components.guiders import create_multimodal_guider_factory
            from ltx_pipelines_mlx.scheduler import ltx2_schedule
            from ltx_pipelines_mlx.utils.samplers import guided_denoise_loop

            # Use dynamic schedule for guided sampling
            num_tokens = F * H * W
            sigmas = ltx2_schedule(steps, num_tokens=num_tokens)

            video_factory = create_multimodal_guider_factory(
                guider_config["video_params"],
                negative_context=neg_video_embeds,
            )
            audio_factory = create_multimodal_guider_factory(
                guider_config["audio_params"],
                negative_context=neg_audio_embeds,
            )

            output = guided_denoise_loop(
                model=x0_model,
                video_state=video_state,
                audio_state=audio_state,
                video_text_embeds=video_embeds,
                audio_text_embeds=audio_embeds,
                video_guider_factory=video_factory,
                audio_guider_factory=audio_factory,
                sigmas=sigmas,
            )
        else:
            # Deterministic Euler on LTX-2.3, ancestral (SDE) Euler on LTX-2.5.
            output = run_distilled_stage(
                model_dir,
                seed=seed,
                model=x0_model,
                video_state=video_state,
                audio_state=audio_state,
                video_text_embeds=video_embeds,
                audio_text_embeds=audio_embeds,
                sigmas=sigmas,
            )

        # Free transformer before loading VAE decoders
        model.unload()

        # Unpatchify
        video_latent = video_patchifier.unpatchify(output.video_latent, (F, H, W))
        audio_latent = audio_patchifier.unpatchify(output.audio_latent)

        # Load and decode
        vae.load_decoders()

        video_frames = vae.decoder.decode(video_latent)
        _materialize(video_frames)
        aggressive_cleanup()

        mel = vae.audio_decoder.decode(audio_latent)
        waveform = vae.vocoder(mel)
        _materialize(waveform)
        aggressive_cleanup()

        # Convert to ComfyUI formats
        video_torch = mx_video_frames_to_torch(video_frames)
        audio_torch = mx_audio_to_torch(waveform, sample_rate=48000)

        return (video_torch, audio_torch)


def _run_two_stage_pipeline(
    *,
    hq: bool,
    model: dict,
    conditioning: dict,
    vae,
    width: int,
    height: int,
    num_frames: int,
    seed: int,
    stage1_steps: int,
    stage2_steps: int,
    image,
    guider_config: dict | None,
    dev_transformer: str,
    distilled_lora: str,
    distilled_lora_strength: float,
    enable_teacache: bool,
    teacache_thresh: float | None,
):
    """Shared body for two-stage MLX sampling.

    When ``hq=True``, stage 1 uses ``res2s_denoise_loop`` (second-order
    res_2s sampler) with ``LTX2_HQ_TEACACHE_COEFFICIENTS``; otherwise
    stage 1 uses ``guided_denoise_loop`` (Euler) with
    ``LTX2_TEACACHE_COEFFICIENTS``. Stage 2 (distilled-LoRA refine) is
    identical in both modes.
    """

    from ltx_core_mlx.components.guiders import (
        MultiModalGuiderParams,
        create_multimodal_guider_factory,
    )
    from ltx_core_mlx.components.patchifiers import (
        AudioPatchifier,
        VideoLatentPatchifier,
        compute_video_latent_shape,
    )
    from ltx_core_mlx.conditioning.mask_utils import first_frame_keyframes_mask
    from ltx_core_mlx.conditioning.types.latent_cond import (
        LatentState,
        VideoConditionByLatentIndex,
        apply_conditioning,
        create_initial_state,
        noise_latent_state,
    )
    from ltx_core_mlx.loader.fuse_loras import apply_loras
    from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict
    from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_core_mlx.model.transformer.model import X0Model
    from ltx_core_mlx.utils.image import prepare_image_for_encoding
    from ltx_core_mlx.utils.memory import aggressive_cleanup
    from ltx_core_mlx.utils.positions import (
        compute_audio_positions,
        compute_audio_token_count,
        compute_video_positions,
    )
    from ltx_pipelines_mlx.scheduler import ltx2_schedule
    from ltx_pipelines_mlx.utils.samplers import denoise_loop, guided_denoise_loop, res2s_denoise_loop

    from .mlx_pack import (
        check_teacache_supported,
        default_image_crf,
        load_upsampler,
        resolve_distilled_lora,
        stage2_sigmas,
    )
    from .mlx_utils import mx_audio_to_torch, mx_video_frames_to_torch, torch_image_to_pil

    model_dir = model.model_dir
    # Fail before any model load on unsupported combinations / missing files.
    check_teacache_supported(model_dir, enable_teacache)
    lora_path = resolve_distilled_lora(model_dir, distilled_lora)
    image_crf = default_image_crf(model_dir)
    video_embeds = conditioning["video_embeds"]
    audio_embeds = conditioning["audio_embeds"]
    neg_video_embeds = conditioning.get("neg_video_embeds")
    neg_audio_embeds = conditioning.get("neg_audio_embeds")

    video_patchifier = VideoLatentPatchifier()
    audio_patchifier = AudioPatchifier()

    # --- Load VAE encoder (needed for I2V + denorm/renorm) ---
    vae.load_encoder()

    # --- Load dev transformer ---
    dit = _load_dev_transformer(model_dir, dev_transformer)

    # --- Load upsampler ---
    upsampler = load_upsampler(model_dir)

    # --- Stage 1: Half resolution with CFG ---
    half_h, half_w = height // 2, width // 2
    F, H_half, W_half = compute_video_latent_shape(num_frames, half_h, half_w)
    video_shape = (1, F * H_half * W_half, 128)
    audio_T = compute_audio_token_count(num_frames)
    audio_shape = (1, audio_T, 128)

    video_positions_1 = compute_video_positions(F, H_half, W_half)
    audio_positions = compute_audio_positions(audio_T)

    # Every video state marks its first latent frame (keyframes_mask), at the
    # stage's own resolution; LTX-2.5 embeds the marker, 2.3 models ignore it.
    video_state = create_initial_state(
        video_shape, seed, positions=video_positions_1, tokens_per_frame=H_half * W_half
    )
    audio_state = create_initial_state(audio_shape, seed + 1, positions=audio_positions)

    # I2V conditioning at half resolution
    pil_image = None
    if image is not None:
        pil_image = torch_image_to_pil(image)
        enc_h = H_half * 32
        enc_w = W_half * 32
        img_tensor = prepare_image_for_encoding(pil_image, enc_h, enc_w, crf=image_crf)
        ref_latent = vae.encoder.encode(img_tensor[:, :, None, :, :])
        ref_tokens = ref_latent.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        condition = VideoConditionByLatentIndex(frame_indices=[0], clean_latent=ref_tokens, strength=1.0)
        video_state = apply_conditioning(video_state, [condition], (F, H_half, W_half))
        video_state = noise_latent_state(video_state, sigma=1.0, seed=seed)
        audio_state = noise_latent_state(audio_state, sigma=1.0, seed=seed + 1)

    # Stage 1 sigma schedule
    num_tokens = F * H_half * W_half
    sigmas_1 = ltx2_schedule(stage1_steps, num_tokens=num_tokens)
    x0_model = X0Model(dit)

    # Build guider
    if guider_config is not None:
        video_params = guider_config["video_params"]
        audio_params = guider_config["audio_params"]
    else:
        video_params = MultiModalGuiderParams(
            cfg_scale=3.0, stg_scale=0.0, rescale_scale=0.7,
            modality_scale=3.0, stg_blocks=[28],
        )
        audio_params = MultiModalGuiderParams(
            cfg_scale=7.0, stg_scale=0.0, rescale_scale=0.7,
            modality_scale=3.0, stg_blocks=[28],
        )

    video_factory = create_multimodal_guider_factory(video_params, negative_context=neg_video_embeds)
    audio_factory = create_multimodal_guider_factory(audio_params, negative_context=neg_audio_embeds)

    # --- TeaCache controller (mode-specific coefficients) ---
    teacache_controller = None
    if enable_teacache:
        from mlx_arsenal.diffusion import TeaCacheController

        if hq:
            from ltx_pipelines_mlx.ti2vid_two_stages_hq import (
                LTX2_HQ_TEACACHE_COEFFICIENTS as _COEFFS,
                LTX2_HQ_TEACACHE_THRESH as _DEFAULT_THRESH,
            )
        else:
            from ltx_pipelines_mlx.ti2vid_two_stages import (
                LTX2_TEACACHE_COEFFICIENTS as _COEFFS,
                LTX2_TEACACHE_THRESH as _DEFAULT_THRESH,
            )
        # teacache_thresh=None means "track upstream's calibrated default".
        teacache_controller = TeaCacheController(
            num_steps=stage1_steps,
            rel_l1_thresh=_DEFAULT_THRESH if teacache_thresh is None else teacache_thresh,
            coefficients=_COEFFS,
        )
        teacache_controller.reset()

    # --- Stage 1: dispatch to Euler or res_2s ---
    if hq:
        output_1 = res2s_denoise_loop(
            model=x0_model,
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            video_guider_factory=video_factory,
            audio_guider_factory=audio_factory,
            sigmas=sigmas_1,
            teacache=teacache_controller,
        )
    else:
        output_1 = guided_denoise_loop(
            model=x0_model,
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            video_guider_factory=video_factory,
            audio_guider_factory=audio_factory,
            sigmas=sigmas_1,
            teacache=teacache_controller,
        )
    aggressive_cleanup()

    # --- Fuse distilled LoRA ---
    def _remap_lora_keys(lora_sd):
        remapped = {}
        for key, value in lora_sd.items():
            new_key = LTXV_LORA_COMFY_RENAMING_MAP.apply_to_key(key)
            new_key = new_key.replace(".linear_1.", ".linear1.").replace(".linear_2.", ".linear2.")
            new_key = new_key.replace("audio_ff.net.0.proj.", "audio_ff.proj_in.")
            new_key = new_key.replace("audio_ff.net.2.", "audio_ff.proj_out.")
            remapped[new_key] = value
        return remapped

    import mlx.utils

    lora_raw = dict(mx.load(str(lora_path)))
    lora_remapped = _remap_lora_keys(lora_raw)
    flat_params = mlx.utils.tree_flatten(dit.parameters())
    flat_model = {k: v for k, v in flat_params if isinstance(v, mx.array)}
    model_sd = StateDict(sd=flat_model, size=0, dtype=set())
    lora_sd = StateDict(sd=lora_remapped, size=0, dtype=set())
    lora_with_strength = LoraStateDictWithStrength(lora_sd, distilled_lora_strength)
    fused = apply_loras(model_sd, [lora_with_strength])
    dit.load_weights(list(fused.sd.items()))
    # Drop every reference to the pre-fusion weights and the LoRA, then
    # materialize the fused graph block by block so each block's originals
    # are freed as it goes. Without this the dev weights, the fused weights
    # and the LoRA all stay resident through stage 2 (~50GB peak on q8).
    del fused, model_sd, flat_model, flat_params, lora_sd, lora_with_strength, lora_remapped, lora_raw
    aggressive_cleanup()
    for block in dit.transformer_blocks:
        _materialize(block.parameters())
    _materialize(dit.parameters())
    aggressive_cleanup()

    # --- Upscale ---
    video_half = video_patchifier.unpatchify(output_1.video_latent, (F, H_half, W_half))
    video_mlx = video_half.transpose(0, 2, 3, 4, 1)
    video_denorm = vae.encoder.denormalize_latent(video_mlx)
    video_denorm = video_denorm.transpose(0, 4, 1, 2, 3)
    video_upscaled = upsampler(video_denorm)
    video_up_mlx = video_upscaled.transpose(0, 2, 3, 4, 1)
    video_upscaled = vae.encoder.normalize_latent(video_up_mlx)
    video_upscaled = video_upscaled.transpose(0, 4, 1, 2, 3)
    _materialize(video_upscaled)

    H_full = H_half * 2
    W_full = W_half * 2

    # I2V conditioning at full resolution for Stage 2
    conditionings_2 = []
    if pil_image is not None:
        enc_h_full = H_full * 32
        enc_w_full = W_full * 32
        img_tensor = prepare_image_for_encoding(pil_image, enc_h_full, enc_w_full, crf=image_crf)
        ref_latent = vae.encoder.encode(img_tensor[:, :, None, :, :])
        ref_tokens = ref_latent.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        conditionings_2.append(VideoConditionByLatentIndex(frame_indices=[0], clean_latent=ref_tokens, strength=1.0))

    # Free upsampler
    del upsampler
    aggressive_cleanup()

    # --- Stage 2: Refine at full resolution ---
    video_tokens, _ = video_patchifier.patchify(video_upscaled)
    sigmas_2 = stage2_sigmas(stage2_steps)
    start_sigma = sigmas_2[0]

    mx.random.seed(seed + 2)
    noise = mx.random.normal(video_tokens.shape).astype(mx.bfloat16)
    noisy_tokens = noise * start_sigma + video_tokens * (1.0 - start_sigma)

    video_positions_2 = compute_video_positions(F, H_full, W_full)

    denoise_mask_2 = mx.ones((1, video_tokens.shape[1], 1), dtype=mx.bfloat16)
    video_state_2 = LatentState(
        latent=noisy_tokens,
        clean_latent=video_tokens,
        denoise_mask=denoise_mask_2,
        positions=video_positions_2,
        keyframes_mask=first_frame_keyframes_mask(denoise_mask_2, H_full * W_full),
    )

    if conditionings_2:
        video_state_2 = apply_conditioning(video_state_2, conditionings_2, (F, H_full, W_full))

    audio_tokens_1 = output_1.audio_latent
    audio_state_2 = LatentState(
        latent=audio_tokens_1,
        clean_latent=audio_tokens_1,
        denoise_mask=mx.ones((1, audio_tokens_1.shape[1], 1), dtype=audio_tokens_1.dtype),
        positions=audio_positions,
    )
    audio_state_2 = noise_latent_state(audio_state_2, sigma=start_sigma, seed=seed + 2)

    output_2 = denoise_loop(
        model=x0_model,
        video_state=video_state_2,
        audio_state=audio_state_2,
        video_text_embeds=video_embeds,
        audio_text_embeds=audio_embeds,
        sigmas=sigmas_2,
    )
    aggressive_cleanup()

    # Free transformer + VAE encoder before loading decoders
    del dit
    vae.unload_encoder()
    aggressive_cleanup()

    # Unpatchify
    video_latent = video_patchifier.unpatchify(output_2.video_latent, (F, H_full, W_full))
    audio_latent = audio_patchifier.unpatchify(output_2.audio_latent)

    # Decode video
    vae.load_decoders()
    video_frames = vae.decoder.decode(video_latent)
    _materialize(video_frames)
    aggressive_cleanup()

    # Decode audio
    mel = vae.audio_decoder.decode(audio_latent)
    waveform = vae.vocoder(mel)
    _materialize(waveform)
    aggressive_cleanup()

    # Convert to ComfyUI formats
    video_torch = mx_video_frames_to_torch(video_frames)
    audio_torch = mx_audio_to_torch(waveform, sample_rate=48000)

    return (video_torch, audio_torch)


class LTXVMLXTwoStageSampler:
    """Two-stage MLX sampling: Euler stage 1 + CFG, distilled-LoRA stage 2 refine."""

    @classmethod
    def INPUT_TYPES(cls):
        # Default threshold tracks upstream's calibrated value, not a hardcoded copy.
        from ltx_pipelines_mlx.ti2vid_two_stages import LTX2_TEACACHE_THRESH

        return {
            "required": {
                "model": ("LTXV_MLX_MODEL",),
                "conditioning": ("LTXV_MLX_CONDITIONING",),
                "vae": ("LTXV_MLX_VAE",),
                "width": ("INT", {"default": 704, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 32}),
                "num_frames": ("INT", {"default": 97, "min": 1, "max": 257, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "stage1_steps": ("INT", {"default": 30, "min": 1, "max": 100}),
            },
            "optional": {
                "stage2_steps": ("INT", {"default": 3, "min": 1, "max": 100}),
                "image": ("IMAGE",),
                "guider_config": ("LTXV_MLX_GUIDER_CONFIG",),
                "dev_transformer": ("STRING", {"default": "transformer-dev.safetensors"}),
                "distilled_lora": ("STRING", {
                    "default": "auto",
                    "tooltip": "Distilled LoRA filename inside the model pack. 'auto' picks the one the pack ships.",
                }),
                "distilled_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "enable_teacache": ("BOOLEAN", {"default": False}),
                "teacache_thresh": ("FLOAT", {"default": LTX2_TEACACHE_THRESH, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "sample"
    CATEGORY = "Lightricks/MLX"

    def sample(
        self,
        model: dict,
        conditioning: dict,
        vae,
        width: int = 704,
        height: int = 480,
        num_frames: int = 97,
        seed: int = 42,
        stage1_steps: int = 30,
        stage2_steps: int = 3,
        image=None,
        guider_config: dict | None = None,
        dev_transformer: str = "transformer-dev.safetensors",
        distilled_lora: str = "auto",
        distilled_lora_strength: float = 1.0,
        enable_teacache: bool = False,
        teacache_thresh: float | None = None,
    ):
        return _run_two_stage_pipeline(
            hq=False,
            model=model,
            conditioning=conditioning,
            vae=vae,
            width=width,
            height=height,
            num_frames=num_frames,
            seed=seed,
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            image=image,
            guider_config=guider_config,
            dev_transformer=dev_transformer,
            distilled_lora=distilled_lora,
            distilled_lora_strength=distilled_lora_strength,
            enable_teacache=enable_teacache,
            teacache_thresh=teacache_thresh,
        )


class LTXVMLXTwoStageHQSampler:
    """Two-stage MLX sampling with HQ stage 1 (res_2s second-order sampler)."""

    @classmethod
    def INPUT_TYPES(cls):
        # Default threshold tracks upstream's calibrated value, not a hardcoded copy.
        from ltx_pipelines_mlx.ti2vid_two_stages_hq import LTX2_HQ_TEACACHE_THRESH

        return {
            "required": {
                "model": ("LTXV_MLX_MODEL",),
                "conditioning": ("LTXV_MLX_CONDITIONING",),
                "vae": ("LTXV_MLX_VAE",),
                "width": ("INT", {"default": 704, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 32}),
                "num_frames": ("INT", {"default": 97, "min": 1, "max": 257, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "stage1_steps": ("INT", {"default": 15, "min": 1, "max": 100}),
            },
            "optional": {
                "stage2_steps": ("INT", {"default": 3, "min": 1, "max": 100}),
                "image": ("IMAGE",),
                "guider_config": ("LTXV_MLX_GUIDER_CONFIG",),
                "dev_transformer": ("STRING", {"default": "transformer-dev.safetensors"}),
                "distilled_lora": ("STRING", {
                    "default": "auto",
                    "tooltip": "Distilled LoRA filename inside the model pack. 'auto' picks the one the pack ships.",
                }),
                "distilled_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "enable_teacache": ("BOOLEAN", {"default": False}),
                "teacache_thresh": ("FLOAT", {"default": LTX2_HQ_TEACACHE_THRESH, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "sample"
    CATEGORY = "Lightricks/MLX"

    def sample(
        self,
        model: dict,
        conditioning: dict,
        vae,
        width: int = 704,
        height: int = 480,
        num_frames: int = 97,
        seed: int = 42,
        stage1_steps: int = 15,
        stage2_steps: int = 3,
        image=None,
        guider_config: dict | None = None,
        dev_transformer: str = "transformer-dev.safetensors",
        distilled_lora: str = "auto",
        distilled_lora_strength: float = 1.0,
        enable_teacache: bool = False,
        teacache_thresh: float | None = None,
    ):
        return _run_two_stage_pipeline(
            hq=True,
            model=model,
            conditioning=conditioning,
            vae=vae,
            width=width,
            height=height,
            num_frames=num_frames,
            seed=seed,
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            image=image,
            guider_config=guider_config,
            dev_transformer=dev_transformer,
            distilled_lora=distilled_lora,
            distilled_lora_strength=distilled_lora_strength,
            enable_teacache=enable_teacache,
            teacache_thresh=teacache_thresh,
        )


class LTXVMLXExtendSampler:
    """Extend existing video using MLX on Apple Silicon.

    Runs the dev transformer with CFG/STG guidance, as upstream
    ``RetakePipeline.extend`` does. The loader's distilled transformer is not
    used. With ``source_audio`` connected, the source clip's audio is preserved
    and only the audio of the added frames is generated; without it the whole
    audio track is generated.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LTXV_MLX_MODEL",),
                "conditioning": ("LTXV_MLX_CONDITIONING",),
                "vae": ("LTXV_MLX_VAE",),
                "source_video": ("IMAGE",),
                "extend_frames": ("INT", {"default": 48, "min": 8, "max": 257, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
            },
            "optional": {
                "direction": (["after", "before"], {"default": "after"}),
                "guider_config": ("LTXV_MLX_GUIDER_CONFIG",),
                "dev_transformer": ("STRING", {"default": "transformer-dev.safetensors"}),
                "source_audio": ("AUDIO", {
                    "tooltip": (
                        "Audio track of the source video. When connected, it is kept and only "
                        "the audio of the added frames is generated."
                    ),
                }),
                "frame_rate": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01,
                    "tooltip": (
                        "Frame rate of the source video. Sets the audio length and the audio/video "
                        "alignment; save the result at the same rate."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "sample"
    CATEGORY = "Lightricks/MLX"

    def sample(
        self,
        model: dict,
        conditioning: dict,
        vae: dict,
        source_video,
        extend_frames: int = 48,
        seed: int = 42,
        steps: int = 30,
        direction: str = "after",
        guider_config: dict | None = None,
        dev_transformer: str = "transformer-dev.safetensors",
        source_audio: dict | None = None,
        frame_rate: float = 24.0,
    ):
        import numpy as np

        from ltx_core_mlx.components.patchifiers import (
            AudioPatchifier,
            VideoLatentPatchifier,
            compute_video_latent_shape,
        )
        from ltx_core_mlx.conditioning.types.latent_cond import (
            LatentState,
            VideoConditionByLatentIndex,
            apply_conditioning,
            create_initial_state,
            noise_latent_state,
        )
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.positions import (
            compute_audio_positions,
            compute_audio_token_count,
            compute_video_positions,
        )
        from ltx_pipelines_mlx.scheduler import ltx2_schedule
        from ltx_pipelines_mlx.utils.samplers import guided_denoise_loop

        from .mlx_utils import mx_audio_to_torch, mx_video_frames_to_torch

        video_embeds = conditioning["video_embeds"]
        audio_embeds = conditioning["audio_embeds"]
        neg_video_embeds = conditioning.get("neg_video_embeds")
        neg_audio_embeds = conditioning.get("neg_audio_embeds")

        video_patchifier = VideoLatentPatchifier()
        audio_patchifier = AudioPatchifier()

        # Encode source video frames
        # source_video is (F_src, H, W, C) float32 [0, 1] -> need (1, C, F, H, W) [-1, 1]
        vae.load_encoder()
        src_np = source_video.cpu().numpy()
        src_np = np.transpose(src_np, (3, 0, 1, 2))  # (C, F, H, W)
        src_np = src_np[np.newaxis, ...]  # (1, C, F, H, W)
        src_np = src_np * 2.0 - 1.0  # [0,1] -> [-1,1]
        src_mx = mx.array(src_np).astype(mx.bfloat16)

        source_latent = vae.encoder.encode(src_mx)
        _materialize(source_latent)
        vae.unload_encoder()

        # Compute dimensions for extended video
        src_frames = source_video.shape[0]
        total_frames = src_frames + extend_frames
        _, H_src, W_src, _ = source_video.shape
        height, width = H_src, W_src

        F, H, W = compute_video_latent_shape(total_frames, height, width)
        video_shape = (1, F * H * W, 128)
        audio_T = compute_audio_token_count(total_frames, frame_rate=frame_rate)
        audio_shape = (1, audio_T, 128)

        video_positions = compute_video_positions(F, H, W, frame_rate=frame_rate)
        audio_positions = compute_audio_positions(audio_T)

        # tokens_per_frame marks the first latent frame as a single-pixel-frame
        # token (keyframes_mask), which LTX-2.5 embeds; 2.3 models ignore it.
        video_state = create_initial_state(video_shape, seed, positions=video_positions, tokens_per_frame=H * W)
        if source_audio is None:
            audio_state = create_initial_state(audio_shape, seed + 1, positions=audio_positions)
        else:
            # Keep the source audio (denoise mask 0) and generate only the
            # tokens of the added frames, as upstream RetakePipeline.extend.
            src_audio_tokens = _encode_source_audio(model.model_dir, source_audio, src_frames, frame_rate)
            src_audio_T = min(src_audio_tokens.shape[1], audio_T)
            src_audio_tokens = src_audio_tokens[:, :src_audio_T]
            new_audio_T = audio_T - src_audio_T
            kept = (src_audio_tokens, mx.zeros((1, src_audio_T, 1), dtype=mx.bfloat16))
            added = (mx.zeros((1, new_audio_T, 128), dtype=mx.bfloat16), mx.ones((1, new_audio_T, 1), dtype=mx.bfloat16))
            order = (kept, added) if direction == "after" else (added, kept)
            clean_audio = mx.concatenate([part[0] for part in order], axis=1)
            audio_state = LatentState(
                latent=clean_audio,
                clean_latent=clean_audio,
                denoise_mask=mx.concatenate([part[1] for part in order], axis=1),
                positions=audio_positions,
            )

        # Apply conditioning from source frames
        source_tokens = source_latent.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        F_src_latent = source_latent.shape[2]

        if direction == "after":
            frame_indices = list(range(F_src_latent))
        else:
            frame_indices = list(range(F - F_src_latent, F))

        condition = VideoConditionByLatentIndex(
            frame_indices=frame_indices,
            clean_latent=source_tokens,
            strength=1.0,
        )
        video_state = apply_conditioning(video_state, [condition], (F, H, W))
        video_state = noise_latent_state(video_state, sigma=1.0, seed=seed)
        audio_state = noise_latent_state(audio_state, sigma=1.0, seed=seed + 1)

        # Load the dev transformer: guidance needs the non-distilled weights.
        # Free the loader's distilled transformer first if an earlier node
        # left it resident, so the two never coexist.
        model.unload()
        dit = _load_dev_transformer(model.model_dir, dev_transformer)

        # Sigma schedule
        num_tokens = F * H * W
        sigmas = ltx2_schedule(steps, num_tokens=num_tokens)
        x0_model = X0Model(dit)

        # Guided denoise
        from ltx_core_mlx.components.guiders import (
            MultiModalGuiderParams,
            create_multimodal_guider_factory,
        )

        if guider_config is not None:
            video_params = guider_config["video_params"]
            audio_params = guider_config["audio_params"]
        else:
            # Upstream RetakePipeline.extend defaults (cfg 3.0 / 7.0, stg 1.0).
            video_params = MultiModalGuiderParams(
                cfg_scale=3.0, stg_scale=1.0, rescale_scale=0.7, modality_scale=3.0, stg_blocks=[28]
            )
            audio_params = MultiModalGuiderParams(
                cfg_scale=7.0, stg_scale=1.0, rescale_scale=0.7, modality_scale=3.0, stg_blocks=[28]
            )

        video_factory = create_multimodal_guider_factory(video_params, negative_context=neg_video_embeds)
        audio_factory = create_multimodal_guider_factory(audio_params, negative_context=neg_audio_embeds)

        output = guided_denoise_loop(
            model=x0_model,
            video_state=video_state,
            audio_state=audio_state,
            video_text_embeds=video_embeds,
            audio_text_embeds=audio_embeds,
            video_guider_factory=video_factory,
            audio_guider_factory=audio_factory,
            sigmas=sigmas,
        )
        # Free the dev transformer before the decoders load
        del x0_model, dit
        aggressive_cleanup()

        # Unpatchify
        video_latent = video_patchifier.unpatchify(output.video_latent, (F, H, W))
        audio_latent = audio_patchifier.unpatchify(output.audio_latent)

        # Decode
        vae.load_decoders()
        video_frames = vae.decoder.decode(video_latent)
        _materialize(video_frames)
        aggressive_cleanup()

        mel = vae.audio_decoder.decode(audio_latent)
        waveform = vae.vocoder(mel)
        _materialize(waveform)
        aggressive_cleanup()

        video_torch = mx_video_frames_to_torch(video_frames)
        audio_torch = mx_audio_to_torch(waveform, sample_rate=48000)

        return (video_torch, audio_torch)


class LTXVMLXICLoRASampler:
    """IC-LoRA conditioned video generation using MLX on Apple Silicon.

    Two-stage pipeline: Stage 1 at half-res with fused LoRA for control signal
    conditioning (depth, pose, edges), Stage 2 upscale + refine with clean model.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LTXV_MLX_MODEL",),
                "conditioning": ("LTXV_MLX_CONDITIONING",),
                "vae": ("LTXV_MLX_VAE",),
                "reference_video": ("IMAGE",),
                "lora_path": ("STRING", {
                    "default": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
                    "tooltip": "Path to IC-LoRA .safetensors or HuggingFace repo ID",
                }),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "reference_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "width": ("INT", {"default": 704, "min": 64, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 480, "min": 64, "max": 2048, "step": 32}),
                "num_frames": ("INT", {"default": 97, "min": 1, "max": 257, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
            },
            "optional": {
                "image": ("IMAGE",),
                "stage2_steps": ("INT", {"default": 3, "min": 1, "max": 100}),
                "conditioning_attention_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("video_frames", "audio")
    FUNCTION = "sample"
    CATEGORY = "Lightricks/MLX"

    def sample(
        self, model, conditioning, vae, reference_video,
        lora_path="Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        lora_strength=1.0, reference_strength=1.0,
        width=704, height=480, num_frames=97, seed=42, steps=8,
        image=None, stage2_steps=3, conditioning_attention_strength=1.0,
    ):
        import logging
        from pathlib import Path

        import numpy as np
        from PIL import Image as PILImage
        from safetensors import safe_open

        from ltx_core_mlx.components.patchifiers import AudioPatchifier, VideoLatentPatchifier, compute_video_latent_shape
        from ltx_core_mlx.conditioning.mask_utils import first_frame_keyframes_mask
        from ltx_core_mlx.conditioning.types.attention_strength_wrapper import ConditioningItemAttentionStrengthWrapper
        from ltx_core_mlx.conditioning.types.latent_cond import (
            LatentState, VideoConditionByLatentIndex, apply_conditioning, create_initial_state, noise_latent_state,
        )
        from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core_mlx.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraStateDictWithStrength, SafetensorsStateDictLoader, StateDict, apply_loras
        from ltx_core_mlx.model.transformer.model import X0Model
        from ltx_core_mlx.utils.image import prepare_image_for_encoding
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.positions import compute_audio_positions, compute_audio_token_count, compute_video_positions
        from ltx_core_mlx.utils.weights import apply_quantization
        from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, shorten_schedule
        from ltx_pipelines_mlx.utils.samplers import denoise_loop

        from .mlx_pack import default_image_crf, load_upsampler, stage2_sigmas
        from .mlx_utils import mx_audio_to_torch, mx_video_frames_to_torch, torch_image_to_pil

        logger = logging.getLogger(__name__)
        model_dir = model.model_dir
        image_crf = default_image_crf(model_dir)
        video_embeds = conditioning["video_embeds"]
        audio_embeds = conditioning["audio_embeds"]
        video_patchifier = VideoLatentPatchifier()
        audio_patchifier = AudioPatchifier()

        # --- Resolve LoRA path ---
        lora_local = Path(lora_path)
        if not lora_local.exists():
            from huggingface_hub import snapshot_download
            repo_dir = Path(snapshot_download(lora_path))
            safetensors_files = list(repo_dir.glob("*.safetensors"))
            if not safetensors_files:
                raise FileNotFoundError(f"No .safetensors in {repo_dir}")
            lora_local = safetensors_files[0]

        reference_downscale_factor = 1
        try:
            with safe_open(str(lora_local), framework="numpy") as f:
                metadata = f.metadata() or {}
                reference_downscale_factor = int(metadata.get("reference_downscale_factor", 1))
        except Exception as e:
            logger.warning(f"Failed to read LoRA metadata: {e}")

        # --- Load transformer and fuse LoRA ---
        model.load()
        dit = model.transformer
        if lora_strength != 0:
            import mlx.utils
            model_weights = dict(mlx.utils.tree_flatten(dit.parameters()))
            model_sd = StateDict(sd=model_weights, size=0, dtype=set())
            lora_sd = SafetensorsStateDictLoader().load(str(lora_local), sd_ops=LTXV_LORA_COMFY_RENAMING_MAP)
            fused_sd = apply_loras(model_sd, [LoraStateDictWithStrength(lora_sd, lora_strength)])
            apply_quantization(dit, fused_sd.sd)
            dit.load_weights(list(fused_sd.sd.items()))
            # Same as the two-stage fusion: drop the pre-fusion weights and the
            # LoRA, then materialize block by block, or all three stay resident
            # through stage 1 (~56GB peak on a q8 pack).
            del fused_sd, model_sd, model_weights, lora_sd
            aggressive_cleanup()
            for block in dit.transformer_blocks:
                _materialize(block.parameters())
            _materialize(dit.parameters())
            aggressive_cleanup()

        # --- Stage 1: Half-res with IC-LoRA ---
        vae.load_encoder()
        half_h, half_w = height // 2, width // 2
        F, H_half, W_half = compute_video_latent_shape(num_frames, half_h, half_w)
        audio_T = compute_audio_token_count(num_frames)
        video_positions_1 = compute_video_positions(F, H_half, W_half)
        audio_positions = compute_audio_positions(audio_T)
        # First-frame marker (keyframes_mask); the reference conditioning
        # extends it over the appended reference tokens.
        video_state = create_initial_state(
            (1, F * H_half * W_half, 128), seed, positions=video_positions_1, tokens_per_frame=H_half * W_half
        )
        audio_state = create_initial_state((1, audio_T, 128), seed + 1, positions=audio_positions)

        # Optional I2V
        pil_image = None
        if image is not None:
            pil_image = torch_image_to_pil(image)
            img_t = prepare_image_for_encoding(pil_image, H_half * 32, W_half * 32, crf=image_crf)
            ref_lat = vae.encoder.encode(img_t[:, :, None, :, :])
            _materialize(ref_lat)
            video_state = apply_conditioning(
                video_state,
                [VideoConditionByLatentIndex(frame_indices=[0], clean_latent=ref_lat.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128), strength=1.0)],
                (F, H_half, W_half),
            )

        # Encode reference video
        scale = reference_downscale_factor
        _, ref_H_lat, ref_W_lat = compute_video_latent_shape(num_frames, half_h // scale, half_w // scale)
        ref_h, ref_w = ref_H_lat * 32, ref_W_lat * 32
        ref_np = reference_video.cpu().numpy()
        ref_frames = []
        for i in range(min(ref_np.shape[0], num_frames)):
            fr = PILImage.fromarray((ref_np[i] * 255).astype(np.uint8))
            fr = fr.resize((ref_w, ref_h), PILImage.Resampling.LANCZOS)
            ref_frames.append(np.array(fr).astype(np.float32) / 255.0)
        ref_arr = np.transpose(np.stack(ref_frames), (3, 0, 1, 2))[np.newaxis] * 2.0 - 1.0
        encoded_ref = vae.encoder.encode(mx.array(ref_arr).astype(mx.bfloat16))
        _materialize(encoded_ref)

        ref_F, ref_H, ref_W = encoded_ref.shape[2], encoded_ref.shape[3], encoded_ref.shape[4]
        ic_cond = VideoConditionByReferenceLatent(
            reference_latent=encoded_ref.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128),
            reference_positions=compute_video_positions(ref_F, ref_H, ref_W),
            downscale_factor=scale, strength=reference_strength,
        )
        if conditioning_attention_strength < 1.0:
            ic_cond = ConditioningItemAttentionStrengthWrapper(conditioning=ic_cond, attention_mask=conditioning_attention_strength)

        vae.unload_encoder()
        video_state = ic_cond.apply(video_state, (F, H_half, W_half))

        # Denoise Stage 1
        sigmas_1 = shorten_schedule(DISTILLED_SIGMAS, steps, keep="start")
        output_1 = denoise_loop(
            model=X0Model(dit), video_state=video_state, audio_state=audio_state,
            video_text_embeds=video_embeds, audio_text_embeds=audio_embeds, sigmas=sigmas_1,
        )
        aggressive_cleanup()

        gen_tokens = output_1.video_latent[:, : F * H_half * W_half, :]
        video_half = video_patchifier.unpatchify(gen_tokens, (F, H_half, W_half))

        # --- Stage 2: Upscale + refine (clean model) ---
        vae.load_encoder()
        upsampler = load_upsampler(model_dir)
        aggressive_cleanup()

        v = video_half.transpose(0, 2, 3, 4, 1)
        video_upscaled = vae.encoder.normalize_latent(
            upsampler(vae.encoder.denormalize_latent(v).transpose(0, 4, 1, 2, 3)).transpose(0, 2, 3, 4, 1)
        ).transpose(0, 4, 1, 2, 3)
        _materialize(video_upscaled)
        H_full, W_full = H_half * 2, W_half * 2

        conds_2 = []
        if pil_image is not None:
            img_t2 = prepare_image_for_encoding(pil_image, H_full * 32, W_full * 32, crf=image_crf)
            ref_lat2 = vae.encoder.encode(img_t2[:, :, None, :, :])
            conds_2.append(VideoConditionByLatentIndex(frame_indices=[0], clean_latent=ref_lat2.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128), strength=1.0))

        del upsampler
        vae.unload_encoder()

        # Reload clean transformer (without LoRA). Drop the local reference to
        # the fused one first, or both transformers are resident during stage 2.
        del dit
        model.unload()
        aggressive_cleanup()
        model.load()

        video_tokens_up, _ = video_patchifier.patchify(video_upscaled)
        sigmas_2 = stage2_sigmas(stage2_steps)
        s0 = sigmas_2[0]
        mx.random.seed(seed + 2)
        noisy = mx.random.normal(video_tokens_up.shape).astype(mx.bfloat16) * s0 + video_tokens_up * (1.0 - s0)

        mask_2 = mx.ones((1, video_tokens_up.shape[1], 1), dtype=mx.bfloat16)
        vs2 = LatentState(latent=noisy, clean_latent=video_tokens_up, denoise_mask=mask_2,
                          positions=compute_video_positions(F, H_full, W_full),
                          keyframes_mask=first_frame_keyframes_mask(mask_2, H_full * W_full))
        if conds_2:
            vs2 = apply_conditioning(vs2, conds_2, (F, H_full, W_full))

        at1 = output_1.audio_latent
        as2 = LatentState(latent=at1, clean_latent=at1,
                          denoise_mask=mx.ones((1, at1.shape[1], 1), dtype=at1.dtype), positions=audio_positions)
        as2 = noise_latent_state(as2, sigma=s0, seed=seed + 2)

        output_2 = denoise_loop(
            model=X0Model(model.transformer), video_state=vs2, audio_state=as2,
            video_text_embeds=video_embeds, audio_text_embeds=audio_embeds, sigmas=sigmas_2,
        )
        model.unload()

        video_latent = video_patchifier.unpatchify(output_2.video_latent, (F, H_full, W_full))
        audio_latent = audio_patchifier.unpatchify(output_2.audio_latent)

        vae.load_decoders()
        video_frames = vae.decoder.decode(video_latent)
        _materialize(video_frames)
        aggressive_cleanup()
        mel = vae.audio_decoder.decode(audio_latent)
        waveform = vae.vocoder(mel)
        _materialize(waveform)
        aggressive_cleanup()

        return (mx_video_frames_to_torch(video_frames), mx_audio_to_torch(waveform, sample_rate=48000))
