"""MLX model loading nodes for LTX-2 on Apple Silicon."""

from __future__ import annotations

from pathlib import Path

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


MEMORY_PROFILE_STANDARD = "standard"
MEMORY_PROFILE_LOW_VRAM = "low_vram"
MEMORY_PROFILE_CHOICES = [MEMORY_PROFILE_STANDARD, MEMORY_PROFILE_LOW_VRAM]
MEMORY_PROFILE_TOOLTIP = (
    "standard: keep models cached between Queue runs (matches ComfyUI "
    "convention; recommended for 64GB+ Macs running bf16). "
    "low_vram: free Gemma after encoding, force loader re-execution every "
    "Queue. Required on 16GB Macs and recommended for 32GB Macs running "
    "the dev/HQ samplers in q8."
)

# Module-level cache for loaded models
_model_cache: dict[str, object] = {}


def release_cache(*prefixes: str) -> None:
    """Release cached models matching any of the given key prefixes.

    Call this to free Metal memory before loading large components.
    If no prefixes given, clears entire cache.
    """
    from .mlx_utils import aggressive_cleanup

    if not prefixes:
        _model_cache.clear()
    else:
        keys_to_remove = [k for k in _model_cache if any(k.startswith(p) for p in prefixes)]
        for k in keys_to_remove:
            del _model_cache[k]
    aggressive_cleanup()


def _resolve_model_dir(model_dir: str) -> Path:
    """Resolve model directory - download from HuggingFace if needed."""
    path = Path(model_dir)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_dir))


class LazyMLXModel:
    """Lazy-loading wrapper for the LTX transformer (DiT).

    The transformer is only loaded into Metal memory when .load() is called.
    This enables the text encoder to be used and freed first.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.transformer = None

    def load(self):
        """Load the transformer into Metal memory."""
        if self.transformer is not None:
            return
        from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.weights import apply_quantization, load_split_safetensors

        # Read av_ca_timestep_scale_multiplier (and other hyperparams) from the
        # checkpoint config — the dataclass default is 1, but checkpoints ship
        # 1000; a bare LTXModel() mis-weights audio cross-modal gating. See
        # ltx-2-mlx#37/#39.
        config = LTXModelConfig.from_checkpoint_dir(self.model_dir)
        self.transformer = LTXModel(config)
        for candidate in (
            "transformer.safetensors",
            "transformer-distilled-1.1.safetensors",
            "transformer-distilled.safetensors",
        ):
            transformer_path = self.model_dir / candidate
            if transformer_path.exists():
                break
        weights = load_split_safetensors(transformer_path, prefix="transformer.")
        apply_quantization(self.transformer, weights)
        self.transformer.load_weights(list(weights.items()))
        aggressive_cleanup()

    def unload(self):
        """Free the transformer from Metal memory."""
        self.transformer = None
        from .mlx_utils import aggressive_cleanup
        aggressive_cleanup()


class LazyMLXVAE:
    """Lazy-loading wrapper for VAE components.

    Components are loaded on first access and can be freed individually.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.encoder = None
        self.decoder = None
        self.audio_decoder = None
        self.vocoder = None

    def load_encoder(self):
        if self.encoder is not None:
            return
        # Upstream blocks resolve the per-generation file names
        # (vae_encoder / vae_encoder_conv) and key remaps.
        from ltx_pipelines_mlx.utils.blocks import ImageConditioner

        self.encoder = ImageConditioner(self.model_dir).load()

    def load_decoders(self):
        from ltx_pipelines_mlx.utils.blocks import AudioDecoder, VideoDecoder

        if self.decoder is None:
            self.decoder = VideoDecoder(self.model_dir, verbose=False).load()

        if self.audio_decoder is None or self.vocoder is None:
            self.audio_decoder, self.vocoder = AudioDecoder(self.model_dir).load()

    def unload_encoder(self):
        self.encoder = None
        from .mlx_utils import aggressive_cleanup
        aggressive_cleanup()

    def unload_decoders(self):
        self.decoder = None
        self.audio_decoder = None
        self.vocoder = None
        from .mlx_utils import aggressive_cleanup
        aggressive_cleanup()


class LTXVMLXCheckpointLoader:
    """Load LTX-2 model weights in MLX format for Apple Silicon inference."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_dir": ("STRING", {
                    "default": "dgrauet/ltx-2.3-mlx",
                    "tooltip": "Path to MLX model weights directory or HuggingFace repo ID",
                }),
            },
            "optional": {
                "force_reload": ("BOOLEAN", {"default": False}),
                "memory_profile": (MEMORY_PROFILE_CHOICES, {
                    "default": MEMORY_PROFILE_STANDARD,
                    "tooltip": MEMORY_PROFILE_TOOLTIP,
                }),
            },
        }

    RETURN_TYPES = ("LTXV_MLX_MODEL", "LTXV_MLX_VAE")
    RETURN_NAMES = ("model", "vae")
    FUNCTION = "load_checkpoint"
    CATEGORY = "Lightricks/MLX"

    @classmethod
    def IS_CHANGED(cls, model_dir="", force_reload=False, memory_profile=MEMORY_PROFILE_STANDARD):
        # In low_vram mode the downstream sampler may release the cached
        # LazyMLXModel/LazyMLXVAE handles to free Metal memory; force the
        # loader to re-execute on every Queue so a fresh handle is produced.
        # In standard mode let ComfyUI's framework cache hold the handles
        # across runs (one Gemma+VAE warm path is the dominant per-Queue cost).
        if memory_profile == MEMORY_PROFILE_LOW_VRAM:
            return float("nan")
        return f"{model_dir}|{force_reload}|{memory_profile}"

    def load_checkpoint(self, model_dir: str, force_reload: bool = False, memory_profile: str = MEMORY_PROFILE_STANDARD):
        """Return a lazy model handle. Actual loading happens on first access.

        This is critical for memory management on Apple Silicon: the text encoder
        (~7GB) must be freed before loading the transformer (~10.5GB). Lazy loading
        ensures models are only loaded when the sampler actually needs them.
        """
        resolved = _resolve_model_dir(model_dir)

        model = LazyMLXModel(resolved)
        vae = LazyMLXVAE(resolved)
        # Stash the profile on both lazy handles so downstream samplers can
        # query it cheaply if they need to know.
        model._memory_profile = memory_profile
        vae._memory_profile = memory_profile
        return (model, vae)


class LTXVMLXTextEncoderLoader:
    """Load the Gemma text encoder in MLX format (Gemma 3 for LTX-2.3, pack-local Gemma 4 for LTX-2.5)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_dir": ("STRING", {
                    "default": "dgrauet/ltx-2.3-mlx",
                    "tooltip": "Path to MLX model weights directory (for connector weights)",
                }),
                "gemma_model_id": ("STRING", {
                    "default": "mlx-community/gemma-3-12b-it-4bit",
                    "tooltip": (
                        "HuggingFace repo ID for the Gemma 3 model (LTX-2.3 packs). Ignored on "
                        "LTX-2.5 packs, which bundle their own Gemma 4 text encoder."
                    ),
                }),
            },
            "optional": {
                "force_reload": ("BOOLEAN", {"default": False}),
                "memory_profile": (MEMORY_PROFILE_CHOICES, {
                    "default": MEMORY_PROFILE_STANDARD,
                    "tooltip": MEMORY_PROFILE_TOOLTIP,
                }),
            },
        }

    RETURN_TYPES = ("LTXV_MLX_TEXT_ENCODER",)
    RETURN_NAMES = ("text_encoder",)
    FUNCTION = "load_encoder"
    CATEGORY = "Lightricks/MLX"

    @classmethod
    def IS_CHANGED(cls, model_dir="", gemma_model_id="", force_reload=False, memory_profile=MEMORY_PROFILE_STANDARD):
        # In low_vram mode, the LTXVMLXTextEncode node frees the encoder dict
        # after producing embeddings (mirrors ltx-2-mlx pipeline low_memory).
        # That mutation invalidates ComfyUI's cached output, so we must force
        # re-execution every Queue. In standard mode the encoder is preserved
        # and the cached output is reusable.
        if memory_profile == MEMORY_PROFILE_LOW_VRAM:
            return float("nan")
        return f"{model_dir}|{gemma_model_id}|{force_reload}|{memory_profile}"

    def load_encoder(
        self,
        model_dir: str,
        gemma_model_id: str = "mlx-community/gemma-3-12b-it-4bit",
        force_reload: bool = False,
        memory_profile: str = MEMORY_PROFILE_STANDARD,
    ):
        from ltx_core_mlx.model.transformer.model import LTXModelConfig
        from ltx_core_mlx.text_encoders.gemma.encoders.base_encoder import GemmaLanguageModel
        from ltx_core_mlx.text_encoders.gemma.encoders.encoder_configurator import select_text_encoder
        from ltx_core_mlx.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorV2
        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_core_mlx.utils.weights import load_split_safetensors

        cache_key = f"text_encoder:{model_dir}:{gemma_model_id}"
        if not force_reload and cache_key in _model_cache:
            cached = _model_cache[cache_key]
            cached["_memory_profile"] = memory_profile
            return (cached,)

        resolved = _resolve_model_dir(model_dir)

        # LTX-2.5 packs bundle their own Gemma 4 text tower; 2.3 packs use a
        # separate Gemma 3 download. Mirrors ltx-2-mlx PromptEncoder.load().
        encoder_kind = select_text_encoder(resolved)
        if encoder_kind == "gemma4":
            from ltx_core_mlx.text_encoders.gemma.encoders.gemma4_encoder import Gemma4TextEncoder

            gemma = Gemma4TextEncoder()
            gemma.load(resolved)
        else:
            gemma = GemmaLanguageModel()
            gemma.load(gemma_model_id)
        aggressive_cleanup()

        # The connectors read frequencies_precision from the checkpoint config
        # independently of the DiT.
        double_precision_rope = LTXModelConfig.from_checkpoint_dir(resolved).double_precision_rope
        feature_extractor = GemmaFeaturesExtractorV2(double_precision_rope=double_precision_rope)
        connector_weights = load_split_safetensors(resolved / "connector.safetensors", prefix="connector.")
        if encoder_kind == "gemma4":
            # The 2.5 connector file only carries the two connector stacks; the
            # text_embedding_projection tensors ship inside text_encoder.safetensors.
            projection_weights = load_split_safetensors(
                resolved / "text_encoder.safetensors",
                prefix="text_encoder.text_embedding_projection.",
            )
            connector_weights.update({f"text_embedding_projection.{k}": v for k, v in projection_weights.items()})
        feature_extractor.connector.load_weights(list(connector_weights.items()))
        aggressive_cleanup()

        encoder = {
            "gemma": gemma,
            "feature_extractor": feature_extractor,
            "_memory_profile": memory_profile,
        }
        return (encoder,)
