# AGENTS.md — ComfyUI-LTXVideo-mlx

Fork of [Lightricks/ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo) that adds
ComfyUI nodes running LTX-2.3 and LTX-2.5 natively on Apple Silicon through
[ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx). Converted packs:
`dgrauet/ltx-2.3-mlx{,-q8,-q4}` and `dgrauet/ltx-2.5-mlx{,-q8,-q4}`.

## Fork rules

- **Additive only.** Upstream files stay untouched; MLX code lives in `mlx_nodes/`, MLX
  workflows in `example_workflows/mlx/`, MLX docs in the README's MLX sections. The fork must
  stay trivially mergeable with upstream.
- **Mirror upstream's node structure** (loader → text encoder → guider → sampler → VAE
  decode). No new abstractions or pipeline wrappers; upstream defaults (guidance, TeaCache
  thresholds) are sourced from the ltx-2-mlx constants rather than re-typed.
- **This repo only.** `gh` resolves to the fork parent in a fresh clone: run
  `gh repo set-default dgrauet/ComfyUI-LTXVideo-mlx` and pass `-R dgrauet/ComfyUI-LTXVideo-mlx`
  to every `gh` command that writes. The `upstream` remote is fetch-only.
- Changes go through a PR on `master` with a Conventional Commit title (scope `mlx`).

## Relationship with ltx-2-mlx

- The nodes consume ltx-2-mlx's low-level primitives (denoise loops, scheduler, guiders,
  patchifiers, loaders) and reimplement the pipeline layer. Pipeline refactors upstream
  rarely break them, but **loader-level fixes don't propagate**: the nodes build models
  themselves, so a fix in ltx-2-mlx's loaders must be ported by hand (example: the
  `av_ca_timestep_scale_multiplier` read from the checkpoint config, ltx-2-mlx#37/#39).
- The ltx-2-mlx version is pinned in `requirements.txt` (both git URLs). On each pin bump,
  re-check the generation-dependent branches in `mlx_nodes/mlx_pack.py` against ltx-2-mlx's
  `_is_25` uses.
- A regression seen in the nodes is investigated in ltx-2-mlx first (root cause, not a
  node-side patch).

## Testing

Use a ComfyUI install (>= 0.35, as upstream requires) whose venv has the pinned
`ltx-core-mlx` / `ltx-pipelines-mlx`, with this repo symlinked into `custom_nodes/`.

- **Fast check without the UI**: from the ComfyUI root, import
  `custom_nodes.ComfyUI-LTXVideo-mlx.mlx_nodes` and call the node classes directly
  (384×256, 25 frames, 8 steps, `max_length=128`: about 70 s on an M2 Pro with a q8 pack).
- **Workflow load check**: start the server (`main.py --port 8199`), copy the workflow into
  `user/default/workflows/`, then in a browser `app.loadGraphData(wf)` and
  `app.graphToPrompt()`. Example workflows are not exposed through
  `/api/workflow_templates`.
- **Server run**: save the `graphToPrompt()` output, **close the browser** (an open browser
  during sampling triggered a Metal watchdog crash), POST `{"prompt": ...}` to `/prompt` and
  poll `/history/<id>`.
- Workflow JSON quirks: a `seed` INT is followed by a `control_after_generate` value in
  `widgets_values`; `LoadVideo` outputs VIDEO only (frames, audio and fps come from
  `GetVideoComponents`).
- Audio preservation: compare the kept segment with the audio-VAE round trip of the source
  (envelope correlation ~0.95), not with the raw source (~0.7 ceiling).
- **32 GB Macs**: Gemma's encode at `max_length` 1024 trips the GPU watchdog; 256 passes only
  on a cold GPU, use 128 for back-to-back runs. A guided step at ~24 s is normal; 100-500 s
  per step means swap (check `sysctl vm.swapusage`), not a regression.
