# Changelog

## 1.4.1

Version 1.4.1 corrects the log-probabilities reconstructed for RL. They now
equal the ones the rollout sampled from.

### Fixed

- `trajectory_states` and `trajectory_logprobs` merged each block into a single
  state by default. The default is now `collapse="none"`; `"block"` and integer
  merging remain available as approximations.
- Rollouts from `generate_blockwise` were scored with bidirectional attention.
  When a `Denoiser` is passed, its states are now scored block-causally. A
  plain callable still receives token ids only and must apply the attention.
- Scores ignored the sampling temperature and the suppressed tokens. Pass
  `temperature` and `suppress_token_ids`; the mask token is excluded unless
  `allow_mask_prediction=True`.
- The documentation said that `"gumbel"` and `"multinomial"` sampling differ at
  T != 1. Both sample softmax(logits/T).

### Compatibility

- Pass `collapse="block"` explicitly to keep the previous number of forward
  passes.

## 1.4.0

Version 1.4.0 adds the training and decoding recipes of the main open dLLM
families as explicit switches: shifted (Dream-style) prediction, Dream's
timestep-quota decoding, clipped masking rates, SFT padding strategies, CART
weights, content normalization, EOS stopping, uniform-state corruption and
variance-reduced timestep sampling. Dream-v0-Instruct-7B and LLaDA-8B-Instruct
decode token-identically to their official samplers through dllm.

### Added

- `diffusion_loss(norm="content", content=...)`: per-sample normalization by
  the real response length (response plus terminal EOS), so EOS padding no
  longer dilutes the response. Existing norms are unchanged.
- `SFTCollator(response_canvas=...)`: pad every response to a fixed length
  matching inference; batch padding beyond a sample's canvas is neither
  attended nor maskable. SFT batches also return `content` and
  `content_lengths`.
- `complementary_view`: the complementary masked view of a `forward_process`
  output, with the complement's own mask probability (clamped at
  `min_prob`).
- `next_token_loss`: shifted cross-entropy for an autoregressive auxiliary
  term next to a diffusion objective.
- Prediction fields: `align_prediction_field` and
  `TransformersDenoiserAdapter(prediction_field="shifted")` for Dream-style
  checkpoints; `ModelCapabilities.native_prediction_field`.
- `TimestepQuotaCommitPolicy` (`"timestep_quota"`): Dream's linear-timestep
  quota. Policies may declare `allows_idle_steps`; samplers then bound a block
  by its step budget (`progress_bound`).
- `ClippedLinearSchedule(low, high)`: clipped masking rates.
- `forward_process(tie_trailing_token_id=...)`: trailing EOS runs as one
  masking unit; `forward_process(t_sampling=...)` and `sample_times` for
  stratified / antithetic timesteps.
- `SFTCollator(pad_mode, pad_token_ids, eos_as_one, batch_cutoff, rng)`:
  ignored mask padding, dedicated pad tokens, per-batch random cutoff.
- `cart_weights`: Dream's context-adaptive token weights.
- `BlockSFTCollator` returns `content`, `content_lengths` and `force_mask`;
  `complementary_view(always_masked=...)`.
- `CanvasConfig(stop_at_eos=True)`: fill after the leftmost committed EOS.
- `uniform_forward_process`: uniform-state corruption (process only).
- Integration presets with checkpoint metadata for Dream-v0-Instruct-7B,
  Dream-Coder-v0-Instruct-7B, DiffuCoder-7B-Instruct, iLLaDA-8B-Instruct,
  Fast-dLLM v2 7B, SDAR-8B-Chat, TraDo-8B-Instruct and
  Nemotron-Labs-Diffusion-8B. Forward equivalence with each official
  implementation is not yet tested.
- Opt-in conformance tests against Dream's reference code
  (`DLLM_DREAM_REFERENCE_DIR`).

### Fixed

- `rl.py` docstring used a non-ASCII character.

### Compatibility

- All defaults are unchanged; new batch keys and config fields are additive.

## 1.3.2

Version 1.3.2 establishes `dllm` as a diffusion-specific extension layer over
the mature PyTorch/Transformers ecosystem.

### Added

- `TransformersDenoiserAdapter`, an optional-dependency-free bridge for
  already diffusion-capable Transformers models with explicit prediction-field
  and topology capabilities.
- Executable denoiser and cache-contract validation helpers.
- Composable `model`, `recipe`, and `integration` presets with discovery
  metadata, conflict detection, and explicit overrides.
- Adapter, preset, optional Transformers, and multi-version CI coverage.

### Changed

- Full-canvas sampling uses the structured denoiser boundary when a model
  implements it, while preserving the raw callable path.
- Reference model capabilities now declare same-position prediction.
- Presets cover reference MHA/GQA/RoPE models, MDLM/SFT/transfer/threshold/
  semi-AR/cache/self-speculation/trajectory recipes, and LLaDA integration.
- Project documentation now distinguishes the algorithm kernel from model
  loading, distributed training, and serving infrastructure.

### Compatibility

- `small-mha`, `small-gqa`, and `llada-8b` retain their exact configuration
  values.
- Existing callable models and all 1.3.1 training, generation, and trajectory
  schemas remain supported.
- The adapter does not add a mandatory Transformers dependency and does not
  claim to convert autoregressive weights into a diffusion model.

## 1.3.1

Version 1.3.1 consolidates the 1.3 generation architecture without adding a
new decoding method.

### Added

- `BlockCacheDenoiser` and `PrefixCacheDenoiser` structural protocols for
  cache-capable sampler integrations.
- `DiffusionTransformer.build_approximate_prefix_cache(...)`, which owns the
  windowed full-canvas approximation and its provenance.
- `EXACT_ORDERED`, the precise cache semantic for causal, fixed-block, and
  arbitrary ordered-prefix extension.

### Changed

- Canvas and blockwise cache paths now depend on structural protocols instead
  of checking for the reference Transformer class.
- The reference `TopologySelfSpecBackend` moved to
  `dllm.sampling.backends`; the framework-neutral state machine no longer
  imports model code.
- Quota and threshold policies now reuse the public selector primitives with
  an explicit candidate mask; suppressed `-inf` scores no longer duplicate
  selection logic or cause ambiguous membership.
- Exact caches reject extensions whose valid groups do not strictly follow
  the cached groups, preventing an invalid speed path from being mislabeled
  as exact.
- The root wildcard API now favors common workflows. Advanced extension
  records and resolver helpers remain available from `dllm.sampling`, and
  their existing direct root attributes remain import-compatible.

### Compatibility

- Existing high-level imports and the legacy two-argument selector calls are
  unchanged.
- `EXACT_BLOCK_CAUSAL` remains available for callers naming that specific
  regime.
- Model state dictionaries and training, generation, and RL tensor outputs
  are unchanged; cache metadata now names the broader ordered invariant.

## 1.3.0

Version 1.3 separates generation decisions from sampler control flow and adds
a model-independent linear self-speculation state machine.

### Added

- `CommitPolicy`, `CommitState`, and `CommitDecision` contracts.
- `QuotaCommitPolicy` and `ThresholdCommitPolicy` built-in strategies.
- Optional position-selection action log-probabilities from custom policies
  into recorded trajectories.
- `SelfSpecBackend` and `generate_self_speculative` for causal
  seed/draft/verify/accept orchestration.
- `TopologySelfSpecBackend`, a reference backend for the topology-aware
  `DiffusionTransformer`.
- Non-mutating `KVCache.crop(...)` with provenance preservation.

### Changed

- Full-canvas and incremental samplers now share the same commit-policy path.
- `CanvasConfig.commit` and `BlockwiseConfig.commit` accept custom policy
  objects in addition to string shorthands.
- Invalid zero-step configurations and policies that stall or select
  non-candidate positions now raise explicit errors.

### Compatibility

- `"transfer"` and `"threshold"` retain their 1.2 behavior and defaults.
- Existing sampler outputs, model state dictionaries, and downstream import
  paths are unchanged.
- Self-speculation is opt-in and adds no framework dependency.

## 1.2.0

Version 1.2 makes dependency structure and model execution explicit without
changing the default 1.1 forward or sampling APIs.

### Added

- `AttentionTopology`, an ordered-group representation covering
  bidirectional, causal, block-causal, prefix, and custom segmented attention.
- Explicit `position_ids` and `inputs_embeds` support in the reference
  transformer.
- Framework-neutral `DenoiserInput`, `DenoiserOutput`, `Denoiser`, and
  `ModelCapabilities` contracts.
- `CacheSemantics` plus position, validity, and topology provenance in
  `KVCache`.
- Structured `denoise(...)` and `return_dict=True` execution paths.

### Changed

- Full, causal, and block-causal execution now share one topology compiler.
- `build_kv_cache` and `forward_block` preserve logical positions and ordered
  groups across committed blocks.
- The full-canvas prefix cache declares its approximation explicitly.
- The Hugging Face wrapper accepts explicit positions and attention topology.

### Compatibility

- `model(input_ids)` still returns a logits tensor.
- `model(..., return_kvs=True)` and `forward_block(...)` still return their
  existing tuples.
- `block_causal_bias(...)` remains available as a raw-mask compatibility
  wrapper.
- Existing state-dict parameter names and model configuration fields are
  unchanged.

## 1.1.0

- Added portable trajectory records with compact top-k predictive
  distributions and selection-action log-probabilities.
- Separated model-free trajectory state reconstruction from differentiable
  policy scoring.
- Added composable masked cross-entropy reductions and a token-level clipped
  PPO primitive.

## 1.0.0

- Initial self-contained toolkit for masked diffusion training, full-canvas
  and blockwise sampling, likelihood evaluation, trajectory scoring, and a
  reference Transformer with exact block-causal caching.
