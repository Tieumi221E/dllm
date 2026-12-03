# dllm

A compact **discrete diffusion language model (dLLM) algorithm and semantics
layer** for training objectives, inference, evaluation, and post-training. It
is designed to extend the mature PyTorch/Transformers ecosystem, not replace
its training and serving stack.

Every functional default follows an authoritative reference implementation
(see [References](#references)); every documented alternative is an explicit
switch, never a silent behaviour change.

```
dllm/
  schedules.py      noise schedules (linear eps / cosine) with consistent ELBO weights
  masking.py        forward noising process + random-length trick
  loss.py           diffusion_loss (explicit normalizations) + MC likelihood
  data.py           PretrainCollator / SFTCollator / BlockSFTCollator
  topology.py       ordered bidirectional / causal / block-causal dependencies
  execution.py      exactness metadata shared by cache implementations
  adapters/         framework bridges with explicit prediction/topology contracts
  models/           denoiser/cache protocols, topology-aware reference model,
                    exact ordered-prefix KV cache, HF wrapper
  sampling/         full-canvas / incremental / self-speculative generation,
                    commit policies, reference backends, trajectory recording
  rl.py             trajectory state reconstruction + differentiable PPO primitives
  presets.py        composable model / recipe / integration presets
  validation.py     executable denoiser and cache-contract checks
tests/              semantic, adapter, preset, and compatibility tests
```

The stable core owns reusable dLLM
mechanisms; model/framework integrations are adapters, while datasets,
task-specific rewards, and complete experiment loops stay downstream.
See [Changelog](CHANGELOG.md) for versioned API changes.

The package root exposes the common training and generation workflows.
Extension contracts and lower-level helpers live in `dllm.models` and
`dllm.sampling`; existing direct root imports remain available for
compatibility, but wildcard imports stay intentionally compact.

## Install

```bash
pip install -e .          # add [hf] for the transformers wrapper
pytest -q tests/
```

## Quickstart

### Pretraining step

```python
from dllm import PretrainCollator, diffusion_loss

collator = PretrainCollator(mask_token_id=MASK, pad_token_id=PAD,
                            random_length_prob=0.01)      # variable-length trick
batch = collator(list_of_token_id_lists)
logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])
loss = diffusion_loss(logits, batch["clean_ids"], batch["masked_indices"],
                      batch["p_mask"], norm="tokens")     # sum(CE/p) / (B*L)
```

### SFT step (prompt clean, EOS-padding protocol)

```python
from dllm import SFTCollator
collator = SFTCollator(mask_token_id=MASK, eos_token_id=EOS)
batch = collator([{"prompt_ids": p, "response_ids": r}, ...])
logits = model(batch["input_ids"])
loss = diffusion_loss(logits, batch["clean_ids"], batch["masked_indices"],
                      batch["p_mask"], norm="answer", maskable=batch["maskable"])
```

With a fixed generation length at inference, pad every response to that
length and keep the padding out of the denominator:

```python
collator = SFTCollator(mask_token_id=MASK, eos_token_id=EOS, response_canvas=64)
batch = collator(samples)
loss = diffusion_loss(logits, batch["clean_ids"], batch["masked_indices"],
                      batch["p_mask"], norm="content",
                      maskable=batch["maskable"], content=batch["content"])
```

Under `norm="answer"` a response of n tokens on a canvas of L positions is
weighted n/L of what it would get from a per-token mean; `norm="content"`
removes that dilution (see the switch reference and design notes).

### Semi-AR block SFT

```python
from dllm import BlockSFTCollator
collator = BlockSFTCollator(MASK, EOS, PAD, block_length=32,
                            canvas="truncated")   # or "full"
batch = collator(samples)
loss = diffusion_loss(model(batch["input_ids"]), batch["clean_ids"],
                      batch["masked_indices"], batch["p_mask"],
                      norm="answer", maskable=batch["maskable"])   # bound-consistent
# uniform weighting variant: diffusion_loss(..., importance_weight=False,
#                                            norm="masked")
```

To make the truncated regime exactly KV-cache-consistent at inference, train
with an ordered block topology:

```python
from dllm import AttentionTopology

topology = AttentionTopology.from_boundaries(
    [prompt_length, prompt_length + 32, prompt_length + 64],
    length=batch["input_ids"].shape[1],
    batch_size=batch["input_ids"].shape[0],
    device=batch["input_ids"].device,
)
logits = model(batch["input_ids"], topology=topology)
```

`dllm.sampling.block_causal_bias` remains as a compatibility wrapper for
training code that expects a raw additive mask.

### Attention and model contracts

```python
from dllm import AttentionTopology, DenoiserInput

# Same model, different dependency structure. Tokens inside one group are
# bidirectional; a query in group g sees keys in groups <= g.
topology = AttentionTopology.block_causal(
    block_size=32, batch_size=input_ids.shape[0],
    length=input_ids.shape[1], device=input_ids.device,
)
position_ids = logical_positions  # independent of padded tensor columns
logits = model(input_ids, position_ids=position_ids, topology=topology)

# Framework-neutral structured output and capability discovery.
out = model.denoise(DenoiserInput(
    input_ids=input_ids,
    position_ids=position_ids,
    topology=topology,
    use_cache=True,
))
print(model.capabilities, out.logits.shape, out.cache.semantics)
```

`AttentionTopology.bidirectional`, `.causal`, `.block_causal`, and
`.from_boundaries` compile to the same low-level SDPA mask contract.
`forward` still returns a logits tensor by default, and `return_kvs=True`
still returns the 1.1 `(logits, kvs)` tuple.

### External Transformers denoisers

Already diffusion-capable Transformers models can enter the same structured
boundary without changing their checkpoint code:

```python
from transformers import AutoModelForMaskedLM
from dllm.adapters import TransformersDenoiserAdapter

hf_model = AutoModelForMaskedLM.from_pretrained(checkpoint)
model = TransformersDenoiserAdapter(
    hf_model,
    prediction_field="same_position",
    default_topology="bidirectional",
)
```

The adapter normalizes inputs, outputs, and declared capabilities. It does
not turn an autoregressive checkpoint into a diffusion model: a
`prediction_field="next_token"` model remains useful for causal verification
or integration tests, but is rejected by full-canvas diffusion sampling.
Model-specific attention switching and cache semantics stay in explicit
adapter hooks.

AR-initialized denoisers such as Dream, DiffuCoder and Fast-dLLM v2 keep the
source model's next-token head: output row `i` predicts position `i + 1`.
Declare them with `prediction_field="shifted"`; `denoise()` then returns
aligned same-position logits (`align_prediction_field`), so the samplers,
losses and trajectory tools apply unchanged. Dream's own decoding schedule
is `commit=TimestepQuotaCommitPolicy()` (`"timestep_quota"`), which matches
the reference `diffusion_generate` step by step:

```python
model = TransformersDenoiserAdapter(
    dream, prediction_field="shifted", default_topology="bidirectional"
)
out = generate_canvas(model, prompt, MASK, CanvasConfig(
    gen_length=256, steps=256, commit="timestep_quota",
    allow_mask_prediction=True,
))
```

`list_presets(category="integration")` lists checkpoint metadata (mask, EOS
and pad ids, prediction field, topology, block length, licence, revision)
read from each checkpoint's own files.

### Sampling

```python
from dllm import CanvasConfig, generate_canvas

out = generate_canvas(model, prompt_ids, MASK, CanvasConfig(
    gen_length=256, block_length=32, steps=128,
    temperature=0.0, commit="transfer",     # top-k quota commit
    eos_token_id=EOS))
print(out.responses[0])                      # EOS-stripped token ids
```

Fast paths: `CanvasConfig(prefix_cache=True, further_horizon=64)` (windowed
prefix cache), `commit="threshold", threshold=0.9` (confidence-threshold
parallel decoding), or `generate_blockwise(...)` for truncated-canvas models
(exact KV cache, per-sample EOS early exit).

Quota and threshold are built-in `CommitPolicy` implementations rather than
sampler branches. `commit="transfer"` and `commit="threshold"` remain stable
shorthands; a custom policy can return a `CommitDecision` with an optional
position-selection log-probability for trajectory learning. Import the
extension types from `dllm.sampling`.

### Linear self-speculation

Hybrid checkpoints that support causal next-token prediction and
bidirectional within-block drafting can use the same weights for both:

```python
from dllm import (
    SelfSpecConfig,
    TopologySelfSpecBackend,
    generate_self_speculative,
)

backend = TopologySelfSpecBackend(model, draft_shift=True)
out = generate_self_speculative(
    backend,
    prompt_ids,
    MASK,
    SelfSpecConfig(max_new_tokens=256, block_length=32),
)
print(out.sequences[0], out.stats.draft_acceptance)
```

The default is a one-pass diffusion draft
(`commit="threshold", threshold=0.0`). Every block is then checked causally;
only the longest matching prefix plus one verifier token is accepted. The
emitted sequence therefore equals the backend's greedy causal sequence under
the same token-suppression and stopping rules. Model-specific attention
switches, LoRA routing, and framework cache types belong in a
`SelfSpecBackend`, not in the orchestration loop. The reference backend
currently requires batch size 1 because exact variable-length acceptance
needs a ragged or paged cache for batching.

### Likelihood evaluation

```python
from dllm import mc_conditional_nll
r = mc_conditional_nll(lambda ids: model(ids), prompt, response, MASK,
                       num_samples=128)
print(r["nll_per_token"])
```

### RL log-probs (trajectory decomposition)

```python
from dllm import trajectory_logprobs
out = generate_blockwise(model, prompt, MASK, cfg, num_samples=8)
steps = trajectory_logprobs(model, prompt, out.canvas[0, Lp:],
                            out.step_map[0], MASK, block_length=32,
                            canvas="incremental",   # MUST match the rollout regime
                            temperature=cfg.temperature)
```

The result equals the log-probabilities the rollout sampled from. Pass the
model itself: `generate_blockwise` is block-causal, and a plain callable such
as `lambda ids: model(ids)` would score the tokens with bidirectional
attention. `collapse="block"` (or an integer) merges commit steps to save
forward passes and is an approximation.

Pass `with_grad=True` when the returned log-probabilities are part of a policy
objective. `trajectory_states(...)` exposes the model-free reconstruction
separately, and `ppo_clip_objective(...)` provides the token-level clipped PPO
term without taking ownership of backward or optimizer steps.

### Trajectory data for constrained-order training

```python
out = generate_canvas(model, prompt, MASK,
                      CanvasConfig(..., temperature=0.6, record_trace=True,
                                   trace_topk=8))
traj = out.traces[0]
traj.content_logprob_mean(EOS)   # ELBO-proxy selection score
traj.step_map                    # commit order -> (x_t, x_0) training pairs
traj.summary(EOS)                # rollout progress/confidence/log-prob stats
```

### Composable presets

Presets keep model shape, algorithm recipe, and checkpoint integration as
independent axes:

```python
from dllm import compose_presets

cfg = compose_presets(
    "model/ref-small-gqa-rope",
    "recipe/full-threshold",
    overrides={"canvas": {"gen_length": 128}},
)
```

Composition rejects conflicting fields unless the caller supplies an explicit
override. The legacy `small-mha`, `small-gqa`, and `llada-8b` presets retain
their exact 1.3.1 values.

## Switch reference

| Knob | Default (authoritative) | Alternatives |
|---|---|---|
| loss norm | `"tokens"` (pretrain), `"answer"` (SFT) | `"content"` (SFT, per-sample response length without padding); `"maskable"`; `"masked"` (uniform weighting only - the biased 1/p combination is rejected) |
| SFT canvas | pad to the batch's longest pair | `response_canvas=L` (fixed generation length; batch padding neither attended nor maskable) |
| complementary masking | off | `complementary_view(clean_ids, masking, MASK, maskable)` (each position masked in exactly one of two views) |
| autoregressive auxiliary term | none | `next_token_loss(logits, target_ids, selected)` (caller supplies causal-attention logits) |
| loss weight | `1/p` (bound-consistent) | `importance_weight=False` (uniform block SFT) |
| schedule | `LinearSchedule(eps=1e-3)` | `CosineSchedule` (weight derived consistently); `ClippedLinearSchedule(low, high)` (rate uniform on [low, high]; BD3-LM, Dream `q_sample(min, max)`) |
| t sampling | i.i.d. uniform | `t_sampling="stratified"` / `"antithetic"` (`sample_times`; marginally uniform, lower variance). Non-uniform t without re-weighting is not a likelihood bound; use a schedule instead |
| corruption | absorbing mask (`forward_process`) | `uniform_forward_process` (uniform-state replacement, DiffusionGemma / Sumi; samplers do not decode it yet) |
| token weight | `1/p` | `cart_weights(masked)` with `masked_cross_entropy(token_weight=..., reduction="token_mean")` (Dream CART) |
| SFT padding | EOS, maskable, in the loss | `pad_mode="mask_ignored"` (Fast-dLLM v2), `pad_mode="dedicated"` + `pad_token_ids` (Rainbow / Void); `eos_as_one=True` (Dream `treat_eos_as_one`); `batch_cutoff=True` (Dream per-batch random cutoff) |
| block SFT | answer norm | `content` / `force_mask` in the batch; `complementary_view(..., always_masked=batch["force_mask"])` |
| prediction field | `"same_position"` | `"shifted"` (Dream-style, aligned by the adapter); `"next_token"` (AR, rejected by diffusion sampling) |
| min_one_mask | off | on (tiny-batch efficiency; slight bias) |
| EOS in SFT | maskable, learnable, counted | `non_maskable_ids` (EOS-collapse mitigation for tiny models) |
| commit | `"transfer"` (top-k quota) | `"threshold"` (parallel decoding), `"timestep_quota"` (Dream; may idle on early steps), custom `CommitPolicy` |
| EOS at inference | EOS is a normal token, stripped afterwards | `suppress_eos_logits`, `suppress_eos_confidence` (LLaDA), `stop_at_eos` (fill after the leftmost committed EOS; VoidPadding) |
| temperature | `"gumbel"` fp64 | `"multinomial"` (same distribution, softmax(logits/T)) |
| confidence | `"prob"` raw-softmax | `"margin"`, `"neg_entropy"`, `"random"` |
| canvas | full canvas (`generate_canvas`) | incremental (`generate_blockwise`) - truncated-canvas regime |
| blockwise attention | block-causal (ordered-prefix KV cache exact; `use_cache` is speed-only) | - |
| topology | bidirectional ordered group 0 | causal, fixed block, arbitrary ordered boundaries, raw mask escape hatch |
| positions | `"learned"` | `"rope"` (recommended for new training) |
| attention | GQA (`num_kv_heads`) or MHA; optional `attn_bias`/`ff_bias` | |

## Design notes (pitfalls this API prevents)

- **Normalization**: the 1/p-importance-weighted sum must be normalized by a
  *fixed* denominator (total tokens, or per-sample answer length), never by
  the realized mask count - and never both per-sample-count-divided *and*
  1/p-weighted (that up-weights low-noise samples by ~1/t).
- **Padding dilution**: `"answer"` counts EOS padding in the per-sample
  denominator. With a fixed canvas much longer than the responses, the
  response's share of the signal is n/L. `"content"` keeps a fixed
  per-sample denominator (the response length), so it stays bound-consistent
  while removing the dilution; this matters whenever a diffusion model is
  compared against an autoregressive one trained with a per-token mean.
- **Prediction alignment**: a shifted checkpoint read as same-position
  decodes every token one position off. The field is declared once, at the
  adapter, and every downstream tool consumes aligned logits.
- **Canvas consistency**: a bidirectional model's logits depend on whether
  future [MASK] tokens are present. Training collator, sampler, and RL
  log-prob reconstruction must share one canvas regime; the API names it
  explicitly everywhere (`canvas="truncated" | "full"`).
- **Cache honesty**: `generate_blockwise`'s cache is exact for its ordered
  prefix dependency (block-causal by construction, tested against an explicit
  staircase mask);
  `generate_canvas(prefix_cache=True)` is a windowed approximation of the
  fully bidirectional canvas. Cache objects carry this exact/approximate
  provenance instead of hiding a semantic change behind a speed flag.
- **Dependency vs layout**: logical positions, padding, and attention groups
  are separate tensors. Left padding or a future edit process therefore does
  not need to pretend that physical columns are semantic positions.
- **No silent failures**: position overflow raises instead of clamping;
  padded prompts carry their mask through the KV cache; the mask token is
  never predictable unless explicitly allowed.
- **Draft/verify exactness**: self-speculative drafts may be stochastic, but
  accepted tokens are causal-verifier tokens. Cache cropping discards every
  rejected suffix instead of allowing a draft to leak into later steps.

## Verification

`pytest -q tests/` covers numeric equality with reference objectives, ordered
topology, exact and approximate cache contracts, padding and position
invariance, cache-on/off generation equality, trajectory and policy scoring,
self-speculation, preset composition, adapter capability failures, an optional
tiny Transformers integration, and exact recovery of log V by the Monte Carlo
likelihood estimator on a uniform-logits model.

Conformance with Dream's reference code runs when `DLLM_DREAM_REFERENCE_DIR`
points to unmodified copies of Dream's `generation_utils.py`, `gen_utils.py`
and `fsdp_sft_trainer.py` (see `tests/_dream_reference.py`): decoding step by
step, `q_sample` masking (clipped rates and `treat_eos_as_one`) bit for bit,
and the CART weight matrix bit for bit. Without the files these tests skip.

## References

The defaults of this toolkit follow these works; the mapping is noted in the
switch table above.

- **LLaDA** - Nie et al., *Large Language Diffusion Models*,
  [arXiv:2502.09992](https://arxiv.org/abs/2502.09992);
  [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA).
  Training objective and normalizations (Eq. 3/5), MC likelihood estimator
  (Eq. 6), transfer-top-k reverse process, Gumbel-max sampling, EOS protocol,
  random-length pretraining trick.
- **TraceRL / dLLM-RL** - Wang et al.,
  [arXiv:2509.06949](https://arxiv.org/abs/2509.06949);
  [Gen-Verse/dLLM-RL](https://github.com/Gen-Verse/dLLM-RL).
  Trajectory-decomposed RL log-probabilities, windowed prefix cache,
  margin/neg-entropy confidence, full-canvas block-SFT construction.
- **Fast-dLLM** - Wu et al.,
  [arXiv:2505.22618](https://arxiv.org/abs/2505.22618);
  [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM).
  Confidence-threshold parallel decoding; block-level caching.
- **Nemotron-Labs-Diffusion** -
  [NVlabs/Nemotron-Labs-Diffusion](https://github.com/NVlabs/Nemotron-Labs-Diffusion).
  Single-model causal/diffusion mode switching and linear self-speculation.
- **dllm** - [ZHZisZZ/dllm](https://github.com/ZHZisZZ/dllm).
  Schedule/weight formulation (w(t) = -alpha'/(1-alpha)) and normalization options.
- Low-precision Gumbel-max degradation (float64 rationale):
  [arXiv:2409.02908](https://arxiv.org/abs/2409.02908).

## License

MIT. See [LICENSE](LICENSE).
