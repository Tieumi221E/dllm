"""Reconstructed log-probabilities equal those the rollout sampled from."""

import pytest
import torch

import dllm.sampling.blockwise as blockwise_module
import dllm.sampling.canvas as canvas_module
from dllm import (
    BlockwiseConfig,
    CanvasConfig,
    DiffusionTransformer,
    generate_blockwise,
    generate_canvas,
    trajectory_logprobs,
)
from dllm.sampling.utils import sample_candidates

V, MASK, PAD = 48, 47, 46
PROMPT, GEN, BLOCK = 5, 16, 8
TEMPERATURE = 0.7


def context_sensitive_model():
    torch.manual_seed(3)
    model = DiffusionTransformer(
        vocab_size=V,
        max_position_embeddings=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(3)  # make logits depend visibly on the context
    return model


def rollout(regime, sampling, monkeypatch):
    """Sample once and keep the log-probs of every drawn candidate."""
    module = canvas_module if regime == "full" else blockwise_module
    drawn = []

    def spy(logits, temperature, mode, generator):
        tokens = sample_candidates(logits, temperature, mode, generator)
        logp = torch.log_softmax(logits.float() / temperature, dim=-1)
        drawn.append(logp.gather(-1, tokens.unsqueeze(-1))[0, :, 0])
        return tokens

    monkeypatch.setattr(module, "sample_candidates", spy)
    model = context_sensitive_model()
    prompt = torch.arange(PROMPT)
    common = dict(
        gen_length=GEN,
        block_length=BLOCK,
        temperature=TEMPERATURE,
        sampling=sampling,
        suppress_token_ids=(PAD,),
    )
    generator = torch.Generator().manual_seed(1)
    if regime == "full":
        config = CanvasConfig(steps=8, **common)
        out = generate_canvas(model, prompt, MASK, config, generator=generator)
    else:
        config = BlockwiseConfig(steps_per_block=4, **common)
        out = generate_blockwise(model, prompt, MASK, config, generator=generator)
    step_map = out.step_map[0]
    expected = torch.stack(
        [drawn[int(step)][i % BLOCK] for i, step in enumerate(step_map)]
    )
    return model, prompt, out.canvas[0, PROMPT:], step_map, expected


def reconstruct(model, prompt, gen, step_map, regime, **kwargs):
    steps = trajectory_logprobs(
        model,
        prompt,
        gen,
        step_map,
        MASK,
        block_length=BLOCK,
        canvas=regime,
        suppress_token_ids=(PAD,),
        **kwargs,
    )
    out = torch.full((GEN,), float("nan"))
    for step in steps:
        out[step.positions - PROMPT] = step.logp
    return out


@pytest.mark.parametrize("sampling", ["gumbel", "multinomial"])
@pytest.mark.parametrize("regime", ["full", "incremental"])
def test_reconstruction_equals_behavior_policy(regime, sampling, monkeypatch):
    *run, expected = rollout(regime, sampling, monkeypatch)
    got = reconstruct(*run, regime, temperature=TEMPERATURE)
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("regime", ["full", "incremental"])
def test_block_collapse_and_wrong_temperature_are_detectable(regime, monkeypatch):
    *run, expected = rollout(regime, "gumbel", monkeypatch)
    merged = reconstruct(*run, regime, temperature=TEMPERATURE, collapse="block")
    assert (merged - expected).abs().max() > 0.05
    wrong_t = reconstruct(*run, regime)
    assert (wrong_t - expected).abs().max() > 0.05


def test_plain_callable_must_apply_block_causal_attention(monkeypatch):
    model, *run, expected = rollout("incremental", "gumbel", monkeypatch)
    got = reconstruct(
        lambda ids: model(ids), *run, "incremental", temperature=TEMPERATURE
    )
    assert (got - expected).abs().max() > 0.05


def test_greedy_rollouts_have_no_token_logprob(monkeypatch):
    *run, _ = rollout("full", "gumbel", monkeypatch)
    with pytest.raises(ValueError, match="temperature"):
        reconstruct(*run, "full", temperature=0.0)


@pytest.mark.parametrize("sampling", ["gumbel", "multinomial"])
def test_both_sampling_modes_draw_from_tempered_softmax(sampling):
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    n = 200_000
    generator = torch.Generator().manual_seed(0)
    tokens = sample_candidates(logits.expand(1, n, 4), 0.5, sampling, generator)
    frequency = torch.bincount(tokens[0], minlength=4) / n
    torch.testing.assert_close(
        frequency, torch.softmax(logits / 0.5, -1), atol=5e-3, rtol=0
    )
