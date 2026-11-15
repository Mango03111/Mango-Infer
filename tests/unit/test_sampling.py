from types import SimpleNamespace

import pytest
import torch

from mango.compute.sampling import filtered_probabilities, sample_batch
from mango.sampling import SamplingParams, resolve_sampling


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": -1},
        {"top_k": True},
        {"top_k": 2.5},
        {"top_p": 0},
        {"top_p": 1.1},
        {"min_p": -0.1},
        {"min_p": 1.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": -1},
        {"max_new_tokens": 0},
        {"max_new_tokens": False},
        {"ignore_eos": "true"},
        {"seed": -1},
        {"seed": 2**63},
        {"seed": True},
        {"temperature": True},
    ],
)
def test_invalid_sampling_parameters(kwargs):
    with pytest.raises((ValueError, TypeError)):
        SamplingParams(**kwargs)


def test_legacy_resolution_defaults_and_conflicts():
    assert resolve_sampling().max_new_tokens == 16
    params = SamplingParams(7, 0.7, 3, 0.8, 0.1, True, 17)
    assert resolve_sampling(params, max_new_tokens=7) is params
    with pytest.raises(ValueError, match="conflict"):
        resolve_sampling(params, temperature=0)
    with pytest.raises(TypeError):
        resolve_sampling({})


def probabilities(params):
    # Original probability mass is .5, .3, .15, .05.
    values, indices = filtered_probabilities(torch.tensor([0.5, 0.3, 0.15, 0.05]).log(), params)
    out = torch.zeros(4)
    out[indices if indices is not None else torch.arange(4)] = values / values.sum()
    return out


def test_filter_order_and_threshold_crossing():
    torch.testing.assert_close(
        probabilities(SamplingParams(temperature=1, top_k=2)), torch.tensor([0.625, 0.375, 0, 0])
    )
    torch.testing.assert_close(
        probabilities(SamplingParams(temperature=1, min_p=0.4)), torch.tensor([0.625, 0.375, 0, 0])
    )
    # .7 threshold retains the crossing token (.3), rather than only .5.
    torch.testing.assert_close(
        probabilities(SamplingParams(temperature=1, top_p=0.7)), torch.tensor([0.625, 0.375, 0, 0])
    )
    torch.testing.assert_close(
        probabilities(SamplingParams(temperature=1, top_k=3, min_p=0.4, top_p=0.6)),
        torch.tensor([1.0, 0, 0, 0]),
    )
    torch.testing.assert_close(
        probabilities(SamplingParams(temperature=1, top_p=1e-8)), torch.tensor([1.0, 0, 0, 0])
    )


def request(params, seed=None, device="cpu"):
    return SimpleNamespace(
        temperature=params.temperature,
        sampling_params=params,
        generator=torch.Generator(device=device).manual_seed(seed or 19),
    )


def test_greedy_filters_and_seed_are_bypassed():
    params = SamplingParams(temperature=0, top_k=2, min_p=1, top_p=0.1)
    logits = torch.tensor([[0.0, 3, 1], [4.0, -1, 0]])
    torch.testing.assert_close(
        sample_batch(logits, [request(params), request(params)]), torch.tensor([1, 0])
    )


def test_seeded_request_is_independent_of_batch_members_and_global_rng():
    params = SamplingParams(temperature=0.8, top_k=4, top_p=0.9, min_p=0.01, seed=17)
    single, mixed = request(params, 17), request(params, 17)
    unrelated = request(SamplingParams(temperature=1), 3)
    logits = torch.tensor([1.0, 0.8, 0.6, 0.2, -2])
    for _ in range(30):
        expected = sample_batch(logits[None], [single])[0]
        torch.rand(100)
        actual = sample_batch(torch.stack([logits, logits]), [unrelated, mixed])[1]
        assert actual == expected


def test_probability_empirical_distribution_and_tiny_temperature():
    params = SamplingParams(temperature=1, top_k=2)
    probs, indices = filtered_probabilities(torch.tensor([0.5, 0.3, 0.15, 0.05]).log(), params)
    samples = indices[
        torch.multinomial(
            probs, 20000, replacement=True, generator=torch.Generator().manual_seed(17)
        )
    ]
    assert abs(float((samples == 0).float().mean()) - 0.625) < 0.015
    assert set(samples.tolist()) == {0, 1}
    probs, _ = filtered_probabilities(
        torch.tensor([1.0, 0.0, -1]), SamplingParams(temperature=1e-300)
    )
    assert torch.isfinite(probs).all() and probs.argmax() == 0
