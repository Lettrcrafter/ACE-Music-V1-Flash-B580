"""One DSpark round: propose a block, verify it once, keep the part the target agrees with.

The round is the reason the draft model exists, and it is exact: greedy rounds commit exactly
the tokens one-at-a-time decoding would, and sampled rounds commit tokens drawn from the
target's own truncated distribution. The accept test below is standard speculative sampling, so
a wider block changes how many tokens a round costs, never what it produces.

Layout of a round. ``anchor`` is the token the previous round drew but has not run through the
target yet, so the cache holds everything before it:

    cache ......... | anchor  d0  d1  d2 ... d(k-1)
    verify rows       0      1   2   3       k

Row ``i`` of the verification forward holds the token at row ``i``, so the target's row ``0``
predicts ``d0`` and row ``k`` predicts the token after the last draft (the bonus token). A round
commits the accepted drafts plus that bonus token; the anchor and the accepted drafts stay in the
cache, and the bonus token becomes the next round's anchor.
"""

import torch
import torch.nn.functional as F

from .dspark import DSparkDrafter  # noqa: F401  (re-exported for callers that build rounds)


class SplitVocabEmbedAdapter:
    """Adapter presenting a CPU embedding table to ``DSparkDrafter`` when ``split_vocab`` is active.

    ``DSparkDrafter.draft`` reads ``self.embed.weight.device`` to allocate its tiny block token
    buffer and invokes ``self.embed(block)``. When ``NanoVLLMRunner`` parks the full embedding
    table on CPU (``runner.model.embed is None``), this adapter performs the CPU lookup and
    transfers only the ``[count, hidden]`` slice to the target device.
    """

    def __init__(self, embed_cpu: torch.Tensor, device: torch.device):
        self._embed_cpu = embed_cpu
        self._device = torch.device(device)
        # Zero-byte device tensor so ``self.embed.weight.device`` works without allocating VRAM.
        self.weight = torch.empty(0, dtype=embed_cpu.dtype, device=self._device)

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = token_ids.to("cpu", non_blocking=False)
        return F.embedding(ids_cpu, self._embed_cpu).to(self._device, non_blocking=True)


def embed_for_drafter(runner):
    """Return an embedding callable compatible with ``DSparkDrafter`` for ``runner``."""
    model = getattr(runner, "model", None)
    if model is not None and getattr(model, "embed", None) is not None:
        return model.embed
    embed_cpu = getattr(runner, "_embed_cpu", None)
    if embed_cpu is not None:
        return SplitVocabEmbedAdapter(embed_cpu, runner.device)
    return None


def validate_drafter_compatibility(drafter, *, layout_len: int, hidden_size: int) -> None:
    """Raise ``ValueError`` if ``drafter`` does not match the target backbone's geometry."""
    if int(drafter.width) != int(hidden_size):
        raise ValueError(
            f"DSpark drafter hidden_size={drafter.width} does not match target hidden_size={hidden_size}"
        )
    if not drafter.taps:
        raise ValueError("DSpark drafter declares no tap layers")
    bad_taps = [tap for tap in drafter.taps if not (0 <= int(tap) < int(layout_len))]
    if bad_taps:
        raise ValueError(
            f"DSpark drafter tap layers {bad_taps} are out of range for target layout length {layout_len}"
        )
    expected_in = len(drafter.taps) * int(hidden_size)
    if int(drafter.fc.in_features) != expected_in:
        raise ValueError(
            f"DSpark drafter fc expects {drafter.fc.in_features} features, "
            f"target taps produce {expected_in}"
        )


def tap_buffer(order):
    """The dict to hand ``runner.prefill``/``extend``: the target fills the keys it is given."""
    return {visit: None for visit in order}


def tap_features(taps, order):
    """``{layer: [1, rows, width]}`` -> ``[rows, len(order) * width]``, concatenated in order."""
    try:
        return torch.cat([taps[visit] for visit in order], dim=-1)[0]
    except KeyError as missing:
        raise KeyError(f"the target did not report a tap at layer {missing}; the drafter reads {list(order)}") from None


def _commit(runner, drafter, accepted, anchor, tokens, taps):
    """Keep the anchor and the accepted drafts, and tell the drafter about them."""
    runner.commit(accepted + 1, [anchor] + tokens)
    drafter.append(tap_features(taps, drafter.taps)[: accepted + 1])


@torch.inference_mode()
def greedy_round(runner, drafter, anchor, *, count=None, taps=None):
    """Propose, verify and accept a block under greedy decoding.

    Returns ``(committed, accepted, drafted)``: the token ids this round adds, how many drafts
    were accepted, and how many were proposed. A fully accepted block commits one token more
    than it drafted — the bonus token of the verification pass.
    """
    taps = tap_buffer(drafter.taps) if taps is None else taps
    tokens, rows, _ = drafter.draft(anchor, lambda row: (row.argmax(dim=-1), None), count)
    best = runner.verify([anchor] + tokens, taps).argmax(dim=-1).tolist()
    accepted = 0
    for index, row in enumerate(rows):
        # Row ``i`` holds draft ``i`` and scores draft ``i + 1``.
        if row != best[index]:
            break
        accepted += 1
    committed = tokens[:accepted] + [int(drafter.token_of(best[accepted]))]
    _commit(runner, drafter, accepted, anchor, tokens, taps)
    return committed, accepted, len(tokens)


@torch.inference_mode()
def sampled_round(
    runner,
    drafter,
    anchor,
    *,
    probs=None,
    slot_probs=None,
    sample,
    count=None,
    taps=None,
    generator=None,
):
    """Propose, verify and accept a block under the stage's sampling recipe.

    Two probability callables are supported:
      * ``probs(logits_2d)`` maps ``[rows, vocabulary]`` to truncated probabilities for
        position-independent recipes;
      * ``slot_probs(logits_1d, slot_index, extra_tokens)`` maps one row of logits to
        truncated probabilities conditioned on the tentative prefix ``extra_tokens`` drafted
        for earlier slots in the same round (preserving exact window repetition penalty and
        position-dependent schedules across every slot).

    Both the draft and the verifier use the same probability callable so ``q`` and ``p``
    define distributions over the exact same vocabulary rows and history, keeping the
    speculative rejection test exact.
    """
    if slot_probs is None and probs is None:
        raise ValueError("sampled_round requires either probs or slot_probs")
    taps = tap_buffer(drafter.taps) if taps is None else taps

    if slot_probs is not None:
        proposed_tokens = []

        def choose(row):
            slot_idx = len(proposed_tokens)
            probabilities = slot_probs(row, slot_idx, proposed_tokens)
            choice = sample(probabilities)
            proposed_tokens.append(int(drafter.token_of(choice)))
            return choice, probabilities

        tokens, rows, choices = drafter.draft(anchor, choose, count)
        q = torch.stack(choices)
        verified_logits = runner.verify([anchor] + tokens, taps)
        target = torch.stack(
            [slot_probs(verified_logits[idx], idx, tokens[:idx]) for idx in range(len(tokens) + 1)]
        )
    else:

        def choose(row):
            probabilities = probs(row[None])[0]
            return sample(probabilities), probabilities

        tokens, rows, choices = drafter.draft(anchor, choose, count)
        q = torch.stack(choices)
        target = probs(runner.verify([anchor] + tokens, taps))

    picked = torch.tensor(rows, dtype=torch.int64, device=target.device)
    positions = torch.arange(len(tokens), device=target.device)
    p_taken = target[positions, picked]
    q_taken = q[positions, picked]
    accept_prob = torch.minimum(torch.ones_like(p_taken), p_taken / q_taken.clamp_min(1e-9))
    draws = torch.rand(len(tokens), device=target.device, generator=generator)
    passed = draws < accept_prob
    accepted = int(passed.long().cumprod(dim=0).sum())
    if accepted < len(tokens):
        # The standard residual: redraw from what the target wanted and the draft did not.
        residual = (target[accepted] - q[accepted]).clamp_min(0)
        residual_sum = residual.sum()
        if float(residual_sum.item()) > 1e-12:
            next_token = int(drafter.token_of(sample(residual / residual_sum)))
        else:
            next_token = int(drafter.token_of(sample(target[accepted])))
    else:
        next_token = int(drafter.token_of(sample(target[accepted])))
    committed = tokens[:accepted] + [next_token]
    _commit(runner, drafter, accepted, anchor, tokens, taps)
    return committed, accepted, len(tokens)
