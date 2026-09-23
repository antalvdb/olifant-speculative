import torch

from olifant_speculative.decoder_kv_penalty import penalised_argmax


def test_penalty_matches_transformers_processor():
    from transformers import RepetitionPenaltyLogitsProcessor
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        logits = torch.randn(50, generator=g) * 3
        seen = torch.randint(0, 50, (12,), generator=g).tolist()
        ref = RepetitionPenaltyLogitsProcessor(1.2)(torch.tensor([seen]), logits.clone().unsqueeze(0))
        assert penalised_argmax(logits, set(seen), 1.2) == int(ref.argmax())


def test_penalty_can_flip_the_choice():
    logits = torch.tensor([2.0, 1.9, -1.0])
    assert penalised_argmax(logits, set(), 1.2) == 0
    assert penalised_argmax(logits, {0}, 1.2) == 1
