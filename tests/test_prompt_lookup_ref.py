import torch

from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel


def _reference(input_ids, max_ngram_size=3, num_pred_tokens=10):
    """Verbatim copy of find_candidate_pred_tokens from the reference repo."""
    input_length = input_ids.size(1)
    for ngram_size in range(max_ngram_size, 0, -1):
        ngram = input_ids[0, -ngram_size:].tolist()
        windows = input_ids.unfold(dimension=1, size=ngram_size, step=1)
        ngram_tensor = torch.tensor(ngram, device=input_ids.device).unsqueeze(0)
        matches = (windows == ngram_tensor).all(dim=2)
        match_indices = matches.nonzero(as_tuple=True)[1]
        for idx in match_indices:
            start_idx = idx + ngram_size
            end_idx = start_idx + num_pred_tokens
            if end_idx <= input_length and start_idx < input_length - ngram_size:
                return input_ids[0, start_idx:end_idx]
    return torch.tensor([], dtype=torch.long, device=input_ids.device)


def test_earliest_matches_reference_on_random_sequences():
    g = torch.Generator().manual_seed(0)
    model = PromptLookupRefDraftModel(max_ngram=3, match="earliest")
    for _ in range(300):
        length = int(torch.randint(4, 120, (1,), generator=g))
        vocab = int(torch.randint(2, 12, (1,), generator=g))
        ids = torch.randint(0, vocab, (1, length), generator=g)
        for k in (3, 5, 8):
            assert model.draft_ids(ids[0].tolist(), k) == _reference(ids, 3, k).tolist()


def test_earliest_vs_recent_differ_only_in_match_order():
    #       0  1  2  3  4  5  6  7  8  9
    ctx = [1, 2, 3, 7, 7, 1, 2, 3, 9, 9, 1, 2, 3]
    assert PromptLookupRefDraftModel(3, "earliest").draft_ids(ctx, 2) == [7, 7]
    assert PromptLookupRefDraftModel(3, "recent").draft_ids(ctx, 2) == [9, 9]


def test_no_match_and_self_match_return_empty():
    assert PromptLookupRefDraftModel().draft_ids([1, 2, 3, 4, 5], 3) == []
    assert PromptLookupRefDraftModel().draft_ids([1, 2], 3) == []


def test_gated_without_gates_equals_recent():
    from olifant_speculative.draft_models.prompt_lookup_ref import GatedPromptLookupDraftModel
    g = torch.Generator().manual_seed(1)
    plain = PromptLookupRefDraftModel(3, "recent")
    gated = GatedPromptLookupDraftModel(3, min_ngram=1, agreement=0.0)
    for _ in range(300):
        length = int(torch.randint(4, 120, (1,), generator=g))
        ids = torch.randint(0, 6, (1, length), generator=g)[0].tolist()
        for k in (3, 5, 8):
            assert gated.draft_ids(ids, k) == plain.draft_ids(ids, k)


def test_gates_abstain():
    from olifant_speculative.draft_models.prompt_lookup_ref import GatedPromptLookupDraftModel
    #      0  1  2  3  4  5  6  7  8  9 10 11
    ctx = [1, 2, 3, 7, 7, 1, 2, 3, 9, 9, 4, 2, 3]
    # tail [2,3] matches at 1 and 6 with continuations 7 and 9: contested.
    assert GatedPromptLookupDraftModel(3, agreement=0.6).draft_ids(ctx, 2) == []
    assert GatedPromptLookupDraftModel(3, agreement=0.5).draft_ids(ctx, 2) == [9, 9]
    # only 2-gram matches exist: a 3-gram floor abstains
    assert GatedPromptLookupDraftModel(3, min_ngram=3).draft_ids(ctx, 2) == []
    ctx2 = [1, 2, 3, 7, 7, 1, 2, 3, 7, 5, 1, 2, 3]
    # unanimous continuation 7 -> copied from the most recent occurrence
    assert GatedPromptLookupDraftModel(3, agreement=1.0).draft_ids(ctx2, 2) == [7, 5]
