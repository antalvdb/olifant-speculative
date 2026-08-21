from olifant_speculative.draft_models.base import DraftModel, DraftToken


def test_draft_token_is_namedtuple():
    tok = DraftToken(text=" sky", logprob=-0.5)
    assert tok.text == " sky"
    assert tok.logprob == -0.5


def test_draft_model_protocol_is_runtime_checkable():
    class FakeDraft:
        @property
        def name(self) -> str:
            return "fake"

        def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
            return [DraftToken(text=" hi", logprob=0.0)] * n_tokens

    assert isinstance(FakeDraft(), DraftModel)


def test_non_conforming_class_is_not_draft_model():
    class Bad:
        pass

    assert not isinstance(Bad(), DraftModel)
