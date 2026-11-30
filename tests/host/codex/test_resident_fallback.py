"""A late resident response leaves keyword recall usable within the original prompt deadline."""

from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients.prompt_recall import PromptRecall


@pytest.mark.parametrize("responds_at", [0.1, 1.36])
def test_resident_failure_only_attaches_when_cold_start_fits(monkeypatch, responds_at):
    """The same fallback must work when the resident returns early or near the deadline."""
    now = [0.0]
    attachments = []

    def resident(*_args):
        now[0] = responds_at
        return None

    def attach(audience, *, deadline):
        attachments.append(audience)
        now[0] += 0.8

    hook = SimpleNamespace(
        core=SimpleNamespace(private_mode=lambda _: None),
        diagnostics=SimpleNamespace(last_reason=None, recall_vectors=False),
        session_of=lambda _: "synthetic-session",
        remaining=lambda deadline: max(0, deadline - now[0]),
        _deferred_attach_audience="synthetic-audience",
        ensure_runtime=attach,
        resident_recall=resident,
    )
    prompt = PromptRecall(hook)

    def lexical_fallback(context, question, request_id, refs, deadline, gaps, **kwargs):
        prompt._ensure_deferred_runtime(deadline)
        return {"answer": "lexical"} if hook.remaining(deadline) else {}

    monkeypatch.setattr(prompt, "own", lexical_fallback)
    result = prompt.answer({}, SimpleNamespace(compaction_seq=None), "sample", "test", (), 2.0, ())
    assert result == {"answer": "lexical"}
    assert attachments == (["synthetic-audience"] if responds_at == 0.1 else [])
