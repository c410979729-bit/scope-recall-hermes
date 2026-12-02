"""Unit tests for recall pool diversity, focused reranking, obsolescence guards, and dual-channel rescue."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scope_recall.contracts import InstanceBinding, TrustedContext
from scope_recall.core.recall import (
    _calibrated_onnx_rescues,
    _content_term_hits,
    _english_stem,
    _incompatible_wrong_entity_events,
    _rerank_pairs,
    _select_review_pool,
)
from scope_recall.core.recall_gatekeeper import GatekeeperVerdict, candidate_score_key, gatekeeper_text_view
from scope_recall.core.recall_needs import (
    asks_for_history_or_change,
    asks_for_multiple_items,
    asks_for_recommendation_or_advice,
    two_sided_query_terms,
)
from scope_recall.core.recall_packet import prioritize_current_claims
from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchContext, SearchLimits
from scope_recall.core.retrieval_hydration import _should_withhold_obsolete


def _obj(
    ref: str,
    content: str,
    *,
    kind: str = "event",
    origin: str = "human_direct",
    temporal_status: str = "current",
    metadata: tuple[tuple[str, str], ...] = (),
    evidence_refs: tuple[str, ...] = (),
) -> RetrievedObject:
    return RetrievedObject(
        ref,
        1,
        kind,
        content,
        origin,
        temporal_status,
        "",
        evidence_refs,
        "direct_report",
        origin == "human_direct",
        metadata=metadata,
    )


def _search_context(query: str, *, mode: str = "auto") -> SearchContext:
    binding = InstanceBinding(
        agent_id="agent-test",
        installation_id="inst-test",
        data_directory=Path(".").resolve(),
        scope_ids=frozenset({"scope:personal"}),
        test_mode=True,
    )
    trusted = TrustedContext(
        binding=binding,
        session_id="sess-current",
        allowed_scope_ids=frozenset({"scope:personal"}),
        actor_origin="human_direct",
    )
    return SearchContext(
        query=query,
        mode=mode,
        as_of=None,
        focus_refs=(),
        limits=SearchLimits(),
        deadline=10_000.0,
        now="2026-06-01T00:00:00Z",
        trusted_context=trusted,
    )


def test_gatekeeper_text_view_humanizes_principal_and_focuses_matching_sentence():
    claim_payload = json.dumps(
        {
            "kind": "preference",
            "subject": "principal:human:alice",
            "predicate": "coffee",
            "value_text": "oat milk latte",
        }
    )
    claim_obj = _obj("c-1", claim_payload, kind="claim")
    rendered_claim = gatekeeper_text_view(claim_obj, query="What coffee do I prefer?")
    assert "principal:human" not in rendered_claim
    assert "User" in rendered_claim
    assert "oat milk latte" in rendered_claim

    multi_sentence = (
        "Can you recommend a lightweight sunscreen for humid weather? "
        "By the way, I volunteered at the Coastal Cleanup drive last Saturday and sorted 40 pounds of plastic."
    )
    event_obj = _obj("e-1", multi_sentence, kind="event")
    focused = gatekeeper_text_view(event_obj, query="What did I do at the Coastal Cleanup drive last Saturday?")
    assert focused.startswith("By the way, I volunteered at the Coastal Cleanup")


def test_recall_needs_history_multiple_and_two_sided_detection():
    assert asks_for_history_or_change("What was my previous goal before I updated it?") is True
    assert asks_for_history_or_change("Which show did I start watching first, The Crown or Game of Thrones?") is True
    assert (
        asks_for_history_or_change("Which trip did the narrator take first, the solo trip to Europe or the road trip?")
        is True
    )
    assert asks_for_history_or_change("我以前用的是哪款数据库？") is True
    assert asks_for_history_or_change("What is my favorite color?") is False

    assert asks_for_multiple_items("How many dinner parties have I attended?") is True
    assert asks_for_multiple_items("How much money did I raise for charity in total?") is True
    assert asks_for_multiple_items("What is the total weight of feed I purchased?") is True
    assert asks_for_multiple_items("What is the order of the six museums I visited from earliest to latest?") is True
    assert asks_for_multiple_items("我测试过哪些模型？") is True
    assert asks_for_multiple_items("一共花了多少钱？") is True
    assert asks_for_multiple_items("Where did I buy my desk lamp?") is False

    sides = two_sided_query_terms("How many days passed between my cousin's wedding and my friend's baby shower?")
    assert sides is not None
    left, right = sides
    assert "wedding" in left and "my" not in left
    assert "baby" in right and "shower" in right and "my" not in right

    spend_sides = two_sided_query_terms(
        "What is the total amount I spent on the designer handbag and high-end skincare products?"
    )
    assert spend_sides is not None
    assert "handbag" in spend_sides[0] and "skincare" in spend_sides[1]

    assert asks_for_recommendation_or_advice("Can you suggest some activities that I can do in the evening?") is True
    assert asks_for_recommendation_or_advice("Any tips for keeping my kitchen clean?") is True
    assert asks_for_recommendation_or_advice("推荐一下适合周末看的电影") is True
    assert asks_for_recommendation_or_advice("How many bikes do I own?") is False


def test_should_withhold_obsolete_respects_history_and_unrelated_claims():
    versions = [
        SimpleNamespace(
            revision=1,
            payload={"subject": "Apex Legends", "predicate": "level goal", "value_text": "100"},
        ),
        SimpleNamespace(
            revision=2,
            payload={"subject": "Apex Legends", "predicate": "level goal", "value_text": "150"},
        ),
    ]
    tx = SimpleNamespace(claims=SimpleNamespace(versions=lambda _ref: versions))
    obsolete = (("claim-goal", 1),)
    assert _should_withhold_obsolete(tx, obsolete, True, _search_context("What is my current Apex Legends level goal?"))
    assert not _should_withhold_obsolete(
        tx,
        obsolete,
        True,
        _search_context("What was my previous Apex Legends level goal before I updated it?"),
    )
    assert _should_withhold_obsolete(
        tx,
        obsolete,
        True,
        _search_context("What was my previous Apex Legends level goal before I updated it?", mode="current"),
    )
    assert not _should_withhold_obsolete(
        tx,
        obsolete,
        True,
        _search_context("Which camera lens did I buy for astrophotography?"),
    )


def test_select_review_pool_protects_direct_vector_events_and_splits_session_by_origin():
    sessions = {
        "a1": "s1",
        "a2": "s1",
        "a3": "s1",
        "a4": "s2",
        "a5": "s2",
        "a6": "s3",
        "u1": "s1",
        "u2": "s4",
        "d1": "s5",
    }
    tx = SimpleNamespace(source=lambda ref, _rev: SimpleNamespace(session_id=sessions.get(ref, "")))
    pool = [
        (
            CandidateRef("event", f"a{i}", 1, "lexical", fusion_score=0.05 - i * 0.001),
            _obj(f"a{i}", f"Assistant essay {i}", origin="assistant_visible"),
        )
        for i in range(1, 7)
    ]
    pool.extend(
        [
            (
                CandidateRef("event", "u1", 1, "vector", fusion_score=0.01, vector_score=0.72),
                _obj("u1", "User note in s1", origin="human_direct"),
            ),
            (
                CandidateRef("event", "u2", 1, "vector", fusion_score=0.009, vector_score=0.69),
                _obj("u2", "User note in s4", origin="human_direct"),
            ),
            (
                CandidateRef("event", "d1", 1, "vector", fusion_score=0.008, vector_score=0.68),
                _obj("d1", "External document fact", origin="external_document"),
            ),
        ]
    )
    selected = _select_review_pool(tx, pool, limit=6, preserve_head=4, vector_slots=3, per_session=2, max_assistant=4)
    selected_refs = [cand.ref for cand, _ in selected[:6]]
    assert "u1" in selected_refs
    assert "u2" in selected_refs
    assert "d1" in selected_refs
    assert sum(1 for ref in selected_refs if ref.startswith("a")) <= 3

    asst_selected = _select_review_pool(
        tx, pool, limit=6, preserve_head=4, vector_slots=2, per_session=2, max_assistant=4, assistant_question=True
    )
    asst_refs = [cand.ref for cand, _ in asst_selected[:6]]
    assert sum(1 for ref in asst_refs if ref.startswith("a")) >= 4


def test_incompatible_wrong_entity_events_preserves_assistant_and_multi_item():
    target_claim = (
        CandidateRef("claim", "c-target", 1, "lexical", fusion_score=0.03),
        _obj("c-target", "Service Orchard listens on port 8080", kind="claim"),
    )
    wrong_human = (
        CandidateRef("event", "e-wrong", 1, "vector", fusion_score=0.02, vector_score=0.6),
        _obj("e-wrong", "Service Juniper listens on port 9090", origin="human_direct"),
    )
    assistant_reply = (
        CandidateRef("event", "e-asst", 1, "vector", fusion_score=0.02, vector_score=0.6),
        _obj("e-asst", "Service Trattoria is a romantic restaurant in Rome", origin="assistant_visible"),
    )
    pool = [target_claim, wrong_human, assistant_reply]
    target_keys = {target_claim[0].key}

    excluded = _incompatible_wrong_entity_events(pool, "What port does Orchard use?", frozenset(), (), target_keys)
    assert wrong_human[0].key in excluded
    assert assistant_reply[0].key not in excluded

    multi_excluded = _incompatible_wrong_entity_events(
        pool, "Compare Orchard and Juniper ports", frozenset(), (), target_keys
    )
    assert not multi_excluded


def test_stemming_and_dual_channel_rescues_cover_plurals_and_keep_abstentions_clean():
    assert _english_stem("parties") == "party"
    assert _english_stem("museums") == "museum"
    assert _english_stem("projects") == "project"

    dinner_event = _obj("e-dinner", "I attended a lovely Italian dinner party at Sarah's place.")
    assert _content_term_hits({"dinner", "parties", "attended"}, dinner_event) == 3

    e1_cand = CandidateRef("event", "e-1", 1, "vector", fusion_score=0.02, vector_score=0.58)
    e2_cand = CandidateRef("event", "e-2", 1, "vector", fusion_score=0.02, vector_score=0.54)
    e1_obj = _obj("e-1", "I attended a vegan dinner party last Tuesday.")
    e2_obj = _obj("e-2", "I attended an Italian dinner party on Friday.")
    pool = [(e1_cand, e1_obj), (e2_cand, e2_obj)]
    scores = {candidate_score_key(e1_cand.key): 0.08, candidate_score_key(e2_cand.key): 0.06}
    question = "How many dinner parties have I attended?"
    rescued = _calibrated_onnx_rescues(
        pool,
        scores,
        set(),
        frozenset(),
        _search_context(question),
        question,
        assistant_question=False,
        structured_anchors=frozenset(),
    )
    assert rescued == {e1_cand.key, e2_cand.key}

    unrelated_cand = CandidateRef("event", "e-abs", 1, "vector", fusion_score=0.02, vector_score=0.47)
    unrelated_obj = _obj("e-abs", "I bought new hiking boots at the outdoor shop.")
    abs_question = "How many guitars do I own?"
    abs_rescued = _calibrated_onnx_rescues(
        [(unrelated_cand, unrelated_obj)],
        {candidate_score_key(unrelated_cand.key): 0.02},
        set(),
        frozenset(),
        _search_context(abs_question),
        abs_question,
        assistant_question=False,
        structured_anchors=frozenset(),
    )
    assert not abs_rescued


def test_rerank_pairs_places_user_fact_above_assistant_on_personal_question():
    asst_cand = CandidateRef("event", "e-asst", 1, "vector", fusion_score=0.03)
    claim_cand = CandidateRef("claim", "c-pref", 1, "lexical", fusion_score=0.02)
    pairs = [
        (asst_cand, _obj("e-asst", "You might enjoy ramen for lunch.", origin="assistant_visible")),
        (claim_cand, _obj("c-pref", "User prefers poke bowls for lunch.", kind="claim", origin="human_direct")),
    ]
    keys = (asst_cand.key, claim_cand.key)
    verdict = GatekeeperVerdict(
        "local_onnx",
        keys,
        scores=((candidate_score_key(asst_cand.key), 0.96), (candidate_score_key(claim_cand.key), 0.84)),
    )
    ranked_personal = _rerank_pairs(
        pairs,
        verdict,
        frozenset(),
        scored_keys=set(keys),
        assistant_question=False,
        personal_question=True,
    )
    assert ranked_personal[0][0].key == claim_cand.key

    ranked_assistant = _rerank_pairs(
        pairs,
        verdict,
        frozenset(),
        scored_keys=set(keys),
        assistant_question=True,
        personal_question=False,
    )
    assert ranked_assistant[0][0].key == asst_cand.key


def test_prioritize_current_claims_anchors_without_leapfrogging_newer_event():
    newer_event = (
        CandidateRef("event", "e-new", 1, "vector", fusion_score=0.05),
        _obj("e-new", "Switched to 200mm lens today.", metadata=(("occurred_at", "2026-05-10T10:00:00Z"),)),
    )
    older_event = (
        CandidateRef("event", "e-old", 1, "lexical", fusion_score=0.04),
        _obj("e-old", "Using 50mm lens.", metadata=(("occurred_at", "2026-01-10T10:00:00Z"),)),
    )
    older_claim = (
        CandidateRef("claim", "c-old", 1, "lexical", fusion_score=0.03),
        _obj(
            "c-old",
            "User uses 50mm lens.",
            kind="claim",
            evidence_refs=("e-old@1",),
            metadata=(("state", "active"),),
        ),
    )
    ordered = prioritize_current_claims(_search_context("What lens do I use?"), [newer_event, older_event, older_claim])
    assert [cand.ref for cand, _ in ordered] == ["e-new", "c-old", "e-old"]


def test_recommendation_rescue_uses_fused_semantic_score_on_lexical_representative():
    fused_pref = CandidateRef("event", "e-pref", 1, "lexical", fusion_score=0.03, semantic_score=0.61)
    pref_obj = _obj("e-pref", "I prefer watching nature documentaries in the evening to unwind.")
    question = "Can you suggest some activities that I can do in the evening?"
    rescued = _calibrated_onnx_rescues(
        [(fused_pref, pref_obj)],
        {candidate_score_key(fused_pref.key): 0.03},
        set(),
        frozenset(),
        _search_context(question),
        question,
        assistant_question=False,
        structured_anchors=frozenset(),
    )
    assert rescued == {fused_pref.key}


def test_gatekeeper_text_view_keeps_assistant_recipe_order_intact():
    recipe = _obj(
        "e-recipe",
        "Ingredients:\n- 2-3 eggs\n- A pinch of salt\n- 1 tbsp butter\n\n"
        + ("Step details about folding and whisking gently over low heat. " * 6)
        + "Serve and enjoy your classic French omelette!",
        origin="assistant_visible",
    )
    view = gatekeeper_text_view(
        recipe,
        query="How many eggs did you say we need for the classic French omelette recipe?",
    )
    assert view.startswith("Ingredients:")
    assert "2-3 eggs" in view


def test_secondary_direct_and_dated_window_rescues():
    primary = CandidateRef("event", "e-1", 1, "lexical", fusion_score=0.05)
    secondary = CandidateRef("event", "e-2", 1, "lexical", fusion_score=0.04)
    question = "What discount did I get on the book from my favorite author?"
    rescued = _calibrated_onnx_rescues(
        [
            (primary, _obj("e-1", "The book from my favorite author was originally $30.")),
            (secondary, _obj("e-2", "I paid $24 for that book from my favorite author at the local shop.")),
        ],
        {
            candidate_score_key(primary.key): 0.98,
            candidate_score_key(secondary.key): 0.58,
        },
        {primary.key},
        frozenset(),
        _search_context(question),
        question,
        assistant_question=False,
        structured_anchors=frozenset(),
    )
    assert secondary.key in rescued
