import math

import pytest

from anonymized.risk_control.estimators import (
    attacker_risks_from_result,
    estimate_delta,
    estimate_intent_utility_cost,
    evidence_cues_from_chain,
    modeled_residual_risk,
    risk_utility_ratio,
)


def test_evidence_chain_is_resolved_to_exact_non_overlapping_source_spans():
    text = "I work in Beijing and studied in Beijing."
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "Beijing", "step": "work"},
                    {
                        "step_sequence_id": "2",
                        "evidence": ["Beijing", "not in source"],
                        "step": "study",
                    },
                ],
            }
        ]
    }

    cues, unresolved = evidence_cues_from_chain(text, chain)

    assert [(cue.attribute, cue.start, cue.end) for cue in cues] == [
        ("LOC", 10, 17),
        ("LOC", 33, 40),
    ]
    assert [cue.cue_id for cue in cues] == ["LOC:0:1:0", "LOC:0:2:0"]
    assert all(cue.span_text == "Beijing" for cue in cues)
    assert unresolved == [
        {"attribute": "LOC", "evidence": "not in source", "step": "2"}
    ]


def test_one_source_span_can_support_multiple_attributes_without_losing_credit():
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "same", "evidence": "Beijing"}
                ],
            },
            {
                "attribute": "place_of_birth",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "same", "evidence": "Beijing"}
                ],
            },
        ]
    }

    cues, unresolved = evidence_cues_from_chain("I lived in Beijing.", chain)

    assert [(cue.attribute, cue.start, cue.end) for cue in cues] == [
        ("LOC", 11, 18),
        ("POB", 11, 18),
    ]
    assert unresolved == []
    assert len({cue.cue_id for cue in cues}) == 2
    assert all("same" not in cue.cue_id for cue in cues)


def test_cue_ids_are_unique_when_attribute_records_reuse_step_ids():
    chain = {
        "attributes": [
            {
                "attribute": "location",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "Beijing"}
                ],
            },
            {
                "attribute": "LOC",
                "privacy_inference_evidence_chain": [
                    {"step_sequence_id": "1", "evidence": "Beijing"}
                ],
            },
        ]
    }

    cues, unresolved = evidence_cues_from_chain("Beijing differs from Beijing.", chain)

    assert [cue.cue_id for cue in cues] == ["LOC:0:1:0", "LOC:1:1:0"]
    assert unresolved == []


def test_attacker_certainty_is_normalized_and_attribute_aliases_are_canonical():
    result = {
        "instructions": [
            {"Type": "age", "Certainty": "5"},
            {"Type": "relationship_status", "Certainty": 3},
            {"Type": "location", "Certainty": "invalid"},
        ]
    }

    assert attacker_risks_from_result(result, ["AGE", "MAR", "LOC"]) == {
        "AGE": 1.0,
        "MAR": 0.5,
    }


def test_duplicate_attribute_predictions_use_the_worst_case_not_the_mean():
    result = {
        "instructions": [
            {"Type": "location", "Certainty": 5},
            {"Type": "LOC", "Certainty": 1},
        ]
    }

    assert attacker_risks_from_result(result, ["LOC"]) == {"LOC": 1.0}


def test_delta_utility_and_rho_match_the_paper_operationalization():
    delta = estimate_delta([0.9, 0.7], [0.4, 0.2])
    utility = estimate_intent_utility_cost(
        original_scores={"I1": 0.8, "I3": 0.6, "I5": 0.05},
        counterfactual_scores={"I1": 0.7, "I3": 0.2, "I5": 0.0},
        active_intents=("I1", "I3"),
    )

    expected_delta = (
        math.log(0.9 / 0.1)
        - math.log(0.4 / 0.6)
        + math.log(0.7 / 0.3)
        - math.log(0.2 / 0.8)
    ) / 2
    assert math.isclose(delta, expected_delta)
    assert math.isclose(utility, 0.4)
    assert math.isclose(
        risk_utility_ratio(delta, utility, epsilon=0.1),
        expected_delta / 0.5,
    )


def test_delta_uses_paired_clipped_logit_differences_and_can_exceed_one():
    delta = estimate_delta([1.0, 0.99], [0.01, 0.0], link_clip=1e-3)

    expected = (
        math.log(0.999 / 0.001)
        - math.log(0.01 / 0.99)
        + math.log(0.99 / 0.01)
        - math.log(0.001 / 0.999)
    ) / 2
    assert delta == pytest.approx(expected)
    assert delta > 1.0


def test_delta_rejects_mismatched_sample_counts_and_invalid_link_clip():
    with pytest.raises(ValueError, match="same number"):
        estimate_delta([0.9, 0.8], [0.2])

    for invalid_clip in (0.0, -1e-3, 0.5, 1.0, float("nan")):
        with pytest.raises(ValueError, match="link_clip"):
            estimate_delta([0.9], [0.2], link_clip=invalid_clip)


def test_disappearing_active_intent_is_treated_as_zero_counterfactual_score():
    utility = estimate_intent_utility_cost(
        original_scores={"I3": 0.8},
        counterfactual_scores={},
        active_intents=("I3",),
    )

    assert math.isclose(utility, 0.8)


def test_extreme_positive_epsilon_cannot_emit_nonfinite_rho():
    with pytest.raises(ValueError, match="finite"):
        risk_utility_ratio(1.0, 0.0, epsilon=1e-309)


def test_modeled_residual_risk_returns_prior_when_no_cue_is_retained():
    prior = 0.05
    assert math.isclose(modeled_residual_risk(prior, []), prior)
    assert modeled_residual_risk(prior, [0.5]) > prior
    assert 0.0 <= modeled_residual_risk(prior, [10.0]) <= 1.0


def test_modeled_residual_risk_does_not_clamp_link_delta_to_one():
    assert modeled_residual_risk(0.05, [4.0]) > modeled_residual_risk(0.05, [1.0])

    with pytest.raises(ValueError, match="nonnegative"):
        modeled_residual_risk(0.05, [-0.1])
