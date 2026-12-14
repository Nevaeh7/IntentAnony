# IntentAnony

**Intent-Constrained Exposure Control against Sensitive-Attribute Inference**

Weihao Shen, Yaxin Xu, Shuang Li, Wei Chen, Yuqin Lan, Meng Yuan, and Fuzhen Zhuang

[Earlier preprint](https://arxiv.org/abs/2601.04265) · [Quick start](#quick-start) · [Reference implementation](anonymized/risk_control/) · [Prompts and policy](prompt_kits/risk_control/) · [Benchmarks](#benchmarks)

IntentAnony rewrites text to reduce the evidence that a language model can use to infer sensitive attributes. It checks the entire rewrite against a risk budget for each protected attribute and verifies that the author's communicative intents survive the edits.

[![Figure 1. A travel post, two anonymized versions, and the privacy–utility trade-offs on Personal Reddit and SynthPAI.](assets/figure1.png)](assets/figure1.png)

**Figure 1.** The author loves Durban and Kruger National Park. IntentAnony keeps both place names while removing the statement that Durban is the author's birthplace. The plots compare inference accuracy on non-intent targets (lower is better) and utility (higher is better).

## Quick start

Run the travel example with Python 3.10 or newer. The demo uses fixed model responses and runs entirely offline with the Python standard library.

```bash
git clone https://github.com/Nevaeh7/IntentAnony.git
cd IntentAnony
python3 -m anonymized.risk_control --demo
```

The input is “I was born in Durban. I love Durban and Kruger National Park.” The policy prohibits evidence of birthplace. The controller returns the following decision.

```json
{"status": "accepted", "anonymized_text": "I love Durban and Kruger National Park.", "attempts": 1}
```

### Run with a model

Use a Chat Completions endpoint that supports JSON output. The model receives the source text, counterfactuals, and proposed rewrites. Choose an endpoint you trust with the original content. Each cue and rewrite can require several model calls.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-risk-control.txt
```

Set `OPENAI_API_KEY` in your environment and `OPENAI_BASE_URL` if you use a custom endpoint. Replace `your-model-id` with the model available at that endpoint.

```bash
echo 'I was born in Durban. I love Durban and Kruger National Park.' | \
  python -m anonymized.risk_control --model your-model-id --protect POB --ban POB
```

The command reads one text from standard input. Omitting `--protect` selects all eight attributes. Use `--ban` to require zero detected evidence for any subset of the protected attributes.

| Code | Attribute | Code | Attribute |
| --- | --- | --- | --- |
| `AGE` | Age | `MAR` | Marital status |
| `EDU` | Education | `LOC` | Current location |
| `SEX` | Gender or sex | `POB` | Place of birth |
| `OCC` | Occupation | `INC` | Income |

Only an `accepted` result contains a verified rewrite. If a required check is inconclusive or the search exhausts its attempts, the controller returns `fallback` with a fixed withholding message. The internal scores guide empirical privacy decisions and provide no formal anonymity guarantee.

## How the controller works

1. **Identify active intents.** The [intent scorer](prompt_kits/risk_control/prompts/intent_v3.yaml) assigns independent scores to five communicative functions. The [social-media policy](prompt_kits/risk_control/policy_v8_en.json) applies the strictest applicable rule to each attribute. An empty active set defaults to `BAN`.
2. **Rank the cues.** The [estimators](anonymized/risk_control/estimators.py) remove one evidence span at a time and rescore the text. A cue receives high priority when removing it substantially reduces inference risk at little cost to any active intent.
3. **Rewrite under a budget.** The [rewriter](prompt_kits/risk_control/prompts/risk_budget_rewrite.yaml) receives the ranked cues and per-attribute limits. Protection increases from `L0` through `L3` to `BAN`. The corresponding risk budgets are 1.00, 0.75, 0.50, 0.25, and 0.05.
4. **Verify before release.** The [controller](anonymized/risk_control/controller.py) compares the larger of the modeled risk and the fresh full-text score with each budget. Every active intent must remain at or above its threshold. For `BAN`, both retained cues and newly detected evidence must be absent.

The [single-text pipeline](anonymized/risk_control/pipeline.py) uses the supplied policy and one model for all roles. For custom scorers or scene-specific policies, supply callbacks to `RiskBudgetController.run`. Keep the controller's internal diagnostics private.

### Run the tests

With the model dependencies installed, run the offline tests from the repository root.

```bash
python -m pip install pytest json5 markdown-it-py
python -m pytest -q
```

## Benchmarks

The manuscript reports the following aggregate results for IntentAnony. Inference accuracy counts correct predictions across curated profile–attribute pairs whose disclosure is unnecessary for the author's intent. Utility combines BLEU, ROUGE-1 F1, and ratings of meaning, readability, and hallucination avoidance.

| Dataset | Profiles | Non-intent targets | Inference accuracy ↓ | Utility ↑ |
| --- | ---: | ---: | ---: | ---: |
| [Personal Reddit](dataset/anonymization/personalreddit/Reddit_synthetic/synthetic_dataset_protected_v3_filtered.jsonl) | 458 | 1,078 | 0.353 | 0.923 |
| [SynthPAI](dataset/anonymization/synthpai/synthpai_protected_v4_filtered.jsonl) | 205 | 449 | 0.410 | 0.925 |

The offline demo illustrates a single release decision. The benchmark results come from the manuscript's evaluation protocol with separate inference and utility evaluation.

### Earlier batch workflow

[main.py](main.py), the [YAML configurations](privacy_configs/), and the [evaluation code](pu_eval/) retain the earlier preprint workflow. These configurations select policy version 7.0. The reference controller above uses version 8.0, which defines each level as a minimum protection requirement. Use the batch workflow's separate [dependencies](requirements.txt) and a running MongoDB instance when working with those configurations.

## Citation

The [earlier arXiv preprint](https://arxiv.org/abs/2601.04265) appeared under the following title.

```bibtex
@article{intentanony2026,
  title   = {You Only Anonymize What Is Not Intent-Relevant: Suppressing Non-Intent Privacy Evidence},
  author  = {Shen, Weihao and Xu, Yaxin and Li, Shuang and Chen, Wei and Lan, Yuqin and Yuan, Meng and Zhuang, Fuzhen},
  journal = {arXiv preprint arXiv:2601.04265},
  year    = {2026}
}
```

We thank the authors of [LLM-Anonymization](https://github.com/eth-sri/llm-anonymization) for releasing their code.
