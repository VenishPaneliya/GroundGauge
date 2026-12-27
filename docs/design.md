# Design

**Status:** the plan for version 0.1.0. The pipeline is implemented. The measurements described below are
not.

## Purpose and limits

GroundGauge compares a generated answer with supplied context, claim by claim. It does not use
outside knowledge, so a claim can be `SUPPORTED` and still be false if the context is wrong.

Claim-level, three-way and hierarchical checking are established ideas. RefChecker and RT4CHART,
for example, already use them. GroundGauge aims to combine them with strict handling of unknown
results and published error rates for its own checkers. It makes no claim to be more accurate than
other tools.

## Pipeline

| Stage | Input | Output |
|---|---|---|
| Claim extractor | Answer | Claims, with their positions in the answer |
| Evidence retriever | Context and a claim | Ranked passages, with their positions in the context |
| Verifier | A claim and a passage | Support, contradiction and neutral scores |
| Decision rule | All passage scores for a claim | One label, with its evidence |
| Metrics | All claim labels | Rates, or no value and a reason |

The first three stages are interfaces that users can implement. The decision rule and metrics are
plain functions.

## Labels

| Label | Meaning |
|---|---|
| `SUPPORTED` | The context states or implies the claim |
| `CONTRADICTED` | The context conflicts with the claim |
| `INSUFFICIENT_EVIDENCE` | The context does neither |

A failed check, such as a provider error, has the status `error` and **no label**.

## Metrics

For one response, let *S*, *C* and *I* be the numbers of supported, contradicted and
insufficient-evidence claims. Let *E* be the number of failed checks, and *N = S + C + I*.

| Metric | Definition |
|---|---|
| Claim support rate | *S / N* |
| Contradiction rate | *C / N* |
| Insufficient evidence rate | *I / N* |
| Unsupported claim rate | *(C + I) / N* |
| Evidence coverage | *(S + C) / N* |
| Verification coverage | *N / (N + E)* |
| Factual consistency score | Equal to claim support rate |

A metric whose denominator is zero has no value, and the result gives the reason. The score is not a
weighted blend, because any weights would be arbitrary.

- **Sentence level:** the worst label among the sentence's claims, in the order contradicted,
  insufficient, supported.
- **Response level:** consistent only if every claim is supported. If a check failed and no problem
  was found, the result is undetermined.
- **Missing context:** claims are `INSUFFICIENT_EVIDENCE`, with a warning.
- **Dataset averages:** always reported with the number of responses scored, undefined and failed.

## Decisions

1. **The default verifier is a local natural language inference model.** Its three outputs match
   the three labels, and it needs no paid API. The model will be chosen after measurement.
2. **There is no silent fallback.** If the local model's dependencies are missing, the default
   evaluator raises an error with the install command. Falling back to word matching would produce
   misleading scores.
3. **The default claim extractor is rule-based.** It is free and repeatable, but will miss some
   claims in complex sentences. LLM extraction is optional.
4. **Passages are overlapping groups of sentences.** In "France is a European country. Its capital
   is Paris.", the second sentence cannot be understood alone.
5. **Every passage is checked, up to a limit.** If the limit leaves passages unchecked, the result
   says so, because a missed passage can look like missing evidence.
6. **Conflicting evidence is flagged.** When passages both support and contradict a claim, the
   stronger score decides the label. This rule will be tested on development data.
7. **Default explanations use templates that quote the evidence.** Explanations written by an LLM
   are marked as such. An LLM's judgement is never presented as ground truth.
8. **Results record how they were made:** library version, model revision and settings.

## Measuring GroundGauge itself

The quality of an answer (`result.score`) and the quality of the checker (benchmark results) are
separate things and are reported separately.

- A diagnostic set of 160 human-labelled cases will cover supported, partly supported,
  contradictory, unsupported, ambiguous, missing-context, multi-sentence and multi-claim answers.
- [VitaminC](https://huggingface.co/datasets/tals/vitaminc) and
  [LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) are candidate public
  benchmarks, subject to their licences and checks for overlap with model training data.
- The RAGTruth test set, including its part of LLM-AggreFact, is not used. It is reserved for a
  separate study by the maintainer.
- Thresholds are set on development data only.
- Results include simple baselines, precision, recall, F1, error rates and confidence intervals.
- Every published number comes with the command, versions and raw predictions behind it.

## Known risks

- Inference models can report contradictions between unrelated texts.
- Inference models can fail to connect references, such as "we" in a document and "the shop" in a
  claim.
- Rule-based extraction can miss or badly split claims.
- Splitting context into passages can separate facts that are only meaningful together.
- Language models can follow instructions hidden in an answer. The prompts discourage this but cannot
  prevent it. If no claims are extracted from an answer that contains statements, the result has no
  score and a warning.
- With 20 cases per category, the diagnostic set reveals problems but cannot give precise accuracy.
