"""Part 7: exact logistic contributions translated by a local LLM.

Run from the repository root. A local OpenAI-compatible chat endpoint is
optional; without it the output is explicitly labelled a deterministic reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import platform
from importlib.metadata import version
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlparse

import numpy as np

from responsible_ai.baseline import build_model, features, load_splits
from responsible_ai.explainability import compute_log_odds_contributions
from responsible_ai.private import privatize


SYSTEM_PROMPT = """You simplify a verified explanation of an income classifier.
Rewrite the supplied statements as one short paragraph in plain English.
Preserve the prediction, estimated probability and all three factor directions.
Every factor describes a contribution to this model's score, not a comparison
between people. Factors may oppose the final prediction. Do not add information,
feature values, causes, thresholds, locations, recommendations or comparisons.
Never infer that a person has children from their being a child of the householder.
Keep the warnings about randomized age/sex, model associations and uncertainty.
Use only the facts supplied. Do not write equations or introduce new numbers."""


def readable_feature(name):
    kind, value = name.split("__", 1)
    if kind == "numeric":
        return {
            "age_group": "reported age group", "education_num": "education level",
            "capital_gain": "capital gain", "capital_loss": "capital loss",
            "hours_per_week": "weekly working hours",
        }.get(value, value.replace("_", " "))
    return {
        "relationship_Own-child": "being recorded as a child of the householder",
        "relationship_Husband": "the household relationship category Husband",
        "marital_status_Never-married": "the marital status category Never-married",
        "marital_status_Married-civ-spouse": "the marital status category Married-civ-spouse",
        "occupation_Priv-house-serv": "the private-household service occupation category",
        "occupation_Other-service": "the Other-service occupation category",
        "sex_Male": "the randomized sex category Male",
        "sex_Female": "the randomized sex category Female",
    }.get(value, value.replace("_", " "))


def explain_row(model, row, top_k=3):
    """Exact decomposition in transformed feature space, including remainder."""
    if len(row) != 1 or top_k < 1:
        raise ValueError("Supply one row and a positive top_k")
    contributions = compute_log_odds_contributions(model, row)
    intercept = float(model.named_steps["classifier"].intercept_[0])
    logit = float(model.decision_function(row)[0])
    reconstructed = intercept + float(contributions.sum())
    if not np.isclose(reconstructed, logit, atol=1e-9):
        raise AssertionError("Contribution decomposition does not match model")
    top = contributions.head(top_k)
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "probability_above_50k": probability,
        "prediction": "above $50K" if probability >= .5 else "at most $50K",
        "predicted_class_probability": max(probability, 1 - probability),
        "intercept": intercept, "log_odds": logit,
        "other_contributions_sum": float(contributions.iloc[top_k:].sum()),
        "reconstruction_error": abs(reconstructed - logit),
        "top_contributions": [
            {"feature": str(name), "label": readable_feature(name),
             "log_odds_contribution": float(value),
             "direction": "toward above $50K" if value > 0 else "toward at most $50K"}
            for name, value in top.items()
        ],
    }


def reference_text(evidence):
    factors = "; ".join(f"{f['label']} pushes {f['direction']}"
                        for f in evidence["top_contributions"])
    return (f"The model predicts income {evidence['prediction']} with an estimated "
            f"probability of {evidence['predicted_class_probability']:.1%}. "
            f"Among the largest contributions, {factors}. Other contributions "
            "and the model intercept also affect the result. Age and sex were "
            "randomized for privacy. This describes model associations, not "
            "causes of income; its probability is not a guarantee.")


def llm_messages(evidence):
    # Neither true sensitive attributes nor the true income label are sent.
    # Give the small model explicit directions, not numbers it might confuse
    # with feature values or probabilities. Full numeric evidence is saved.
    facts = {"verified_explanation": reference_text(evidence)}
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(facts)}]


def generate(evidence, endpoint, model_name):
    parsed = urlparse(endpoint)
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Only local endpoints are supported")
    messages = llm_messages(evidence)
    body = {"model": model_name, "messages": messages,
            "temperature": 0, "seed": 42, "max_tokens": 300}
    request = Request(endpoint.rstrip("/") + "/chat/completions",
                      data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    choice = result["choices"][0]
    return {"text": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
            "latency_seconds": time.perf_counter() - start,
            "usage": result.get("usage"), "messages": messages}


class TransformersGenerator:
    """CPU inference using standard Transformers; no inference API account."""

    def __init__(self, model_name, revision=None, cache_dir="tmp/hf-models"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(4)
        torch.manual_seed(42)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, cache_dir=cache_dir, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, cache_dir=cache_dir,
            trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def __call__(self, evidence):
        messages = llm_messages(evidence)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        start = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, max_new_tokens=300, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        generated = result[0, inputs["input_ids"].shape[1]:]
        return {"text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "finish_reason": "length" if len(generated) == 300 else "stop",
                "latency_seconds": time.perf_counter() - start,
                "usage": {"prompt_tokens": inputs["input_ids"].shape[1],
                          "completion_tokens": len(generated)}, "messages": messages}


def choose_cases(probabilities, actual):
    """Two most confident errors per class, two correct, two boundary cases.

    Selection is an illustrative audit, not a representative quality sample.
    """
    pred = probabilities >= .5
    confidence = np.maximum(probabilities, 1 - probabilities)
    cases = []
    for label in (False, True):
        for error, count in ((True, 2), (False, 1)):
            eligible = np.flatnonzero((pred == label) & ((pred != actual) == error))
            for pos in eligible[np.argsort(-confidence[eligible], kind="stable")[:count]]:
                cases.append((int(pos), "confident_error" if error else "confident_correct"))
    selected = {p for p, _ in cases}
    for pos in np.argsort(abs(probabilities - .5), kind="stable"):
        if int(pos) not in selected:
            cases.append((int(pos), "near_boundary"))
            selected.add(int(pos))
        if sum(kind == "near_boundary" for _, kind in cases) == 2:
            break
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epsilon", type=float, default=2)
    parser.add_argument("--endpoint", help="Local API base, e.g. http://127.0.0.1:8087/v1")
    parser.add_argument("--transformers", action="store_true", help="Run the local model directly on CPU")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", help="Optional Hugging Face model commit for reproducibility")
    parser.add_argument("--row-id", help="Explain a specific test row, e.g. adult.test:5953")
    parser.add_argument("--output", type=Path, default=Path("results/step7"))
    args = parser.parse_args()
    if args.endpoint and args.transformers:
        parser.error("Choose either --endpoint or --transformers")
    train, _, test = load_splits()
    private_train = privatize(train, args.epsilon, 101)
    private_test = privatize(test, args.epsilon, 103)
    model = build_model().fit(features(private_train), train.target)
    X = features(private_test)
    probabilities = model.predict_proba(X)[:, 1]
    records = []
    args.output.mkdir(parents=True, exist_ok=True)
    generator = TransformersGenerator(args.model, args.revision) if args.transformers else None
    cases = choose_cases(probabilities, test.target.to_numpy())
    if args.row_id:
        if args.row_id not in X.index:
            parser.error("Unknown test row ID")
        cases = [(X.index.get_loc(args.row_id), "requested_row")]
    for pos, kind in cases:
        evidence = explain_row(model, X.iloc[[pos]])
        item = {"row_id": str(X.index[pos]), "selection": kind,
                "actual_class": int(test.target.iloc[pos]),
                "evidence": evidence, "reference_text": reference_text(evidence)}
        if args.endpoint:
            item["llm"] = generate(evidence, args.endpoint, args.model)
        elif generator:
            item["llm"] = generator(evidence)
        records.append(item)
        print(f"Explained {item['row_id']} ({kind})", flush=True)
        # Checkpoint real outputs so failed inference never masquerades as success.
        (args.output / "examples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    metadata = {"epsilon": args.epsilon, "seeds": [101, 103],
                "backend": "transformers_cpu" if generator else "local_endpoint" if args.endpoint else "deterministic_reference_only",
                "llm_model": args.model if (generator or args.endpoint) else None,
                "llm_revision": (generator.revision or args.revision) if generator else args.revision,
                "case_count": len(records), "temperature": 0, "generation_seed": 42,
                "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                "max_reconstruction_error": max(r["evidence"]["reconstruction_error"] for r in records),
                "python": platform.python_version(),
                "packages": {p: version(p) for p in (["numpy", "pandas", "scikit-learn"] +
                                                     (["torch", "transformers"] if generator else []))}}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    text = ["# Part 7 explanation examples", "",
            "The deterministic reference is computed from the classifier evidence. "
            "Experimental LLM drafts may contain factual errors and are not verified explanations. "
            "Illustrative selected cases; percentages are rounded, not guarantees.", ""]
    for record in records:
        text += [f"## {record['row_id']} ({record['selection']})", "",
                 f"True class (audit only): {record['actual_class']} (1 means >50K).", "",
                 "**Deterministic reference:** " + record["reference_text"], ""]
        if "llm" in record:
            text += ["**Experimental LLM draft (may contain factual errors):** " + record["llm"]["text"], ""]
    (args.output / "examples.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
