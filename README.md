# attriscope

**Input-token attribution for LM post-training.** Which input tokens drive a
prediction — and how did that change after fine-tuning? attriscope is a small,
standalone (`torch` + `transformers` only) toolkit focused on the three things
general attribution libraries handle weakly:

1. **Checkpoint diffing** — attribute the *difference* between two models, not
   just one. Per-token logprob diff and per-position KL (the contrastive
   heatmap from relevance-masked self-distillation), plus attribution-diff.
2. **Trajectory scale** — gradient attribution is a single forward+backward
   regardless of length (pair with `gradient_checkpointing=True`); occlusion
   takes a `source_window` so cost doesn't blow up on 1k–10k-token rollouts.
   The heatmap flows like text, so long sequences just wrap.
3. **Faithfulness** — built-in comprehensiveness, sufficiency, deletion /
   insertion AUC, and cross-method agreement, so you know which attribution to
   trust instead of trusting a pretty picture.

## Install

```bash
pip install -e .
```

## Attribution

```python
from attriscope import LM, attribute, show_attribution

lm = LM.load("Qwen/Qwen3-0.6B")                      # add gradient_checkpointing=True for long inputs
ids = lm.encode("The capital of France is Paris.")
attr = attribute(lm, ids, method="input_x_gradient") # or saliency / integrated_gradients / occlusion
show_attribution(attr)                               # inline heatmap in a notebook
print(attr.top(5))
```

Every method attributes one target token (default: the last token) against the
source tokens that precede it. `source_window=N` restricts attribution to the
N tokens before the target — essential for long trajectories.

## Checkpoint diff (the appliedcompute / RMSD signal)

```python
from attriscope import LM, token_logprob_diff, show_diff

base = LM.load("Qwen/Qwen3-0.6B")
ft   = LM.load("Qwen/Qwen3Guard-Gen-0.6B")
ids  = base.encode("The capital of the state containing Dallas is Austin.")

diff = token_logprob_diff(base, ft, ids)   # Δ = logp_ft − logp_base, per token
show_diff(diff)                            # green = ft assigns more prob, red = base does
print(diff.top(10))
```

`token_kl(base, ft, ids)` gives a less noisy per-position "how much did the
distribution move" signal. `attribution_diff(base, ft, ids)` attributes the
same target under both models and subtracts — *which inputs does the fine-tune
newly rely on*.

### Relevance masking

Raw diffs are noisy (style/wording, not behaviour). The two-stage RMSD filter:

```python
from attriscope import relevance_mask

res = relevance_mask(diff, behavior="naming the capital city",
                     judge_fn=my_llm_judge, t=32)   # judge_fn: prompt -> kept indices
print(res["kept"])
```

`judge_fn` is any callable (plug in Claude, GPT, or a local model) — attriscope
has no API dependency. `build_judge_prompt` gives a default prompt.

## Projected modalities (vision / audio / DNA → soft tokens)

When you inject a new modality as projected embeddings, those soft tokens have
no token IDs — but gradient attribution is embedding-native, so it scores them
directly. Compose `inputs_embeds` yourself and split the contribution:

```python
from attriscope import LM, attribute_embeds, modality_contribution, text_to_embeds
import torch

lm = LM.load("Qwen/Qwen3-0.6B")
modality_embeds = my_projector(encoder(image))        # (1, n_mod, d) — your encoder
text_embeds = text_to_embeds(lm, lm.encode(" is a photo of a cat"))
inputs_embeds = torch.cat([modality_embeds, text_embeds], dim=1)

attr = attribute_embeds(lm, inputs_embeds, method="integrated_gradients")  # IG = completeness
mask = torch.zeros(inputs_embeds.shape[1], dtype=torch.bool); mask[:modality_embeds.shape[1]] = True
print(modality_contribution(attr, mask))   # {'modality_frac': 0.55, 'text_frac': 0.45, ...}
```

Integrated gradients is the right method here — by completeness the scores sum
to `log p(answer | full input) − log p(answer | null input)`, a real
decomposition of how much the modality moved the output. The baseline defaults
to the pad-token embedding (the zero vector has a singular RMSNorm gradient on
Qwen/Llama-style models); IG uses midpoint sampling so endpoints never poison
the integral. See `examples/modality_contribution_demo.py`.

## Chain-of-thought monitorability (span-level)

Is a reasoning step *load-bearing* for the answer, or decorative? Ablate whole
steps and watch the answer probability:

```python
from attriscope import LM, Span, cot_faithfulness

res = cot_faithfulness(lm, input_ids, answer_pos=72, step_spans=[
    Span(20, 30, "step1"), Span(30, 45, "step2"), Span(45, 60, "step3"),
])
for s in res["ranked"]:
    print(s.span.label, s.ablation_drop)     # step3 +0.98  step2 +0.01  step1 -0.00
print(res["load_bearing"], res["max_step_frac"])
```

A big drop = the answer genuinely depends on that step (faithful, monitorable);
a near-zero drop = the visible reasoning isn't what's driving the answer.
Caveat: ablation lets the model silently recompute, so treat this as
necessary-but-not-sufficient and pair it with paraphrase/perturbation checks.
See `examples/cot_faithfulness_demo.py`.

## Faithfulness

```python
from attriscope import comprehensiveness, sufficiency, deletion_curve, agreement

c = comprehensiveness(lm, ids, attr)   # prob drop when top tokens removed (higher = faithful)
s = sufficiency(lm, ids, attr)         # prob lost when only top tokens kept (lower = faithful)
_, auc = deletion_curve(lm, ids, attr) # lower AUC = faithful
rho = agreement(attr_gradient, attr_occlusion)  # do two methods rank tokens the same?
```

Ablation replaces a token with a baseline (pad/eos) rather than deleting it, so
causal positions stay aligned.

## Notes

- Decoder-only HF causal LMs; single sequence (batch 1).
- Gradient methods need real gradients, so no `torch.no_grad`; occlusion and all
  faithfulness metrics run under `no_grad`.
- Attention ≠ importance: these methods estimate *contribution to the output*,
  which is usually what you want — distinct from where the model attends (see
  the companion `attnviz`).
