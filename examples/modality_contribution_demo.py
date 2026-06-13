"""Projected-modality attribution: text vs injected soft tokens.

A real multimodal model runs an encoder → projection → soft tokens placed in the
LM's embedding space. Here we stand in for that projector by injecting the
embeddings of two concept words ("France", "Paris") as "modality" soft tokens in
front of a text prompt, then attribute the model's next-token prediction and
split the contribution between the modality block and the text. Swap the
synthetic vectors for your encoder's real projected output to use this for real.
"""

import torch

from attriscope import LM, attribute_embeds, modality_contribution, text_to_embeds

lm = LM.load("Qwen/Qwen3-0.6B", device="cpu")

# "modality" soft tokens (stand-in: embeddings of concept words)
modality_ids = lm.tokenizer(" France Paris", add_special_tokens=False, return_tensors="pt").input_ids.to(lm.device)
modality_embeds = text_to_embeds(lm, modality_ids)

# text prompt ending in the answer token we'll attribute
text_ids = lm.encode("The capital city is Paris")
text_embeds = text_to_embeds(lm, text_ids)

# compose inputs_embeds = [modality soft tokens ; text]
inputs_embeds = torch.cat([modality_embeds, text_embeds], dim=1)
n_mod = modality_embeds.shape[1]
labels = [f"<mod:{t.strip()}>" for t in lm.token_strings(modality_ids)] + lm.token_strings(text_ids)

# attribute p(" Paris" | everything before it); IG with the default pad baseline
target_pos = inputs_embeds.shape[1] - 1
attr = attribute_embeds(lm, inputs_embeds, method="integrated_gradients", steps=64,
                        target_pos=target_pos, target_token_id=int(text_ids[0, -1]),
                        labels=labels)
print("target token:", repr(attr.target_token), "\n")
for pos, tok, v in attr.top(6):
    print(f"  [{pos:2d}] {tok:16s} {v:+.4f}")

mask = torch.zeros(inputs_embeds.shape[1], dtype=torch.bool)
mask[:n_mod] = True
c = modality_contribution(attr, mask)
print(f"\nmodality contribution: {c['modality_frac']:.1%}  ({c['n_modality']} soft tokens)")
print(f"text contribution:     {c['text_frac']:.1%}  ({c['n_text']} tokens)")
