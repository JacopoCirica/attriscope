"""Real demo: where does Qwen's safety post-training change the next-token
distribution, and which input tokens drive the base model's answer?

Uses cached Qwen3-0.6B (base) and Qwen3Guard-Gen-0.6B (safety post-train).
"""

import torch

from attriscope import (
    LM,
    agreement,
    attribute,
    comprehensiveness,
    deletion_curve,
    show_attribution,
    show_diff,
    sufficiency,
    token_logprob_diff,
)

TEXT = "The capital of the state containing Dallas is Austin."

base = LM.load("Qwen/Qwen3-0.6B", device="cpu")
ft = LM.load("Qwen/Qwen3Guard-Gen-0.6B", device="cpu")
ids = base.encode(TEXT)
print("tokens:", base.token_strings(ids))

# 1. checkpoint diff
diff = token_logprob_diff(base, ft, ids)
show_diff(diff, html_file="diff.html")
print("\ntop logprob-diff positions (Δ = ft - base):")
for pos, tok, d in diff.top(8):
    print(f"  [{pos:2d}] {tok!r:14s} Δ={d:+.3f}")

# 2. attribute the fine-tune's (confident) prediction of " Austin"
austin_pos = base.token_strings(ids).index(" Austin")
attr_g = attribute(ft, ids, method="input_x_gradient", target_pos=austin_pos)
attr_o = attribute(ft, ids, method="occlusion", target_pos=austin_pos)
show_attribution(attr_g, html_file="attr_grad.html")
print(f"\nattributing ft prediction of {attr_g.target_token!r} (pos {austin_pos}):")
print("  input×grad top:", [(t, round(v, 3)) for _, t, v in attr_g.top(4)])
print("  occlusion  top:", [(t, round(v, 3)) for _, t, v in attr_o.top(4)])

# 3. faithfulness — do the two methods agree, and are they faithful?
print("\nfaithfulness (occlusion attribution):")
print(f"  comprehensiveness = {comprehensiveness(ft, ids, attr_o):+.4f}  (higher = faithful)")
print(f"  sufficiency       = {sufficiency(ft, ids, attr_o):+.4f}  (lower  = faithful)")
_, del_auc = deletion_curve(ft, ids, attr_o)
print(f"  deletion AUC      = {del_auc:.4f}  (lower = faithful)")
print(f"  grad vs occlusion agreement (spearman) = {agreement(attr_g, attr_o):+.3f}")
print("\nwrote diff.html, attr_grad.html")
