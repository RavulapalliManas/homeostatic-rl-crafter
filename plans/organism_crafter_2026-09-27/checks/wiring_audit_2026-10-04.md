# Wiring audit of the organism (static read, 4 Oct 2026)

Source: a Sonnet subagent read `organism_net.py`, `organism_agent.py` and `organism_v5.py` under the Stage 2 F1 flags. No code was run.
Each finding below was then checked by hand against the code. Verdicts: CONFIRMED (read in code), REFUTED, or OPEN (needs a runtime test).

| # | Finding | Check | Verdict |
|---|---|---|---|
| 1 | Extra value-head loss broadcasts the wrong way (agent `aux_total += c_V*((vens[:,1:] - tl[:,None,None])**2)`) | `vens` is (T, H, K, mbe) because `s` keeps the loop axis K = 2; `tl[:,None,None]` is (T,1,1,mbe), so it broadcasts correctly. The auditor assumed (T, H, mbe). | REFUTED (confirm with a shape assert) |
| 2 | Pre-LayerNorm cancels the attention gain: cell tokens are `g*E`, and LN of a token is invariant to a scalar g | `Block` applies `nn.LayerNorm()` per token before attention and before the MLP (net:29-32). In loop 1 every read of the cell tokens is gain-invariant; the gain survives only in the residual (loop 2) and in the `pool` mean | CONFIRMED |
| 2b | Value relevance `rho` is the gradient w.r.t. the gained input, so it scales about 1/g and pushes attention back to uniform | Plausible from the chain rule; not measured | OPEN |
| 3 | SNR gate (threshold 1.0, 3 heads, sd with ddof 0) can open at chance | At init, |mean|/sd of 3 iid draws averages near 1. Logged snr_ema rises to 3.4 later, so it is not chance throughout | OPEN (sample 1,000 random inits) |
| 4 | Disagreement curiosity is near a constant bonus: `I = dis/dis_bar` has mean near 1 by construction | Confirmed in code (agent:369-371); its variation across states is not measured | OPEN (log std(I)/mean(I); planted noise-vs-learnable test) |
| 5a | Evaluation passes `v_scale=1.0`, so the memory-write gain uses raw reward at eval and normalized reward in training | `evaluate` calls `act(p, ag, obs, st, ka, 0.0, 1.0, True, 0.0, pctx)`; `delta = r_prev / v_scale + ...` (agent:378) | CONFIRMED |
| 5b | The world-model-only pass applies Adam to the whole parameter tree with zero policy gradient; Adam momentum keeps moving the policy for 8 extra steps per update | `ts.apply_gradients(grads=g)` on the full tree (agent:676, 686) | CONFIRMED (F1 and F2 only) |
| 6 | The learned price feeds no network input; `body_in` and the priority map use the prior price `price0` only | agent:292, 299 | CONFIRMED |
| 7 | `flat_skip` gives the policy the raw view and body directly, bypassing attention and memory | net:127-128 | CONFIRMED (by design, Stage 1) |
| 8 | World-model body and event heads, and the code head, feed nothing in F1 | Used only by the loss and by planning | CONFIRMED |
| 9 | Stage 2 never passes `--m_need`, so all arms train at 1× need pressure, not at the 6× peak of Stage 0 | `run_build_s2.sh` | CONFIRMED |

## Reading

With `flat_skip` and `wm_sep`, the policy reads the raw view and body directly. The modules reach it only through small channels: arousal scalars, an attention gain that LayerNorm removes in loop 1, memory tokens, and a curiosity bonus near a constant. The learned price reaches no input the policy reads. Under this wiring, "the modules add nothing" is the expected outcome, without any numerical fault.

## Fixes coded (4 Oct, evening; code copy on the box: `~/organism_v2`)

| # | Fix | Flag (default keeps the old behaviour) | Test |
|---|---|---|---|
| 2, 2b | Attention enters as a log-gain bias on the attention logits in every loop. Value relevance = |dV / d log gain| per cell | `--att_mode bias` | `test_attention_gain_removed_by_layernorm_but_bias_is_not` |
| 3 | SNR uses the unbiased SD (ddof 1). Chance level of mean |mean|/sd with 3 heads: 0.81 (ddof 1) vs 0.99 (ddof 0, old threshold 1.0); a single draw exceeds 2.5 with p 0.049 (200,000 simulated normal triples). Use `--snr_thr 2.5` | always on | none (analytic) |
| 4 | Curiosity pays only disagreement above its running level; each extra head trains on its own random half of the environments | `--curiosity ens` | `test_wiring_fixes_train_and_log` |
| 5a | Evaluation acts with the training price gate (zeta) and local-value scale | always on | none |
| 5b | World-model-only pass changes only world-model parameters and their Adam moments | always on with `wm_sep` | `test_world_model_pass_moves_only_world_model` |
| 6 | Inputs read last step's actual price (prior + learned) | `--price_in actual` | `test_wiring_fixes_train_and_log` |
| 7 | Flat-view path scales each cell by its attention gain (63 × att) | `--flat_gain true` | `test_wiring_fixes_train_and_log` |
| 8 | World model's summary token after the last action feeds the prefrontal token, stop-gradient | `--wm_to_policy true` | `test_world_model_token_reaches_policy_without_gradient_back` |
| 9 | Run flag, not code | `--m_need 6` | |
