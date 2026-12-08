"""Parameter map for the organism (v6 proposal): every SPEC_v5 §19 constant, plus the two pressures, assigned to one of

  I  intrinsic      value computed from a measured scale of the world or the body (no free choice)
  S  set-point      a feedback controller adjusts the constant until a logged statistic reaches its target
  N  normalized     the input or loss it weights is divided by its running scale, so the constant becomes 1
  P, G, T           one of the three global knobs: pressure, neuromodulatory gain, developmental tempo
  F  fixed          a design choice with no intrinsic anchor; fixed at the v5 default and screened once
  A  architecture   a size or structural setting

Intrinsic scales (SPEC_v5 §1.2 and STAGE_REPORT Stage 2A notes): day 300 steps (night from step 148 to 272);
awake drain 1/26, 1/21, 1/31 units per step for food, drink, energy; health 9 units; while a need is unmet, health
falls one unit per 16 awake steps; a zombie hit costs 2 units; world 64 x 64; view 7 x 9.
Prints the markdown table and the counts. Run: python3 scripts/parameter_map.py > <file>.
"""
import math
from collections import Counter

T_DAY = 300
T_DIE = 9 * 16                 # steps from full health to death while a need is unmet
HEALTH, HIT = 9, 2
WORLD, VIEW_W = 64, 9

rows = [
    # group, constant, v5 default, category, rule, derived value
    ("Body", "p_D", "2", "F", "quadratic drive (functional form)", "2"),
    ("Body", "w_k", "1", "F", "equal weight per body variable", "1"),
    ("Body", "k_rec", "0.05", "F", "safety recovery rate; no clean anchor", "0.05"),
    ("Body", "k_thr", "0.2", "S", "one adjacent hostile drives safety to a target level", "controller"),
    ("Body", "k_hit", "0.3", "I", "hit damage / health = 2/9", f"{HIT / HEALTH:.3f}"),
    ("Body", "kappa_Theta", "1", "N", "redundant scale with k_thr", "1"),
    ("Body", "r_Theta", "2", "F", "threat radius in cells (anchor to creature reach needs a check)", "2"),
    ("Body", "kappa_dark", "0.3", "S", "safety equilibrium: 0 in the open at night, 1 enclosed (§3.3)", "controller"),
    ("Reward", "F0", "1", "N", "unit of achievement pay", "1"),
    ("Reward", "eps_F", "0.2", "F", "repeat-event pay fraction", "0.2"),
    ("Reward", "rho_F", "0.7", "F", "repeat-event pay decay", "0.7"),
    ("Reward", "omega0", "1", "N", "reward streams are return-normalized", "1"),
    ("Reward", "kappa0", "0.1", "S", "curiosity share of the extrinsic return", "controller"),
    ("Reward", "kappa_start", "0.5", "T", "early curiosity boost, decays with the tempo", "knob"),
    ("Reward", "lam_ref", "18.5", "I", "median prior price under the reference policy", "measured"),
    ("Reward", "ema_fast", "1/250", "I", "one day", f"1/{T_DAY}"),
    ("Reward", "ema_slow", "1/1000", "I", "three days", f"1/{3 * T_DAY}"),
    ("Value", "gamma_loc", "0.99", "I", "horizon = time to die with a need unmet", f"{1 - 1 / T_DIE:.4f}"),
    ("Value", "gamma_ext", "0.997", "I", "horizon = one day", f"{1 - 1 / T_DAY:.4f}"),
    ("Value", "lambda_GAE", "0.8", "F", "optimizer (Stage 1 sweep)", "0.8"),
    ("Value", "clip", "0.2", "F", "optimizer", "0.2"),
    ("Price", "upsilon", "1/9", "I", "one body unit", "1/9"),
    ("Price", "eps_V", "pilot", "S", "value-loss level at which the learned price opens", "controller"),
    ("Price", "T_zeta", "5e4", "T", "ramp length of the learned price", "knob"),
    ("Costs", "c_move", "0.25/31", "P", "scales with pressure (v3 decision: all drains scale)", "knob"),
    ("Costs", "c_att", "0.5/31", "P", "scales with pressure", "knob"),
    ("Costs", "c_place", "0.5/31", "P", "scales with pressure", "knob"),
    ("Costs", "c_loop", "0.002", "S", "target share of steps using the second loop", "controller"),
    ("Costs", "c_think", "0.001", "S", "target share of planned steps", "controller"),
    ("Costs", "c_write", "0.0005", "S", "target writes per step (v5 already: 2)", "controller"),
    ("Costs", "c_slot", "0.002", "S", "target new slots per step", "controller"),
    ("Costs", "c_learn", "const", "F", "constant learning charge", "const"),
    ("Emotion", "c_u0", "2", "S", "target mean arousal", "controller"),
    ("Emotion", "c_u1", "1", "N", "input standardized by running scale", "1"),
    ("Emotion", "c_u2", "1", "N", "input standardized", "1"),
    ("Emotion", "c_u3", "2", "N", "input standardized", "1"),
    ("Emotion", "c_u4", "1.5", "N", "input standardized", "1"),
    ("Emotion", "b_w", "1", "G", "memory write gain", "knob"),
    ("Emotion", "b_l", "0.5", "G", "learning-rate gain", "knob"),
    ("Emotion", "b_a", "0.5", "G", "attention sharpness gain", "knob"),
    ("Emotion", "tau0", "1", "N", "base temperature", "1"),
    ("Emotion", "g_gamma", "0.05", "G", "valence discount gain", "knob"),
    ("Failure", "tau_f", "200", "I", "leak time = time to die with a need unmet", f"{T_DIE}"),
    ("Failure", "u_thr", "3", "S", "target spike rate per day", "controller"),
    ("Failure", "T_ref", "100", "I", "a third of a day", f"{T_DAY // 3}"),
    ("Failure", "v_thr", "5th pct", "S", "percentile of valence (already)", "controller"),
    ("Perception", "T_frz", "2e5", "T", "replaced by the stage gate; tempo sets the minimum", "knob"),
    ("Memory", "alpha_m", "0.2", "F", "floor of the write gain", "0.2"),
    ("Memory", "beta_m", "1", "N", "value error normalized by running scale", "1"),
    ("Memory", "prio_decay", "0.995", "I", "priority time constant = one day", f"{math.exp(-1 / T_DAY):.4f}"),
    ("Memory", "k_w", "4", "A", "write candidates per step", "4"),
    ("Memory", "M", "256", "A", "slots", "256"),
    ("Space", "P", "128", "I", "twice the world width", f"{2 * WORLD}"),
    ("Space", "n_q", "16", "I", "place-field spacing = view width", f"{2 * WORLD // 8}"),
    ("Space", "kappa_q", "26", "I", "field width about half the view", "26"),
    ("World model", "K", "2", "A", "loops", "2"),
    ("World model", "d", "64", "A", "width", "64"),
    ("World model", "n_head", "4", "A", "heads", "4"),
    ("World model", "tau_c", "0.1", "F", "contrastive temperature", "0.1"),
    ("World model", "lambda_b", "1", "N", "loss normalized", "1"),
    ("World model", "lambda_y", "1", "N", "loss normalized", "1"),
    ("Planning", "a_min", "0.8", "F", "accuracy gate for planning", "0.8"),
    ("Planning", "T_pl", "Stage 3", "T", "replaced by the stage gate", "knob"),
    ("Planning", "eps_L", "0.1", "F", "depth exploration", "0.1"),
    ("Planning", "s_thr", "95th pct", "S", "percentile of surprise (already)", "controller"),
    ("Planning", "N_c", "8", "A", "chains", "8"),
    ("Planning", "L_max", "4", "A", "chain length", "4"),
    ("Nurturers", "kappa_f", "5", "F", "follow-target sharpness", "5"),
    ("Nurturers", "c_fol", "0.1", "F", "follow loss weight", "0.1"),
    ("Nurturers", "c_bc", "0.05", "F", "imitation weight in observation", "0.05"),
    ("Nurturers", "T_obs", "500", "I", "observation length = two days", f"{2 * T_DAY}"),
    ("Nurturers", "Omega_T mechanisms", "search", "F", "which mechanisms are on (design choice)", "all"),
    ("Nurturers", "n_T", "0-2", "F", "number of nurturers", "2"),
    ("Nurturers", "rho_T", "0-0.4", "T", "nurturing duration", "knob"),
    ("Nurturers", "beta0", "0.1-3", "T", "initial guidance strength", "knob"),
    ("Nurturers", "thr_p", "0.3-0.8", "S", "protection trigger as a percentile of threat", "controller"),
    ("Nurturers", "f_p", "0.25-1", "T", "protection share of nurturing time", "knob"),
    ("Development", "T_wean", "swept", "T", "weaning time", "knob"),
    ("Development", "T_inf", "150", "I", "half a day", f"{T_DAY // 2}"),
    ("Development", "T_rew", "swept", "T", "reward ramp", "knob"),
    ("Development", "s0", "native", "I", "native drain of food and drink", "1/26, 1/21"),
    ("Development", "eps_p", "0.1", "F", "residual predation in infancy", "0.1"),
    ("Loss weights", "c_V", "0.5", "N", "each loss divided by its running scale", "1"),
    ("Loss weights", "c_WM", "1", "N", "own block; normalized", "1"),
    ("Loss weights", "c_a", "0.1", "N", "normalized", "1"),
    ("Loss weights", "c_eta", "0.1", "N", "normalized", "1"),
    ("Loss weights", "c_pl", "0.5", "N", "normalized", "1"),
    ("Loss weights", "c_lc", "0.1", "N", "normalized", "1"),
    ("Loss weights", "c_obs", "0.5", "N", "normalized", "1"),
    ("Loss weights", "c_H", "0.01", "S", "target policy entropy", "controller"),
    ("Pressure", "m_need", "1", "P", "the pressure knob itself", "knob"),
    ("Pressure", "m_pred", "1", "F", "does not fold: predation acts opposite to need pressure", "1 (native)"),
]

if __name__ == "__main__":
    print("| Group | Constant | v5 default | Class | Rule | v6 value |")
    print("|---|---|---|---|---|---|")
    for g, c, d, k, r, v in rows:
        print(f"| {g} | `{c}` | {d} | {k} | {r} | {v} |")
    cnt = Counter(r[3] for r in rows)
    print(f"\nTotal {len(rows)}: " + ", ".join(f"{k} {cnt[k]}" for k in "ISNPGTFA"))
