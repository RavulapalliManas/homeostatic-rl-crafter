"""Check the H-var cost claims in research/organism-theory-2026-10/PROPOSAL.md, section 3.5.

The violation variable follows v_{t+1} = clip(v_t - kappa * u_t + eps_v, 0, 1) and costs (1 - v_{t+1})^2 per step.
Claims checked: one violation at full v costs about kappa^3 / (3 eps_v); a second violation right after the first
costs about 7 times the first (undiscounted); a violation after full recovery costs the same as the first
(discounted costs re-based to the step of that violation). CPU, under a second.
Run: python research/organism-crafter/scripts/check_hvar_cost.py
"""


def cost(viol_steps, kappa, eps, steps=5000, gamma=1.0):
    v, c = 1.0, 0.0
    for t in range(steps):
        u = 1.0 if t in viol_steps else 0.0
        v = max(0.0, min(1.0, v - kappa * u + eps))
        c += gamma ** t * (1.0 - v) ** 2
    return c


for recovery in (50, 200):                       # steps for v to recover from one violation: eps_v = kappa / recovery
    for kappa in (0.1, 0.3, 0.5):
        eps = kappa / recovery
        for gamma in (1.0, 0.99):
            c1 = cost({0}, kappa, eps, gamma=gamma)
            burst = cost({0, 1}, kappa, eps, gamma=gamma) - c1
            late = 2 * recovery                     # second violation after full recovery; re-based to its own step
            spaced = (cost({0, late}, kappa, eps, gamma=gamma) - c1) / gamma ** late
            print(f"recovery {recovery}, kappa {kappa}, gamma {gamma}: first {c1:.3f} "
                  f"(approx {kappa ** 3 / (3 * eps):.3f} undiscounted), second right after {burst / c1:.2f}x, "
                  f"second after recovery {spaced / c1:.2f}x")
