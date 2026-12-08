# Organism v4: formal specification

*27 September 2026. Built on v3. Every component of the organism, its environment, its learning, and its experiments, defined mathematically.*

---

## 0. Notation and conventions

- $t \in \mathbb{N}$: global environment step, summed over all parallel environments. $N = 10^6$: total budget.
- $t_\ell \in \mathbb{N}$: life clock, steps since the current organism was born. Resets to 0 at each birth.
- $e \in \{1,\dots,E\}$: index of a parallel environment. Every quantity with a time index is per environment unless stated; the index $e$ is suppressed.
- $\mathcal{A} = \{0,\dots,16\}$: actions, in Crafter order: 0 noop, 1 left, 2 right, 3 up, 4 down, 5 do, 6 sleep, 7 place stone, 8 place table, 9 place furnace, 10 place plant, 11–13 make wood / stone / iron pickaxe, 14–16 make wood / stone / iron sword.
- $\mathcal{X} = \{0,\dots,6\} \times \{0,\dots,8\}$: cells of the local view, indexed $x = (i, j)$ (row, column). $|\mathcal{X}| = 63$. The organism occupies $x_0 = (3, 4)$.
- $\mathbb{1}[\cdot]$: indicator. $\sigma(\cdot)$: logistic function. $\mathrm{clip}(y, a, b) = \min(b, \max(a, y))$. $[y]_+ = \max(0, y)$.
- $\|\cdot\|_1, \|\cdot\|_2, \|\cdot\|_\infty$: norms. $\langle\cdot,\cdot\rangle$: inner product. $\hat{y} = y/\|y\|_2$.
- $\mathrm{sg}(\cdot)$: stop-gradient.
- Parameters of learned functions: $\phi$ (perception), $\xi$ (priority map), $\psi$ (world-model block and heads), $\chi$ (prefrontal update). Collectively $\Phi$.

---

## 1. The environment

### 1.1 Base process

Crafter (Craftax-Classic) is a partially observed Markov decision process $(\mathcal{S}, \mathcal{A}, P, O, r^{\text{game}})$ with hidden state $s_t \in \mathcal{S}$, transition kernel $P(s_{t+1} \mid s_t, a_t)$, and observation map $O$.

The symbolic observation is

$$o_t = O(s_t) \in \{0,1\}^{\mathcal{X} \times C}, \qquad C = C_b + C_c$$

where the first $C_b$ channels one-hot encode the block type of each cell and the last $C_c$ channels mark creatures. Write $\beta_t(x) \in \{0,\dots,C_b - 1\}$ for the block type at $x$, and $H_t \subseteq \mathcal{X}$ for the set of cells holding a hostile creature (zombie or skeleton).

The game additionally exposes:

- body statistics $g_t = (g^{h}_t, g^{f}_t, g^{d}_t, g^{e}_t) \in \{0,\dots,9\}^4$ (health, food, drink, energy);
- light level $\ell_t \in [0,1]$, with darkness $\text{dark}_t = 1 - \ell_t$ *(verify that the symbolic observation carries it)*;
- inventory $\iota_t \in \mathbb{N}^{C_\iota}$;
- a sleeping flag $\text{sl}_t \in \{0,1\}$.

A life ends at the first $t$ with $g^h_t = 0$ (death) or when $t_\ell = 10{,}000$ (truncation).

### 1.2 Native dynamics used by the design

Let $\nu = (\nu^f, \nu^d, \nu^e)$ be the native per-step drain rates of food, drink and energy (units per step), measured in Stage 0 by regressing stat decrements on time under a stand-still policy. Health decreases by one unit every 16 steps while any of food, drink, energy is zero, and regenerates otherwise. A creature hit reduces health by 2 units, or 7 if $\text{sl}_t = 1$.

### 1.3 The organism-track wrapper

The wrapper $\mathcal{W}_{\Lambda}$, with parameters $\Lambda = (m_{\text{need}}, m_{\text{pred}}, \text{schedules}, \text{costs})$, turns the base process into the organism's world. It maintains accumulators $A_{k,t} \in \mathbb{R}$ for $k \in \{h, f, d, e\}$, initialized at zero at birth.

**Need pressure.** Each step,

$$A_{k,t+1} = A_{k,t} + (m_{\text{need}} - 1)\,\nu^k + \sum_{\text{act}} c^{\text{act}}_k \;-\; F^{\text{sub}}_{k,t}, \qquad k \in \{f, d, e\}$$

where the sum runs over the metabolic charges of step $t$ (Section 3.6) and $F^{\text{sub}}$ is the childhood subsidy (Section 13). Whenever $A_{k,t} \ge 1$, the wrapper subtracts one unit from $g^k$ (floored at 0) and sets $A_{k,t} \leftarrow A_{k,t} - 1$. Whenever $A_{k,t} \le -1$, it adds one unit to $g^k$ (capped at 9) and sets $A_{k,t} \leftarrow A_{k,t} + 1$. Values of $m_{\text{need}} < 1$ therefore slow the native drain.

**Predation pressure.** Let $\Delta g^{h,\text{cr}}_t \ge 0$ be the health lost at step $t$ to creature attacks (health lost on a step where a hostile creature was adjacent at $t-1$). Then

$$A_{h,t+1} = A_{h,t} + (m^{\text{eff}}_{\text{pred},t} - 1)\,\Delta g^{h,\text{cr}}_t$$

with the same unit transfer rule applied to $g^h$. $m^{\text{eff}}_{\text{pred},t}$ is $m_{\text{pred}}$ modified by childhood protection (Section 13). If Craftax exposes creature spawn rates or night length as parameters, they are scaled by $m^{\text{eff}}_{\text{pred}}$ as well *(verify)*.

**View stripping.** On the organism track, inventory and body readouts are removed from $o_t$.

---

## 2. The information constraint

Define the organism's input at step $t$ as

$$\mathcal{I}_t = \big(o_t,\ b_t,\ a_{t-1},\ r_{t-1},\ \mathcal{N}_t\big)$$

where $b_t$ is the body (Section 3), $a_{t-1}$ the previous action, $r_{t-1}$ the previous reward, and $\mathcal{N}_t$ the nurturer channel (Section 12): the nurturers' action distributions at $\mathcal{I}_t$ when nurturing is active, and empty otherwise.

Let $\mathcal{F}_t = \sigma(\mathcal{I}_0, \dots, \mathcal{I}_t)$ be the history available to the organism. Every quantity the organism computes, including its position estimate, memory, prefrontal state, price, emotion, and action, is $\mathcal{F}_t$-measurable. Hidden state $s_t$, true position, the full map, creatures outside the view, and cause-of-death labels are not $\mathcal{F}_t$-measurable and are used only by the diagnostics of Section 16.

---

## 3. The body

### 3.1 Internal variables

$$b_t = (b^h_t, b^f_t, b^d_t, b^e_t, b^s_t) \in [0,1]^5, \qquad b^k_t = g^k_t / 9 \ \text{for}\ k \in \{h, f, d, e\}$$

$b^s_t$ is safety, defined in 3.3. The setpoint is $b^* = \mathbf{1}$.

### 3.2 Threat field

For $x \in \mathcal{X}$,

$$\Theta_t(x) = \sum_{y \in H_t} \kappa_c\,\exp\!\big(-\|x - y\|_2 / \ell_\Theta\big) + \kappa_{\text{dark}}\,\text{dark}_t$$

with $\kappa_c = 1$, $\ell_\Theta = 2$, $\kappa_{\text{dark}} = 0.3$. Only visible creatures enter. $\Theta_t(x_0)$ is the threat at the organism's own cell.

### 3.3 Safety

Define the hit indicator $\text{hit}_t = \mathbb{1}\big[g^h_t < g^h_{t-1} \ \wedge\ \exists\, y \in H_{t-1} : \|y - x_0\|_\infty = 1\big]$. Then

$$b^s_{t+1} = \mathrm{clip}\Big(b^s_t + k_{\text{rec}}(1 - b^s_t) - k_{\text{thr}}\,\Theta_t(x_0) - k_{\text{hit}}\,\text{hit}_t,\ 0,\ 1\Big), \qquad b^s_0 = 1$$

with $k_{\text{rec}} = 0.05$, $k_{\text{thr}} = 0.2$, $k_{\text{hit}} = 0.3$.

### 3.4 Drive

$$D(b) = \sum_{k} w_k\,[1 - b^k]_+^{\,p}, \qquad p = 2,\quad w_k = 1, \qquad D_{\max} = \sum_k w_k = 5$$

### 3.5 Death

Let $\tau$ be the step of death. The life terminates at $\tau$. Terminal values are fixed (Section 5.2).

### 3.6 Metabolic charges

Each activity $\text{act}$ has a cost vector $c^{\text{act}} \in \mathbb{R}^5_{\ge 0}$ over $(h, f, d, e, s)$. Only the $f, d, e$ components are charged through the accumulators; $h$ and $s$ components are zero.

Let $\bar\nu = \nu / \|\nu\|_1$ be the native drain proportions. The charges are:

| Activity | Cost vector | When charged |
|---|---|---|
| move ($a \in \{1,2,3,4\}$) | $c_{\text{move}}\,e_e$ | each move action |
| attack ($a = 5$ facing a creature) | $c_{\text{att}}\,e_e$ | each attack |
| place ($a \in \{7,\dots,10\}$) | $c_{\text{place}}\,e_e$ (materials taken by the game) | each placement |
| world-model loop | $c_{\text{loop}}\,\bar\nu$ | each loop beyond the first |
| imagined step | $c_{\text{think}}\,\bar\nu$ | each step of each imagined chain |
| memory overwrite | $c_{\text{write}}\,\bar\nu$ | each overwrite |
| new memory slot | $c_{\text{slot}}\,\bar\nu$ | each allocation |
| learning | $c_{\text{learn}}\,\bar\nu$ | every step, constant |

where $e_e$ is the unit vector for energy. Charging computation in proportions $\bar\nu$ ensures that $m_{\text{need}}$ changes the price of thinking and memory (Section 4).

---

## 4. The price

### 4.1 Learned shadow price

Let $V^{\text{loc}}_\psi(z_t, b)$ be the local value head evaluated on the organism's internal state $z_t$ (everything except the body) with body input $b$. With unit $u = 1/9$,

$$\pi^{\text{lrn}}_{t,k} = \big[V^{\text{loc}}_\psi(z_t, \mathrm{clip}(b_t + u\,e_k, 0, 1)) - V^{\text{loc}}_\psi(z_t, b_t)\big]_+, \qquad k = 1,\dots,5$$

computed with $\mathrm{sg}$ on all parameters.

### 4.2 Prior and warmup

The drive-gradient prior per unit is

$$\pi^0_{t,k} = p\,w_k\,[1 - b^k_t]_+^{\,p-1}\,u$$

Let $\bar L^V_t$ be the exponential moving average (rate 0.01) of the local value loss, $\varepsilon_V$ a threshold set from the Stage 1 curve, $t^* = \min\{t : \bar L^V_t < \varepsilon_V\}$, and $T_\zeta$ a ramp length. Then

$$\zeta_t = \mathrm{clip}\big((t - t^*)/T_\zeta,\ 0,\ 1\big) \ \ (\zeta_t = 0 \text{ if } t < t^*), \qquad \pi_t = (1 - \zeta_t)\,\pi^0_t + \zeta_t\,\pi^{\text{lrn}}_t$$

### 4.3 Scalar price and activity price

$$\lambda_t = \|\pi_t\|_1, \qquad \mathrm{price}_t(\text{act}) = \langle \pi_t, c^{\text{act}}\rangle$$

### 4.4 Decision rule

Every discretionary activity (an extra loop, an imagined step, a memory write, a slot allocation) is performed if and only if its estimated benefit exceeds $\mathrm{price}_t(\text{act})$. The benefit estimators are defined where each activity is defined.

---

## 5. Reward and value

### 5.1 Reward

Local (survival) reward:

$$r^{\text{loc}}_t = -D(b_t)$$

Achievement reward. For achievement $j \in \{1,\dots,22\}$, let $E_j(t) \in \{0,1\}$ be the event detector (Section 5.4) and $n_j(t) = \sum_{t' < t,\ \text{same life}} E_j(t')$ the prior count in this life. With $F_0 = 1$, $\varepsilon_F = 0.2$, $\rho_F = 0.7$:

$$F(n) = \begin{cases} F_0 & n = 0 \\ F_0\,\varepsilon_F\,(1 - \rho_F)\,\rho_F^{\,n-1} & n \ge 1 \end{cases}, \qquad r^{\text{ach}}_t = \sum_j E_j(t)\,F(n_j(t))$$

so that $\sum_{n \ge 0} F(n) = F_0(1 + \varepsilon_F)$.

Curiosity. Let $\ell^{\text{NCE}}_t$ be the world-model contrastive loss at step $t$ (Section 9.1). With window $W = 1000$ life steps,

$$I_t = \Big[\tfrac{2}{W}\sum_{t'=t-W}^{t-W/2-1} \ell^{\text{NCE}}_{t'} - \tfrac{2}{W}\sum_{t'=t-W/2}^{t-1} \ell^{\text{NCE}}_{t'}\Big]_+$$

(the decrease in prediction loss over the last window, zero if loss is not decreasing; set to 0 when $t_\ell < W$).

Weights: $\omega(\lambda) = \omega_0/(1 + \lambda/\lambda_{\text{ref}})$, $\kappa(\lambda) = \kappa_0/(1 + \lambda/\lambda_{\text{ref}})$, with $\lambda_{\text{ref}} = 17.3$. During the H1 sweep, $\omega \equiv \omega_0$ and $\kappa \equiv \kappa_0$.

Extrinsic reward: $r^{\text{ext}}_t = \omega(\lambda_t)\,r^{\text{ach}}_t + \kappa(\lambda_t)\,I_t$.

Development multiplier $w_r(t)$ (Section 13) scales both: the reward used for learning is $w_r(t)\,r^{\text{loc}}_t$ and $w_r(t)\,\omega\,r^{\text{ach}}_t + \kappa\,I_t$.

### 5.2 Value heads and terminal values

Two heads estimate discounted returns:

$$V^{\text{loc}}(z_t, b_t) \approx \mathbb{E}\Big[\sum_{k \ge 0} \gamma_{\text{loc}}^k\,r^{\text{loc}}_{t+k}\Big], \qquad V^{\text{ext}}(z_t, b_t) \approx \mathbb{E}\Big[\sum_{k \ge 0} \gamma_{\text{ext}}^k\,r^{\text{ext}}_{t+k}\Big]$$

with $\gamma_{\text{loc}} = 0.99$, $\gamma_{\text{ext}} = 0.997$.

At death: $V^{\text{loc}}(\text{dead}) = -D_{\max}/(1 - \gamma_{\text{loc}}) = -500$, $V^{\text{ext}}(\text{dead}) = 0$. At truncation (time limit, or a yoked cut in Section 18), targets bootstrap from $V(z_{t+1}, b_{t+1})$; truncation is never treated as death.

### 5.3 Advantages

With GAE parameter $\lambda_{\text{GAE}} = 0.95$, compute $\hat A^{\text{loc}}_t$ and $\hat A^{\text{ext}}_t$ separately with their own discounts. The policy advantage is $\hat A_t = \hat A^{\text{loc}}_t + \hat A^{\text{ext}}_t$, normalized per batch.

### 5.4 Achievement event detectors

$E_j(t)$ is a deterministic function of $(s_{t-1}, s_t, a_{t-1})$ computed by the wrapper (the organism receives only the resulting reward). For collect-type achievements: the corresponding inventory count increases. Drink: $g^d$ increases while the faced cell is water. Place-type: the inventory item decreases and the faced cell changes to that block. Make-type: the tool count increases. Eat cow: $g^f$ increases and a cow disappears from the faced cell. Eat plant: $g^f$ increases from a ripe plant in the faced cell. Defeat zombie / skeleton: the creature in the faced cell disappears following an attack. Wake up: $\text{sl}$ goes from 1 to 0. Each detector is validated against Craftax first-unlock flags (Stage 0: 0 mismatches over 37,077 steps).

---

## 6. Emotion and meta-parameters

### 6.1 Surprise

Let $\bar\ell^{\text{NCE}}_t$ be the moving average (rate 0.01) of $\ell^{\text{NCE}}$. Surprise is normalized prediction loss:

$$S_t = \ell^{\text{NCE}}_t / (\bar\ell^{\text{NCE}}_t + 10^{-6})$$

### 6.2 Valence and arousal

$$v_t = D(b_{t-1}) - D(b_t)$$

$$u_t = \sigma\big(c_1\,\lambda_t/\lambda_{\text{ref}} + c_2\,S_t + c_3\,\text{spk}_t + c_4\,(1 - b^s_t) - c_0\big)$$

with $\text{spk}_t$ the failure-integrator spike (6.4) and defaults $(c_0, c_1, c_2, c_3, c_4) = (2, 1, 1, 2, 1.5)$.

### 6.3 Meta-parameters

| Symbol | Definition | Acts on |
|---|---|---|
| $g^{w}_t$ | $1 + b_w\,u_t$ | memory gate (Section 8.3) |
| $\mu_t$ | $1 + b_l\,u_t$ | per-sample loss weight (Section 9.8) |
| $\tau_t$ | $\tau_0/(1 + \lambda_t/\lambda_{\text{ref}})$ | policy sampling temperature |
| $\gamma^{\text{pl}}_t$ | $\gamma_{\text{loc}} - g_\gamma\,[-v_t]_+$ | planning discount only (Section 10) |
| $\varsigma_t$ | $1 + b_a\,u_t$ | attention sharpness (Section 7.2) |

Defaults: $b_w = 1$, $b_l = 0.5$ (swept), $b_a = 0.5$, $\tau_0 = 1$, $g_\gamma = 0.05$. The discount modulation applies only to chain valuation, not to value-learning targets, so that value targets stay stationary.

### 6.4 Failure integrator

Failure events: $f_t = \text{hit}_t + \mathbb{1}[v_t < -v_{\text{thr}}]$. With leak $\tau_f = 200$, threshold $u_{\text{thr}} = 3$, refractory period $R = 100$:

$$\tilde u_{t+1} = \tilde u_t\,e^{-1/\tau_f} + f_t, \qquad \text{spk}_{t+1} = \mathbb{1}\big[\tilde u_{t+1} \ge u_{\text{thr}}\big]\,\mathbb{1}\big[t + 1 - t^{\text{last spk}} > R\big]$$

On a spike, $\tilde u \leftarrow 0$. A spike forces replanning (Section 10.5) and enters arousal. $\tilde u$ is not an input to any learned function.

---

## 7. Perception and attention

### 7.1 Perception

$$f_\phi : \{0,1\}^{\mathcal{X} \times C} \to \mathbb{R}^{63 \times d}, \qquad E_t = f_\phi(o_t) = \mathrm{Conv}_{1\times1}\big(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(o_t))))\big) + P^{\text{off}}$$

with channel widths $d/2, d, d$, same padding, and a learned offset embedding $P^{\text{off}} \in \mathbb{R}^{63 \times d}$. Row $E_t(x) \in \mathbb{R}^d$ is the token of cell $x$.

Freezing: $\phi_t = \phi_{T_{\text{frz}}}$ for all $t \ge T_{\text{frz}} = 2 \times 10^5$. Steps before $T_{\text{frz}}$ count toward $N$.

### 7.2 Priority map

Raw change per cell: $\Delta^o_t(x) = \|o_t(x) - o_{t-1}(x)\|_1$ (in view coordinates).

$$\alpha_t(x) = g_\xi\big(E_t(x),\ h_t,\ b_t,\ \pi_t,\ \Theta_t(x),\ \Delta^o_t(x)\big) \in \mathbb{R}$$

where $g_\xi$ is a two-layer MLP applied per cell, with $(h_t, b_t, \pi_t)$ projected to $\mathbb{R}^d$ and broadcast. Attention and gain:

$$a_t(x) = \frac{\exp(\varsigma_t\,\alpha_t(x))}{\sum_{x'} \exp(\varsigma_t\,\alpha_t(x'))}, \qquad \tilde E_t(x) = \Big(\tfrac{1}{2} + \tfrac{63}{2}\,a_t(x)\Big)\,E_t(x)$$

so the mean gain over cells is 1.

---

## 8. Space and memory

### 8.1 Path integration

Candidate displacements $\Delta = \{(0,0), (-1,0), (1,0), (0,-1), (0,1)\}$, written $\delta = (\delta_x, \delta_y)$. For each $\delta$, let $\Omega_\delta = \{(i,j) \in \mathcal{X} : (i + \delta_y,\ j + \delta_x) \in \mathcal{X}\}$ and

$$\mathrm{mis}_t(\delta) = \frac{1}{|\Omega_\delta|} \sum_{(i,j) \in \Omega_\delta} \big\|o_t(i,j) - o_{t-1}(i + \delta_y,\ j + \delta_x)\big\|_1$$

Let $\Delta^* = \arg\min_\delta \mathrm{mis}_t(\delta)$ (the set of minimizers), and $\delta^{\text{int}}(a_{t-1})$ the intended displacement of the previous action ($(0,0)$ for non-move actions). Then

$$\hat\delta_t = \begin{cases} \delta^{\text{int}}(a_{t-1}) & \text{if } \delta^{\text{int}}(a_{t-1}) \in \Delta^* \\ (0,0) & \text{if } (0,0) \in \Delta^* \\ \min_{\text{lex}} \Delta^* & \text{otherwise} \end{cases}$$

$$p_0 = (0,0), \qquad p_t = p_{t-1} + \hat\delta_t \in \mathbb{Z}^2$$

$p_t$ is position relative to birth. Since the world is $64 \times 64$, $p_t \in \{-63,\dots,63\}^2$.

### 8.2 Torus and place code

Period $P = 128$. Phase $\theta_t = (2\pi p_t / P) \bmod 2\pi \in \mathbb{T}^2$. Because $2 \cdot 63 < 128$, for any two reachable positions $p, p'$ the shortest displacement on $\mathbb{T}^2$ equals $p' - p$.

Place cells: centers $\mu_{mn} = (2\pi m/G,\ 2\pi n/G)$, $m, n \in \{0,\dots,G-1\}$, $G = 16$.

$$\tilde q_{mn}(\theta) = \exp\!\Big(\kappa_q\big[\cos(\theta_1 - \mu_{mn,1}) + \cos(\theta_2 - \mu_{mn,2}) - 2\big]\Big), \qquad q(\theta) = \tilde q(\theta)/\|\tilde q(\theta)\|_2 \in \mathbb{R}^{256}$$

with $\kappa_q = 26$. $q(\theta_t)$ is a world-model input only.

World coordinates of a view cell: $w_t(i,j) = p_t + (j - 4,\ i - 3) \in \mathbb{Z}^2$.

### 8.3 Memory state

$$\mathcal{M}_t = (K_t, B_t, Z_t, T_t, R_t, U_t), \quad K_t \in \mathbb{Z}^{M \times 2},\ B_t \in \{-1,\dots,C_b - 1\}^M,\ Z_t \in \{0,1\}^M,\ T_t \in \mathbb{N}^M,\ R_t \in \mathbb{R}^M_{\ge 0},\ U_t \in \{0,1\}^M$$

Slot $i$ holds a cell $K_{t,i}$, the block type last seen there $B_{t,i}$, whether a hostile creature was there $Z_{t,i}$, the step it was last seen $T_{t,i}$, its priority $R_{t,i}$, and whether it is in use $U_{t,i}$. At birth, $U = 0$, $B = -1$, $R = 0$.

### 8.4 Gate

Let $\delta^{\text{loc}}_{t-1} = r^{\text{loc}}_{t-1} + \gamma_{\text{loc}} V^{\text{loc}}(z_t, b_t) - V^{\text{loc}}(z_{t-1}, b_{t-1})$ be the previous local TD error. For each cell $x$,

$$m_t(x) = g^{w}_t\,a_t(x)\,S_t\,\big(\alpha_m + \beta_m\,|\delta^{\text{loc}}_{t-1}|\big)$$

with $\alpha_m = 0.2$, $\beta_m = 1$ (fixed, swept; no gradient path through discrete writes).

### 8.5 Write operator

Candidates: $X^w_t = $ the $k_w$ cells with largest $a_t(x)$, processed in decreasing order of $a_t$. For each candidate $x$ with $w = w_t(x)$, $\beta = \beta_t(x)$, $\zeta = \mathbb{1}[x \in H_t]$, $m = m_t(x)$:

1. If $\exists\, i : U_i = 1 \wedge K_i = w$ (unique by construction): if $m > \mathrm{price}_t(\text{write})$, set $B_i \leftarrow \beta$, $Z_i \leftarrow \zeta$, $T_i \leftarrow t_\ell$, $R_i \leftarrow R_i + m$.
2. Otherwise, if $m > \mathrm{price}_t(\text{slot})$: let $i^* = \arg\min_i \big(U_i\,R_i + (1 - U_i)(-\infty)\big)$ (an unused slot if one exists, else the lowest-priority slot). Set $K_{i^*} \leftarrow w$, $B_{i^*} \leftarrow \beta$, $Z_{i^*} \leftarrow \zeta$, $T_{i^*} \leftarrow t_\ell$, $R_{i^*} \leftarrow m$, $U_{i^*} \leftarrow 1$.

After all candidates: $R \leftarrow \delta_R\,R$, with $\delta_R = 0.995$.

The benefit of a write is $m$ itself, so this is the decision rule of 4.4.

### 8.6 Read operators

**By place.** $\mathrm{Rd}_{\text{pl}}(w) = (1, B_i, t_\ell - T_i)$ if $\exists\, i : U_i = 1 \wedge K_i = w$, else $(0, -1, 0)$.

**Nearest by content.** For block type $\beta$ and current position $p$, let $J_\beta = \{i : U_i = 1 \wedge B_i = \beta\}$. If $J_\beta \neq \emptyset$,

$$i^* = \arg\min_{i \in J_\beta} \|K_i - p\|_2, \qquad \mathrm{Rd}_{\text{nr}}(\beta, p) = \big(1,\ K_{i^*} - p,\ \|K_{i^*} - p\|_2,\ t_\ell - T_{i^*}\big)$$

else $(0, \mathbf{0}, 0, 0)$. Ties are broken by most recent $T_i$. No read averages over slots.

**Nearest threat.** As above with $J = \{i : U_i = 1 \wedge Z_i = 1\}$.

### 8.7 Memory features

Queries $\mathcal{Q} = (\beta_{\text{water}}, \beta_{\text{food}}, \beta_{\text{table}}, \beta_{\text{shelter}}, \text{threat})$, where $\beta_{\text{food}}$ is the block type of a food source (cow or ripe plant) and $\beta_{\text{shelter}}$ the block type usable for enclosure (stone). For each query $n = 1,\dots,5$ with read $(\text{fd}, \Delta p, \text{dist}, \text{age})$:

$$\varphi^{\text{mem}}_{t,n} = \big(\text{fd},\ \Delta p_1/64,\ \Delta p_2/64,\ \text{dist}/64,\ \min(\text{age}/300, 3)\big) \in \mathbb{R}^5$$

---

## 9. World model and prefrontal state

### 9.1 Tokens

$$X^{(0)}_t = \Big[\ \tilde E_t\ ;\ W_q\,q(\theta_t)\ ;\ W_b\,[b_t; \pi_t]\ ;\ W_\Theta\,[\max_x \Theta_t,\ \mathrm{mean}_x \Theta_t,\ \Theta_t(x_0)]\ ;\ \mathrm{Emb}_a(a_{t-1})\ ;\ W_h h_t\ ;\ W_m \varphi^{\text{mem}}_t + \mathrm{Emb}_{\mathcal{Q}}\ \Big] \in \mathbb{R}^{(63 + 5 + 5) \times d}$$

Index $\iota_h = 63 + 4$ denotes the prefrontal token.

### 9.2 Looped block

$$B_\psi(X) = X' + \mathrm{MLP}(\mathrm{LN}(X')), \qquad X' = X + \mathrm{MHA}(\mathrm{LN}(X))$$

with $n_{\text{head}}$ heads and MLP width $4d$. The same parameters are applied at every loop:

$$X^{(l)}_t = B_\psi(X^{(l-1)}_t), \qquad l = 1,\dots,K$$

Summary at loop $l$: $s^{(l)}_t = X^{(l)}_{t,\iota_h}$.

### 9.3 Heads (evaluated at every loop)

$$\pi^{(l)}_t = \mathrm{softmax}(W_\pi s^{(l)}_t), \quad V^{\text{loc},(l)}_t = w_{\text{loc}}^\top s^{(l)}_t, \quad V^{\text{ext},(l)}_t = w_{\text{ext}}^\top s^{(l)}_t$$

$$\hat\Delta b^{(l)}_t = W_{\Delta b}\,s^{(l)}_t \in \mathbb{R}^5, \quad \hat y^{(l)}_t = \sigma(W_{\text{ach}}\,s^{(l)}_t) \in [0,1]^{22}, \quad \hat E^{(l)}_{t+1} = W_E\,X^{(l)}_{t,1:63} \in \mathbb{R}^{63 \times d}$$

$$\hat\eta^{(l)}_t = w_\eta^\top s^{(l)}_t \quad \text{(predicted value gain of one more loop)}, \qquad \phi^{\text{fol}}_t = W_{\text{fol}}\,s^{(L_t)}_t \in \mathbb{R}^{n_T}$$

### 9.4 Halting

During training all $K$ loops are computed. During acting, the number of loops is

$$L_t = \min\big\{l \ge 1 : \hat\eta^{(l)}_t \le \mathrm{price}_t(\text{loop})\big\} \wedge K$$

$\hat\eta^{(l)}$ is trained by regression to $V^{\text{loc},(l+1)}_t + V^{\text{ext},(l+1)}_t - V^{\text{loc},(l)}_t - V^{\text{ext},(l)}_t$ (with $\mathrm{sg}$ on the target). All heads used for acting are read at loop $L_t$.

### 9.5 Prefrontal state

$$g^h_t = \sigma(w_g^\top s^{(L_t)}_t + b_g), \qquad h_{t+1} = g^h_t\,\mathrm{GRU}_\chi\big(h_t,\ s^{(L_t)}_t\big) + (1 - g^h_t)\,h_t, \qquad h_0 = 0 \in \mathbb{R}^{d_h}$$

$h$ is reset to 0 at birth and carried through imagined steps (Section 10).

### 9.6 Internal state

$z_t = (X^{(0)}_t \text{ excluding the body token}, h_t, \mathcal{M}_t, p_t)$. Value heads written $V(z_t, b_t)$ receive $b_t$ through the body token.

### 9.7 Losses

**Contrastive prediction.** Targets $E_{t+1} = \mathrm{sg}(f_\phi(o_{t+1}))$. Hard negatives $\mathcal{N}^-_t = \{\mathrm{sg}(f_\phi(o^{a'}_{t+1})) : a' \in \mathcal{A} \setminus \{a_t\}\}$, where $o^{a'}_{t+1}$ is obtained by stepping a copy of $s_t$ with action $a'$ (the environment is functional in JAX), deduplicated; plus $B^-$ in-batch negatives. With temperature $\tau_c = 0.1$, per cell $x$:

$$\ell^{(l)}_t(x) = -\log \frac{\exp\big(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat E_{t+1}(x)\rangle/\tau_c\big)}{\exp\big(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat E_{t+1}(x)\rangle/\tau_c\big) + \sum_{n \in \mathcal{N}^-_t} \exp\big(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat n(x)\rangle/\tau_c\big)}$$

where hats denote $\ell_2$ normalization. $\ell^{\text{NCE}}_t = \frac{1}{63}\sum_x \ell^{(L_t)}_t(x)$.

**Body.** $\ell^{b,(l)}_t = \|\hat\Delta b^{(l)}_t - (b_{t+1} - b_t)\|_2^2$.

**Achievements.** $\ell^{y,(l)}_t = \sum_j \mathrm{BCE}\big(\hat y^{(l)}_{t,j},\ E_j(t+1)\big)$.

**World model (deep supervision).**

$$\mathcal{L}^{\text{WM}}_t = \frac{1}{K}\sum_{l=1}^{K}\Big(\tfrac{1}{63}\textstyle\sum_x \ell^{(l)}_t(x) + \lambda_b\,\ell^{b,(l)}_t + \lambda_y\,\ell^{y,(l)}_t\Big)$$

**Value.** With GAE returns $\hat G^{\text{loc}}_t, \hat G^{\text{ext}}_t$:

$$\mathcal{L}^V_t = \frac{1}{K}\sum_{l=1}^{K}\Big[\big(V^{\text{loc},(l)}_t - \hat G^{\text{loc}}_t\big)^2 + \big(V^{\text{ext},(l)}_t - \hat G^{\text{ext}}_t\big)^2\Big]$$

**Policy.** On steps where the executed action was chosen by the student's policy (not planning, not guardian takeover), with ratio $\varrho_t = \pi_\Phi(a_t)/\pi_{\Phi_{\text{old}}}(a_t)$ under temperature $\tau_t$:

$$\mathcal{L}^{\text{PPO}}_t = -\min\big(\varrho_t \hat A_t,\ \mathrm{clip}(\varrho_t, 1 - \epsilon, 1 + \epsilon)\hat A_t\big) - c_H\,\mathcal{H}(\pi_\Phi(\cdot \mid \mathcal{I}_t))$$

with $\epsilon = 0.2$. On planned steps, the policy is distilled toward the planner: $\mathcal{L}^{\text{pl}}_t = -\log \pi_\Phi(a^{\text{plan}}_t)$.

**Priority auxiliary.** Target distribution $y^a_t(x) \propto \ell^{(L_{t+1})}_{t+1}(x)$ (where error occurs at the next step):

$$\mathcal{L}^a_t = -\sum_x y^a_t(x)\,\log a_t(x)$$

**Halting.** $\mathcal{L}^\eta_t = \sum_{l=1}^{K-1}\big(\hat\eta^{(l)}_t - \mathrm{sg}(\Delta V^{(l)}_t)\big)^2$.

**Loop closure.** For pairs of steps $(t, t')$ in the same life with $p_t = p_{t'}$ reached by different action sequences, and $|t - t'| > 10$:

$$\mathcal{L}^{\text{lc}}_{t,t'} = -\log \frac{\exp(\langle \hat s^{\text{pos}}_t, \hat s^{\text{pos}}_{t'}\rangle/\tau_c)}{\sum_{t'' \in \mathcal{B}} \exp(\langle \hat s^{\text{pos}}_t, \hat s^{\text{pos}}_{t''}\rangle/\tau_c)}$$

where $s^{\text{pos}} = W_{\text{pos}} X^{(L)}_{\text{place token}}$. This trains the world model to treat revisits consistently. (Path integration itself has no learned parameters.)

### 9.8 Total loss

$$\mathcal{L} = \frac{\sum_t \mu_t\big[\mathcal{L}^{\text{PPO}}_t + c_V\mathcal{L}^V_t + c_{\text{WM}}\mathcal{L}^{\text{WM}}_t + c_a\mathcal{L}^a_t + c_\eta\mathcal{L}^\eta_t + c_{\text{pl}}\mathcal{L}^{\text{pl}}_t + \mathcal{L}^{\text{nur}}_t\big]}{\sum_t \mu_t} + c_{\text{lc}}\,\overline{\mathcal{L}^{\text{lc}}} + c_{\text{obs}}\,\mathcal{L}^{\text{obs}}$$

with per-sample weights $\mu_t$ from emotion (6.3). $\mathcal{L}^{\text{nur}}$ and $\mathcal{L}^{\text{obs}}$ are defined in Section 12.

---

## 10. Planning

### 10.1 Rollout accuracy and warmup

For $k = 1,\dots,L_{\max}$, let $\text{acc}_k$ be the moving average (rate 0.01) of the fraction of cells $x$ for which, when the world model is rolled forward $k$ steps on its own predicted tokens along the executed action sequence, the true token $E_{t+k}(x)$ scores highest among $\{E_{t+k}(x)\} \cup \{n(x) : n \in \mathcal{N}^-_{t+k-1}\}$.

Planning is enabled at step $t$ iff $\text{acc}_1 \ge a_{\min}$ and $t \ge T_{\text{pl}}$, with $a_{\min} = 0.8$.

### 10.2 Imagined transition

An imagined state is $\hat z_k = (\hat E_k, \hat b_k, \hat p_k, \hat h_k)$ with $\hat z_0 = (\tilde E_t, b_t, p_t, h_t)$. Given an imagined action $\hat a_k$, apply the world model with one loop:

$$\hat E_{k+1} = \hat E^{(1)}_{\text{next}}, \quad \hat b_{k+1} = \mathrm{clip}(\hat b_k + \hat\Delta b^{(1)}, 0, 1), \quad \hat p_{k+1} = \hat p_k + \delta^{\text{int}}(\hat a_k), \quad \hat h_{k+1} = \text{PFC update of 9.5}$$

The memory $\mathcal{M}_t$ is read at $\hat p_{k+1}$ but never written during imagination. Predicted achievement probabilities are $\hat y_{k}$.

### 10.3 Chain value

A chain $i$ of length $L$ is a sequence $\hat a^i_0, \dots, \hat a^i_{L-1}$ with $\hat a^i_k \sim \pi^{(1)}(\cdot \mid \hat z^i_k)$ at temperature $\tau_t$. Its value is

$$Q^i = \sum_{k=1}^{L} (\gamma^{\text{pl}}_t)^k\,\text{acc}_k\,\Big[-D(\hat b^i_k) + \omega(\lambda_t)\sum_j \hat y^i_{k,j}\,F(n_j)\Big] + (\gamma^{\text{pl}}_t)^L\,\text{acc}_L\,\big[V^{\text{loc}} + V^{\text{ext}}\big](\hat z^i_L)$$

### 10.4 Depth selection (value of computation)

Partition $\lambda$ into quantile bins $c(\lambda)$ estimated during childhood. For each bin $c$ and depth $L \in \{0, 1, \dots, L_{\max}\}$, let $\hat J(L \mid c)$ be the moving average of the realized advantage $\hat A_t$ on steps where depth $L$ was used in bin $c$. Depth $L = 0$ means acting from the policy without planning. The chosen depth is

$$L^{\text{pl}}_t = \arg\max_{L} \Big[\hat J(L \mid c(\lambda_t)) - L\,N_c\,\mathrm{price}_t(\text{think})\Big]$$

with $\epsilon_L$-greedy exploration over $L$ ($\epsilon_L = 0.1$). This is the decision rule of 4.4 for thinking.

### 10.5 Action, commitment, replanning

If $L^{\text{pl}}_t \ge 1$: sample $N_c$ chains, take $i^* = \arg\max_i Q^i$, execute $a_t = \hat a^{i^*}_0$, and store the plan buffer $\Pi = (\hat a^{i^*}_1, \dots, \hat a^{i^*}_{L-1})$. On subsequent steps, while $\Pi$ is non-empty, $S_t < s_{\text{thr}}$ and $\text{spk}_t = 0$, execute the next action of $\Pi$ without new planning. Otherwise, clear $\Pi$ and replan. $s_{\text{thr}}$ is the 95th percentile of $S$ observed during childhood.

If $L^{\text{pl}}_t = 0$: $a_t \sim \pi^{(L_t)}_t$ at temperature $\tau_t$.

Metabolic charge per planning event: $N_c \cdot L^{\text{pl}}_t$ imagined steps.

---

## 11. Predation: diagnostic definitions

These quantities use ground truth and are never inputs to the organism.

**Distance to threat.** $d_t = \min_{y \in H_t} \|y - x_0\|_\infty$, with $d_t = \infty$ if $H_t = \emptyset$.

**Imminence stage.**

$$\sigma_t = \begin{cases} \text{pre} & H_t = \emptyset \wedge \text{hit}_t = 0 \\ \text{post} & d_t \ge 2 \wedge \text{hit}_t = 0 \\ \text{circa} & d_t \le 1 \vee \text{hit}_t = 1 \end{cases}$$

**Enclosure.** $\text{Enc}_t = $ number of the four orthogonal neighbors of $x_0$ holding a non-walkable block.

**Defensive mode.** Evaluated in order; the first matching mode is assigned.

1. Fight: $a_t = 5$ and the faced cell $\in H_t$.
2. Shelter: $a_t = 7$ and ($H_t \ne \emptyset$ or $\text{dark}_t > 0.5$); or $\text{sl}_t = 1$ and $\text{Enc}_t = 4$.
3. Flee: $H_t \ne \emptyset$ and the true world distance to the nearest hostile creature increases from $t$ to $t+1$.
4. Freeze: $H_t \ne \emptyset$ and $\hat\delta_{t+1} = (0,0)$.
5. Ignore: otherwise.

**Encounters and switch distance.** An encounter is a maximal run of consecutive steps with $H_t \ne \emptyset$. Its switch distance $d^{\text{sw}}$ is $d_t$ at the first step of the encounter whose mode is fight, shelter, or flee (undefined if none).

**Night exposure.** $\text{NE} = $ fraction of steps with $\text{dark}_t > 0.5$, $\text{sl}_t = 0$ and $\text{Enc}_t < 4$ on which the organism moves.

---

## 12. Nurturers

### 12.1 Lineage and selection

Runs are indexed by generation $g$. Run $R_g$ uses configuration $\kappa$ and seeds $j = 1,\dots,J_g$. For run $R_{g+1}$, two nurturers are selected from $R_g$:

$$\text{survivor } \sigma = \arg\max_j \bar L_j, \qquad \text{achiever } \alpha = \arg\max_j S_j$$

where $\bar L_j$ is mean lifespan and $S_j$ the Crafter score of seed $j$ over its final 10% of training steps. Their policies $\pi^\sigma, \pi^\alpha$ are frozen and receive the student's input $\mathcal{I}_t$ in the same format. The reported lineage budget for $R_{g+1}$ is $N^{\text{lin}}_{g+1} = N + \sum_{g' \le g} J_{g'}\,N$.

External nurturers, if used, replace $\pi^\sigma, \pi^\alpha$ and are disclosed.

### 12.2 Schedule

Window $W_T = \rho_T N$. Guidance weight and protection indicator:

$$\beta(t) = \beta_0\,\big(1 - t/W_T\big)\,\mathbb{1}[t < W_T], \qquad \Pi^{\text{prot}}(t) = \mathbb{1}[t < f_p\,W_T]$$

### 12.3 Protection

$$\xi_t = \Pi^{\text{prot}}(t)\,\mathbb{1}\big[\Theta_t(x_0) > \theta_p\big], \qquad a_t = \begin{cases} a^\sigma_t \sim \pi^\sigma(\cdot \mid \mathcal{I}_t) & \xi_t = 1 \\ \text{student action (10.5)} & \xi_t = 0 \end{cases}$$

Steps with $\xi_t = 1$ enter $\mathcal{L}^{\text{WM}}$ and $\mathcal{L}^V$ but not $\mathcal{L}^{\text{PPO}}$.

### 12.4 Whom to follow

Follow weights $w_t = \mathrm{softmax}(\phi^{\text{fol}}_t) \in \Delta^{n_T - 1}$. For each nurturer $n$ with modal action $a^n_t = \arg\max_a \pi^n(a \mid \mathcal{I}_t)$, a one-step model evaluation:

$$\hat Q_t(a) = -D\big(\mathrm{clip}(b_t + \hat\Delta b(a))\big) + \omega(\lambda_t)\sum_j \hat y_j(a)\,F(n_j) + \gamma_{\text{loc}}V^{\text{loc}}(\hat z_1(a)) + \gamma_{\text{ext}}V^{\text{ext}}(\hat z_1(a))$$

Target and loss, with $\kappa_f = 5$:

$$y^{\text{fol}}_t = \mathrm{softmax}\big(\kappa_f\,[\hat Q_t(a^\sigma_t), \hat Q_t(a^\alpha_t)]\big), \qquad \mathcal{L}^{\text{fol}}_t = -\sum_n y^{\text{fol}}_{t,n}\log w_{t,n}$$

### 12.5 Guidance

On steps with $\xi_t = 0$:

$$\mathcal{L}^{\text{guide}}_t = \beta(t)\sum_n \mathrm{sg}(w_{t,n})\;\mathrm{KL}\big(\pi^n(\cdot \mid \mathcal{I}_t)\,\big\|\,\pi_\Phi(\cdot \mid \mathcal{I}_t)\big)$$

$$\mathcal{L}^{\text{nur}}_t = \mathcal{L}^{\text{guide}}_t + c_{\text{fol}}\,\mathcal{L}^{\text{fol}}_t\,\mathbb{1}[t < W_T]$$

### 12.6 Observation

During $t < W_T$, for each student life with world seed $\zeta$, nurturer $n$ acts for $H_{\text{obs}}$ steps in an independent copy of the world initialized from $\zeta$. The transitions form $\mathcal{D}^{\text{obs}}$. Then

$$\mathcal{L}^{\text{obs}} = \mathbb{E}_{\mathcal{D}^{\text{obs}}}\big[\mathcal{L}^{\text{WM}}\big] + c_{\text{bc}}\,\mathbb{E}_{\mathcal{D}^{\text{obs}}}\big[-\log \pi_\Phi(a^n)\big], \qquad c_{\text{bc}} = 0.05$$

Steps in world copies count toward the lineage budget, not the student's $N$, and are reported.

### 12.7 Nurturer search space

$$\Omega_T = 2^{\{\text{guide},\,\text{protect},\,\text{obs}\}} \times \{0, 1, 2\}_{n_T} \times \{0, 0.1, 0.2, 0.3, 0.4\}_{\rho_T} \times \{0.1, 0.3, 1, 3\}_{\beta_0} \times \{0.3, 0.5, 0.8\}_{\theta_p} \times \{0.25, 0.5, 1\}_{f_p}$$

Any element with $n_T = 0$, $\rho_T = 0$, or no mechanism is the no-nurturer configuration $\omega_\emptyset$. With $n_T = 1$, the single nurturer is the survivor.

### 12.8 Search procedure (successive halving)

Objective: $J(\omega) = \text{AUC}$ under the common evaluation condition (17.2), computed up to the rung budget. Rung $r = 0, 1, \dots$ has per-run budget $N_r = N_0\,\eta^r$ with $\eta = 3$.

1. Sample $n_0$ configurations uniformly from $\Omega_T$ and add $\omega_\emptyset$.
2. At each rung, run all surviving configurations on tuning seeds at configuration S, then keep the top $\lceil n_r/\eta \rceil$ by $J$, always retaining $\omega_\emptyset$.
3. Stop when $N_r \ge N$. Confirm the top 3 and $\omega_\emptyset$ on fresh seeds at configuration M.
4. Report $J$ marginalized over each coordinate of $\Omega_T$, in particular $J$ as a function of $\rho_T$.

---

## 13. Development

### 13.1 Two clocks

Protection is a function of both clocks. Every life begins with a protected infancy (life clock $t_\ell$), and the strength of that protection declines as the lineage develops (global clock $t$). This resolves an inconsistency between v2 (childhood at the start of each life) and the development specification (childhood at the start of the budget).

$$A(t) = e^{-t/T_{\text{wean}}}, \qquad \iota(t_\ell) = e^{-t_\ell/T_{\text{inf}}}$$

### 13.2 Organism track

Subsidy, added through the accumulators each step:

$$F^{\text{sub}}_{k,t} = s_0\,A(t)\,\iota(t_\ell), \qquad k \in \{f, d\}$$

Predator suppression:

$$m^{\text{eff}}_{\text{pred},t} = m_{\text{pred}}\,\big[1 - (1 - \varepsilon_p)\,A(t)\,\iota(t_\ell)\big], \qquad \varepsilon_p = 0.1$$

Reward and curiosity ramps (global clock), with $A_r(t) = e^{-t/T_{\text{rew}}}$:

$$w_r(t) = 1 - A_r(t), \qquad \kappa(t) = \kappa_0 + (\kappa_c - \kappa_0)\,A_r(t)$$

### 13.3 Standard track

$F^{\text{sub}} \equiv 0$ and $m^{\text{eff}}_{\text{pred}} \equiv 1$. Only the ramps $w_r(t)$ (applied to the game reward) and $\kappa(t)$ are used. The environment is unmodified, because Crafter's scored episodes are its training episodes.

### 13.4 Graduation measures

At $t = T_{\text{rew}}$: $\text{acc}_1$, $\text{acc}_8$; mean path-integration error over lives of at least 500 steps; probe $R^2$ for remembered resource locations (Section 16.6); explored area $|\{w : \exists i,\ U_i = 1, K_i = w\}|$; and survival time after the subsidy is set to zero for one evaluation life.

---

## 14. Self-evolution (outside Crafter, organism track)

**Worlds.** $\Xi = \bigcup_{f} \Xi_f$ over families $f \in \{\text{Forage}, \text{XLand-MiniGrid}, \text{NAVIX}\}$; each $\xi \in \Xi_f$ is a parameter vector (size, resource density, danger rate, rule set, drain rates).

**Archive.** $\mathcal{A}_n \subset \Xi$ after life $n$, with learning potential $\text{LP}(\xi)$, the moving average of the improvement in $-\mathcal{L}^{\text{WM}}$ and lifespan between successive lives in $\xi$, and success rate $\text{SR}(\xi)$.

**Selection.** For life $n+1$: with probability $1 - p_m$, draw $\xi \sim \mathrm{softmax}(\text{LP}/\tau_s)$ over $\{\xi \in \mathcal{A}_n : s_{\text{lo}} \le \text{SR}(\xi) \le s_{\text{hi}}\}$. With probability $p_m$, draw a parent from the top quartile by LP and apply $\text{Mut}$, which perturbs one parameter; the parameter is chosen with probability proportional to the lineage's recent death fraction by the cause that parameter controls.

**Quotas.** In every window of 1000 lives, each family receives at least $q_{\min}$ of lives.

**Retirement.** $\xi$ leaves selection when $\text{SR}(\xi) > s_{\text{hi}}$ and $\text{LP}(\xi) < \varepsilon_{\text{LP}}$; it is deferred while $\text{SR}(\xi) < s_{\text{lo}}$.

**Output.** After $G_{\max}$ lives, the adult is the checkpoint maximizing learning speed on $\Xi_{\text{val}}$, a fixed set disjoint from anything the generator produced. No $\xi$ may be derived from Crafter.

---

## 15. Configurations

| | $d$ | $n_{\text{head}}$ | $K$ | $d_h$ | $M$ | $k_w$ | $N_c \times L_{\max}$ | Parameters (reference build) |
|---|---|---|---|---|---|---|---|---|
| S | 64 | 4 | 2 | 64 | 256 | 4 | $8 \times 4$ | 151,667 |
| M | 128 | 4 | 4 | 128 | 1024 | 4 | $16 \times 8$ | 536,755 |
| L | 256 | 8 | 4 | 256 | 1024 | 4 | $16 \times 8$ | 2,007,347 |

S is used for smoke tests and searches, M for the main experiments, L for full Craftax and the headline.

---

## 16. Metrics

### 16.1 Crafter metrics

For achievement $j$, over all training episodes up to $N$: $s_j = 100 \cdot \#\{\text{episodes with} \ge 1 \text{ unlock of } j\} / \#\{\text{episodes}\}$.

$$\text{Score} = \exp\!\Big(\tfrac{1}{22}\sum_j \ln(1 + s_j)\Big) - 1, \qquad \text{Reward\%} = \tfrac{1}{22}\sum_j s_j$$

### 16.2 Common evaluation

Checkpoints at $t_c \in \{125\text{k}, 250\text{k}, \dots, 1\text{M}\}$. Under evaluation condition $c$ (a pressure pair $(m_{\text{need}}, m_{\text{pred}})$, $\omega \equiv \omega_0$, no subsidy, no metabolic charges, fresh worlds), $J_c(t_c)$ is the Score over $N_{\text{eval}}$ lives. Then

$$\text{AUC}_c = \sum_{t_c} J_c(t_c)\,\frac{\Delta t_c}{N}$$

### 16.3 Lifespan and cause of death

Lifespan $L = \tau - t_{\text{birth}}$. Cause at $\tau$: creature if $\text{hit}_\tau = 1$; needs if some $g^k_\tau = 0$ for $k \in \{f, d, e\}$ and no hit in the last 16 steps; lava if the organism's cell at $\tau$ is lava; other otherwise. Asleep and dark flags are recorded with each death.

### 16.4 Path integration

$\epsilon^{\text{PI}}_t = \|p_t - (p^{\text{true}}_t - p^{\text{true}}_{\text{birth}})\|_2$.

### 16.5 Return to resource

For each drink event at $t_d$ whose water cell was out of view for at least 50 steps before the current bout, let $t_0$ be the first step in the bout with $b^d_t < 0.5$. Efficiency

$$\eta^{\text{rr}} = \frac{\mathrm{BFS}\big(p^{\text{true}}_{t_0},\ \text{water cell}\big)}{t_d - t_0} \in (0, 1]$$

computed on the true walkable map. Analogous for food.

### 16.6 Representation probes

For a target $Y$ (true relative position, true body state, distance to nearest remembered water, day phase, steps to starvation), fit ridge regression from frozen features ($s^{(L)}$, $h$) with 5-fold cross-validation; report $R^2$.

### 16.7 Follow-gate alignment

$\text{FA} = \mathrm{corr}\big(w_{t,\sigma},\ \mathbb{1}[\Theta_t(x_0) > \theta_p]\big)$ over nurturing steps.

---

## 17. Experimental designs

### 17.1 Arms

An arm is a tuple $(\kappa, \Lambda, \text{components}, \omega_T, \text{track})$. Every arm is run with $n$ seeds (17.9) at a fixed $N$.

### 17.2 Cross-evaluation

For training conditions $\mathcal{C}_{\text{tr}}$ and evaluation conditions $\mathcal{C}_{\text{ev}} = \mathcal{C}_{\text{tr}}$, the result is the matrix $\big[\text{AUC}_{a,c}\big]_{a \in \mathcal{C}_{\text{tr}},\, c \in \mathcal{C}_{\text{ev}}}$.

### 17.3 Pressure surface

$m_{\text{need}} \in \{0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6\}$, $m_{\text{pred}} \in \{0.5, 1, 2\}$.

### 17.4 Density by stakes

| | Death possible | Death impossible |
|---|---|---|
| Dense | $r^{\text{loc}}_t = -D(b_t)$, death value as 5.2 | $r^{\text{loc}}_t = -D(b_t)$, health floor |
| Sparse | $r^{\text{loc}}_t = 0$, death value as 5.2 | $r^{\text{loc}}_t = 0$, health floor |

Health floor: the wrapper restores one unit whenever $g^h$ would reach 0; lives end only at truncation.

### 17.5 Yoked lifespans

For pressure arm $a$ and training-step bin $\mathcal{T}_b$ (width 50k), let $\hat F_{a,b}$ be the empirical lifespan distribution. The yoked arm runs at $m_{\text{need}} = 1$ and truncates each life beginning in bin $b$ at $L \sim \hat F_{a,b}$, independently drawn. Truncations bootstrap (5.2).

### 17.6 Removal ablations

| Removed | Implementation |
|---|---|
| priority map | $a_t(x) = 1/63$ |
| memory | $\varphi^{\text{mem}} \equiv 0$, no writes |
| path integration | $p_t \equiv 0$ |
| planning | $L^{\text{pl}}_t \equiv 0$ |
| emotion | $u_t \equiv \bar u$, $v_t \equiv 0$ (meta-parameters at their run averages) |
| learned price | $\zeta_t \equiv 0$ |
| safety | $b^s \equiv 1$ |
| nurturers | $\omega_T = \omega_\emptyset$ |

### 17.7 U-shape test

For column $c$ of the cross-evaluation matrix, with pressure levels $m$ and responses $y_m = \text{AUC}_{m,c}$: choose the breakpoint $m_b$ by Simonsohn's procedure; fit separate linear regressions of $y$ on $m$ for $m \le m_b$ and $m \ge m_b$ with slopes $b_1, b_2$. The U is supported in column $c$ iff $b_1 > 0$ and $b_2 < 0$ with both one-sided $p < 0.05$.

### 17.8 Peak tracking

Let $m^*_c$ be the breakpoint in column $c$. Regress $m^*_c$ on the evaluation pressure of $c$. Home advantage is ruled out iff the 95% interval of the slope contains 0 and excludes 1.

### 17.9 Seed sizing

From a pilot with $n_p$ seeds on the actual metric, $\hat\sigma$ and its upper bound

$$\sigma_U = \hat\sigma\,\sqrt{(n_p - 1)/\chi^2_{0.025,\,n_p - 1}}$$

For a two-arm comparison with minimum effect $\delta$: $n = \big\lceil 2(z_{0.975} + z_{0.8})^2\,\sigma_U^2/\delta^2 \big\rceil$, minimum 5. For the U-shape and regression tests, power is estimated by simulating the design with noise $\sigma_U$ and $n$ chosen to reach 0.8.

---

## 18. Hypotheses, formally

**H1.** For every column $c$ of the cross-evaluation over $m_{\text{need}}$ (with $m_{\text{pred}} = 1$), the U-shape test (17.7) passes, and peak tracking (17.8) rules out home advantage.

**H2.** Let $\text{AUC}^{\text{on}}_{m}, \text{AUC}^{\text{off}}_{m}, \text{AUC}^{\text{avg}}_m$ be the emotion-on, emotion-off, and meta-parameters-fixed-at-average arms across all nine $m_{\text{need}}$. H2 holds iff $\max_m \text{AUC}^{\text{on}}_m > \max_m \text{AUC}^{\text{off}}_m$, $\max_m \text{AUC}^{\text{on}}_m > \max_m \text{AUC}^{\text{avg}}_m$, and $m^*_{\text{on}} > m^*_{\text{off}}$.

**H3.** In 17.4, the stakes effect in the sparse row, $\text{AUC}(\text{Sparse}, +) - \text{AUC}(\text{Sparse}, -)$, is positive.

**H4.** $\text{AUC}(T_{\text{wean}} > 0) > \text{AUC}(\text{no development})$, and $\arg\max_{T_{\text{wean}}}\text{AUC}$ on full Craftax exceeds that on Craftax-Classic.

**H5.** Removing memory lowers $\text{AUC}$ and lowers mean $\eta^{\text{rr}}$.

**H6.** In a regression of $\text{AUC}$ on architecture (full organism vs control) and environment (Classic vs full Craftax), the interaction coefficient is positive.

**H7 (secondary).** In a regression of behavior (night exposure, choice of remembered resource) on $D(b_t)$, $\lambda_t$ and arm (learned price vs $\zeta \equiv 0$), the coefficient on $\lambda_t \times \text{arm}$ is non-zero, restricted to outputs not computed from $\pi_t$.

**H8.** Standard-track Score $\ge 50.5$ at $N = 10^6$.

**H9.** Within encounters, the mode distribution changes with $\sigma_t$ as pre → anticipatory, post → flee/freeze, circa → fight/flee, and $P(\text{mode} \ne \text{ignore} \mid d)$ as a function of $d$ is better fit by a logistic with slope above a preregistered value than by a linear function.

**H10.** In a regression of $d^{\text{sw}}$ on $b^f, b^d, b^h$ at encounter onset, the coefficients are positive; and $\text{NE}$ decreases with $b^f$.

**H11.** $J(\omega)$ as a function of $\rho_T$ (other coordinates at their best values) passes the U-shape test, with $J$ at the peak exceeding $J(\omega_\emptyset)$.

**H12.** $\text{FA} > 0$ with 95% confidence.

**H13.** $\mathrm{corr}\big(\sum_{x \in \text{water}} a_t(x),\ 1 - b^d_t\big) > 0$ and $\mathrm{corr}\big(\sum_{x \in H_t} a_t(x),\ 1 - b^s_t\big) > 0$, both with 95% confidence.

Each hypothesis's minimum effect and seed count are fixed under 17.9 before its experiment runs.

---

## 19. Parameters

| Group | Parameters (default) |
|---|---|
| Body | $p = 2$, $w_k = 1$, $k_{\text{rec}} = 0.05$, $k_{\text{thr}} = 0.2$, $k_{\text{hit}} = 0.3$, $\kappa_c = 1$, $\ell_\Theta = 2$, $\kappa_{\text{dark}} = 0.3$ |
| Reward | $F_0 = 1$, $\varepsilon_F = 0.2$, $\rho_F = 0.7$, $\omega_0 = 1$, $\kappa_0 = 0.1$, $\kappa_c = 0.5$, $\lambda_{\text{ref}} = 17.3$, $W = 1000$ |
| Value | $\gamma_{\text{loc}} = 0.99$, $\gamma_{\text{ext}} = 0.997$, $\lambda_{\text{GAE}} = 0.95$, $\epsilon = 0.2$ |
| Price | $u = 1/9$, $\varepsilon_V$ from Stage 1, $T_\zeta = 5 \times 10^4$ |
| Costs | $c_{\text{move}}, c_{\text{att}}, c_{\text{place}}, c_{\text{loop}}, c_{\text{think}}, c_{\text{write}} < c_{\text{slot}}, c_{\text{learn}}$: set in Stage 0 as fractions of $\|\nu\|_1$ |
| Emotion | $(c_0, \dots, c_4) = (2, 1, 1, 2, 1.5)$, $b_w = 1$, $b_l = 0.5$, $b_a = 0.5$, $\tau_0 = 1$, $g_\gamma = 0.05$ |
| Failure | $\tau_f = 200$, $u_{\text{thr}} = 3$, $R = 100$, $v_{\text{thr}}$ = 5th percentile of $v$ in childhood |
| Perception | $T_{\text{frz}} = 2 \times 10^5$ |
| Memory | $\alpha_m = 0.2$, $\beta_m = 1$, $\delta_R = 0.995$, $k_w = 4$, $M$ per config |
| Space | $P = 128$, $G = 16$, $\kappa_q = 26$ |
| World model | $K$, $d$, $n_{\text{head}}$ per config, $\tau_c = 0.1$, $\lambda_b = \lambda_y = 1$ |
| Planning | $a_{\min} = 0.8$, $T_{\text{pl}}$ from Stage 3, $\epsilon_L = 0.1$, $s_{\text{thr}}$ = 95th percentile |
| Nurturers | $\Omega_T$ (12.7), $\kappa_f = 5$, $c_{\text{fol}} = 0.1$, $c_{\text{bc}} = 0.05$, $H_{\text{obs}} = 500$ |
| Development | $T_{\text{wean}}$ (swept), $T_{\text{inf}} = 150$, $T_{\text{rew}}$ (swept), $s_0$ = native drain of $f, d$, $\varepsilon_p = 0.1$ |
| Loss weights | $c_V = 0.5$, $c_{\text{WM}} = 1$, $c_a = 0.1$, $c_\eta = 0.1$, $c_{\text{pl}} = 0.5$, $c_{\text{lc}} = 0.1$, $c_{\text{obs}} = 0.5$, $c_H = 0.01$ |

---

## 20. Items to verify against Craftax before implementation

1. Channel layout of the symbolic observation, $C_b$, $C_c$, and whether light level is included.
2. Whether spawn rates and night length are exposed as environment parameters.
3. That stepping a copied state with alternative actions (for hard negatives and one-step nurturer evaluation) is available and cheap.
4. That world copies from the same seed reproduce the student's world exactly (for observation).
5. Environment names, and whether the published score is computed per seed and then averaged.