# Organism v5: formal specification

*27 September 2026. This is v4 ([SPEC_v4.md](SPEC_v4.md)) with every fix from the v4 review ([V4_REVIEW.md](V4_REVIEW.md)) and Manas's additions of 27 Sep: damage and death context as inputs, darkness kept as a threat that shelter can remove, and memory of creatures. Section 0.1 lists every change. Section 0.2 gives each symbol one meaning.*

---

## 0. Notation and conventions

- $t \in \mathbb{N}$: global environment step, summed over all parallel environments. $N = 10^6$: total budget.
- $t_\ell \in \mathbb{N}$: life clock, the steps since the current organism was born. It resets to 0 at each birth.
- $i_{\text{env}} \in \{1,\dots,n_{\text{env}}\}$: index of a parallel environment slot. Every time-indexed quantity is per slot unless stated; the index is suppressed.
- $\mathcal{A} = \{0,\dots,16\}$: actions, in Crafter order: 0 noop, 1 left, 2 right, 3 up, 4 down, 5 do, 6 sleep, 7 place stone, 8 place table, 9 place furnace, 10 place plant, 11–13 make wood / stone / iron pickaxe, 14–16 make wood / stone / iron sword.
- $\mathcal{X} = \{0,\dots,6\} \times \{0,\dots,8\}$: cells of the local view, indexed $x = (i, j)$ (row, column). $|\mathcal{X}| = 63$. The organism occupies $x_0 = (3, 4)$.
- $\mathbb{1}[\cdot]$: indicator. $\sigma(\cdot)$: logistic function (no other meaning). $\mathrm{clip}(y, a, b) = \min(b, \max(a, y))$. $[y]_+ = \max(0, y)$.
- $\|\cdot\|_1, \|\cdot\|_2, \|\cdot\|_\infty$: norms. $\langle\cdot,\cdot\rangle$: inner product. $\hat{y} = y/\|y\|_2$ on vectors that are embeddings; a hat on a scalar or on a body quantity means "predicted".
- $\mathbf{1}_k$: unit vector for component $k$. $\mathrm{sg}(\cdot)$: stop-gradient.
- Parameters of learned functions: $\phi$ (perception), $\xi$ (priority map), $\psi$ (world-model block and heads), $\chi$ (prefrontal update). Collectively $\Phi$.

### 0.1 Changes from v4

| # | Section | v4 | v5 | Reason (V4_REVIEW.md item) |
|---|---|---|---|---|
| 1 | 9.1, 9.3, 10.2 | Next-state prediction read from tokens that hold $a_{t-1}$ only | A prediction pass with the action token set to $a_t$ (or the imagined action) | The model could not tell the true next state from other-action negatives (1) |
| 2 | 4.1, 4.2 | Forward difference; prior without $1/(1-\gamma_{\text{loc}})$ | Backward difference (value lost when a unit is spent); prior in value units | Prior $\lambda$ was 0.123 against $\lambda_{\text{ref}} = 17.3$ (2) |
| 3 | 3.2 | Darkness term independent of shelter | Darkness term scaled by exposure $1 - \mathrm{Enc}_t/4$ | Darkness stays a threat; shelter can now remove it (3) |
| 4 | 9.7, 10.1 | All other-action next states used as negatives at every cell | Per-cell negatives only where content differs; accuracy over those cells | 4.6 distinct next views of 17; 47% of cells identical under all actions (4) |
| 5 | 5.4 | Heuristic event detectors, claimed validated | Exact detectors: step with achievements zeroed | The heuristics were never built; the exact method passed 0 mismatches over 37,077 steps (5) |
| 6 | 8.3–8.7 | Memory stores block type and a hostile flag | Memory stores block type and creature type (zombie, cow, skeleton) | "Nearest food" needs cows (6) |
| 7 | 3.7 (new), 2 | No damage input | Damage context: creature damage, needs damage, source, direction | Manas, 27 Sep |
| 8 | 3.8 (new), 2 | No death input | Death context: the previous life's cause of death and lifespan, given at birth | Manas, 27 Sep |
| 9 | 5.1 | Curiosity over a 1,000-step life window | Curiosity from two moving averages per environment slot, not reset at birth | Lives of 1,000+ steps: at most 0.09% (7) |
| 10 | 2, 12 | Nurturer action distributions as an input | Removed as an input; nurturers act through loss, protection and observation only | Input distribution shifted when nurturing ended (8) |
| 11 | 1.3, 3.3, 16.3 | Hit = health lost with a hostile adjacent; $m_{\text{pred}}$ possibly on spawn rates too | Exact damage attribution (zombie, arrow, needs, lava); $m_{\text{pred}}$ scales creature damage only | Arrows were missed; pressure could apply twice (9) |
| 12 | 5.3 | GAE $\lambda = 0.95$ | $\lambda_{\text{GAE}} = 0.8$ | Stage 1 sweep and Line A (10) |
| 13 | 4.2 | $\varepsilon_V$ from the Stage 1 curve | $\varepsilon_V$ from the organism-track pilot, same loss and normalization | Wrong target and scale (11) |
| 14 | 18 | H2 on point maxima; H9 uses an undefined mode | H2 by seed bootstrap; "anticipatory shelter" defined in 11 | (12) |
| 15 | all | Several symbols with two or more meanings | One symbol per meaning (0.2) | (13) |

### 0.2 Symbol changes (one symbol, one meaning)

| v4 symbol | Meanings in v4 | v5 |
|---|---|---|
| $\pi$ | price vector; policy | policy only. Price vector $\Lambda_t$, scalar price $\lambda_t = \|\Lambda_t\|_1$ |
| $\Lambda$ | wrapper parameters; (now) price vector | wrapper parameters $\Gamma$ |
| $\kappa$ | size configuration; curiosity weight | size configuration $\mathrm{sz}$; curiosity weight $\kappa(\cdot)$ |
| $\kappa_c$ | threat constant 1; curiosity start 0.5 | $\kappa_\Theta = 1$; $\kappa_{\text{start}} = 0.5$ |
| $\omega$ | achievement weight; nurturer configuration | achievement weight $\omega$; nurturer configuration $\vartheta$ ($\vartheta_\emptyset$, $J(\vartheta)$) |
| $\zeta$ | price warmup; world seed; hostile flag | price warmup $\zeta_t$; world seed $k^{\text{seed}}$; creature field $\mathrm{Cr}$ |
| $\sigma$ | logistic; survivor; imminence stage | logistic $\sigma(\cdot)$; survivor $\mathrm{sv}$; imminence stage $\mathrm{st}_t$ |
| $\alpha$ | attention logits; achiever | attention logits $\alpha_t(x)$; achiever $\mathrm{ac}$ |
| $\xi$ | priority-map parameters; protection indicator; world parameters | priority-map parameters $\xi$; protection indicator $\mathrm{pr}_t$; world parameters $\varpi$ |
| $\iota$ | inventory; infancy factor; token index | inventory $\mathrm{inv}_t$; infancy factor $\iota(t_\ell)$; token index $i_h$ |
| $\phi$, $\varphi$ | perception parameters; follow logits; memory features | perception parameters $\phi$; follow logits $\mathrm{fl}_t$; memory features $\mathrm{mf}_t$ |
| $\mu$ | loss weight; place-cell centers | loss weight $\mu_t$; centers $\bar\theta_{mn}$ |
| $g^h$ | health; prefrontal gate | health $g^h_t$; prefrontal gate $\mathrm{gt}_t$ |
| $\beta$ | block type; guidance weight; gate weight | block type $\mathrm{blk}_t(x)$; guidance weight $\beta(t)$, $\beta_0$; gate weight $\beta_m$ |
| $u$ | arousal; body unit | arousal $u_t$; body unit $\upsilon = 1/9$ |
| $\theta$ | torus phase; protection threshold | phase $\theta_t$; threshold $\mathrm{thr}_p$ |
| $c_0..c_4$ | arousal weights (also $c$ = costs, loss weights) | arousal weights $c^u_0..c^u_4$ |
| $\ell$ | light; losses; threat length scale | light $\mathrm{lt}_t$; losses $\ell$; length scale $r_\Theta$ |
| $d$ | model width; distance to threat | width $d$; distance $\mathrm{dist}_t$ |
| $A$ | accumulators; weaning curve; reward ramp | accumulators $A_{k,t}$; weaning $\Upsilon(t)$; reward ramp $\Upsilon_r(t)$ |
| $R$ | memory priority; refractory period; run | priority $R_i$; refractory $T_{\text{ref}}$; run $\mathcal{R}_g$ |
| $K$ | loops; memory keys | loops $K$; keys $\mathrm{Key}_i$ |
| $B$ | block function; memory block field; batch negatives | block $B_\psi$; field $\mathrm{Blk}_i$; batch negatives $n^{\text{batch}}$ |
| $s$ | state; loop summary; safety; score | state $s_t$; loop summary $\tilde h^{(l)}_t$; safety $b^s_t$; score $\mathrm{Sc}_j$ |
| $J$ | search objective; eval score; seed count; depth bandit | objective $J(\vartheta)$; eval score $\mathrm{Ev}_c(t_c)$; seeds $n_g$; bandit $\hat U(L \mid \mathrm{bin})$ |
| $E$ | cell tokens; event detector; env count | tokens $E_t$; events $\mathrm{ev}_j(t)$; slots $n_{\text{env}}$ |
| $F$ | habituation; subsidy; lifespan distribution | habituation $F(n)$; subsidy $\mathrm{sub}_{k,t}$; lifespan distribution $\widehat{\mathrm{LD}}_{a,b}$ |
| $m$ | pressures; write gate | pressures $m_{\text{need}}, m_{\text{pred}}$; write gain $\mathrm{wg}_t(x)$ |
| $\tau$ | temperatures; death step | temperatures $\tau_t, \tau_c, \tau_f, \tau_s$; death step $t_{\text{death}}$ |
| $G$ | place grid size; returns; life count | grid $n_q$; returns $\hat G$; lives $n_{\text{lives}}$ |
| $P$ | torus period; transition kernel; offset embedding | period $P$; kernel $\mathcal{P}$; offsets $E^{\text{off}}$ |
| $W$ | curiosity window; nurturing window; weight matrices | curiosity window removed; nurturing window $T_{\text{nur}}$; matrices $W_\cdot$ |
| $H$ | hostile cells; observation horizon | hostile cells $H_t$; observation horizon $T_{\text{obs}}$ |
| $L$ | lifespan; loops used; chain length | lifespan $\mathrm{Life}$; loops used $L_t$; chain length $L^{\text{pl}}$ |

---

## 1. The environment

### 1.1 Base process

Crafter (Craftax-Classic 1.6.1) is a partially observed Markov decision process $(\mathcal{S}, \mathcal{A}, \mathcal{P}, O, r^{\text{game}})$ with hidden state $s_t$ and observation map $O$. The symbolic observation is

$$o_t = O(s_t) \in \{0,1\}^{\mathcal{X} \times C}, \qquad C = C_b + C_c = 17 + 4$$

The first 17 channels one-hot encode the block type; the last 4 mark zombie, cow, skeleton, arrow (verified). Write $\mathrm{blk}_t(x)$ for the block type at $x$, $H_t \subseteq \mathcal{X}$ for cells holding a zombie or skeleton, and $\mathrm{Ar}_t \subseteq \mathcal{X}$ for cells holding an arrow.

The game additionally exposes (all verified in the symbolic observation, last floats): body statistics $g_t = (g^h_t, g^f_t, g^d_t, g^e_t) \in \{0,\dots,9\}^4$; light level $\mathrm{lt}_t \in [0,1]$ with darkness $\mathrm{dark}_t = 1 - \mathrm{lt}_t$; inventory $\mathrm{inv}_t$; sleeping flag $\mathrm{sl}_t$.

A life ends at the first $t$ with $g^h_t = 0$ (death) or when $t_\ell = 10{,}000$ (truncation).

### 1.2 Native dynamics used by the design

$\nu = (\nu^f, \nu^d, \nu^e)$: native per-step drain rates, measured in Stage 0 (awake: $1/26$, $1/21$, $1/31$; asleep: $1/51$, $1/41$, energy restored). While any need is unmet, health falls by one unit every 16 steps awake and every 32 asleep; the energy need counts as met while asleep. A zombie hit costs 2 health (7 while asleep); an arrow costs 2; lava sets health to 0.

### 1.3 The organism-track wrapper

The wrapper $\mathcal{W}_\Gamma$, with parameters $\Gamma = (m_{\text{need}}, m_{\text{pred}}, \text{schedules}, \text{costs})$, maintains accumulators $A_{k,t}$ for $k \in \{h, f, d, e\}$, zero at birth.

**Need pressure.**

$$A_{k,t+1} = A_{k,t} + (m_{\text{need}} - 1)\,\nu^k_t + \sum_{\text{act}} c^{\text{act}}_k - \mathrm{sub}_{k,t}, \qquad k \in \{f, d, e\}$$

with $\nu^k_t$ the native rate for the current sleep state (energy restoration while asleep is not scaled). Unit transfer: when $A_{k,t} \ge 1$, one unit leaves $g^k$ (floored at 0) and $A_{k,t} \leftarrow A_{k,t} - 1$; when $A_{k,t} \le -1$, one unit is added (capped at 9) and $A_{k,t} \leftarrow A_{k,t} + 1$.

**Damage attribution** (exact, from the game step, before any wrapper edit). Let $\mathrm{nd}_t \in \{0,1\}$ be 1 if the game's recovery counter crossed its lower threshold at step $t$ (the needs mechanism cost one health). Then

$$\Delta g^{h,\text{nd}}_t = \mathrm{nd}_t, \qquad \Delta g^{h,\text{cr}}_t = \big[g^h_{t-1} - g^h_t - \mathrm{nd}_t\big]_+ \ \text{(if the organism's cell is not lava)}$$

The creature source is zombie if a zombie was in an orthogonal or diagonal neighbor cell at $t-1$, else arrow.

**Predation pressure.** $A_{h,t+1} = A_{h,t} + (m^{\text{eff}}_{\text{pred},t} - 1)\,\Delta g^{h,\text{cr}}_t$, with the same unit transfer applied to $g^h$. $m_{\text{pred}}$ scales creature damage only. Spawn rates (Craftax `spawn_zombie_base_chance` 0.02, `spawn_zombie_night_chance` 0.1, `spawn_skeleton_chance` 0.05) stay native, so predation pressure is applied once.

**View stripping.** On the organism track, inventory and body readouts are removed from $o_t$.

---

## 2. The information constraint

The organism's input at step $t$ is

$$\mathcal{I}_t = \big(o_t,\ b_t,\ a_{t-1},\ r_{t-1},\ \mathrm{dmg}_t,\ \mathrm{dc}\big)$$

with body $b_t$ (3.1), previous action and reward, damage context $\mathrm{dmg}_t$ (3.7) and death context $\mathrm{dc}$ (3.8). Nurturers are not an input (Section 12).

$\mathcal{F}_t = \sigma\text{-algebra}(\mathcal{I}_0, \dots, \mathcal{I}_t)$. Every quantity the organism computes is $\mathcal{F}_t$-measurable. Hidden state, true position, the full map, creatures outside the view, and the diagnostic labels of Section 16 are used only by diagnostics. Damage context and death context are inputs by design: damage is felt (interoception), and the death context is information passed from one life to the next.

---

## 3. The body

### 3.1 Internal variables

$$b_t = (b^h_t, b^f_t, b^d_t, b^e_t, b^s_t) \in [0,1]^5, \qquad b^k_t = g^k_t/9 \ \ (k \in \{h,f,d,e\}), \qquad b^* = \mathbf{1}$$

### 3.2 Threat field

Enclosure $\mathrm{Enc}_t \in \{0,\dots,4\}$: the number of the four orthogonal neighbors of $x_0$ holding a non-walkable block (computed from $o_t$). Exposure $\mathrm{xp}_t = 1 - \mathrm{Enc}_t/4$.

$$\Theta_t(x) = \sum_{y \in H_t} \kappa_\Theta\,\exp\!\big(-\|x - y\|_2 / r_\Theta\big) + \kappa_{\text{dark}}\,\mathrm{dark}_t\,\mathrm{xp}_t$$

with $\kappa_\Theta = 1$, $r_\Theta = 2$, $\kappa_{\text{dark}} = 0.3$. Darkness is a threat in the open and none in a full enclosure. Only visible creatures enter.

### 3.3 Safety

$\mathrm{hit}_t = \mathbb{1}[\Delta g^{h,\text{cr}}_t > 0]$ (exact attribution, 1.3; covers zombies and arrows).

$$b^s_{t+1} = \mathrm{clip}\Big(b^s_t + k_{\text{rec}}(1 - b^s_t) - k_{\text{thr}}\,\Theta_t(x_0) - k_{\text{hit}}\,\mathrm{hit}_t,\ 0,\ 1\Big), \qquad b^s_0 = 1$$

$k_{\text{rec}} = 0.05$, $k_{\text{thr}} = 0.2$, $k_{\text{hit}} = 0.3$. With no creature in view, the equilibrium at full darkness is $1 - k_{\text{thr}}\kappa_{\text{dark}}\mathrm{xp}/k_{\text{rec}}$: 0 in the open (clipped from −0.2), 1 in a full enclosure.

### 3.4 Drive

$$D(b) = \sum_{k} w_k\,[1 - b^k]_+^{\,p_D}, \qquad p_D = 2,\ w_k = 1, \qquad D_{\max} = 5$$

### 3.5 Death

$t_{\text{death}}$: the step of death. Terminal values are fixed (5.2).

### 3.6 Metabolic charges

Each activity has a cost vector $c^{\text{act}} \in \mathbb{R}^5_{\ge 0}$ over $(h, f, d, e, s)$; only $f, d, e$ are charged, through the accumulators. $\bar\nu = \nu/\|\nu\|_1$ (awake rates).

| Activity | Cost vector | When charged |
|---|---|---|
| move ($a \in \{1,2,3,4\}$) | $c_{\text{move}}\,\mathbf{1}_e$ | each move action |
| attack ($a = 5$ facing a creature) | $c_{\text{att}}\,\mathbf{1}_e$ | each attack |
| place ($a \in \{7,\dots,10\}$) | $c_{\text{place}}\,\mathbf{1}_e$ | each placement |
| world-model loop | $c_{\text{loop}}\,\bar\nu$ | each encode loop beyond the first |
| imagined step | $c_{\text{think}}\,\bar\nu$ | each step of each imagined chain |
| memory overwrite | $c_{\text{write}}\,\bar\nu$ | each overwrite |
| new memory slot | $c_{\text{slot}}\,\bar\nu$ | each allocation |
| learning | $c_{\text{learn}}\,\bar\nu$ | every step, constant |

### 3.7 Damage context (new)

$$\mathrm{dmg}_t = \Big(\Delta g^{h,\text{cr}}_t/9,\ \ \Delta g^{h,\text{nd}}_t,\ \ \mathrm{src}_t,\ \ \mathrm{dir}_t\Big)$$

$\mathrm{src}_t \in \{\text{none}, \text{zombie}, \text{arrow}, \text{needs}\}$ one-hot. $\mathrm{dir}_t \in \{\text{none}, \text{up}, \text{down}, \text{left}, \text{right}\}$ one-hot: for a zombie, the side of $x_0$ it attacked from; for an arrow, the side it came from (opposite its travel direction). All components are what the organism feels or sees at the moment of damage.

### 3.8 Death context (new)

Each environment slot keeps the previous life's cause of death $\mathrm{cz}_{\text{prev}}$ and lifespan $\mathrm{Life}_{\text{prev}}$ (Section 16.3). At birth the new life receives

$$\mathrm{dc} = \big(\mathrm{onehot}(\mathrm{cz}_{\text{prev}}),\ \min(\mathrm{Life}_{\text{prev}}/1000,\ 3)\big), \qquad \mathrm{cz} \in \{\text{first life}, \text{zombie}, \text{arrow}, \text{food}, \text{drink}, \text{energy}, \text{needs, several}, \text{lava}, \text{truncation}\}$$

constant for the whole life. This is the only information that crosses a death besides the slow weights. Ablation: $\mathrm{dc} \equiv$ "first life".

---

## 4. The price

### 4.1 Learned shadow price

$V^{\text{loc}}_\psi(z_t, b)$: the local value head on internal state $z_t$ with body input $b$. With unit $\upsilon = 1/9$, per component $k = 1,\dots,5$:

$$\Lambda^{\text{lrn}}_{t,k} = \begin{cases} \big[V^{\text{loc}}_\psi(z_t, b_t) - V^{\text{loc}}_\psi(z_t, b_t - \upsilon\,\mathbf{1}_k)\big]_+ & b^k_t \ge \upsilon \\ \big[V^{\text{loc}}_\psi(z_t, b_t + \upsilon\,\mathbf{1}_k) - V^{\text{loc}}_\psi(z_t, b_t)\big]_+ & b^k_t < \upsilon \end{cases}$$

with $\mathrm{sg}$ on all parameters: the value lost when one unit is spent. If the value heads learn normalized returns, $\Lambda^{\text{lrn}}$ is multiplied back by the return scale.

### 4.2 Prior and warmup

The myopic prior, in the same (value) units:

$$\Lambda^0_{t,k} = \frac{D(b_t - \upsilon\,\mathbf{1}_k) - D(b_t)}{1 - \gamma_{\text{loc}}} \quad (b^k_t \ge \upsilon), \qquad \frac{D(b_t) - D(b_t + \upsilon\,\mathbf{1}_k)}{1 - \gamma_{\text{loc}}} \quad (b^k_t < \upsilon)$$

$\bar L^V_t$: the moving average (rate 0.01) of the normalized local value loss. $\varepsilon_V = 1.25 \times$ the minimum of $\bar L^V$ over the final 10% of the organism-track pilot (Line A, $m_{\text{need}} = 1$, same normalization). $t^* = \min\{t : \bar L^V_t < \varepsilon_V\}$, ramp length $T_\zeta$:

$$\zeta_t = \mathrm{clip}\big((t - t^*)/T_\zeta,\ 0,\ 1\big)\ \ (\zeta_t = 0 \text{ if } t < t^*), \qquad \Lambda_t = (1 - \zeta_t)\,\Lambda^0_t + \zeta_t\,\Lambda^{\text{lrn}}_t$$

### 4.3 Scalar price and activity price

$$\lambda_t = \|\Lambda_t\|_1, \qquad \mathrm{price}_t(\text{act}) = \langle \Lambda_t, c^{\text{act}}\rangle$$

$\lambda_{\text{ref}}$ is the median of $\lambda^0 = \|\Lambda^0\|_1$ over the body states of the Stage 1 policy, recomputed with the five-component body in Stage 0 (four-component value: 17.3).

### 4.4 Decision rule

Every discretionary activity (an extra loop, an imagined step, a memory write, a slot allocation) is performed iff its estimated benefit exceeds $\mathrm{price}_t(\text{act})$.

---

## 5. Reward and value

### 5.1 Reward

$r^{\text{loc}}_t = -D(b_t)$.

Achievements, with $F_0 = 1$, $\varepsilon_F = 0.2$, $\rho_F = 0.7$ and $n_j(t)$ the prior count of event $j$ in this life:

$$F(n) = \begin{cases} F_0 & n = 0 \\ F_0\,\varepsilon_F\,(1 - \rho_F)\,\rho_F^{\,n-1} & n \ge 1 \end{cases}, \qquad r^{\text{ach}}_t = \sum_j \mathrm{ev}_j(t)\,F(n_j(t))$$

Curiosity (learning progress). Per environment slot, not reset at birth, with $\ell^{\text{NCE}}_t$ from 9.7:

$$\bar\ell^{\text{fast}}_{t+1} = \bar\ell^{\text{fast}}_t + \tfrac{1}{250}(\ell^{\text{NCE}}_t - \bar\ell^{\text{fast}}_t), \qquad \bar\ell^{\text{slow}}_{t+1} = \bar\ell^{\text{slow}}_t + \tfrac{1}{1000}(\ell^{\text{NCE}}_t - \bar\ell^{\text{slow}}_t), \qquad I_t = \big[\bar\ell^{\text{slow}}_t - \bar\ell^{\text{fast}}_t\big]_+$$

Weights: $\omega(\lambda) = \omega_0/(1 + \lambda/\lambda_{\text{ref}})$, $\kappa(\lambda) = \kappa_0/(1 + \lambda/\lambda_{\text{ref}})$. In every test that compares pressures (H1, H2, H7), $\omega \equiv \omega_0$ and $\kappa \equiv \kappa_0$.

$r^{\text{ext}}_t = \omega(\lambda_t)\,r^{\text{ach}}_t + \kappa(\lambda_t)\,I_t$. The development multiplier $w_r(t)$ (13) scales $r^{\text{loc}}$ and the achievement term.

### 5.2 Value heads and terminal values

$$V^{\text{loc}} \approx \mathbb{E}\Big[\sum_{k \ge 0} \gamma_{\text{loc}}^k r^{\text{loc}}_{t+k}\Big], \qquad V^{\text{ext}} \approx \mathbb{E}\Big[\sum_{k \ge 0} \gamma_{\text{ext}}^k r^{\text{ext}}_{t+k}\Big], \qquad \gamma_{\text{loc}} = 0.99,\ \gamma_{\text{ext}} = 0.997$$

At death: $V^{\text{loc}}(\text{dead}) = -D_{\max}/(1 - \gamma_{\text{loc}}) = -500$, $V^{\text{ext}}(\text{dead}) = 0$. At truncation (time limit or yoked cut), targets bootstrap from the value of the final state before reset; truncation is never death. Each reward stream is scaled by the running standard deviation of its discounted return (return normalization).

### 5.3 Advantages

$\lambda_{\text{GAE}} = 0.8$. $\hat A^{\text{loc}}_t$ and $\hat A^{\text{ext}}_t$ are computed with their own discounts; the policy advantage $\hat A_t = \hat A^{\text{loc}}_t + \hat A^{\text{ext}}_t$ is normalized per minibatch.

### 5.4 Achievement event detectors (exact)

$\mathrm{ev}_j(t)$ is achievement flag $j$ of the game step taken from $s_{t-1}$ with its achievement flags set to zero, action $a_{t-1}$, and the same random key as the real step. Craftax only ever sets these flags with a logical OR and never reads them for dynamics, so the result is exactly the set of events at step $t$, repeats included. Validated in Stage 0: 0 mismatches against the game over 37,077 steps; 458 repeat events; collect-wood events equal wood increments (159 = 159).

---

## 6. Emotion and meta-parameters

### 6.1 Surprise

$\bar\ell^{\text{NCE}}_t$: moving average (rate 0.01) of $\ell^{\text{NCE}}$. $S_t = \ell^{\text{NCE}}_t / (\bar\ell^{\text{NCE}}_t + 10^{-6})$.

### 6.2 Valence and arousal

$$v_t = D(b_{t-1}) - D(b_t), \qquad u_t = \sigma\big(c^u_1\,\lambda_t/\lambda_{\text{ref}} + c^u_2\,S_t + c^u_3\,\mathrm{spk}_t + c^u_4\,(1 - b^s_t) - c^u_0\big)$$

$(c^u_0, \dots, c^u_4) = (2, 1, 1, 2, 1.5)$.

### 6.3 Meta-parameters

| Symbol | Definition | Acts on |
|---|---|---|
| $g^{w}_t$ | $1 + b_w\,u_t$ | memory write gain (8.4) |
| $\mu_t$ | $1 + b_l\,u_t$ | per-sample loss weight (9.8) |
| $\tau_t$ | $\tau_0/(1 + \lambda_t/\lambda_{\text{ref}})$ | policy sampling temperature |
| $\gamma^{\text{pl}}_t$ | $\gamma_{\text{loc}} - g_\gamma\,[-v_t]_+$ | planning discount only (10) |
| $\varsigma_t$ | $1 + b_a\,u_t$ | attention sharpness (7.2) |

$b_w = 1$, $b_l = 0.5$ (swept), $b_a = 0.5$, $\tau_0 = 1$, $g_\gamma = 0.05$. Discount modulation applies to chain valuation only.

### 6.4 Failure integrator

$f_t = \mathrm{hit}_t + \mathbb{1}[v_t < -v_{\text{thr}}]$. Leak $\tau_f = 200$, threshold $u_{\text{thr}} = 3$ (four events in a row cross it; three reach 2.985), refractory $T_{\text{ref}} = 100$:

$$\tilde u_{t+1} = \tilde u_t\,e^{-1/\tau_f} + f_t, \qquad \mathrm{spk}_{t+1} = \mathbb{1}[\tilde u_{t+1} \ge u_{\text{thr}}]\,\mathbb{1}[t + 1 - t^{\text{last spk}} > T_{\text{ref}}]$$

On a spike $\tilde u \leftarrow 0$. A spike forces replanning and enters arousal. $\tilde u$ is not an input to any learned function.

---

## 7. Perception and attention

### 7.1 Perception

$$E_t = f_\phi(o_t) = \mathrm{Conv}_{1\times1}\big(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(o_t))))\big) + E^{\text{off}} \in \mathbb{R}^{63 \times d}$$

widths $d/2, d, d$, same padding, learned offsets $E^{\text{off}}$. Frozen for $t \ge T_{\text{frz}} = 2 \times 10^5$; earlier steps count toward $N$.

### 7.2 Priority map

$\Delta^o_t(x) = \|o_t(x) - o_{t-1}(x)\|_1$.

$$\alpha_t(x) = g_\xi\big(E_t(x),\ h_t,\ b_t,\ \Lambda_t,\ \Theta_t(x),\ \Delta^o_t(x)\big), \qquad a_t(x) = \frac{\exp(\varsigma_t\,\alpha_t(x))}{\sum_{x'} \exp(\varsigma_t\,\alpha_t(x'))}, \qquad \tilde E_t(x) = \Big(\tfrac{1}{2} + \tfrac{63}{2}\,a_t(x)\Big)E_t(x)$$

---

## 8. Space and memory

### 8.1 Path integration

$\Delta = \{(0,0), (-1,0), (1,0), (0,-1), (0,1)\}$, $\delta = (\delta_x, \delta_y)$ (column, row). $\Omega_\delta = \{(i,j) \in \mathcal{X} : (i + \delta_y, j + \delta_x) \in \mathcal{X}\}$,

$$\mathrm{mis}_t(\delta) = \frac{1}{|\Omega_\delta|}\sum_{(i,j) \in \Omega_\delta}\big\|o_t(i,j) - o_{t-1}(i + \delta_y, j + \delta_x)\big\|_1, \qquad \Delta^* = \arg\min_\delta \mathrm{mis}_t(\delta)$$

$\hat\delta_t = \delta^{\text{int}}(a_{t-1})$ if it is in $\Delta^*$ (no displacement while asleep); else $(0,0)$ if in $\Delta^*$; else the lexicographic minimum of $\Delta^*$. $p_0 = (0,0)$, $p_t = p_{t-1} + \hat\delta_t \in \{-63,\dots,63\}^2$. Verified: 1 error in 8,591 steps, 0 ambiguous (random policy).

### 8.2 Torus and place code

$P = 128$, $\theta_t = (2\pi p_t/P) \bmod 2\pi$. Because $2 \cdot 63 < 128$, the shortest torus displacement between reachable positions equals $p' - p$. Centers $\bar\theta_{mn} = (2\pi m/n_q, 2\pi n/n_q)$, $n_q = 16$ (8-cell spacing),

$$\tilde q_{mn}(\theta) = \exp\!\big(\kappa_q[\cos(\theta_1 - \bar\theta_{mn,1}) + \cos(\theta_2 - \bar\theta_{mn,2}) - 2]\big), \qquad q(\theta) = \tilde q/\|\tilde q\|_2 \in \mathbb{R}^{256}, \qquad \kappa_q = 26 \ (\text{width about 4 cells})$$

$q(\theta_t)$ is a world-model input only. World coordinates of a view cell: $w_t(i,j) = p_t + (j - 4, i - 3)$.

### 8.3 Memory state (blocks and creatures)

$$\mathcal{M}_t = (\mathrm{Key}, \mathrm{Blk}, \mathrm{Cr}, T, R, U), \quad \mathrm{Key} \in \mathbb{Z}^{M \times 2},\ \mathrm{Blk} \in \{-1,\dots,16\}^M,\ \mathrm{Cr} \in \{0, \text{zombie}, \text{cow}, \text{skeleton}\}^M,\ T \in \mathbb{N}^M,\ R \in \mathbb{R}^M_{\ge 0},\ U \in \{0,1\}^M$$

Slot $i$ holds a world cell $\mathrm{Key}_i$, the block type last seen there, the creature last seen there, the life step it was last seen, its priority, and whether it is in use. At birth $U = 0$, $\mathrm{Blk} = -1$, $\mathrm{Cr} = 0$, $R = 0$. Creatures move, so a creature entry means "last seen here at time $T_i$".

(Term: this part stores other animals; "social memory" in neuroscience refers to memory of conspecifics, which here would be the nurturers. The v5 name is creature memory.)

### 8.4 Gate

$\delta^{\text{loc}}_{t-1} = r^{\text{loc}}_{t-1} + \gamma_{\text{loc}}V^{\text{loc}}(z_t, b_t) - V^{\text{loc}}(z_{t-1}, b_{t-1})$. Per cell:

$$\mathrm{wg}_t(x) = g^w_t\,a_t(x)\,S_t\,\big(\alpha_m + \beta_m\,|\delta^{\text{loc}}_{t-1}|\big), \qquad \alpha_m = 0.2,\ \beta_m = 1$$

$c_{\text{write}}$ and $c_{\text{slot}}$ are calibrated in Stage 0 so that, at full body, the mean write rate is a set target (default 2 writes per step).

### 8.5 Write operator

Candidates: the $k_w$ cells with largest $a_t(x)$, in decreasing order. For candidate $x$: $w = w_t(x)$, $\mathrm{bk} = \mathrm{blk}_t(x)$, $\mathrm{cr} = $ the creature at $x$ (0 if none), $g = \mathrm{wg}_t(x)$.

1. If a used slot has $\mathrm{Key}_i = w$: if $g > \mathrm{price}_t(\text{write})$, set $\mathrm{Blk}_i \leftarrow \mathrm{bk}$, $\mathrm{Cr}_i \leftarrow \mathrm{cr}$, $T_i \leftarrow t_\ell$, $R_i \leftarrow R_i + g$.
2. Otherwise, if $g > \mathrm{price}_t(\text{slot})$: take an unused slot, else the lowest-priority slot, and set it to $(w, \mathrm{bk}, \mathrm{cr}, t_\ell, g, 1)$.

After all candidates, $R \leftarrow 0.995\,R$.

### 8.6 Read operators

By place: $\mathrm{Rd}_{\text{pl}}(w) = (1, \mathrm{Blk}_i, \mathrm{Cr}_i, t_\ell - T_i)$ if a used slot has $\mathrm{Key}_i = w$, else $(0, -1, 0, 0)$.

Nearest by content: for a target set $J$ of used slots, $i^* = \arg\min_{i \in J}\|\mathrm{Key}_i - p_t\|_2$ (ties: most recent $T_i$), $\mathrm{Rd}_{\text{nr}}(J) = (1, \mathrm{Key}_{i^*} - p_t, \|\mathrm{Key}_{i^*} - p_t\|_2, t_\ell - T_{i^*})$, or $(0, \mathbf{0}, 0, 0)$ if $J = \emptyset$. No read averages over slots.

### 8.7 Memory features

Five queries: water ($\mathrm{Blk} = $ water), food ($\mathrm{Cr} = $ cow or $\mathrm{Blk} = $ ripe plant), table ($\mathrm{Blk} = $ table), shelter material ($\mathrm{Blk} = $ stone), threat ($\mathrm{Cr} \in \{$zombie, skeleton$\}$). For each read $(\mathrm{fd}, \Delta p, \mathrm{dist}, \mathrm{age})$:

$$\mathrm{mf}_{t,n} = \big(\mathrm{fd},\ \Delta p_1/64,\ \Delta p_2/64,\ \mathrm{dist}/64,\ \min(\mathrm{age}/300, 3)\big) \in \mathbb{R}^5$$

---

## 9. World model and prefrontal state

### 9.1 Tokens

Encode tokens at step $t$:

$$X^{(0)}_t = \Big[\ \tilde E_t\ ;\ W_q\,q(\theta_t)\ ;\ W_b\,[b_t; \Lambda_t; r_{t-1}; \mathrm{dmg}_t; \mathrm{dc}]\ ;\ W_\Theta\,[\max_x\Theta_t, \mathrm{mean}_x\Theta_t, \Theta_t(x_0)]\ ;\ \mathrm{Emb}_a(a_{t-1})\ ;\ W_h h_t\ ;\ W_m\,\mathrm{mf}_t + \mathrm{Emb}_{\mathcal{Q}}\ \Big] \in \mathbb{R}^{73 \times d}$$

Token order: 63 cells, place, body, threat, action, prefrontal ($i_h = 67$), 5 memory tokens. The action token is at index 66.

### 9.2 Looped block

$$B_\psi(X) = X' + \mathrm{MLP}(\mathrm{LN}(X')), \qquad X' = X + \mathrm{MHA}(\mathrm{LN}(X))$$

$n_{\text{head}}$ heads, MLP width $4d$, the same parameters at every loop and in both passes.

### 9.3 Two passes

**Encode pass** (acting): $X^{(l)}_t = B_\psi(X^{(l-1)}_t)$, $l = 1,\dots,K$. Summary $\tilde h^{(l)}_t = X^{(l)}_{t,i_h}$.

$$\pi^{(l)}_t = \mathrm{softmax}(W_\pi\tilde h^{(l)}_t), \quad V^{\text{loc},(l)}_t = w_{\text{loc}}^\top \tilde h^{(l)}_t, \quad V^{\text{ext},(l)}_t = w_{\text{ext}}^\top \tilde h^{(l)}_t, \quad \hat\eta^{(l)}_t = w_\eta^\top \tilde h^{(l)}_t, \quad \mathrm{fl}_t = W_{\text{fol}}\tilde h^{(L_t)}_t$$

**Prediction pass** (conditioned on the action taken, $a_t$, or an imagined action $\hat a$): start from $X^{(L_t)}_t$ with the action token replaced by $\mathrm{Emb}_a(a_t)$ and run $Y^{(l)}_t = B_\psi(Y^{(l-1)}_t)$, $l = 1,\dots,K$:

$$\hat E^{(l)}_{t+1} = W_E\,Y^{(l)}_{t,1:63}, \qquad \hat\Delta b^{(l)}_t = W_{\Delta b}\,Y^{(l)}_{t,i_h}, \qquad \hat y^{(l)}_t = \sigma(W_{\text{ach}}\,Y^{(l)}_{t,i_h})$$

### 9.4 Halting

Training computes all $K$ encode loops. Acting uses $L_t = \min\{l \ge 1 : \hat\eta^{(l)}_t \le \mathrm{price}_t(\text{loop})\} \wedge K$, with $\hat\eta^{(l)}$ trained toward $\mathrm{sg}\big(V^{\text{loc},(l+1)} + V^{\text{ext},(l+1)} - V^{\text{loc},(l)} - V^{\text{ext},(l)}\big)$.

### 9.5 Prefrontal state

$$\mathrm{gt}_t = \sigma(w_g^\top \tilde h^{(L_t)}_t + b_g), \qquad h_{t+1} = \mathrm{gt}_t\,\mathrm{GRU}_\chi(h_t, \tilde h^{(L_t)}_t) + (1 - \mathrm{gt}_t)\,h_t, \qquad h = 0 \text{ at birth}$$

### 9.6 Internal state

$z_t = (X^{(0)}_t$ without the body token$, h_t, \mathcal{M}_t, p_t)$.

### 9.7 Losses

**Contrastive prediction with per-cell negatives.** Targets $E_{t+1} = \mathrm{sg}(f_\phi(o_{t+1}))$. For each $a' \ne a_t$, $o^{a'}_{t+1}$ comes from stepping a copy of $s_t$ with $a'$ and the same random key. Per cell,

$$\mathcal{N}^-_t(x) = \big\{\mathrm{sg}(f_\phi(o^{a'}_{t+1}))(x) : a' \ne a_t,\ o^{a'}_{t+1}(x) \ne o_{t+1}(x)\big\} \ \text{(deduplicated)} \ \cup\ n^{\text{batch}}(x)$$

where $n^{\text{batch}}(x)$ are tokens of the same cell from other steps in the batch whose content differs. With $\tau_c = 0.1$,

$$\ell^{(l)}_t(x) = -\log\frac{\exp(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat E_{t+1}(x)\rangle/\tau_c)}{\exp(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat E_{t+1}(x)\rangle/\tau_c) + \sum_{n \in \mathcal{N}^-_t(x)}\exp(\langle \hat{\hat E}{}^{(l)}_{t+1}(x), \hat n\rangle/\tau_c)}$$

$\ell^{\text{NCE}}_t = \frac{1}{63}\sum_x \ell^{(K)}_t(x)$. In Stage 0: on average 4.6 distinct next views out of 17 actions, and 47% of cells identical under all actions.

**Body** $\ell^{b,(l)}_t = \|\hat\Delta b^{(l)}_t - (b_{t+1} - b_t)\|_2^2$. **Achievements** $\ell^{y,(l)}_t = \sum_j \mathrm{BCE}(\hat y^{(l)}_{t,j}, \mathrm{ev}_j(t+1))$.

$$\mathcal{L}^{\text{WM}}_t = \frac{1}{K}\sum_{l=1}^K\Big(\tfrac{1}{63}\textstyle\sum_x\ell^{(l)}_t(x) + \lambda_b\,\ell^{b,(l)}_t + \lambda_y\,\ell^{y,(l)}_t\Big)$$

**Value** $\mathcal{L}^V_t = \frac{1}{K}\sum_l\big[(V^{\text{loc},(l)}_t - \hat G^{\text{loc}}_t)^2 + (V^{\text{ext},(l)}_t - \hat G^{\text{ext}}_t)^2\big]$.

**Policy** (student-chosen steps only; ratio under temperature $\tau_t$): $\mathcal{L}^{\text{PPO}}_t = -\min(\varrho_t\hat A_t, \mathrm{clip}(\varrho_t, 0.8, 1.2)\hat A_t) - c_H\,\mathcal{H}(\pi_\Phi)$. Planned steps: $\mathcal{L}^{\text{pl}}_t = -\log\pi_\Phi(a^{\text{plan}}_t)$.

**Priority** $\mathcal{L}^a_t = -\sum_x y^a_t(x)\log a_t(x)$, $y^a_t(x) \propto \ell^{(K)}_{t+1}(x)$. **Halting** $\mathcal{L}^\eta_t = \sum_{l<K}(\hat\eta^{(l)}_t - \mathrm{sg}(\Delta V^{(l)}_t))^2$.

**Loop closure** for same-life pairs with $p_t = p_{t'}$, different action paths, $|t - t'| > 10$, using $s^{\text{pos}} = W_{\text{pos}}X^{(L)}_{\text{place token}}$:

$$\mathcal{L}^{\text{lc}}_{t,t'} = -\log\frac{\exp(\langle\hat s^{\text{pos}}_t, \hat s^{\text{pos}}_{t'}\rangle/\tau_c)}{\sum_{t'' \in \text{batch}}\exp(\langle\hat s^{\text{pos}}_t, \hat s^{\text{pos}}_{t''}\rangle/\tau_c)}$$

### 9.8 Total loss

$$\mathcal{L} = \frac{\sum_t\mu_t\big[\mathcal{L}^{\text{PPO}}_t + c_V\mathcal{L}^V_t + c_{\text{WM}}\mathcal{L}^{\text{WM}}_t + c_a\mathcal{L}^a_t + c_\eta\mathcal{L}^\eta_t + c_{\text{pl}}\mathcal{L}^{\text{pl}}_t + \mathcal{L}^{\text{nur}}_t\big]}{\sum_t\mu_t} + c_{\text{lc}}\overline{\mathcal{L}^{\text{lc}}} + c_{\text{obs}}\mathcal{L}^{\text{obs}}$$

---

## 10. Planning

### 10.1 Rollout accuracy and warmup

$\mathrm{acc}_k$ ($k = 1,\dots,L^{\text{pl}}_{\max}$): moving average (rate 0.01) of the fraction of informative cells (cells with non-empty other-action negatives, 9.7) at which, after $k$ imagined steps along the executed actions, the true token scores highest among itself and its negatives. Planning is enabled iff $\mathrm{acc}_1 \ge 0.8$ and $t \ge T_{\text{pl}}$.

### 10.2 Imagined transition

$\hat z_0 = (\tilde E_t, b_t, p_t, h_t)$. Given imagined action $\hat a_k$: run the prediction pass (one loop) with the action token $\mathrm{Emb}_a(\hat a_k)$ to get $\hat E_{k+1}$, $\hat\Delta b$, $\hat y_k$; set $\hat b_{k+1} = \mathrm{clip}(\hat b_k + \hat\Delta b, 0, 1)$, $\hat p_{k+1} = \hat p_k + \delta^{\text{int}}(\hat a_k)$; then run the encode pass (one loop) on $\hat E_{k+1}$ to update $\hat h_{k+1}$. Memory is read at $\hat p_{k+1}$ and never written in imagination.

### 10.3 Chain value

Chain $i$ of length $L^{\text{pl}}$, actions $\hat a^i_k \sim \pi^{(1)}(\cdot \mid \hat z^i_k)$ at temperature $\tau_t$:

$$Q^i = \sum_{k=1}^{L^{\text{pl}}}(\gamma^{\text{pl}}_t)^k\,\mathrm{acc}_k\Big[-D(\hat b^i_k) + \omega(\lambda_t)\sum_j\hat y^i_{k,j}F(n_j)\Big] + (\gamma^{\text{pl}}_t)^{L^{\text{pl}}}\mathrm{acc}_{L^{\text{pl}}}\big[V^{\text{loc}} + V^{\text{ext}}\big](\hat z^i_{L^{\text{pl}}})$$

### 10.4 Depth selection

$\mathrm{bin}(\lambda)$: quantile bins of $\lambda$ estimated during childhood. $\hat U(L^{\text{pl}} \mid \mathrm{bin})$: moving average of realized $\hat A_t$ on steps that used depth $L^{\text{pl}}$ in that bin ($L^{\text{pl}} = 0$: no planning).

$$L^{\text{pl}}_t = \arg\max_{L}\big[\hat U(L \mid \mathrm{bin}(\lambda_t)) - L\,N_c\,\mathrm{price}_t(\text{think})\big], \quad \epsilon_L\text{-greedy},\ \epsilon_L = 0.1$$

### 10.5 Action, commitment, replanning

If $L^{\text{pl}}_t \ge 1$: sample $N_c$ chains, execute the first action of the best, keep the rest as the plan buffer. Continue the buffer while $S_t < s_{\text{thr}}$ and $\mathrm{spk}_t = 0$; otherwise replan. $s_{\text{thr}}$: 95th percentile of $S$ in childhood. If $L^{\text{pl}}_t = 0$: $a_t \sim \pi^{(L_t)}_t$ at $\tau_t$. Charge: $N_c L^{\text{pl}}_t$ imagined steps.

---

## 11. Predation: diagnostic definitions

Ground truth, never inputs.

- $\mathrm{dist}_t = \min_{y \in H_t}\|y - x_0\|_\infty$ ($\infty$ if $H_t = \emptyset$).
- Imminence stage $\mathrm{st}_t$: pre ($H_t = \emptyset$ and no hit), post ($\mathrm{dist}_t \ge 2$, no hit), circa ($\mathrm{dist}_t \le 1$ or hit).
- Defensive mode, first match: (1) fight: $a_t = 5$ facing a cell in $H_t$; (2) shelter: $a_t = 7$ with ($H_t \ne \emptyset$ or $\mathrm{dark}_t > 0.5$), or $\mathrm{sl}_t = 1$ with $\mathrm{Enc}_t = 4$; (3) flee: $H_t \ne \emptyset$ and the true distance to the nearest hostile increases; (4) freeze: $H_t \ne \emptyset$ and $\hat\delta_{t+1} = (0,0)$; (5) ignore.
- **Anticipatory shelter**: shelter with $H_t = \emptyset$ (no creature in view).
- Encounter: a maximal run of steps with $H_t \ne \emptyset$. Switch distance $\mathrm{dist}^{\text{sw}}$: $\mathrm{dist}_t$ at the first fight, shelter or flee step of the encounter.
- Night exposure NE: fraction of steps with $\mathrm{dark}_t > 0.5$, $\mathrm{sl}_t = 0$, $\mathrm{Enc}_t < 4$ on which the organism moves.

---

## 12. Nurturers

### 12.1 Lineage and selection

Generation $g$, run $\mathcal{R}_g$ with size configuration $\mathrm{sz}$ and $n_g$ seeds. For $\mathcal{R}_{g+1}$: survivor $\mathrm{sv} = \arg\max_j\overline{\mathrm{Life}}_j$, achiever $\mathrm{ac} = \arg\max_j\mathrm{Sc}_j$ (final 10% of training). Their policies $\pi^{\text{sv}}, \pi^{\text{ac}}$ are frozen and evaluated on the student's input $\mathcal{I}_t$. Lineage budget $N^{\text{lin}}_{g+1} = N + \sum_{g' \le g} n_{g'}N$. Nurturers are never an input to the student.

### 12.2 Schedule

$T_{\text{nur}} = \rho_T N$, $\beta(t) = \beta_0(1 - t/T_{\text{nur}})\mathbb{1}[t < T_{\text{nur}}]$, $\Pi^{\text{prot}}(t) = \mathbb{1}[t < f_p T_{\text{nur}}]$.

### 12.3 Protection

$\mathrm{pr}_t = \Pi^{\text{prot}}(t)\,\mathbb{1}[\Theta_t(x_0) > \mathrm{thr}_p]$. If $\mathrm{pr}_t = 1$, $a_t = a^{\text{sv}}_t \sim \pi^{\text{sv}}(\cdot \mid \mathcal{I}_t)$; else the student acts (10.5). Protected steps enter $\mathcal{L}^{\text{WM}}$ and $\mathcal{L}^V$, not $\mathcal{L}^{\text{PPO}}$.

### 12.4 Whom to follow

$w_t = \mathrm{softmax}(\mathrm{fl}_t)$. One-step model evaluation of nurturer $n$'s modal action $a^n_t$:

$$\hat Q_t(a) = -D(\mathrm{clip}(b_t + \hat\Delta b(a))) + \omega(\lambda_t)\sum_j\hat y_j(a)F(n_j) + \gamma_{\text{loc}}V^{\text{loc}}(\hat z_1(a)) + \gamma_{\text{ext}}V^{\text{ext}}(\hat z_1(a))$$

computed with the prediction pass for action $a$. $y^{\text{fol}}_t = \mathrm{softmax}(\kappa_f[\hat Q_t(a^{\text{sv}}_t), \hat Q_t(a^{\text{ac}}_t)])$, $\kappa_f = 5$, $\mathcal{L}^{\text{fol}}_t = -\sum_n y^{\text{fol}}_{t,n}\log w_{t,n}$.

### 12.5 Guidance

On unprotected steps: $\mathcal{L}^{\text{guide}}_t = \beta(t)\sum_n\mathrm{sg}(w_{t,n})\,\mathrm{KL}(\pi^n(\cdot \mid \mathcal{I}_t)\,\|\,\pi_\Phi(\cdot \mid \mathcal{I}_t))$; $\mathcal{L}^{\text{nur}}_t = \mathcal{L}^{\text{guide}}_t + c_{\text{fol}}\mathcal{L}^{\text{fol}}_t\mathbb{1}[t < T_{\text{nur}}]$.

### 12.6 Observation

For $t < T_{\text{nur}}$, for each student life with world seed $k^{\text{seed}}$, nurturer $n$ acts for $T_{\text{obs}}$ steps in an independent copy of that world (same reset key gives an identical world, verified). $\mathcal{L}^{\text{obs}} = \mathbb{E}_{\mathcal{D}^{\text{obs}}}[\mathcal{L}^{\text{WM}}] + 0.05\,\mathbb{E}_{\mathcal{D}^{\text{obs}}}[-\log\pi_\Phi(a^n)]$. Copy steps count toward the lineage budget and are reported.

### 12.7 Search space

$$\Omega_T = 2^{\{\text{guide, protect, obs}\}} \times \{0,1,2\}_{n_T} \times \{0, 0.1, 0.2, 0.3, 0.4\}_{\rho_T} \times \{0.1, 0.3, 1, 3\}_{\beta_0} \times \{0.3, 0.5, 0.8\}_{\mathrm{thr}_p} \times \{0.25, 0.5, 1\}_{f_p}$$

$\vartheta \in \Omega_T$ is a nurturer configuration; $\vartheta_\emptyset$ (no mechanism, $n_T = 0$ or $\rho_T = 0$) is the no-nurturer configuration.

### 12.8 Search (successive halving)

$J(\vartheta)$: AUC under the common evaluation (16.2) up to the rung budget $N_r = N_0\,3^r$. Sample $n_0$ configurations plus $\vartheta_\emptyset$; at each rung keep the top third by $J$ (always keeping $\vartheta_\emptyset$); stop at $N_r \ge N$; confirm the top 3 and $\vartheta_\emptyset$ on fresh seeds at size M; report $J$ marginalized per coordinate, in particular over $\rho_T$.

---

## 13. Development

$\Upsilon(t) = e^{-t/T_{\text{wean}}}$ (global clock), $\iota(t_\ell) = e^{-t_\ell/T_{\text{inf}}}$ (life clock), $\Upsilon_r(t) = e^{-t/T_{\text{rew}}}$.

Organism track: $\mathrm{sub}_{k,t} = s_0\,\Upsilon(t)\,\iota(t_\ell)$ for $k \in \{f, d\}$; $m^{\text{eff}}_{\text{pred},t} = m_{\text{pred}}[1 - (1 - \varepsilon_p)\Upsilon(t)\iota(t_\ell)]$, $\varepsilon_p = 0.1$; $w_r(t) = 1 - \Upsilon_r(t)$; $\kappa(t) = \kappa_0 + (\kappa_{\text{start}} - \kappa_0)\Upsilon_r(t)$.

Standard track: $\mathrm{sub} \equiv 0$, $m^{\text{eff}}_{\text{pred}} \equiv 1$; only $w_r(t)$ and $\kappa(t)$.

Graduation measures at $t = T_{\text{rew}}$: $\mathrm{acc}_1$, $\mathrm{acc}_8$; path-integration error over lives of at least 500 steps; probe $R^2$ for remembered resource locations; explored area $|\{w : \exists i, U_i = 1, \mathrm{Key}_i = w\}|$; survival time with the subsidy at zero for one evaluation life.

---

## 14. Self-evolution (outside Crafter, organism track)

Worlds $\varpi \in \Xi_f$ for families $f \in \{\text{Forage}, \text{XLand-MiniGrid}, \text{NAVIX}\}$ (size, resource density, danger rate, rule set, drain rates). Archive $\mathcal{A}_n$ with learning potential $\mathrm{LP}(\varpi)$ and success rate $\mathrm{SR}(\varpi)$. Selection: with probability $1 - p_m$, $\varpi \sim \mathrm{softmax}(\mathrm{LP}/\tau_s)$ over archive worlds with $s_{\text{lo}} \le \mathrm{SR} \le s_{\text{hi}}$; with probability $p_m$, mutate a top-quartile parent in one parameter, chosen with probability proportional to the lineage's recent death fraction by the cause that parameter controls. Quotas $q_{\min}$ per family per 1,000 lives; retirement when $\mathrm{SR} > s_{\text{hi}}$ and $\mathrm{LP} < \varepsilon_{\text{LP}}$. The adult is the checkpoint with the fastest learning on a held-out set $\Xi_{\text{val}}$. No world may be derived from Crafter.

---

## 15. Size configurations

| sz | $d$ | $n_{\text{head}}$ | $K$ | $d_h$ | $M$ | $k_w$ | $N_c \times L^{\text{pl}}_{\max}$ |
|---|---|---|---|---|---|---|---|
| S | 64 | 4 | 2 | 64 | 256 | 4 | $8 \times 4$ |
| M | 128 | 4 | 4 | 128 | 1024 | 4 | $16 \times 8$ |
| L | 256 | 8 | 4 | 256 | 1024 | 4 | $16 \times 8$ |

Parameter counts are recomputed from the build (v4's reference counts are not reused).

---

## 16. Metrics

### 16.1 Crafter metrics

$s_j = 100\cdot\#\{\text{episodes with} \ge 1 \text{ unlock of } j\}/\#\{\text{episodes}\}$ over all training episodes up to $N$; $\mathrm{Score} = \exp(\frac{1}{22}\sum_j\ln(1 + s_j)) - 1$ per seed, then mean and population SD over seeds; $\mathrm{Reward\%} = \frac{1}{22}\sum_j s_j$.

### 16.2 Common evaluation

Checkpoints $t_c \in \{125\text{k}, \dots, 1\text{M}\}$. Under condition $c = (m_{\text{need}}, m_{\text{pred}})$, $\omega \equiv \omega_0$, no subsidy, no metabolic charges, fresh worlds, $\mathrm{death\ context} = $ first life: $\mathrm{Ev}_c(t_c)$ = Score over $N_{\text{eval}}$ lives. $\mathrm{AUC}_c = \sum_{t_c}\mathrm{Ev}_c(t_c)\,\Delta t_c/N$.

### 16.3 Lifespan and cause of death

$\mathrm{Life} = t_{\text{death}} - t_{\text{birth}}$. Cause, from the exact attribution of 1.3: lava if the organism's cell is lava; zombie or arrow if $\Delta g^{h,\text{cr}}_{t_{\text{death}}} > 0$; else the need(s) at zero (food, drink, energy, or several); else unexplained. Asleep and dark flags are recorded with each death.

### 16.4–16.7

Path integration $\epsilon^{\text{PI}}_t = \|p_t - (p^{\text{true}}_t - p^{\text{true}}_{\text{birth}})\|_2$. Return to resource $\eta^{\text{rr}} = \mathrm{BFS}(p^{\text{true}}_{t_0}, \text{target})/(t_d - t_0)$ for water, food. Representation probes: ridge $R^2$ from $(\tilde h^{(L)}, h)$ for true relative position, body, distance to remembered water, day phase, steps to starvation. Follow-gate alignment $\mathrm{FA} = \mathrm{corr}(w_{t,\text{sv}}, \mathbb{1}[\Theta_t(x_0) > \mathrm{thr}_p])$.

---

## 17. Experimental designs

17.1 Arm: $(\mathrm{sz}, \Gamma, \text{components}, \vartheta, \text{track})$, $n$ seeds (17.9), fixed $N$.

17.2 Cross-evaluation: $[\mathrm{AUC}_{a,c}]$ over training arms $a$ and evaluation conditions $c$.

17.3 Pressure surface: $m_{\text{need}} \in \{0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6\}$, $m_{\text{pred}} \in \{0.5, 1, 2\}$ ($m_{\text{pred}}$ scales creature damage only).

17.4 Density by stakes: dense ($r^{\text{loc}} = -D$) or sparse ($r^{\text{loc}} = 0$), crossed with death possible or impossible (health floor: one unit restored whenever $g^h$ would reach 0; lives end only at truncation).

17.5 Yoked lifespans: for pressure arm $a$ and training bin $b$ (width 50k), $\widehat{\mathrm{LD}}_{a,b}$ is the empirical lifespan distribution; the yoked arm runs at $m_{\text{need}} = 1$ and truncates each life beginning in bin $b$ at a draw from it. Truncations bootstrap (5.2).

17.6 Removal ablations: priority map ($a_t = 1/63$); memory ($\mathrm{mf} \equiv 0$, no writes); path integration ($p_t \equiv 0$); planning ($L^{\text{pl}} \equiv 0$); emotion ($u_t \equiv \bar u$, $v_t \equiv 0$); learned price ($\zeta \equiv 0$); safety ($b^s \equiv 1$); nurturers ($\vartheta_\emptyset$); damage context ($\mathrm{dmg} \equiv 0$); death context ($\mathrm{dc} \equiv$ first life).

17.7 U-shape test: per column, Simonsohn breakpoint $m_b$; slopes $b_1$ (below) and $b_2$ (above); support iff $b_1 > 0$ and $b_2 < 0$, both one-sided $p < 0.05$.

17.8 Peak tracking: regress breakpoints $m^*_c$ on evaluation pressure; home advantage is ruled out iff the 95% interval of the slope contains 0 and excludes 1.

17.9 Seed sizing: $\sigma_U = \hat\sigma\sqrt{(n_p - 1)/\chi^2_{0.025, n_p - 1}}$; two-arm $n = \lceil 2(z_{0.975} + z_{0.8})^2\sigma_U^2/\delta^2\rceil$, minimum 5; U-shape and regression power by simulation.

---

## 18. Hypotheses

**H1.** Every column of the $m_{\text{need}}$ cross-evaluation ($m_{\text{pred}} = 1$) passes 17.7, and 17.8 rules out home advantage.

**H2.** With seed bootstrap (10,000 resamples of seeds within arm), the one-sided 95% intervals of (i) $\max_m\mathrm{AUC}^{\text{on}}_m - \max_m\mathrm{AUC}^{\text{off}}_m$, (ii) $\max_m\mathrm{AUC}^{\text{on}}_m - \max_m\mathrm{AUC}^{\text{avg}}_m$, and (iii) $m^*_{\text{on}} - m^*_{\text{off}}$ all lie above 0.

**H3.** In 17.4, the stakes effect in the sparse row, $\mathrm{AUC}(\text{sparse, death possible}) - \mathrm{AUC}(\text{sparse, death impossible})$, is positive (Welch test, one-sided $p < 0.05$).

**H4.** $\mathrm{AUC}(T_{\text{wean}} > 0) > \mathrm{AUC}(\text{no development})$, and the best $T_{\text{wean}}$ on full Craftax exceeds the best on Craftax-Classic.

**H5.** Removing memory lowers AUC and lowers mean $\eta^{\text{rr}}$.

**H6.** In a regression of AUC on architecture and environment, the interaction coefficient is positive.

**H7 (secondary).** In a regression of behavior (night exposure, choice of remembered resource) on $D(b_t)$, $\lambda_t$ and arm (learned price vs $\zeta \equiv 0$), the $\lambda_t \times$ arm coefficient is non-zero; outputs computed from $\Lambda_t$ are excluded.

**H8.** Standard-track Score $\ge 50.5$ at $N = 10^6$.

**H9.** Across imminence stages, the mode distribution shifts as: pre → more anticipatory shelter at dusk and night than by day; post → flee or freeze; circa → fight or flee. $P(\text{mode} \ne \text{ignore} \mid \mathrm{dist})$ is better fit by a logistic with slope above a preregistered value than by a linear function.

**H10.** In a regression of $\mathrm{dist}^{\text{sw}}$ on $b^f, b^d, b^h$ at encounter onset, the coefficients are positive; NE decreases with $b^f$.

**H11.** $J(\vartheta)$ as a function of $\rho_T$ passes 17.7, with $J$ at the peak above $J(\vartheta_\emptyset)$.

**H12.** $\mathrm{FA} > 0$ with 95% confidence.

**H13.** $\mathrm{corr}(\sum_{x \in \text{water}}a_t(x), 1 - b^d_t) > 0$ and $\mathrm{corr}(\sum_{x \in H_t}a_t(x), 1 - b^s_t) > 0$, both with 95% confidence.

**H14 (new, secondary).** Damage context and death context each raise AUC or lifespan (removal ablations, 17.6).

Each hypothesis's minimum effect and seed count are fixed under 17.9 before its experiment runs.

---

## 19. Parameters

| Group | Parameters (default) |
|---|---|
| Body | $p_D = 2$, $w_k = 1$, $k_{\text{rec}} = 0.05$, $k_{\text{thr}} = 0.2$, $k_{\text{hit}} = 0.3$, $\kappa_\Theta = 1$, $r_\Theta = 2$, $\kappa_{\text{dark}} = 0.3$ |
| Reward | $F_0 = 1$, $\varepsilon_F = 0.2$, $\rho_F = 0.7$, $\omega_0 = 1$, $\kappa_0 = 0.1$, $\kappa_{\text{start}} = 0.5$, $\lambda_{\text{ref}}$ (Stage 0, five-component body; provisional 17.3), curiosity EMA rates 1/250 and 1/1000 |
| Value | $\gamma_{\text{loc}} = 0.99$, $\gamma_{\text{ext}} = 0.997$, $\lambda_{\text{GAE}} = 0.8$, clip 0.2, return normalization |
| Price | $\upsilon = 1/9$, $\varepsilon_V$ from the organism-track pilot, $T_\zeta = 5 \times 10^4$ |
| Costs | $c_{\text{move}}, c_{\text{att}}, c_{\text{place}}, c_{\text{loop}}, c_{\text{think}}, c_{\text{write}} < c_{\text{slot}}, c_{\text{learn}}$: Stage 0, as fractions of $\|\nu\|_1$; write costs calibrated to a target write rate |
| Emotion | $(c^u_0, \dots, c^u_4) = (2, 1, 1, 2, 1.5)$, $b_w = 1$, $b_l = 0.5$, $b_a = 0.5$, $\tau_0 = 1$, $g_\gamma = 0.05$ |
| Failure | $\tau_f = 200$, $u_{\text{thr}} = 3$, $T_{\text{ref}} = 100$, $v_{\text{thr}}$ = 5th percentile of $v$ in childhood |
| Perception | $T_{\text{frz}} = 2 \times 10^5$ |
| Memory | $\alpha_m = 0.2$, $\beta_m = 1$, priority decay 0.995, $k_w = 4$, $M$ per size |
| Space | $P = 128$, $n_q = 16$, $\kappa_q = 26$ |
| World model | $K$, $d$, $n_{\text{head}}$ per size, $\tau_c = 0.1$, $\lambda_b = \lambda_y = 1$ |
| Planning | $a_{\min} = 0.8$, $T_{\text{pl}}$ from Stage 3, $\epsilon_L = 0.1$, $s_{\text{thr}}$ = 95th percentile |
| Nurturers | $\Omega_T$, $\kappa_f = 5$, $c_{\text{fol}} = 0.1$, $c_{\text{bc}} = 0.05$, $T_{\text{obs}} = 500$ |
| Development | $T_{\text{wean}}$ (swept), $T_{\text{inf}} = 150$, $T_{\text{rew}}$ (swept), $s_0$ = native drain of $f, d$, $\varepsilon_p = 0.1$ |
| Loss weights | $c_V = 0.5$, $c_{\text{WM}} = 1$, $c_a = 0.1$, $c_\eta = 0.1$, $c_{\text{pl}} = 0.5$, $c_{\text{lc}} = 0.1$, $c_{\text{obs}} = 0.5$, $c_H = 0.01$ |

---

## 20. Craftax items (all checked 27 Sep, craftax 1.6.1)

1. Channels: 17 blocks + 4 creatures (zombie, cow, skeleton, arrow); light and sleeping are in the symbolic observation.
2. Spawn rates and day length are EnvParams fields; v5 leaves them native.
3. Stepping a state copy with all 17 actions: 4.4 ms vs 3.8 ms for one action (48 environments).
4. The same reset key gives an identical world.
5. Environment names exist; the published score is computed per seed and then averaged.
