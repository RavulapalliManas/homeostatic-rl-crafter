"""Line B decomposition: modules x world-model loss (all without perception freezing), plus freezing, capacity and
backbone contrasts. Two-way ANOVA on per-seed AUC at (1, 1) with OLS (statsmodels). Run from ~/organism.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

R = "results/v5"


def auc(path):
    s = json.load(open(f"{path}/summary.json"))
    j = [tuple(float(x) for x in c) for c in s["eval_conds"]].index((1.0, 1.0))
    return np.array(s["auc_per_seed_condition"])[:, j]


cells = {("off", "off"): "bare", ("off", "on"): "bare_wm", ("on", "off"): "nowm_nofreeze", ("on", "on"): "nofreeze"}
rows = [dict(modules=m, wm=w, auc=a) for (m, w), arm in cells.items() for a in auc(f"{R}/lineB/{arm}")]
df = pd.DataFrame(rows)
fit = smf.ols("auc ~ C(modules) * C(wm)", data=df).fit()
tab = anova_lm(fit, typ=2)
print(df.groupby(["modules", "wm"]).auc.agg(["mean", "std", "count"]).round(3))
print(tab.round(4))
wm_main = df[df.wm == "on"].auc.mean() - df[df.wm == "off"].auc.mean()
mod_main = df[df.modules == "on"].auc.mean() - df[df.modules == "off"].auc.mean()
print(f"main effect of world-model loss {wm_main:+.3f}, of modules {mod_main:+.3f}")
out = dict(cells={f"modules_{m}_wm_{w}": dict(arm=a, auc=auc(f"{R}/lineB/{a}").tolist()) for (m, w), a in cells.items()},
           anova={k: dict(F=float(tab.loc[k, "F"]), p=float(tab.loc[k, "PR(>F)"])) for k in tab.index if k != "Residual"},
           wm_main=float(wm_main), modules_main=float(mod_main))


def welch(name, a_arm, b_arm, a_dir=f"{R}/lineB", b_dir=f"{R}/lineB"):
    a, b = auc(f"{a_dir}/{a_arm}"), auc(f"{b_dir}/{b_arm}")
    t = stats.ttest_ind(a, b, equal_var=False)
    print(f"{name}: {a_arm} {a.mean():.3f} ± {a.std(ddof=1):.3f} (n {len(a)}) vs {b_arm} {b.mean():.3f} ± {b.std(ddof=1):.3f} "
          f"(n {len(b)}); diff {a.mean() - b.mean():+.3f}, Welch p {t.pvalue:.3g}")
    out[name] = dict(diff=float(a.mean() - b.mean()), p_two=float(t.pvalue))


welch("freezing (with modules and world model)", "full", "nofreeze")
welch("backbone: bare transformer vs MLP-GRU control", "bare", "h1_m1", b_dir=f"{R}/lineA")
welch("capacity: size M vs S", "full_M", "full")
welch("capacity with light world-model loss: M vs S", "full_M_wm01", "wm01")
welch("full organism vs control", "full", "h1_m1", b_dir=f"{R}/lineA")
json.dump(out, open(f"{R}/lineB/decomposition.json", "w"), indent=1)
