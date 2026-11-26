# Stage 1 implementation audit: contact forces

The code is `mugrack/support.py`. The original detector (`mugrack/detector.py`) is not modified.

| Question | Finding | Evidence |
| --- | --- | --- |
| Frame of `mj_contactForce` | Contact frame. `contact.frame` (row-major 3×3) has the normal as row 0, pointing from geom1 to geom2. World force = `frame.T @ f[:3]`. | `contact_forces_on_mug` |
| Which body the sign refers to | The returned force acts on geom2. When the mug is geom1, the code negates it. | A floor-resting mug gives `share_floor` = 1.000. The nominal hang gives `share_handle_peg` = 0.947 and `share_pole` = 0.053. |
| Several contacts at once | Summed per component (handle–peg, cup–peg, pole, base, floor, other) at each step, then averaged over the window | `count` per component |
| Normal versus friction | Both enter the vertical sum. The normal-only part is stored separately (`normal_share_*`). | Nominal hang: normal-only 0.856, total 0.947, so friction carries about 10% of the weight. |
| Signed versus magnitude | Signed vertical support (`share_*`) and force magnitude (`abs_share_*`) are stored separately | CSV columns |
| Consistency with gravity | Window mean of total share compared with \(1 + \bar a_z/g\), where \(\bar a_z\) comes from the COM velocity at the window ends | Over 102 cases, \(\lvert\text{total} - \text{expected}\rvert \le 1.4\times10^{-4}\); total share 0.992–1.007 |
| Replay fidelity | `measure()` steps a fresh copy of the same model, which reproduces `simulate()` exactly | `test_second_pass_reproduces_the_original_rollout` (final position equal to 1e-12) |
| Counterfactuals | The selected geoms' `contype` and `conaffinity` are set to 0 on a freshly loaded model. The mug starts from the terminal `qpos`/`qvel` and is stepped for 1 s; the COM drop is recorded. | `_counterfactual` |

## Effect of dynamics on interpretation

At an instant, the shares sum to \(1 + a_z/g\). Swinging mugs therefore show instantaneous totals that differ from 1, and only window means are used. One unsettled swing case has a handle–peg share of 1.07; the vertical acceleration term carries the excess. A share is a load fraction, not a probability, and can fall slightly outside [0, 1].
