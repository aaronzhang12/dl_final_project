# Can a robot choose how to feed an unfamiliar sheet?

A gripper holds the back of a blank and advances it toward a 10 mm-high horizontal inlet. A flexible leading edge can droop below the opening, stick against the entrance, or pass above a guide. The robot chooses its clamp height, pitch and feed duration. Before feeding, it can hold a fresh blank horizontally and watch it sag, then flick the clamp in a second independent probe. The question is whether a representation of bending behavior helps choose the first feed on a new stock. Paper jamming at guide plates and the effects of sheet curvature are documented in the machine-design literature. [Engineering study of sheet sticking and jamming](https://www.jstage.jst.go.jp/article/kikaic1979/61/590/61_590_3945/_article/-char/en)

![Side view of matched sheets sagging, approaching the slot and ending the feed](feed-sequence.png)

[Watch the sheet enter the slot](sheet.gif). The separate [friction test](tilt.gif) shows a stock-faced sled sliding on an inclined sample of the guide surface.

The two panels have the same length, mass per length, guide friction and camera. The green dot is the leading edge. It must reach at least 18 mm into the channel by 1.42 seconds, finish inside the opening and avoid bypassing the outside of either jaw at any earlier step. The GIF shows the first matched pair in the evaluation bank, including misses. Colors and labels in this enlarged replay aid interpretation. The models see 17 separate 48 × 40 RGB frames per probe, with no inertia, rigidity, friction, contact or machine labels.

## First test on new materials and new robot commands

A side-view Pymunk model represents each blank with six massive segments, rotary springs and damping. The gripper can raise/lower its base between −12 and 53 mm, pitch between −0.15 and 0.73 rad, and advance 74 mm over 0.40–0.90 s. Intrinsic curvature, damping, mass per length and visible length vary among exterior families. Bending rigidity and guide friction vary independently within each family. The free probes never touch a guide, so they cannot directly reveal guide friction. That is a built-in negative control.

The source bank includes 108 physical settings from 36 exteriors. Each contributes three of four low/high rigidity and friction combinations. The first evaluation uses all four variants on 20 fresh exteriors (80 settings), two execution perturbations and 28 new continuous feed programs. A model predicts feed quality for the new programs. A separate baseline physically replays the single best recipe found among the original source programs. This baseline's exact recipe is outside the new menu.

| Method | Successful feeds |
|---|---:|
| Fixed source recipe, replayed exactly | 48.1% |
| Initial stills | 29.4–31.9% |
| One scalar, height of the sagged tip | 35.0% |
| Pooled features from both clips | 40.6–51.9% |
| Ordered features from both clips | 41.2–46.3% |
| At least one success in the new menu | 98.8% |

The pooled representation distinguishes low and high rigidity on 97.5% of the new stocks, versus 50% for guide friction. It identifies a real difference between the simulated stocks, yet its advantage over the fixed feed changes sign across training seeds. This screen supports identifiability and action-dependent failures. It gives mixed evidence for choosing **new commands**. [All results, recipe swaps, individual probes and uncertainty](results.json)

## A production library with the same choices for every method

Freeze the 28 source recipes and allow every method to choose among them, including the best fixed one. Fit a direct recipe readout using the same source executions. Test on 24 completely new exteriors, each with four rigidities crossed with two guide friction values (192 settings). Half use novel intermediate rigidity values in the gap between the two source ranges. All candidate feeds were executed twice on each stock. The model receives no feed labels from the evaluation objects.

| Method | All new settings | Unseen intermediate rigidity |
|---|---:|---:|
| Best fixed source recipe | 36.7% | 38.5% |
| Initial stills | 32.8–35.9% | 30.7–36.5% |
| Eight nearest source examples by sag height | 48.4% | 45.3% |
| Nonlinear recipe readout from sag height alone | 55.5% | 58.3% |
| Pooled probe videos | 48.7–51.6% | 43.2–44.3% |
| Ordered probe videos | **54.7–62.2%** | **51.6–55.7%** |
| Same GRU trained and evaluated with shuffled frames | 41.9–49.5% | 36.5% |

Here the strongest learned selector and the single sag measurement are both useful. Swapping only bending rigidity between matched probes reduced ordered success from 54.7% to 37.5% for one seed and from 62.2% to 30.5% for the other. Swapping only guide friction left those numbers unchanged. Ordered exceeded pooled by 6.0 and 10.7 percentage points. Paired exterior-bootstrap 95% intervals were −1.0 to 13.5 and 3.4 to 18.5 points. The scalar sag readout had the highest success of the listed methods on the intermediate-rigidity subset. Frame order has a plausible contribution in this recipe setting, with clear limits. [Prospective library results](library.json)

## A second probe for a second material property

The sag and flick probes reveal bending. As a distinct intervention, place a sled faced with the stock on a coupon of the guide material. Tilt the coupon from level to 38° over one second and observe when the sled begins to move. This is an idealized Coulomb sliding test with a travel stop. It assumes a spare specimen, the same guide finish and 1.2 s for the observation, plus fixture handling. The coupon is an additional apparatus. All learned inputs are still exterior RGB. [Watch the simulated friction probe](tilt.gif)

We kept all 29 feed recipes and the 1.42 s criterion and used 192 further settings on 24 new exterior families. The source feed data are unchanged. On this cohort the fixed source recipe succeeded on **37.2%**. The sag and flick clips gave **56.5–63.0%** with an ordered model. A sag and a friction clip gave **61.5–64.3%** with an ordered model, **51.3–54.7%** with pooling and **48.4–55.5%** with the shuffled GRU. A recipe readout given only **two measured numbers**, sag height and the video frame at first measurable slip, achieved **61.7%**. Sag height alone gave 57.8%. On the intermediate-rigidity cases the two-number baseline reached 68.2%.

Swapping only the friction twin's probe reduced ordered sag-plus-tilt success to 47.1–48.2%. It had no effect with sag plus flick. Nevertheless the direct gain from replacing the flick with the tilt was only 1.3–4.9 percentage points for ordered video, and each paired 95% exterior interval included zero. Changing friction flipped 10.4% of individual recipe outcomes. When a diagnostic could look at an independent execution for the same exterior and rigidity, it could select a recipe reaching 93.0% across friction settings. Knowing both rigidity and friction gave 93.5%. This explains how a property can be observable and affect particular executions while adding little to an already good recipe choice. [Probe combinations, shuffling and twin swaps](contact-probe.json)

## A representation learned before any feeding labels

A separate eight-dimensional encoder learns by predicting the other probe's visual response. Its training data are two independent RGB clips from each of 256 physical stocks on 128 additional source exteriors. The target is a source-fitted linear projection of the change in RGB over time. A sag clip predicts flick observations and vice versa. After freezing the encoder, only a small recipe readout learns from feeding outcomes. The scratch control uses the identical architecture end to end and the identical downstream label budget.

| Temporal aggregator | Source exteriors with feed labels | Scratch success | Frozen probe-pretrained success |
|---|---:|---:|---:|
| Pooled | 8 | 34.6–36.2% | 41.9–42.2% |
| Ordered | 8 | 34.4–51.6% | 37.2–40.6% |
| Pooled | 36 | 45.8–46.4% | 47.7–51.0% |
| Ordered | 36 | 52.9–53.4% | **55.7–58.1%** |

Eight labeled exteriors here means 24 physical settings with two repetitions of 28 source recipes each. This tests reduced labeled *material-family* coverage. It still uses 1,344 physical feed labels and 512 additional unlabeled probe clips. The advantage at the smaller budget depends on architecture and seed. [Both seeds, rigidity readouts and intermediate-stock results](pretraining.json)

## Practical alternatives

A training-free rule measures how far the tip falls between the initial and last visible RGB observation, raises the gripper by that distance within the same workspace, then feeds level. It achieved **47.4%** on the independent synthetic library cohort. Two settings lost the final tip marker. The scalar baselines use the last visible frame in those cases. The RGB models use every original frame. [Sag compensation](geometry.json)

The 30 Hz controller in the first screen corrects tip height only. Its abrupt corrections performed poorly (12.5%). A subsequent smooth, rate-limited controller corrects both tip height and angle. On a third fresh execution it also performed poorly at the 1.42 s deadline. The same initial recipe selected by ordered seed 31 achieved 52.1% open-loop and 13.5% with the short-cycle feedback controller. That controller is a weak benchmark. A separate **4.2 s** controller holds the sheet before advancing and slowly corrects height using filtered observations. We selected its gain and pitch on 36 source settings, then ran it without preliminary probes on the same fresh evaluation resets. It succeeded on **59.9%** overall and **59.4%** of intermediate cases. Available cycle time changes the practical choice. The two video probes require 2.04 s before handling/reset overhead. Their cost can be amortized across blanks from the same stock. [Matched feedback replay](feedback.json) · [Longer-cycle controller](slow.json)

## Material population and physical limitations

![Synthetic and publication-derived materials by bending response](stock-map.png)

The synthetic population deliberately spans strongly sagging blanks. To check whether that population resembles ordinary stock, we separately entered published material properties with the trained models frozen. We used all six commercial board grades in Table 2 of Pyr’yev et al., in both reported fiber directions. For a 100 mm-wide blank we converted per-width bending rigidity D to strip EI = width × D. A second study supplied basis weight, measured thickness and directional tensile modulus of copy paper, kraft sack paper and seven-ply paperboard. For these three stocks we estimated EI = E × width × thickness³ / 12. This homogeneous-beam approximation is especially uncertain for the laminate. [Six-grade board measurements](https://bioresources.cnr.ncsu.edu/wp-content/uploads/2024/09/BioRes_19_4_7963_Pyryev_PKGVV_Optimiz_Solid_Cardboard_Carton_Design_23844.pdf) · [Copy paper, sack paper and paperboard measurements](https://www.jstage.jst.go.jp/article/jsmeatem/2007.6/0/2007.6__OS14-1-3-/_article/-char/en)

All nine stocks use a 100 mm span, measured caliper for contact thickness, an initially uncurled sheet, the same assumed damping, two assumed guide frictions and two reset perturbations. The resulting 72 feed outcomes per selector are simulated. No real feed success was recorded. The common level feed succeeded on **88.9%**, including all trials for the six commercial boards, and missed all copy-paper trials. These materials are unevenly represented across stock types, so report the per-stock breakdown. A clamp lift equal to measured sag gave **83.3%**. On the original library, pooled succeeded on 61.1–86.1% and ordered on 38.9–50.0%. At least one original recipe succeeded in every case. Many published stocks are easier to feed level than the synthetic training population. [Per-stock transfer results](published.json)

**Equal access to the simple move.** The original 28 recipes did not include the exact zero-height, zero-pitch feed. We added that move as a 29th option, collected its source labels, and trained every recipe head again. On the publication-derived suite the new pooled selectors achieved 76.4–81.9%, and ordered achieved 27.8–52.8%, against 88.9% for always feeding flat. On the 192 synthetic settings, pooled achieved 47.4–51.8%, ordered 46.6–52.1%, and the sag-height readout 55.5%. The ordered advantage in the 28-action experiment did not survive this change of menu and refit. With the sag and friction-coupon probes, pooled reached 86.1% with both seeds on the publication-derived suite, and ordered reached 30.6–58.3%. The flat feed remained the strongest of these controllers on this mixture. [Expanded synthetic library](library-flat.json) · [Expanded publication-derived library](published-flat.json)

A 108-trial numerical audit replayed the original bank exactly. Doubling 900 to 1800 Hz gave median/p90 tip shifts of 0.10/1.98 mm and unchanged success labels, with a maximum 50.6 mm shift between failed trajectories. Increasing to nine links at 1800 Hz changed 4/108 success labels and median/p90 tip position by 0.49/4.85 mm. The published-stock runs use 3600 Hz. One fixed-command comparison across all 36 settings agreed at 7200 Hz on success, with maximum tip difference 0.62 mm. The model omits cross-width twist, air drag, permanent creasing, sheet-to-sheet separation, and real guide telemetry. Evidence is strongest for selecting recipes for flexible blanks in this simulated fixture. [Numerical audit](audit.json)

## Reproduce

Use Python with the versions of NumPy, Pillow, PyTorch and Pymunk in the parent requirements. Matplotlib is used only for the optional stock-map figure. All runs used local CPU. Banks and checkpoints are ignored in Git and written under `handling_screen/data/sheet-feed/`.

```sh
python collect.py source
python collect.py transfer
python evaluate.py
python review.py
python library.py collect
python library.py fit
python library.py feedback
python pretrain.py collect
python pretrain.py fit
python slow.py
python published.py collect
python published.py score
python geometry.py
python library.py fit-flat
python published.py score-flat
python library.py collect-friction
python contact_probe.py
python contact_probe.py render
python material_map.py
```

The [screen plan](PLAN.md) distinguishes the original screen, the later recipe experiment and the outcome-independent pretraining experiment. The publication-derived transfer check, friction coupon and extra controllers were exploratory. All tested policies and both seeds are retained.
