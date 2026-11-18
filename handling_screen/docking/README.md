# Can a probe identify a material well enough to choose a docking motion?

**The cart probe identifies rolling resistance. The tote probe chiefly identifies ballast.** Both improve one-finger docking relative to first-frame images. The more demanding checks expose two limitations. Simple tracking is competitive on the cart, and the learned controllers still miss many cart goals. The independent [flexible stock pilot](../sheet_feed/README.md) tests bending behavior in a different application.

| Swivel cart | Tote with a sliding insert | Measured robot contact |
|---|---|---|
| [Watch the cart](cart.gif) | [Watch the tote](tote.gif) | [See two real pushes](real-contact.png) |

Each animation follows one fixed-index object through two probes and a fresh docking execution. The left is an enlarged exterior view. The right reveals hidden simulator state. Gray rails outline the bay, and the brown rectangle marks the requested pose. The model sees the cart deck or tote lid in both probe clips. The animated traces and labels are illustrations added after collection.

## Contact geometry and goal

In the old PyBullet parking pilot, the robot picked a lateral fingertip position and always moved along world +x. In this follow-up the robot chooses a point across the accessible **rear face** of a rectangular object, a direction within about 23 degrees of its inward normal, a stroke from 115 to 190 mm, and mean speed from 0.18 to 0.57 m/s. The fingertip starts outside the box. It follows a prescribed motion. Contact geometry, normal compliance and tangential friction determine the actual force. It can slide along the exterior or lose contact. There is no free radial force or access through the object. The continuous parameterization is sampled into a finite menu at selection time.

The twelve goals independently cross two depths (125/155 mm), two lateral positions (±15 mm) and three headings (−12/0/+12 degrees). Success requires center error within 20 mm, heading error within 15 degrees, and no side-rail contact, at 1.6 s. The continuous cost in equivalent mm adds position error, 50 mm per radian of heading error, and 40 mm for a touched rail. It is a deadline task. Some low-resistance carts are still rolling at the deadline.

The cart carries fixed lateral ballast on four passive trailing wheels. Each wheel changes its swivel angle according to pivot motion and trail, with anisotropic drag. This is a reduced-order planar approximation. The tote has a rigid shell, independent permanent ballast and a mobile puck. The puck slides against a lining and can hit the walls. The robot tries to get the tote into a shelf bay without scraping either side. Cart wheel alignment is a legitimate planning concern on hardware, although the simulator coefficients here have no hardware calibration. [Caster-aware planning experiment](https://arxiv.org/abs/2110.05604)

## What was held out?

The primary comparison and metrics were recorded before scoring. The model learns an eight-number code from RGB and predicts what a candidate action will do. The goals are applied after training the straight-push model. Seventy-two source exteriors each contribute three combinations of resistance and ballast (216 physical settings). Thirty-six different exteriors contribute all four combinations (144 settings), including high resistance with positive ballast, a combination excluded throughout training. Two independent initializations of the network are reported. New action codes, initial caster angles or puck locations, and reset perturbations are used for evaluation. Each object's probe and two query executions have independently initialized internal states. This design tests for properties that persist across resets. Changing the initial swivel or puck location while holding the camera appearance fixed makes the task harder. Each object has 36 candidates, each physically simulated twice. The same executions and goals are used to score all selectors. [Written plan](PLAN.md)

| Method | Cart success | Cart cost, mm | Tote success | Tote cost, mm |
|---|---:|---:|---:|---:|
| Goal-specific shared action interpolated from source costs | 1.5% | 95.5 | 7.9% | 51.8 |
| First RGB frame from each probe | 0.2–0.8% | 93.3–95.9 | 14.7–16.0% | 48.7–51.1 |
| Two scalar centroid travel distances | 4.2–4.3% | 78.5–79.0 | 21.2–22.4% | 43.5–43.8 |
| Pooled frame features | 4.9–5.4% | 76.2–77.3 | 30.6–32.5% | 33.8–35.0 |
| Ordered GRU | 3.6–3.8% | 81.7–82.0 | 29.2–31.7% | 34.9–36.0 |
| RGB centroid, marker and shape summaries | 5.0–5.2% | 76.9–77.9 | 31.5–32.4% | 34.8–35.2 |
| At least one successful candidate on that exact execution | 18.4% | | 43.3% | |

On seed 31 the cart pooled-versus-static cost improvement was 19.6 mm (paired exterior bootstrap 95% interval 16.4–22.7). For totes it was 17.3 mm (14.9–19.7). These intervals resample 36 exteriors, keeping all correlated goals together. Pooling averages **learned per-frame features**, separately within each clip. Independent shuffling during training and evaluation, two endpoints, separate probe types and both seeds are in the linked results. The first or second nudge alone gave cart costs of 80.5–81.5 or 79.9–80.0 mm. A single tote nudge already gave 32–33% success in several runs. [Cart](cart.json) · [Tote](tote.json) · [Cart probe ablations](cart-probes.json) · [Tote probe ablations](tote-probes.json)

## Material or another property?

- **Cart.** A linear readout of pooled embeddings distinguished high and low wheel resistance on 91% of the balanced new objects (stills 50%). Giving the ordered selector the other wheel setting's probe while preserving ballast and exterior added 37–38 mm of cost. Giving it the other ballast's probe added 6–9 mm. Initial wheel state is matched between twins for these comparisons. This first material manipulation changes rolling and lateral resistance together.
- **Independent wheel properties.** On a new 192-cart factorial bank the two resistances varied independently. Supplying the wrong rolling resistance raised pooled seed-31 cost on never-trained crossed combinations from 83.7 to 107.4 mm. Supplying the wrong lateral grip gave 80.4 mm. On this harder split, pooled cost was 81.4–83.7 mm against 85.1–89.4 from stills, while the ordered model worsened to 94.7–100.0 mm. The representation transfers unevenly. [Independent wheel results](independent-wheels.json)
- **Continuous material values.** On 24 further exteriors the frozen codes ranked which of two unseen intermediate rolling resistances was larger in 92–94% of matched comparisons for pooling. The two centroid-travel distances achieved 100%. The mean absolute coefficient error on these new intermediate values was 0.020–0.022 for pooling against 0.0098 for a constant source mean, which happens to fall in that interval. On source-like low/high ranges pooling had error 0.016–0.017 against 0.043 for the constant. The probe discriminates materials better than it estimates their absolute coefficients. [Cart readout and placement](cart-material.json)
- **Tote.** The pooled code distinguished ballast side on 97% of unseen objects and lining friction on 58–60%. Swapping only lining probes changed ordered cost by −0.21/+0.08 mm across seeds. Swapping only ballast probes added 38–41 mm. A diagnostic allowed the selector to see outcomes of matching exteriors on an independent repeat. Its cost was 42.5 mm with exterior alone, 42.5 with additional lining knowledge and 30.3 with ballast knowledge. The loose insert is visible moving in the cutaway, but the positive docking result comes chiefly from how the shell is loaded. [Tote readout and placement](tote-material.json)

## Does more training on analogous pushes trivialize the problem?

**Different shape of motion.** We froze each straight-push encoder and trained only a new predictor for circular-arc approaches, using labels from 8 or 24 source exteriors. On 24 fresh exterior quartets and new arcs, pooled cart success with 24 source exteriors was 3.5–3.8% versus 0.5–0.8% from stills. Pooled tote success was 18.3–19.6% versus 6.0–6.7%. This demonstrates some reuse of the object information. The low success rates bound its practical value. No evaluated object supplied target-skill labels. [Cart curved motions](cart-curved.json) · [Tote curved motions](tote-curved.json)

**Density and robot hardware.** A fresh 48-cart study compared the first 36 versus all 512 continuous actions drawn inside the same bounds. The fraction with any successful action rose from 29.6% to 64.8%. The frozen pooled selector improved from 8.9–9.8% to 12.7–14.1%. A separate 96-cart study gave the robot a grippable rear-center handle that can transmit both push and pull. A common goal-directed handle route with no material inspection reached 25.0% success. Learned selection among nine routes with yaw feedback gave 23–24%. For a cart equipped with this handle, this experiment favors the simple route on success. [Dense menu](dense.json) · [Handle experiment](HANDLE.md) · [Handle results](handle.json)

**Identical feedback access.** A longitudinal brake checks position and velocity at 30 Hz, without steering. On a third perturbed execution of each main case, pooled cart success was 5.7% open-loop and 7.2% with the brake. For totes it was 33.1% and 29.7%. [Cart replay](cart-audit.json) · [Tote replay](tote-audit.json)

## Independent physical example

The 44 accessible MIT robot measurements in the pinned public subset cover a single square on plywood. There is one pair with identical side, contact offset and speed but different approach angle. A straight-in 100 mm/s push moved the center 37.9 mm with −27.1° rotation. A −20° approach moved it 45.1 mm with −17.0° rotation. The figure uses recorded fingertip and object poses. This illustrates that angle and contact position are separate physical controls. The pair cannot validate cross-material transfer. [Measured tracks](real-contact.png) · [Source data and field definitions](https://mcube.mit.edu/push-dataset/index.html) · [Pinned public subset](https://github.com/Ali-Rabeh/tum-adlr-08/tree/35f721d9cbd5773852e0b3b7f18b1c2218c104df/data)

## Numerical review and reproduction

The original rail check missed a corner after some carts rotated past 90°. An independent polygon-intersection check found six missed contact flags in 192 cart trajectories. The original results remain in commit `dbfea66`. We corrected all four corners and the rounded nose contact, recollected both systems, refit every selector and repeated the follow-ups. The corrected sample had zero missed flags in 192 cart and 192 tote trajectories. Doubling integration rate from 600 to 1200 Hz changed final center by a median/p90 of 0.34/2.36 mm for carts and 0.06/0.56 mm for totes, with unchanged rail decisions in this audit. About 18% of cart candidates in the audit were still moving faster than 20 mm/s at scoring time. These repeat-after-repair results are development evidence. [Independent rail check](rail-check.json) · [Cart numerical audit](cart-audit.json) · [Tote numerical audit](tote-audit.json)

Run from this directory with the parent's pinned NumPy, Pillow and CPU PyTorch environment. No Oscar allocations are required. Local banks and weights are written under the ignored `handling_screen/data/docking/` directory.

```sh
for kind in cart tote; do
  for split in source transfer curve-source curve-transfer; do
    python collect.py "$kind" "$split"
  done
  python learn.py "$kind"
  python learn.py "$kind" --ablate
  python transfer.py "$kind"
  python audit.py "$kind"
  python material.py "$kind"
done
python independent_wheels.py
python dense.py
python handle.py
python rail_check.py
python visuals.py
```

For the external pair, download the pinned repository ZIP from GitHub into the bank as `mit-subset.zip`, then run `python real_contact.py`. The script records the input checksum in [real-contact.json](real-contact.json).
