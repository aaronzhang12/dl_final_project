# CPU cable-tip pilot protocol

This pilot implements CABLE_TIP_CONTROL_HANDOFF.md. It preserves all earlier
experiments. No neural training or learning-dataset generation in this execution.
No Oscar budget is requested or consumed. MuJoCo physics runs on the local CPU;
macOS offscreen OpenGL is used only for RGB rendering.

Twenty equal cylindrical links total .85 m and .085 kg, diameter .006 m. The first
link is rigidly clamped to a horizontal slider hand; 19 y-axis hinges enforce the
x-z plane. Hinge spring reference .0024 N m/rad, damping .00008 N m s/rad, each
multiplied independently by .5/1/2. Rest angles are zero. These are effective
joint parameters, not identified real material properties. No self-collision or
external contacts are modeled; no target collision bodies exist. The tip site
is at the distal face center of the final cylinder, not its body center.

The hand uses a physical slide DOF and position servo (kp=20000 N/m, kv=120 N s/m)
with analytic-command velocity feed-forward damping compensation. It is not
teleported at every timestep. Reject tracking error >5 mm or nonplanarity. All
links and observations have fixed appearance independent of parameters.

Setup: nine nominal actions on the reference cable, before inspecting parameter-
dependent winners. Check broad target reachability and actual hit/near-miss
replays. Then 18 probe/decay episodes across the nine configurations, fixed wiggle
and independent ±3° first-free-hinge placement perturbations; decay starts at +3°.
The exactly vertical hang is a gravitational equilibrium. Perturbed starts add a
small bend at the first free hinge with zero velocity; they are not separately
settled equilibria. All methods use the same matched task-start distribution.

Development: exactly 243 rollouts (9 configurations × 9 actions × 3 paired starts).
Target coordinates, radii .025/.05/.075 m, score window [.30,1.30] s and action
family are fixed before parameter comparisons. A seed-18112026 table gives ±3°
initial first-free-hinge angles and speed calibration [.98,1.02]. Speed calibration
scales time within BOTH command phases, each anchored at its own fixed start
(0 or .30 s), preserving identical action prefixes through decision. Nominal
commands finish by .85 s; slow calibration can finish by .8613 s.

Select the shared action per goal by mean development distance over cables and
replicates; select configuration-aware actions by mean development distance per
cable and goal. Ties use fixed action-list order. No selection from fresh labels.
Numerical audit: 27 rollouts at .001 s (all nine actions, low/low, reference, high/high
configurations at development repeat 0). Compare distances and rankings against
.002 s. No solver adjustment to improve the advantage.

Confirmation: three NEW paired perturbations for every cable and goal. Execute
shared and configuration-aware choices; deduplicate identical action/cable/start
rollouts across goals or strategies, up to 162 executions. Each saved trace is
scored for all goals, but method credit uses only its preselected action. Record
reuse explicitly. Probe noise is independent from task starts; there are no
filenames/seeds/numeric coefficient inputs to an encoder.

Decision: require attainable goals and useful different actions across multiple
cables, repeatable fresh-distance improvement at multiple goals, and an effect
meaningful relative to 5 cm radius and numerical variation. Around 2.5 cm mean
gain is the planning benchmark. Report hit rates at all three frozen radii.
Stop if a shared action solves almost all, most configurations lack feasible
candidates, or apparent benefit is concentrated in one cable/goal or unstable.
A positive pilot supports a separate learning study, not a learned-benefit claim.

Reservations precede execution; failures remain counted and require diagnosis.
No automatic retries or budget expansion. Stage/global locks and hashes prevent
duplicate execution and source/config changes on resume. Raw RGB and traces are
separate; overlays are diagnostic only. No claim of probe time savings until reset
and inference costs are measured. The optional IRP check is skipped: no existing
local dataset installation was found, and the local pilot can proceed independently.
