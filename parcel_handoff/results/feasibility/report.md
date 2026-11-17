# Launch feasibility and timestep check

Six prescribed diagnostic episodes completed in 5.655 s on CPU. The original
geometry permits a retained launch, but one rim-sensitive outcome changes with
timestep. Keep the original 240 Hz solver for the frozen screen; do not switch
to 480 Hz because it produced the preferred outcome. Any adaptation claim must
be qualified by this sensitivity and supported by fresh release perturbations.

| Case | 240 Hz | 480 Hz |
|---|---|---|
| 20°, 2.101 m/s, friction .4/restitution .4 | rim interference, not retained | retained |
| 0°, 3.197 m/s, friction .4/restitution .75 | bounce-out | bounce-out |
| 20°, 2.399 m/s, friction .4/restitution .4 | perches across far rim | perches across far rim |

[Actual sequences](sequences.png) were inspected. The candidate-success launch
first strikes the near rim at .30417 s in both integrations. It tumbles into the
tray in the finer integration and ends tilted at the far edge in the coarser
integration. This is a material numerical-sensitivity finding, not proof of a
stable successful launch at 240 Hz. The other two cases show the expected
qualitative failure at both timesteps. Top-view diagnostics are retained per
case in the run directory.

Proceed with the already specified nominal screen to determine whether stable
interior action regions exist at the original timestep, rather than adjusting
geometry or solver settings to rescue this particular launch. If the screen
cannot supply successful actions across settings, apply the stop rule. No
training or shared-vs-oracle advantage is established here.
