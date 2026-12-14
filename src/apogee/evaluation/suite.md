# APOGEE held-out grid v1

From the project root, print the full versioned JSON manifest with
`python -m apogee.evaluation.scenarios`. The grid follows the order of
[the reward ablation protocol](../../../docs/reward-ablations.md).
Selecting these starts alone does not reproduce all of that study's settings.

| Quantity | Fixed values |
| --- | --- |
| Horizontal position, m | x and y independently in −1, 0, 1 |
| Height of centre of mass, m | 2.5, 4.5 |
| Vertical velocity, m/s | −1, 0 |
| Attitude, spin, horizontal velocity | Upright, no rotation, no drift |
| Reset seeds and IDs | 9000–9035 and `eval-9000` through `eval-9035` |

Enumerate the product in x, y, z, vertical velocity order, varying vertical
velocity fastest. The 4 center starts require no horizontal correction. The
16 edge and 16 corner starts begin on and beyond the default success radius
respectively. These geometry labels do not predict measured difficulty.
Keep all 36 tuples and reset seeds out of training, tuning and model selection.
The immutable suite uses no RNG. Always reset a separate evaluation environment
using both the specified seed and the exact initial state. A seed alone cannot
reproduce the grid. A change to the list or order requires a new suite ID.

## Interpreting measurements

`metrics.episode_metrics` takes the authoritative outcome, duration in seconds,
integrated control effort, terminal observation and optional first contact.
Pass a 13-value finite SI state with a unit wxyz quaternion as specified in
[the contract](../../../docs/task-contract.md). Record first contact at the
physics substep where the simulator detects contact, including crashes. A
missing contact is JSON null. A later settled pose cannot stand in for impact.
Horizontal offset means distance from the pad centre in XY. Speed and spin
are 3D magnitudes. Tilt is measured from world +Z. Integrate the sum of
squared throttle fraction and squared normalized torque commands over actual
step durations. The result has units of seconds and measures command effort.
It does not estimate propellant mass.

Only `landed` counts as success. All four outcome fractions use all episodes.
Contact means use only episodes with contact, with a separate count. Sample
SD across binary outcomes describes variation across the selected starts and
is null for one start. This fixed panel cannot estimate training uncertainty
or generalization to unseen starts. Use the [learning curve analysis](../../../docs/evaluation-curves.md)
for comparisons across independent training seeds.
An empty suite, unknown outcome, malformed state or invalid elapsed time
is an error. Run `python -m pytest -q tests/evaluation/test_suite.py`.
