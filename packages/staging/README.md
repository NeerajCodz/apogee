# `apogee-staging`

Full 6-phase orbital launch and reusable first-stage booster recovery mission engine for **APOGEE**.

## Mission Phases

1. **`ascent`** — Vertical pad liftoff, pitch-over gravity turn, and Max-Q throttle bucket through the lower atmosphere.
2. **`stage_sep`** — Main Engine Cutoff (MECO), exact momentum-conserving pneumatic pusher Stage 2 separation ($m_1 \Delta \mathbf{v}_1 + m_2 \Delta \mathbf{v}_2 = \mathbf{0}$), and Stage 2 vacuum engine ignition climbing toward orbital apogee.
3. **`flip_boostback`** — 180° cold-gas RCS pitch-over flip and boostback targeting burn (RTLS, offshore droneship, or catch-tower recovery).
4. **`coast`** — Exo-atmospheric ballistic coast over booster apogee with retrograde attitude alignment.
5. **`entry_burn`** — Supersonic retropropulsion entry burn with real Sutton-Graves aerodynamic convective heating and Stefan-Boltzmann radiative cooling.
6. **`landing_burn`** — Grid-fin aerodynamic glide and closed-loop TVC powered landing burn onto the target pad, droneship, or catch tower.
7. **`landed`** — Post-touchdown engine cutoff and settling.

## Usage

```python
from apogee_staging import FullMissionConfig, run_full_mission

recording = run_full_mission(
    FullMissionConfig(
        planet="earth",
        material_preset="steel_304l",
        propellant_type="methalox",
        engine_cluster="9_engine_octaweb",
        target_mode="rtls",
        wind_speed_mps=4.0,
        seed=42,
    )
)
print(recording["summary"])
```
