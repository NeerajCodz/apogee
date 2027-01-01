# APOGEE Launch Tower & Orbital Staging Mission Center (`apps/launch-tower`)

Interactive 3D aerospace mission center featuring three iconic vertical-launch and recovery modes powered by `@apogee/ui` and `apogee.server`:

1. **Full Orbital Mission (`/api/staging/run`)**: Liftoff from the Orbital Launch Mount (OLM), gravity turn & Max-Q, MECO & pneumatic Stage 2 separation (with glowing vacuum engine ignition and orbital climb), 180° cold-gas RCS flip, supersonic entry burn with plasma heating, and powered booster landing with a live 6-phase mission stepper (`ASCENT → SEP → FLIP → COAST → ENTRY → LAND`).
2. **Mechazilla Catch (`/api/tower/catch`)**: 32 m steel-lattice launch & catch tower with sliding carriage and articulated hydraulic chopstick arms tracking a legless booster descending to `z = 16 m`, clamping around the lifting pins with hydraulic arrest, sparks, and live Pin Load (kN) & Arm Gap (m) telemetry.
3. **Dual-Booster Sync (`/api/dual/run`)**: Falcon-Heavy twin PBR boosters descending simultaneously onto `LZ-1` (`-14 m`) and `LZ-2` (`+14 m`) with dual volumetric Mach-diamond plumes, inter-booster separation readout, plume cross-wash coupling, and synchronized Dual Telemetry HUD.

## Build

```bash
node apps/launch-tower/build.js
```
