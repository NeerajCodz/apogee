import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  MATERIAL_SPECS,
  PLANET_PRESETS,
  VEHICLE_DEFAULTS,
  createLandingComplex,
  createLiveSimulation,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  resolveAppHref,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

function renderDualSparkline(svgEl, seriesA, seriesB, colorA, colorB) {
  const W = 280;
  const H = 74;
  const pad = 6;
  if (!seriesA.length) {
    svgEl.innerHTML = '';
    return;
  }
  const makePath = (arr) => {
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const span = Math.max(1e-4, max - min);
    return arr
      .map((v, i) => {
        const x = pad + (i / Math.max(1, arr.length - 1)) * (W - pad * 2);
        const y = H - pad - ((v - min) / span) * (H - pad * 2);
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };
  const grid =
    `<line x1="0" y1="${H * 0.25}" x2="${W}" y2="${H * 0.25}" stroke="#162634" stroke-dasharray="3 3"/>` +
    `<line x1="0" y1="${H * 0.5}" x2="${W}" y2="${H * 0.5}" stroke="#162634" stroke-dasharray="3 3"/>` +
    `<line x1="0" y1="${H * 0.75}" x2="${W}" y2="${H * 0.75}" stroke="#162634" stroke-dasharray="3 3"/>`;
  const pathA = `<path d="${makePath(seriesA)}" fill="none" stroke="${colorA}" stroke-width="1.75"/>`;
  const pathB = seriesB?.length
    ? `<path d="${makePath(seriesB)}" fill="none" stroke="${colorB}" stroke-width="1.5" opacity="0.88"/>`
    : '';
  svgEl.innerHTML = grid + pathA + pathB;
}

function quatTiltDeg(qWxyz) {
  const [w, x, y, z] = qWxyz;
  // Z component of body +Z axis rotated by q: 1 - 2*(x^2 + y^2)
  const upZ = THREE.MathUtils.clamp(1 - 2 * (x * x + y * y), -1, 1);
  return THREE.MathUtils.radToDeg(Math.acos(upZ));
}

async function boot() {
  configureAppSwitcher();

  const el = {
    viewport: document.getElementById('viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    outcomeChip: document.getElementById('outcome-chip'),
    btnPlay: document.getElementById('btn-play'),
    btnReset: document.getElementById('btn-reset'),
    btnRollout: document.getElementById('btn-rollout'),
    btnExport: document.getElementById('btn-export'),
    btnImport: document.getElementById('btn-import'),
    fileInput: document.getElementById('file-input'),
    planetSelect: document.getElementById('planet-select'),
    materialSelect: document.getElementById('material-select'),
    slGravity: document.getElementById('sl-gravity'),
    slWind: document.getElementById('sl-wind'),
    slWindDir: document.getElementById('sl-wind-dir'),
    slTurb: document.getElementById('sl-turb'),
    slFuel: document.getElementById('sl-fuel'),
    slAlt: document.getElementById('sl-alt'),
    slOffset: document.getElementById('sl-offset'),
    slTilt: document.getElementById('sl-tilt'),
    valGravity: document.getElementById('val-gravity'),
    valWind: document.getElementById('val-wind'),
    valWindDir: document.getElementById('val-wind-dir'),
    valTurb: document.getElementById('val-turb'),
    valFuel: document.getElementById('val-fuel'),
    valAlt: document.getElementById('val-alt'),
    valOffset: document.getElementById('val-offset'),
    valTilt: document.getElementById('val-tilt'),
    chkCutaway: document.getElementById('chk-cutaway'),
    chkVectors: document.getElementById('chk-vectors'),
    chkParticles: document.getElementById('chk-particles'),
    chkTrail: document.getElementById('chk-trail'),
    camLabel: document.getElementById('cam-label'),
    manualHud: document.getElementById('manual-hud'),
    barThrottle: document.getElementById('bar-throttle'),
    lblThrottle: document.getElementById('lbl-throttle'),
    lblGimbal: document.getElementById('lbl-gimbal'),
    hudTime: document.getElementById('hud-time'),
    hudPhase: document.getElementById('hud-phase'),
    hudFps: document.getElementById('hud-fps'),
    hudAlt: document.getElementById('hud-alt'),
    hudVz: document.getElementById('hud-vz'),
    hudVxy: document.getElementById('hud-vxy'),
    hudTilt: document.getElementById('hud-tilt'),
    matChip: document.getElementById('mat-chip'),
    tMass: document.getElementById('t-mass'),
    tFuel: document.getElementById('t-fuel'),
    tCom: document.getElementById('t-com'),
    tCop: document.getElementById('t-cop'),
    tThrust: document.getElementById('t-thrust'),
    tTemp: document.getElementById('t-temp'),
    tQ: document.getElementById('t-q'),
    tDist: document.getElementById('t-dist'),
    tBurn: document.getElementById('t-burn'),
    barLox: document.getElementById('bar-lox'),
    lblLox: document.getElementById('lbl-lox'),
    barRp1: document.getElementById('bar-rp1'),
    lblRp1: document.getElementById('lbl-rp1'),
    sparkAlt: document.getElementById('spark-alt'),
    sparkCtrl: document.getElementById('spark-ctrl'),
    sparkMass: document.getElementById('spark-mass'),
    scrubber: document.getElementById('scrubber'),
    scrubSource: document.getElementById('scrub-source'),
    scrubFrame: document.getElementById('scrub-frame'),
    simSpeed: document.getElementById('sim-speed'),
    toast: document.getElementById('toast'),
  };

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { el.toast.hidden = true; }, 3200);
  }

  // Three.js WebGL2 Renderer & Reusable @apogee/ui 3D Scene
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, 1, 0.2, 5500);
  camera.position.set(36, 26, 40);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  el.viewport.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 14, 0);

  const env = createLandingComplex(scene);
  env.attachPMREM(renderer);
  env.setScaleMode('v2');

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  scene.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: true, forces: true, trajectory: true });

  // Detect live MuJoCo / RL backend server
  let serverOnline = false;
  let sessionId = null;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok) {
      const data = await res.json();
      if (data?.ok) {
        serverOnline = true;
        el.backendBadge.classList.remove('offline');
        el.backendBadge.classList.add('online');
        el.backendLabel.textContent = `MuJoCo Server v${data.version ?? '2.0'}`;
      }
    }
  } catch {
    // Standalone @apogee/ui 6-DOF engine active
  }

  const liveSim = createLiveSimulation();
  let mode = 'autopilot';
  let cameraPreset = 'chase';
  let running = true;
  let samples = [];
  let replayIdx = 0;
  let steppingServer = false;
  let prevPos = null;
  let prevTime = 0;

  function snapOrbitCamera(posThree) {
    const alt = Math.max(20, posThree?.y ?? 65);
    const fovRad = THREE.MathUtils.degToRad(camera.fov);
    const dist = Math.max(46, (alt + 24) / (2 * Math.tan(fovRad / 2)));
    controls.target.set((posThree?.x ?? 0) * 0.4, alt * 0.46, (posThree?.z ?? 0) * 0.4);
    camera.position.set(controls.target.x + dist * 0.68, alt * 0.56, controls.target.z + dist * 0.74);
  }

  function snapChaseCamera(posThree) {
    controls.target.copy(posThree).add(new THREE.Vector3(0, -1.2, 0));
    camera.position.copy(posThree).add(new THREE.Vector3(16, 4.5, 19));
  }

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  const _windThree = new THREE.Vector3();
  const _velThree = new THREE.Vector3();

  // Manual Keyboard Controls
  const keys = new Set();
  const manualState = { throttle: 0.56 };
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target?.tagName)) return;
    keys.add(e.code);
    if (e.code === 'Space') {
      e.preventDefault();
      running = !running;
      el.btnPlay.textContent = running ? 'Pause' : 'Resume';
    } else if (e.code === 'KeyR') {
      resetSimulation();
    }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));

  function readConfig() {
    const planet = el.planetSelect.value === 'custom' ? 'earth' : el.planetSelect.value;
    const alt = parseFloat(el.slAlt.value);
    const offX = parseFloat(el.slOffset.value);
    return {
      planet,
      gravity_mps2: parseFloat(el.slGravity.value),
      material_preset: el.materialSelect.value,
      propellant_fraction: parseFloat(el.slFuel.value) / 100,
      wind_speed_mps: parseFloat(el.slWind.value),
      wind_dir_deg: parseFloat(el.slWindDir.value),
      turbulence: parseFloat(el.slTurb.value) / 100,
      initial_pos_m: [offX, -offX * 0.35, alt],
      initial_vel_mps: [-offX * 0.2, offX * 0.08, -13.5],
      initial_tilt_deg: parseFloat(el.slTilt.value),
      seed: 42,
      policy: mode,
    };
  }

  function normalizeSample(raw) {
    const p = raw.physics ?? {};
    const thr01 = raw.action ? THREE.MathUtils.clamp((raw.action[0] + 1) * 0.5, 0, 1) : 0;
    const maxThrust = MATERIAL_SPECS[el.materialSelect.value]?.max_thrust_n ?? 75000;
    return {
      time_s: raw.time_s ?? 0,
      rocket: {
        position_m: raw.rocket?.position_m ?? [0, 0, 20],
        orientation_wxyz: raw.rocket?.orientation_wxyz ?? [1, 0, 0, 0],
      },
      action: raw.action ?? null,
      outcome: raw.outcome ?? null,
      physics: {
        mass_kg: p.mass_kg ?? 2600,
        propellant_kg: p.propellant_kg ?? 900,
        propellant_fraction: p.propellant_fraction ?? p.fuel_fraction ?? 0.5,
        lox_fraction: p.lox_fraction ?? p.propellant_fraction ?? 0.5,
        fuel_fraction: p.fuel_fraction ?? p.propellant_fraction ?? 0.5,
        com_body_m: p.com_body_m ?? [0, 0, -0.3],
        cop_body_m: p.cop_body_m ?? [0, 0, 1.65],
        thrust_n: p.thrust_n ?? thr01 * maxThrust,
        thrust_vector_world_n: p.thrust_vector_world_n ?? [0, 0, thr01 * maxThrust],
        gimbal_rad: p.gimbal_rad ?? [(raw.action?.[1] ?? 0) * 0.17, (raw.action?.[2] ?? 0) * 0.17],
        rcs_torque_body_nm: p.rcs_torque_body_nm ?? [0, 0, 0],
        wind_world_mps: p.wind_world_mps ?? [0, 0, 0],
        drag_world_n: p.drag_world_n ?? [0, 0, 0],
        gravity_world_mps2: p.gravity_world_mps2 ?? [0, 0, -parseFloat(el.slGravity.value)],
        dynamic_pressure_pa: p.dynamic_pressure_pa ?? 0,
        air_density_kgm3: p.air_density_kgm3 ?? (PLANET_PRESETS[el.planetSelect.value]?.rho0 ?? 1.225),
        nozzle_temp_k: p.nozzle_temp_k ?? 320 + thr01 * 1800,
        leg_deploy: p.leg_deploy ?? ((raw.rocket?.position_m?.[2] ?? 50) < 28 ? 1 : 0),
      },
    };
  }

  async function resetSimulation() {
    const cfg = readConfig();
    samples = [];
    replayIdx = 0;
    prevPos = null;
    prevTime = 0;
    particles.reset();
    vectors.clearTrajectory();

    env.setPlanet(cfg.planet);
    particles.setPlanet(cfg.planet);
    rocket.setMaterialPreset(cfg.material_preset);
    el.matChip.textContent = (MATERIAL_SPECS[cfg.material_preset]?.label ?? cfg.material_preset).toUpperCase();
    manualState.throttle = 0.56;

    const init = liveSim.reset(cfg);
    samples.push(normalizeSample(init.sample));
    if (!serverOnline && mode !== 'replay') {
      // Prime 2 ticks so engine ignition, thrust vector & sparklines are alive immediately
      for (let k = 0; k < 2; k++) {
        const stepped = liveSim.step(0.025, mode === 'manual' ? 'autopilot' : mode);
        samples.push(normalizeSample(stepped.sample));
      }
    }
    el.scrubSource.textContent = serverOnline ? 'MuJoCo Live Session' : '@apogee/ui 6-DOF Engine';

    if (serverOnline && mode !== 'replay') {
      try {
        const res = await fetch('/api/sim/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(cfg),
        });
        if (res.ok) {
          const data = await res.json();
          sessionId = data.session_id ?? null;
          if (data.sample) samples = [normalizeSample(data.sample)];
        }
      } catch {
        sessionId = null;
      }
    }

    running = true;
    el.btnPlay.textContent = 'Pause';
    const latest = samples[samples.length - 1];
    applySampleToScene(latest, 0.016, true);
    updateSparklines();
    const [sx, sy, sz] = latest.rocket.position_m;
    const p0 = new THREE.Vector3(sx, sz, -sy);
    if (cameraPreset === 'chase') snapChaseCamera(p0);
    else if (cameraPreset === 'orbit') snapOrbitCamera(p0);
  }

  function applySampleToScene(sample, dt, isReset = false) {
    if (!sample) return;
    const [x, y, z] = sample.rocket.position_m;
    const [w, i, j, k] = sample.rocket.orientation_wxyz;

    // Physics Z-up -> Three.js Y-up
    const posThree = new THREE.Vector3(x, z, -y);
    const quatThree = new THREE.Quaternion(i, k, -j, w).normalize();

    rocket.root.position.copy(posThree);
    rocket.root.quaternion.copy(quatThree);

    const p = sample.physics;
    const maxThrust = MATERIAL_SPECS[el.materialSelect.value]?.max_thrust_n ?? 75000;
    const throttle01 = THREE.MathUtils.clamp((p.thrust_n ?? 0) / maxThrust, 0, 1);

    rocket.updateActuators({
      gimbalRad: p.gimbal_rad,
      nozzleTempK: p.nozzle_temp_k,
      legDeploy: p.leg_deploy,
      loxFraction: p.lox_fraction,
      fuelFraction: p.fuel_fraction,
      rcsTorque: p.rcs_torque_body_nm,
      timeS: sample.time_s,
    });

    const nozzle = rocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
    const ww = p.wind_world_mps ?? [0, 0, 0];
    _windThree.set(ww[0], ww[2], -ww[1]);

    // Estimate velocity for HUD & particle inheritance
    let vx = 0, vy = 0, vz = 0;
    if (prevPos && sample.time_s > prevTime + 1e-4) {
      const idt = 1 / (sample.time_s - prevTime);
      vx = (x - prevPos[0]) * idt;
      vy = (y - prevPos[1]) * idt;
      vz = (z - prevPos[2]) * idt;
    } else if (!serverOnline && mode !== 'replay') {
      const st = liveSim.getState();
      if (st?.vel) [vx, vy, vz] = st.vel;
    }
    _velThree.set(vx, vz, -vy);
    const speedMag = Math.hypot(vx, vy, vz);
    prevPos = [x, y, z];
    prevTime = sample.time_s;

    env.update({
      windThree: _windThree,
      timeS: sample.time_s,
      exhaustPos: nozzle.position,
      throttle: throttle01,
      rocketPos: posThree,
    });

    particles.step({
      dt,
      timeS: sample.time_s,
      nozzlePos: nozzle.position,
      exhaustDir: nozzle.exhaustDir,
      nozzleExitRadius: nozzle.exitRadius,
      rocketPos: posThree,
      rocketVel: _velThree,
      rocketGroup: rocket.root,
      rcsPods: rocket.rcsPods,
      throttle: throttle01,
      airDensity: p.air_density_kgm3,
      windThree: _windThree,
      rcsTorque: p.rcs_torque_body_nm,
      padY: 0,
      gravityMag: Math.abs(p.gravity_world_mps2?.[2] ?? 9.81),
      outcome: sample.outcome,
    });

    vectors.update({ rocketGroup: rocket.root, nozzlePos: nozzle.position, physics: p });
    if (!isReset && mode !== 'replay') {
      vectors.pushTrajectoryPoint(posThree, speedMag);
    }

    // Camera Presets
    if (cameraPreset === 'chase') {
      const desired = posThree.clone().add(new THREE.Vector3(16, 4.5, 19));
      camera.position.lerp(desired, 0.1);
      controls.target.lerp(posThree.clone().add(new THREE.Vector3(0, -1.2, 0)), 0.18);
    } else if (cameraPreset === 'pad') {
      camera.position.lerp(new THREE.Vector3(22, 3.2, 22), 0.1);
      controls.target.lerp(posThree, 0.18);
    } else if (cameraPreset === 'engine') {
      const desired = nozzle.position.clone().add(new THREE.Vector3(7.2, 1.4, 7.2));
      camera.position.lerp(desired, 0.14);
      controls.target.lerp(nozzle.position, 0.2);
    }

    // HUD & Engineering Telemetry
    const agl = Math.max(0, z + VEHICLE_DEFAULTS.foot_z_m);
    const tiltDeg = quatTiltDeg(sample.rocket.orientation_wxyz);
    el.hudTime.textContent = `T+ ${sample.time_s.toFixed(2).padStart(5, '0')} s`;
    el.hudAlt.textContent = `${agl.toFixed(1)} m`;
    el.hudVz.textContent = `${vz.toFixed(2)} m/s`;
    el.hudVxy.textContent = `${Math.hypot(vx, vy).toFixed(2)} m/s`;
    el.hudTilt.textContent = `${tiltDeg.toFixed(1)}°`;
    el.hudPhase.textContent = sample.outcome
      ? sample.outcome.replace('_', ' ').toUpperCase()
      : agl < 22 ? 'TERMINAL LANDING BURN' : 'POWERED DESCENT';

    el.outcomeChip.className = 'outcome-chip ' + (sample.outcome === 'landed' ? 'landed' : sample.outcome === 'crashed' ? 'crashed' : 'nominal');
    el.outcomeChip.textContent = sample.outcome ? sample.outcome.toUpperCase() : mode.toUpperCase();

    const thrPct = Math.round(throttle01 * 100);
    el.barThrottle.style.width = `${thrPct}%`;
    el.lblThrottle.textContent = `${thrPct}%`;
    el.lblGimbal.textContent = `${THREE.MathUtils.radToDeg(p.gimbal_rad?.[0] ?? 0).toFixed(1)}° / ${THREE.MathUtils.radToDeg(p.gimbal_rad?.[1] ?? 0).toFixed(1)}°`;

    el.tMass.textContent = `${Math.round(p.mass_kg).toLocaleString()} kg`;
    const fuelPct = Math.round((p.propellant_fraction ?? 0) * 100);
    el.tFuel.textContent = `${((p.propellant_fraction ?? 0) * 100).toFixed(1)} %`;
    el.tCom.textContent = `${(p.com_body_m?.[2] ?? 0).toFixed(2)} m`;
    el.tCop.textContent = `${(p.cop_body_m?.[2] ?? 1.65).toFixed(2)} m`;
    el.tThrust.textContent = `${((p.thrust_n ?? 0) / 1000).toFixed(1)} kN`;
    el.tTemp.textContent = `${Math.round(p.nozzle_temp_k ?? 310).toLocaleString()} K`;
    el.tQ.textContent = `${((p.dynamic_pressure_pa ?? 0) / 1000).toFixed(2)} kPa`;
    el.tDist.textContent = `${Math.hypot(x, y).toFixed(2)} m`;
    el.tBurn.textContent = `${((p.thrust_n ?? 0) / (290 * 9.80665)).toFixed(1)} kg/s`;

    el.barLox.style.width = `${fuelPct}%`;
    el.lblLox.textContent = `${fuelPct}%`;
    el.barRp1.style.width = `${fuelPct}%`;
    el.lblRp1.textContent = `${fuelPct}%`;

    const total = Math.max(1, samples.length - 1);
    const activeIdx = mode === 'replay' ? replayIdx : samples.length - 1;
    el.scrubber.value = String(Math.round((activeIdx / total) * 1000));
    el.scrubFrame.textContent = `${activeIdx + 1} / ${samples.length} samples`;
  }

  function updateSparklines() {
    const win = samples.slice(-140);
    const maxThrust = MATERIAL_SPECS[el.materialSelect.value]?.max_thrust_n ?? 75000;
    renderDualSparkline(
      el.sparkAlt,
      win.map((s) => Math.max(0, s.rocket.position_m[2] + VEHICLE_DEFAULTS.foot_z_m)),
      win.map((s) => (s.physics.thrust_n ?? 0) / 1000),
      '#3fdcc5',
      '#ff8a4c',
    );
    renderDualSparkline(
      el.sparkCtrl,
      win.map((s) => ((s.physics.thrust_n ?? 0) / maxThrust) * 100),
      win.map((s) => quatTiltDeg(s.rocket.orientation_wxyz)),
      '#ff8a4c',
      '#3dd68c',
    );
    renderDualSparkline(
      el.sparkMass,
      win.map((s) => (s.physics.mass_kg ?? 0) / 1000),
      win.map((s) => s.physics.com_body_m?.[2] ?? 0),
      '#9e8cff',
      '#3fdcc5',
    );
  }

  // UI Event Bindings
  document.querySelectorAll('.seg-btn[data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      mode = btn.dataset.mode;
      el.manualHud.hidden = mode !== 'manual';
      el.manualHud.classList.toggle('active-mode', mode === 'manual');
      if (mode !== 'replay') {
        resetSimulation();
      } else {
        replayIdx = 0;
        running = true;
      }
    });
  });

  document.querySelectorAll('.cam-btn[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      cameraPreset = btn.dataset.cam;
      el.camLabel.textContent = btn.textContent.toUpperCase();
      if (cameraPreset === 'orbit') {
        snapOrbitCamera(rocket.root.position);
      } else if (cameraPreset === 'chase') {
        snapChaseCamera(rocket.root.position);
      }
    });
  });

  el.btnPlay.addEventListener('click', () => {
    if (liveSim.getState()?.done && mode !== 'replay') {
      resetSimulation();
      return;
    }
    running = !running;
    el.btnPlay.textContent = running ? 'Pause' : 'Resume';
  });

  el.btnReset.addEventListener('click', () => resetSimulation());

  el.btnRollout.addEventListener('click', async () => {
    const cfg = readConfig();
    if (serverOnline) {
      try {
        const res = await fetch('/api/sim/rollout', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...cfg, max_seconds: 40 }),
        });
        if (res.ok) {
          const rec = await res.json();
          if (Array.isArray(rec.samples) && rec.samples.length) {
            loadReplaySamples(rec.samples.map(normalizeSample), 'MuJoCo Full Rollout');
            return;
          }
        }
      } catch { /* fallback below */ }
    }
    const tmp = createLiveSimulation(cfg);
    const out = [normalizeSample(tmp.reset(cfg).sample)];
    for (let i = 0; i < 900; i++) {
      const r = tmp.step(0.05, mode === 'manual' ? 'autopilot' : mode);
      out.push(normalizeSample(r.sample));
      if (r.done) break;
    }
    loadReplaySamples(out, '@apogee/ui 6-DOF Rollout');
  });

  function loadReplaySamples(list, label) {
    samples = list;
    mode = 'replay';
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === 'replay'));
    replayIdx = 0;
    running = true;
    el.btnPlay.textContent = 'Pause';
    el.scrubSource.textContent = label;
    vectors.setTrajectoryFromFrames(
      samples.map((s) => ({
        time: s.time_s,
        position: new THREE.Vector3(s.rocket.position_m[0], s.rocket.position_m[2], -s.rocket.position_m[1]),
      })),
    );
    showToast(`${label}: ${samples.length} frames · ${(samples.at(-1)?.outcome ?? 'complete').toUpperCase()}`);
  }

  el.planetSelect.addEventListener('change', () => {
    const p = PLANET_PRESETS[el.planetSelect.value];
    if (p) {
      el.slGravity.value = String(p.g0.toFixed(2));
      el.valGravity.textContent = `${p.g0.toFixed(2)} m/s²`;
    }
    resetSimulation();
  });

  el.materialSelect.addEventListener('change', () => resetSimulation());

  const sliderBindings = [
    [el.slGravity, el.valGravity, (v) => `${Number(v).toFixed(2)} m/s²`],
    [el.slWind, el.valWind, (v) => `${Number(v).toFixed(1)} m/s`],
    [el.slWindDir, el.valWindDir, (v) => `${String(Math.round(v)).padStart(3, '0')}°`],
    [el.slTurb, el.valTurb, (v) => `${Math.round(v)}%`],
    [el.slFuel, el.valFuel, (v) => `${Math.round(v)}%`],
    [el.slAlt, el.valAlt, (v) => `${Math.round(v)} m`],
    [el.slOffset, el.valOffset, (v) => `${Math.round(v)} m`],
    [el.slTilt, el.valTilt, (v) => `${Math.round(v)}°`],
  ];
  for (const [input, output, fmt] of sliderBindings) {
    input.addEventListener('input', () => { output.textContent = fmt(input.value); });
    input.addEventListener('change', () => resetSimulation());
  }

  el.chkCutaway.addEventListener('change', () => rocket.setCutaway(el.chkCutaway.checked));
  el.chkVectors.addEventListener('change', () => vectors.setOptions({ comCop: el.chkVectors.checked, forces: el.chkVectors.checked }));
  el.chkParticles.addEventListener('change', () => particles.setEnabled(el.chkParticles.checked));
  el.chkTrail.addEventListener('change', () => vectors.setOptions({ trajectory: el.chkTrail.checked }));

  el.scrubber.addEventListener('input', () => {
    if (!samples.length) return;
    mode = 'replay';
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === 'replay'));
    replayIdx = Math.min(samples.length - 1, Math.round((Number(el.scrubber.value) / 1000) * (samples.length - 1)));
    running = false;
    el.btnPlay.textContent = 'Play';
    applySampleToScene(samples[replayIdx], 0.016);
  });

  el.btnExport.addEventListener('click', () => {
    const payload = liveSim.exportRecordingV2();
    if (samples.length) payload.samples = samples;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-telemetry-v2-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported ${payload.samples.length} samples to Telemetry v2 JSON`);
  });

  el.btnImport.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', async () => {
    const file = el.fileInput.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data.samples) || !data.samples.length) {
        throw new Error('JSON must contain a non-empty samples array');
      }
      loadReplaySamples(data.samples.map(normalizeSample), `Imported: ${file.name}`);
    } catch (err) {
      showToast(`Import failed: ${err.message}`);
    } finally {
      el.fileInput.value = '';
    }
  });

  const resize = () => {
    const w = el.viewport.clientWidth || 800;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    particles.setViewportHeight(h);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  await resetSimulation();

  let lastTs = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let sparkTick = 0;
  let simAccum = 0;

  async function stepServerIfReady(action) {
    if (!serverOnline || !sessionId || steppingServer) return;
    steppingServer = true;
    try {
      const res = await fetch('/api/sim/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          steps: 2,
          policy: mode,
          manual_action: mode === 'manual' ? action : undefined,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.samples) && data.samples.length) {
          for (const s of data.samples) samples.push(normalizeSample(s));
          if (data.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
          }
        }
      }
    } catch {
      sessionId = null;
    } finally {
      steppingServer = false;
    }
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const rawDt = Math.min(0.05, (now - lastTs) / 1000);
    lastTs = now;
    const speed = parseFloat(el.simSpeed.value) || 1;

    fpsAccum += rawDt;
    fpsFrames++;
    if (fpsAccum >= 0.5) {
      el.hudFps.textContent = `${Math.round(fpsFrames / fpsAccum)} FPS`;
      fpsAccum = 0;
      fpsFrames = 0;
    }

    if (running) {
      if (mode === 'replay') {
        if (samples.length > 1) {
          replayIdx = (replayIdx + Math.max(1, Math.round(speed))) % samples.length;
          applySampleToScene(samples[replayIdx], rawDt);
        }
      } else {
        let manualAction = null;
        if (mode === 'manual') {
          if (keys.has('ShiftLeft') || keys.has('ShiftRight')) manualState.throttle = Math.min(1, manualState.throttle + rawDt * 0.7);
          if (keys.has('ControlLeft') || keys.has('ControlRight')) manualState.throttle = Math.max(0, manualState.throttle - rawDt * 0.7);
          const pitch = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
          const yaw = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
          const roll = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
          manualAction = [manualState.throttle * 2 - 1, pitch * 0.75, yaw * 0.75, roll * 0.8];
        }

        if (serverOnline && sessionId) {
          stepServerIfReady(manualAction);
          applySampleToScene(samples[samples.length - 1], rawDt);
        } else if (!liveSim.getState()?.done) {
          simAccum += rawDt * speed;
          const fixedDt = 0.025;
          let latest = samples[samples.length - 1];
          while (simAccum >= fixedDt && !liveSim.getState()?.done) {
            simAccum -= fixedDt;
            const res = liveSim.step(fixedDt, mode, manualAction);
            latest = normalizeSample(res.sample);
            samples.push(latest);
            if (samples.length > 2400) samples.shift();
          }
          applySampleToScene(latest, rawDt);
          if (liveSim.getState()?.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
            showToast(`Flight terminated: ${(liveSim.getState().outcome ?? 'done').toUpperCase()}`);
          }
        }
      }
      if (++sparkTick % 4 === 0) updateSparklines();
    }

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(frame);
}

boot();
