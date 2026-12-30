import {
  Group,
  Scene,
  Vector3
} from 'three';
import {
  V1_SPEC,
  V2_DEFAULT_SPEC,
  createLandingComplex,
  createParticleSystem,
  createPhysicsVectors,
  createRocketMesh
} from '@apogee/ui';

function place(group, pose) {
  group.position.copy(pose.position);
  group.quaternion.copy(pose.rotation);
}

export function createScene() {
  const scene = new Scene();
  const env = createLandingComplex(scene);
  const pad = env.pad;

  // Persistent rocket container so callers holding `view.rocket` stay valid across v1/v2 switches
  const rocket = new Group();
  rocket.name = 'rocket';
  scene.add(rocket);

  const particles = createParticleSystem(scene);
  const overlay = createPhysicsVectors(scene);

  let rocketRig = null;
  let currentMode = null;
  let currentMaterial = 'al_li_2195';
  let cutawayEnabled = false;
  let attachedRenderer = null;
  let lastFrameTime = null;
  let lastPos = new Vector3();
  let lastRocketVel = new Vector3();
  let lastState = null;

  function mountRocket(spec) {
    while (rocket.children.length > 0) {
      rocket.remove(rocket.children[0]);
    }
    rocketRig = createRocketMesh({ ...spec, material_preset: spec.material_preset ?? currentMaterial });
    while (rocketRig.root.children.length > 0) {
      rocket.add(rocketRig.root.children[0]);
    }
    rocketRig.root = rocket;
    rocketRig.setCutaway(cutawayEnabled);
    currentMode = spec.mode;
    currentMaterial = spec.material_preset ?? currentMaterial;
    env.setScaleMode(currentMode);
    particles.setScaleMode(currentMode);
    overlay.setScaleMode(currentMode);
  }

  mountRocket(V1_SPEC);

  const _nozzlePos = new Vector3();
  const _exhaustDir = new Vector3();
  const _windThree = new Vector3();

  function attachRenderer(renderer) {
    attachedRenderer = renderer;
    env.attachPMREM(renderer);
    if (!renderer || typeof renderer.getContext !== 'function') {
      particles.setEnabled(false);
      overlay.setSVGFallback();
    }
  }

  function setPlanet(planet) {
    env.setPlanet(planet);
    particles.setPlanet(planet);
  }

  function setEnvironmentMode(modeCfg = {}) {
    env.setEnvironmentMode(modeCfg);
    if (modeCfg.planet) particles.setPlanet(modeCfg.planet);
    if (modeCfg.padMode) particles.setPadMode(modeCfg.padMode);
  }

  function setEngineCluster(count) {
    if (rocketRig) rocketRig.setEngineCluster(count);
  }

  function setMaterialPreset(preset) {
    currentMaterial = preset;
    if (rocketRig) rocketRig.setMaterialPreset(preset);
  }

  function setCutaway(enabled) {
    cutawayEnabled = Boolean(enabled);
    if (rocketRig) rocketRig.setCutaway(cutawayEnabled);
  }

  function setOverlayOptions(options) {
    overlay.setOptions(options);
    if (typeof options?.cutaway === 'boolean') setCutaway(options.cutaway);
    if (typeof options?.particles === 'boolean') {
      const isWebGL = !attachedRenderer || typeof attachedRenderer.getContext === 'function';
      particles.setEnabled(isWebGL && options.particles);
    }
  }

  function setViewportHeight(heightPx) {
    particles.setViewportHeight(heightPx);
  }

  function setVehicleSpec(spec) {
    const mode = spec?.mode ?? (spec?.hull_length_m > 4 ? 'v2' : 'v1');
    const targetSpec = mode === 'v1'
      ? { ...V1_SPEC, ...(spec || {}), mode: 'v1' }
      : { ...V2_DEFAULT_SPEC, ...(spec || {}), mode: 'v2' };
    mountRocket(targetSpec);
  }

  function load(record) {
    place(pad, record.pad);
    const isV2 = record.schemaVersion === 2 || Boolean(record.vehicle);
    if (isV2) {
      setVehicleSpec({ ...(record.vehicle || {}), mode: 'v2' });
      setEnvironmentMode({
        planet: record.environment?.planet ?? 'earth',
        padMode: record.environment?.pad_mode ?? 'fixed'
      });
    } else if (currentMode !== 'v1') {
      setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: 'day' });
      setVehicleSpec(V1_SPEC);
      place(pad, record.pad);
    }
    particles.reset();
    overlay.setTrajectoryFromFrames(record.frames);
    lastFrameTime = null;
  }

  function show(frame, { stepParticles = false, dt = 1 / 60, appendTrail = false } = {}) {
    place(rocket, frame);
    const phys = frame.physics ?? null;
    const action = frame.action ?? null;
    const maxThrust = rocketRig.spec.max_thrust_n ?? 75000;
    const throttle = phys
      ? Math.max(0, Math.min(1, phys.thrust_n / Math.max(1, maxThrust)))
      : (action ? Math.max(0, (action[0] + 1) * 0.5) : 0);

    const gimbalRad = phys?.gimbal_rad ?? (action ? [action[1] * 0.17, action[2] * 0.17] : [0, 0]);
    const nozzleTempK = phys?.nozzle_temp_k ?? (300 + throttle * 1650);
    const hullTempK = phys?.hull_temp_k ?? 310;
    const mach = phys?.mach ?? 0;
    const dynamicPressurePa = phys?.dynamic_pressure_pa ?? 0;
    const stressRatio = phys?.stress_ratio ?? 0;
    const sloshXY = phys?.slosh_xy_m ?? null;
    const engineHealth = phys?.engine_health ?? null;
    const legDeploy = phys?.leg_deploy ?? 1.0;
    const loxFraction = phys?.lox_fraction ?? phys?.propellant_fraction ?? 0.72;
    const fuelFraction = phys?.fuel_fraction ?? phys?.propellant_fraction ?? 0.72;
    const rcsTorque = phys?.rcs_torque_body_nm ?? (action ? [0, 0, action[3] * 400] : [0, 0, 0]);
    const airDensity = phys?.air_density_kgm3 ?? 1.225;
    const gravityMag = phys?.gravity_world_mps2
      ? Math.hypot(...phys.gravity_world_mps2)
      : 9.80665;
    const timeS = frame.time ?? 0;

    if (frame.velocity) {
      lastRocketVel.copy(frame.velocity);
    } else if (lastFrameTime !== null && Math.abs(timeS - lastFrameTime) > 1e-5) {
      const fdt = timeS - lastFrameTime;
      lastRocketVel.copy(frame.position).sub(lastPos).divideScalar(fdt);
    } else {
      lastRocketVel.set(0, 0, 0);
    }
    lastPos.copy(frame.position);
    lastFrameTime = timeS;

    if (appendTrail) {
      overlay.pushTrajectoryPoint(frame.position, lastRocketVel.length());
    }

    rocketRig.updateActuators({
      gimbalRad,
      nozzleTempK,
      hullTempK,
      mach,
      dynamicPressurePa,
      stressRatio,
      legDeploy,
      loxFraction,
      fuelFraction,
      sloshXY,
      engineHealth,
      rcsTorque,
      timeS
    });

    const nozzle = rocketRig.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
    const failedNozzles = rocketRig.getFailedEngineWorldPositions();
    if (phys?.wind_world_mps) {
      const [wx, wy, wz] = phys.wind_world_mps;
      _windThree.set(wx, wz, -wy);
    } else {
      _windThree.set(2.5, 0, -1.0);
    }

    env.update({
      windThree: _windThree,
      timeS,
      exhaustPos: nozzle.position,
      throttle,
      rocketPos: frame.position,
      padPose: frame.pad ?? null
    });

    overlay.update({
      rocketGroup: rocket,
      nozzlePos: nozzle.position,
      physics: phys
    });

    lastState = {
      timeS,
      nozzlePos: nozzle.position.clone(),
      exhaustDir: nozzle.exhaustDir.clone(),
      nozzleExitRadius: nozzle.exitRadius,
      failedNozzles,
      rocketPos: frame.position.clone(),
      rocketVel: lastRocketVel.clone(),
      throttle,
      airDensity,
      windThree: _windThree.clone(),
      rcsTorque,
      padY: pad.position.y,
      padMode: env.getEnvironmentMode().padMode,
      gravityMag,
      outcome: frame.outcome ?? (frame.status === 'crashed' ? 'crashed' : null)
    };

    if (stepParticles) {
      particles.step({
        dt,
        ...lastState,
        rocketGroup: rocket,
        rcsPods: rocketRig.rcsPods
      });
    }
  }

  function stepVisuals(dt = 1 / 60) {
    if (!lastState) return;
    lastState.timeS += dt;
    env.update({
      windThree: lastState.windThree,
      timeS: lastState.timeS,
      exhaustPos: lastState.nozzlePos,
      throttle: lastState.throttle,
      rocketPos: lastState.rocketPos
    });
    particles.step({
      dt,
      ...lastState,
      rocketGroup: rocket,
      rcsPods: rocketRig.rcsPods
    });
  }

  return {
    scene,
    rocket,
    pad,
    env,
    particles,
    overlay,
    trail: overlay.trajectoryLine,
    attachRenderer,
    setPlanet,
    setEnvironmentMode,
    setEngineCluster,
    setMaterialPreset,
    setCutaway,
    setOverlayOptions,
    setViewportHeight,
    setVehicleSpec,
    getRocketRig: () => rocketRig,
    load,
    show,
    stepVisuals
  };
}
