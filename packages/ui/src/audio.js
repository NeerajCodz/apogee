// Procedural Web Audio API Rocket Sound Engine (Zero external audio assets)
// Synthesizes supersonic rocket roar + crackle, nitrogen RCS hiss, aerodynamic wind rush,
// hydraulic leg deployment clunk, engine-out fault pop, touchdown thud, and crash boom.

function getAudioContextCtor() {
  if (typeof window === 'undefined') return null;
  return window.AudioContext || window.webkitAudioContext || null;
}

function createNoiseBuffer(ctx, durationSec, mode = 'white') {
  const sampleRate = ctx.sampleRate;
  const length = Math.max(1, Math.floor(sampleRate * durationSec));
  const buffer = ctx.createBuffer(1, length, sampleRate);
  const data = buffer.getChannelData(0);

  if (mode === 'brown') {
    let last = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      last = (last + 0.045 * white) / 1.045;
      data[i] = Math.max(-1, Math.min(1, last * 3.4));
    }
  } else if (mode === 'pink') {
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < length; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      data[i] = Math.max(-1, Math.min(1, (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11));
      b6 = w * 0.115926;
    }
  } else if (mode === 'crackle') {
    for (let i = 0; i < length; i++) {
      const r = Math.random();
      if (r > 0.986) {
        data[i] = (Math.random() * 2 - 1) * 0.95;
      } else if (r > 0.94) {
        data[i] = (Math.random() * 2 - 1) * 0.32;
      } else {
        data[i] = (Math.random() * 2 - 1) * 0.04;
      }
    }
  } else {
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
  }

  return buffer;
}

export function createRocketAudio({ masterVolume = 0.72 } = {}) {
  let ctx = null;
  let enabled = false;
  let volume = Math.max(0, Math.min(1, masterVolume));
  let nodes = null;

  // Event edge-detection state
  let prevLegDeploy = 1.0;
  let prevGrounded = false;
  let prevOutcome = null;

  function ensureGraph() {
    if (nodes) return true;
    const AudioCtx = getAudioContextCtor();
    if (!AudioCtx) return false;

    try {
      ctx = new AudioCtx();
    } catch {
      return false;
    }

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0.0;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -10;
    compressor.knee.value = 18;
    compressor.ratio.value = 6;
    compressor.attack.value = 0.006;
    compressor.release.value = 0.15;

    masterGain.connect(compressor);
    compressor.connect(ctx.destination);

    const brownBuf = createNoiseBuffer(ctx, 2.5, 'brown');
    const pinkBuf = createNoiseBuffer(ctx, 2.5, 'pink');
    const crackleBuf = createNoiseBuffer(ctx, 2.0, 'crackle');
    const whiteBuf = createNoiseBuffer(ctx, 1.8, 'white');

    const makeLoop = (buf) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.start();
      return src;
    };

    // 1. Deep Sub-Bass & Mid Rocket Roar
    const roarSrc = makeLoop(brownBuf);
    const roarFilter = ctx.createBiquadFilter();
    roarFilter.type = 'lowpass';
    roarFilter.frequency.value = 260;
    roarFilter.Q.value = 1.1;
    const roarGain = ctx.createGain();
    roarGain.gain.value = 0;
    roarSrc.connect(roarFilter);
    roarFilter.connect(roarGain);
    roarGain.connect(masterGain);

    // 2. Jet Shear Midband Whoosh
    const jetSrc = makeLoop(pinkBuf);
    const jetFilter = ctx.createBiquadFilter();
    jetFilter.type = 'bandpass';
    jetFilter.frequency.value = 540;
    jetFilter.Q.value = 0.7;
    const jetGain = ctx.createGain();
    jetGain.gain.value = 0;
    jetSrc.connect(jetFilter);
    jetFilter.connect(jetGain);
    jetGain.connect(masterGain);

    // 3. Supersonic Acoustic Crackle
    const crackleSrc = makeLoop(crackleBuf);
    const crackleFilter = ctx.createBiquadFilter();
    crackleFilter.type = 'bandpass';
    crackleFilter.frequency.value = 2300;
    crackleFilter.Q.value = 0.85;
    const crackleGain = ctx.createGain();
    crackleGain.gain.value = 0;
    crackleSrc.connect(crackleFilter);
    crackleFilter.connect(crackleGain);
    crackleGain.connect(masterGain);

    // 4. Cold-Gas Nitrogen RCS Hiss
    const rcsSrc = makeLoop(whiteBuf);
    const rcsFilter = ctx.createBiquadFilter();
    rcsFilter.type = 'bandpass';
    rcsFilter.frequency.value = 4600;
    rcsFilter.Q.value = 1.4;
    const rcsGain = ctx.createGain();
    rcsGain.gain.value = 0;
    rcsSrc.connect(rcsFilter);
    rcsFilter.connect(rcsGain);
    rcsGain.connect(masterGain);

    // 5. Aerodynamic Wind Rush
    const windSrc = makeLoop(pinkBuf);
    const windFilter = ctx.createBiquadFilter();
    windFilter.type = 'bandpass';
    windFilter.frequency.value = 340;
    windFilter.Q.value = 1.2;
    const windGain = ctx.createGain();
    windGain.gain.value = 0;
    windSrc.connect(windFilter);
    windFilter.connect(windGain);
    windGain.connect(masterGain);

    nodes = {
      masterGain,
      roarFilter, roarGain,
      jetFilter, jetGain,
      crackleFilter, crackleGain,
      rcsFilter, rcsGain,
      windFilter, windGain,
      whiteBuf, brownBuf
    };
    return true;
  }

  function setEnabled(flag) {
    enabled = Boolean(flag);
    if (enabled) {
      if (!ensureGraph()) {
        enabled = false;
        return false;
      }
      if (ctx.state === 'suspended') {
        ctx.resume().catch(() => {});
      }
      const now = ctx.currentTime;
      nodes.masterGain.gain.setTargetAtTime(volume, now, 0.06);
    } else if (nodes && ctx) {
      const now = ctx.currentTime;
      nodes.masterGain.gain.setTargetAtTime(0.0, now, 0.05);
    }
    return enabled;
  }

  function toggle() {
    return setEnabled(!enabled);
  }

  function setVolume(nextVol) {
    volume = Math.max(0, Math.min(1, Number(nextVol) || 0));
    if (enabled && nodes && ctx) {
      nodes.masterGain.gain.setTargetAtTime(volume, ctx.currentTime, 0.04);
    }
  }

  function playLegDeploy() {
    if (!enabled || !nodes || !ctx) return;
    const now = ctx.currentTime;

    // Hydraulic actuator whine
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(190, now);
    osc.frequency.exponentialRampToValueAtTime(340, now + 0.28);
    osc.frequency.exponentialRampToValueAtTime(160, now + 0.44);

    const filt = ctx.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.value = 620;
    filt.Q.value = 2.0;

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.09, now + 0.04);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.48);

    osc.connect(filt);
    filt.connect(g);
    g.connect(nodes.masterGain);
    osc.start(now);
    osc.stop(now + 0.5);

    // Metallic latch lock clunk at end of stroke
    const clunkTime = now + 0.36;
    const clunk = ctx.createOscillator();
    clunk.type = 'triangle';
    clunk.frequency.setValueAtTime(135, clunkTime);
    clunk.frequency.exponentialRampToValueAtTime(42, clunkTime + 0.14);

    const cg = ctx.createGain();
    cg.gain.setValueAtTime(0.24, clunkTime);
    cg.gain.exponentialRampToValueAtTime(0.001, clunkTime + 0.16);
    clunk.connect(cg);
    cg.connect(nodes.masterGain);
    clunk.start(clunkTime);
    clunk.stop(clunkTime + 0.18);
  }

  function playTouchdown(impactSpeedMps = 1.5) {
    if (!enabled || !nodes || !ctx) return;
    const now = ctx.currentTime;
    const intensity = Math.max(0.25, Math.min(1.0, impactSpeedMps / 4.5));

    const thud = ctx.createOscillator();
    thud.type = 'sine';
    thud.frequency.setValueAtTime(86 + intensity * 30, now);
    thud.frequency.exponentialRampToValueAtTime(28, now + 0.24);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.36 * intensity, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.28);

    thud.connect(g);
    g.connect(nodes.masterGain);
    thud.start(now);
    thud.stop(now + 0.3);

    // Short deck metallic shock transient
    const noise = ctx.createBufferSource();
    noise.buffer = nodes.whiteBuf;
    const nf = ctx.createBiquadFilter();
    nf.type = 'lowpass';
    nf.frequency.value = 520;
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.18 * intensity, now);
    ng.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    noise.connect(nf);
    nf.connect(ng);
    ng.connect(nodes.masterGain);
    noise.start(now);
    noise.stop(now + 0.16);
  }

  function playEngineFault() {
    if (!enabled || !nodes || !ctx) return;
    const now = ctx.currentTime;

    const pop = ctx.createOscillator();
    pop.type = 'sawtooth';
    pop.frequency.setValueAtTime(210, now);
    pop.frequency.exponentialRampToValueAtTime(38, now + 0.22);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.28, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
    pop.connect(g);
    g.connect(nodes.masterGain);
    pop.start(now);
    pop.stop(now + 0.26);
  }

  function playExplosion() {
    if (!enabled || !nodes || !ctx) return;
    const now = ctx.currentTime;

    const sub = ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(75, now);
    sub.frequency.exponentialRampToValueAtTime(20, now + 0.85);
    const sg = ctx.createGain();
    sg.gain.setValueAtTime(0.55, now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.95);
    sub.connect(sg);
    sg.connect(nodes.masterGain);
    sub.start(now);
    sub.stop(now + 1.0);

    const blast = ctx.createBufferSource();
    blast.buffer = nodes.brownBuf;
    const bf = ctx.createBiquadFilter();
    bf.type = 'lowpass';
    bf.frequency.setValueAtTime(900, now);
    bf.frequency.exponentialRampToValueAtTime(110, now + 1.2);
    const bg = ctx.createGain();
    bg.gain.setValueAtTime(0.52, now);
    bg.gain.exponentialRampToValueAtTime(0.001, now + 1.3);
    blast.connect(bf);
    bf.connect(bg);
    bg.connect(nodes.masterGain);
    blast.start(now);
    blast.stop(now + 1.35);
  }

  function update({
    throttle = 0,
    activeEnginesRatio = 1.0,
    rcsTorque = null,
    rcsActivity = 0,
    windSpeedMps = 0,
    airspeedMps = 0,
    airDensity = 1.225,
    distanceM = 28,
    legDeploy = 1.0,
    groundContactN = 0,
    impactSpeedMps = 1.5,
    outcome = null
  } = {}) {
    // Track edge-triggered mechanical/impact sounds even if muted (so toggling on mid-flight won't misfire)
    const deployingNow = legDeploy > 0.08 && prevLegDeploy <= 0.08;
    const groundedNow = groundContactN > 600;
    const touchedDown = groundedNow && !prevGrounded;
    const crashedNow = outcome === 'crashed' && prevOutcome !== 'crashed';

    prevLegDeploy = legDeploy;
    prevGrounded = groundedNow;
    prevOutcome = outcome;

    if (!enabled || !nodes || !ctx) return;

    if (deployingNow) playLegDeploy();
    if (crashedNow) playExplosion();
    else if (touchedDown) playTouchdown(impactSpeedMps);

    const now = ctx.currentTime;
    const distAtten = 1.0 / (1.0 + Math.max(0, distanceM - 12) * 0.016);
    const atm = Math.max(0, Math.min(1, airDensity / 1.225));
    const thr = outcome === 'crashed' ? 0 : Math.max(0, Math.min(1, throttle * Math.max(0.15, activeEnginesRatio)));

    // Acoustic transmission: louder in atmosphere, subdued internal rumble in vacuum
    const propAcoustic = 0.28 + 0.72 * atm;

    const roarTarget = thr > 0.01 ? (0.14 + 0.56 * Math.pow(thr, 0.8)) * distAtten * propAcoustic : 0;
    const roarCutoff = 120 + thr * 420 * (0.45 + 0.55 * distAtten);
    nodes.roarGain.gain.setTargetAtTime(roarTarget, now, 0.05);
    nodes.roarFilter.frequency.setTargetAtTime(roarCutoff, now, 0.06);

    const jetTarget = thr > 0.01 ? (0.06 + 0.30 * thr) * distAtten * propAcoustic : 0;
    nodes.jetGain.gain.setTargetAtTime(jetTarget, now, 0.05);
    nodes.jetFilter.frequency.setTargetAtTime(340 + thr * 720, now, 0.06);

    const crackleTarget = thr > 0.28 ? Math.pow((thr - 0.28) / 0.72, 1.3) * 0.26 * distAtten * atm : 0;
    nodes.crackleGain.gain.setTargetAtTime(crackleTarget, now, 0.04);

    let rcsMag = Math.max(0, Math.min(1, rcsActivity));
    if (Array.isArray(rcsTorque)) {
      const tNorm = Math.hypot(rcsTorque[0] || 0, rcsTorque[1] || 0, (rcsTorque[2] || 0) * 6);
      rcsMag = Math.max(rcsMag, Math.min(1, tNorm / 2200));
    }
    const rcsTarget = outcome === 'crashed' ? 0 : rcsMag * 0.14 * distAtten;
    nodes.rcsGain.gain.setTargetAtTime(rcsTarget, now, 0.03);

    const aeroSpd = Math.max(windSpeedMps || 0, airspeedMps || 0);
    const windTarget = atm > 0.01 ? Math.min(0.16, (aeroSpd / 55) * 0.16 * atm) : 0;
    nodes.windGain.gain.setTargetAtTime(windTarget, now, 0.08);
    nodes.windFilter.frequency.setTargetAtTime(220 + Math.min(1200, aeroSpd * 18), now, 0.08);
  }

  function reset() {
    prevLegDeploy = 1.0;
    prevGrounded = false;
    prevOutcome = null;
  }

  function dispose() {
    enabled = false;
    if (ctx) {
      ctx.close().catch(() => {});
      ctx = null;
      nodes = null;
    }
  }

  return {
    setEnabled,
    toggle,
    isEnabled: () => enabled,
    setVolume,
    update,
    playLegDeploy,
    playTouchdown,
    playEngineFault,
    playExplosion,
    reset,
    dispose
  };
}
