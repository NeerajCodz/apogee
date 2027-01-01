"""Live HTTP API tests for `apogee.server` against an ephemeral port."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

from apogee.server import create_server
from apogee.telemetry.v2 import parse_recording_v2


def _http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"{base_url}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@pytest.fixture()
def live_server(tmp_path):
    server = create_server(host="127.0.0.1", port=0, runs_dir=tmp_path / "runs")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_health_presets_and_cors(live_server):
    base_url, _ = live_server
    status, health = _http_json(base_url, "/api/health")
    assert status == 200
    assert health["ok"] is True
    assert "version" in health

    status, presets = _http_json(base_url, "/api/presets")
    assert status == 200
    assert {p["key"] for p in presets["planets"]} == {"earth", "mars", "moon"}
    assert {m["key"] for m in presets["materials"]} == {
        "al_li_2195",
        "steel_304l",
        "carbon_composite",
    }
    assert set(presets["policies"]) == {
        "rl",
        "rl_ppo",
        "rl_sac",
        "rl_td3",
        "gfold",
        "mpc",
        "autopilot",
        "manual",
        "random",
    }

    status, sc = _http_json(base_url, "/api/scenarios")
    assert status == 200
    keys = {item["key"] for item in sc["scenarios"]}
    assert {
        "debug",
        "windy",
        "hover_slam",
        "droneship",
        "engine_out",
        "reentry_burn",
        "mars",
        "moon",
        "sensor_noisy",
    }.issubset(keys)


def test_sim_reset_step_and_validation(live_server):
    base_url, _ = live_server
    status, reset_res = _http_json(
        base_url,
        "/api/sim/reset",
        method="POST",
        payload={
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 4.0,
            "wind_dir_deg": 30.0,
            "turbulence": 0.2,
            "engine_cluster": 3,
            "seed": 42,
            "policy": "autopilot",
        },
    )
    assert status == 200
    sid = reset_res["session_id"]
    assert reset_res["vehicle"]["material_preset"] == "al_li_2195"
    assert reset_res["environment"]["planet"] == "earth"
    assert reset_res["sample"]["time_s"] == 0.0

    status, step_res = _http_json(
        base_url,
        "/api/sim/step",
        method="POST",
        payload={"session_id": sid, "steps": 5, "policy": "autopilot"},
    )
    assert status == 200
    assert len(step_res["samples"]) == 5
    assert step_res["samples"][-1]["time_s"] > 0.0

    # Switch policies mid-flight: gfold, mpc, manual
    for pol in ("gfold", "mpc"):
        status, pol_res = _http_json(
            base_url,
            "/api/sim/step",
            method="POST",
            payload={"session_id": sid, "steps": 3, "policy": pol},
        )
        assert status == 200
        assert len(pol_res["samples"]) == 3

    # Live fault injection: gust_impulse and engine_out
    status, gust_res = _http_json(
        base_url,
        "/api/sim/fault",
        method="POST",
        payload={
            "session_id": sid,
            "fault": "gust_impulse",
            "gust_mps": [8.0, -4.0, 0.0],
        },
    )
    assert status == 200
    assert gust_res["ok"] is True
    assert gust_res["fault"] == "gust_impulse"

    status, eo_res = _http_json(
        base_url,
        "/api/sim/fault",
        method="POST",
        payload={"session_id": sid, "fault": "engine_out", "engine_index": 1},
    )
    assert status == 200
    assert eo_res["ok"] is True
    assert eo_res["fault"] == "engine_out"
    assert eo_res["applied"]["engine_health"] == [True, False, True]

    # Invalid fault name returns 400
    status, _ = _http_json(
        base_url,
        "/api/sim/fault",
        method="POST",
        payload={"session_id": sid, "fault": "invalid_fault"},
    )
    assert status == 400

    # Manual control step
    status, manual_res = _http_json(
        base_url,
        "/api/sim/step",
        method="POST",
        payload={
            "session_id": sid,
            "steps": 2,
            "policy": "manual",
            "manual_action": [0.2, 0.0, 0.0, 0.0],
        },
    )
    assert status == 200
    assert len(manual_res["samples"]) == 2

    # Unknown session returns 404
    status, err = _http_json(
        base_url,
        "/api/sim/step",
        method="POST",
        payload={"session_id": "nonexistent", "steps": 1},
    )
    assert status == 404
    assert "error" in err

    # Invalid steps returns 400
    status, err = _http_json(
        base_url,
        "/api/sim/step",
        method="POST",
        payload={"session_id": sid, "steps": 9999},
    )
    assert status == 400
    assert "error" in err


def test_sim_rollout_returns_valid_telemetry_v2(live_server):
    base_url, _ = live_server
    status, rec = _http_json(
        base_url,
        "/api/sim/rollout",
        method="POST",
        payload={
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 3.0,
            "wind_dir_deg": 45.0,
            "turbulence": 0.1,
            "initial_pos_m": [2.0, -2.0, 35.0],
            "initial_vel_mps": [0.0, 0.0, -5.0],
            "initial_tilt_deg": 2.0,
            "seed": 7,
            "policy": "autopilot",
            "max_seconds": 25.0,
        },
    )
    assert status == 200
    validated = parse_recording_v2(rec)
    assert validated["schema_version"] == 2
    assert len(validated["samples"]) > 10


def test_wind_tunnel_analyze_endpoint(live_server):
    base_url, _ = live_server
    status, wt_full = _http_json(
        base_url,
        "/api/wind-tunnel/analyze",
        method="POST",
        payload={
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.9,
            "aoa_deg": 10.0,
            "airspeed_mps": 80.0,
            "altitude_m": 500.0,
            "grid_fin_deg": 5.0,
            "planet": "earth",
        },
    )
    assert status == 200
    assert wt_full["mass_kg"] > wt_full["dry_mass_kg"]
    assert wt_full["dynamic_pressure_pa"] > 0.0
    assert wt_full["drag_n"] > 0.0
    assert len(wt_full["polar_sweep"]) == 13

    # Same material with depleted propellant shifts CoM cleanly.
    status_low, wt_low_fuel = _http_json(
        base_url,
        "/api/wind-tunnel/analyze",
        method="POST",
        payload={
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.1,
            "aoa_deg": 10.0,
            "airspeed_mps": 80.0,
            "altitude_m": 500.0,
            "grid_fin_deg": 0.0,
            "planet": "earth",
        },
    )
    assert status_low == 200
    assert wt_low_fuel["mass_kg"] < wt_full["mass_kg"]
    assert wt_low_fuel["com_z_m"] != wt_full["com_z_m"]

    # Heavier steel preset must have higher dry mass and higher transverse inertia.
    status2, wt_steel = _http_json(
        base_url,
        "/api/wind-tunnel/analyze",
        method="POST",
        payload={
            "material_preset": "steel_304l",
            "propellant_fraction": 0.9,
            "aoa_deg": 10.0,
            "airspeed_mps": 80.0,
            "altitude_m": 500.0,
            "grid_fin_deg": 0.0,
            "planet": "earth",
        },
    )
    assert status2 == 200
    assert wt_steel["dry_mass_kg"] > wt_full["dry_mass_kg"]
    assert wt_steel["inertia_diag_kgm2"][0] > wt_full["inertia_diag_kgm2"][0]


def test_background_train_and_evaluate_endpoints(live_server):
    base_url, _ = live_server
    status, start = _http_json(
        base_url,
        "/api/train/start",
        method="POST",
        payload={
            "algorithm": "ppo",
            "total_timesteps": 128,
            "seed": 19,
            "preset": {"mode": "residual", "net_arch": [32, 32], "planet": "earth"},
        },
    )
    assert status == 202
    assert start["status"] == "running"
    job_id = start["job_id"]

    deadline = time.time() + 45.0
    final = None
    while time.time() < deadline:
        st, info = _http_json(base_url, f"/api/train/status?job_id={job_id}")
        assert st == 200
        if info["status"] in ("completed", "failed"):
            final = info
            break
        time.sleep(0.25)

    assert final is not None, "training job timed out"
    assert final["status"] == "completed", final.get("error")
    assert final["checkpoint_path"] is not None
    assert len(final["history"]) >= 1

    # Evaluate comparing autopilot vs the freshly trained RL checkpoint!
    st_eval, report = _http_json(
        base_url,
        "/api/sim/evaluate",
        method="POST",
        payload={
            "num_seeds": 2,
            "planet": "earth",
            "material_preset": "al_li_2195",
            "wind_speed_mps": 3.0,
            "turbulence": 0.15,
            "checkpoint_path": final["checkpoint_path"],
        },
    )
    assert st_eval == 200
    assert "autopilot" in report["policies"]
    assert "rl" in report["policies"]
    assert report["policies"]["autopilot"]["episodes_count"] == 2
    assert report["policies"]["rl"]["episodes_count"] == 2


def test_guidance_trajectory_and_arena_compare_endpoints(live_server):
    base_url, _ = live_server
    status, traj = _http_json(
        base_url,
        "/api/guidance/trajectory",
        method="POST",
        payload={
            "initial_pos_m": [10.0, -6.0, 62.0],
            "initial_vel_mps": [-1.8, 1.0, -8.5],
            "propellant_fraction": 0.85,
            "planet": "earth",
            "material_preset": "al_li_2195",
            "glide_slope_deg": 12.0,
            "wind_speed_mps": 4.0,
            "wind_dir_deg": 30.0,
        },
    )
    assert status == 200
    assert traj["feasible"] is True
    assert traj["time_to_go_s"] > 2.0
    assert traj["est_fuel_kg"] > 0.0
    assert traj["est_delta_v_mps"] > 0.0
    assert len(traj["points_m"]) == len(traj["profile"]) >= 20

    status, arena = _http_json(
        base_url,
        "/api/arena/compare",
        method="POST",
        payload={
            "policies": ["rl", "gfold", "autopilot"],
            "seed": 42,
            "scenario": "windy",
            "planet": "earth",
            "material_preset": "al_li_2195",
            "wind_speed_mps": 4.0,
            "wind_dir_deg": 30.0,
            "turbulence": 0.25,
            "initial_pos_m": [4.0, -3.0, 42.0],
            "initial_vel_mps": [-0.8, 0.5, -6.0],
            "initial_tilt_deg": 2.5,
            "max_seconds": 35.0,
        },
    )
    assert status == 200
    assert arena["winner"] in ("rl", "gfold", "autopilot")
    assert len(arena["scorecard"]) == 3
    for pol in ("rl", "gfold", "autopilot"):
        assert pol in arena["runs"]
        validated = parse_recording_v2(arena["runs"][pol]["recording"])
        assert validated["schema_version"] == 2
        m = arena["runs"][pol]["metrics"]
        assert set(m.keys()) >= {
            "policy",
            "outcome",
            "landing_error_m",
            "fuel_used_kg",
            "touchdown_speed_mps",
            "peak_g",
            "score",
        }


def test_multi_app_static_routes_and_graceful_fallback(live_server):
    base_url, _ = live_server
    for route in (
        "/apogee/",
        "/launch-tower/",
        "/policy-xray/",
        "/vehicle-lab/",
        "/flight-forensics/",
        "/fleet-arena/",
        "/mission-planner/",
        "/wind-tunnel/",
        "/rl-lab/",
        "/viewer/",
    ):
        with urllib.request.urlopen(f"{base_url}{route}", timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            body = resp.read().decode("utf-8")
            assert "<html" in body.lower() or "<!doctype" in body.lower()


def test_phase3_vehicle_design_forensics_montecarlo_and_ekf_sensor_faults(live_server):
    base_url, _ = live_server

    # 1. Presets include Phase 3 propellants, vehicle_presets, engine_clusters, sensor_faults
    status, presets = _http_json(base_url, "/api/presets")
    assert status == 200
    assert {p["key"] for p in presets["propellants"]} == {"kerolox", "methalox"}
    assert len(presets["vehicle_presets"]) >= 4
    assert set(presets["sensor_faults"]) == {"gps_blackout", "imu_spike", "restore"}

    # 2. POST /api/vehicle/design (parametric Methalox custom rocket)
    status, design = _http_json(
        base_url,
        "/api/vehicle/design",
        method="POST",
        payload={
            "hull_length_m": 16.0,
            "hull_radius_m": 0.85,
            "wall_thickness_mm": 7.0,
            "material_preset": "steel_304l",
            "propellant_type": "methalox",
            "engine_cluster": 3,
            "expansion_ratio": 22.0,
            "leg_span_m": 3.2,
            "grid_fin_area_m2": 1.2,
            "propellant_fraction": 0.85,
            "planet": "mars",
        },
    )
    assert status == 200
    assert design["propellant_type"] == "methalox"
    assert design["dry_mass_kg"] > 0.0
    assert design["wet_mass_kg"] > design["dry_mass_kg"]
    assert design["delta_v_mps"] > 2000.0
    assert design["twr_wet"] > 1.0
    assert design["max_bending_safety_factor"] > 0.0

    # Invalid vehicle param returns 400
    status, _ = _http_json(
        base_url,
        "/api/vehicle/design",
        method="POST",
        payload={"hull_length_m": 99.0},
    )
    assert status == 400

    # 3. Reset with use_ekf=True + propellant_type="methalox", step, inject sensor faults, and analyze session forensics
    status, reset_res = _http_json(
        base_url,
        "/api/sim/reset",
        method="POST",
        payload={
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_type": "methalox",
            "use_ekf": True,
            "sensor_noise": True,
            "wind_speed_mps": 4.0,
            "seed": 77,
            "policy": "autopilot",
        },
    )
    assert status == 200
    sid = reset_res["session_id"]
    assert reset_res["vehicle"]["propellant_type"] == "methalox"
    assert "ekf_pos_error_m" in reset_res["sample"]["physics"]

    status, step1 = _http_json(
        base_url,
        "/api/sim/step",
        method="POST",
        payload={"session_id": sid, "steps": 10, "policy": "autopilot"},
    )
    assert status == 200
    assert len(step1["samples"]) == 10

    for fault_name in ("gps_blackout", "imu_spike", "restore"):
        status, f_res = _http_json(
            base_url,
            "/api/sim/sensor_fault",
            method="POST",
            payload={"session_id": sid, "fault": fault_name},
        )
        assert status == 200
        assert f_res["ok"] is True
        assert f_res["fault"] == fault_name
        status, _ = _http_json(
            base_url,
            "/api/sim/step",
            method="POST",
            payload={"session_id": sid, "steps": 5, "policy": "autopilot"},
        )
        assert status == 200

    # Invalid sensor fault returns 400; unknown session returns 404
    status, _ = _http_json(
        base_url,
        "/api/sim/sensor_fault",
        method="POST",
        payload={"session_id": sid, "fault": "bad_fault"},
    )
    assert status == 400
    status, _ = _http_json(
        base_url,
        "/api/sim/sensor_fault",
        method="POST",
        payload={"session_id": "missing_sid", "fault": "gps_blackout"},
    )
    assert status == 404

    # 4. POST /api/forensics/analyze via active {session_id}
    status, f_sess = _http_json(
        base_url,
        "/api/forensics/analyze",
        method="POST",
        payload={"session_id": sid},
    )
    assert status == 200
    assert "delta_v" in f_sess
    assert "grade" in f_sess
    assert "mass_audit" in f_sess

    # 5. POST /api/sim/rollout with use_ekf=True + propellant_type="methalox" -> POST /api/forensics/analyze with full v2 recording
    status, rec = _http_json(
        base_url,
        "/api/sim/rollout",
        method="POST",
        payload={
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_type": "methalox",
            "use_ekf": True,
            "wind_speed_mps": 3.0,
            "initial_pos_m": [2.0, -2.0, 35.0],
            "initial_vel_mps": [0.0, 0.0, -5.0],
            "initial_tilt_deg": 2.0,
            "seed": 12,
            "policy": "autopilot",
            "max_seconds": 25.0,
        },
    )
    assert status == 200
    assert rec["vehicle"]["propellant_type"] == "methalox"
    assert parse_recording_v2(rec)["schema_version"] == 2

    status, f_rec = _http_json(
        base_url,
        "/api/forensics/analyze",
        method="POST",
        payload=rec,
    )
    assert status == 200
    assert f_rec["delta_v"]["total_expended_mps"] > 0.0
    assert f_rec["mass_audit"]["conserved"] is True

    # 6. POST /api/montecarlo/run
    status, mc = _http_json(
        base_url,
        "/api/montecarlo/run",
        method="POST",
        payload={
            "policy": "autopilot",
            "num_trials": 3,
            "base_seed": 5200,
            "scenario": "windy",
            "max_seconds": 30.0,
        },
    )
    assert status == 200
    assert mc["num_trials"] == 3
    assert len(mc["trials"]) == 3
    assert 0.0 <= mc["cep50_m"] <= mc["cep90_m"]
    assert mc["error_ellipse_95"]["confidence"] == 0.95


def test_phase4_sse_stream_and_clean_disconnect(live_server):
    base_url, _ = live_server
    status, reset_res = _http_json(
        base_url,
        "/api/sim/reset",
        method="POST",
        payload={
            "planet": "earth",
            "material_preset": "al_li_2195",
            "wind_speed_mps": 3.0,
            "seed": 101,
            "policy": "autopilot",
        },
    )
    assert status == 200
    sid = reset_res["session_id"]

    # 1. Stream 5 frames cleanly at 60 Hz
    url = f"{base_url}/api/sim/stream?session_id={sid}&hz=60&max_frames=5"
    events: list[tuple[str, dict[str, Any]]] = []
    with urllib.request.urlopen(url, timeout=15) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        assert "no-cache" in resp.headers.get("Cache-Control", "")
        assert resp.headers.get("Access-Control-Allow-Origin") == "*"
        current_event = "message"
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                events.append((current_event, json.loads(line.split(":", 1)[1])))
    frame_events = [e for e in events if e[0] == "frame"]
    assert len(frame_events) == 5
    assert (
        frame_events[-1][1]["sample"]["time_s"] > frame_events[0][1]["sample"]["time_s"]
    )

    # 2. Early client disconnect closes cleanly without breaking server
    url2 = f"{base_url}/api/sim/stream?session_id={sid}&hz=30&max_frames=200"
    resp2 = urllib.request.urlopen(url2, timeout=15)
    try:
        first_chunk = resp2.readline().decode("utf-8")
        assert first_chunk.startswith("event:")
    finally:
        resp2.close()

    # Server stays responsive after abrupt client disconnect
    st_h, health = _http_json(base_url, "/api/health")
    assert st_h == 200 and health["ok"] is True

    # Unknown session returns 404
    st_missing, _ = _http_json(base_url, "/api/sim/stream?session_id=nope&hz=20")
    assert st_missing == 404


def test_phase4_rl_zoo_xray_and_benchmark_endpoints(live_server):
    base_url, _ = live_server

    # 1. GET /api/zoo/benchmark
    status, bench = _http_json(base_url, "/api/zoo/benchmark")
    assert status == 200
    assert bench["schema_version"] == 4
    assert len(bench["checkpoints"]) == 3
    assert set(bench["policies"]) == {
        "rl_ppo",
        "rl_sac",
        "rl_td3",
        "gfold",
        "mpc",
        "autopilot",
    }

    # 2. RL Zoo policies work in reset, step, rollout, arena, and montecarlo
    for pol in ("rl_ppo", "rl_sac", "rl_td3"):
        st, r = _http_json(
            base_url,
            "/api/sim/reset",
            method="POST",
            payload={"policy": pol, "seed": 42, "wind_speed_mps": 4.0},
        )
        assert st == 200
        sid = r["session_id"]

        st_step, s_res = _http_json(
            base_url,
            "/api/sim/step",
            method="POST",
            payload={"session_id": sid, "steps": 3, "policy": pol},
        )
        assert st_step == 200
        assert len(s_res["samples"]) == 3

        # POST /api/xray/inspect using active session_id
        st_x, xray = _http_json(
            base_url,
            "/api/xray/inspect",
            method="POST",
            payload={"session_id": sid},
        )
        assert st_x == 200
        assert xray["policy"] == pol
        assert len(xray["jacobian"]) == 4
        assert len(xray["jacobian"][0]) == 22
        assert len(xray["channel_saliency"]) == 22
        assert xray["layers"]["layer_0"]["size"] == 64
        assert xray["layers"]["layer_1"]["size"] == 64

    # POST /api/xray/inspect with explicit obs + policy
    obs_vec = [0.0] * 22
    obs_vec[2] = 45.0
    obs_vec[5] = -6.0
    obs_vec[6] = 1.0
    obs_vec[13] = 0.8
    obs_vec[21] = 38.0
    st_x2, xray2 = _http_json(
        base_url,
        "/api/xray/inspect",
        method="POST",
        payload={"policy": "rl_sac", "obs": obs_vec},
    )
    assert st_x2 == 200
    assert xray2["algorithm"] == "sac"
    assert len(xray2["action"]) == 4

    # Arena comparing rl_ppo, rl_sac, rl_td3
    st_ar, arena = _http_json(
        base_url,
        "/api/arena/compare",
        method="POST",
        payload={
            "policies": ["rl_ppo", "rl_sac", "rl_td3"],
            "seed": 5000,
            "scenario": "windy",
            "wind_speed_mps": 4.0,
            "initial_pos_m": [3.0, -2.0, 42.0],
            "initial_vel_mps": [-0.5, 0.5, -6.0],
            "initial_tilt_deg": 2.0,
            "max_seconds": 35.0,
        },
    )
    assert st_ar == 200
    assert set(arena["runs"].keys()) == {"rl_ppo", "rl_sac", "rl_td3"}

    # Monte Carlo with rl_sac
    st_mc, mc = _http_json(
        base_url,
        "/api/montecarlo/run",
        method="POST",
        payload={
            "policy": "rl_sac",
            "num_trials": 2,
            "base_seed": 5300,
            "scenario": "windy",
            "max_seconds": 35.0,
        },
    )
    assert st_mc == 200
    assert mc["policy"] == "rl_sac"
    assert mc["num_trials"] == 2


def test_phase4_staging_tower_catch_and_dual_booster_endpoints(live_server):
    base_url, _ = live_server

    # 1. POST /api/staging/run (6-phase orbital mission)
    st_s, staging = _http_json(
        base_url,
        "/api/staging/run",
        method="POST",
        payload={
            "material_preset": "steel_304l",
            "propellant_type": "methalox",
            "target_mode": "rtls",
            "wind_speed_mps": 4.0,
            "seed": 42,
        },
    )
    assert st_s == 200
    assert staging["mission_type"] == "full_orbital"
    assert staging["summary"]["outcome"] == "landed"
    assert len(staging["samples"]) > 20

    # 2. POST /api/tower/catch (Mechazilla chopsticks catch)
    st_t, tower = _http_json(
        base_url,
        "/api/tower/catch",
        method="POST",
        payload={
            "material_preset": "steel_304l",
            "propellant_type": "methalox",
            "target_mode": "tower",
            "wind_speed_mps": 4.0,
            "seed": 42,
        },
    )
    assert st_t == 200
    assert tower["mission_type"] == "catch_tower"
    assert tower["summary"]["outcome"] == "caught"
    assert len(tower["samples"]) > 20

    # 3. POST /api/dual/run (Falcon-Heavy dual-booster synchronized landing)
    st_d, dual = _http_json(
        base_url,
        "/api/dual/run",
        method="POST",
        payload={
            "material_preset": "al_li_2195",
            "propellant_type": "methalox",
            "wind_speed_mps": 3.5,
            "seed": 42,
        },
    )
    assert st_d == 200
    assert dual["mission_type"] == "dual_booster"
    assert dual["summary"]["both_landed"] is True
    assert len(dual["samples"]) > 20
