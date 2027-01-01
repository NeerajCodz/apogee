"""Smoke and asset validation tests for the multi-app APOGEE web suite."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
THREE_ROOT = REPO_ROOT / "apps" / "viewer" / "node_modules" / "three"
UI_SRC = REPO_ROOT / "packages" / "ui" / "src"

APPS = (
    "apogee",
    "launch-tower",
    "policy-xray",
    "vehicle-lab",
    "flight-forensics",
    "mission-planner",
    "fleet-arena",
    "wind-tunnel",
    "rl-lab",
)
REQUIRED_FILES = ("index.html", "main.js", "style.css", "build.js", "README.md")
SWITCHER_ROUTES = (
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
)


@pytest.mark.parametrize("app_name", APPS)
def test_app_source_layout_complete(app_name: str) -> None:
    app_dir = REPO_ROOT / "apps" / app_name
    assert app_dir.is_dir(), f"Missing app directory: {app_dir}"
    for filename in REQUIRED_FILES:
        file_path = app_dir / filename
        assert file_path.is_file(), f"Missing {filename} in apps/{app_name}"
        assert file_path.stat().st_size > 0, f"Empty file: {file_path}"


@pytest.mark.parametrize("app_name", APPS)
def test_app_html_has_switcher_and_importmap(app_name: str) -> None:
    html = (REPO_ROOT / "apps" / app_name / "index.html").read_text(encoding="utf-8")

    for route in SWITCHER_ROUTES:
        assert f'href="{route}"' in html, (
            f"apps/{app_name}/index.html missing app switcher link {route}"
        )

    match = re.search(
        r'<script\s+type="importmap"\s*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, f"apps/{app_name}/index.html missing importmap"
    importmap = json.loads(match.group(1))
    imports = importmap.get("imports", {})
    assert imports.get("three") == "./three.module.js"
    assert imports.get("@apogee/ui") == "./ui/index.js"
    assert imports.get("@apogee/ui/") == "./ui/"
    assert '<script type="module" src="./main.js"></script>' in html


@pytest.mark.parametrize("app_name", APPS)
def test_app_css_imports_shared_tokens(app_name: str) -> None:
    css = (REPO_ROOT / "apps" / app_name / "style.css").read_text(encoding="utf-8")
    assert "./ui/tokens.css" in css


@pytest.mark.skipif(shutil.which("node") is None, reason="node executable not found")
@pytest.mark.parametrize("app_name", APPS)
def test_app_javascript_syntax(app_name: str) -> None:
    app_dir = REPO_ROOT / "apps" / app_name
    for js_file in ("build.js", "main.js"):
        proc = subprocess.run(
            ["node", "--check", str(app_dir / js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Syntax error in apps/{app_name}/{js_file}:\n{proc.stderr}"
        )


@pytest.mark.skipif(
    shutil.which("node") is None or not THREE_ROOT.is_dir(),
    reason="requires node and apps/viewer/node_modules/three",
)
@pytest.mark.parametrize("app_name", APPS)
def test_app_build_produces_dist_bundle(app_name: str) -> None:
    app_dir = REPO_ROOT / "apps" / app_name
    proc = subprocess.run(
        ["node", str(app_dir / "build.js")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"build.js failed for {app_name}:\n{proc.stderr}"

    dist_dir = app_dir / "dist"
    expected_assets = (
        "index.html",
        "style.css",
        "main.js",
        "three.module.js",
        "three.core.js",
        "OrbitControls.js",
        "three-LICENSE.txt",
        "renderers/SVGRenderer.js",
        "renderers/Projector.js",
    )
    for rel in expected_assets:
        assert (dist_dir / rel).is_file(), (
            f"Missing built asset apps/{app_name}/dist/{rel}"
        )

    if UI_SRC.is_dir():
        for ui_js in UI_SRC.glob("*.js"):
            assert (dist_dir / "ui" / ui_js.name).is_file(), (
                f"Missing bundled @apogee/ui module {ui_js.name} in apps/{app_name}/dist/ui/"
            )
