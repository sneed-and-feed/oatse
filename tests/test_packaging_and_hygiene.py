"""Packaging, typing, numerical edge cases, Studio HTML quality, and schema hygiene tests for `oatse`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import oatse

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_py_typed_marker_and_public_exports() -> None:
    pkg_dir = Path(oatse.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), "PEP 561 py.typed marker is missing"
    assert oatse.__all__, "__all__ must be non-empty"
    for sym in oatse.__all__:
        assert hasattr(oatse, sym), f"Missing exported symbol in oatse.__all__: {sym}"


def test_numerical_edge_case_finiteness_guards() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        oatse.MackenzieMunkAcousticEngine.critical_grazing_angle(torch.tensor([1.5]), c_sld=0.0)

    with pytest.raises(ValueError, match="finite"):
        oatse.MackenzieMunkAcousticEngine.critical_grazing_angle(torch.tensor([float("nan")]), c_sld=1.538)

    # Empty tensors must preserve shape without crashing
    empty_c = oatse.MackenzieMunkAcousticEngine.munk_sound_speed(torch.empty((0,)))
    assert empty_c.shape == (0,)
    empty_r = oatse.build_kelvin_mandel_so6_rotor(torch.empty((0, 3, 3)))
    assert empty_r.shape == (0, 6, 6)

    # Tropical semiring must reject NaN rather than silently masking to +inf
    bad_np = np.array([[0.0, np.nan], [1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="NaN"):
        oatse.tropical_min_plus_matmul(bad_np, bad_np)
    with pytest.raises(ValueError, match="NaN"):
        oatse.tropical_kleene_closure(bad_np)

    bad_t = torch.tensor([[0.0, float("nan")], [1.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="NaN"):
        oatse.tropical_min_plus_matmul(bad_t, bad_t)


def test_portable_studio_html_quality_and_zero_cdn() -> None:
    html_path = REPO_ROOT / "studio" / "oatse_portable_studio.html"
    assert html_path.is_file()
    html = html_path.read_text(encoding="utf-8")

    assert "devicePixelRatio" in html, "Studio must implement High-DPI devicePixelRatio scaling"
    assert "@media" in html, "Studio must include responsive @media CSS rules"
    assert "pointerdown" in html, "Studio must bind Pointer Events for touch/mouse controls"
    assert "keydown" in html, "Studio must include keyboard navigation shortcuts"
    assert not re.search(r"https?://(?:cdn|unpkg|cdnjs|fonts\.googleapis)", html), "External CDN forbidden"
    assert "webgl2" not in html.lower(), "Studio is HTML5 2D Canvas and must not claim WebGL2"


def test_results_json_schema_and_zero_leaks() -> None:
    leak_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/home/sneed|stealth)", re.IGNORECASE)

    eval_path = REPO_ROOT / "results" / "oatse_evaluation_summary.json"
    ref_path = REPO_ROOT / "results" / "oatse_referee_audit_summary.json"
    for path in (eval_path, ref_path):
        assert path.is_file()
        raw = path.read_text(encoding="utf-8")
        assert not leak_re.search(raw), f"Found forbidden path/prose leak in {path.name}"
        data = json.loads(raw)
        assert isinstance(data, dict) and data

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    for key in ("engine", "timestamp_utc", "license", "scenarios"):
        assert key in eval_data

    for doc in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "ARCHITECTURE.md"):
        assert not leak_re.search(doc.read_text(encoding="utf-8")), f"Leak in {doc.name}"
