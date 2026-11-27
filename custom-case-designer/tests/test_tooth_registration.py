from types import SimpleNamespace

import numpy as np
import pytest

from casedesigner.register import Target, apply, rigid
from casedesigner.tooth_registration import refine, tooth_targets, refine_with_model


def fixture_teeth():
    rng = np.random.default_rng(31)
    vs, ns, labs, targets, meshes = [], [], [], {}, {}
    for fdi, centre in [(11, (-10, 0, 0)), (14, (0, 8, 0)), (17, (10, 0, 0))]:
        n = rng.normal(size=(1000, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        p = n * 3 + centre
        vs.append(p)
        ns.append(n)
        labs.extend([fdi] * len(p))
        targets[fdi] = Target(p, n)
        meshes[f"teeth/tooth_{fdi}"] = SimpleNamespace(vertices=p)
    return np.vstack(vs), np.vstack(ns), np.array(labs), targets, meshes


def test_refines_without_changing_tooth_shape():
    v, n, labels, targets, _ = fixture_teeth()
    initial = rigid(np.eye(3), [0.25, -0.15, 0.1])
    result, report = refine(v, n, labels, targets, initial)
    assert report["applied"]
    assert report["after_mm"] < report["before_mm"]
    assert np.linalg.norm(apply(result, v) - v, axis=1).max() < 0.005
    assert result[:3, :3].T @ result[:3, :3] == pytest.approx(np.eye(3), abs=1e-10)
    assert np.linalg.det(result[:3, :3]) == pytest.approx(1)
    assert len(report["per_tooth"]) == 3


@pytest.mark.parametrize("kind", ["perfect", "wrong_numbers", "too_few", "too_far"])
def test_keeps_original_when_model_cannot_improve(kind):
    v, n, labels, targets, _ = fixture_teeth()
    initial = np.eye(4)
    if kind == "wrong_numbers":
        labels = np.roll(labels, 1000)
    elif kind == "too_few":
        labels[labels == 17] = 0
    elif kind == "too_far":
        initial[:3, 3] = [2, 0, 0]
    result, report = refine(v, n, labels, targets, initial)
    assert not report["applied"]
    assert np.array_equal(result, initial)


def test_disagreement_on_one_tooth_does_not_move_all_teeth():
    v, n, labels, targets, _ = fixture_teeth()
    bad = v.copy()
    bad[labels == 17, 2] += 0.7
    result, report = refine(bad, n, labels, targets, np.eye(4))
    assert not report["applied"]
    assert np.array_equal(result, np.eye(4))


def test_tooth_targets_exclude_wrong_jaw_and_bone():
    v, n, labels, _, meshes = fixture_teeth()
    meshes["teeth/tooth_31"] = SimpleNamespace(vertices=v.copy())
    meshes["mandible"] = SimpleNamespace(vertices=v.copy())
    target = Target(np.vstack([v, [[100, 100, 100]]]), np.vstack([n, [[0, 0, 1]]]))
    found = tooth_targets(meshes, "upper", target)
    assert set(found) == {11, 14, 17}
    assert sum(len(t.points) for t in found.values()) == len(v)


def test_rejects_invalid_labels():
    v, n, labels, targets, _ = fixture_teeth()
    with pytest.raises(ValueError, match="метки"):
        refine(v, n, labels[:-1], targets, np.eye(4))


def test_optional_network_failure_is_private_and_preserves_alignment(tmp_path, monkeypatch):
    from casedesigner import scan_seg

    v, n, labels, targets, meshes = fixture_teeth()
    model = tmp_path / "dentalmodelseg"
    model.mkdir()
    (model / "model.onnx").write_bytes(b"fixture")
    def failed(*args, **kwargs):
        raise RuntimeError("private source path must not escape")
    monkeypatch.setattr(scan_seg.DentalModelSeg, "labels", failed)
    session = SimpleNamespace(structures=meshes, models_dir=str(tmp_path))
    reg = SimpleNamespace(jaw="upper", stats={}, warnings=[], transform=np.eye(4))
    item = {"scan": SimpleNamespace(vertices=v, faces=np.zeros((0, 3), int))}
    result = refine_with_model(session, item, reg)
    assert result is reg
    assert not result.stats["tooth_refinement"]["applied"]
    assert "private" not in str(result.stats) + str(result.warnings)
    assert np.array_equal(result.transform, np.eye(4))


def test_model_is_cached_and_refinement_reaches_case(tmp_path, monkeypatch):
    from casedesigner import scan_seg

    v, n, labels, targets, meshes = fixture_teeth()
    model = tmp_path / "dentalmodelseg"
    model.mkdir()
    (model / "model.onnx").write_bytes(b"fixture")
    calls = []
    monkeypatch.setattr(scan_seg.DentalModelSeg, "labels", lambda *a, **k: calls.append(1) or labels)
    scan = SimpleNamespace(vertices=v, normals=n, crowns=np.ones(len(v), bool), faces=np.zeros((0, 3), int))
    target = Target(v, n)
    def result(scan, jaw, T, target, shift):
        return SimpleNamespace(scan=scan, jaw=jaw, transform=T, stats={}, warnings=[], edge_shift=shift)
    case = SimpleNamespace(fine_crowns=lambda points: target, _result=result)
    session = SimpleNamespace(structures=meshes, models_dir=str(tmp_path), case=case)
    item = {"scan": scan}
    for _ in range(2):
        reg = result(scan, "upper", rigid(np.eye(3), [0.2, 0, 0]), target, 0)
        updated = refine_with_model(session, item, reg)
        assert updated.stats["tooth_refinement"]["applied"]
        assert np.linalg.norm(apply(updated.transform, v) - v, axis=1).max() < 0.005
    assert calls == [1]


def test_session_uses_model_only_for_automatic_alignment(tmp_path, monkeypatch):
    from casedesigner.app.session import Session
    from casedesigner.fusion import Registration, Scan
    from casedesigner import tooth_registration

    v, n, labels, targets, meshes = fixture_teeth()
    s = Session(memory_path=str(tmp_path / "memory.jsonl"))
    scan = Scan("case_001", v, np.empty((0, 3), np.int64))
    reg = Registration(scan, "upper", np.eye(4), np.zeros(len(v)), stats={"matched_fraction": 1.0})
    s.case = SimpleNamespace(register=lambda *a, **k: reg, guided={"upper"})
    s.scans["a"] = {"scan": scan, "path": "", "color": "#ffffff", "jaw": "upper", "reg": None,
                     "auto": None, "transform": None, "accepted": False, "guided": False, "role": "jaw",
                     "lower_bite": None}
    monkeypatch.setattr(s, "_place_bites", lambda: None)
    seen = []
    def hook(session, item, registration, progress):
        seen.append(1)
        registration.stats["tooth_refinement"] = {"applied": False, "reason": "fixture"}
        return registration
    monkeypatch.setattr(tooth_registration, "refine_with_model", hook)
    info = s.register("a")
    assert info["stats"]["tooth_refinement"]["reason"] == "fixture"
    s.register("a", start=np.eye(4))
    s.register("a", pairs=(v[:3], v[:3]))
    assert seen == [1]


def test_refinement_respects_rotated_and_translated_coordinates():
    from casedesigner.register import axis_angle

    v, n, labels, targets, _ = fixture_teeth()
    initial = rigid(np.eye(3), [0.25, -0.15, 0.1])
    reference, report = refine(v, n, labels, targets, initial)
    frame = rigid(axis_angle(np.array([0.3, 0.5, 1.0]), 0.7), [100, -60, 200])
    rotated_targets = {fdi: Target(apply(frame, target.points), target.normals @ frame[:3, :3].T)
                       for fdi, target in targets.items()}
    transformed, other = refine(apply(frame, v), n @ frame[:3, :3].T, labels, rotated_targets,
                                frame @ initial @ np.linalg.inv(frame))
    assert report["applied"] and other["applied"]
    assert transformed == pytest.approx(frame @ reference @ np.linalg.inv(frame), abs=1e-8)


def test_excessive_correction_is_rejected(monkeypatch):
    from casedesigner import tooth_registration

    v, n, labels, targets, _ = fixture_teeth()
    initial = rigid(np.eye(3), [0.25, 0, 0])
    monkeypatch.setattr(tooth_registration, "MAX_SHIFT_MM", 0.05)
    result, report = refine(v, n, labels, targets, initial)
    assert not report["applied"]
    assert "предел" in report["reason"]
    assert np.array_equal(result, initial)
