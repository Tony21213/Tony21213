"""Локальное уточнение совмещения по номерам зубов из обученной модели сканов.

Модель распознаёт зубы, а не предсказывает матрицу совмещения. Форма скана
сохраняется: оценивается одно жёсткое преобразование всей челюсти.
"""

import numpy as np
from scipy.spatial import cKDTree

from .register import Target, apply, axis_angle, rigid

MIN_TEETH = 3
MIN_POINTS = 24
MAX_POINTS = 1600
MAX_SHIFT_MM = 1.0
MAX_ROTATION_DEG = 2.0
MIN_GAIN_MM = 0.01
MAX_WORSEN_MM = 0.05


def tooth_targets(meshes, jaw, target):
    """Коронки КТ с номерами: классификация только вблизи сегментированного зуба.

    Для точной подгонки используются границы эмали КТ, а не поверхность
    сегментации (она служит только для определения номера зуба).
    """
    best = np.full(len(target.points), np.inf)
    numbers = np.zeros(len(target.points), np.int16)
    quadrants = (1, 2) if jaw == "upper" else (3, 4)
    for key, mesh in sorted(meshes.items()):
        if not key.startswith("teeth/tooth_"):
            continue
        suffix = key.removeprefix("teeth/tooth_")
        if not suffix.isdigit():
            continue
        fdi = int(suffix)
        if fdi // 10 not in quadrants or not 1 <= fdi % 10 <= 8:
            continue
        vertices = np.asarray(mesh.vertices)
        if not len(vertices):
            continue
        # Детерминированная выборка: ограничиваем стоимость проверки большого зуба.
        sample = vertices[np.linspace(0, len(vertices) - 1, min(len(vertices), 12000), dtype=int)]
        distances = cKDTree(sample).query(target.points)[0]
        nearer = distances < best
        best[nearer], numbers[nearer] = distances[nearer], fdi
    return {int(fdi): Target(target.points[mask], target.normals[mask])
            for fdi in np.unique(numbers) if fdi
            if (mask := ((numbers == fdi) & (best <= 1.0))).sum() >= MIN_POINTS}


def refine(vertices, normals, labels, targets, initial):
    """Уточнение по одноимённым зубам с равным вкладом каждого зуба.

    Возвращает (матрица, отчёт). Чётные точки — подгонка, нечётные — проверка.
    При недостатке опоры, вырожденности или ухудшении проверочных расстояний
    исходная матрица возвращается без изменений. Это проверка геометрической
    согласованности, не независимая оценка клинической точности.
    """
    vertices, normals = np.asarray(vertices, float), np.asarray(normals, float)
    labels, initial = np.asarray(labels), np.asarray(initial, float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or normals.shape != vertices.shape:
        raise ValueError("нужны вершины и нормали размера N×3")
    if labels.shape != (len(vertices),) or not np.isfinite(vertices).all():
        raise ValueError("метки не соответствуют конечным вершинам скана")
    if initial.shape != (4, 4) or not np.isfinite(initial).all():
        raise ValueError("нужна конечная матрица 4×4")
    groups = {}
    for fdi in sorted(targets):
        indices = np.flatnonzero(labels == fdi)
        if len(indices) >= MIN_POINTS * 2:
            indices = indices[np.linspace(0, len(indices) - 1, min(len(indices), MAX_POINTS), dtype=int)]
            # Номер должен согласовываться с уже найденным положением; ошибочная
            # нумерация или перепутанные стороны не должны перекидывать всю дугу.
            near = targets[fdi].tree.query(apply(initial, vertices[indices]))[0] <= 1.5
            if near.mean() >= 0.7:
                groups[fdi] = (indices[::2], indices[1::2])
    report = {"applied": False, "teeth": list(groups), "reason": "недостаточно надёжно распознанных зубов"}
    if len(groups) < MIN_TEETH:
        return initial.copy(), report
    centres = np.array([vertices[a].mean(0) for a, _ in groups.values()])
    spread = np.linalg.svd(centres - centres.mean(0), compute_uv=False)
    if spread[1] < 2.0:
        report["reason"] = "зубы не дают пространственно распределённой опоры"
        return initial.copy(), report

    T = initial.copy()
    for _ in range(30):
        blocks, residuals = [], []
        centre = apply(T, centres.mean(0)[None])[0]
        for fdi, (indices, _) in groups.items():
            p = apply(T, vertices[indices])
            dist, j = targets[fdi].tree.query(p, distance_upper_bound=1.5)
            good = np.flatnonzero(np.isfinite(dist))
            if len(good) < MIN_POINTS:
                continue
            q, n = targets[fdi].points[j[good]], targets[fdi].normals[j[good]]
            agreement = np.einsum("ij,ij->i", normals[indices[good]] @ T[:3, :3].T, n) >= 0.3
            good, q, n = good[agreement], q[agreement], n[agreement]
            if len(good) < MIN_POINTS:
                continue
            r = np.einsum("ij,ij->i", p[good] - q, n)
            keep = np.abs(r) <= np.quantile(np.abs(r), 0.8)
            pp, n, r = p[good][keep], n[keep], r[keep]
            weight = 1 / np.sqrt(len(r))
            blocks.append(np.hstack([np.cross(pp - centre, n), n]) * weight)
            residuals.append(-r * weight)
        if len(blocks) < MIN_TEETH:
            report["reason"] = "недостаточно совпадающих поверхностей зубов"
            return initial.copy(), report
        A, b = np.vstack(blocks), np.concatenate(residuals)
        x, _, rank, _ = np.linalg.lstsq(A, b, rcond=1e-6)
        if rank < 6:
            report["reason"] = "опора не определяет все направления движения"
            return initial.copy(), report
        angle = np.linalg.norm(x[:3])
        R = axis_angle(x[:3], angle) if angle > 1e-12 else np.eye(3)
        T = rigid(R, centre + x[3:] - R @ centre) @ T
        shift = np.linalg.norm(apply(T, vertices) - apply(initial, vertices), axis=1).max()
        rotation = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3] @ initial[:3, :3].T) - 1) / 2, -1, 1)))
        if shift > MAX_SHIFT_MM or rotation > MAX_ROTATION_DEG:
            report["reason"] = "поправка превышает предел локального уточнения"
            return initial.copy(), report
        if angle < 1e-6 and np.linalg.norm(x[3:]) < 1e-5:
            break

    before, after = [], []
    per_tooth = {}
    worsened = False
    for fdi, (_, indices) in groups.items():
        old = targets[fdi].tree.query(apply(initial, vertices[indices]))[0]
        new = targets[fdi].tree.query(apply(T, vertices[indices]))[0]
        a, b = float(np.median(old)), float(np.median(new))
        before.append(a)
        after.append(b)
        per_tooth[str(fdi)] = {"before_mm": round(a, 4), "after_mm": round(b, 4)}
        if b > a + MAX_WORSEN_MM or np.quantile(new, 0.9) > np.quantile(old, 0.9) + MAX_WORSEN_MM:
            worsened = True
    gain = float(np.mean(before) - np.mean(after))
    report.update(before_mm=round(float(np.mean(before)), 4), after_mm=round(float(np.mean(after)), 4),
                  per_tooth=per_tooth)
    if worsened:
        report["reason"] = "проверочные точки одного из зубов стали совпадать хуже"
        return initial.copy(), report
    if gain < MIN_GAIN_MM:
        report["reason"] = "уточнение не улучшает проверочные точки"
        return initial.copy(), report
    report.update(applied=True, reason="уточнено по одноимённым зубам", max_shift_mm=round(float(shift), 4))
    return T, report


def refine_with_model(session, item, reg, progress=None):
    """Подключение локальной модели к автоматическому совмещению Session.

    Отсутствие модели или отдельных зубов КТ сохраняет прежний алгоритм.
    Ошибка нейросети сохраняет исходное совмещение и даёт обезличенную причину.
    """
    from . import scan_seg

    quadrants = (1, 2) if reg.jaw == "upper" else (3, 4)
    teeth = {k: m for k, m in session.structures.items() if k.startswith("teeth/tooth_")
             and k.removeprefix("teeth/tooth_").isdigit()
             and int(k.removeprefix("teeth/tooth_")) // 10 in quadrants}
    if not scan_seg.available(session.models_dir) or len(teeth) < MIN_TEETH:
        reg.stats["tooth_refinement"] = {"applied": False, "reason": "нужны локальная модель скана и отдельные зубы КТ"}
        return reg
    scan = item["scan"]
    try:
        import os

        path = os.path.join(session.models_dir, scan_seg.MODEL_DIR, "model.onnx")
        stat = os.stat(path)
        key = (reg.jaw, os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
        cached = item.get("_registration_labels")
        if cached is None or cached[0] != key:
            if progress:
                progress(0.85, "Распознаю зубы на скане для уточнения совмещения")
            labels = scan_seg.DentalModelSeg(session.models_dir).labels(
                scan.vertices, scan.faces, reg.jaw,
                progress=(lambda fraction, message: progress(0.85 + 0.1 * fraction, message)) if progress else None)
            item["_registration_labels"] = (key, labels)
        else:
            labels = cached[1]
        crowns = scan.crowns
        target = session.case.fine_crowns(apply(reg.transform, scan.vertices[crowns]))
        corrected = Target(target.points - reg.edge_shift * target.normals, target.normals)
        targets = tooth_targets(teeth, reg.jaw, corrected)
        T, report = refine(scan.vertices[crowns], scan.normals[crowns], np.asarray(labels)[crowns], targets, reg.transform)
        if report["applied"]:
            # Независимая от номеров зубов проверка всей исходной опоры.
            old = corrected.tree.query(apply(reg.transform, scan.vertices[crowns]))[0]
            new = corrected.tree.query(apply(T, scan.vertices[crowns]))[0]
            if np.median(new) > np.median(old) + MAX_WORSEN_MM or np.quantile(new, 0.9) > np.quantile(old, 0.9) + MAX_WORSEN_MM:
                report.update(applied=False, reason="ухудшилась проверка всей дуги")
            else:
                # Сдвиг эмали сохраняется: переоценка не должна заново поглощать поправку.
                reg = session.case._result(scan, reg.jaw, T, target, reg.edge_shift)
        reg.stats["tooth_refinement"] = report
        return reg
    except Exception:
        # Исключения ONNX имеют собственные типы; их текст может содержать пути.
        # Ошибка необязательной модели не отменяет геометрическое совмещение.
        reg.stats["tooth_refinement"] = {"applied": False, "reason": "локальная модель не смогла уточнить совмещение"}
        reg.warnings.append("Уточнение по нейросети недоступно; сохранено исходное совмещение. Проверьте положение на срезах.")
        return reg
