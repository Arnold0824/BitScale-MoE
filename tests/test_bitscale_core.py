"""Zero-GPU deterministic unit tests for BitScale-MoE core modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.config import load_config
from bitscale_moe.degradations import DEGRADATION_TYPES, apply_degradation
from bitscale_moe.distillation import ForegroundFeatureAlignLoss, O2MToO2OConsistencyLoss
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
from bitscale_moe.fgcal import build_foreground_mask, build_saliency_foreground_mask, calibrate_activation, select_mixed_precision_layers
from bitscale_moe.fusion import Detection, FusionConfig, coverage_aware_fuse
from bitscale_moe.metrics import energy_mj_per_frame, evaluate_detection_metrics, paired_bootstrap_pvalue, summarize_latencies
from bitscale_moe.profiling import parse_tegrastats_line, summarize_tegrastats_log
from bitscale_moe.routing import RouterConfig, calibrate_conformal_threshold, route_tiles
from bitscale_moe.tiling import build_tile_grid, extract_tile_batch, map_boxes_to_global


def test_tile_grid_covers_frame_and_roundtrip_coords() -> None:
    tiles = build_tile_grid(1080, 1920, rows=3, cols=3, overlap=0.15)
    assert len(tiles) == 9
    assert tiles[0].on_left_border and tiles[0].on_top_border
    assert tiles[-1].on_right_border and tiles[-1].on_bottom_border
    # Full coverage check on corners
    assert min(t.x1 for t in tiles) == 0 and max(t.x2 for t in tiles) == 1920
    assert min(t.y1 for t in tiles) == 0 and max(t.y2 for t in tiles) == 1080

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    batch, meta = extract_tile_batch(img, tiles, [4, 8], out_size=640, pad_to_k=4)
    assert batch.shape == (4, 640, 640, 3)
    assert len(meta) == 4 and meta[0][3] == 1.0 and meta[2][3] == 0.0

    # Round-trip a box at tile center
    spec = tiles[4]
    sc, px, py, _ = meta[0]
    cx_g = 0.5 * (spec.x1 + spec.x2)
    cy_g = 0.5 * (spec.y1 + spec.y2)
    box_t = np.array([[(cx_g - spec.x1) * sc + px - 10, (cy_g - spec.y1) * sc + py - 10,
                       (cx_g - spec.x1) * sc + px + 10, (cy_g - spec.y1) * sc + py + 10]], dtype=np.float32)
    box_g = map_boxes_to_global(box_t, spec, sc, px, py)
    assert np.isclose(0.5 * (box_g[0, 0] + box_g[0, 2]), cx_g, atol=1.0)
    assert np.isclose(0.5 * (box_g[0, 1] + box_g[0, 3]), cy_g, atol=1.0)


def test_router_respects_hard_k_cap_and_empty_scene_skips() -> None:
    tiles = build_tile_grid(640, 640, rows=2, cols=2, overlap=0.15)
    cfg = RouterConfig(k_max=2, min_score_threshold=0.05)

    empty = route_tiles(np.zeros((0, 4)), np.zeros((0,)), tiles, 640, 640, cfg, k_budget=4)
    assert empty.selected_indices == []
    assert empty.complexity_signal == 0.0

    # Dense uncertain tiny cluster in tile 0
    boxes = np.tile(np.array([[40.0, 40.0, 52.0, 52.0]], dtype=np.float32), (10, 1))
    scores = np.full((10,), 0.22, dtype=np.float32)
    dec = route_tiles(boxes, scores, tiles, 640, 640, cfg, k_budget=4)
    assert len(dec.selected_indices) <= 2  # hard k_max cap
    assert dec.selected_indices[0] == 0

    q = calibrate_conformal_threshold([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], alpha=0.2)
    assert 0.7 <= q <= 0.9


def test_elastic_k_hysteresis_and_dwell() -> None:
    ctrl = ElasticKController(
        ElasticKConfig(levels=(0, 1, 2, 4), ema_alpha=0.8, thresholds=(0.15, 0.35, 0.60), hysteresis=0.06, min_dwell_frames=3)
    )
    ks = [ctrl.step(0.95) for _ in range(2)]
    assert all(k == 1 for k in ks)  # Held by min_dwell_frames
    assert ctrl.step(0.95) == 4     # Upgraded once dwell satisfied
    ks_drop = [ctrl.step(0.01) for _ in range(2)]
    assert all(k == 4 for k in ks_drop)
    assert ctrl.step(0.01) == 0


def test_coverage_aware_fusion_handoff_and_cross_source_merge() -> None:
    tiles = build_tile_grid(640, 640, rows=2, cols=2, overlap=0.15)
    e1 = [
        Detection(100, 100, 112, 112, 0.60, 0, "e1", -1),  # tiny inside tile 0
        Detection(20, 20, 120, 120, 0.75, 1, "e1", -1),    # large inside tile 0
    ]
    e2 = [
        Detection(100, 100, 112, 112, 0.82, 0, "e2", 0),   # matches tiny E1
        Detection(150, 150, 160, 160, 0.50, 0, "e2", 0),   # new tiny found only by E2
    ]
    fused = coverage_aware_fuse(e1, e2, tiles, [0], FusionConfig(handoff_px=32.0, score_mode="noisy_or"))
    assert len(fused) == 3  # tiny pair merged, large E1 kept, new E2 tiny kept
    pair = [d for d in fused if d.source == "fused" and d.cls_id == 0][0]
    assert np.isclose(pair.score, 1.0 - (1.0 - 0.60 * 0.75) * (1.0 - 0.82), atol=1e-4)
    fused_max = coverage_aware_fuse(e1, e2, tiles, [0], FusionConfig(handoff_px=32.0, score_mode="max"))
    pair_max = [d for d in fused_max if d.source == "fused" and d.cls_id == 0][0]
    assert np.isclose(pair_max.score, 0.82, atol=1e-4)


def test_fgcal_reduces_foreground_quant_error_under_outlier() -> None:
    rng = np.random.default_rng(20261224)
    act = rng.normal(0.0, 0.8, size=(1, 4, 40, 40)).astype(np.float32)
    fg = build_foreground_mask(40, 40, [(0.2, 0.2, 0.25, 0.25)])
    act[0, 0, 0, 0] = 30.0  # background outlier ruins minmax
    fg_w = np.broadcast_to(fg[None, None, :, :], act.shape).copy()

    r_mm = calibrate_activation(act, method="minmax", fg_weights=fg_w)
    r_fg = calibrate_activation(act, method="fgcal_mse", fg_weights=fg_w, fg_importance=0.9)
    assert r_fg.clip_threshold < r_mm.clip_threshold
    assert r_fg.fg_mse < r_mm.fg_mse

    r_kld = calibrate_activation(act, method="fgcal_kld", fg_weights=fg_w, fg_importance=0.8)
    assert r_kld.clip_threshold > 0.0

    kept = select_mixed_precision_layers(
        [
            {"name": "p2", "sensitivity": 2.4, "delta_latency_ms": 0.2},
            {"name": "p3", "sensitivity": 1.2, "delta_latency_ms": 0.3},
            {"name": "p5", "sensitivity": 0.2, "delta_latency_ms": 0.4},
        ],
        max_latency_overhead_ms=0.5,
    )
    assert kept == ["p2", "p3"]


def test_degradations_metrics_distillation_and_tegrastats() -> None:
    rng = np.random.default_rng(20261224)
    img = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    for k in DEGRADATION_TYPES:
        out = apply_degradation(img, k, severity=2, seed=20261224)
        assert out.shape == img.shape and out.dtype == np.uint8

    # Detection metrics check
    gts = {0: np.array([[10, 10, 22, 22, 0], [50, 50, 90, 90, 1]], dtype=np.float32)}
    preds = {0: np.array([[10, 10, 22, 22, 0.9, 0], [50, 50, 90, 90, 0.85, 1]], dtype=np.float32)}
    m = evaluate_detection_metrics(preds, gts, num_classes=2)
    assert np.isclose(m["mAP50"], 1.0)
    assert np.isclose(m["AP50_t"], 1.0)
    assert np.isclose(m["AP50_m"], 1.0)

    lat = summarize_latencies([10.0, 12.0, 14.0, 20.0])
    assert lat["p50_ms"] == pytest.approx(13.0)
    assert energy_mj_per_frame(15.0, 10.0) == pytest.approx(150.0)
    bs = paired_bootstrap_pvalue([0.42, 0.43, 0.41, 0.44], [0.38, 0.39, 0.37, 0.38])
    assert bs["mean_diff"] > 0.0

    # Distillation backward check
    f_loss = ForegroundFeatureAlignLoss(student_ch=16, teacher_ch=32)
    s_f = torch.randn(2, 16, 20, 20, requires_grad=True)
    t_f = torch.randn(2, 32, 40, 40)
    mask = torch.rand(2, 1, 40, 40)
    l1 = f_loss(s_f, t_f, mask)
    l1.backward()
    assert s_f.grad is not None and torch.isfinite(l1)

    o_loss = O2MToO2OConsistencyLoss(temperature=2.0)
    s_l = torch.randn(2, 100, 10, requires_grad=True)
    t_l = torch.randn(2, 100, 10)
    l2 = o_loss(s_l, t_l, torch.ones(2, 100))
    l2.backward()
    assert s_l.grad is not None and torch.isfinite(l2)

    # Orin NX tegrastats parser
    sample = (
        "12-24-2026 21:30:00 RAM 4321/15654MB GR3D_FREQ 88% GPU@54.2C "
        "VDD_IN 14800mW/14200mW VDD_CPU_GPU_CV 8200mW/7900mW VDD_SOC 3100mW/3000mW"
    )
    row = parse_tegrastats_line(sample)
    assert row is not None and row["vdd_in_w"] == pytest.approx(14.8)
    assert row["ram_total_mb"] == pytest.approx(15654.0)
    agg = summarize_tegrastats_log(sample + "\n" + sample)
    assert agg["samples"] == 2.0 and agg["gpu_util_pct_mean"] == pytest.approx(88.0)


def test_all_yaml_configs_load() -> None:
    cfg_dir = ROOT / "configs"
    files = sorted(cfg_dir.glob("*.yaml"))
    assert len(files) == 6
    for f in files:
        c = load_config(f)
        assert c.seed == 20261224


def test_decode_end2end_rtdetr_cxcywh_vs_yolo26_xyxy() -> None:
    from bitscale_moe.trt_runtime import decode_onnx_outputs_single

    # RT-DETR normalized [cx, cy, w, h, score, cls]
    rtd = np.array([[0.5, 0.5, 0.1, 0.2, 0.9, 3.0]], dtype=np.float32)
    d_r = decode_onnx_outputs_single(rtd, (640, 640), scale=1.0, pad_x=0.0, pad_y=0.0, orig_hw=(640, 640), conf_thresh=0.1)
    assert len(d_r) == 1
    assert np.allclose([d_r[0].x1, d_r[0].y1, d_r[0].x2, d_r[0].y2], [288.0, 256.0, 352.0, 384.0], atol=1e-2)
    assert d_r[0].cls_id == 3

    # YOLO26 pixel [x1, y1, x2, y2, score, cls]
    y26 = np.array([[100.0, 120.0, 140.0, 180.0, 0.8, 1.0]], dtype=np.float32)
    d_y = decode_onnx_outputs_single(y26, (640, 640), scale=1.0, pad_x=0.0, pad_y=0.0, orig_hw=(640, 640), conf_thresh=0.1)
    assert len(d_y) == 1
    assert np.allclose([d_y[0].x1, d_y[0].y1, d_y[0].x2, d_y[0].y2], [100.0, 120.0, 140.0, 180.0], atol=1e-2)
    assert d_y[0].cls_id == 1


def test_saliency_foreground_mask_peaks_on_tiny_blob_and_zeros_letterbox() -> None:
    canvas = np.full((128, 128, 3), 114, dtype=np.uint8)
    # Valid interior image area [0, 16, 128, 112] with uniform dark background + one bright 6x6 tiny object
    canvas[16:112, :, :] = 40
    canvas[60:66, 60:66, :] = 230
    mask = build_saliency_foreground_mask(canvas, feat_h=32, feat_w=32, valid_rect_xyxy=(0, 16, 128, 112))
    assert mask.shape == (32, 32)
    assert mask[:4, :].max() == 0.0 and mask[28:, :].max() == 0.0  # letterbox bars zeroed
    assert mask[15:17, 15:17].mean() > 0.5  # tiny object peaks
    assert mask[6:10, 6:10].mean() < 0.05   # flat background suppressed


def test_adaptive_tal_patch_is_exact_zero_diff() -> None:
    import importlib.util
    from ultralytics.utils.tal import TaskAlignedAssigner

    spec = importlib.util.spec_from_file_location("train_experts", ROOT / "scripts" / "train_experts.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(20261224)
    tal = TaskAlignedAssigner(topk=10, num_classes=8, alpha=0.5, beta=6.0)
    bs, na, nc, nmax = 4, 800, 8, 20
    pd_scores = torch.rand(bs, na, nc)
    pd_bboxes = torch.cat([torch.rand(bs, na, 2) * 50, torch.rand(bs, na, 2) * 50 + 60], dim=-1)
    anc_points = torch.rand(na, 2) * 100
    gt_labels = torch.randint(0, nc, (bs, nmax, 1))
    gt_bboxes = torch.cat([torch.rand(bs, nmax, 2) * 50, torch.rand(bs, nmax, 2) * 50 + 60], dim=-1)
    mask_gt = torch.zeros(bs, nmax, 1)
    for i, cnt in enumerate([0, 3, 20, 9]):
        if cnt > 0:
            mask_gt[i, :cnt] = 1.0
            gt_bboxes[i, cnt:] = 0.0

    ref = tal(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
    orig = TaskAlignedAssigner.forward
    try:
        mod._install_adaptive_tal_patch(elem_threshold=1)
        got = tal(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        for a, b in zip(ref, got):
            assert (a.float() - b.float()).abs().max().item() == 0.0
    finally:
        TaskAlignedAssigner.forward = orig
        if hasattr(TaskAlignedAssigner, "_bitscale_adaptive_patched"):
            delattr(TaskAlignedAssigner, "_bitscale_adaptive_patched")


def test_metrics_scale_bin_coco_gtignore_cross_boundary() -> None:
    """Verify P0-1 fix: predictions slightly crossing a scale boundary (15.8 vs 16.2 px) yield exact AP=1.0."""
    # 10 tiny GTs (15.8 x 15.8 = 249.64 < 256, bin 't') + 1 small GT (24 x 24 = 576, bin 's')
    gt_rows = [[i * 40.0, 10.0, i * 40.0 + 15.8, 10.0 + 15.8, 0.0] for i in range(10)]
    gt_rows.append([10.0, 80.0, 34.0, 104.0, 0.0])
    # Predictions for the 10 tiny GTs are 16.2 x 16.2 = 262.44 (area in bin 's', IoU=0.951 with 't' GT!)
    pred_rows = [[i * 40.0, 10.0, i * 40.0 + 16.2, 10.0 + 16.2, 0.90, 0.0] for i in range(10)]
    pred_rows.append([10.0, 80.0, 34.0, 104.0, 0.95, 0.0])
    # Also add an unmatched large FP (50 x 50 = 2500, bin 'm') that must NOT penalize bin 't' or 's'
    pred_rows.append([200.0, 200.0, 250.0, 250.0, 0.80, 0.0])

    m = evaluate_detection_metrics({0: np.array(pred_rows, dtype=np.float32)}, {0: np.array(gt_rows, dtype=np.float32)}, num_classes=1)
    assert m["AP50_t"] == pytest.approx(1.0, abs=1e-6)
    assert m["AP50_s"] == pytest.approx(1.0, abs=1e-6)
    assert m["AP_t"] == pytest.approx(1.0, abs=1e-6)
    assert m["AP_s"] == pytest.approx(1.0, abs=1e-6)


def test_coverage_aware_fuse_arrays_exact_parity() -> None:
    """Verify fast zero-object array fusion matches Detection-based fusion bit-for-bit."""
    from bitscale_moe.fusion import coverage_aware_fuse_arrays

    rng = np.random.default_rng(20261225)
    tiles = build_tile_grid(1080, 1920, 3, 3, 0.15)
    sel = [0, 1, 3, 4]
    e1_dets = []
    for _ in range(120):
        x = float(rng.uniform(0, 1800))
        y = float(rng.uniform(0, 1000))
        w = float(rng.uniform(6, 70))
        h = float(rng.uniform(6, 70))
        e1_dets.append(Detection(x, y, x + w, y + h, float(rng.uniform(0.01, 0.9)), int(rng.integers(0, 5)), "e1", -1))
    e2_dets = []
    # Include deliberate cross-source overlaps with E1 + seam overlaps across tiles
    for ti in sel:
        sp = tiles[ti]
        for k in range(100):
            if k < 15:
                d0 = e1_dets[k]
                x, y, x2, y2 = d0.x1 + 1.0, d0.y1 + 1.0, d0.x2 + 1.0, d0.y2 + 1.0
                c = d0.cls_id
            else:
                x = float(rng.uniform(sp.x1, sp.x2 - 10))
                y = float(rng.uniform(sp.y1, sp.y2 - 10))
                x2 = x + float(rng.uniform(6, 60))
                y2 = y + float(rng.uniform(6, 60))
                c = int(rng.integers(0, 5))
            e2_dets.append(Detection(x, y, x2, y2, float(rng.uniform(0.01, 0.9)), c, "e2", ti))

    e1_arr = np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in e1_dets], dtype=np.float32)
    e2_arr = np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in e2_dets], dtype=np.float32)
    e2_ti = np.asarray([d.tile_index for d in e2_dets], dtype=np.int32)

    for mode in ("noisy_or", "max"):
        fcfg = FusionConfig(score_mode=mode)
        ref = coverage_aware_fuse(e1_dets, e2_dets, tiles, sel, fcfg)
        got = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, sel, fcfg)
        ref_arr = np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in ref], dtype=np.float32)
        assert got.shape == ref_arr.shape
        assert np.allclose(got, ref_arr, atol=1e-6)


def test_kld_hist_no_zero_bin_smearing_and_module_parity() -> None:
    """Verify R2-P0-2 fix: sparse histogram KLD matches Migacz non-zero-only expansion across fgcal & fgcal_trt."""
    from bitscale_moe.fgcal import _kl_divergence_threshold
    from bitscale_moe.fgcal_trt import _hist_kl_threshold

    rng = np.random.default_rng(20261225)
    # Construct sparse positive histogram with many zero bins
    vals = np.concatenate([rng.exponential(0.5, size=5000), np.array([15.0, 20.0])]).astype(np.float32)
    vmax = float(np.max(vals))
    hist, _ = np.histogram(vals, bins=2048, range=(0.0, vmax))
    hist = hist.astype(np.float64)
    a_trt = _hist_kl_threshold(hist, vmax)
    a_np = _kl_divergence_threshold(vals, weights=None, bins=2048)
    assert np.isclose(a_trt, a_np, rtol=1e-6, atol=1e-6)

    # Direct mass-conservation check on a sparse slice
    t = 256
    src_t = hist[:t]
    eidx = np.linspace(0, t, 129)
    q_dist = np.zeros_like(src_t)
    for bi in range(128):
        s, e = int(np.floor(eidx[bi])), int(np.floor(eidx[bi + 1]))
        if e <= s:
            e = min(t, s + 1)
        seg = src_t[s:e]
        nz_mask = seg > 0
        nz = int(np.count_nonzero(nz_mask))
        if nz > 0:
            q_dist[s:e][nz_mask] = seg.sum() / nz
            assert np.isclose(q_dist[s:e].sum(), seg.sum(), rtol=1e-12, atol=1e-12)
            assert np.all(q_dist[s:e][~nz_mask] == 0.0)


def test_paired_coco_bootstrap_absent_class_fps_and_weighted_exactness() -> None:
    """Verify R2-P0-1 fix: dataset-level COCO bootstrap penalizes absent-class FPs and equals naive resample."""
    from bitscale_moe.metrics import (
        eval_coco_cache_weighted,
        paired_coco_bootstrap,
        precompute_coco_bootstrap_cache,
    )

    # 10 images, each has 1 GT box of class i; detector A is exact, detector B adds 10 high-score FPs on absent classes
    gts = {i: np.array([[20.0, 20.0, 40.0, 40.0, float(i)]], dtype=np.float32) for i in range(10)}
    preds_clean = {i: np.array([[20.0, 20.0, 40.0, 40.0, 0.90, float(i)]], dtype=np.float32) for i in range(10)}
    preds_halluc = {}
    for i in range(10):
        rows = [[20.0, 20.0, 40.0, 40.0, 0.90, float(i)]]
        for c in range(10):
            if c != i:
                rows.append([100.0, 100.0, 120.0, 120.0, 0.99, float(c)])
        preds_halluc[i] = np.asarray(rows, dtype=np.float32)

    ca = precompute_coco_bootstrap_cache(preds_clean, gts, num_classes=10, bins=("all", "vt", "t"))
    cb = precompute_coco_bootstrap_cache(preds_halluc, gts, num_classes=10, bins=("all", "vt", "t"))

    # Weighted cache must match naive duplicated-image evaluate_detection_metrics bit-for-bit
    weights = np.array([2, 0, 3, 1, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    fast_m = eval_coco_cache_weighted(cb, weights)
    dup_p, dup_g = {}, {}
    uid = 0
    for idx, w in enumerate(weights):
        for _ in range(int(w)):
            dup_p[uid] = preds_halluc[idx]
            dup_g[uid] = gts[idx]
            uid += 1
    naive_m = evaluate_detection_metrics(dup_p, dup_g, num_classes=10)
    assert np.isclose(fast_m["mAP50"], naive_m["mAP50"], atol=1e-12)
    assert np.isclose(fast_m["mAP50_95"], naive_m["mAP50_95"], atol=1e-12)

    # Dataset-level bootstrap strictly penalizes absent-class FPs and uses finite-sample p-values (> 0)
    res = paired_coco_bootstrap([ca], [cb], metrics=("mAP50", "mAP50_95"), n_boot=500, seed=20261224)
    assert res["mAP50"]["obs_diff"] > 0.70
    assert res["mAP50"]["ci95_low"] > 0.50
    assert res["mAP50"]["p_value"] >= 2.0 / 501.0

    # Also check paired_bootstrap_pvalue finite-sample lower bound
    bs = paired_bootstrap_pvalue([1.0] * 20, [0.0] * 20, n_boot=500, seed=20261224)
    assert bs["p_value"] >= 2.0 / 501.0
