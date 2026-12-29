#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "=== [P1-1A] Complete missing FgCal-MSE & 0-label _sal PTQ cells (COCOeval v2) ==="

# 1. VisDrone YOLO26s: FgCal-MSE (live test of kurtosis selector rule!) + 0-label _sal
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase2/visdrone_yolo26s_120ep_s20261224/weights/best.pt \
  --tag p2_visdrone_yolo26s --num-classes 10 --imgsz 640 \
  --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 200 \
  --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_mse --fg-mode gt

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase2/visdrone_yolo26s_120ep_s20261224/weights/best.pt \
  --tag p2_visdrone_yolo26s --num-classes 10 --imgsz 640 \
  --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 200 \
  --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_kld,fgcal_mse --fg-mode saliency --variant-suffix _sal --skip-mp

# 2. UAVDT E1: FgCal-MSE + 0-label _sal
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/uavdt/uavdt_e1_yolo26n_40ep_s20261224/weights/best.pt \
  --tag uavdt_e1_yolo26n --num-classes 3 --imgsz 640 \
  --calib-manifest data/calibration/uavdt_calib_500.txt --calib-count 200 \
  --val-images data/uavdt/images/val --val-labels data/uavdt/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_mse --fg-mode gt

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/uavdt/uavdt_e1_yolo26n_40ep_s20261224/weights/best.pt \
  --tag uavdt_e1_yolo26n --num-classes 3 --imgsz 640 \
  --calib-manifest data/calibration/uavdt_calib_500.txt --calib-count 200 \
  --val-images data/uavdt/images/val --val-labels data/uavdt/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_kld,fgcal_mse --fg-mode saliency --variant-suffix _sal --skip-mp

# 3. AI-TOD-v2 E1 & E2-P2: 0-label _sal
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/aitodv2/aitodv2_e1_yolo26n_40ep_s20261224/weights/best.pt \
  --tag aitodv2_e1_yolo26n --num-classes 8 --imgsz 640 \
  --calib-manifest data/calibration/aitodv2_calib_500.txt --calib-count 200 \
  --val-images data/aitodv2/images/val --val-labels data/aitodv2/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_kld,fgcal_mse --fg-mode saliency --variant-suffix _sal --skip-mp

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/aitodv2/aitodv2_e2_yolo26n_p2_40ep_s20261224/weights/best.pt \
  --tag aitodv2_e2_yolo26n_p2 --num-classes 8 --imgsz 640 \
  --calib-manifest data/calibration/aitodv2_calib_500.txt --calib-count 200 \
  --val-images data/aitodv2/images/val --val-labels data/aitodv2/labels/val \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --methods fgcal_kld,fgcal_mse --fg-mode saliency --variant-suffix _sal --skip-mp

echo "=== [P1-1B] VisDrone E1 0-label Saliency omega sweep (0.30, 0.50, 0.70; 0.00=base, 0.85=existing) ==="
for pair in "0.30 _sal_w030" "0.50 _sal_w050" "0.70 _sal_w070"; do
  set -- $pair
  w="$1"; sfx="$2"
  "$PY" scripts/run_fgcal_trt_benchmark.py \
    --weights runs/phase1/visdrone_p1_e1_yolo26n_120ep_s20261224/weights/best.pt \
    --tag p1_e1_yolo26n --num-classes 10 --imgsz 640 \
    --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 200 \
    --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
    --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
    --methods fgcal_kld,fgcal_mse --fg-mode saliency --fg-importance "$w" --variant-suffix "$sfx" --skip-mp
done

echo "=== [P1-1C] RT-DETR-L 0-label Saliency FgCal-MSE-Sal ==="
"$PY" - <<'PY'
import copy, json, sys, time
from pathlib import Path
import cv2, numpy as np, onnx
from onnx import TensorProto, helper
import onnxruntime as ort

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from bitscale_moe.fgcal import build_saliency_foreground_mask
from bitscale_moe.fgcal_trt import DualHistStats, _eligible_conv_nodes, build_trt_qdq_engine, export_fgcal_qdq_onnx, load_dual_hist_stats, save_dual_hist_stats
from run_rtdetr_ptq_check import _eval_rtdetr_stretch, _stretch_nchw, _save_json

eng_dir = Path("engines/fgcal_trt")
out_p = Path("outputs/fgcal_trt/p1_rtdetr_l_stretch_summary.json")
base_onnx = eng_dir / "p1_rtdetr_l_b1_640.onnx"
calib_imgs = [Path(ln.strip()) for ln in Path("data/calibration/visdrone_calib_500.txt").read_text().splitlines() if ln.strip()][:200]
val_paths = sorted(Path("data/visdrone/images/val").glob("*.jpg"))
lbl_dir = Path("data/visdrone/labels/val")

stats_p = eng_dir / "p1_rtdetr_l_stretch_dual_hist_200_sal.npz"
if stats_p.exists():
    stats = load_dual_hist_stats(stats_p)
else:
    base = onnx.load(str(base_onnx))
    act_names = sorted({n.input[0] for n in _eligible_conv_nodes(base, ())})
    inst = copy.deepcopy(base)
    existing = {o.name for o in inst.graph.output}
    for an in act_names:
        if an not in existing:
            inst.graph.output.append(helper.make_tensor_value_info(an, TensorProto.FLOAT, None))
    in_name = base.graph.input[0].name
    sess = ort.InferenceSession(inst.SerializeToString(), providers=["CPUExecutionProvider"])
    stats = {an: DualHistStats(num_bins=2048) for an in act_names}
    for ip in calib_imgs:
        im = cv2.imread(str(ip))
        if im is not None:
            for an, arr in zip(act_names, sess.run(act_names, {in_name: _stretch_nchw(im, 640)})):
                stats[an].observe_max(float(np.max(np.abs(arr))))
    for ip in calib_imgs:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        rs_bgr = cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR)
        mcache = {}
        for an, arr in zip(act_names, sess.run(act_names, {in_name: _stretch_nchw(im, 640)})):
            if arr.ndim == 4:
                key = (arr.shape[-2], arr.shape[-1])
                if key not in mcache:
                    mcache[key] = build_saliency_foreground_mask(rs_bgr, key[0], key[1], valid_rect_xyxy=(0, 0, 640, 640))
                stats[an].accumulate(arr, mcache[key])
    save_dual_hist_stats(stats, stats_p)

state = json.loads(out_p.read_text())
ox = eng_dir / "p1_rtdetr_l_str_qdq_fgcal_mse_sal.onnx"
eg = eng_dir / "p1_rtdetr_l_str_qdq_fgcal_mse_sal.engine"
rep = export_fgcal_qdq_onnx(base_onnx, ox, stats, method="fgcal_mse", fg_importance=0.85, exclude_keys=())
if not eg.exists():
    build_trt_qdq_engine(ox, eg, workspace_gb=4)
m, lat = _eval_rtdetr_stretch(eg, val_paths, lbl_dir)
state["variants"]["qdq_fgcal_mse_sal"] = {"engine_mb": round(eg.stat().st_size / 1e6, 2), "q_convs": rep["quantized_convs"], "total_convs": rep["total_convs"], "metrics": m, "latency_ms": lat}
_save_json(out_p, state)
print(f"  [rtdetr qdq_fgcal_mse_sal] mAP50={m['mAP50']:.4f} 95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}", flush=True)
PY
echo "=== P1-1 MISSING PTQ CELLS COMPLETE ==="
