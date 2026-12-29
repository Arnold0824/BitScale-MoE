#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p outputs/phase2/baselines outputs/fgcal_trt engines/phase2

echo "================================================================="
echo " [1/4] VisDrone Fair Baseline: YOLO26s@640 (9.5M, 120ep, B=32, s=20261224)"
echo "================================================================="
if [ ! -f runs/phase2/visdrone_yolo26s_120ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/visdrone_bitscale.yaml \
    --role baseline \
    --model yolo26s.pt \
    --data-yaml data/visdrone/visdrone.yaml \
    --epochs 120 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 40 \
    --seed 20261224 \
    --project runs/phase2 \
    --name visdrone_yolo26s_120ep_s20261224 \
    2>&1 | tee outputs/phase2/baselines/visdrone_yolo26s_120ep.log
fi

echo "================================================================="
echo " [2/4] VisDrone Fair Baseline: YOLO26s@640 TRT10 FP16 + INT8 PTQ"
echo "================================================================="
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase2/visdrone_yolo26s_120ep_s20261224/weights/best.pt \
  --tag p2_visdrone_yolo26s \
  --num-classes 10 \
  --calib-manifest data/calibration/visdrone_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode gt \
  --mp-exclude "model.0/,model.10/,model.23/" \
  --val-images data/visdrone/images/val \
  --val-labels data/visdrone/labels/val \
  --methods "kld,mse,fgcal_kld" \
  2>&1 | tee outputs/fgcal_trt/p2_visdrone_yolo26s.log

echo "================================================================="
echo " [3/4] VisDrone Fair Baseline: YOLOv11n@640 (prior-gen NMS, 120ep, B=32)"
echo "================================================================="
if [ ! -f runs/phase2/visdrone_yolo11n_120ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/visdrone_bitscale.yaml \
    --role baseline \
    --model yolo11n.pt \
    --data-yaml data/visdrone/visdrone.yaml \
    --epochs 120 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 40 \
    --seed 20261224 \
    --project runs/phase2 \
    --name visdrone_yolo11n_120ep_s20261224 \
    2>&1 | tee outputs/phase2/baselines/visdrone_yolo11n_120ep.log
fi

echo "================================================================="
echo " [4/4] VisDrone YOLOv11n@640 TRT10 FP16 + Implicit Entropy Eval"
echo "================================================================="
"$PY" - <<'PY'
import json, sys, time
from pathlib import Path
sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx
from phase0_probe import eval_single_engine_on_val

w = Path("runs/phase2/visdrone_yolo11n_120ep_s20261224/weights/best.pt")
out_dir = Path("engines/phase2")
ox = out_dir / "visdrone_yolo11n_b1_640.onnx"
if not ox.exists():
    # Export with nms=False and let eval_single_engine_on_val mode='auto' handle raw [1, 4+nc, 8400] with standard NMS!
    export_ultralytics_static_onnx(w, ox, imgsz=640, batch=1, opset=17, simplify=True, nms=False)

calib_imgs = [Path(ln.strip()) for ln in Path("data/calibration/visdrone_calib_500.txt").read_text().splitlines() if ln.strip()][:200]
val_dir = Path("data/visdrone/images/val")
lbl_dir = Path("data/visdrone/labels/val")
val_paths = sorted(p for p in val_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

res = {"weights": str(w), "variants": {}}
for label, prec, cal in (("fp16", "fp16", None), ("trt_implicit_entropy", "int8", "entropy"), ("trt_implicit_minmax", "int8", "minmax")):
    eng = out_dir / f"visdrone_yolo11n_{label}.engine"
    if not eng.exists():
        build_trt_engine(ox, eng, precision=prec, calib_images=calib_imgs if prec == "int8" else None, calib_cache=out_dir / f"visdrone_yolo11n_{label}.calib", calibrator=cal or "entropy")
    m, lat, sh = eval_single_engine_on_val(eng, val_paths, lbl_dir, val_dir, 10, imgsz=640, conf_thresh=0.001, mode="auto")
    res["variants"][label] = {
        "engine_mb": round(eng.stat().st_size / 1e6, 2),
        "output_shape": sh,
        "metrics": {k: round(v, 5) for k, v in m.items()},
        "latency_ms": {k: round(v, 3) for k, v in lat.items()},
    }
    print(f"  [yolo11n {label:22s}] mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
Path("outputs/phase2/baselines/visdrone_yolo11n_trt_summary.json").write_text(json.dumps(res, indent=2))
PY

echo "=== PHASE 2 FAST FAIR BASELINES DONE ==="
