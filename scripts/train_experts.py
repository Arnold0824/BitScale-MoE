#!/usr/bin/env python3
"""Train E1 (Global Scout, no P2), E2 (Foveated Tiny Expert, with P2), or baseline detectors on RTX 4090."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.config import load_config
from bitscale_moe.detectors import load_ultralytics_model


def _enable_tf32() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def _install_adaptive_tal_patch(elem_threshold: int = 80_000_000) -> None:
    """Exact mathematically-equivalent per-image TaskAlignedAssigner fallback triggered BEFORE WSL2 paging.

    Ultralytics already retries TAL per-image on CUDA OOM; on WSL2 unified memory, VRAM spills into host swap
    long before CUDA OOM fires. Triggering the same exact `last_gt_idx` per-image loop proactively when
    `bs * n_max_boxes * num_anchors > elem_threshold` guarantees identical outputs (max_diff == 0.0) while
    keeping peak VRAM under 14 GiB at bs=32 on dense tiny-object P2 models (34k anchors/img).
    """
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner

    if getattr(TaskAlignedAssigner, "_bitscale_adaptive_patched", False):
        return
    orig_fwd = TaskAlignedAssigner.forward

    @torch.no_grad()
    def adaptive_fwd(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        bs, na, _ = pd_scores.shape
        nmax = gt_bboxes.shape[1]
        if bs > 1 and nmax > 0 and bs * nmax * na > elem_threshold:
            self.bs, _, self.num_classes = pd_scores.shape
            self.n_max_boxes = nmax
            last_gt_idx = (
                mask_gt.squeeze(-1)
                .bool()
                .mul(torch.arange(1, nmax + 1, device=mask_gt.device))
                .amax(1)
                .clamp_(min=1)
                .tolist()
            )
            self.bs = 1
            results = None
            try:
                for i, self.n_max_boxes in enumerate(last_gt_idx):
                    r = self._forward(
                        pd_scores[i : i + 1],
                        pd_bboxes[i : i + 1],
                        anc_points,
                        gt_labels[i : i + 1, : self.n_max_boxes],
                        gt_bboxes[i : i + 1, : self.n_max_boxes],
                        mask_gt[i : i + 1, : self.n_max_boxes],
                        **{k: v[i : i + 1] for k, v in extra.items()},
                    )
                    if results is None:
                        results = tuple(x.new_empty((bs, *x.shape[1:])) for x in r)
                    for o, x in zip(results, r):
                        o[i] = x[0]
            finally:
                self.bs, self.n_max_boxes = bs, nmax
            return results
        return orig_fwd(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra)

    TaskAlignedAssigner.forward = adaptive_fwd
    TaskAlignedAssigner._bitscale_adaptive_patched = True
    print(f"[tal] Enabled exact adaptive per-image TAL guard (elem_threshold={elem_threshold:,})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--role", choices=["e1", "e2", "baseline"], required=True)
    ap.add_argument("--model", type=str, default=None, help="Override model yaml/pt (e.g. yolo26n.pt, yolo26n-p2.yaml, rtdetr-l.pt)")
    ap.add_argument("--pretrained", type=str, default=None, help="Optional pretrained .pt weights to transfer into a .yaml architecture.")
    ap.add_argument("--data-yaml", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="Batch size (-1 enables Ultralytics AutoBatch).")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--cache", type=str, default="ram", choices=["ram", "disk", "false"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--optimizer", type=str, default=None, help="Override Ultralytics optimizer (e.g. AdamW, SGD, auto).")
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--lrf", type=float, default=None)
    ap.add_argument("--cos-lr", action="store_true")
    ap.add_argument("--mosaic", type=float, default=None)
    ap.add_argument("--close-mosaic", type=int, default=None)
    ap.add_argument("--adaptive-tal", action="store_true", help="Enable exact proactive per-image TAL fallback to avoid WSL2 VRAM paging on dense tiny-object batches.")
    ap.add_argument("--tal-elem-threshold", type=int, default=80_000_000)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--project", type=str, default=str(ROOT / "runs"))
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--dry-run-build", action="store_true", help="Build architecture & print params/stride without training.")
    args = ap.parse_args()

    _enable_tf32()
    if args.adaptive_tal:
        _install_adaptive_tal_patch(elem_threshold=args.tal_elem_threshold)
    cfg = load_config(args.config)
    train_cfg = cfg.extra.get("train", {})
    model_spec = args.model or (cfg.e1_model if args.role == "e1" else cfg.e2_model)
    pretrained_spec = args.pretrained
    if pretrained_spec is None and args.role == "e2":
        pretrained_spec = cfg.extra.get("e2_pretrained")
    elif pretrained_spec is None and args.role == "e1":
        pretrained_spec = cfg.extra.get("e1_pretrained")

    data_yaml = args.data_yaml or train_cfg.get("data_yaml")
    seed = args.seed if args.seed is not None else cfg.seed
    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs_e1" if args.role == "e1" else "epochs_e2", 120))
    batch = args.batch if args.batch is not None else int(train_cfg.get("batch_e1" if args.role == "e1" else "batch_e2", 32))
    imgsz = args.imgsz if args.imgsz is not None else int(train_cfg.get("imgsz_e1" if args.role == "e1" else "imgsz_e2", 640))
    workers = args.workers if args.workers is not None else int(train_cfg.get("workers", 8))
    cache_arg: bool | str = False if args.cache == "false" else args.cache
    run_name = args.name or f"{cfg.dataset_name}_{args.role}_{Path(model_spec).stem}_s{seed}"

    model = load_ultralytics_model(model_spec)
    if pretrained_spec and str(model_spec).lower().endswith(".yaml"):
        print(f"Transferring pretrained weights {pretrained_spec} -> {model_spec}")
        model = model.load(pretrained_spec)

    n_params = sum(p.numel() for p in model.model.parameters())
    stride = getattr(model.model, "stride", None)
    stride_list = stride.tolist() if hasattr(stride, "tolist") else str(stride)
    print(f"[build] model={model_spec} pretrained={pretrained_spec} params={n_params:,} stride={stride_list}")

    if args.dry_run_build:
        model.info()
        print(f"[dry-run-build] role={args.role} seed={seed} imgsz={imgsz} batch={batch} cache={cache_arg}")
        return

    if not data_yaml:
        raise ValueError("data_yaml must be set via --data-yaml or config train.data_yaml")

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=args.device,
        seed=seed,
        deterministic=False if args.role == "baseline" and "rtdetr" in str(model_spec).lower() else True,
        workers=workers,
        cache=cache_arg,
        patience=args.patience,
        amp=bool(train_cfg.get("amp", True)),
        project=str(Path(args.project).resolve()),
        name=run_name,
        exist_ok=True,
    )
    if args.optimizer is not None:
        train_kwargs["optimizer"] = args.optimizer
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0
    if args.lrf is not None:
        train_kwargs["lrf"] = args.lrf
    if args.cos_lr:
        train_kwargs["cos_lr"] = True
    if args.mosaic is not None:
        train_kwargs["mosaic"] = args.mosaic
    if args.close_mosaic is not None:
        train_kwargs["close_mosaic"] = args.close_mosaic
    results = model.train(**train_kwargs)
    elapsed_s = time.perf_counter() - t0
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    save_dir = Path(getattr(results, "save_dir", Path(args.project) / run_name))
    manifest = {
        "project": cfg.project_name,
        "dataset": cfg.dataset_name,
        "role": args.role,
        "model_spec": model_spec,
        "pretrained": pretrained_spec if str(model_spec).lower().endswith(".yaml") else None,
        "params": n_params,
        "stride": stride_list,
        "data_yaml": data_yaml,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "cache": cache_arg,
        "gpu_name": gpu_name,
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": round(elapsed_s, 1),
        "best_pt": str((save_dir / "weights" / "best.pt").resolve()),
        "last_pt": str((save_dir / "weights" / "last.pt").resolve()),
        "results_dict": {k: float(v) for k, v in getattr(results, "results_dict", {}).items()},
    }
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
