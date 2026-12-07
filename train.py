#!/usr/bin/env python3
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import util.misc as utils
from datasets.cxr8_wsod import Cxr8WsodDataset, Cxr8WsodPaths
from engine import evaluate_ashmil, train_one_epoch_ashmil
from models.ashmil import ASHMIL, ASHMILConfig

CLASS_NAMES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"]
PRIOR_HW = (36, 36)
SPLIT_DIR = Path("data/cxr8/cxr8_split")
SELECT_METRIC = "loc_map_10_50"  # val localization mAP@IoU0.1-0.5


def collate_ashmil(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def get_args_parser():
    p = argparse.ArgumentParser(add_help=False)
    # data
    p.add_argument("--image_dir", type=str, default="/path/to/datasets/CXR8/images")
    p.add_argument("--prior_dir", type=str, default="/path/to/datasets/CXR8/cxas_mask_36")
    p.add_argument("--hflip_p", type=float, default=0.5)
    p.add_argument("--exclude_ann", type=str, action="append", default=None,
                   help="COCO json whose images are excluded from training/val (repeatable). "
                        "Default: instances_test2017.json (test448). The --loc_val_ann images are always excluded.")
    # run
    p.add_argument("--output_dir", type=str, default="outputs/ashmil")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--resume", type=str, default="", help="checkpoint_last.pth to resume from.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--print_freq", type=int, default=10)
    # optimization
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_drop", type=int, default=40, help="StepLR step size (epochs), gamma 0.1.")
    p.add_argument("--clip_max_norm", type=float, default=0.1)
    p.add_argument("--early_stop_patience", type=int, default=5,
                   help="Stop after this many consecutive epochs without a new best val point (0 = off).")
    p.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    # model
    p.add_argument("--alpha_logit_center", action="store_true")
    # localization validation (checkpoint selection)
    p.add_argument("--loc_val_ann", type=str, default="data/cxr8/coco_det/annotations/instances_val2017.json")
    p.add_argument("--loc_val_every", type=int, default=1, help="Validate at the end of every N-th epoch.")
    p.add_argument("--loc_val_every_steps", type=int, default=0, help="If >0, also validate every N training steps.")
    p.add_argument("--loc_val_dense_every_steps", type=int, default=0,
                   help="If >0, validate every M steps while the GLOBAL step is < --loc_val_dense_until_step.")
    p.add_argument("--loc_val_dense_until_step", type=int, default=0)
    p.add_argument("--loc_iou_thrs", type=str, default="0.1,0.2,0.3,0.4,0.5")
    p.add_argument("--loc_score_thresh", type=float, default=0.0)
    p.add_argument("--loc_mass_thresh", type=float, default=0.1)
    p.add_argument("--loc_topk_per_class", type=int, default=200)
    p.add_argument("--loc_tau", type=float, default=0.8, help="Top-mass ratio for evidence-map binarization.")
    p.add_argument("--loc_min_pixels", type=int, default=16)
    return p


def main(args):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    torch.backends.cudnn.benchmark = True

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    cfg = ASHMILConfig(num_classes=8, alpha_logit_center=bool(args.alpha_logit_center))
    model = ASHMIL(cfg, freeze_backbone=True).to(device)

    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop, gamma=0.1)

    start_epoch = 0
    best_score = -float("inf")
    best_epoch = -1
    no_improve = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        best_epoch = ckpt.get("best_epoch", best_epoch)
        no_improve = int(ckpt.get("no_improve", 0))
        print(f"[Resume] from epoch {start_epoch} (best {SELECT_METRIC}={best_score:.6f} at {best_epoch})", flush=True)

    # ---- data ----
    if args.exclude_ann is None:
        args.exclude_ann = ["data/cxr8/coco_det/annotations/instances_test2017.json"]
    split_dir = SPLIT_DIR
    # Localization-validation images are never used for training.
    exclude_anns = list(args.exclude_ann) + [args.loc_val_ann]
    exclude_files = set()
    for ann in exclude_anns:
        ann_p = Path(ann)
        if not ann_p.exists():
            raise FileNotFoundError(f"annotation not found: {ann_p}")
        for im in json.loads(ann_p.read_text()).get("images", []):
            exclude_files.add(str(im["file_name"]))

    def _paths(csv_name):
        return Cxr8WsodPaths(image_dir=Path(args.image_dir), split_csv=split_dir / csv_name,
                             prior_dir=Path(args.prior_dir))

    ds_train = Cxr8WsodDataset(_paths("train_list_detection_811_train.csv"), fixed_size=0,
                               prior_hw=PRIOR_HW, hflip_p=args.hflip_p, is_train=True,
                               return_pil=True, exclude_files=sorted(exclude_files))
    ds_val = Cxr8WsodDataset(_paths("train_list_detection_811_val.csv"), fixed_size=0,
                             prior_hw=PRIOR_HW, hflip_p=0.0, is_train=False,
                             return_pil=True, exclude_files=sorted(exclude_files))
    if args.distributed:
        sampler_train = torch.utils.data.DistributedSampler(ds_train)
        sampler_val = torch.utils.data.DistributedSampler(ds_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(ds_train)
        sampler_val = torch.utils.data.SequentialSampler(ds_val)
    loader_kw = dict(num_workers=args.num_workers, pin_memory=True, collate_fn=collate_ashmil,
                     persistent_workers=(args.num_workers > 0),
                     prefetch_factor=2 if args.num_workers > 0 else None)
    data_loader_train = DataLoader(ds_train, batch_size=args.batch_size, sampler=sampler_train,
                                   drop_last=True, **loader_kw)
    data_loader_val = DataLoader(ds_val, batch_size=args.batch_size, sampler=sampler_val,
                                 drop_last=False, **loader_kw)

    # ---- localization validation ----
    loc_val_cache = {}

    def run_loc_val() -> dict:
        from pycocotools.coco import COCO

        from models.postprocess import postprocess_ashmil_detections
        from util.cxr8_coco_heldout import CxrCocoHeldout, collate_cxr_coco_heldout
        from util.detailed_eval import (compute_detailed_localization_report, flatten_overall_metrics,
                                        parse_iou_thresholds, with_required_iou_thresholds)

        # Build the val COCO/loader once (re-creating persistent-worker loaders leaks file descriptors).
        if not loc_val_cache:
            ann_path = Path(args.loc_val_ann)
            loc_val_cache["coco"] = COCO(str(ann_path))
            loc_val_cache["dl"] = DataLoader(
                CxrCocoHeldout(ann_path, Path(args.image_dir), Path(args.prior_dir)),
                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True,
                collate_fn=collate_cxr_coco_heldout, drop_last=False,
                persistent_workers=(args.num_workers > 0), prefetch_factor=2 if args.num_workers > 0 else None,
            )
        coco, loc_dl = loc_val_cache["coco"], loc_val_cache["dl"]

        name_to_id = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
        class_to_catid = [name_to_id[n] if n in name_to_id else name_to_id["Infiltrate"] for n in CLASS_NAMES]

        dets = []
        model.eval()
        with torch.no_grad():
            for images, priors, meta in loc_dl:
                out = model(images, priors=priors.to(device, non_blocking=True), return_attn=True)
                preds = postprocess_ashmil_detections(
                    out, score_thresh=args.loc_score_thresh, mass_thresh=float(args.loc_mass_thresh),
                    topk_per_class=args.loc_topk_per_class, tau=args.loc_tau, min_pixels=args.loc_min_pixels,
                    image_sizes=[m["size"] for m in meta],
                )
                for m, r in zip(meta, preds):
                    for (x1, y1, x2, y2), sc, li in zip(r["boxes"].cpu().tolist(), r["scores"].cpu().tolist(),
                                                        r["labels"].cpu().tolist()):
                        dets.append({"image_id": int(m["image_id"]), "category_id": int(class_to_catid[int(li)]),
                                     "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], "score": float(sc)})
        try:
            coco_dt = coco.loadRes(dets)
        except Exception:
            coco_dt = coco.loadRes([])
        iou_thrs = with_required_iou_thresholds(parse_iou_thresholds(args.loc_iou_thrs))
        report = compute_detailed_localization_report(coco, coco_dt, iou_thrs)
        stats = dict(flatten_overall_metrics(report["overall"]))
        aps = [float(report["overall"][k]["ap"]) for k in ("0.10", "0.20", "0.30", "0.40", "0.50")
               if k in report["overall"] and report["overall"][k]["ap"] == report["overall"][k]["ap"]]
        if aps:
            stats[SELECT_METRIC] = float(sum(aps) / len(aps))
        model.train()
        return stats

    # Log a val point (step=None: end of epoch); save checkpoint_best.pth when the val mAP improves.
    def record_val_point(stats: dict, *, epoch: int, step) -> None:
        nonlocal best_score, best_epoch
        epoch_value = epoch + (1.0 if step is None else step / max(1, len(data_loader_train)))
        if utils.is_main_process():
            with (out_dir / "localization_history.jsonl").open("a") as f:
                f.write(json.dumps({"epoch": epoch, "step": step, "epoch_frac": epoch_value,
                                    **{k: float(v) for k, v in stats.items()}}) + "\n")
        if SELECT_METRIC not in stats:
            return
        score = float(stats[SELECT_METRIC])
        print(f"[Val] epoch={epoch_value:.2f} {SELECT_METRIC}={score:.4f} (best {best_score:.4f})", flush=True)
        if score > best_score + float(args.early_stop_min_delta):
            best_score, best_epoch = score, float(epoch_value)
            print(f"[Checkpoint] new best {SELECT_METRIC}={score:.6f} at epoch={epoch_value:.2f}", flush=True)
            if utils.is_main_process():
                torch.save({"model": model.state_dict(), "epoch": epoch, "step": step,
                            "selection_metric": SELECT_METRIC, "selection_score": score, "loc_stats": stats,
                            "args": vars(args)}, out_dir / "checkpoint_best.pth")

    def make_step_hook(epoch: int):
        if not (args.loc_val_ann and int(args.loc_val_every_steps) > 0):
            return None

        def hook(step: int) -> None:
            global_step = epoch * len(data_loader_train) + step
            every = int(args.loc_val_every_steps)
            if int(args.loc_val_dense_every_steps) > 0 and global_step < int(args.loc_val_dense_until_step):
                every = int(args.loc_val_dense_every_steps)
            if step == 0 or step % every != 0:
                return
            record_val_point(run_loc_val(), epoch=epoch, step=step)

        return hook

    # ---- training loop ----
    for epoch in range(start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)
        best_before = best_score
        train_stats = train_one_epoch_ashmil(model, data_loader_train, optimizer, device, epoch,
                                             max_norm=args.clip_max_norm, print_freq=args.print_freq,
                                             step_hook=make_step_hook(epoch))
        lr_scheduler.step()
        val_stats = evaluate_ashmil(model, data_loader_val, device, print_freq=args.print_freq)

        loc_stats = {}
        if args.loc_val_ann and args.loc_val_every > 0 and epoch % args.loc_val_every == 0:
            loc_stats = run_loc_val()
            record_val_point(loc_stats, epoch=epoch, step=None)  # epoch-end point
        # Early stopping: an epoch counts as "no improvement" if none of its val points (step or end) set a new best.
        if best_score > best_before:
            no_improve = 0
        else:
            no_improve += 1

        if utils.is_main_process():
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "lr_scheduler": lr_scheduler.state_dict(), "epoch": epoch, "args": vars(args),
                        "train_stats": train_stats, "val_stats": val_stats, "loc_stats": loc_stats,
                        "best_epoch": best_epoch, "best_score": best_score, "no_improve": no_improve},
                       out_dir / "checkpoint_last.pth")
        if args.early_stop_patience > 0 and no_improve >= int(args.early_stop_patience):
            print(f"[EarlyStop] epoch={epoch} patience={args.early_stop_patience} no_improve={no_improve} "
                  f"(best {SELECT_METRIC}={best_score:.6f} at epoch {best_epoch})", flush=True)
            break
    print(f"[Done] best {SELECT_METRIC}={best_score:.6f} at epoch {best_epoch} -> {out_dir / 'checkpoint_best.pth'}")


if __name__ == "__main__":
    # Raise the soft open-file limit (tmux/login shells often start at 1024).
    try:
        import resource

        _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if _soft < _hard:
            resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
    except Exception:
        pass
    # TORCH_SHARING_STRATEGY=file_system (set in scripts/common.sh) avoids intermittent "received 0 items of ancdata" DataLoader crashes.
    if os.environ.get("TORCH_SHARING_STRATEGY"):
        import torch.multiprocessing as _mp

        _mp.set_sharing_strategy(os.environ["TORCH_SHARING_STRATEGY"])
    parser = argparse.ArgumentParser("ASH-MIL trainer", parents=[get_args_parser()])
    main(parser.parse_args())
