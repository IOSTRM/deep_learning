#!/usr/bin/env python3
import argparse
import os
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as v2
import torchvision.transforms.functional as TF
import npfl138
npfl138.require_version("2526.5.2")
from npfl138.datasets.cags import CAGS

# cfeeccee-08e4-4dfd-8617-4a7931a9fe47; 15afc4cb-2afe-4e94-9808-be25fb39ae83

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epochs_head", default=8, type=int, help="Epochs training only the head.")
parser.add_argument("--epochs_finetune", default=30, type=int, help="Epochs for full fine-tuning.")
parser.add_argument("--lr_head", default=1e-3, type=float, help="LR for head training.")
parser.add_argument("--lr_finetune", default=2e-5, type=float, help="LR for full fine-tuning.")
parser.add_argument("--weight_decay", default=1e-4, type=float, help="Weight decay.")
parser.add_argument("--label_smoothing", default=0.1, type=float, help="Label smoothing.")
parser.add_argument("--model_name", default="vit_base_patch14_dinov2.lvd142m", type=str,
                    help="timm model name. DINOv2 options: "
                         "vit_small_patch14_dinov2.lvd142m (faster), "
                         "vit_base_patch14_dinov2.lvd142m (recommended), "
                         "vit_large_patch14_dinov2.lvd142m (best, slow)")
parser.add_argument("--img_size", default=224, type=int, help="Input image size (use 518 for native DINOv2 res).")
parser.add_argument("--mask_alpha", default=0.9, type=float,
                    help="How strongly to apply the mask. 1.0 = zero background fully, "
                         "0.0 = ignore mask. Values in between blend: img * (alpha*mask + (1-alpha)).")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
parser.add_argument("--mixup_alpha", default=0.4, type=float, help="MixUp alpha (0 to disable).")
parser.add_argument("--cutmix_alpha", default=1.0, type=float, help="CutMix alpha (0 to disable).")
parser.add_argument("--dropout", default=0.3, type=float, help="Dropout before classifier.")
parser.add_argument("--tta", default=5, type=int, help="Test-time augmentation steps (1 = disabled).")


def main(args: argparse.Namespace) -> None:
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    logdir = npfl138.format_logdir("logs/{file-}{timestamp}{-config}", **vars(args))


    cags = CAGS(decode_on_demand=False)


    backbone = timm.create_model(
        args.model_name,
        pretrained=True,
        num_classes=0,
        img_size=args.img_size,
    )
    feature_dim = backbone.num_features

    mean = backbone.pretrained_cfg["mean"]
    std  = backbone.pretrained_cfg["std"]

    print(f"Backbone: {args.model_name}  |  feature_dim={feature_dim}  |  img_size={args.img_size}")


    def apply_mask(image: torch.Tensor, mask: torch.Tensor, alpha: float) -> torch.Tensor:
        """image: [3,H,W] float, mask: [1,H,W] float in [0,1]"""
        weight = alpha * mask + (1.0 - alpha)   # [1,H,W], in [1-alpha, 1]
        return image * weight

    # ── Transforms ────────────────────────────────────────────────────────────
    # NOTE: mask is applied *inside* the collate function, before spatial transforms,
    # so random flips/crops affect image and mask identically.

    # Spatial-only transforms (applied to both image and mask together)
    spatial_aug_train = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomResizedCrop(size=(args.img_size, args.img_size), scale=(0.7, 1.0), antialias=True),
    ])
    spatial_aug_ft = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomResizedCrop(size=(args.img_size, args.img_size), scale=(0.65, 1.0), antialias=True),
    ])
    spatial_eval = v2.Resize((args.img_size, args.img_size), antialias=True)

    # Color/pixel transforms (applied to image only, after mask)
    color_aug_head = v2.Compose([
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        v2.Normalize(mean=mean, std=std),
    ])
    color_aug_ft = v2.Compose([
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        v2.RandAugment(num_ops=2, magnitude=9),
        v2.RandomErasing(p=0.25),
        v2.Normalize(mean=mean, std=std),
    ])
    color_eval = v2.Normalize(mean=mean, std=std)

    # ── Collate functions ─────────────────────────────────────────────────────
    def make_collate(spatial_tfm, color_tfm, use_mask: bool, is_test: bool = False):
        """
        Build a collate function.
        - spatial_tfm is applied to the stacked [4,H,W] image+mask tensor so that
          the same random crop/flip hits both.
        - mask is then split off, applied to the image, and discarded.
        - color_tfm is applied to the masked image only.
        """
        def collate(batch):
            images_out = []
            for ex in batch:
                img  = ex["image"].float() / 255.0
                mask = ex["mask"]


                combined = torch.cat([img, mask], dim=0)
                combined = spatial_tfm(combined)
                img_t  = combined[:3]
                mask_t = combined[3:4]

                if use_mask:
                    img_t = apply_mask(img_t, mask_t, args.mask_alpha)

                img_t = color_tfm(img_t)
                images_out.append(img_t)

            images = torch.stack(images_out)
            if is_test:

                labels = torch.zeros(len(batch), dtype=torch.long)
            else:
                labels = torch.tensor([ex["label"] for ex in batch], dtype=torch.long)
            return images, labels
        return collate

    def make_loader(dataset, spatial_tfm, color_tfm, shuffle, drop_last=False,
                    use_mask=True, is_test=False):
        return torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=shuffle,
            num_workers=0,
            collate_fn=make_collate(spatial_tfm, color_tfm, use_mask=use_mask, is_test=is_test),
            pin_memory=True, drop_last=drop_last,
        )

    train_head_loader = make_loader(cags.train, spatial_aug_train, color_aug_head, shuffle=True,  drop_last=True)
    train_ft_loader   = make_loader(cags.train, spatial_aug_ft,    color_aug_ft,   shuffle=True,  drop_last=True)
    dev_loader        = make_loader(cags.dev,   spatial_eval,      color_eval,     shuffle=False, use_mask=True)
    test_loader       = make_loader(cags.test,  spatial_eval,      color_eval,     shuffle=False, use_mask=True, is_test=True)

    class CAGSModel(nn.Module):
        def __init__(self, backbone, feature_dim, num_classes, dropout):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Dropout(p=dropout),
                nn.Linear(feature_dim, num_classes),
            )

        def forward(self, x):
            return self.head(self.backbone(x))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CAGSModel(backbone, feature_dim, CAGS.LABELS, args.dropout).to(device)


    aug_list = []
    if args.mixup_alpha > 0:
        aug_list.append(v2.MixUp(alpha=args.mixup_alpha, num_classes=CAGS.LABELS))
    if args.cutmix_alpha > 0:
        aug_list.append(v2.CutMix(alpha=args.cutmix_alpha, num_classes=CAGS.LABELS))
    mixup_cutmix = v2.RandomChoice(aug_list) if aug_list else None

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)


    def train_epoch(loader, optimizer, scheduler=None, use_mixup=False):
        model.train()
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if use_mixup and mixup_cutmix is not None:
                hard_labels = labels.clone()
                images, soft_labels = mixup_cutmix(images, labels)
                logits = model(images)
                loss = criterion(logits, soft_labels)
                correct += (logits.detach().argmax(1) == hard_labels).sum().item()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                correct += (logits.detach().argmax(1) == labels).sum().item()

            total += labels.size(0)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        return correct / total

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total   += labels.size(0)
        return correct / total

    best_dev_acc = 0.0
    ckpt_path = "/tmp/best_cags_model.pt"

    def maybe_save(dev_acc):
        nonlocal best_dev_acc
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            torch.save(model.state_dict(), ckpt_path)
            return True
        return False


    print("\n── Phase 1: Training classification head (backbone frozen) ──")
    for p in model.backbone.parameters():
        p.requires_grad = False

    opt_head = torch.optim.AdamW(model.head.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    sched_head = torch.optim.lr_scheduler.OneCycleLR(
        opt_head, max_lr=args.lr_head,
        total_steps=args.epochs_head * len(train_head_loader), pct_start=0.2,
    )

    for epoch in range(1, args.epochs_head + 1):
        tr = train_epoch(train_head_loader, opt_head, sched_head, use_mixup=False)
        dv = evaluate(dev_loader)
        saved = maybe_save(dv)
        print(f"  [Head {epoch:02d}] train={tr:.4f}  dev={dv:.4f}" + ("  ✓" if saved else ""))


    print("\n── Phase 2: Full fine-tuning ──")
    for p in model.backbone.parameters():
        p.requires_grad = True


    all_params = list(model.backbone.named_parameters())
    n = len(all_params)
    early  = [p for _, p in all_params[:n//3]]
    middle = [p for _, p in all_params[n//3: 2*n//3]]
    late   = [p for _, p in all_params[2*n//3:]]

    opt_ft = torch.optim.AdamW([
        {"params": early,                   "lr": args.lr_finetune * 0.2},
        {"params": middle,                  "lr": args.lr_finetune * 0.5},
        {"params": late,                    "lr": args.lr_finetune},
        {"params": model.head.parameters(), "lr": args.lr_finetune * 5},
    ], weight_decay=args.weight_decay)

    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ft, T_max=args.epochs_finetune * len(train_ft_loader), eta_min=1e-7,
    )

    for epoch in range(1, args.epochs_finetune + 1):
        tr = train_epoch(train_ft_loader, opt_ft, sched_ft, use_mixup=True)
        dv = evaluate(dev_loader)
        saved = maybe_save(dv)
        print(f"  [FT   {epoch:02d}] train={tr:.4f}  dev={dv:.4f}" + ("  ✓" if saved else ""))

    print(f"\nBest dev accuracy: {best_dev_acc:.4f}")


    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()


    tta_aug = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomResizedCrop(size=(args.img_size, args.img_size), scale=(0.85, 1.0), antialias=True),
    ])

    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, "cags_classification.txt"), "w", encoding="utf-8") as f:
        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(device)
                logits = model(images)
                for _ in range(args.tta - 1):
                    logits = logits + model(tta_aug(images))
                logits = logits / args.tta
                for pred in logits.argmax(1).cpu().tolist():
                    print(pred, file=f)

    print(f"Predictions saved to {logdir}/cags_classification.txt")


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)