#!/usr/bin/env python3
import argparse
import datetime
import os
import re
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2 as v2
from torchvision.ops import batched_nms
from torch.utils.data import DataLoader

import timm

import bboxes_utils
import npfl138

# cfeeccee-08e4-4dfd-8617-4a7931a9fe47; 15afc4cb-2afe-4e94-9808-be25fb39ae83
warnings.filterwarnings("ignore")

npfl138.require_version("2526.6")
from npfl138.datasets.svhn import SVHN
from npfl138 import TrainableModule, TransformedDataset

# --------------------
# Arguments
# --------------------
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=64, type=int)
parser.add_argument("--epochs", default=10, type=int)
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--threads", default=0, type=int)
parser.add_argument("--lr", default=0.001, type=float)

# --------------------
# Constants
# --------------------
NUM_ANCHORS = 196
IMAGE_SIZE = 224
ANCHOR_SIZE = 16

# --------------------
# Anchor generation
# --------------------
def get_anchors(size, step):
    return torch.tensor([
        [y, x, y + step, x + step]
        for y in range(0, size, step)
        for x in range(0, size, step)
    ])

anchors = get_anchors(IMAGE_SIZE, ANCHOR_SIZE)

# --------------------
# Shared subnet
# --------------------
class HeadSubnet(nn.Module):
    def __init__(self, out_channels):
        super().__init__()

        layers = []
        for _ in range(3):
            layers += [
                nn.Conv2d(112, 112, 3, padding=1),
                nn.BatchNorm2d(112),
                nn.ReLU()
            ]

        layers.append(nn.Conv2d(112, out_channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, output_dim):
        x = self.net(x)
        b, c, h, w = x.shape
        return x.permute(0, 2, 3, 1).reshape(b, NUM_ANCHORS, output_dim)

# --------------------
# Model
# --------------------
class SVHNDetector(TrainableModule):
    def __init__(self, backbone, feature_level=3):
        super().__init__()

        self.backbone = backbone
        self.feature_level = feature_level

        self.cls_head = HeadSubnet(SVHN.LABELS)
        self.box_head = HeadSubnet(4)

        # Freeze backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x):
        _, features = self.backbone.forward_intermediates(x)
        feat = features[self.feature_level]

        cls = self.cls_head(feat, SVHN.LABELS)
        box = self.box_head(feat, 4)

        return cls, box

    def compute_loss(self, y_pred, y, *xs):
        cls_pred, box_pred = y_pred
        cls_target, box_target, mask = y

        mask = mask.bool()

        cls_loss = torchvision.ops.sigmoid_focal_loss(
            cls_pred, cls_target, reduction="mean"
        )

        box_loss = F.smooth_l1_loss(
            box_pred[mask],
            box_target[mask],
            reduction="sum"
        ) / mask.sum().clamp(min=1)

        return cls_loss + box_loss

# --------------------
# Transforms
# --------------------
def resize_image(image):
    return torchvision.transforms.functional.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

def prepare_example(example):
    img = example["image"]
    H, W = img.shape[1:]

    img_resized = resize_image(img)
    img_resized = transforming(img_resized)

    scale = np.array([H, W, H, W])
    bboxes = example["bboxes"] / scale * IMAGE_SIZE

    cls, boxes = bboxes_utils.bboxes_training(
        anchors, example["classes"], bboxes, iou_threshold=0.5
    )

    cls = torch.tensor(cls, dtype=torch.long)
    boxes = torch.tensor(boxes, dtype=torch.float32)

    one_hot = F.one_hot(cls, SVHN.LABELS + 1)[:, 1:].float()
    mask = (cls > 0).float()

    return img_resized.float(), (one_hot, boxes, mask)

def prepare_test_example(example):
    return resize_image(example["image"])

# --------------------
# Main
# --------------------
def main(args):
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    args.logdir = os.path.join(
        "logs",
        "{}-{}-{}".format(
            os.path.basename(globals().get("__file__", "notebook")),
            datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
            ",".join("{}={}".format(k, v) for k, v in vars(args).items()),
        ),
    )

    svhn = SVHN(decode_on_demand=False)

    train_ds = TransformedDataset(svhn.train)
    dev_ds = TransformedDataset(svhn.dev)

    train_ds.transform = prepare_example
    dev_ds.transform = prepare_example

    train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    dev = DataLoader(dev_ds, batch_size=args.batch_size)

    backbone = timm.create_model(
        "tf_efficientnetv2_b0.in1k",
        pretrained=True,
        num_classes=0
    )

    global transforming
    transforming = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=backbone.pretrained_cfg["mean"],
            std=backbone.pretrained_cfg["std"]
        ),
    ])

    model = SVHNDetector(backbone)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.configure(
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train),
            eta_min=0
        ),
        logdir=args.logdir,
        device="auto"
    )

    model.fit(train, epochs=args.epochs, dev=dev)

    # --------------------
    # Prediction
    # --------------------
    os.makedirs(args.logdir, exist_ok=True)

    with open(os.path.join(args.logdir, "svhn_competition.txt"), "w") as f:
        for example in svhn.test:
            img = resize_image(example["image"])
            img = transforming(img.unsqueeze(0)).to(model.device)

            with torch.no_grad():
                cls_out, box_out = model(img)

            cls_probs = torch.sigmoid(cls_out.squeeze()).cpu().numpy()
            boxes = bboxes_utils.bboxes_from_rcnn(
                anchors, box_out[0].cpu()
            ).numpy()

            labels = np.argmax(cls_probs, axis=1)
            scores = np.max(cls_probs, axis=1)

            keep = batched_nms(
                torch.tensor(boxes),
                torch.tensor(scores),
                torch.tensor(labels),
                0.5
            ).numpy()

            H, W = example["image"].shape[1:]
            scale = np.array([H, W, H, W])

            output = []
            for i in keep:
                if scores[i] > 0.25:
                    bbox = boxes[i] / IMAGE_SIZE * scale
                    output += [labels[i]] + list(bbox)

            print(*output, file=f)

# --------------------
if __name__ == "__main__":
    args = parser.parse_args()
    main(args)