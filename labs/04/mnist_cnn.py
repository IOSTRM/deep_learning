#!/usr/bin/env python3
import argparse

import torch
import torchmetrics

import npfl138
npfl138.require_version("2526.4")
from npfl138.datasets.mnist import MNIST

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--cnn", default=None, type=str, help="CNN architecture.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.

# cfeeccee-08e4-4dfd-8617-4a7931a9fe47; 15afc4cb-2afe-4e94-9808-be25fb39ae83


class Dataset(npfl138.TransformedDataset):
    def transform(self, example):
        image = example["image"]  # a torch.Tensor with torch.uint8 values in [0, 255] range
        image = image.to(torch.float32) / 255  # image converted to float32 and rescaled to [0, 1]
        label = example["label"]  # a torch.Tensor with a single integer representing the label
        return image, label  # return an (input, target) pair

class ResidualBlock(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.block = torch.nn.Sequential(*layers)
        self.relu = torch.nn.ReLU()
    def forward(self, x):
        return self.relu(x + self.block(x))

def parse_padding(p, k):
    p = p.strip("[]")
    if p == "valid":
        return 0
    elif p == "same":
        return k // 2
    else:
        return int(p)

def split_top_level(s: str):
    tokens = []
    current = []
    depth = 0

    for c in s:
        if c == '[':
            depth += 1
        elif c == ']':
            depth -= 1

        if c == ',' and depth == 0:
            tokens.append("".join(current))
            current = []
        else:
            current.append(c)

    if current:
        tokens.append("".join(current))

    return tokens

class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace) -> None:
        # TODO: Add CNN layers specified by `args.cnn`, which contains
        # a comma-separated list of the following layers:
        # - `C-channels-kernel_size-stride-padding`: Add a convolutional layer with ReLU
        #   activation and specified number of channels, kernel size, stride and padding.
        # - `CB-channels-kernel_size-stride-padding`: Same as `C`, but use batch normalization.
        #   In detail, start with a convolutional layer **without bias** and activation,
        #   then add a batch normalization layer, and finally the ReLU activation.
        # - `M-pool_size-stride`: Add max pooling with specified size and stride, using
        #   the default padding of 0 (the "valid" padding).
        # - `R-[layers]`: Add a residual connection. The `layers` contain a specification
        #   of at least one convolutional layer (but not a recursive residual connection `R`).
        #   The input to the `R` layer should be processed sequentially by `layers`, and the
        #   produced output (after the ReLU nonlinearity of the last layer) should be added
        #   to the input (of this `R` layer).
        # - `F`: Flatten inputs. Must appear exactly once in the architecture.
        # - `H-hidden_layer_size`: Add a dense layer with ReLU activation and the specified size.
        # - `D-dropout_rate`: Apply dropout with the given dropout rate.
        # You can assume the resulting network is valid; it is fine to crash if it is not.
        #
        # To implement the residual connections, you can use various approaches, for example:
        # - you can create a specialized `torch.nn.Module` subclass representing a residual
        #   connection that gets the inside layers as an argument, and implement its forward call.
        #   This allows you to have the whole network in a single `torch.nn.Sequential`.
        # - you could represent the model module as a `torch.nn.ModuleList` of `torch.nn.Sequential`s,
        #   each representing one user-specified layer, keep track of the positions of residual
        #   connections, and manually perform them in the forward pass.
        #
        # It might be difficult to compute the number of features after the `F` layer. You can
        # nevertheless use the `torch.nn.LazyLinear`, `torch.nn.LazyConv2d`, and `torch.nn.LazyBatchNorm2d`
        # layers, which do not require the number of input features to be specified in the constructor.
        # During `__init__`, these layers do not allocate their parameters, and only do so when
        # they are first called on a tensor, at which point the number of input features is known.
        # During this first call they also change themselves to the corresponding `torch.nn.Linear` etc.

        # TODO: Finally, add the final Linear output layer with `MNIST.LABELS` units.

        super().__init__()

        layers = []
        tokens = split_top_level(args.cnn)

        for token in tokens:
            parts = token.split("-")

            if parts[0] == "C":
                filters = int(parts[1])
                k = int(parts[2])
                s = int(parts[3])
                p = parse_padding(parts[4], k)
                layers.append(torch.nn.LazyConv2d(filters, k, stride=s, padding=p))
                layers.append(torch.nn.ReLU())
            elif parts[0] == "CB":
                filters = int(parts[1])
                k = int(parts[2])
                s = int(parts[3])
                p = parse_padding(parts[4], k)
                layers.append(torch.nn.LazyConv2d(filters, k, stride=s, padding=p, bias=False))
                layers.append(torch.nn.LazyBatchNorm2d())
                layers.append(torch.nn.ReLU())
            elif parts[0] == "M":
                pool, stride = map(int, parts[1:])
                layers.append(torch.nn.MaxPool2d(pool, stride=stride))
            elif parts[0] == "F":
                layers.append(torch.nn.Flatten())
            elif parts[0] == "H":
                hidden = int(parts[1])
                layers.append(torch.nn.LazyLinear(hidden))
                layers.append(torch.nn.ReLU())
            elif parts[0] == "D":
                rate = float(parts[1])
                layers.append(torch.nn.Dropout(rate))
            elif parts[0] == "R":
                inner = token[token.find("[") + 1: token.rfind("]")]
                residual_layers = self._build_residual(inner)
                layers.append(residual_layers)

        layers.append(torch.nn.LazyLinear(MNIST.LABELS))

        self.model = torch.nn.Sequential(*layers)

    def _build_residual(self, spec: str):
        tokens = split_top_level(spec)
        layers = []

        for token in tokens:
            parts = token.split("-")
            kind = parts[0]

            if kind == "C":
                filters = int(parts[1])
                k = int(parts[2])
                s = int(parts[3])
                p = parse_padding(parts[4], k)
                layers.append(torch.nn.LazyConv2d(filters, k, stride=s, padding=p))
                layers.append(torch.nn.ReLU())
            elif kind == "CB":
                filters = int(parts[1])
                k = int(parts[2])
                s = int(parts[3])
                p = parse_padding(parts[4], k)
                layers.append(torch.nn.LazyConv2d(filters, k, stride=s, padding=p, bias=False))
                layers.append(torch.nn.LazyBatchNorm2d())
                layers.append(torch.nn.ReLU())
        return ResidualBlock(layers)

    def forward(self, x):
        return self.model(x)

        # TODO: Note that you can construct a `TrainableModule` in two ways:
        # - either you create a `torch.nn.Module` (or a `torch.nn.Sequential` module) representing
        #   the whole network and pass it to the `super().__init__` call,
        # - or you start by calling `super().__init__()` without arguments and then assign the
        #   layers as attributes of `self`; in this case, you also need to implement the `forward`
        #   method that performs the forward pass through the model.


def main(args: argparse.Namespace) -> dict[str, float]:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads, args.recodex)
    npfl138.global_keras_initializers()

    # Load the data and create dataloaders.
    mnist = MNIST()

    train = torch.utils.data.DataLoader(Dataset(mnist.train), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(Dataset(mnist.dev), batch_size=args.batch_size)

    # Create the model and train it.
    model = Model(args)

    model.configure(
        optimizer=torch.optim.Adam(model.parameters()),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes=MNIST.LABELS)},
        logdir=npfl138.format_logdir("logs/{file-}{timestamp}{-config}", **vars(args)),
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Return development metrics for ReCodEx to validate.
    return {metric: value for metric, value in logs.items() if metric.startswith("dev:")}


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
