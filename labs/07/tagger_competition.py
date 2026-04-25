#!/usr/bin/env python3
import argparse
import datetime
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fasttext
import fasttext.util

# cfeeccee-08e4-4dfd-8617-4a7931a9fe47; 15afc4cb-2afe-4e94-9808-be25fb39ae83

import npfl138
npfl138.require_version("2526.7")
from npfl138.datasets.morpho_dataset import MorphoDataset

# -----------------------
# ARGUMENTS
# -----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=256, type=int)
parser.add_argument("--epochs", default=10, type=int)
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--threads", default=0, type=int)

parser.add_argument("--cle_dim", default=96, type=int)
parser.add_argument("--we_dim", default=96, type=int)
parser.add_argument("--rnn_dim", default=96, type=int)

parser.add_argument("--rnn", default="LSTM", choices=["LSTM", "GRU"])
parser.add_argument("--word_masking", default=0.1, type=float)

# -----------------------
# UTILITIES
# -----------------------
def set_seed(seed, threads):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if threads:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(threads)


def load_fasttext(path="cc.cs.300.bin"):
    if not os.path.exists(path):
        fasttext.util.download_model("cs", if_exists="ignore")
    try:
        return fasttext.load_model(path)
    except Exception:
        return None


# -----------------------
# DATASET WRAPPER
# -----------------------
class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        ex = self.data[i]

        words = ex["words"]
        tags = ex["tags"]

        word_ids = torch.tensor(
            [self.data.words.string_vocab.index(w) for w in words]
        )

        tag_ids = torch.tensor(
            [self.data.tags.string_vocab.index(t) for t in tags]
        )

        return word_ids, words, tag_ids


def collate_fn(batch, morpho):
    word_ids, words, tags = zip(*batch)

    word_ids = nn.utils.rnn.pad_sequence(word_ids, batch_first=True)
    tag_ids = nn.utils.rnn.pad_sequence(tags, batch_first=True)

    unique, indices = morpho.train.cle_batch(words)

    return (word_ids, unique, indices), tag_ids


# -----------------------
# MODEL COMPONENTS
# -----------------------
class WordMask(nn.Module):
    def __init__(self, prob, mask_value):
        super().__init__()
        self.prob = prob
        self.mask_value = mask_value

    def forward(self, x):
        if self.training and self.prob > 0:
            mask = torch.rand_like(x.float()) < self.prob
            return torch.where(mask, torch.tensor(self.mask_value, device=x.device), x)
        return x


class CharEncoder(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.rnn = nn.GRU(dim, dim, bidirectional=True, batch_first=True)

    def forward(self, words):
        emb = self.embedding(words)

        lengths = (words != 0).sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)

        _, h = self.rnn(packed)

        return torch.cat([h[-2], h[-1]], dim=1)


class TaggerModel(npfl138.TrainableModule):
    def __init__(self, args, train, ft=None):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.mask = WordMask(
            args.word_masking,
            train.words.string_vocab.index(MorphoDataset.UNK)
        )

        self.word_emb = nn.Embedding(len(train.words.string_vocab), args.we_dim)
        self.char_enc = CharEncoder(len(train.words.char_vocab), args.cle_dim)

        if ft is not None:
            self._init_fasttext(train, ft, args.we_dim)

        rnn_cls = nn.LSTM if args.rnn == "LSTM" else nn.GRU
        self.word_rnn = rnn_cls(
            args.we_dim + 2 * args.cle_dim,
            args.rnn_dim,
            bidirectional=True,
            batch_first=True
        )

        self.classifier = nn.Linear(2 * args.rnn_dim, len(train.tags.string_vocab))

        self.to(self.device)

    def _init_fasttext(self, train, ft, dim):
        with torch.no_grad():
            for i in range(len(train.words.string_vocab)):
                word = train.words.string_vocab.string(i)
                if word in (MorphoDataset.PAD, MorphoDataset.UNK):
                    continue
                vec = torch.tensor(ft.get_word_vector(word))
                vec = vec[:dim] if vec.shape[0] >= dim else F.pad(vec, (0, dim - vec.shape[0]))
                self.word_emb.weight[i] = vec

    def forward(self, word_ids, unique_words, word_indices):
        word_ids = word_ids.to(self.device)
        unique_words = unique_words.to(self.device)
        word_indices = word_indices.to(self.device)

        word_ids = self.mask(word_ids)

        word_vecs = self.word_emb(word_ids)
        char_vecs = self.char_enc(unique_words)

        char_vecs = F.embedding(word_indices, char_vecs)

        x = torch.cat([word_vecs, char_vecs], dim=-1)

        lengths = (word_ids != 0).sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)

        packed_out, _ = self.word_rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        logits = self.classifier(out)

        return logits.permute(0, 2, 1)


# -----------------------
# MAIN
# -----------------------
def main(args):
    set_seed(args.seed, args.threads)

    morpho = MorphoDataset("czech_pdt")
    ft = load_fasttext()

    model = TaggerModel(args, morpho.train, ft)

    train_ds = DatasetWrapper(morpho.train)
    dev_ds = DatasetWrapper(morpho.dev)
    test_ds = DatasetWrapper(morpho.test)

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, morpho)
    )

    dev_loader = torch.utils.data.DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        collate_fn=lambda x: collate_fn(x, morpho)
    )

    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=args.batch_size,
        collate_fn=lambda x: collate_fn(x, morpho)
    )

    logdir = os.path.join(
        "logs",
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    model.configure(
        optimizer=torch.optim.Adam(model.parameters(), lr=0.002),
        loss=nn.CrossEntropyLoss(ignore_index=morpho.PAD),
        logdir=logdir
    )

    model.fit(train_loader, dev=dev_loader, epochs=args.epochs)

    # -----------------------
    # PREDICTION
    # -----------------------
    os.makedirs(logdir, exist_ok=True)

    model.eval()
    with open(os.path.join(logdir, "tagger_competition.txt"), "w") as f:
        with torch.no_grad():
            for (inputs, _) in test_loader:
                outputs = model(*inputs)
                preds = outputs.argmax(dim=1)

                lengths = (inputs[0] != morpho.PAD).sum(dim=1)

                for pred, length in zip(preds, lengths):
                    for idx in pred[:length]:
                        tag = morpho.train.tags.string_vocab.string(idx.item())
                        print(tag, file=f)
                    print(file=f)


if __name__ == "__main__":
    main(parser.parse_args())