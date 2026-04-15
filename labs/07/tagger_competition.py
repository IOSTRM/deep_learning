#!/usr/bin/env python3
import argparse
import os

import torch
import torchmetrics
import torch.nn.functional as F

import npfl138
npfl138.require_version("2526.7")
from npfl138.datasets.morpho_dataset import MorphoDataset
from npfl138.datasets.morpho_analyzer import MorphoAnalyzer

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")

# cfeeccee-08e4-4dfd-8617-4a7931a9fe47; 15afc4cb-2afe-4e94-9808-be25fb39ae83

class Model(npfl138.TrainableModule):
    def __init__(self, train):
        super().__init__()

        we_dim = 128
        cle_dim = 64
        rnn_dim = 128

        self.word_emb = torch.nn.Embedding(
            len(train.words.string_vocab), we_dim, padding_idx=MorphoDataset.PAD
        )

        self.char_emb = torch.nn.Embedding(
            len(train.words.char_vocab), cle_dim, padding_idx=MorphoDataset.PAD
        )

        self.char_rnn = torch.nn.GRU(
            cle_dim, cle_dim, batch_first=True, bidirectional=True
        )

        self.rnn = torch.nn.LSTM(
            we_dim + 2 * cle_dim, rnn_dim, batch_first=True, bidirectional=True
        )

        self.out = torch.nn.Linear(rnn_dim, len(train.tags.string_vocab))

    def forward(self, word_ids, unique_words, word_indices):
        device = word_ids.device
        unique_words = unique_words.to(device)
        word_indices = word_indices.to(device)
        w = self.word_emb(word_ids)

        c = self.char_emb(unique_words)

        lengths = (unique_words != MorphoDataset.PAD).sum(dim=1).cpu()

        packed = torch.nn.utils.rnn.pack_padded_sequence(
            c, lengths, batch_first=True, enforce_sorted=False
        )

        _, h = self.char_rnn(packed)
        c = torch.cat([h[0], h[1]], dim=1)

        c = F.embedding(word_indices, c)

        x = torch.cat([w, c], dim=2)

        lengths = (word_ids != MorphoDataset.PAD).sum(dim=1).cpu()

        packed = torch.nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )

        packed, _ = self.rnn(packed)
        x, _ = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)

        x = x[:, :, :self.rnn.hidden_size] + x[:, :, self.rnn.hidden_size:]

        x = self.out(x)
        return x.permute(0, 2, 1)

class Dataset(npfl138.TransformedDataset):
    def transform(self, example):
        word_ids = torch.tensor([
            self.dataset.words.string_vocab.index(w) for w in example["words"]
        ])

        tag_ids = torch.tensor(([
            self.dataset.tags.string_vocab.index(t) for t in example["tags"]
        ]))

        return word_ids, example["words"], tag_ids

    def collate(self, batch):
        word_ids, words, tag_ids = zip(*batch)

        word_ids = torch.nn.utils.rnn.pad_sequence(
            word_ids, batch_first=True, padding_value=MorphoDataset.PAD
        )

        unique_words, word_indices = self.dataset.cle_batch(words)

        tag_ids = torch.nn.utils.rnn.pad_sequence(
            tag_ids, batch_first=True, padding_value=MorphoDataset.PAD
        )

        return (word_ids, unique_words, word_indices), tag_ids

def main(args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create a suitable logdir for the logs and the predictions.
    logdir = npfl138.format_logdir("logs/{file-}{timestamp}{-config}", **vars(args))

    # Load the data. Using analyses is only optional.
    morpho = MorphoDataset("czech_pdt")
    analyses = MorphoAnalyzer("czech_pdt_analyses")

    train = Dataset(morpho.train).dataloader(args.batch_size, shuffle=True, pin_memory=True)
    dev = Dataset(morpho.dev).dataloader(args.batch_size, pin_memory=True)
    test = Dataset(morpho.test).dataloader(args.batch_size, pin_memory=True)

    # TODO: Create the model and train it.
    model = Model(morpho.train)
    model.to(device)

    model.configure(
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        loss=torch.nn.CrossEntropyLoss(ignore_index=morpho.PAD),
        metrics={
            "accuracy": torchmetrics.Accuracy(
                "multiclass", num_classes=len(morpho.train.tags.string_vocab),
                ignore_index=morpho.PAD
            )
        },
        logdir=logdir
    )

    model.fit(train, dev=dev, epochs=args.epochs)

    # Generate test set annotations, but in `logdir` to allow parallel execution.
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, "tagger_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the tags on the test set. The following code assumes you use the same
        # output structure as in `tagger_we`, i.e., that for each sentence, the predictions are
        # a Numpy vector of shape `[num_tags, sentence_len_or_more]`, where `sentence_len_or_more`
        # is the length of the corresponding batch. (FYI, if you instead used the `packed` variant,
        # the prediction for each sentence is a vector of shape `[exactly_sentence_len, num_tags]`.)
        predictions = model.predict(test, data_with_labels=True, as_numpy=True)

        for pred, words in zip(predictions, morpho.test.words.strings):
            for i, word in enumerate(words):
                logits = pred[:, i]

                # 🔥 ANALYZER FILTERING
                analyses = analyses.get(word)
                if analyses:
                    allowed = [morpho.train.tags.string_vocab.index(tag) for _, tag in analyses]
                    mask = torch.full_like(torch.tensor(logits), float("-inf"))
                    mask[allowed] = torch.tensor(logits)[allowed]
                    logits = mask.numpy()

                tag = logits.argmax()
                print(morpho.train.tags.string_vocab.string(tag), file=predictions_file)
            print(file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
