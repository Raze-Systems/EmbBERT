"""Run a compact downstream benchmark for bundled EmbBERT checkpoints.

This script reuses the repository's current model classes, tokenizer, dataset
loading helpers, and metric computation to compare the pretraining checkpoints
shipped under ``checkpoints/pretraining``.

The benchmark is intentionally compact so it can run on CPU-only machines:

- only user-selected tasks are evaluated
- training can be limited to deterministic dataset subsets
- each checkpoint is fine-tuned independently on each task

Example:
    ./.venv/bin/python evaluate_embbert_bundle.py \
        --tasks cola sst2 stsb \
        --train-limit 1500 \
        --eval-limit 500 \
        --test-limit 1000 \
        --epochs 1 \
        --output results/embbert_bundle_eval/quick_probe.json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainingArguments

try:
    from EmbBERT.loaders import build_tokenizer, list_pretraining_checkpoints
except ModuleNotFoundError:
    from loaders import build_tokenizer, list_pretraining_checkpoints
from lib.Models.EmbBERT import EmbBERT_Config
from lib.Models.classifiers import PretrainingClassifier, SequenceClassifier
from lib.preprocessing import dataset_selector
from lib.utils import compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parent
PRIMARY_METRICS = {
    "cola": "eval_mcc",
    "sst2": "eval_accuracy",
    "stsb": "eval_scc",
}


@dataclass(slots=True)
class BenchmarkResult:
    """Represent the outcome of one checkpoint-task evaluation run.

    Attributes:
        checkpoint: Bundled pretraining checkpoint name.
        task: Dataset task name used by ``dataset_selector``.
        train_examples: Number of training examples used after subsetting.
        validation_examples: Number of validation examples used after subsetting.
        test_examples: Number of evaluation examples used after subsetting.
        metrics: Metrics returned by ``Trainer.evaluate``.
        primary_metric: Metric key used for ranking this task.
        primary_metric_value: Numeric value of the primary metric.
    """

    checkpoint: str
    task: str
    train_examples: int
    validation_examples: int
    test_examples: int
    metrics: dict[str, float]
    primary_metric: str
    primary_metric_value: float | None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the compact benchmark.

    Returns:
        Parsed command-line namespace with benchmark options.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["cola", "sst2", "stsb"],
        choices=sorted(PRIMARY_METRICS),
        help="Tasks to evaluate with the repository dataset loader.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=list_pretraining_checkpoints(),
        help="Bundled pretraining checkpoint directory names to evaluate.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=1500,
        help="Maximum number of training examples per task before the split.",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=500,
        help="Maximum number of validation examples per task after the split.",
    )
    parser.add_argument(
        "--test-limit",
        type=int,
        default=1000,
        help="Maximum number of test examples per task.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of fine-tuning epochs per checkpoint-task run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Per-device batch size for both training and evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for data subsetting and training.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "embbert_bundle_eval" / "quick_probe.json",
        help="Path to the JSON report written at the end of the run.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Initialize deterministic random seeds used by the benchmark.

    Args:
        seed: Seed value shared by Python, NumPy, and PyTorch.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def subset_dataset(dataset, limit: int, seed: int):
    """Return a deterministic subset when a positive limit is provided.

    Args:
        dataset: Hugging Face dataset split to subset.
        limit: Maximum number of examples to retain. Non-positive values keep
            the original dataset unchanged.
        seed: Seed used when shuffling before truncation.

    Returns:
        The original dataset or a shuffled subset limited to ``limit`` rows.
    """

    if limit <= 0 or len(dataset) <= limit:
        return dataset
    return dataset.shuffle(seed=seed).select(range(limit))


def tokenize_dataset(dataset, tokenizer, max_length: int):
    """Tokenize a dataset split and attach a ``labels`` column.

    Args:
        dataset: Dataset split containing ``text`` and ``label`` columns.
        tokenizer: Tokenizer used for encoding the text field.
        max_length: Maximum sequence length for truncation and padding.

    Returns:
        A tokenized dataset split with a ``labels`` column for Trainer.
    """

    tokenized = dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        ),
        batched=True,
        batch_size=1000,
    )
    return tokenized.add_column("labels", dataset["label"])


def prepare_task_splits(task: str, tokenizer, max_length: int, args: argparse.Namespace):
    """Load, subset, split, and tokenize one task for benchmarking.

    Args:
        task: Dataset name understood by ``dataset_selector``.
        tokenizer: Tokenizer used for text encoding.
        max_length: Model sequence length.
        args: Parsed benchmark configuration.

    Returns:
        A tuple ``(train_dataset, validation_dataset, test_dataset, num_labels)``.
    """

    train_data, test_data = dataset_selector(task)
    train_data = subset_dataset(train_data, args.train_limit, args.seed)
    test_data = subset_dataset(test_data, args.test_limit, args.seed)

    tokenized_train = tokenize_dataset(train_data, tokenizer, max_length)
    tokenized_test = tokenize_dataset(test_data, tokenizer, max_length)

    split = tokenized_train.train_test_split(test_size=0.1, seed=args.seed, shuffle=True)
    train_dataset = split["train"]
    validation_dataset = subset_dataset(split["test"], args.eval_limit, args.seed)
    test_dataset = tokenized_test

    if task == "stsb":
        num_labels = 1
    else:
        num_labels = len(train_data.unique("label"))

    return train_dataset, validation_dataset, test_dataset, num_labels


def build_training_args(output_dir: Path, task: str, args: argparse.Namespace) -> TrainingArguments:
    """Construct lean ``TrainingArguments`` for CPU-friendly evaluation.

    Args:
        output_dir: Scratch directory used by the trainer.
        task: Task name used to configure the primary metric.
        args: Parsed benchmark configuration.

    Returns:
        ``TrainingArguments`` configured for a compact benchmark run.
    """

    metric_for_best_model = PRIMARY_METRICS[task].removeprefix("eval_")
    greater_is_better = True
    if task == "wnli":
        greater_is_better = False

    return TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        save_strategy="no",
        eval_strategy="epoch",
        logging_strategy="epoch",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=1e-4,
        weight_decay=0.05,
        lr_scheduler_type="constant",
        dataloader_num_workers=0,
        remove_unused_columns=True,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
        report_to=[],
        disable_tqdm=True,
        seed=args.seed,
        use_cpu=True,
    )


def evaluate_checkpoint_task(
    checkpoint: str,
    task: str,
    tokenizer,
    args: argparse.Namespace,
) -> BenchmarkResult:
    """Fine-tune one bundled checkpoint on one task and evaluate it.

    Args:
        checkpoint: Bundled checkpoint directory name.
        task: Dataset task name.
        tokenizer: Shared bundle tokenizer.
        args: Parsed benchmark configuration.

    Returns:
        Structured metrics and dataset sizes for the completed run.
    """

    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "pretraining" / checkpoint
    config = EmbBERT_Config.from_pretrained(str(checkpoint_dir))

    train_dataset, validation_dataset, test_dataset, num_labels = prepare_task_splits(
        task=task,
        tokenizer=tokenizer,
        max_length=int(config.max_length),
        args=args,
    )

    pretraining_model = PretrainingClassifier.from_pretrained(
        str(checkpoint_dir),
        config=config,
    )
    config.num_labels = num_labels

    classifier = SequenceClassifier(config=config)
    classifier.change_internal_model(pretraining_model.model)

    run_output_dir = PROJECT_ROOT / "results" / "embbert_bundle_eval" / "tmp" / checkpoint / task
    trainer = Trainer(
        model=classifier,
        args=build_training_args(run_output_dir, task, args),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate(test_dataset)

    primary_metric = PRIMARY_METRICS[task]
    primary_metric_value = metrics.get(primary_metric)
    return BenchmarkResult(
        checkpoint=checkpoint,
        task=task,
        train_examples=len(train_dataset),
        validation_examples=len(validation_dataset),
        test_examples=len(test_dataset),
        metrics={key: float(value) for key, value in metrics.items()},
        primary_metric=primary_metric,
        primary_metric_value=None if primary_metric_value is None else float(primary_metric_value),
    )


def summarize_results(results: list[BenchmarkResult]) -> dict[str, dict[str, float | int | None]]:
    """Build a checkpoint-centric summary table from detailed benchmark runs.

    Args:
        results: Completed benchmark runs.

    Returns:
        Nested dictionary keyed by checkpoint with per-task primary metrics and a
        mean score across the evaluated tasks.
    """

    summary: dict[str, dict[str, float | int | None]] = {}
    for result in results:
        checkpoint_summary = summary.setdefault(result.checkpoint, {})
        checkpoint_summary[result.task] = result.primary_metric_value

    for checkpoint, checkpoint_summary in summary.items():
        task_scores = [
            value
            for key, value in checkpoint_summary.items()
            if key in PRIMARY_METRICS and value is not None
        ]
        checkpoint_summary["task_count"] = len(task_scores)
        checkpoint_summary["mean_primary_metric"] = (
            None if not task_scores else float(sum(task_scores) / len(task_scores))
        )
    return summary


def main() -> None:
    """Run the benchmark and write both detailed and summarized JSON output."""

    args = parse_args()
    set_seed(args.seed)

    tokenizer = build_tokenizer(max_length=256)
    results: list[BenchmarkResult] = []

    for checkpoint in args.checkpoints:
        for task in args.tasks:
            print(f"[run] checkpoint={checkpoint} task={task}")
            result = evaluate_checkpoint_task(
                checkpoint=checkpoint,
                task=task,
                tokenizer=tokenizer,
                args=args,
            )
            results.append(result)
            value = result.primary_metric_value
            formatted_value = "n/a" if value is None else f"{value:.4f}"
            print(
                f"[done] checkpoint={checkpoint} task={task} "
                f"{result.primary_metric}={formatted_value}"
            )

    payload = {
        "config": {
            "tasks": args.tasks,
            "checkpoints": args.checkpoints,
            "train_limit": args.train_limit,
            "eval_limit": args.eval_limit,
            "test_limit": args.test_limit,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
        },
        "results": [asdict(result) for result in results],
        "summary": summarize_results(results),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
