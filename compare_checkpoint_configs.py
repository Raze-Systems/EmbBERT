"""Compare saved checkpoints against model configurations.

This script builds a comparison table between saved model artifacts in the
current bundle and the configuration objects defined in ``models_config.py``.

It avoids importing the training stack so it can still run in lightweight
environments. Configurations are parsed from source with ``ast`` and expected
checkpoint sizes are estimated from the model definitions currently present in
the repository.

The output is intentionally pragmatic rather than authoritative:

- ``.pth`` files are treated as sequence-classifier checkpoints by default.
- ``model.safetensors`` files are treated as pretraining checkpoints by default.
- Size comparisons are based on the current codebase, not on historical model
  revisions that may have produced older checkpoints.
- When a checkpoint filename or archive payload suggests a model family, that
  hint is used to rank the most plausible config matches.

Examples:
    python3 compare_checkpoint_configs.py
    python3 compare_checkpoint_configs.py --format json
    python3 compare_checkpoint_configs.py --root trained_models --root results
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ROOTS = [
    Path("checkpoints"),
    Path("results"),
]
WEIGHT_SUFFIXES = {".pth", ".safetensors"}
VARIATION_LABELS = {"nano", "tiny", "med", "medium", "big"}
FAMILY_ALIASES = {
    "embbert": "EmbBERT",
    "bert": "BERT",
    "bertefficient": "BERTEfficient",
    "nanobert": "NanoBERT",
    "nanobertefficient": "NanoBERTEfficient",
    "nanoembedder": "NanoEmbedder",
    "nanoembedderconv": "NanoEmbedderConv",
    "mamba": "MAMBA",
}


@dataclass(slots=True)
class ConfigRecord:
    """Represent a config object parsed from ``models_config.py``."""

    variable_name: str
    config_class_name: str
    model_type: str
    variation: str
    kwargs: dict[str, int | float | str]
    estimated_base_mb: float | None
    estimated_sequence_mb: float | None
    estimated_pretraining_mb: float | None


@dataclass(slots=True)
class CheckpointRecord:
    """Represent a checkpoint artifact discovered in the repository."""

    path: str
    size_bytes: int
    size_mb: float
    artifact_kind: str
    family_hint: str
    variation_hint: str
    payload_hint: str


@dataclass(slots=True)
class MatchRecord:
    """Represent the best config match found for a checkpoint."""

    checkpoint_path: str
    size_mb: float
    artifact_kind: str
    family_hint: str
    variation_hint: str
    payload_hint: str
    matched_config: str
    matched_model_type: str
    matched_variation: str
    compared_against: str
    expected_mb: float | None
    delta_mb: float | None
    confidence: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-file",
        type=Path,
        default=PROJECT_ROOT / "models_config.py",
        help="Path to the models_config.py file to inspect.",
    )
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        default=[],
        help="Additional root directories to scan for checkpoint files.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json", "markdown"),
        default="table",
        help="Output format.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of checkpoint rows to print. 0 means no limit.",
    )
    return parser.parse_args()


def evaluate_ast_node(node: ast.AST) -> int | float | str:
    """Evaluate a restricted literal expression from ``models_config.py``.

    Supported forms are intentionally small: constants, unary numeric operators,
    basic arithmetic, and ``pow(a, b)``. This is enough for the current config
    file without executing arbitrary code.

    Args:
        node: Expression node to evaluate.

    Returns:
        The evaluated literal value.

    Raises:
        ValueError: If the node uses an unsupported construct.
    """

    match node:
        case ast.Constant(value=value) if isinstance(value, (int, float, str)):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            value = evaluate_ast_node(operand)
            if isinstance(value, (int, float)):
                return -value
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            return evaluate_ast_node(left) + evaluate_ast_node(right)
        case ast.BinOp(left=left, op=ast.Sub(), right=right):
            return evaluate_ast_node(left) - evaluate_ast_node(right)
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            return evaluate_ast_node(left) * evaluate_ast_node(right)
        case ast.BinOp(left=left, op=ast.Div(), right=right):
            return evaluate_ast_node(left) / evaluate_ast_node(right)
        case ast.Call(func=ast.Name(id="pow"), args=[base, exp], keywords=[]):
            return pow(evaluate_ast_node(base), evaluate_ast_node(exp))
    raise ValueError(f"Unsupported config expression: {ast.dump(node, include_attributes=False)}")


def infer_model_type(config_class_name: str) -> str:
    """Infer the model type name from a config class name."""

    if not config_class_name.endswith("_Config"):
        return config_class_name
    return config_class_name.removesuffix("_Config")


def infer_variation(variable_name: str, explicit_variation: str) -> str:
    """Infer a human-readable variation label for a config record."""

    if explicit_variation:
        return explicit_variation
    normalized = variable_name.lower().removesuffix("_config")
    tail = normalized.split("_")[-1]
    if tail in VARIATION_LABELS:
        return tail.capitalize()
    return ""


def parse_config_records(config_file: Path) -> list[ConfigRecord]:
    """Parse config assignments from ``models_config.py``.

    Args:
        config_file: Path to the config source file.

    Returns:
        Parsed configuration records with analytic size estimates.
    """

    module = ast.parse(config_file.read_text(), filename=str(config_file))
    records: list[ConfigRecord] = []

    for node in module.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        if not isinstance(node.value.func, ast.Name):
            continue
        variable_name = target.id
        config_class_name = node.value.func.id
        if not config_class_name.endswith("_Config"):
            continue

        kwargs: dict[str, int | float | str] = {}
        for keyword in node.value.keywords:
            if keyword.arg is None:
                continue
            kwargs[keyword.arg] = evaluate_ast_node(keyword.value)

        model_type = infer_model_type(config_class_name)
        variation = infer_variation(variable_name, str(kwargs.get("variation", "")))
        estimated = estimate_config_sizes(model_type, kwargs)
        records.append(
            ConfigRecord(
                variable_name=variable_name,
                config_class_name=config_class_name,
                model_type=model_type,
                variation=variation,
                kwargs=kwargs,
                estimated_base_mb=estimated.get("base"),
                estimated_sequence_mb=estimated.get("sequence"),
                estimated_pretraining_mb=estimated.get("pretraining"),
            )
        )

    return records


def std_embedder_params(vocab_size: int, max_length: int, hidden_size: int, segments: int = 3) -> int:
    """Estimate parameter count for ``STD_Embedder``."""

    return vocab_size * hidden_size + max_length * hidden_size + segments * hidden_size


def nano_embedder_params(
    vocab_size: int,
    max_length: int,
    hidden_size: int,
    reduced_embedding: int,
    segments: int = 3,
) -> int:
    """Estimate parameter count for ``Nano_Embedder``."""

    return (
        vocab_size * reduced_embedding
        + reduced_embedding * hidden_size
        + max_length * reduced_embedding
        + reduced_embedding * hidden_size
        + segments * hidden_size
    )


def efficient_attention_params(hidden_size: int) -> int:
    """Estimate parameter count for ``EfficientAttention``."""

    return 2 * (hidden_size * hidden_size + hidden_size)


def feed_forward_params(hidden_size: int, forward_expansion: float) -> int:
    """Estimate parameter count for the lightweight feed-forward blocks."""

    d_inner = int(hidden_size * forward_expansion)
    return hidden_size * d_inner + d_inner + d_inner * hidden_size + hidden_size


def transformer_encoder_layer_params(hidden_size: int, forward_expansion: float) -> int:
    """Estimate parameter count for ``nn.TransformerEncoderLayer``.

    This mirrors the module structure used by PyTorch's encoder layer:
    multi-head attention, two linear feed-forward layers, and two LayerNorms.
    """

    d_inner = int(hidden_size * forward_expansion)
    attention = 4 * hidden_size * hidden_size + 4 * hidden_size
    feed_forward = 2 * hidden_size * d_inner + d_inner + hidden_size
    norms = 4 * hidden_size
    return attention + feed_forward + norms


def embbert_layer_params(hidden_size: int, forward_expansion: float, kernel_size: int) -> int:
    """Estimate parameter count for one ``EmbBERT`` block."""

    d_inner = int(hidden_size * forward_expansion)
    norms = hidden_size
    lambdas = 4 * hidden_size
    query = hidden_size * hidden_size + hidden_size
    attention_output = hidden_size * hidden_size + hidden_size
    conv = d_inner * kernel_size + d_inner
    contract = d_inner * hidden_size + hidden_size
    return norms + lambdas + query + attention_output + conv + contract


def mamba_layer_params(
    hidden_size: int,
    forward_expansion: float,
    kernel_size: int,
    d_state: int,
) -> int:
    """Estimate parameter count for one residual Mamba block."""

    d_inner = int(hidden_size * forward_expansion)
    dt_rank = math.ceil(hidden_size / 16)
    rms_norm = hidden_size
    in_proj = hidden_size * (2 * d_inner)
    conv = d_inner * kernel_size + d_inner
    x_proj = d_inner * (dt_rank + 2 * d_state)
    dt_proj = dt_rank * d_inner + d_inner
    a_log = d_inner * d_state
    d_param = d_inner
    out_proj = d_inner * hidden_size
    return rms_norm + in_proj + conv + x_proj + dt_proj + a_log + d_param + out_proj


def sequence_head_params(hidden_size: int, num_labels: int) -> int:
    """Estimate parameter count for ``SequenceClassifier``."""

    return hidden_size * num_labels + num_labels


def pretraining_head_params(hidden_size: int, vocab_size: int) -> int:
    """Estimate parameter count for ``PretrainingClassifier``."""

    return hidden_size * 2 + 2 + hidden_size * vocab_size + vocab_size


def params_to_mb(param_count: int | None) -> float | None:
    """Convert fp32 parameter count to megabytes."""

    if param_count is None:
        return None
    return param_count * 4 / 1024 / 1024


def estimate_config_sizes(model_type: str, kwargs: dict[str, int | float | str]) -> dict[str, float | None]:
    """Estimate base, sequence, and pretraining sizes for a config.

    Args:
        model_type: Logical model family.
        kwargs: Parsed keyword arguments from the config constructor.

    Returns:
        Dictionary with size estimates in mebibytes.
    """

    hidden_size = int(kwargs.get("hidden_size", 0))
    vocab_size = int(kwargs.get("vocab_size", 0))
    max_length = int(kwargs.get("max_length", 0))
    num_hidden_layers = int(kwargs.get("num_hidden_layers", 0))
    num_labels = int(kwargs.get("num_labels", 2))
    forward_expansion = float(kwargs.get("forward_expansion", 1))
    reduced_embedding = int(kwargs.get("reduced_embedding", 0))
    kernel_size = int(kwargs.get("kernel_size", 0))
    d_state = int(kwargs.get("d_state", 0))

    base_params: int | None = None

    if model_type == "BERT":
        base_params = std_embedder_params(vocab_size, max_length, hidden_size)
        base_params += num_hidden_layers * transformer_encoder_layer_params(hidden_size, forward_expansion)
    elif model_type == "BERTEfficient":
        base_params = std_embedder_params(vocab_size, max_length, hidden_size)
        layer = 2 * hidden_size + efficient_attention_params(hidden_size) + feed_forward_params(hidden_size, forward_expansion)
        base_params += num_hidden_layers * layer
    elif model_type == "NanoBERT":
        base_params = nano_embedder_params(vocab_size, max_length, hidden_size, reduced_embedding)
        base_params += num_hidden_layers * transformer_encoder_layer_params(hidden_size, forward_expansion)
    elif model_type == "NanoBERTEfficient":
        base_params = nano_embedder_params(vocab_size, max_length, hidden_size, reduced_embedding)
        layer = 2 * hidden_size + efficient_attention_params(hidden_size) + feed_forward_params(hidden_size, forward_expansion)
        base_params += num_hidden_layers * layer
    elif model_type == "NanoEmbedder":
        base_params = nano_embedder_params(vocab_size, max_length, hidden_size, reduced_embedding)
    elif model_type == "NanoEmbedderConv":
        base_params = nano_embedder_params(vocab_size, max_length, hidden_size, reduced_embedding)
        base_params += hidden_size * kernel_size + hidden_size
    elif model_type == "EmbBERT":
        base_params = nano_embedder_params(vocab_size, max_length, hidden_size, reduced_embedding)
        base_params += num_hidden_layers * embbert_layer_params(hidden_size, forward_expansion, kernel_size)
    elif model_type == "MAMBA":
        base_params = std_embedder_params(vocab_size, max_length, hidden_size)
        base_params += num_hidden_layers * mamba_layer_params(hidden_size, forward_expansion, kernel_size, d_state)

    sequence_params = None if base_params is None else base_params + sequence_head_params(hidden_size, num_labels)
    pretraining_params = None if base_params is None else base_params + pretraining_head_params(hidden_size, vocab_size)

    return {
        "base": params_to_mb(base_params),
        "sequence": params_to_mb(sequence_params),
        "pretraining": params_to_mb(pretraining_params),
    }


def discover_weight_files(root: Path) -> list[Path]:
    """Discover candidate weight files under a root directory."""

    if not root.exists():
        return []
    ignored_names = {"rng_state.pth"}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in WEIGHT_SUFFIXES and path.name not in ignored_names
    )


def normalize_token(value: str) -> str:
    """Normalize a string for model-family matching."""

    return re.sub(r"[^a-z0-9]+", "", value.lower())


def extract_zip_payload_hint(path: Path) -> str:
    """Extract lightweight archive hints from a PyTorch zip checkpoint.

    Args:
        path: Path to a ``.pth`` archive saved with the zipfile serializer.

    Returns:
        A short comma-separated hint string with representative key fragments.
    """

    if not zipfile.is_zipfile(path):
        return ""

    try:
        with zipfile.ZipFile(path) as archive:
            data_entries = [name for name in archive.namelist() if name.endswith("data.pkl")]
            if not data_entries:
                return ""
            payload = archive.read(data_entries[0]).decode("latin-1", errors="ignore")
    except (OSError, KeyError, zipfile.BadZipFile):
        return ""

    hints: list[str] = []
    for pattern in (
        r"model\.embedder\.[A-Za-z0-9_\.]+",
        r"model\.embbert_layers\.[A-Za-z0-9_\.]+",
        r"model\.bert_layers\.[A-Za-z0-9_\.]+",
        r"model\.mamba_layers\.[A-Za-z0-9_\.]+",
        r"model\.attentions\.[A-Za-z0-9_\.]+",
    ):
        matches = re.findall(pattern, payload)
        hints.extend(matches[:3])
    unique_hints = list(dict.fromkeys(hints))
    return ", ".join(unique_hints[:5])


def infer_artifact_kind(path: Path) -> str:
    """Infer whether a file is a sequence or pretraining artifact."""

    path_str = path.as_posix().lower()
    if path.name == "model.safetensors" or "pretraining" in path_str or "mlm_" in path_str:
        return "pretraining"
    return "sequence"


def infer_family_from_path(path: Path) -> str:
    """Infer the model family from the checkpoint path."""

    normalized = normalize_token(path.as_posix())
    token_map = (
        ("nanobertefficient", "NanoBERTEfficient"),
        ("bertefficient", "BERTEfficient"),
        ("nanoembedderconv", "NanoEmbedderConv"),
        ("nanoembedder", "NanoEmbedder"),
        ("nanobert", "NanoBERT"),
        ("embbert", "EmbBERT"),
        ("mamba", "MAMBA"),
        ("bertoriginal", "BERT"),
        ("bert", "BERT"),
    )
    for token, family in token_map:
        if token in normalized:
            return family
    return ""


def infer_variation_hint(path: Path) -> str:
    """Infer a variation hint from a checkpoint path."""

    try:
        relative_path = path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        relative_path = path

    candidate_parts = [relative_path.stem, *(parent.name for parent in relative_path.parents[:3])]
    tokens: list[str] = []
    for part in candidate_parts:
        tokens.extend(token for token in re.split(r"[^a-z0-9]+", part.lower()) if token)
    for variation in ("nano", "tiny", "med", "medium", "big"):
        if variation in tokens:
            return variation.capitalize()
    return ""


def infer_family_from_payload(payload_hint: str) -> str:
    """Infer the model family from extracted archive payload hints."""

    normalized = normalize_token(payload_hint)
    if "mambalayers" in normalized:
        return "MAMBA"
    if "embbertlayers" in normalized:
        return "EmbBERT"
    if "bertlayers" in normalized and "tokexpander" in normalized:
        return "NanoBERT"
    if "bertlayers" in normalized:
        return "BERT"
    if "attentions" in normalized and "tokexpander" in normalized:
        return "NanoBERTEfficient"
    if "attentions" in normalized:
        return "BERTEfficient"
    if "tokexpander" in normalized:
        return "NanoEmbedder"
    return ""


def collect_checkpoint_records(roots: list[Path]) -> list[CheckpointRecord]:
    """Collect checkpoint metadata from the configured roots."""

    records: list[CheckpointRecord] = []
    seen_paths: set[Path] = set()

    for root in roots:
        for path in discover_weight_files(root):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            payload_hint = extract_zip_payload_hint(path)
            family_hint = infer_family_from_path(path) or infer_family_from_payload(payload_hint)
            variation_hint = infer_variation_hint(path)
            size_bytes = path.stat().st_size
            records.append(
                CheckpointRecord(
                    path=str(path),
                    size_bytes=size_bytes,
                    size_mb=size_bytes / 1024 / 1024,
                    artifact_kind=infer_artifact_kind(path),
                    family_hint=family_hint,
                    variation_hint=variation_hint,
                    payload_hint=payload_hint,
                )
            )

    return sorted(records, key=lambda item: item.path)


def family_compatible(family_hint: str, model_type: str) -> bool:
    """Return whether a hinted family is compatible with a config model type."""

    if not family_hint:
        return True
    return FAMILY_ALIASES.get(normalize_token(family_hint), family_hint) == model_type


def compare_mode_size(config: ConfigRecord, artifact_kind: str) -> tuple[str, float | None]:
    """Pick the expected size mode for a checkpoint kind."""

    if artifact_kind == "pretraining":
        return "pretraining", config.estimated_pretraining_mb
    return "sequence", config.estimated_sequence_mb


def classify_confidence(delta_mb: float | None, family_match: bool, variation_match: bool) -> str:
    """Turn matching signals into a coarse confidence label."""

    if delta_mb is None:
        return "unknown"
    if family_match and variation_match and delta_mb <= 0.5:
        return "high"
    if family_match and delta_mb <= 1.5:
        return "medium"
    if delta_mb <= 3:
        return "low"
    return "very-low"


def find_best_match(checkpoint: CheckpointRecord, configs: list[ConfigRecord]) -> MatchRecord:
    """Find the most plausible config match for a checkpoint."""

    scored: list[tuple[float, ConfigRecord, str, float | None, bool, bool]] = []

    for config in configs:
        mode, expected_mb = compare_mode_size(config, checkpoint.artifact_kind)
        family_match = family_compatible(checkpoint.family_hint, config.model_type)
        variation_match = not checkpoint.variation_hint or checkpoint.variation_hint == config.variation

        if expected_mb is None:
            penalty = 1000.0
            delta_mb = None
        else:
            delta_mb = abs(checkpoint.size_mb - expected_mb)
            penalty = delta_mb
            if not family_match:
                penalty += 100
            if checkpoint.variation_hint and not variation_match:
                penalty += 10

        scored.append((penalty, config, mode, expected_mb, family_match, variation_match))

    scored.sort(key=lambda item: item[0])
    _, config, mode, expected_mb, family_match, variation_match = scored[0]
    delta_mb = None if expected_mb is None else abs(checkpoint.size_mb - expected_mb)

    return MatchRecord(
        checkpoint_path=checkpoint.path,
        size_mb=checkpoint.size_mb,
        artifact_kind=checkpoint.artifact_kind,
        family_hint=checkpoint.family_hint,
        variation_hint=checkpoint.variation_hint,
        payload_hint=checkpoint.payload_hint,
        matched_config=config.variable_name,
        matched_model_type=config.model_type,
        matched_variation=config.variation,
        compared_against=mode,
        expected_mb=expected_mb,
        delta_mb=delta_mb,
        confidence=classify_confidence(delta_mb, family_match, variation_match),
    )


def render_markdown(rows: list[MatchRecord]) -> str:
    """Render matches as a Markdown table."""

    header = (
        "| checkpoint | size_mb | kind | family_hint | variation_hint | "
        "matched_config | matched_variation | compared_against | expected_mb | delta_mb | confidence |\n"
        "|---|---:|---|---|---|---|---|---|---:|---:|---|"
    )
    body = []
    for row in rows:
        body.append(
            "| {checkpoint} | {size:.3f} | {kind} | {family} | {variation} | {config} | {config_variation} | "
            "{mode} | {expected} | {delta} | {confidence} |".format(
                checkpoint=row.checkpoint_path,
                size=row.size_mb,
                kind=row.artifact_kind,
                family=row.family_hint or "",
                variation=row.variation_hint or "",
                config=row.matched_config,
                config_variation=row.matched_variation or "",
                mode=row.compared_against,
                expected="" if row.expected_mb is None else f"{row.expected_mb:.3f}",
                delta="" if row.delta_mb is None else f"{row.delta_mb:.3f}",
                confidence=row.confidence,
            )
        )
    return "\n".join([header, *body])


def render_table(rows: list[MatchRecord]) -> str:
    """Render matches as a compact fixed-width table."""

    headers = [
        "checkpoint",
        "size_mb",
        "kind",
        "family",
        "variation",
        "matched_config",
        "mode",
        "expected_mb",
        "delta_mb",
        "confidence",
    ]
    records = [
        [
            row.checkpoint_path,
            f"{row.size_mb:.3f}",
            row.artifact_kind,
            row.family_hint,
            row.variation_hint,
            row.matched_config,
            row.compared_against,
            "" if row.expected_mb is None else f"{row.expected_mb:.3f}",
            "" if row.delta_mb is None else f"{row.delta_mb:.3f}",
            row.confidence,
        ]
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for record in records:
        widths = [max(width, len(value)) for width, value in zip(widths, record, strict=True)]

    def format_row(values: list[str]) -> str:
        """Format one table row."""

        return "  ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    divider = "  ".join("-" * width for width in widths)
    return "\n".join([format_row(headers), divider, *[format_row(record) for record in records]])


def limit_rows(rows: list[MatchRecord], limit: int) -> list[MatchRecord]:
    """Apply the user-requested output row limit."""

    if limit <= 0:
        return rows
    return rows[:limit]


def main() -> None:
    """Run the checkpoint/config comparison workflow."""

    args = parse_args()
    config_records = parse_config_records(args.config_file)
    roots = [PROJECT_ROOT / root for root in DEFAULT_ROOTS] + [path.resolve() for path in args.root]
    checkpoint_records = collect_checkpoint_records(roots)
    matches = [find_best_match(checkpoint, config_records) for checkpoint in checkpoint_records]
    matches = limit_rows(matches, args.limit)

    if args.format == "json":
        print(json.dumps([asdict(match) for match in matches], indent=2))
        return
    if args.format == "markdown":
        print(render_markdown(matches))
        return
    print(render_table(matches))


if __name__ == "__main__":
    main()
