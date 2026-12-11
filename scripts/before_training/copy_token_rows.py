"""Copy named tokens' rows of every vocabulary-indexed weight (the embedding, and an untied LM head) from a donor
checkpoint into a copy of a base, for a base release that never trained those rows. Each token must encode to one id,
the same in both tokenizers. Only the shards holding such a weight are rewritten, each verified before any is published;
of a Hub donor's weights only the index and those shards are fetched, beside its tokenizer's files. The tokenizers load
with remote code off, so the tool takes no ``--trust_remote_code``."""

import argparse

from halo.checkpoint.tools.token_rows import copy_token_rows
from halo.log import configure_cli_logging
from scripts.cli_arguments import HUB_SOURCE_HELP, add_hub_source_args


def parse_args():
    parser = argparse.ArgumentParser(description="Copy tokens' embedding and LM-head rows from a donor checkpoint")
    add_hub_source_args(parser, source="The base checkpoint the output copies")
    parser.add_argument(
        "--donor_id",
        type=str,
        required=True,
        help=f"The checkpoint whose rows are copied, of the base's architecture and tokenizer — {HUB_SOURCE_HELP}.",
    )
    parser.add_argument(
        "--donor_revision",
        type=str,
        default=None,
        help="Hub revision of --donor_id to pin (ignored for a local source).",
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        required=True,
        help="The tokens whose rows are copied, each one id in both tokenizers, e.g. '<|im_end|>' '<tool_call>'.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to write the patched checkpoint to (every model*.safetensors/index the copy did not produce "
        "is removed afterwards).",
    )
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    copy_token_rows(
        args.model_id,
        args.donor_id,
        args.tokens,
        args.output_dir,
        revision=args.revision,
        donor_revision=args.donor_revision,
    )


if __name__ == "__main__":
    main()
