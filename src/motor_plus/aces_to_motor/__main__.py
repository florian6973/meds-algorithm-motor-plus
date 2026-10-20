"""Module entry point: re-exports the CLIs from :mod:`aces_to_motor.cli`."""

from .cli import decode_cli, encode_cli

__all__ = ["decode_cli", "encode_cli"]

if __name__ == "__main__":  # pragma: no cover
    encode_cli()
