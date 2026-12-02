"""CLI entry point for FinSec Audit Agent."""
import argparse
import json
from pathlib import Path

from .pipeline import DEFAULT_ADAPTER, DEFAULT_BASE, FinSecAuditAgent


def main():
    parser = argparse.ArgumentParser(description='FinSec Neuro-Symbolic Crypto-Audit Agent (NF4 Local Only)')
    parser.add_argument('file', type=Path, help='Source file to audit')
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--adapter', type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument('--knowledge', type=Path, default=None)
    parser.add_argument('--no-poc', action='store_true', help='Skip on-demand Bubblewrap dynamic PoC verification')
    parser.add_argument('--threshold', type=float, default=0.0)
    args = parser.parse_args()

    agent = FinSecAuditAgent(
        base_path=args.base,
        adapter_path=args.adapter,
        knowledge_path=args.knowledge,
        enable_poc=not args.no_poc,
        margin_threshold=args.threshold,
    )
    result = agent.audit_file(args.file)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
