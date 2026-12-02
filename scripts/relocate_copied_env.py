"""Rehome console scripts after copying a same-ABI virtual environment."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--old-root', required=True)
    parser.add_argument('--new-root', type=Path, required=True)
    parser.add_argument('--env-name', default='.venv')
    args = parser.parse_args()
    old = args.old_root.encode()
    new = str(args.new_root).encode()
    env = args.new_root / args.env_name
    changed = []
    paths = list((env / 'bin').iterdir()) + list(env.glob('lib/python*/site-packages/*.pth'))
    for p in paths:
        if not p.is_file() or p.is_symlink():
            continue
        content = p.read_bytes()
        if b'\0' not in content and old in content:
            p.write_bytes(content.replace(old, new))
            changed.append(str(p.relative_to(env)))
    print('Relocated console scripts and .pth files:', len(changed))


if __name__ == '__main__':
    main()
