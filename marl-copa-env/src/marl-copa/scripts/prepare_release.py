#!/usr/bin/env python3
"""Create a clean GitHub candidate without deleting experiments or editing the Git index."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
# Top-level files and public test modules included in a release.
ROOT_FILES = ('LICENSE', 'README.md', 'requirements-training.txt', 'requirements-logging.txt', 'run.sh', '.gitignore')
PUBLIC_TESTS = ('test_toolkit.py', 'test_summarization.py', 'test_release.py', 'integration_toolkit.py')
# Patterns that look like embedded credentials; a match aborts the export.
SECRET_PATTERNS = (
    re.compile(r'wandb\.login\s*\([^\n]*(?:key|api_key)\s*=\s*[\"\x27][^\"\x27]{16,}[\"\x27]'),
    re.compile(r'(?i)(?:WANDB_API_KEY|OPENAI_API_KEY|api_key|access_token|secret_key)\s*[:=]\s*[\"\x27][A-Za-z0-9_\-]{20,}[\"\x27]'),
    re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'),
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
)


def sha(path):
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generated_upstream(name):
    """Return True for generated upstream files (bytecode, egg-info) that are left out."""
    path = Path(name)
    return '__pycache__' in path.parts or path.suffix in ('.pyc', '.pyo') or any(p.endswith('.egg-info') for p in path.parts)


def candidate_files(root):
    """List all files that belong in a release, after verifying the pinned author source.

    Args:
        root: Project root.

    Returns:
        ``(sorted relative names, parsed copa/UPSTREAM.json)``.

    Raises:
        ValueError: If a pinned author file is missing or its hash differs.
    """
    names = list(ROOT_FILES)
    for folder, suffixes in [('support', {'.py'}), ('configs', {'.yaml'}),
                             ('scripts', {'.py', '.sh'}), ('docs', {'.md', '.txt', '.json'})]:
        names += [str(p.relative_to(root)) for p in sorted((root / folder).iterdir())
                  if p.is_file() and p.suffix in suffixes]
    names += ['tests/' + name for name in PUBLIC_TESTS if (root / 'tests' / name).is_file()]
    metadata = json.loads((root / 'copa/UPSTREAM.json').read_text())
    for name, expected in metadata['source_sha256'].items():
        path = (root / 'copa' / name).resolve()
        if (root / 'copa').resolve() not in path.parents or not path.is_file() or sha(path) != expected:
            raise ValueError('Public source mismatch: ' + name)
        if not generated_upstream(name):
            names.append('copa/' + name)
    return sorted(set(names)), metadata


def prepare(output, root=ROOT):
    """Copy the release files into a new directory and write RELEASE_MANIFEST.json.

    Args:
        output: New directory (must not exist and must not be the project itself).
        root: Project root.

    Returns:
        The release report (file hashes, counts, provenance flags).
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output in root.parents:
        raise ValueError('Output must not replace the working tree or an ancestor')
    if output.exists():
        raise FileExistsError('Release output already exists: ' + str(output))
    names, upstream = candidate_files(root)
    for name in names:
        source = root / name
        if source.is_symlink():
            raise ValueError('Unexpected release symlink: ' + name)
        if source.suffix in {'.py', '.sh', '.yaml', '.yml', '.json', '.md', '.txt'}:
            content = source.read_text()
            if any(pattern.search(content) for pattern in SECRET_PATTERNS):
                raise ValueError('Possible embedded credential; refusing export: ' + name)
    # Validation finishes before any output is created.
    output.mkdir(parents=True)
    for name in names:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, destination)
    keep = {name: value for name, value in upstream['source_sha256'].items() if not generated_upstream(name)}
    original = upstream.get('upstream_source_sha256', upstream['source_sha256'])
    metadata = dict(upstream, source_sha256=keep, upstream_source_sha256=original,
        excluded_generated_sha256={name: value for name, value in original.items() if generated_upstream(name)},
        distribution_note='Public Python/environment/data files are unchanged. Upstream bytecode and egg-info are omitted.')
    (output / 'copa/UPSTREAM.json').write_text(json.dumps(metadata, indent=2) + '\n')
    ignore = (output / '.gitignore').read_text().split('# RAW_UPSTREAM_ONLY:')[0]
    (output / '.gitignore').write_text(ignore)
    for name in ('copa/test.npy', 'copa/main.py', 'support/runtime.py', 'scripts/train.sh'):
        if not (output / name).is_file():
            raise ValueError('Required release file missing: ' + name)
    files = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    report = dict(files=files, file_count=len(files), total_bytes=sum((output / p).stat().st_size for p in files),
                  source_commit=metadata['source_commit'], runtime_source_files=len(keep),
                  omitted_upstream_generated_files=len(metadata['excluded_generated_sha256']),
                  excluded_local_directories=['src-2', 'results', 'logs', '.git'],
                  legacy_root_code_included=False, upstream_runtime_bytes_unchanged=True,
                  credential_pattern_scan='No matches in allowlisted text files; not a universal secret detector')
    (output / 'RELEASE_MANIFEST.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    """Command-line entry point: ``scripts/prepare_release.py --output DIR``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.output)
    print('RELEASE_PREPARED', args.output.resolve())
    print('Files:', report['file_count'], 'bytes:', report['total_bytes'],
          'runtime public files:', report['runtime_source_files'])
    print('Experiments, checkpoints, historical code and Git metadata were preserved in the original workspace.')


if __name__ == '__main__':
    main()
