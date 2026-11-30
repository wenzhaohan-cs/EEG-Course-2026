"""Audit published scores without altering their source files; not GPU replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    if out == root or root.is_relative_to(out):
        parser.error('Output must not contain the source checkout')
    if out.exists():
        parser.error('Choose a new output directory to preserve earlier logs')
    bench = root / 'research/icme2027/experiments/full-metric-benchmark'
    canonical = root / 'research/icme2027/paper/evidence/common-renderer-audit.json'
    stack = root / 'research/eeg_stack_20261112/code'
    required = [canonical, bench/'verify_canonical.py', bench/'collect_results.py',
                bench/'common-canonical-scores.tar', bench/'common-dino.tar',
                bench/'common-siglip2.tar', bench/'code/paper_independent_naming.py',
                stack/'paper_aggregate.py', stack/'build_paper_uniform_results.py']
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    if missing:
        parser.error('Incomplete source checkout: ' + ', '.join(missing))
    out.mkdir(parents=True)
    manifest = {'started_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'CPU archived-score verification; no GPU training or generation',
                'python': sys.version, 'source_sha256':
                {str(p.relative_to(root)): digest(p) for p in required}, 'runs': []}
    snapshot = out / 'table_work'
    snapshot.mkdir()
    # Collect_results writes beside itself; use a private copy to preserve evidence.
    for name in ['collect_results.py', 'common-dino.tar', 'common-siglip2.tar']:
        shutil.copy2(bench/name, snapshot/name)
    (snapshot/'code').mkdir()
    shutil.copy2(bench/'code/paper_independent_naming.py', snapshot/'code/paper_independent_naming.py')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    env['PYTHONPATH'] = str(root/'src') + os.pathsep + env.get('PYTHONPATH', '')
    commands = [
        ('verify_canonical', [str(bench/'verify_canonical.py'), '--stack-code', str(stack), '--canonical', str(canonical)]),
        ('rebuild_tables', [str(snapshot/'collect_results.py'), '--aggregate-source', str(stack/'paper_aggregate.py'), '--canonical', str(canonical), '--siglip-archive', str(snapshot/'common-siglip2.tar')]),
        ('tests', ['-m', 'pytest', '-q', '--junitxml', str(out/'tests.xml')]),
    ]
    for name, argv in commands:
        started = time.perf_counter()
        command = [sys.executable, *argv]
        with (out/f'{name}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        manifest['runs'].append({'name': name, 'command': command,
                                 'exit_code': result.returncode,
                                 'elapsed_seconds': time.perf_counter()-started})
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'{name}: exit {result.returncode}', flush=True)
    with (out/'environment.txt').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], cwd=root, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=False)
    manifest['all_passed'] = all(x['exit_code'] == 0 for x in manifest['runs'])
    manifest['completed_utc'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return 0 if manifest['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
