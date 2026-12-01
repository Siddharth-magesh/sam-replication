import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile


ROOT = Path(__file__).resolve().parents[2]


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append_json(path, value):
    with Path(path).open('a+b') as stream:
        end = stream.seek(0, os.SEEK_END)
        if end:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b'\n':
                stream.seek(0)
                raw = stream.read()
                boundary = raw.rfind(b'\n') + 1
                try:
                    json.loads(raw[boundary:])
                    stream.write(b'\n')
                except (json.JSONDecodeError, UnicodeDecodeError):
                    stream.truncate(boundary)
        stream.write((json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())


def read_rows(path):
    if not Path(path).exists():
        return []
    rows = []
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def reconcile_steps(path, step):
    rows = [r for r in read_rows(path) if r['step'] <= step]
    atomic_bytes(path, ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows).encode())


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sources():
    paths = []
    for directory in ('sam_jax', 'autoaugment', 'experiments', 'scripts', 'notebooks'):
        folder = ROOT / directory
        if folder.exists():
            paths.extend(p for p in folder.rglob('*') if p.suffix in ('.py', '.sh', '.json', '.ipynb'))
    paths.append(ROOT / 'requirements.txt')
    if (ROOT / 'LICENSE').exists():
        paths.append(ROOT / 'LICENSE')
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def git_info():
    def command(*args):
        return subprocess.check_output(['git', '-C', str(ROOT)] + list(args), text=True).strip()
    return dict(revision=command('rev-parse', 'HEAD'), branch=command('branch', '--show-current'),
                tracked_diff=command('diff', 'HEAD', '--', '.', ':!results', ':!experimental_results'))


@contextlib.contextmanager
def study_lock(output):
    import fcntl
    path = Path(output) / '.study.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another process owns this study. Use its existing session.')
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def snapshot(output, source_hashes):
    path = Path(output) / 'source.zip'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for relative in source_hashes:
            archive.write(str(ROOT / relative), relative)
    atomic_bytes(path, buffer.getvalue())


def bundle(output, include_checkpoints=False):
    output = Path(output).resolve()
    path = output.parent / (output.name + ('-full.zip' if include_checkpoints else '-report.zip'))
    files = [p for p in output.rglob('*') if p.is_file() and p.name != '.study.lock'
             and (include_checkpoints or p.suffix != '.msgpack') and '.tmp' not in p.name]
    write_json(output / 'checksums.json', {p.relative_to(output).as_posix(): file_hash(p)
                                         for p in files if p.name != 'checksums.json'})
    files = [p for p in files if p.name != 'checksums.json'] + [output / 'checksums.json']
    temporary = path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(str(temporary), 'w', zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(files):
            archive.write(str(source), output.name + '/' + source.relative_to(output).as_posix())
    os.replace(str(temporary), str(path))
    atomic_bytes(str(path) + '.sha256', (file_hash(path) + '  ' + path.name + '\n').encode())
    return path
