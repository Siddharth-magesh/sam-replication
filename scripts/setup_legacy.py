import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tarfile
import urllib.request


REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Create the legacy SAM Python/CUDA environment on Linux.')
    parser.add_argument('--runtime-dir', default=str(REPO / '.runtime' / 'sam-legacy'))
    args = parser.parse_args()
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise SystemExit('Run this setup on the Linux x86_64 Colab/Jetstream2 GPU machine.')
    root = Path(args.runtime_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    toolchain = root / 'toolchain'
    venv = REPO / '.venv-sam'
    python = venv / 'bin' / 'python'
    manager = root / 'bin' / 'micromamba'
    setup_log = root / 'setup.log'

    def command(argv, env=None):
        print('Running:', shlex.join([str(a) for a in argv]), flush=True)
        with setup_log.open('a', encoding='utf-8') as log:
            process = subprocess.Popen([str(a) for a in argv], stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, env=env)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError('Setup failed; see ' + str(setup_log))

    if not manager.exists():
        url = 'https://micro.mamba.pm/api/micromamba/linux-64/latest'
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        with tarfile.open(fileobj=io.BytesIO(content), mode='r:bz2') as archive:
            member = archive.getmember('bin/micromamba')
            if not member.isfile():
                raise RuntimeError('Invalid micromamba archive.')
            manager.parent.mkdir(parents=True, exist_ok=True)
            manager.write_bytes(archive.extractfile(member).read())
        manager.chmod(0o755)
        (root / 'bootstrap.json').write_text(json.dumps(dict(url=url,
            archive_sha256=hashlib.sha256(content).hexdigest()), indent=2))
    env = os.environ.copy()
    env['MAMBA_ROOT_PREFIX'] = str(root / 'mamba')
    action = 'install' if (toolchain / 'conda-meta').exists() else 'create'
    command([manager, action, '-y', '-p', toolchain, '--override-channels', '-c', 'conda-forge',
             'python=3.8.20', 'pip=24.0', 'cudatoolkit=11.0.3', 'cudnn=8.0.5'], env)
    command([manager, 'install', '-y', '-p', toolchain, '--override-channels',
             '-c', 'nvidia/label/cuda-11.3.1', 'cuda-nvcc=11.3.122'], env)
    if not python.exists():
        if venv.exists():
            raise RuntimeError('Incomplete .venv-sam exists; inspect it before recreating the environment.')
        command([toolchain / 'bin' / 'python', '-m', 'venv', venv], env)
    command([python, '-m', 'pip', 'install', 'pip==24.0', 'setuptools==59.8.0', 'wheel==0.37.1'], env)
    requirements = (REPO / 'requirements.txt').read_text().replace(
        'absl-py==0.11.0', 'absl-py==0.10.0').replace('jaxlib==0.1.57', 'jaxlib==0.1.57+cuda110')
    runtime_requirements = root / 'requirements-runtime.txt'
    runtime_requirements.write_text(requirements)
    command([python, '-m', 'pip', 'install', '-r', runtime_requirements,
             '-f', 'https://storage.googleapis.com/jax-releases/jax_cuda_releases.html'], env)
    command([python, '-m', 'pip', 'check'], env)
    cuda = root / 'cuda'
    libdevice = sorted(toolchain.rglob('libdevice.10.bc'))
    if not libdevice or not (toolchain / 'bin' / 'ptxas').exists():
        raise RuntimeError('CUDA compiler/libdevice missing.')
    (cuda / 'nvvm' / 'libdevice').mkdir(parents=True, exist_ok=True)
    (cuda / 'bin').mkdir(exist_ok=True)
    shutil.copy2(str(libdevice[0]), str(cuda / 'nvvm' / 'libdevice' / 'libdevice.10.bc'))
    shutil.copy2(str(toolchain / 'bin' / 'ptxas'), str(cuda / 'bin' / 'ptxas'))
    packages = [json.loads(p.read_text()) for p in (toolchain / 'conda-meta').glob('*.json')]
    (root / 'conda-packages.json').write_text(json.dumps(packages, indent=2))
    settings = dict(PATH=str(venv / 'bin') + ':' + str(toolchain / 'bin') + ':' + env.get('PATH', ''),
        SAM_LEGACY_TOOLCHAIN=str(toolchain),
        LD_LIBRARY_PATH=str(toolchain / 'lib') + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else ''),
        CUDA_HOME=str(cuda), CUDA_PATH=str(cuda), CUDA_VISIBLE_DEVICES=env.get('CUDA_VISIBLE_DEVICES', '0'),
        XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONHASHSEED='0',
        TF_CUDNN_DETERMINISTIC='1', TF_DETERMINISTIC_OPS='0',
        XLA_FLAGS='--xla_gpu_cuda_data_dir=' + str(cuda) + ' --xla_gpu_deterministic_reductions=true',
        TFDS_DATA_DIR=str(REPO / 'data' / 'tensorflow_datasets'))
    lines = ['source ' + shlex.quote(str(venv / 'bin' / 'activate'))]
    for key, value in settings.items():
        if key in ('CUDA_VISIBLE_DEVICES', 'TFDS_DATA_DIR'):
            lines.append('export ' + key + '="${' + key + ':-' + value + '}"')
        else:
            lines.append('export ' + key + '=' + shlex.quote(value))
    (REPO / '.runtime').mkdir(exist_ok=True)
    (REPO / '.runtime' / 'activate-sam.sh').write_text('\n'.join(lines) + '\n')
    env.update(settings)
    command([python, '-c',
        'from experiments.sam_hypothesis.runtime import initialize; '
        'print(initialize()); import jax; import jax.numpy as jnp; '
        'jax.jit(lambda x: x @ x)(jnp.ones((8,8))).block_until_ready(); print("GPU ready")'], env)
    (root / 'pip-freeze.txt').write_text(subprocess.check_output([python, '-m', 'pip', 'freeze'], text=True))
    print('Ready. Run: bash scripts/run_hypothesis.sh smoke --output results/colab-smoke --epochs 1')


if __name__ == '__main__':
    os.chdir(str(REPO))
    main()
