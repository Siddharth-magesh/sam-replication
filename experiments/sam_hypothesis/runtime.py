import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

from .artifacts import ROOT


PINS = {'jax': '0.2.6', 'jaxlib': '0.1.57+cuda110', 'flax': '0.2.2',
        'tensorflow': '2.3.1', 'numpy': '1.18.5', 'tensorflow-datasets': '4.1.0'}


def initialize(require_gpu=True):
    if platform.python_version() != '3.8.20':
        raise RuntimeError('Use scripts/run_hypothesis.sh with the isolated Python 3.8 environment.')
    versions = {name: importlib.metadata.version(name) for name in PINS}
    if versions != PINS:
        raise RuntimeError('Legacy dependency mismatch: ' + repr(versions))
    toolchain = Path(os.environ['SAM_LEGACY_TOOLCHAIN'])
    cuda_packages = {item['name']: item['version'] for path in (toolchain / 'conda-meta').glob('*.json')
                     for item in [json.loads(path.read_text())]
                     if item['name'] in ('cudatoolkit', 'cudnn', 'cuda-nvcc')}
    for name, version in {'cudatoolkit': '11.0.3', 'cudnn': '8.0.5', 'cuda-nvcc': '11.3.122'}.items():
        if not cuda_packages.get(name, '').startswith(version):
            raise RuntimeError('Legacy CUDA package mismatch: ' + repr(cuda_packages))
    import tensorflow as tf
    tf.config.experimental.set_visible_devices([], 'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    import jax
    if require_gpu and (len(jax.local_devices()) != 1 or jax.local_devices()[0].platform != 'gpu'):
        raise RuntimeError('Expose exactly one GPU; CPU fallback is not an experiment run.')
    package = types.ModuleType('sam')
    package.__path__ = [str(ROOT)]
    sys.modules['sam'] = package
    from sam.sam_jax.models import wide_resnet
    from absl import flags
    if not flags.FLAGS.is_parsed():
        flags.FLAGS(['hypothesis'])
    flags.FLAGS.use_additional_skip_connections = False
    details = dict(python=platform.python_version(), packages=versions, cuda_packages=cuda_packages,
                   devices=[str(d) for d in jax.local_devices()], precision='float32',
                   env={k: os.environ.get(k) for k in (
                       'CUDA_VISIBLE_DEVICES', 'XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE',
                       'TF_CUDNN_DETERMINISTIC', 'TF_DETERMINISTIC_OPS', 'LD_LIBRARY_PATH',
                       'CUDA_HOME', 'SAM_LEGACY_TOOLCHAIN')})
    details['pip_freeze'] = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    if require_gpu:
        details['nvidia_smi'] = subprocess.check_output(['nvidia-smi'], text=True)
    return details


def synchronize(tree):
    import jax
    for leaf in jax.tree_leaves(tree):
        if hasattr(leaf, 'block_until_ready'):
            leaf.block_until_ready()
    return tree
