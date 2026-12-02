import hashlib
import io
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

from .artifacts import atomic_bytes, file_hash, read_json, write_json


def load_split(data_dir, split):
    dataset = tfds.load('cifar10:3.0.2', data_dir=str(data_dir), split=split,
                        shuffle_files=False, batch_size=-1)
    arrays = tfds.as_numpy(dataset)
    return arrays['image'], arrays['label'].astype(np.int32)


def prepare(output, data_dir, config, smoke):
    output = Path(output)
    images, labels = load_split(data_dir, 'train')
    if len(labels) != 50000:
        raise RuntimeError('Expected 50,000 official CIFAR-10 training samples.')
    path = output / 'split.npz'
    if not path.exists() or not (output / 'data.json').exists():
        rng = np.random.RandomState(config['split_seed'])
        train, validation = [], []
        per_class = config['validation_size'] // 10
        for label in range(10):
            indices = rng.permutation(np.flatnonzero(labels == label))
            validation.extend(indices[:per_class])
            train.extend(indices[per_class:])
        train, validation = np.array(train), np.array(validation)
        rng.shuffle(train)
        rng.shuffle(validation)
        if smoke:
            train = train[:config['smoke_train_size']]
            validation = validation[:config['smoke_eval_size']]
        # The diagnostic subset is training-only and identical for every trajectory.
        diagnostic = train[:config['diagnostic_size']]
        total = np.zeros(3, np.float64)
        squares = np.zeros(3, np.float64)
        count = 0
        for offset in range(0, len(train), 256):
            x = images[train[offset:offset + 256]].astype(np.float64) / 255.0
            total += x.sum(axis=(0, 1, 2))
            squares += (x * x).sum(axis=(0, 1, 2))
            count += np.prod(x.shape[:3])
        mean = total / count
        std = np.sqrt(squares / count - mean ** 2)
        buffer = io.BytesIO()
        np.savez(buffer, train=train, validation=validation, diagnostic=diagnostic,
                 mean=mean.astype(np.float32), std=std.astype(np.float32))
        atomic_bytes(path, buffer.getvalue())
        write_json(output / 'data.json', dict(dataset='cifar10:3.0.2', split_seed=config['split_seed'],
            validation_size=len(validation), training_size=len(train), diagnostic_size=len(diagnostic),
            official_train_sha256=hashlib.sha256(images.tobytes() + labels.tobytes()).hexdigest(),
            split_sha256=file_hash(path), mean=mean.tolist(), std=std.tolist(),
            normalization='training-subset population channel mean/std',
            augmentation='horizontal flip, reflect pad 4, uniform 32x32 crop; NumPy epoch-seeded',
            smoke=smoke))
    info = read_json(output / 'data.json')
    if file_hash(path) != info['split_sha256']:
        raise RuntimeError('Saved split changed.')
    data_hash = hashlib.sha256(images.tobytes() + labels.tobytes()).hexdigest()
    if data_hash != info['official_train_sha256']:
        raise RuntimeError('Dataset order/content changed since split creation.')
    with np.load(path) as saved:
        split = {key: saved[key] for key in saved.files}
    return images, labels, split, info


def normalized(images, mean, std):
    return (images.astype(np.float32) / np.float32(255) - mean) / std


def training_batches(images, labels, split, config, seed, epoch, start=0):
    rng = np.random.RandomState(np.random.SeedSequence([seed, epoch, 2718]).generate_state(1)[0])
    order = rng.permutation(split['train'])
    flips = rng.randint(0, 2, len(order))
    crops = rng.randint(0, 9, (len(order), 2))
    size = config['batch_size']
    for batch in range(start, len(order) // size):
        begin = batch * size
        indices = order[begin:begin + size]
        batch_images = images[indices].copy()
        flipped = flips[begin:begin + size].astype(bool)
        batch_images[flipped] = batch_images[flipped, :, ::-1, :]
        padded = np.pad(batch_images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode='reflect')
        offsets = crops[begin:begin + size]
        ys = offsets[:, 0, None, None] + np.arange(32)[None, :, None]
        xs = offsets[:, 1, None, None] + np.arange(32)[None, None, :]
        result = padded[np.arange(size)[:, None, None], ys, xs]
        yield normalized(result, split['mean'], split['std']), labels[indices]


def evaluation_batches(images, labels, indices, split, batch_size):
    for offset in range(0, len(indices), batch_size):
        chosen = indices[offset:offset + batch_size]
        n = len(chosen)
        x = np.zeros((batch_size, 32, 32, 3), np.float32)
        y = np.zeros(batch_size, np.int32)
        x[:n] = normalized(images[chosen], split['mean'], split['std'])
        y[:n] = labels[chosen]
        yield x, y, np.arange(batch_size) < n
