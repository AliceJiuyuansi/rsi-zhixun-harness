"""Deterministic continuation trials using only the supplied training rows."""

from copy import deepcopy

import numpy as np

from evidence import TrainingSplit


def modes(model):
    common = ['plain', 'hard']
    if model.meta['task'] == 'classification':
        return common + ['balanced'] + ['focus_' + name for name in model.meta['classes']]
    return common + ['short', 'over']


def validate_spec(model, spec):
    if type(spec) is not dict or spec.keys() != {'mode', 'epochs', 'lr', 'batch'}:
        raise ValueError('expected exactly mode, epochs, lr and batch')
    if type(spec['mode']) is not str or spec['mode'] not in modes(model):
        raise ValueError('unsupported training mode')
    if type(spec['epochs']) is not int or not 1 <= spec['epochs'] <= 12:
        raise ValueError('epochs must be an integer in [1, 12]')
    lr = spec['lr']
    if type(lr) not in (int, float) or not .0001 <= lr <= .012:
        raise ValueError('lr must be in [0.0001, 0.012]')
    if type(spec['batch']) is not int or spec['batch'] not in (16, 32, 64, 128, 256):
        raise ValueError('invalid batch size')


def _extra_rows(model, x, y, mode):
    """Duplicate each selected row once. Hard and short take the top third."""
    if mode.startswith('focus_'):
        label = model.meta['classes'].index(mode.removeprefix('focus_'))
        return np.flatnonzero(y == label)
    if mode == 'balanced':
        labels, counts = np.unique(y, return_counts=True)
        largest = counts.max()
        extra = []
        for label, count in zip(labels, counts):
            # Spread duplicates across the class without exceeding its original size.
            take = min(count, largest - count)
            if take:
                rows = np.flatnonzero(y == label)
                extra.extend(rows[np.arange(take) * count // take])
        return extra
    if mode == 'plain':
        return []
    if mode == 'short':
        rank = y
    else:
        prediction = model.predict(x)
        if mode == 'over':
            return np.flatnonzero(prediction > y)
        if model.meta['task'] == 'classification':
            rank = prediction[np.arange(len(y)), y]
        else:
            rank = -np.abs(prediction - y)
    return np.argsort(rank, kind='stable')[:(len(y) + 2) // 3]


def fit_trial(model, train, spec):
    """Freeze sampling before the first update and resume an independent copy."""
    validate_spec(model, spec)
    if not isinstance(train, TrainingSplit):
        raise ValueError('expected verified training split')
    if train.get('paths') != model.meta['paths']:
        raise ValueError('training feature schema mismatch')
    child = deepcopy(model)
    child.meta.update(learning_rate=spec['lr'], batch_size=spec['batch'])
    x, y = train['x'], train['y']
    extra = _extra_rows(child, x, y, spec['mode'])
    if len(extra):
        rows = np.concatenate((np.arange(len(y)), extra))
        x, y = x[rows], y[rows]
    losses = child.fit(x, y, spec['epochs'])
    return child, losses
