import os
"""Named joint mapping, exact collision exclusions and fast-training guards."""
import itertools
import math

OFF = ('useObsDelay', 'useActionDelay', 'useObjectStateDelayNoise',
       'enableCameraSensors', 'capture_video', 'capture_viewer', 'use_obs_dropout')
ZERO = ('obsDelayMax', 'actionDelayMax', 'objectStateDelayMax',
        'objectStateXyzNoiseStd', 'objectStateRotationNoiseDegrees',
        'jointVelocityObsNoiseStd', 'forceScale', 'torqueScale',
        'linVelImpulseScale', 'angVelImpulseScale')


def joint_permutation(actual, canonical):
    if len(actual) != 27 or len(set(actual)) != 27 or set(actual) != set(canonical):
        raise ValueError('Expected exactly the named 7 AR5 and 20 O30 joints')
    if actual[:7] != canonical[:7]:
        raise ValueError('Native action path requires seven arm joints first')
    return [actual.index(name) for name in canonical]


def collision_masks(names, pairs):
    """One bit per edge/triangle, without transitive collision suppression."""
    expected = {frozenset(pair) for pair in pairs}
    if any(len(p) != 2 or not p.issubset(names) for p in expected):
        raise ValueError('Unknown or repeated collision body')
    remaining = set(expected)
    groups = []
    for triple in itertools.combinations(names, 3):
        edges = {frozenset(p) for p in itertools.combinations(triple, 2)}
        if edges.issubset(expected) and len(edges & remaining) >= 2:
            groups.append(triple)
            remaining -= edges
    groups.extend(tuple(sorted(p)) for p in sorted(remaining, key=lambda x: sorted(x)))
    if len(groups) > 31:
        raise ValueError('Exact exclusions exceed supported positive filter bits')
    masks = dict.fromkeys(names, 0)
    for i, group in enumerate(groups):
        for name in group:
            masks[name] |= 1 << i
    for a, b in itertools.combinations(names, 2):
        assert bool(masks[a] & masks[b]) == (frozenset((a, b)) in expected)
    return masks


def validate_fast_config(cfg):
    e, sim = cfg['env'], cfg['sim']
    assert cfg['task']['randomize'] is False
    for key in OFF: assert e[key] is False, key
    for key in ZERO: assert e[key] == 0, key
    assert e['objectScaleNoiseMultiplierRange'] == [1., 1.]
    assert e['handMovingAverage'] == e['armMovingAverage'] == .1
    assert e['handMovingAverageFinal'] is e['armMovingAverageFinal'] is None
    assert e['controlFrequencyInv'] == 1
    assert math.isclose(sim['dt'], 1/60, abs_tol=1e-12)
    assert sim['substeps'] == 2
    assert sim['use_gpu_pipeline'] is True and sim['physx']['use_gpu'] is True
