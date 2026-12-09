import os
"""CPU-validated, atomically published checkpoints in native rank-0 format."""
import hashlib
import os
import tempfile
from pathlib import Path
import torch


def finite_tensors(value, path='state'):
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError('Non-finite tensor: ' + path)
    elif isinstance(value, dict):
        for key, child in value.items():
            finite_tensors(child, path+'.'+str(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            finite_tensors(child, path+'.'+str(index))


def validate(state, epoch, frame):
    for key in ('model','assymetric_vf_nets','optimizer','scaler','rnn_states','gym_l40_resume',
                'linker_full_resume_v1','trackers','env_state','obs','dones','current_rewards',
                'current_shaped_rewards','current_lengths'):
        if key not in state:
            raise ValueError('Missing checkpoint key: '+key)
    if state['epoch'] != epoch or state['frame'] != frame:
        raise ValueError('Checkpoint epoch/frame does not match the completed epoch')
    for optimizer in (state['optimizer'], state['gym_l40_resume']['critic_optimizer']):
        if not optimizer['state'] or not optimizer['param_groups']:
            raise ValueError('Optimizer has no completed updates')
    if not state['scaler'] or state['scaler']['scale'] <= 0:
        raise ValueError('Missing/invalid AMP scaler state')
    finite_tensors(state)


def atomic_checkpoint(state, destination, epoch, frame):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(str(destination))
    validate(state, epoch, frame)
    fd, temporary = tempfile.mkstemp(prefix=destination.name+'.', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save({0:state}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        loaded = torch.load(temporary, map_location='cpu')
        validate(loaded[0], epoch, frame)
        del loaded
        digest = hashlib.sha256()
        with open(temporary,'rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024), b''):
                digest.update(block)
        size = os.path.getsize(temporary)
        if size == 0:
            raise ValueError('Empty checkpoint')
        os.replace(temporary,destination)
        directory_fd = os.open(str(destination.parent), os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return dict(path=str(destination), epoch=epoch, frame=frame,
                    size_bytes=size, sha256=digest.hexdigest(), cpu_validation='PASS')
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
