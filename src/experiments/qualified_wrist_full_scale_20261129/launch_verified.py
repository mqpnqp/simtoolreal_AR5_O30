"""Launch and supervise four GPU-isolated SAPG ranks (24,576 environments total)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
import time
from types import SimpleNamespace
from config import overrides as native_overrides, ROOT, HERE, ROBOT_CONFIG, ENV, HAND_DRIVE_CSV, HAND_DRIVE_SHA256, HAND_DRIVE, BRANCH, CANDIDATE

def overrides(args, output):
    return native_overrides(output,args.epochs,args.checkpoint,args.num_envs,
                            drive_csv=output.parent/'parameter_snapshot/named_gain_table.csv')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    limit = parser.add_mutually_exclusive_group(required=True)
    limit.add_argument('--epochs', type=int)
    limit.add_argument('--until-stopped', action='store_true', help='No epoch or default wall-time limit; stop with the run directory STOP file')
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--timeout', type=int, default=None)
    if args.until_stopped:
        args.epochs = -1
    if args.timeout is None:
        args.timeout = 0 if args.until_stopped else 172800
    assert (args.epochs == -1 or args.epochs > 0) and args.save_every > 0 and args.timeout >= 0
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'parameter_snapshot'
    snapshot.mkdir()
    (snapshot/'named_gain_table.csv').write_bytes(HAND_DRIVE_CSV.read_bytes())
    write_json(snapshot/'hand_drive_D.json',dict(csv_sha256=HAND_DRIVE_SHA256,
        source=str(HAND_DRIVE_CSV),source_kind='project engineering D-group; not manufacturer servo calibration',
        named_hand_drive=HAND_DRIVE))
    for name in ('config.py','native_runtime.py','robot_profile.json','reset_geometry.py','reset_geometry.json','replay.py','candidate.json','wrist_control.py','ar5_runtime.py'):
        (snapshot/name).write_bytes(((ROBOT_CONFIG if name.endswith('.json') else HERE)/name).read_bytes())
    write_json(snapshot/'sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in snapshot.iterdir() if p.is_file()})
    sources = [HERE/'config.py', HERE/'native_runtime.py', HERE/'entry.py', ROBOT_CONFIG/'robot_profile.json', ROBOT_CONFIG/'reset_fk_audit.json', HERE/'reset_geometry.py', ROBOT_CONFIG/'reset_geometry.json', Path(__file__)]
    for directory in [ROOT/'scripts/local_gym/adapter', ROOT/'src/isaacgymenvs/tasks/simtoolreal', ROOT/'src/isaacgymenvs/cfg', ROOT/'src/rl_games/rl_games']:
        sources += [p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')]
    sources += list((ROOT/'assets/pad99r4').rglob('*.urdf'))
    sources += [HAND_DRIVE_CSV]
    sources += [HERE/name for name in ('replay.py','wrist_control.py','ar5_runtime.py','entry_local_cache.py')] + [ROBOT_CONFIG/'candidate.json']
    urdf=ROOT/'assets'/CANDIDATE['asset']
    sources.append(urdf)
    for mesh in ET.parse(urdf).findall('.//mesh'):
        actual=(urdf.parent/mesh.get('filename')).resolve()
        assert ROOT in actual.parents and actual.is_file()
        sources.append(actual)
    files = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write_json(output/'branch_definition.json',dict(branch=BRANCH, old_checkpoint=None,
        hand_drive_csv_sha256=HAND_DRIVE_SHA256,files_sha256=files))
    resume = json.loads(args.resume.read_text()) if args.resume else None
    if resume:
        parent = json.loads((args.resume.parent/'branch_definition.json').read_text())
        assert parent['branch']==BRANCH and parent['files_sha256']==files, 'Only identical D-group baseline checkpoints may resume'
        assert resume['world_size'] == 4 and (args.epochs == -1 or resume['epoch'] < args.epochs)
        assert [row['rank'] for row in resume['ranks']] == list(range(4))
        for row in resume['ranks']:
            path = Path(row['checkpoint']['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['checkpoint']['sha256']
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    processes, streams, positions = [], [], [0]*4
    start = time.monotonic()
    failure = None
    pattern = re.compile(
        r'\[Error\]|illegal memory access|CUDA error:|out of memory|foundLost\w*PairsCapacity|'
        r'Segmentation fault|Traceback \(most recent|'
        r'(?:overflow|exceed|increase|insufficient|dropped)[^\n]*(?:contact|patch|pair|buffer|capacity)|'
        r'(?:max_gpu_contact_pairs|maxGpuContactPairs|GpuContactBuffer|gpu contact.{0,20}(?:buffer|capacity))'
        r'[^\n]*(?:overflow|exceed|increase|insufficient|dropped|warning)', re.I)
    def interrupted(signum, frame):
        raise SystemExit('Supervisor received signal %d' % signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for rank in range(4):
            directory = output/('rank%d' % rank)
            directory.mkdir()
            checkpoint = resume['ranks'][rank]['checkpoint']['path'] if resume else ''
            opts = overrides(SimpleNamespace(num_envs=6144, epochs=args.epochs, checkpoint=checkpoint), directory)
            changes = {'multi_gpu': 'True', 'train.params.config.multi_gpu': 'True',
                'train.params.config.minibatch_size': 24576,
                'train.params.config.central_value_config.minibatch_size': 24576,
                'experiment': '00_ar5_o30_native_random_goal', 'seed': 0}
            opts = [x for x in opts if x.split('=',1)[0] not in changes]
            opts += ['%s=%s' % item for item in changes.items()]
            (directory/'overrides.txt').write_text('\n'.join(opts)+'\n')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                LOCAL_RANK='0', RANK=str(rank), WORLD_SIZE='4', MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port),
                SIMTOOLREAL_WORLD_SIZE='4', SIMTOOLREAL_DISTRIBUTED='1',
                SIMTOOLREAL_PHYSICAL_GPU=str(rank), SIMTOOLREAL_DISTRIBUTED_DIR=str(output),
                SIMTOOLREAL_RUN_DIR=str(directory), SIMTOOLREAL_SAVE_EPOCHS=str(args.save_every),
                SIMTOOLREAL_OVERRIDE_FILE=str(directory/'overrides.txt'), LINKER_NUM_ENVS='6144',
                GYM_LINKER_INTERVAL='0', GYM_L40_NATIVE_SMOKE='0', PYTHONUNBUFFERED='1',
                NCCL_ASYNC_ERROR_HANDLING='1', NATIVE_GOAL_RESUME=str(args.resume or ''))
            cache=directory/'runtime_cache'
            cache.mkdir()
            env.update(TMPDIR=str(cache), XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache/'cuda'), WANDB_MODE='disabled')
            cmd = ['bash', str(ROOT/'scripts/local_gym/python.sh'), '-B', str(HERE/'entry_local_cache.py'), *opts]
            with (directory/'resolved_config.yaml').open('w') as stream:
                subprocess.run(cmd+['--cfg','job','--resolve'], env=env, stdout=stream, check=True)
            env['GYM_L40_NATIVE_SMOKE'] = '1'
            log = (directory/'train.log').open('x')
            streams.append(log)
            processes.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        write_json(output/'launch.json', dict(timestamp=time.time(), utc=datetime.now(timezone.utc).isoformat(),
            supervisor_pid=os.getpid(), rank_pids=[p.pid for p in processes],
            epochs=args.epochs, until_stopped=args.until_stopped, timeout_seconds=args.timeout,
            resume=str(args.resume) if args.resume else None,
            checkpoint_interval_epochs=args.save_every, num_envs=24576, per_rank_envs=6144,
            per_rank_group_size=1024, per_rank_minibatch=24576, world_size=4,
            hand_drive_csv_sha256=HAND_DRIVE_SHA256,parameter_snapshot=str(snapshot),
            noise_and_delays={key: ENV[key] for key in (
                'useObsDelay', 'obsDelayMax', 'useActionDelay', 'actionDelayMax',
                'useObjectStateDelayNoise', 'objectStateDelayMax',
                'objectStateXyzNoiseStd', 'objectStateRotationNoiseDegrees',
                'jointVelocityObsNoiseStd', 'objectScaleNoiseMultiplierRange',
                'forceScale', 'torqueScale')},
            normalization='rank 0 buffers broadcast after each epoch'))
        while True:
            codes = [p.poll() for p in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError('Worker exited: '+repr(codes))
            for rank in range(4):
                with (output/('rank%d/train.log'%rank)).open(errors='replace') as stream:
                    stream.seek(positions[rank]); chunk = stream.read(); positions[rank] = stream.tell()
                if pattern.search(chunk):
                    raise RuntimeError('Rank %d error: %s' % (rank, pattern.search(chunk).group()))
            if all(code == 0 for code in codes):
                break
            if args.timeout > 0 and time.monotonic()-start > args.timeout:
                raise RuntimeError('Training supervisor time limit reached')
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            values = [[int(v.strip()) for v in line.split(',')] for line in gpu.strip().splitlines()]
            available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
            stat = os.statvfs(output)
            disk_free = stat.f_bavail*stat.f_frsize
            sample = dict(timestamp=time.time(), gpu=values, host_available_bytes=available, disk_free_bytes=disk_free)
            with (output/'resources.jsonl').open('a') as stream:
                stream.write(json.dumps(sample)+'\n')
            if any(total-used < 8192 for _,used,total,_ in values):
                raise RuntimeError('GPU free memory below 8 GiB guard')
            if available < 64*1024**3:
                raise RuntimeError('System available memory below 64 GiB guard')
            if disk_free < 30*1024**3:
                raise RuntimeError('Disk free space below 30 GiB guard')
            time.sleep(1)
    except BaseException as error:
        failure = repr(error)
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
        for stream in streams:
            stream.close()
        write_json(output/'process.json', dict(exit_codes=[p.returncode for p in processes],
            failure=failure, elapsed_seconds=time.monotonic()-start, finished_utc=datetime.now(timezone.utc).isoformat()))
    if failure:
        raise SystemExit(failure)

if __name__ == '__main__':
    main()
