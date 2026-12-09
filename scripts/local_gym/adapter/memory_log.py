import os
import csv
import os
import sys
import time
from pathlib import Path
import pynvml as nv

REPORT = (Path(os.environ['SIMTOOLREAL_RUN_DIR']) / '.')
nv.nvmlInit()
GPU_INDEX = int(os.environ.get('SIMTOOLREAL_PHYSICAL_GPU', '0'))
DEVICE = nv.nvmlDeviceGetHandleByIndex(GPU_INDEX)


def device_sample():
    mem = nv.nvmlDeviceGetMemoryInfo(DEVICE)
    util = nv.nvmlDeviceGetUtilizationRates(DEVICE)
    processes = {}
    for getter in (nv.nvmlDeviceGetComputeRunningProcesses, nv.nvmlDeviceGetGraphicsRunningProcesses):
        try:
            for p in getter(DEVICE):
                processes[p.pid] = p.usedGpuMemory
        except nv.NVMLError:
            pass
    return dict(timestamp=time.time(), gpu=GPU_INDEX, device_total=mem.total,
                device_used=mem.used, device_free=mem.free,
                gpu_util=util.gpu, memory_util=util.memory,
                power_w=nv.nvmlDeviceGetPowerUsage(DEVICE)/1000,
                temperature_c=nv.nvmlDeviceGetTemperature(DEVICE, nv.NVML_TEMPERATURE_GPU),
                visible_processes=processes)


def append_csv(path, row):
    exists = path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def snapshot(stage):
    row = device_sample()
    processes = row.pop('visible_processes')
    row.update(pid=os.getpid(), stage=stage, run=os.environ.get('GYM_SMOKE_RUN', 'unknown'),
               process_gpu_used=processes.get(os.getpid()),
               other_process_gpu_used=sum(v for k,v in processes.items() if k != os.getpid()) if os.getpid() in processes else None)
    torch = sys.modules.get('torch')
    active = torch is not None and torch.cuda.is_initialized()
    row.update(torch_allocated=torch.cuda.memory_allocated() if active else 0,
               torch_reserved=torch.cuda.memory_reserved() if active else 0,
               torch_peak_allocated=torch.cuda.max_memory_allocated() if active else 0,
               torch_peak_reserved=torch.cuda.max_memory_reserved() if active else 0,
               cuda_free=torch.cuda.mem_get_info()[0] if active else None)
    row['device_minus_torch_reserved_unattributed'] = row['device_used'] - row['torch_reserved']
    append_csv(REPORT/'gpu_memory_by_stage.csv', row)
    print('MEMORY', stage, 'device_used_GiB', round(row['device_used']/2**30,3),
          'free_GiB', round(row['device_free']/2**30,3), flush=True)
    return row

