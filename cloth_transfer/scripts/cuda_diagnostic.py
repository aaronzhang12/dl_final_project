"""Driver-only diagnostics inside a Slurm container; no simulation or retries."""
import ctypes
import json
import os
import sys
result = {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}
try:
    driver = ctypes.CDLL('libcuda.so.1')
    result['cuInit'] = driver.cuInit(0)
    count = ctypes.c_int()
    result['cuDeviceGetCount'] = driver.cuDeviceGetCount(ctypes.byref(count))
    result['device_count'] = count.value
    result['driver_mappings'] = [line.strip() for line in open('/proc/self/maps') if 'libcuda' in line]
except Exception as error:
    result['error'] = str(error)
print(json.dumps(result, indent=2))
sys.exit(0 if result.get('cuInit') == 0 and result.get('device_count', 0) > 0 else 1)
