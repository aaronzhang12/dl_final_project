"""Read archive metadata only; never score or choose actions."""
import argparse
import json
from pathlib import Path
import numpy as np
import zarr


def inspect(path):
    root = zarr.open_group(str(path), mode='r')
    arrays = {}
    def visit(name, obj):
        if isinstance(obj, zarr.Array):
            arrays[name] = dict(shape=list(obj.shape), chunks=list(obj.chunks),
                                dtype=str(obj.dtype), fill_value=str(obj.fill_value))
    root.visititems(visit)
    axes = {}
    if 'dim_keys' in root:
        for key in root['dim_keys'][:].tolist():
            if isinstance(key, bytes):
                key = key.decode()
            axes[key] = root['dim_samples/' + key][:].tolist()
    report = dict(path=str(path.resolve()), root_attrs=dict(root.attrs),
                  axes_in_storage_order=axes, arrays=arrays)
    name = 'traj_occu_rechunk_action'
    if name in root:
        a = root[name]
        report['recorded_start_axis_size'] = a.shape[-3]
        report['three_start_protocol_supported'] = a.shape[-3] == 3
    if 'transformer' in root.attrs:
        t = root.attrs['transformer']
        scale = np.array(t['grid_shape']) / (np.array(t['high']) - t['low'])
        report['pixels_per_meter_by_axis'] = scale.tolist()
        report['official_cm_per_pixel'] = float(100 / scale.mean())
        report['isotropic_scale'] = bool(np.allclose(scale, scale[0]))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path, help='Extracted Zarr directory')
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'results/archive_inventory.json')
    args = p.parse_args()
    if not (args.archive / '.zgroup').is_file():
        p.exit(2, 'No extracted Zarr group found. Dataset access is required; no analysis was run.\n')
    result = inspect(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)
