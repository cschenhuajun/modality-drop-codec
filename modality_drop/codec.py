"""Depth stream entry points using affine, sparse and VVC operators."""
from pathlib import Path
import math
import struct
import subprocess

import numpy as np

from .alignment import (D_MAX_M, AlignmentSufficientStatistics, decode_parameters,
                        encode_parameters, reconstruct_depth)
from .window import fit_windowed_parameters
from .container import pack_container, unpack_container
from .sparse import (build_dictionary, rank_sparse_proposals,
                     select_sparse_correction, reconstruct_from_records)
from . import sparse_stream as syntax

HEADER = struct.Struct('<4sHHIIffI')
SHAPE = (480, 640)


def arrays(directory):
    files = sorted(Path(directory).glob('*.npy'))
    if not files:
        raise RuntimeError(f'no NPY frames in {directory}')
    return files


def load(path):
    value = np.load(path).astype(np.float64).squeeze()
    if value.shape != SHAPE:
        raise RuntimeError(f'expected 480x640 frame: {path}')
    return value


def encode(prior, depth, output, *, kind='affine', k=4, qp=32,
           window_size=16, lattice_spacing=64, qstep_m=.01,
           coordinate_passes=2, vvenc=None):
    predictions = arrays(prior)
    ground_truth = sorted(Path(depth).glob('*.npy'))
    for index in range(max(len(predictions), len(ground_truth))):
        prior_name = predictions[index].name if index < len(predictions) else '<missing>'
        depth_name = ground_truth[index].name if index < len(ground_truth) else '<missing>'
        if prior_name != depth_name:
            raise RuntimeError(f'prior/depth frame names differ at index {index}: '
                               f'{prior_name!r} != {depth_name!r}')
    if type(window_size) is not int or window_size < 1:
        raise RuntimeError('window length must be a positive integer')
    if type(lattice_spacing) is not int or lattice_spacing < 1:
        raise RuntimeError('lattice spacing must be a positive integer')
    if not np.isfinite(qstep_m) or qstep_m <= 0:
        raise RuntimeError('quantization step must be finite and positive')
    if type(coordinate_passes) is not int or coordinate_passes < 0:
        raise RuntimeError('refinement passes must be a non-negative integer')
    if kind not in ('affine','sparse','dense'):
        raise RuntimeError('unsupported stream kind')
    if kind == 'sparse' and (type(k) is not int or k < 1):
        raise RuntimeError('K must be a positive integer')
    if kind == 'dense' and (type(qp) is not int or not 0 <= qp <= 63):
        raise RuntimeError('QP must be an integer from 0 to 63')
    output = Path(output)
    if output.exists():
        raise RuntimeError(f'output already exists: {output}')
    statistics = []
    for p, d in zip(predictions, ground_truth, strict=True):
        row = AlignmentSufficientStatistics()
        row.update(load(p), load(d), dmax_m=D_MAX_M)
        statistics.append(row)
    parameters = fit_windowed_parameters(statistics, window_size=window_size)
    affine = encode_parameters(parameters, degrees_of_freedom=2)
    parameters = decode_parameters(affine, degrees_of_freedom=2, parameter_count=len(parameters))
    frames = len(predictions)
    metadata = dict(kind=kind, frames=frames, window_size=window_size, degrees_of_freedom=2)
    parts = dict(alignment=affine)
    if kind == 'sparse':
        atoms = build_dictionary(SHAPE, 'bilinear_lattice', tile=lattice_spacing)
        records = []
        for i, (p, d) in enumerate(zip(predictions, ground_truth, strict=True)):
            gt = load(d)
            base = reconstruct_depth(load(p), parameters[i//window_size])
            valid = np.isfinite(gt) & (gt>0.) & (gt<D_MAX_M)
            proposals = rank_sparse_proposals(gt, base, valid, atoms,
                          weighted_median=syntax.weighted_median, qstep_m=qstep_m)
            selected = select_sparse_correction(gt, base, valid, atoms, k,
                          weighted_median=syntax.weighted_median, qstep_m=qstep_m,
                          coordinate_passes=coordinate_passes, proposals=proposals)
            records.append([(index, index, value) for index, value in selected.records])
        absolute = syntax.encode_split_records(records, 0)
        bitmask = syntax.encode_bitmask_records(records, len(atoms))
        mode, streams = min((('absolute',absolute),('bitmask',bitmask)),
                           key=lambda pair:len(pair[1][0])+len(pair[1][1]))
        parts.update(support=streams[0], coefficients=streams[1])
        metadata.update(dictionary='bilinear_lattice', basis_count=len(atoms), k=k,
                        qstep_m=qstep_m, support_mode=mode, coordinate_passes=coordinate_passes)
        if lattice_spacing != 64:
            metadata['lattice_spacing'] = lattice_spacing
    if kind != 'dense':
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(pack_container(metadata, parts))
        return
    if vvenc is None or not Path(vvenc).is_file():
        raise RuntimeError('a VVenC executable is required')
    output.mkdir(parents=True)
    # Map residuals to samples in float64 with outward-rounded float32 bounds.
    signals = np.lib.format.open_memmap(output/'mapping.npy', mode='w+', dtype=np.float64,
                                      shape=(frames,*SHAPE))
    for i, (p, d) in enumerate(zip(predictions, ground_truth, strict=True)):
        gt = load(d)
        base = reconstruct_depth(load(p), parameters[i//window_size])
        valid = np.isfinite(gt) & (gt>0.) & (gt<D_MAX_M)
        signals[i] = np.where(valid, gt-base, 0.)
    low = np.nextafter(np.float32(np.min(signals)), np.float32(-np.inf))
    high = np.nextafter(np.float32(np.max(signals)), np.float32(np.inf))
    if high <= low:
        high = np.nextafter(low, np.float32(np.inf))
    raw = output/'input.raw'
    with raw.open('wb') as f:
        for signal in signals:
            q = np.clip(np.rint((signal-float(low))/(float(high)-float(low))*1023),0,1023).astype('<u2')
            f.write(q.tobytes())
    del signals
    (output/'side.bin').write_bytes(HEADER.pack(b'RVC1',640,480,frames,window_size,
                                              float(low),float(high),len(affine)//8)+affine)
    cmd = [str(vvenc),'-i',str(raw),'-s','640x480','-c','yuv400_10','--qp',str(qp),
           '--preset','medium','-f',str(frames),'-r','15','--threads','4',
           '-o',str(output/'payload.266')]
    try:
        with (output/'encode.log').open('w') as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'{Path(vvenc).name} failed (exit status {exc.returncode}); '
                           f'see {(output/"encode.log").absolute()}') from exc
    finally:
        raw.unlink()
        (output/'mapping.npy').unlink()


def decode(prior, stream, output, *, vvdec=None):
    """The decoder receives predictions and streams; source depth is absent."""
    predictions = arrays(prior)
    stream, output = Path(stream), Path(output)
    if output.exists():
        raise RuntimeError(f'output already exists: {output}')
    if stream.is_dir():
        if vvdec is None or not Path(vvdec).is_file():
            raise RuntimeError('a VVdeC executable is required')
        side = (stream/'side.bin').read_bytes()
        magic,width,height,frames,window,low,high,count = HEADER.unpack(side[:HEADER.size])
        if (magic,width,height)!=(b'RVC1',640,480) or len(side)!=HEADER.size+count*8:
            raise RuntimeError('invalid dense header')
        affine = side[HEADER.size:]
        if frames != len(predictions) or count != math.ceil(frames/window):
            raise RuntimeError('dense frame/window count differs')
        output.mkdir(parents=True)
        raw = output/'decoded.raw'
        try:
            with (output/'decode.log').open('w') as f:
                subprocess.run([str(vvdec),'-b',str(stream/'payload.266'),'-o',str(raw),'-t','1'],
                               check=True, stdout=f, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'{Path(vvdec).name} failed (exit status {exc.returncode}); '
                               f'see {(output/"decode.log").absolute()}') from exc
        if raw.stat().st_size != frames*480*640*2:
            raise RuntimeError('decoded VVC frame extent differs')
        rec = np.memmap(raw,dtype='<u2',mode='r',shape=(frames,480,640))
        if np.max(rec)>1023:
            raise RuntimeError('decoded VVC samples exceed 10 bits')
        kind = 'dense'
    else:
        metadata,parts = unpack_container(stream.read_bytes())
        kind, frames, window = metadata['kind'],metadata['frames'],metadata['window_size']
        if kind not in ('affine','sparse') or frames != len(predictions):
            raise RuntimeError('stream kind or frame count differs')
        affine = parts['alignment']
        if kind == 'sparse':
            atoms = build_dictionary(SHAPE, metadata['dictionary'], tile=metadata.get('lattice_spacing',64))
            if len(atoms)!=metadata['basis_count']:
                raise RuntimeError('dictionary size differs')
            records = (syntax.decode_split_records(parts['support'],parts['coefficients'])
                       if metadata['support_mode']=='absolute' else
                       syntax.decode_bitmask_records(parts['support'],parts['coefficients'],len(atoms)))
        output.mkdir(parents=True)
    parameters = decode_parameters(affine,degrees_of_freedom=2,parameter_count=math.ceil(frames/window))
    for i,p in enumerate(predictions):
        base = reconstruct_depth(load(p),parameters[i//window])
        if kind == 'dense':
            signal = rec[i].astype(np.float64)/1023*(high-low)+low
            value = base+signal
        elif kind == 'sparse':
            value = reconstruct_from_records(base,atoms,records[i],qstep_m=metadata['qstep_m'])
        else:
            value = base
        np.save(output/f'{i:06d}.npy',value)
    if kind == 'dense':
        del rec
        raw.unlink()
