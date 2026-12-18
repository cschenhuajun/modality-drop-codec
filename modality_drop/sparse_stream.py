import struct
import zlib
import math
import numpy as np

def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1], side="left")])


def decode_split_records(index_stream, coefficient_stream):
    indices = zlib.decompress(index_stream)
    coefficients = zlib.decompress(coefficient_stream)
    if indices[:2] != b"I2" or coefficients[:2] != b"C2":
        raise RuntimeError("unexpected sparse split-stream header")
    index_frames = struct.unpack_from("<H", indices, 2)[0]
    coefficient_frames = struct.unpack_from("<H", coefficients, 2)[0]
    if index_frames != coefficient_frames:
        raise RuntimeError("sparse split-stream frame counts differ")
    decoded = []
    index_offset = 4
    coefficient_offset = 4
    for _ in range(index_frames):
        index_count = indices[index_offset]
        coefficient_count = coefficients[coefficient_offset]
        index_offset += 1
        coefficient_offset += 1
        if index_count != coefficient_count:
            raise RuntimeError("sparse split-stream record counts differ")
        frame = []
        for _ in range(index_count):
            index = indices[index_offset]
            coefficient = struct.unpack_from("<h", coefficients, coefficient_offset)[0]
            index_offset += 1
            coefficient_offset += 2
            frame.append((index, coefficient))
        decoded.append(frame)
    if index_offset != len(indices) or coefficient_offset != len(coefficients):
        raise RuntimeError("trailing bytes in sparse split stream")
    return decoded


def decode_bitmask_records(bitmask_stream, coefficient_stream, basis_count):
    bitmasks = zlib.decompress(bitmask_stream)
    coefficients = zlib.decompress(coefficient_stream)
    if bitmasks[:2] != b"M2" or coefficients[:2] != b"C2":
        raise RuntimeError("unexpected sparse bitmask-stream header")
    mask_frames = struct.unpack_from("<H", bitmasks, 2)[0]
    coefficient_frames = struct.unpack_from("<H", coefficients, 2)[0]
    if mask_frames != coefficient_frames:
        raise RuntimeError("sparse bitmask/coefficient frame counts differ")
    mask_bytes = (basis_count + 7) // 8
    decoded = []
    mask_offset = 4
    coefficient_offset = 4
    for _ in range(mask_frames):
        mask = int.from_bytes(
            bitmasks[mask_offset : mask_offset + mask_bytes], byteorder="little"
        )
        mask_offset += mask_bytes
        coefficient_count = coefficients[coefficient_offset]
        coefficient_offset += 1
        indices = [index for index in range(basis_count) if mask & (1 << index)]
        if len(indices) != coefficient_count:
            raise RuntimeError("sparse bitmask/coefficient record counts differ")
        frame = []
        for index in indices:
            coefficient = struct.unpack_from("<h", coefficients, coefficient_offset)[0]
            coefficient_offset += 2
            frame.append((index, coefficient))
        decoded.append(frame)
    if mask_offset != len(bitmasks) or coefficient_offset != len(coefficients):
        raise RuntimeError("trailing bytes in sparse bitmask stream")
    return decoded


def encode_split_records(frame_records, position):
    indices = bytearray(b"I2" + struct.pack("<H", len(frame_records)))
    coefficients = bytearray(b"C2" + struct.pack("<H", len(frame_records)))
    expected = []
    for records in frame_records:
        ordered = sorted(records, key=lambda record: (record[position], record[0]))
        indices.extend(struct.pack("<B", len(ordered)))
        coefficients.extend(struct.pack("<B", len(ordered)))
        expected_frame = []
        for record in ordered:
            indices.extend(struct.pack("<B", record[position]))
            coefficients.extend(struct.pack("<h", record[2]))
            expected_frame.append((record[position], record[2]))
        expected.append(expected_frame)
    return (
        zlib.compress(bytes(indices), level=9),
        zlib.compress(bytes(coefficients), level=9),
        expected,
    )


def encode_bitmask_records(frame_records, basis_count):
    bitmasks = bytearray(b"M2" + struct.pack("<H", len(frame_records)))
    coefficients = bytearray(b"C2" + struct.pack("<H", len(frame_records)))
    combinatorial_bits = 0.0
    expected = []
    for records in frame_records:
        ordered = sorted(records, key=lambda record: record[0])
        mask = 0
        for absolute_index, _, _ in ordered:
            mask |= 1 << absolute_index
        bitmasks.extend(mask.to_bytes((basis_count + 7) // 8, byteorder="little"))
        coefficients.extend(struct.pack("<B", len(ordered)))
        expected_frame = []
        for absolute_index, _, coefficient in ordered:
            coefficients.extend(struct.pack("<h", coefficient))
            expected_frame.append((absolute_index, coefficient))
        expected.append(expected_frame)
        count = len(ordered)
        if 0 < count < basis_count:
            combinatorial_bits += math.log2(math.comb(basis_count, count))
    return (
        zlib.compress(bytes(bitmasks), level=9),
        zlib.compress(bytes(coefficients), level=9),
        expected,
        combinatorial_bits,
    )
