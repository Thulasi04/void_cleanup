"""Read only the pinned legacy HQ tensor archive, without importing pickle globals."""

from collections import OrderedDict
import hashlib
import io
import pickle
import numpy as np

DIGEST = "afff989d41205598a79ce24630b9c83af4b0a06f45b137979a25937d94c121a5"


def descriptor(key, offset, shape, strides, *unused):
    return key, offset, shape, strides


class Metadata(pickle.Unpickler):
    def find_class(self, module, name):
        return {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "<f4",
            ("torch", "LongStorage"): "<i8",
            ("torch._utils", "_rebuild_tensor_v2"): descriptor,
        }[(module, name)]

    def persistent_load(self, item):
        tag, dtype, key, _, length, view = item
        if tag != "storage" or view is not None:
            raise ValueError("Unsupported storage")
        self.blocks[key] = (np.dtype(dtype), length)
        return key


def read_weights(path):
    import torch

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("E2FGVI-HQ checksum mismatch")
    stream = io.BytesIO(raw)
    # Legacy archive contains three headers, tensor descriptors and storage order.
    for _ in range(3):
        Metadata(stream).load()
    reader = Metadata(stream)
    reader.blocks = {}
    layout = reader.load()
    order = Metadata(stream).load()
    tensors = {}
    for key in order:
        dtype, count = reader.blocks[key]
        if int.from_bytes(stream.read(8), "little") != count:
            raise ValueError("Unexpected tensor length")
        tensors[key] = torch.from_numpy(
            np.frombuffer(stream.read(count * dtype.itemsize), dtype).copy()
        )
    return {
        name: tensors[key].as_strided(shape, stride, offset)
        for name, (key, offset, shape, stride) in layout.items()
    }
