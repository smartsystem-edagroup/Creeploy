# Copyright (c) 2026 FondazioneChipsIT
# SPDX-License-Identifier: Apache-2.0
"""Global HMAC of the CryptONNX pipeline: one HMAC over everything OpenTitan moves for the network.

OpenTitan keeps one HMAC session open for the whole network and feeds it with the stream

    S = IV_1 || ... || IV_n || C_1 || ... || C_m

- ``IV_i``: the 16-byte IV of each encrypted constant, in id order (the order of the IV messages in InitNetwork);
- ``C_k``: the bytes (ciphertext, real size) of every L2 -> L1 transfer of an encrypted constant, in execution
  order: node by node, tile by tile, and in each tile the tensors in the order of the tiling code generation.
  A block loaded by several tiles is in the stream once per load.

At the end of RunNetwork OpenTitan closes the session and compares its digest with ``HMAC-SHA256(hmac_key, S)``,
computed here at compile time from the tiling schedules recorded during code generation.

Scope: networks whose encrypted constants are in L2 (no L3 tiling).
"""

import hmac
import os
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

#: Name of the expected digest in Network.c (without the DeeployNetwork_ prefix)
GLOBAL_HMAC_NAME = "global_hmac"


class StreamChunk(NamedTuple):
    """One piece of the stream: an IV, or the bytes of one transfer"""
    kind: str  # 'iv' or 'transfer'
    tensor: str  # Name of the encrypted constant
    tensorId: int  # Id of the constant (transfer_id of the OT messages)
    node: str  # Node that loads it ('' for an IV)
    tile: int  # Tile index in the node (-1 for an IV)
    offset: Tuple[int, ...]  # Offset of the loaded block, in elements of the transferred shape
    dims: Tuple[int, ...]  # Dimensions of the loaded block, in elements
    data: bytes


class _NodeTransfers(NamedTuple):
    node: str
    # One list per tile, in tile order; per tile the (constant, transferred shape, rectangle) in transfer order
    tiles: List[List[Tuple[str, Tuple[int, ...], object]]]


class GlobalHmacRecorder():
    """Records, during code generation, the L2 -> L1 transfers of the encrypted constants (CryptONNX pipeline).

    It lives on the NetworkContext (``ctxt.globalHmac``) and is shared by its copies.
    """

    def __init__(self):
        self.nodes: List[_NodeTransfers] = []

    # The code generation passes return copies of the context: all of them must record in the same place
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def recordTilingSchedules(self, ctxt, operatorRepresentation: Dict, nodeMemoryConstraint, tilingSchedules: List,
                              externalMemory: str, localMemory: str) -> None:
        """Records the encrypted constants loaded by a tiled node.

        Called by TilingCodeGeneration.generateTilingLoop, once per node and memory level, only for the strategy
        (single or double buffering) that generates the node.
        """
        from Deeploy.DeeployTypes import ConstantBuffer
        from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import dictOfArrays

        inputLoadSchedules = [schedule.inputLoadSchedule for schedule in tilingSchedules]
        flatInputLoadSchedule = [tile for schedule in inputLoadSchedules for tile in schedule]

        tensors = []  # (constant, transferred shape, rectangles per tile), in the order of the code generation
        for tensorName, rectangles in dictOfArrays(flatInputLoadSchedule).items():
            localBuffer = ctxt.lookup(operatorRepresentation[tensorName])
            externalBuffer = ctxt.lookup(localBuffer._referenceName)
            root = ctxt.lookup(ctxt.dealiasBuffer(ctxt.unravelReference(externalBuffer).name))
            if not isinstance(root, ConstantBuffer):
                continue

            if not ctxt.is_global(f"{root.name}_iv"):
                raise ValueError(f"Constant {root.name} is transferred by {operatorRepresentation['nodeName']} "
                                 "but it is not encrypted (no IV): every constant must be encrypted")
            if externalMemory != "L2" or localMemory != "L1" or len(tilingSchedules) != 1:
                raise NotImplementedError(
                    f"Global HMAC: {root.name} is tiled {externalMemory} -> {localMemory} "
                    f"in {len(tilingSchedules)} schedules; only L2 -> L1 with one schedule is supported")

            constraint = nodeMemoryConstraint.inputTensorMemoryConstraints[externalBuffer.name]
            shape = tuple(constraint.memoryConstraints[externalMemory].shape)
            tensors.append((root.name, shape, rectangles))

        if len(tensors) == 0:
            return

        numTiles = len(flatInputLoadSchedule)
        tiles = [[(name, shape, rectangles[tile]) for name, shape, rectangles in tensors] for tile in range(numTiles)]
        self.nodes.append(_NodeTransfers(operatorRepresentation['nodeName'], tiles))


def _memoryBytes(buffer, values: np.ndarray) -> np.ndarray:
    """The values of a buffer as they are in memory: its C type, little endian"""
    referencedType = buffer._type.referencedType
    assert "float" not in referencedType.typeName, f"{buffer.name}: an encrypted constant cannot be {referencedType}"
    width = referencedType.typeWidth // 8
    dtype = np.dtype(f"<i{width}" if referencedType.typeMin < 0 else f"<u{width}")
    cast = np.asarray(values).astype(dtype)
    assert np.array_equal(cast, values), f"{buffer.name}: values do not fit in {referencedType.typeName}"
    return cast


def encryptedConstants(ctxt) -> List[str]:
    """Encrypted constants (the ConstantBuffers with an ``<name>_iv``), in id order: the order of the IV messages"""
    from Deeploy.DeeployTypes import ConstantBuffer

    names = [
        name for name, buffer in ctxt.globalObjects.items()
        if isinstance(buffer, ConstantBuffer) and ctxt.is_global(f"{name}_iv") and not name.endswith("_iv")
    ]
    return sorted(names, key = lambda name: ctxt.lookup(name).id)


def buildStream(ctxt) -> List[StreamChunk]:
    """The chunks of the stream, in the order OpenTitan receives them"""
    recorder: GlobalHmacRecorder = ctxt.globalHmac
    encrypted = encryptedConstants(ctxt)

    chunks = []
    for name in encrypted:
        iv = ctxt.lookup(f"{name}_iv")
        data = _memoryBytes(iv, iv.values).tobytes()
        assert len(data) == 16, f"{iv.name}: expected a 16-byte IV, got {len(data)} bytes"
        chunks.append(StreamChunk('iv', name, ctxt.lookup(name).id, '', -1, (), (), data))

    transferred = set()
    for record in recorder.nodes:
        for tile, transfers in enumerate(record.tiles):
            for name, shape, rect in transfers:
                buffer = ctxt.lookup(name)
                values = _memoryBytes(buffer, buffer.values)
                assert values.size == int(np.prod(shape)), \
                    f"{name}: {values.size} values, transferred as {shape}"
                block = values.reshape(shape)[tuple(slice(o, o + d) for o, d in zip(rect.offset, rect.dims))]
                chunks.append(
                    StreamChunk('transfer', name, buffer.id, record.node, tile, tuple(rect.offset), tuple(rect.dims),
                                np.ascontiguousarray(block).tobytes()))
                transferred.add(name)

    missing = [name for name in encrypted if name not in transferred]
    if missing:
        raise ValueError(f"Global HMAC: encrypted constants never transferred L2 -> L1: {missing}. "
                         "OpenTitan would not see them")
    return chunks


def computeDigest(chunks: List[StreamChunk], hmacKey: bytes) -> Tuple[np.ndarray, int]:
    """HMAC-SHA256 of the stream, as 8 uint32 words (little endian), and the length of the stream in bytes"""
    mac = hmac.new(hmacKey, digestmod = "sha256")
    for chunk in chunks:
        mac.update(chunk.data)
    return np.frombuffer(mac.digest(), dtype = "<u4").copy(), sum(len(chunk.data) for chunk in chunks)


def globalHmac(ctxt, hmacKey: bytes) -> Tuple[List[StreamChunk], np.ndarray, int]:
    """Stream, digest and length, computed once after code generation and kept on the recorder"""
    recorder: GlobalHmacRecorder = ctxt.globalHmac
    if getattr(recorder, "_result", None) is None:
        chunks = buildStream(ctxt)
        digest, length = computeDigest(chunks, hmacKey)
        recorder._result = (chunks, digest, length)
    return recorder._result


def writeManifest(path: str, chunks: List[StreamChunk], digest: np.ndarray, length: int) -> None:
    """Writes the stream, one chunk per line, for comparison with what OpenTitan receives (OT_DEBUG)"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok = True)
    with open(path, "w") as f:
        f.write(f"# Global HMAC stream: {len(chunks)} chunks, {length} bytes\n")
        f.write("# digest " + " ".join(f"0x{word:08x}" for word in digest) + "\n")
        f.write("# index kind id tensor node tile offset dims bytes cumulative\n")
        cumulative = 0
        for index, chunk in enumerate(chunks):
            cumulative += len(chunk.data)
            f.write(f"{index} {chunk.kind} {chunk.tensorId} {chunk.tensor} {chunk.node or '-'} {chunk.tile} "
                    f"{list(chunk.offset)} {list(chunk.dims)} {len(chunk.data)} {cumulative}\n")
