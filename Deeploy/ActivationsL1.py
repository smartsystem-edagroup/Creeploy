# Copyright (c) 2026 FondazioneChipsIT
# SPDX-License-Identifier: Apache-2.0
"""Activation cache in L1 (CryptONNX pipeline, ``--activations-l1``)

The cluster L1 is trusted: the intermediate activations of the network never leave it, neither encrypted nor in
plain. The weights live in L2 and go through OpenTitan. The network input and output live in L2:

- the input is read in plain from L2 by the cluster (``deeploy_l1_copy``);
- the output is written to L2 encrypted by OpenTitan (activation key, CTR counter of the output id) and OpenTitan
  decrypts it in place only if the global HMAC of the weights passes (``generateGlobalHmacVerificationCode``).

Deeploy keeps its usual model: the activations are tensors of the default memory level ("L2") packed by MiniMalloc
in ``MEMORYARENA_L2`` according to their lifetimes, and the tiles live in ``MEMORYARENA_L1``. With this option:

- input and output (and their aliases) are left out of ``MEMORYARENA_L2`` and get their own L2 allocation
  (TilerExtension.computeMemoryMap / _convertCtxtToStaticSchedule);
- ``MEMORYARENA_L2`` (the activation cache) is allocated in L1 with ``pi_l1_malloc``, right after the tiling arena;
- the transfers of the intermediate activations between the cache and the tiles are copies inside L1 done by the
  cluster (``deeploy_l1_copy``), not OpenTitan transfers (MchanDma);
- the tiling budget is ``min(--l1, --l1-total - cache)``: if the cache does not fit next to the tiling arena, the
  network is tiled again with a smaller L1 budget (testMVP.py);
- the generation fails if a non-constant buffer other than input and output is placed outside L1 and outside the
  cache.
"""

from typing import Optional

from Deeploy.DeeployTypes import ConstantBuffer, NetworkContext, NodeTemplate, StructBuffer, VariableBuffer

#: Arena of the tiles (Deeploy TilerExtension)
TILING_ARENA = "MEMORYARENA_L1"

#: Arena of the activations, allocated in L1 with this option
CACHE_ARENA = "MEMORYARENA_L2"

#: Allocation of the activation cache in L1
_cacheAllocTemplate = NodeTemplate(
    "${name} = (${type.typeName}) pi_l1_malloc(0, sizeof(${type.referencedType.typeName}) * ${size});\n"
    "if (${name} == NULL) {\n"
    "    printf(\"[DEEPLOY] Activation cache (%d bytes) does not fit in L1\\r\\n\", ${size});\n"
    "    exit(-1);\n"
    "}\n")


#: Allocation of input and output in L2, rounded up to the 16-byte AES block (OpenTitan encrypts the output in place)
_ioAllocTemplate = NodeTemplate(
    "${name} = (${type.typeName}) pi_l2_b3_malloc(((sizeof(${type.referencedType.typeName}) * ${size}) + 15u) & ~15u);\n")


def isNetworkIo(ctxt: NetworkContext, name: str) -> bool:
    """True if the buffer is the network input or output, or an alias (Reshape / Flatten) of one of them"""
    _buffer = ctxt.lookup(name)
    root = ctxt.lookup(ctxt.dealiasBuffer(name))
    if root.is_input or root.is_output:
        return True
    if _buffer.is_input or _buffer.is_output:
        raise NotImplementedError(f"Activations in L1: the network IO {name} is an alias of the activation "
                                  f"{root.name}: IO in L2 cannot share the storage of an activation in L1")
    return False


def isNetworkInput(ctxt: NetworkContext, _buffer: VariableBuffer) -> bool:
    """True if the (tile reference) buffer belongs to the network input"""
    root = ctxt.lookup(ctxt.dealiasBuffer(ctxt.unravelReference(_buffer).name))
    return bool(root.is_input)


def isNetworkOutput(ctxt: NetworkContext, _buffer: VariableBuffer) -> bool:
    """True if the (tile reference) buffer belongs to the network output"""
    root = ctxt.lookup(ctxt.dealiasBuffer(ctxt.unravelReference(_buffer).name))
    return bool(root.is_output)


def arenaBytes(ctxt: NetworkContext, arena: str) -> int:
    """Size in bytes of an arena of the static memory allocation (0 if the arena does not exist)"""
    if not ctxt.is_global(arena):
        return 0
    return int(ctxt.lookup(arena).shape[0])


def relocateActivationCache(ctxt: NetworkContext) -> None:
    """Allocate the activation arena in L1 instead of L2"""
    if not ctxt.is_global(CACHE_ARENA):
        return
    cache = ctxt.lookup(CACHE_ARENA)
    cache.allocTemplate = _cacheAllocTemplate
    cache._memoryLevel = "L1"
    for name, _buffer in ctxt.globalObjects.items():
        if isinstance(_buffer, VariableBuffer) and (_buffer.is_input or _buffer.is_output) and \
                ctxt.dealiasBuffer(name) == name:
            _buffer.allocTemplate = _ioAllocTemplate


def _inArena(_buffer: VariableBuffer, arena: str) -> bool:
    template = getattr(getattr(_buffer, "allocTemplate", None), "template", None)
    return arena in (getattr(template, "_source", None) or "")


def checkActivationsInL1(ctxt: NetworkContext) -> None:
    """Raise if a buffer that is not a constant (weights, tiling tables, keys) can end up outside L1

    Allowed: buffers of the L1 level (tiles, transient buffers), buffers placed in the activation cache, the network
    input and output (L2), and aliases (Reshape / Flatten) of one of them.
    """
    offenders = []
    for name, _buffer in {**ctxt.globalObjects, **ctxt.localObjects}.items():
        if not isinstance(_buffer, VariableBuffer) or isinstance(_buffer, (ConstantBuffer, StructBuffer)):
            continue
        if name in (TILING_ARENA, CACHE_ARENA):
            continue
        # Tiling bookkeeping (tile index pointers): locals of RunNetwork on the cluster stack, not activations
        if name.startswith("TILING_CODEGEN_"):
            continue
        level = getattr(_buffer, "_memoryLevel", None)
        if level == "L1":
            continue
        root: Optional[VariableBuffer] = _buffer
        rootName = ctxt.dealiasBuffer(name)
        if rootName != name:
            root = ctxt.lookup(rootName)
            if getattr(root, "_memoryLevel", None) == "L1":
                continue
        if root is not None and (_inArena(root, CACHE_ARENA) or root.is_input or root.is_output):
            continue
        offenders.append(f"{name} (level {level})")

    if offenders:
        raise RuntimeError("Activations in L1: these buffers would be placed outside L1: " + ", ".join(offenders))


def checkBudget(ctxt: NetworkContext, l1Total: int) -> None:
    """Raise if tiling arena + activation cache exceed the L1 bytes available to the network"""
    tiling, cache = arenaBytes(ctxt, TILING_ARENA), arenaBytes(ctxt, CACHE_ARENA)
    if tiling + cache > l1Total:
        raise RuntimeError(f"Activations in L1: tiling arena {tiling} B + activation cache {cache} B = "
                           f"{tiling + cache} B exceed the L1 budget of {l1Total} B (--l1-total)")


#: Copy of an activation block inside L1 (cache <-> tile), done by the cluster core that runs the network.
#: Rows of `len` bytes, `reps` rows, independent strides. Word copies when everything is 4-byte aligned.
#: Loop distribution is disabled so that GCC does not turn the loops into a memcpy call (no memcpy on the cluster).
L1_COPY_HELPER = r"""
static void __attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
deeploy_l1_copy(void *dst, const void *src, uint32_t len, uint32_t reps, uint32_t dst_stride, uint32_t src_stride) {
  uint8_t *d = (uint8_t *) dst;
  const uint8_t *s = (const uint8_t *) src;
  if ((((uintptr_t) d | (uintptr_t) s | len | dst_stride | src_stride) & 3u) == 0u) {
    for (uint32_t r = 0; r < reps; r++, d += dst_stride, s += src_stride)
      for (uint32_t i = 0; i < len; i += 4)
        *(uint32_t *) (d + i) = *(const uint32_t *) (s + i);
  } else {
    for (uint32_t r = 0; r < reps; r++, d += dst_stride, s += src_stride)
      for (uint32_t i = 0; i < len; i++)
        d[i] = s[i];
  }
}
"""
