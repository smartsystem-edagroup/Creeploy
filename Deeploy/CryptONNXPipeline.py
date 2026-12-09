# Copyright (c) 2026 FondazioneChipsIT
# SPDX-License-Identifier: Apache-2.0
"""Front-end of the CryptONNX pipeline (Creeploy): keys, choice of the tensors to encrypt, graph encryption.

The graph is encrypted after lowering, as in Creeploy: every selected constant is replaced by its AES-CTR
ciphertext (random 16-byte IV per tensor) and its node gets the attributes ``hmac``, ``<tensor>_hmac``
(HMAC-SHA256 over IV || ciphertext, as uint32 words) and ``<tensor>_iv`` (the IV, as uint8). The parser
and the type checker in DeeployTypes turn these attributes into ConstantBuffers.

Unlike Creeploy, the tensors are chosen by their role in the node (``ENCRYPTION_ROLES``), not by their name.
"""

import re
import secrets
from typing import Dict, Tuple

import numpy as np
import onnx_graphsurgeon as gs

from Deeploy.Logging import DEFAULT_LOGGER as log

#: Constant inputs to encrypt, per op type of the lowered graph: input index -> role.
#: The input order is the one of the parsers (e.g. ['data_in', 'weight', 'mul', 'add'] for RequantizedConv,
#: ['A', 'B', 'add', 'mul'] for RequantizedGemm). Every constant input of these nodes must have a role.
ENCRYPTION_ROLES: Dict[str, Dict[int, str]] = {
    'RequantizedConv': {
        1: 'weight',
        2: 'bias',
        3: 'bias'
    },
    'RequantizedGemm': {
        1: 'weight',
        2: 'bias',
        3: 'bias'
    },
    'MatMul': {
        1: 'weight'
    },
    'RequantShift': {
        1: 'bias',
        2: 'bias'
    },
}

#: Type of the ciphertext per role, as in Creeploy: int8 for weights, int32 for biases and requantization constants
ROLE_DTYPES = {'weight': np.int8, 'bias': np.int32}

#: Ops whose constant inputs are parameters (shapes, indices, pads): left in clear without a warning
PARAMETER_OPS = {'Reshape', 'Flatten', 'Squeeze', 'Unsqueeze', 'Transpose', 'Pad', 'Slice', 'Gather', 'Concat'}

_KEY_NAMES = ('aes_key', 'hmac_key')
_KEY_LINE = re.compile(r'^\s*(\w+)\s*=\s*([0-9a-fA-F]+)\s*$')


def loadKeyFile(path: str) -> Tuple[str, str]:
    """Read the AES-256 and HMAC-SHA256 keys from a text file with the two lines
    ``aes_key = <64 hex digits>`` and ``hmac_key = <64 hex digits>``. Blank lines and ``#`` comments are ignored.

    Returns
    -------
    Tuple[str, str]
        (aes_key, hmac_key) as hex strings
    """
    keys = {}
    with open(path, 'r') as f:
        for lineNumber, line in enumerate(f, 1):
            line = line.split('#', 1)[0].strip()
            if line == '':
                continue
            match = _KEY_LINE.match(line)
            if match is None or match.group(1) not in _KEY_NAMES:
                raise ValueError(f"{path}:{lineNumber}: expected 'aes_key = <hex>' or 'hmac_key = <hex>'")
            name, value = match.groups()
            if name in keys:
                raise ValueError(f"{path}:{lineNumber}: {name} is defined twice")
            if len(value) != 64:
                raise ValueError(f"{path}:{lineNumber}: {name} must be 64 hex digits (32 bytes), got {len(value)}")
            keys[name] = value

    missing = [name for name in _KEY_NAMES if name not in keys]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")

    return keys['aes_key'], keys['hmac_key']


def createEncryptor(keyFile: str):
    """Create the only ONNXEncryptor of a generation, from the keys in ``keyFile``"""
    from Deeploy.CryptONNX import ONNXEncryptor

    aesKey, hmacKey = loadKeyFile(keyFile)
    return ONNXEncryptor(aesKey, hmacKey)


class EncryptorHandle():
    """Gives the parser access to the encryptor through the NetworkContext, without copying it or its keys:
    shallow and deep copies of the context share the encryptor, pickled contexts (deeployStates) drop it."""

    def __init__(self, encryptor = None):
        self.encryptor = encryptor

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (EncryptorHandle, ())


def _toCiphertextDtype(tensor: gs.Constant, dtype) -> np.ndarray:
    values = np.asarray(tensor.values)
    cast = values.astype(dtype)
    if not np.array_equal(cast, values):
        raise ValueError(f"Constant {tensor.name} does not fit in {np.dtype(dtype).name} without loss: "
                         "it cannot be encrypted with this role")
    return cast


def encryptGraph(graph: gs.Graph, encryptor, rsaKeys: bool = False) -> gs.Graph:
    """Encrypt the constants of a lowered graph chosen by ``ENCRYPTION_ROLES`` and attach their HMAC and IV
    to the nodes, as CryptONNX ``process_graph`` does.

    Parameters
    ----------
    graph : gs.Graph
        Lowered graph
    encryptor : ONNXEncryptor
        Encryptor holding the session keys
    rsaKeys : bool
        Attach the RSA-OAEP encrypted keys to the graph instead of the plaintext ones

    Returns
    -------
    gs.Graph
        The encrypted graph, with the keys in ``graph.aes_key`` and ``graph.hmac_key`` (hex strings)
    """
    if rsaKeys:
        graph.aes_key = encryptor.enc_aes_key.hex()
        graph.hmac_key = encryptor.enc_hmac_key.hex()
    else:
        # TODO: plaintext keys until the OT firmware decrypts them (RSA-OAEP)
        graph.aes_key = encryptor.key_hex
        graph.hmac_key = encryptor.hmac_key_hex

    encrypted: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # tensor name -> (HMAC words, IV bytes)
    inClear = []

    for node in graph.nodes:
        roles = ENCRYPTION_ROLES.get(node.op)
        constants = [(idx, tensor) for idx, tensor in enumerate(node.inputs) if isinstance(tensor, gs.Constant)]

        if roles is None:
            if node.op not in PARAMETER_OPS:
                inClear += [f"{tensor.name} ({node.op} {node.name}, input {idx})" for idx, tensor in constants]
            continue

        for idx, tensor in constants:
            if idx not in roles:
                raise ValueError(f"{node.op} {node.name}: constant input {idx} ({tensor.name}) has no encryption "
                                 "role; add it to ENCRYPTION_ROLES")

            if tensor.name not in encrypted:
                plain = _toCiphertextDtype(tensor, ROLE_DTYPES[roles[idx]])
                iv = secrets.token_bytes(16)
                cipher = np.frombuffer(encryptor._ctr_bytes(plain.tobytes(), iv), dtype = plain.dtype)
                tensor.values = cipher.reshape(plain.shape).copy()
                # Export the ciphertext with its own type: an export_dtype left from the plain constant (e.g. float32)
                # would make the deeployState export cast it in place and lose precision
                tensor.export_dtype = tensor.values.dtype
                digest = encryptor._compute_hmac(iv, tensor.values)
                encrypted[tensor.name] = (np.frombuffer(digest, dtype = np.uint32).copy(),
                                          np.frombuffer(iv, dtype = np.uint8).copy())

            hmacWords, ivBytes = encrypted[tensor.name]
            node.attrs['hmac'] = True
            node.attrs[f"{tensor.name}_hmac"] = gs.Constant(name = f"{tensor.name}_hmac", values = hmacWords)
            node.attrs[f"{tensor.name}_iv"] = gs.Constant(name = f"{tensor.name}_iv", values = ivBytes)

    log.info(f"CryptONNX: encrypted {len(encrypted)} constant tensors")
    for description in inClear:
        log.warning(f"CryptONNX: constant left in clear: {description}")

    return graph.cleanup().toposort()
