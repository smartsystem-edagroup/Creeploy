# Copyright (c) 2026 FondazioneChipsIT
# SPDX-License-Identifier: Apache-2.0
"""Front-end of the CryptONNX pipeline (Creeploy): keys, choice of the tensors to encrypt, graph encryption.

The graph is encrypted after lowering, as in Creeploy: every selected constant is replaced by its AES-CTR
ciphertext (random 16-byte IV per tensor) and its node gets the attributes ``hmac``, ``<tensor>_hmac``
(HMAC-SHA256 over IV || ciphertext, as uint32 words) and ``<tensor>_iv`` (the IV, as 4 little-endian uint32
words, so that OpenTitan can read it word by word). The parser
and the type checker in DeeployTypes turn these attributes into ConstantBuffers.

Unlike Creeploy, the tensors are chosen by their role in the node (``ENCRYPTION_ROLES``), not by their name.
"""

import re
from typing import Dict, Tuple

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


def selectByRole(node: gs.Node, index: int, tensor: gs.Constant):
    """Selector for ONNXEncryptor.process_graph: the role of a constant input from ``ENCRYPTION_ROLES``
    ('weight', 'bias'), or None to leave it in clear"""
    roles = ENCRYPTION_ROLES.get(node.op)
    if roles is None:
        return None
    if index not in roles:
        raise ValueError(f"{node.op} {node.name}: constant input {index} ({tensor.name}) has no encryption role; "
                         "add it to ENCRYPTION_ROLES")
    return roles[index]


def encryptGraph(graph: gs.Graph, encryptor, rsaKeys: bool = False) -> gs.Graph:
    """Encrypt the constants of a lowered graph chosen by ``ENCRYPTION_ROLES`` with CryptONNX ``process_graph``,
    which attaches their HMAC and IV to the nodes.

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
    # TODO: plaintext keys until the OT firmware decrypts them (RSA-OAEP)
    graph = encryptor.process_graph(graph,
                                    selector = selectByRole,
                                    plaintext_keys = not rsaKeys,
                                    iv_words = True,
                                    verbose = False)

    encrypted = set()
    for node in graph.nodes:
        if node.attrs.get('hmac', False):
            encrypted.update(t.name for t in node.inputs if f"{t.name}_hmac" in node.attrs)
    log.info(f"CryptONNX: encrypted {len(encrypted)} constant tensors")

    for node in graph.nodes:
        if node.op in ENCRYPTION_ROLES or node.op in PARAMETER_OPS:
            continue
        for idx, tensor in enumerate(node.inputs):
            if isinstance(tensor, gs.Constant):
                log.warning(f"CryptONNX: constant left in clear: {tensor.name} ({node.op} {node.name}, input {idx})")

    return graph
