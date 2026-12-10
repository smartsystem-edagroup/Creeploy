# Copyright (c) 2026 FondazioneChipsIT
# SPDX-License-Identifier: Apache-2.0
"""Gate G1 of the CryptONNX pipeline: checks the constants of an encrypted network against a plain one.

Both networks are read from the generated Network.c. For every encrypted constant (an array with its
``_iv`` and ``_hmac`` arrays) the test decrypts the array with AES-CTR and compares it with the same array of
the plain network, and recomputes the HMAC-SHA256 over IV || ciphertext. The other constants must be equal
in the two networks, and the keys in Network.c must be the ones of the key file. With the deeployState (post parsing) of the
encrypted network the test also checks the HmacAssociations of the NetworkContext.

Usage: python testCryptONNX.py --plain <gen dir without -e> --enc <gen dir with -e> --keys <key file>
"""

import argparse
import hashlib
import hmac
import os
import re
import sys

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from Deeploy.CryptONNXPipeline import loadKeyFile

_ARRAY = re.compile(r'static\s+(?:PI_\w+\s+)?(\w+)\s+DeeployNetwork_(\w+)\[(\d+)\]\s*=\s*\{([^}]*)\};')
_DTYPES = {
    'int8_t': np.int8,
    'uint8_t': np.uint8,
    'int16_t': np.int16,
    'uint16_t': np.uint16,
    'int32_t': np.int32,
    'uint32_t': np.uint32,
    'float32_t': np.float32,
}
_KEYS = ('aes_key', 'hmac_key')


def readArrays(networkC: str):
    """Constant arrays of a generated Network.c: name -> numpy array of the declared type"""
    with open(networkC) as f:
        source = f.read()

    arrays = {}
    for typeName, name, size, body in _ARRAY.findall(source):
        if typeName not in _DTYPES:
            raise ValueError(f"{networkC}: unsupported type {typeName} of {name}")
        values = [v.strip().rstrip('f') for v in body.split(',') if v.strip() != '']
        dtype = _DTYPES[typeName]
        if np.issubdtype(dtype, np.integer):
            # The plain network prints integer constants held as floats too (e.g. "1182.0")
            numbers = [float(v) if ('.' in v or 'e' in v.lower()) else int(v) for v in values]
            if any(isinstance(n, float) and not n.is_integer() for n in numbers):
                raise ValueError(f"{networkC}: {name} is {typeName} but holds non-integer values")
            array = np.array([int(n) for n in numbers], dtype = np.int64).astype(dtype)
        else:
            array = np.array([float(v) for v in values], dtype = dtype)
        if array.size != int(size):
            raise ValueError(f"{networkC}: {name} declares {size} elements, found {array.size}")
        arrays[name] = array
    return arrays


def aesCtr(key: bytes, iv: bytes, data: bytes) -> bytes:
    encryptor = Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor()
    return encryptor.update(data) + encryptor.finalize()


def checkAssociations(encDir: str, encrypted, encArrays, errors):
    """The HmacAssociations of the context must match the encrypted arrays of Network.c"""
    from Deeploy.DeeployTypes import NetworkContext

    stateDir = os.path.join(encDir, 'deeployStates')
    ctxt = NetworkContext.importNetworkContext(stateDir, 'backend_post_parsing')
    associations = {a.buffer: a for a in ctxt.hmacAssociations}

    if len(associations) != len(ctxt.hmacAssociations):
        errors.append("duplicate HmacAssociations in the context")
    if set(associations) != set(encrypted):
        errors.append(f"HmacAssociations {sorted(associations)} do not match the encrypted arrays {sorted(encrypted)}")
    for name, association in associations.items():
        if name not in encArrays:
            continue
        if association.hmac != f"{name}_hmac" or association.iv != f"{name}_iv":
            errors.append(f"{name}: HmacAssociation points to {association.hmac} / {association.iv}")
        if association.size != encArrays[name].nbytes:
            errors.append(f"{name}: HmacAssociation size {association.size}, array size {encArrays[name].nbytes} bytes")
    return len(associations)


def main(argv = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument('--plain', required = True, help = 'Generation directory of the plain network')
    parser.add_argument('--enc', required = True, help = 'Generation directory of the encrypted network (-e)')
    parser.add_argument('--keys', required = True, help = 'Key file used with -e')
    args = parser.parse_args(argv)

    aesKey, hmacKey = (bytes.fromhex(k) for k in loadKeyFile(args.keys))
    plain = readArrays(os.path.join(args.plain, 'Network.c'))
    enc = readArrays(os.path.join(args.enc, 'Network.c'))
    errors = []

    # Keys
    for keyName, key in zip(_KEYS, (aesKey, hmacKey)):
        if keyName not in enc:
            errors.append(f"{keyName} missing in the encrypted Network.c")
        elif enc[keyName].tobytes() != key:
            errors.append(f"{keyName} in Network.c differs from the key file")

    # Encrypted constants
    encrypted = sorted(name for name in enc if f"{name}_iv" in enc and f"{name}_hmac" in enc)
    for name in encrypted:
        cipher, iv, mac = enc[name], enc[f"{name}_iv"].tobytes(), enc[f"{name}_hmac"].tobytes()
        ivArray = enc[f"{name}_iv"]
        if ivArray.dtype != np.uint32 or ivArray.size != 4:
            # OpenTitan reads the IV as 4 words: it must be a 4-byte aligned uint32_t[4]
            errors.append(f"{name}_iv: {ivArray.dtype}[{ivArray.size}], expected uint32[4]")
        if name not in plain:
            errors.append(f"{name}: encrypted, but missing in the plain Network.c")
            continue
        if cipher.dtype != plain[name].dtype or cipher.size != plain[name].size:
            errors.append(f"{name}: {cipher.dtype}[{cipher.size}] encrypted, {plain[name].dtype}[{plain[name].size}] plain")
            continue
        if cipher.tobytes() == plain[name].tobytes():
            errors.append(f"{name}: the encrypted array equals the plain one")
        decrypted = np.frombuffer(aesCtr(aesKey, iv, cipher.tobytes()), dtype = cipher.dtype)
        if not np.array_equal(decrypted, plain[name]):
            errors.append(f"{name}: the decrypted values differ from the plain network")
        if not hmac.compare_digest(hmac.new(hmacKey, iv + cipher.tobytes(), hashlib.sha256).digest(), mac):
            errors.append(f"{name}: HMAC does not verify")

    # Constants in clear
    added = set(_KEYS) | {f"{n}_iv" for n in encrypted} | {f"{n}_hmac" for n in encrypted}
    inClear = sorted(name for name in enc if name not in added and name not in encrypted)
    for name in inClear:
        if name not in plain or not np.array_equal(enc[name], plain[name]):
            errors.append(f"{name}: constant in clear differs from the plain network")
    for name in sorted(set(plain) - set(enc)):
        errors.append(f"{name}: missing in the encrypted Network.c")

    nAssociations = checkAssociations(args.enc, encrypted, enc, errors)

    print(f"Encrypted constants: {len(encrypted)}, HmacAssociations: {nAssociations}, constants in clear: {len(inClear)}")
    for name in inClear:
        print(f"  in clear: {name}")
    for error in errors:
        print(f"ERROR: {error}")
    print("G1 PASSED" if not errors else f"G1 FAILED ({len(errors)} errors)")
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())
