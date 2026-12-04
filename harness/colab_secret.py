"""Seal a credential to the ephemeral public key of one Colab worker."""

import os
from pathlib import Path


def generate_key(private_path, public_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    descriptor = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(key.private_bytes(serialization.Encoding.PEM,
                                       serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    Path(public_path).write_bytes(key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ))


def _oaep():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    return padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                        algorithm=hashes.SHA256(), label=None)


def seal(public_path, token):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    public_key = load_pem_public_key(Path(public_path).read_bytes())
    aes_key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    return (public_key.encrypt(aes_key, _oaep()), nonce,
            AESGCM(aes_key).encrypt(nonce, token.encode("ascii"), None))


def unseal(private_path, wrapped, nonce, ciphertext):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    path = Path(private_path)
    key = load_pem_private_key(path.read_bytes(), password=None)
    path.unlink()
    aes_key = key.decrypt(wrapped, _oaep())
    return AESGCM(aes_key).decrypt(nonce, ciphertext, None).decode("ascii")
