from hashlib import sha256


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()
