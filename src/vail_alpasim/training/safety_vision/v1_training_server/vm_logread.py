"""AlpaSim .asl reader (4-byte big-endian size + LogEntry protobuf), mmap based; same as perc/dg6_extract.read_log."""
import mmap, struct


def read_log(path):
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        i, n = 0, len(mm)
        while i + 4 <= n:
            (size,) = struct.unpack(">L", mm[i:i + 4]); i += 4
            if i + size > n:
                break
            yield LogEntry.FromString(mm[i:i + size]); i += size
