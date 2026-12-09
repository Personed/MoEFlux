#!/usr/bin/env python3
# Evict specific files from the OS page cache without root, using posix_fadvise(DONTNEED).
# This is the sudo-free cold-cache mechanism for qualifying runs: clean file pages are
# dropped exactly as with echo 3 > drop_caches, but scoped to the listed files only.
# Linux-specific; on other platforms this is a no-op with a warning.
import ctypes, os, sys

def main():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        print("warn: no libc; cold-cache eviction unavailable", file=sys.stderr)
        return 0
    POSIX_FADV_DONTNEED = 4
    rc = 0
    for path in sys.argv[1:]:
        fd = os.open(path, os.O_RDONLY)
        size = os.fstat(fd).st_size
        r = libc.posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED)
        os.close(fd)
        status = "ok" if r == 0 else f"errno {r}"
        print(f"{path}: fadvise DONTNEED {status}")
        if r != 0:
            rc = 1
    return rc

if __name__ == "__main__":
    sys.exit(main())
