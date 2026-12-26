"""fcntl stub for Windows: file locking is a no-op."""
LOCK_EX = 2; LOCK_NB = 4; LOCK_UN = 8; LOCK_SH = 1
def flock(*a): pass
