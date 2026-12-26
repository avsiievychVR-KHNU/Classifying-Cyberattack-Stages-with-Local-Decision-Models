"""resource stub for Windows (kev.train reads peak memory at the end)."""
import collections
RLIMIT_CORE = 4; RUSAGE_SELF = 0
def setrlimit(*a): pass
def getrusage(who):
    try:
        import psutil; rss = psutil.Process().memory_info().peak_wset // 1024
    except Exception:
        rss = 0
    return collections.namedtuple("ru", "ru_maxrss")(rss)
