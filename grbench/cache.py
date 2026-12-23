"""Cold start, equal-size immutable user histories, no prefetch or bypass."""
import heapq
from collections import OrderedDict


def lru_hits(trace, capacity):
    cache = OrderedDict()
    hits = 0
    for key in trace:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            cache[key] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits


def belady_hits(trace, capacity):
    """Clairvoyant paging bound. Never use future positions in an online policy."""
    if capacity == 0:
        return 0
    future, next_visit = {}, [len(trace)] * len(trace)
    for i in reversed(range(len(trace))):
        key = trace[i]
        next_visit[i] = future.get(key, len(trace))
        future[key] = i

    resident, heap = {}, []
    hits = 0
    for key, next_i in zip(trace, next_visit):
        if key in resident:
            hits += 1
        elif len(resident) == capacity:
            while heap:
                negative, victim = heapq.heappop(heap)
                if resident.get(victim) == -negative:
                    del resident[victim]
                    break
        resident[key] = next_i
        heapq.heappush(heap, (-next_i, key))
    return hits


def evaluate(trace, capacity):
    if not trace or capacity < 0:
        raise ValueError("Expected a nonempty trace and nonnegative capacity")
    active = len(set(trace))
    hits = lru_hits(trace, capacity)
    optimal = belady_hits(trace, capacity)
    return {
        "requests": len(trace), "active_users": active,
        "first_visit_misses": active, "cold_ceiling": 1 - active / len(trace),
        "lru_hits": hits, "lru_hit_rate": hits / len(trace),
        "lru_revisit_misses": len(trace) - hits - active,
        "belady_hits": optimal, "belady_hit_rate": optimal / len(trace),
    }
