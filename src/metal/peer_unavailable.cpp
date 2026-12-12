#include "memory/peer_cache.h"

namespace nt {
PeerCache::~PeerCache() = default;
bool PeerCache::init(int, int, size_t, size_t) { return false; }
int PeerCache::allocate(int) { return 0; }
bool PeerCache::upload(int, size_t, const void*, size_t) { return false; }
bool PeerCache::copy_to_compute(int, void*, size_t, void*) { return false; }
void PeerCache::shutdown() {}
}
