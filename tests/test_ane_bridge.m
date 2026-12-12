// Exercise actual bridge I/O with real IOSurfaces and deterministic failures.
// Include an isolated bridge copy so production has no fault-injection API.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <string.h>

static bool fail_lock, fail_unlock, missing_base;
static int locks, unlocks, accesses;
static IOSurfaceLockOptions lock_options, unlock_options;
static kern_return_t test_lock(IOSurfaceRef surface, IOSurfaceLockOptions options, uint32_t *seed) {
    ++locks;
    lock_options = options;
    return fail_lock ? KERN_FAILURE : IOSurfaceLock(surface, options, seed);
}
static kern_return_t test_unlock(IOSurfaceRef surface, IOSurfaceLockOptions options, uint32_t *seed) {
    ++unlocks;
    unlock_options = options;
    kern_return_t result = IOSurfaceUnlock(surface, options, seed);
    return fail_unlock ? KERN_FAILURE : result;
}
static void *test_base(IOSurfaceRef surface) {
    ++accesses;
    return missing_base ? NULL : IOSurfaceGetBaseAddress(surface);
}
#define IOSurfaceLock test_lock
#define IOSurfaceUnlock test_unlock
#define IOSurfaceGetBaseAddress test_base
#include "../src/ane/vendor/ane_bridge.m"
#undef IOSurfaceLock
#undef IOSurfaceUnlock
#undef IOSurfaceGetBaseAddress

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

static bool transfer(ANEKernelHandle *kernel, bool read, int index, void *data, size_t bytes) {
    return read ? ane_bridge_read_output(kernel, index, data, bytes)
                : ane_bridge_write_input(kernel, index, data, bytes);
}

int main(void) {
    @autoreleasepool {
        size_t size = 16;
        IOSurfaceRef surface = create_surface(size);
        CHECK(surface);
        ANEKernelHandle kernel = {0};
        kernel.nInputs = kernel.nOutputs = 1;
        kernel.inputBytes = kernel.outputBytes = &size;
        kernel.ioInputs = kernel.ioOutputs = &surface;
        uint8_t data[16], expected[16];
        memset(expected, 0x53, sizeof(expected));

        for (int direction = 0; direction < 2; ++direction) {
            bool read = direction != 0;
            IOSurfaceLockOptions options = read ? kIOSurfaceLockReadOnly : 0;
            for (int failure = 0; failure < 4; ++failure) {
                CHECK(IOSurfaceLock(surface, 0, NULL) == kIOSurfaceSuccess);
                memset(IOSurfaceGetBaseAddress(surface), 0x53, sizeof(data));
                CHECK(IOSurfaceUnlock(surface, 0, NULL) == kIOSurfaceSuccess);
                memset(data, 0x28, sizeof(data));
                locks = unlocks = accesses = 0;
                fail_lock = failure == 1;
                missing_base = failure == 2;
                fail_unlock = failure == 3;
                CHECK(transfer(&kernel, read, 0, data, sizeof(data)) == (failure == 0));
                CHECK(locks == 1 && lock_options == options);
                CHECK(unlocks == (fail_lock ? 0 : 1));
                CHECK(accesses == (fail_lock ? 0 : 1));
                if (!fail_lock) CHECK(unlock_options == options);
                // Failed lock/base lookup must not touch either side of the copy.
                // Unlock failure is reported even though the copy already happened.
                CHECK(IOSurfaceLock(surface, 0, NULL) == kIOSurfaceSuccess);
                const uint8_t *stored = IOSurfaceGetBaseAddress(surface);
                bool copied = failure == 0 || failure == 3;
                for (int i = 0; i < 16; ++i) {
                    CHECK(data[i] == (read && copied ? 0x53 : 0x28));
                    CHECK(stored[i] == (!read && copied ? 0x28 : 0x53));
                }
                CHECK(IOSurfaceUnlock(surface, 0, NULL) == kIOSurfaceSuccess);
            }
            fail_lock = fail_unlock = missing_base = false;
            locks = unlocks = accesses = 0;
            CHECK(!transfer(NULL, read, 0, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, -1, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, 1, data, sizeof(data)));
            CHECK(!transfer(&kernel, read, 0, NULL, sizeof(data)));
            CHECK(!transfer(&kernel, read, 0, data, sizeof(data) + 1));
            // Corrupt size metadata must not allow a copy beyond the surface.
            size = IOSurfaceGetAllocSize(surface) + 1;
            CHECK(!transfer(&kernel, read, 0, data, size));
            size = 16;
            IOSurfaceRef saved = surface;
            surface = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            surface = saved;
            kernel.inputBytes = kernel.outputBytes = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            kernel.inputBytes = kernel.outputBytes = &size;
            kernel.ioInputs = kernel.ioOutputs = NULL;
            CHECK(!transfer(&kernel, read, 0, data, 16));
            kernel.ioInputs = kernel.ioOutputs = &surface;
            CHECK(locks == 0 && unlocks == 0 && accesses == 0);
        }
        // Recover from all injected failures using the same live surface.
        CHECK(ane_bridge_write_input(&kernel, 0, expected, sizeof(expected)));
        CHECK(ane_bridge_read_output(&kernel, 0, data, sizeof(data)));
        CHECK(memcmp(data, expected, sizeof(data)) == 0);
        CHECK(!ane_bridge_eval(NULL));
        CHECK(!ane_bridge_eval(&kernel));
        kernel.model = [NSObject new];
        CHECK(!ane_bridge_eval(&kernel)); // Missing request: must not message model.
        CFRelease(surface);
        puts("PASS: bridge IOSurface bounds, lock/base/unlock failures and recovery");
        return 0;
    }
}
