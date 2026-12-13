#ifndef TRITON_GPU_PIPELINER_LOOPDEPENDENCE_H
#define TRITON_GPU_PIPELINER_LOOPDEPENDENCE_H

#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::triton::gpu {
/// Try opt-in memory scheduling. A true result means that scheduling is
/// complete. Otherwise continue latency assignment on the (possibly replaced)
/// loop. The default path leaves source hints and the original loop untouched.
bool scheduleMemoryLoop(scf::ForOp &loop, int numStages, StringRef mode);
} // namespace mlir::triton::gpu

#endif
