#ifndef TRITON_GPU_PIPELINER_DENSEPIPELINE_H
#define TRITON_GPU_PIPELINER_DENSEPIPELINE_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::gpu {

// A request to try a schedule. Never sufficient to license prefetch.
inline constexpr llvm::StringLiteral kDensePipelineCandidate =
    "tt.experimental_dense_pipeline";

bool isDensePipelineCandidate(scf::ForOp loop);

// Recheck all accesses and emit conditional fast paths immediately before
// lowering. Only the returned set of actual guarded loops may use this proof.
DenseSet<Operation *> guardDensePipelines(ModuleOp module, bool assumeDRF);

} // namespace mlir::triton::gpu
#endif
