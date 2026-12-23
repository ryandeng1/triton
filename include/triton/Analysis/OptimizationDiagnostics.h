#ifndef TRITON_ANALYSIS_OPTIMIZATIONDIAGNOSTICS_H
#define TRITON_ANALYSIS_OPTIMIZATIONDIAGNOSTICS_H

#include "llvm/ADT/StringRef.h"

namespace mlir {
class Operation;
namespace triton {

/// Process-wide opt-in. Diagnostics describe decisions, not legality or cost
/// oracles. They never attach attributes or affect the compiler cache key.
bool optimizationDiagnosticsEnabled();

/// Emit a single record to stderr. Use fixed, whitespace-free identifiers.
void recordOptimizationDecision(Operation *op, llvm::StringRef pass,
                                llvm::StringRef outcome,
                                llvm::StringRef reason);

} // namespace triton
} // namespace mlir
#endif
