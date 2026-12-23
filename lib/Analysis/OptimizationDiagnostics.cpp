#include "triton/Analysis/OptimizationDiagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <mutex>

namespace mlir::triton {

bool optimizationDiagnosticsEnabled() {
  static const bool enabled =
      tools::getBoolEnv("TRITON_OPTIMIZATION_DIAGNOSTICS");
  return enabled;
}

void recordOptimizationDecision(Operation *op, llvm::StringRef pass,
                                llvm::StringRef outcome,
                                llvm::StringRef reason) {
  if (!optimizationDiagnosticsEnabled())
    return;
  std::string line;
  llvm::raw_string_ostream os(line);
  os << "TRITON_OPT " << pass << ' ' << outcome << ' ' << reason << ' '
     << op->getName() << ' ';
  if (auto file = op->getLoc()->findInstanceOf<FileLineColLoc>()) {
    os.write_escaped(llvm::sys::path::filename(file.getFilename().getValue()));
    os << ':' << file.getLine() << ':' << file.getColumn();
  } else {
    os << '-';
  }
  os << '\n';
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  llvm::errs() << line;
}

} // namespace mlir::triton
