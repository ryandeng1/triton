#ifndef TRITON_ANALYSIS_GLOBAL_MEMORY_EFFECTS_H
#define TRITON_ANALYSIS_GLOBAL_MEMORY_EFFECTS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir {
class Operation;
namespace scf {
class ForOp;
}

namespace triton {
class FuncOp;
class LoadOp;
enum class ProgramIDDim : uint32_t;

/// Contract-aware effects for ordinary pointer loads and stores in one
/// function.
///
/// Different nonnegative tt.experimental_alias_group values on entry arguments
/// promise disjoint actual access footprints, including all derived accesses.
/// Equal, missing or malformed groups may alias. Groups from distinct functions
/// cannot be compared. This is not a distinct-base-address assumption.
///
/// Explicit immutable contents are a separate caller promise: initialized at
/// entry and unchanged through every alias for the invocation. Neither alias
/// separation nor a no-modification result establishes initialization, absence
/// of observers, safe speculation, address invariance or synchronization
/// removal. Consumers must prove those obligations as required by their
/// transformation.
///
/// The summary accepts ordinary loads/stores and recursively inspected effects.
/// Calls, atomics, barriers, volatile accesses, asynchronous memory effects,
/// unknown pointer provenance and unknown effects block mayModify proofs.
/// Recursive-effect containers are inspected through their children; this is
/// not a proof that their execution regions may be merged or rescheduled.
/// Shared-memory descriptors and tensor-memory allocations are not modeled.
///
/// This object snapshots writes and unknown effects when constructed. Rebuild
/// it after changes to argument contracts, pointer provenance, memory effects
/// or function structure. Moving ordinary loads without changing their
/// provenance or removing supported nonvolatile loads preserves its
/// conservative summary.
class GlobalMemoryEffects {
public:
  explicit GlobalMemoryEffects(FuncOp function);

  /// Resolve a pointer to an entry argument of the analyzed function. Follow
  /// pointer representation operations and bounded scf.for recurrences only
  /// when each backedge derives from its exact carried pointer. A stable root
  /// does not imply a stable address. Unknown and cross-function roots fail.
  BlockArgument getArgumentRoot(Value pointer) const;

  std::optional<int64_t> getAliasGroup(Value pointer) const;
  bool isExplicitlyImmutable(Value pointer) const;
  bool isExplicitlyImmutableGlobal(Value pointer) const;

  /// May the two argument-derived access footprints overlap?
  bool mayAlias(Value first, Value second) const;

  /// May any operation in the analyzed function change the queried footprint?
  /// This conservative effect query does not use an immutable contract to
  /// disregard writes. It returns true for an unknown root or unknown effects.
  bool mayModify(Value pointer) const;

  /// Conditional DRF proof. Programs differing only along axis read the
  /// same active bytes, including through replicated integer index reads.
  /// Operations include the address calculations needed by later loads, in
  /// dependency order. Require loop entry and grid[axis] > 1 at runtime.
  /// Persistent loops also require upper > 1 so two programs participate.
  /// Only the accessed bytes are stable, not the entire argument.
  struct ReplicatedReads {
    ProgramIDDim axis;
    bool persistent;
    SmallVector<Operation *, 4> operations;
  };
  static std::optional<ReplicatedReads> getReplicatedReads(scf::ForOp loop);

  /// For a single ordinary load/update/store recurrence, find axes along
  /// which every other load is replicated on each iteration. Under DRF a
  /// second reader excludes aliasing with the store even in this program.
  /// Require grid[axis] > 1 for at least one returned axis. An empty list
  /// needs no peer (there are no other reads). nullopt means no proof.
  static std::optional<SmallVector<ProgramIDDim, 3>>
  getPrivateUpdateAxes(scf::ForOp loop, LoadOp state);

  /// Programs reaching the loop have IDs in [begin, end) on this axis,
  /// intersected with the launch grid. All other axes are unrestricted.
  /// Grid extents are at most INT32_MAX.
  struct ProgramRange {
    ProgramIDDim axis;
    int32_t begin;
    int32_t end;
  };

  /// Advancing, replicated loads with pure loop-local operand slices.
  /// Only these loads may cross other effects, including CTA barriers. The
  /// caller must assume DRF, require grid[axis] > 1 and execute the slice
  /// only for iterations that actually run, using that iteration's IV.
  struct PrefetchPlan {
    ProgramIDDim axis;
    SmallVector<Operation *, 4> loads;
    /// The only iter_args permitted in the slice. Each starts at a
    /// peer-equal pointer and yields addptr(self, peer-equal invariant).
    SmallVector<unsigned, 2> advancingArgs;
    /// Exact enclosing control-flow domain when known. Its axis can
    /// differ from the replication axis above.
    std::optional<ProgramRange> programs;
  };
  static std::optional<PrefetchPlan> getPrefetchPlan(scf::ForOp loop);

  /// Check that overlapping loop iterations may reorder their global accesses.
  /// Ordinary reads must be immutable or disjoint from every ordinary store;
  /// distinct store operations must be pairwise disjoint. A single static
  /// store must still retain its iteration order in the consumer's schedule.
  /// Descriptor/async reads are accepted only without potentially aliasing
  /// writes. Descriptor writes, atomics, calls, volatile accesses, barriers and
  /// unknown effects fail. Explicitly scoped shared/TMEM data effects are
  /// ignored; this does not replace their existing scheduling/protocol checks.
  /// allowCompilerProtocols requires a proof for the original scope before
  /// compiler-owned synchronization was inserted. That proof is invalidated by
  /// changes to global effects, pointer provenance or argument contracts.
  /// The query inspects scope afresh and does not use the function snapshot.
  bool hasIndependentGlobalMemoryAccesses(
      Operation *scope, bool allowCompilerProtocols = false) const;

  /// Check the separate descriptor-store pipeline's global-effect boundary.
  /// All global effects must be descriptor stores/reductions/scatters. The
  /// consumer must fully complete each such operation before issuing the next
  /// one, including across iterations, and wait before leaving the scope.
  bool hasOnlyOrderedDescriptorStores(Operation *scope) const;

  /// Check a scope's operations recursively without making alias assumptions.
  /// This does not establish no-clobber, execution or dominance facts. Ordinary
  /// stores are allowed regardless of their destination. When the
  /// consumer has separately established initialized immutable GLOBAL contents,
  /// it may permit existing CTA barriers without moving/removing those
  /// barriers. Other synchronization and unknown effects remain unsupported.
  static bool hasOnlyOrdinaryEffects(Operation *scope,
                                     bool allowImmutableCTABarriers = false);

private:
  Operation *function;
  SmallVector<BlockArgument> writtenArguments;
  bool hasUnknownEffects = false;
};

} // namespace triton
} // namespace mlir

#endif // TRITON_ANALYSIS_GLOBAL_MEMORY_EFFECTS_H
