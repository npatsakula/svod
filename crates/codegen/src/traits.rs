//! Core traits for code generation.

use crate::{RenderedKernel, Result};
use std::sync::Arc;
use svod_ir::UOp;
use svod_ir::pattern::TypedPatternMatcher;

/// Backend-agnostic code generation interface.
///
/// Implementers generate executable code from optimized UOp graphs.
/// Different backends (LLVM, CUDA, Metal, etc.) implement this trait
/// to generate code in their respective formats.
pub trait Renderer {
    /// Render a UOp graph into executable code.
    ///
    /// Takes an optimized UOp graph (typically from the scheduler/optimizer)
    /// and generates code that can be compiled and executed.
    ///
    /// # Arguments
    ///
    /// * `uop` - The root UOp of the computation graph
    /// * `name` - Optional name for the kernel (used for debugging/caching)
    ///
    /// # Returns
    ///
    /// A `RenderedKernel` containing the generated code and metadata.
    fn render(&self, uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel>;

    /// Get the backend name (e.g., "llvm", "cuda", "metal").
    fn backend_name(&self) -> &str;

    /// Returns decomposition patterns for operations this backend doesn't support.
    ///
    /// Backends that support all transcendental operations natively (e.g., LLVM)
    /// should return `None`. Backends that need decomposition (e.g., CPU interpreter)
    /// should return a `PatternMatcher` containing the decomposition rules.
    ///
    /// # Example
    ///
    /// ```ignore
    /// fn decompositor(&self) -> Option<TypedPatternMatcher<()>> {
    ///     // LLVM has native transcendentals
    ///     None
    /// }
    /// ```
    fn decompositor(&self) -> Option<TypedPatternMatcher<()>>;

    /// Opaque target architecture string for this renderer (e.g. `"sm_89"`,
    /// `"gfx1201"`, `"Apple9"`), or `None` when the backend has no arch
    /// distinction (such as CPU).
    fn target_arch(&self) -> Option<String> {
        None
    }

    /// Pure-data optimizer target specification for this renderer.
    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        None
    }
}
