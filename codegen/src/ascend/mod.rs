//! Ascend 910B native Ascend C source generation.
//!
//! Legacy kernels use CANN's `extern "C" __global__ __vector__` entry point;
//! planned Cube kernels use `__cube__`. All use `GM_ADDR` storage parameters.
//! Launch geometry is one-dimensional SPMD: the source reads
//! `AscendC::GetBlockIdx()`/`GetBlockNum()`, and the host passes the checked
//! [`ascend_num_blocks`] result as `uint32_t numBlocks`.
//!
//! Kernels render scalar-by-scalar unless the final matcher ([`Self::extra_matcher`])
//! recognizes provable contiguous f32 elementwise regions and lowers them into a block-tile
//! loop ([`plan`]); the renderer then emits the UB-based vector dataflow of
//! [`vector`] for that loop. The scalar rendering of the same IR stays correct,
//! so it is the fallback for everything the planner cannot prove.
//!
//! [`cube`] is the separate pre-post physical planner for one restricted
//! f32/f16/bf16 GEMM with f32 accumulation, canonical batching and owned output slices. Its claimed SINK and `PhysicalProgramPlan` are finalized only after
//! the ordinary post pipeline has run; legacy scalar/vector rendering does not
//! discover Cube launch geometry.

pub mod composite;
pub mod cube;
pub mod ops;
pub mod plan;
mod rounding;
pub mod types;
pub mod vector;

use std::sync::Arc;

use svod_device::device::{AbiParamDescriptor, AbiParamKind, ProgramSpec};
use svod_dtype::{AscendArch, DeviceSpec, GpuArch};
use svod_ir::op::pattern_derived::OpKey;
use svod_ir::pattern::{RewriteResult, TypedPatternMatcher};
use svod_ir::{Op, PhysicalExecution, RendererOps, UOp, ops as ir_ops};

use crate::c::find_scope_escaping_vars;
use crate::c::ops::count_references;
use crate::common::{collect_abi_params, is_output_buffer};
use crate::{BufferArg, Error, RenderedKernel, Result};

use self::ops::{AscendContext, reduce_declaration, render_uop};
use self::types::{ascend_const, ascend_dtype, pointer_type, validate_nodes};

/// Conservative cross-version CANN launch ceiling for Ascend 910B.
pub const ASCEND_MAX_NUM_BLOCKS: u32 = 65_535;

/// How one argument is appended with `aclrtKernelArgsAppend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AscendKernelArgKind {
    /// Append the address of the host device-pointer value, not the pointee.
    DevicePointer,
    /// Append the scalar value at its native dtype width.
    Scalar,
}

/// Runtime-managed CANN argument metadata in kernel-signature order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AscendKernelArg {
    pub slot: usize,
    pub source_name: String,
    pub kind: AscendKernelArgKind,
    pub dtype: svod_dtype::DType,
    /// The `size` passed to `aclrtKernelArgsAppend`.
    pub append_size: usize,
}

impl AscendKernelArg {
    pub fn from_descriptor(param: &AbiParamDescriptor) -> Result<Self> {
        let (kind, append_size) = match param.kind {
            AbiParamKind::Storage(svod_ir::AddrSpace::Global) => {
                (AscendKernelArgKind::DevicePointer, std::mem::size_of::<usize>())
            }
            AbiParamKind::Storage(space) => {
                return Err(Error::InvalidConfig {
                    reason: format!("Ascend GM_ADDR PARAM slot {} cannot use {space:?} address space", param.slot),
                });
            }
            AbiParamKind::Scalar => {
                let size = param.dtype.bytes();
                if size == 0
                    || matches!(
                        param.dtype,
                        svod_dtype::DType::Ptr { .. }
                            | svod_dtype::DType::Vector { .. }
                            | svod_dtype::DType::Image { .. }
                    )
                {
                    return Err(Error::InvalidConfig {
                        reason: format!("Ascend scalar PARAM slot {} has invalid dtype {:?}", param.slot, param.dtype),
                    });
                }
                (AscendKernelArgKind::Scalar, size)
            }
            AbiParamKind::TensorMap(_) => {
                return Err(Error::UnsupportedTensorMapParam { slot: param.slot, target: "Ascend".into() });
            }
        };
        Ok(Self {
            slot: param.slot,
            source_name: format!("data{}", param.slot),
            kind,
            dtype: param.dtype.clone(),
            append_size,
        })
    }
}

/// Project an existing PROGRAM ABI into CANN's ordered argument-append calls.
pub fn ascend_kernel_args(abi: &[AbiParamDescriptor]) -> Result<Vec<AscendKernelArg>> {
    let mut args = Vec::with_capacity(abi.len());
    let mut previous = None;
    for param in abi {
        if previous.is_some_and(|slot| param.slot <= slot) {
            return Err(Error::InvalidConfig {
                reason: "Ascend PARAM descriptors must have strictly increasing slots".into(),
            });
        }
        previous = Some(param.slot);
        args.push(AscendKernelArg::from_descriptor(param)?);
    }
    Ok(args)
}

/// Resolve `Program::execute` dimensions to CANN's 1D `numBlocks` argument.
///
/// `local_size=None` and an all-ones local size both denote one block-level
/// SPMD lane. Any CUDA/Metal-style local geometry or extra global axes is
/// rejected rather than silently discarded.
pub fn ascend_num_blocks(global_size: [usize; 3], local_size: Option<[usize; 3]>) -> Result<u32> {
    if local_size.is_some_and(|local| local != [1, 1, 1]) {
        return Err(Error::InvalidConfig {
            reason: format!("Ascend 910B has no local thread axes, got {local_size:?}"),
        });
    }
    if global_size[1] != 1 || global_size[2] != 1 {
        return Err(Error::InvalidConfig { reason: format!("Ascend 910B launch must be 1D, got {global_size:?}") });
    }
    let blocks = global_size[0];
    if blocks == 0 || blocks > ASCEND_MAX_NUM_BLOCKS as usize {
        return Err(Error::InvalidConfig {
            reason: format!("Ascend 910B numBlocks must be in 1..={ASCEND_MAX_NUM_BLOCKS}, got {blocks}"),
        });
    }
    Ok(blocks as u32)
}

/// Diagnostic override: `SVOD_ASCEND_VECTOR=0` keeps every kernel on the
/// scalar path. Read once per renderer like the CUDA tf32 switch; with the
/// vector path off the renderer has no extra matcher, which moves the
/// optimizer profile's identity.
pub(crate) fn vector_enabled_in(var: impl Fn(&str) -> Option<String>) -> bool {
    !var("SVOD_ASCEND_VECTOR").is_some_and(|value| {
        let value = value.trim();
        !value.is_empty() && (value == "0" || value.eq_ignore_ascii_case("false"))
    })
}

fn vector_enabled() -> bool {
    vector_enabled_in(|key| std::env::var(key).ok())
}

fn cube_enabled() -> bool {
    std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("true")
    })
}

fn cube_tile_from_env() -> std::result::Result<Option<cube::CubeTile>, String> {
    match std::env::var("SVOD_ASCEND_CUBE_TILE") {
        Ok(value) if !value.trim().is_empty() => value.trim().parse().map(Some),
        _ => Ok(None),
    }
}

/// Native Ascend C renderer for the Ascend 910B: scalar code with a
/// physical-plan vector path for recognized kernels.
#[derive(Debug, Clone)]
pub struct AscendRenderer {
    device: DeviceSpec,
    target: plan::AscendTarget,
    vector: bool,
    cube: bool,
    cube_tile: std::result::Result<Option<cube::CubeTile>, String>,
}

impl Default for AscendRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl AscendRenderer {
    /// Render for `ASCEND:0`; use [`Self::for_device`] for another device ID.
    pub fn new() -> Self {
        Self::for_device(0)
    }

    pub fn for_device(device_id: usize) -> Self {
        Self {
            device: DeviceSpec::Ascend { device_id },
            target: plan::AscendTarget::for_arch(AscendArch::Ascend910B),
            vector: vector_enabled(),
            cube: cube_enabled(),
            cube_tile: cube_tile_from_env(),
        }
    }

    /// The renderer with the vector path forced on or off, regardless of the
    /// environment; the optimizer profile's identity follows the extra matcher.
    pub fn with_vector(mut self, vector: bool) -> Self {
        self.vector = vector;
        self
    }

    pub fn with_cube(mut self, cube: bool) -> Self {
        self.cube = cube;
        self
    }

    /// Select an explicitly supported single-buffered Cube output tile.
    pub fn with_cube_tile(mut self, tile: cube::CubeTile) -> Self {
        self.cube_tile = Ok(Some(tile));
        self
    }

    pub fn with_automatic_cube_tile(mut self) -> Self {
        self.cube_tile = Ok(None);
        self
    }

    fn cube_target(&self) -> svod_device::Result<cube::CubeTarget> {
        let tile = self.cube_tile.clone().map_err(|message| svod_device::Error::Runtime { message })?;
        let target = cube::CubeTarget::ascend_910b3();
        Ok(match tile {
            Some(tile) => target.with_tile(tile),
            None => target.with_automatic_tile(),
        })
    }

    /// The target the physical plans are calibrated against.
    pub fn target(&self) -> &plan::AscendTarget {
        &self.target
    }

    /// Calibrate plans against explicit target capabilities.
    pub fn with_target(mut self, target: plan::AscendTarget) -> Self {
        self.target = target;
        self
    }

    /// Claim the exact SiLU graph before generic Exp2 decomposition.
    pub fn pre_decomposition_matcher(&self) -> Option<TypedPatternMatcher<()>> {
        if !self.vector {
            return None;
        }
        let mut matcher = TypedPatternMatcher::new();
        let target = self.target;
        matcher.add(&[OpKey::Sink], move |sink, _| {
            plan::lower_contiguous_silu(sink, &target).map_or(RewriteResult::NoMatch, RewriteResult::Rewritten)
        });
        Some(matcher)
    }

    /// The final matcher: lowers a provable contiguous f32 Add/Mul region into the
    /// block-tile loop of its [`plan::VectorPlan`]. Kernels that already
    /// carry a hardware index, or that fail to prove the pattern, are left
    /// untouched, so the matcher is idempotent under rewrites.
    pub fn extra_matcher(&self) -> Option<TypedPatternMatcher<()>> {
        if !self.vector {
            return None;
        }
        let mut matcher = TypedPatternMatcher::new();
        let target = self.target;
        matcher.add(&[OpKey::Sink], move |sink, _| {
            plan::lower_contiguous_region(sink, &target).map_or(RewriteResult::NoMatch, RewriteResult::Rewritten)
        });
        Some(matcher)
    }

    pub fn with_device(device: DeviceSpec) -> Result<Self> {
        if !matches!(device, DeviceSpec::Ascend { .. }) {
            return Err(Error::InvalidConfig {
                reason: format!("AscendRenderer requires an ASCEND device, got {device:?}"),
            });
        }
        Ok(Self {
            device,
            target: plan::AscendTarget::for_arch(AscendArch::Ascend910B),
            vector: vector_enabled(),
            cube: cube_enabled(),
            cube_tile: cube_tile_from_env(),
        })
    }

    fn render_kernel(&self, uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
        self.render_kernel_impl(uop, name, None)
    }

    fn render_vector_kernel(
        &self,
        uop: &Arc<UOp>,
        name: Option<&str>,
        expected: &plan::VectorPlan,
    ) -> Result<RenderedKernel> {
        self.render_kernel_impl(uop, name, Some(expected))
    }

    fn render_kernel_impl(
        &self,
        uop: &Arc<UOp>,
        name: Option<&str>,
        required_vector: Option<&plan::VectorPlan>,
    ) -> Result<RenderedKernel> {
        let kernel_name = name.unwrap_or("kernel");
        let nodes: Vec<Arc<UOp>> = match uop.op() {
            Op::Linear(ir_ops::Linear { ops }) => ops.iter().cloned().collect(),
            other => {
                return Err(Error::InvalidGraph {
                    reason: format!("Ascend renderer expects LINEAR input, got {other:?}"),
                });
            }
        };
        validate_nodes(&nodes)?;
        let abi_params = collect_abi_params(&nodes)?;

        let mut buffer_args = Vec::new();
        let mut var_names = Vec::new();
        for param in &abi_params {
            let Op::Param(ir_ops::Param { arg, .. }) = param.op() else { unreachable!() };
            if arg.tensor_map.is_some() {
                return Err(Error::UnsupportedTensorMapParam { slot: arg.slot, target: "Ascend".into() });
            }
            if arg.addrspace.is_some() {
                if arg.addrspace != Some(svod_ir::AddrSpace::Global) {
                    return Err(Error::TypeError {
                        reason: format!("Ascend GM_ADDR PARAM slot {} must use global address space", arg.slot),
                    });
                }
                buffer_args.push(BufferArg {
                    index: arg.slot,
                    name: format!("data{}", arg.slot),
                    dtype: param.dtype(),
                    is_output: is_output_buffer(param, &nodes),
                });
            } else {
                var_names.push(arg.name.clone().ok_or_else(|| Error::InvalidGraph {
                    reason: format!("scalar PARAM in slot {} has no name", arg.slot),
                })?);
            }
        }

        let ref_counts = count_references(&nodes);
        let scope_escaping = find_scope_escaping_vars(&nodes, &ref_counts);
        let tiled = if self.vector { plan::recognize_tiled_region(&nodes, &self.target) } else { None };
        if let Some(expected) = required_vector
            && tiled.as_ref().is_none_or(|region| &region.plan != expected)
        {
            return Err(Error::AscendPlan {
                reason: "an accepted Vector child no longer has its claimed tiled region".into(),
            });
        }
        let mut ctx = AscendContext::new(ref_counts, scope_escaping);
        let mut params = Vec::new();
        let mut aliases = Vec::new();
        for param in &abi_params {
            let Op::Param(ir_ops::Param { arg, .. }) = param.op() else { unreachable!() };
            let source_name = format!("data{}", arg.slot);
            if arg.addrspace.is_some() {
                let dtype = param.dtype();
                let element = match &dtype {
                    svod_dtype::DType::Ptr { base, .. } => base.as_ref(),
                    other => other,
                };
                let pointer = pointer_type(element, arg.addrspace)?;
                let volatile = if arg.volatile { "volatile " } else { "" };
                let alias = format!("{source_name}_ptr");
                params.push(format!("GM_ADDR {source_name}"));
                aliases.push(format!("  {volatile}{pointer} {alias} = ({volatile}{pointer}){source_name};"));
                ctx.register(param.id, alias);
            } else {
                let dtype = ascend_dtype(&param.dtype())?;
                params.push(format!("const {dtype} {source_name}"));
                ctx.register(param.id, source_name);
            }
        }

        let mut lines = vec![
            "#include \"kernel_operator.h\"".into(),
            String::new(),
            format!("extern \"C\" __global__ __vector__ void {kernel_name}({}) {{", params.join(", ")),
            "  const uint32_t block_idx = AscendC::GetBlockIdx();".into(),
            "  const uint32_t block_num = AscendC::GetBlockNum();".into(),
        ];
        lines.extend(aliases);
        if let Some(region) = &tiled {
            lines.extend(vector::preamble(region));
        }

        for node in &nodes {
            if let Op::Reduce(ir_ops::Reduce { reduce_op, ranges, .. }) = node.op()
                && !ranges.is_empty()
            {
                lines.push(reduce_declaration(node, *reduce_op)?);
                ctx.register(node.id, format!("acc{}", node.id));
            }
        }
        for node in &nodes {
            match node.op() {
                Op::Const(value) => {
                    let value = ascend_const(&value.0, &node.dtype())?;
                    ctx.register(node.id, value);
                }
                Op::Range(ir_ops::Range { axis_id, .. }) => ctx.register(node.id, format!("ridx{}", axis_id.name())),
                _ => {}
            }
        }

        let mut body = Vec::new();
        for node in &nodes {
            if matches!(node.op(), Op::Noop | Op::Group(..)) {
                ctx.register(node.id, String::new());
                continue;
            }
            if let Some(region) = &tiled {
                if Arc::ptr_eq(node, &region.trigger) {
                    vector::emit(region, &mut ctx, &mut body);
                    continue;
                }
                if region.skip.contains(&node.id) {
                    // The outer tile loop is scalar-rendered, so its END still
                    // closes that loop; the element loop is the emitter's own.
                    if let Op::End(ir_ops::End { ranges, .. }) = node.op() {
                        for range in ranges {
                            if !region.skip.contains(&range.id) {
                                ctx.pop_indent();
                                body.push(format!("{}}}", ctx.indent()));
                            }
                        }
                    }
                    continue;
                }
            }
            render_uop(node, &mut ctx, &mut body);
            if let Some(error) = ctx.take_error() {
                return Err(error);
            }
        }
        lines.append(&mut ctx.hoisted_declarations);
        lines.extend(body);
        lines.push("}".into());
        lines.push(String::new());

        let mut rendered = RenderedKernel::new(lines.join("\n"), kernel_name.into());
        rendered.buffer_args = buffer_args;
        rendered.var_names = var_names;
        rendered.abi = abi_params
            .iter()
            .map(|param| {
                AbiParamDescriptor::from_param(param).map_err(|error| Error::InvalidGraph { reason: error.to_string() })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(rendered)
    }
}

impl crate::Renderer for AscendRenderer {
    fn render(&self, uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
        self.render_kernel(uop, name)
    }

    fn backend_name(&self) -> &str {
        "ascend"
    }

    fn decompositor(&self) -> Option<TypedPatternMatcher<()>> {
        Some(ascend_decomposition_patterns())
    }
}

impl svod_device::device::Renderer for AscendRenderer {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> svod_device::Result<ProgramSpec> {
        let rendered = self
            .render_kernel(ast, name)
            .map_err(|error| svod_device::Error::Runtime { message: format!("Ascend C rendering failed: {error}") })?;
        let mut spec = ProgramSpec::new(rendered.name, rendered.code, self.device.clone(), ast.clone());
        spec.set_var_names(rendered.var_names);
        spec.abi = rendered.abi;
        spec.buf_count = rendered.buffer_args.len();
        spec.globals = rendered.buffer_args.iter().map(|arg| arg.index).collect();
        spec.outs = rendered.buffer_args.iter().filter(|arg| arg.is_output).map(|arg| arg.index).collect();
        spec.ins = rendered.buffer_args.iter().filter(|arg| !arg.is_output).map(|arg| arg.index).collect();

        let one = UOp::index_const(1);
        let mut blocks = one.clone();
        if let Op::Linear(ir_ops::Linear { ops }) = ast.op() {
            for node in ops {
                if let Op::Special(ir_ops::Special { end, name }) = node.op()
                    && matches!(name.as_str(), "gidx0" | "idx0")
                {
                    blocks = end.clone();
                    break;
                }
            }
        }
        spec.set_launch_dims([blocks, one.clone(), one], None);
        Ok(spec)
    }

    fn plan_kernel(&self, sink: &Arc<UOp>) -> svod_device::Result<Option<svod_device::device::PhysicalKernelClaim>> {
        if !self.cube {
            return Ok(None);
        }
        let cube_target = self.cube_target()?;
        if self.vector
            && let Some((claimed, pending)) = composite::CompositePlan::plan(sink, &self.target, &cube_target)
        {
            return Ok(Some(svod_device::device::PhysicalKernelClaim { sink: claimed, pending }));
        }
        match cube::plan_kernel_detailed(sink, &cube_target) {
            cube::CubePlanDecision::Declined(reason) => {
                tracing::debug!(?reason, "Ascend Cube planning declined");
                Ok(None)
            }
            cube::CubePlanDecision::Claimed(claim) => {
                Ok(Some(svod_device::device::PhysicalKernelClaim { sink: claim.sink, pending: claim.pending }))
            }
        }
    }

    fn finalize_execution(
        &self,
        post_sink: Arc<UOp>,
        pending: Arc<dyn svod_ir::PhysicalPlan>,
    ) -> svod_device::Result<PhysicalExecution> {
        if let Some(composite) = pending.as_any().downcast_ref::<composite::CompositePlan>() {
            return composite.finalize_execution(post_sink).map(Arc::new).map(PhysicalExecution::Sequence).map_err(
                |error| svod_device::Error::Runtime {
                    message: format!("Ascend composite finalization failed: {error}"),
                },
            );
        }
        let cube = pending.as_any().downcast_ref::<cube::CubePlan>().ok_or_else(|| svod_device::Error::Runtime {
            message: "Ascend finalization received an unknown physical plan".into(),
        })?;
        cube.finalize_execution(post_sink).map(Arc::new).map(PhysicalExecution::Program).map_err(|error| {
            svod_device::Error::Runtime { message: format!("Ascend Cube finalization failed: {error}") }
        })
    }

    fn physical_planner_identity(&self) -> Option<String> {
        if !self.cube {
            return None;
        }
        let engine = if self.vector { "cube-vector-sequence" } else { "cube" };
        let tile = self
            .cube_tile
            .as_ref()
            .map(|selection| match selection {
                Some(tile) => format!("explicit-{}x{}x{}", tile.m, tile.n, tile.k),
                None => "automatic-v5".into(),
            })
            .unwrap_or_else(|_| "invalid".into());
        Some(format!("ascend-{engine}-v{};tile-selection={tile}", cube::CUBE_PLAN_SCHEMA_VERSION))
    }

    fn render_planned(
        &self,
        ast: &Arc<UOp>,
        name: Option<&str>,
        plan: &Arc<svod_ir::PhysicalProgramPlan>,
        info: &svod_ir::ProgramInfo,
    ) -> svod_device::Result<ProgramSpec> {
        let kernel_name = name.map(str::to_string).unwrap_or_else(|| info.function_name());
        if let Some(vector) = plan.physical_as::<composite::VectorExecutionPlan>() {
            let rendered = self.render_vector_kernel(ast, Some(&kernel_name), &vector.plan).map_err(|error| {
                svod_device::Error::Runtime { message: format!("Ascend planned Vector rendering failed: {error}") }
            })?;
            let mut spec = ProgramSpec::new(kernel_name, rendered.code, self.device.clone(), plan.program.clone());
            spec.set_var_names(rendered.var_names);
            spec.abi = rendered.abi;
            spec.buf_count = rendered.buffer_args.len();
            spec.globals = rendered.buffer_args.iter().map(|arg| arg.index).collect();
            spec.outs = rendered.buffer_args.iter().filter(|arg| arg.is_output).map(|arg| arg.index).collect();
            spec.ins = rendered.buffer_args.iter().filter(|arg| !arg.is_output).map(|arg| arg.index).collect();
            spec.set_launch_dims(info.global_size.clone(), info.local_size.clone());
            spec.plan = Some(plan.clone());
            return Ok(spec);
        }
        let cube = plan.physical_as::<cube::CubePlan>().ok_or_else(|| svod_device::Error::Runtime {
            message: "Ascend planned rendering requires a Cube or Vector sequence child".into(),
        })?;
        let src = cube.emit_source(&plan.program, &kernel_name).map_err(|error| svod_device::Error::Runtime {
            message: format!("Ascend Cube rendering failed: {error}"),
        })?;
        if let Ok(path) = std::env::var("SVOD_ASCEND_DUMP_CUBE") {
            let _ = std::fs::write(path, &src);
        }
        let nodes: Vec<Arc<UOp>> = match ast.op() {
            Op::Linear(ir_ops::Linear { ops }) => ops.iter().cloned().collect(),
            other => {
                return Err(svod_device::Error::Runtime {
                    message: format!("Ascend planned renderer expects LINEAR input, got {other:?}"),
                });
            }
        };
        let abi = collect_abi_params(&nodes)
            .map_err(|error| svod_device::Error::Runtime { message: format!("Ascend Cube ABI failed: {error}") })?
            .iter()
            .map(|param| {
                AbiParamDescriptor::from_param(param)
                    .map_err(|error| svod_device::Error::Runtime { message: error.to_string() })
            })
            .collect::<svod_device::Result<Vec<_>>>()?;
        let mut spec = ProgramSpec::new(kernel_name, src, self.device.clone(), plan.program.clone());
        spec.abi = abi;
        spec.buf_count = info.globals.len();
        spec.globals = info.globals.clone();
        spec.outs = info.outs.clone();
        spec.ins = info.ins.clone();
        spec.vars = info
            .vars
            .iter()
            .filter_map(|var| match var.op() {
                Op::Param(ir_ops::Param { arg, .. }) => Some(svod_device::device::Variable::new(
                    arg.name.clone().unwrap_or_else(|| format!("p{}", arg.slot)),
                    i64::MIN,
                    i64::MAX,
                )),
                _ => None,
            })
            .collect();
        spec.var_names = spec.vars.iter().map(|var| var.name.clone()).collect();
        spec.set_launch_dims(info.global_size.clone(), info.local_size.clone());
        spec.plan = Some(plan.clone());
        Ok(spec)
    }

    fn device(&self) -> &DeviceSpec {
        &self.device
    }

    fn gpu_arch(&self) -> Option<GpuArch> {
        Some(GpuArch::Ascend(AscendArch::Ascend910B))
    }

    fn supported_ops(&self) -> RendererOps {
        ascend_supported_ops()
    }

    fn decompositor(&self) -> Option<TypedPatternMatcher<()>> {
        Some(ascend_decomposition_patterns())
    }

    fn pre_decomposition_matcher(&self) -> Option<TypedPatternMatcher<()>> {
        self.pre_decomposition_matcher()
    }

    fn extra_matcher(&self) -> Option<TypedPatternMatcher<()>> {
        self.extra_matcher()
    }
}

/// ALUs accepted directly by the scalar renderer. Other operations either have
/// a shared decomposition or are rejected explicitly at the source boundary.
pub fn ascend_supported_ops() -> RendererOps {
    use svod_ir::{BinaryOp as B, TernaryOp as T, UnaryOp as U};
    RendererOps {
        unary: [U::Neg, U::Not, U::Abs, U::Reciprocal, U::Sign, U::Square].into_iter().collect(),
        binary: [
            B::Add,
            B::Sub,
            B::Mul,
            B::CDiv,
            B::Fdiv,
            B::Max,
            B::Lt,
            B::Le,
            B::Gt,
            B::Ge,
            B::Eq,
            B::Ne,
            B::And,
            B::Or,
            B::Xor,
            B::Shl,
            B::Shr,
        ]
        .into_iter()
        .collect(),
        ternary: [T::Where, T::MulAcc].into_iter().collect(),
    }
}

/// Polynomial lowerings for Rsqrt/Exp/Log/Cos/Tan/Pow and scalar f32 rounding.
/// The scheduler derives the remaining transcendental, floor-div/mod, Threefry,
/// and Erf lowerings from [`ascend_supported_ops`].
pub fn ascend_decomposition_patterns() -> TypedPatternMatcher<()> {
    let mut scalar = TypedPatternMatcher::new();
    scalar.add_wildcard(|uop, _| match uop.op() {
        Op::Unary(svod_ir::UnaryOp::Rsqrt, src) => {
            svod_ir::RewriteResult::Rewritten(svod_ir::decompositions::transcendentals::xrsqrt(src))
        }
        Op::Unary(op @ (svod_ir::UnaryOp::Round | svod_ir::UnaryOp::Floor | svod_ir::UnaryOp::Ceil), src)
            if src.dtype() == svod_dtype::DType::Float32 =>
        {
            svod_ir::RewriteResult::Rewritten(rounding::lower(src, *op))
        }
        _ => svod_ir::RewriteResult::NoMatch,
    });
    scalar + svod_ir::decompositions::amd_decomposition_patterns()
}

/// Render native Ascend C for `ASCEND:0`.
pub fn render(uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
    crate::Renderer::render(&AscendRenderer::new(), uop, name)
}
