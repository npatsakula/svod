//! Text-based LLVM IR code generation (main entry point).
//!
//! This module generates LLVM IR as plain strings using `format!` macros,
//! following Tinygrad's approach in `renderer/llvmir.py`.
//!
//! # Kernel Signature
//!
//! Generates a single function with direct typed parameters; buffers are
//! `noalias align 32`, plus `readonly` where the kernel only reads them:
//! ```llvm
//! define void @kernel(ptr noalias readonly align 32 %data0, ptr noalias align 32 %data1, ..., i32 %N) #0 { ... }
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use svod_ir::ops;
use svod_ir::pattern::TypedPatternMatcher;
use svod_ir::{Op, prelude::*};

use crate::common::{collect_abi_params, is_output_buffer};
use crate::llvm::common::{LlvmTarget, LlvmTargetHooks, RenderContext, ldt};
use crate::{BufferArg, Error, RenderedKernel, RenderedOperation, Renderer, Result};

/// Text-based LLVM IR renderer.
///
/// Generates LLVM IR as strings, suitable for compilation via external clang.
/// Produces a single function with direct typed parameters. Target-specific
/// behavior (CPU, AMDGPU, or an external backend such as `svod-cuda`'s NVPTX
/// hooks) is driven through [`LlvmTargetHooks`].
pub struct LlvmTextRenderer {
    hooks: Arc<dyn LlvmTargetHooks>,
    /// RANGE ids a tile program's own schedule kept rolled, whose loops
    /// carry the rolled hint whatever a pattern match over the nodes would
    /// find ([`Self::rolled`]).
    rolled: std::collections::HashSet<u64>,
    /// Source locations by UOp id and the listing they name ([`Self::locations`]).
    locations: Option<(std::collections::HashMap<u64, Location>, String)>,
}

/// Where an operation comes from in a synthetic source the renderer does not
/// see: a line (nonzero) and a column (zero for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Location {
    pub line: u32,
    pub column: u32,
}

impl LlvmTextRenderer {
    /// Construct with custom [`LlvmTargetHooks`] (used by backend crates such
    /// as `svod-cuda`).
    pub fn with_hooks(hooks: Arc<dyn LlvmTargetHooks>) -> Self {
        Self { hooks, rolled: Default::default(), locations: None }
    }

    /// Renderer for the host CPU target (default for backwards compatibility).
    pub fn new() -> Self {
        Self::with_target(LlvmTarget::Cpu)
    }

    /// The loops whose ranges `ids` name, kept rolled by the schedule that
    /// emitted them: they carry the rolled hint on every target, in place
    /// of the pattern match that recovers the fact from the nodes.
    pub fn rolled(mut self, ids: impl IntoIterator<Item = u64>) -> Self {
        self.rolled = ids.into_iter().collect();
        self
    }

    /// Line-tables-only debug info over `listing`, embedded as the DWARF 5
    /// source of `kernel.tk`: every instruction of an operation `locations`
    /// names carries its line and column, the rest none.
    pub fn locations(mut self, locations: std::collections::HashMap<u64, Location>, listing: String) -> Self {
        self.locations = Some((locations, listing));
        self
    }

    /// Construct with a built-in target.
    pub fn with_target(target: LlvmTarget) -> Self {
        Self::with_hooks(Arc::new(target))
    }

    /// Borrow the active target hooks.
    pub fn hooks(&self) -> &dyn LlvmTargetHooks {
        self.hooks.as_ref()
    }
}

impl Default for LlvmTextRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer for LlvmTextRenderer {
    fn render(&self, uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
        let kernel_name = name.unwrap_or("kernel");

        let nodes: Vec<Arc<UOp>> = match uop.op() {
            Op::Linear(ops::Linear { ops }) => ops.iter().cloned().collect(),
            other => {
                return Err(Error::InvalidGraph {
                    reason: format!("LLVM text renderer expects LINEAR input, got {other:?}"),
                });
            }
        };
        crate::common::reject_unsupported_fnuz(&nodes, "LLVM")?;

        let nodes = self.hooks.preprocess_nodes(nodes);

        for (i, node) in nodes.iter().enumerate() {
            tracing::trace!(position = i, op = node.op().as_ref(), id = node.id, "linearized node");
        }

        let mut ctx = RenderContext::new();
        self.hooks.configure_loop_hints(&nodes, &self.rolled, &mut ctx);

        let mut kernel: Vec<String> = Vec::new();
        let mut operations = Vec::new();
        // Attached once the declarations are read off the call sites.
        let mut located = Vec::new();
        let mut buffer_args: Vec<BufferArg> = Vec::new();
        let mut var_names: Vec<String> = Vec::new();

        let abi_params = collect_abi_params(&nodes)?;

        for buf in abi_params
            .iter()
            .filter(|param| matches!(param.op(), Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some()))
        {
            if let Op::Param(ops::Param { arg, .. }) = buf.op() {
                let is_output = is_output_buffer(buf, &nodes);
                buffer_args.push(BufferArg {
                    index: arg.slot,
                    name: format!("data{}", arg.slot),
                    dtype: buf.dtype(),
                    is_output,
                });
            }
        }

        for var in
            abi_params.iter().filter(|param| matches!(param.op(), Op::Param(ops::Param { arg, .. }) if arg.is_scalar()))
        {
            let name = match var.op() {
                Op::Param(ops::Param { arg, .. }) => arg.name.as_ref().ok_or_else(|| Error::InvalidGraph {
                    reason: format!("scalar PARAM in slot {} has no name", arg.slot),
                })?,
                other => return Err(Error::InvalidGraph { reason: format!("non-PARAM in ABI list: {other:?}") }),
            };
            var_names.push(name.clone());
        }

        // -- Build function parameters --
        let mut inner_params: Vec<String> = Vec::new();

        for param in &abi_params {
            let Op::Param(ops::Param { arg, .. }) = param.op() else {
                return Err(Error::InvalidGraph { reason: "non-PARAM in ABI list".into() });
            };
            let source_name = format!("%data{}", arg.slot);
            if arg.tensor_map.is_some() {
                // The descriptor stays in the parameter space: without
                // `nvvm.grid_constant` LLVM copies it to a local depot, whose
                // generic address TMA faults on.
                if !self.hooks.supports_tensor_map_params() {
                    return Err(Error::UnsupportedTensorMapParam { slot: arg.slot, target: self.hooks.target_name() });
                }
                inner_params.push(format!(
                    "ptr byval([{} x i8]) align {} \"nvvm.grid_constant\" {source_name}",
                    svod_ir::TensorMap::BYTES,
                    svod_ir::TensorMap::ALIGN
                ));
            } else if arg.addrspace.is_some() {
                let readonly = if arg.readonly { " readonly" } else { "" };
                let align = self.hooks.param_align();
                inner_params.push(format!("ptr noalias{readonly} align {align} {source_name}"));
            } else {
                inner_params.push(format!("{} {source_name}", ldt(&param.dtype())));
            }
            ctx.register(param.id, source_name);
        }

        // -- Build function body --
        kernel.push("".to_string());
        self.hooks.prepare_body(&abi_params, &nodes, &mut ctx, &mut kernel);

        for node in &nodes {
            if matches!(node.op(), Op::Noop | Op::Group(..)) {
                ctx.register(node.id, String::new());
                continue;
            }
            if let Some(intrinsic) = foreign_intrinsic(node, self.hooks.as_ref()) {
                return Err(Error::ForeignIntrinsic { intrinsic, target: self.hooks.target_name() });
            }
            let first_line = kernel.len();
            self.hooks.render_uop(node, &mut ctx, &mut kernel);
            if let Some(err) = ctx.take_error() {
                return Err(err);
            }
            if let Some(&at) = self.locations.as_ref().and_then(|(l, _)| l.get(&node.id)) {
                located.push((first_line..kernel.len(), at));
            }
            operations.push(RenderedOperation {
                uop_id: node.id,
                op: node.op().as_ref().to_string(),
                source_ids: node.op().sources().iter().map(|source| source.id).collect(),
                result: ctx.try_get(node).map(str::to_string),
                lines: kernel[first_line..].to_vec(),
            });
        }

        self.hooks.postprocess_kernel(&mut kernel);

        if !ctx.open_ranges().is_empty() {
            return Err(Error::InvalidGraph { reason: format!("unclosed LLVM ranges: {:?}", ctx.open_ranges()) });
        }

        kernel.push("  ret void".to_string());

        let abi = self.hooks.calling_convention();
        let mut attrs = self.hooks.function_attributes(&nodes);
        for attr in ctx.fn_attrs() {
            if !attrs.contains(attr.as_str()) {
                if !attrs.is_empty() {
                    attrs.push(' ');
                }
                attrs.push_str(attr);
            }
        }
        if !ctx.target_features().is_empty() {
            let joined = ctx.target_features().join(",");
            if let Some(pos) = attrs.find("\"target-features\"=\"") {
                let start = pos + "\"target-features\"=\"".len();
                if let Some(end_rel) = attrs[start..].find('"') {
                    let existing = attrs[start..start + end_rel].to_string();
                    let mut merged: Vec<&str> = existing.split(',').filter(|s| !s.is_empty()).collect();
                    for feat in ctx.target_features() {
                        if !merged.contains(&feat.as_str()) {
                            merged.push(feat.as_str());
                        }
                    }
                    attrs.replace_range(start..start + end_rel, &merged.join(","));
                }
            } else {
                if !attrs.is_empty() {
                    attrs.push(' ');
                }
                attrs.push_str(&format!("\"target-features\"=\"{joined}\""));
            }
        }

        // Module-level prefix:
        //   1. generic + target intrinsic declarations
        //   2. optional target-specific helper block (e.g. AMD fp8 helpers)
        //   3. addrspace(3) globals / dynamic shared declarations from ctx
        let mut module_blocks: Vec<String> = Vec::new();
        module_blocks.push(generate_intrinsic_declarations(&kernel, self.hooks.as_ref()));
        if let Some(helper) = self.hooks.extra_module_prefix(&nodes) {
            module_blocks.push(helper);
        }
        if !ctx.module_prefix().is_empty() {
            module_blocks.push(ctx.module_prefix().join("\n"));
        }

        // A `declare` can originate from both the auto-scan and a hoisted
        // CUSTOM body line; LLVM forbids redefining a function, so keep only
        // the first occurrence of each identical declaration.
        let module_prefix = dedup_declares(module_blocks.join("\n\n"));
        let loop_metadata = ctx.loop_metadata();
        let debug = self.locations.as_ref().map(|(_, listing)| {
            let mut debug = DebugInfo::new(loop_metadata.len());
            for (lines, at) in located {
                let id = debug.location(at);
                kernel[lines].iter_mut().for_each(|line| *line = attach_location(line, id));
            }
            (debug, listing)
        });

        let target_triple_line = self.hooks.target_header();

        let (subprogram, debug_metadata) = match debug {
            Some((debug, listing)) => (format!(" !dbg !{}", debug.subprogram()), debug.metadata(kernel_name, listing)),
            None => (String::new(), String::new()),
        };
        let ir = format!(
            r#"; ModuleID = '{kernel_name}'
source_filename = "{kernel_name}"
{target_triple_line}
{module_prefix}

define {abi} @{kernel_name}({inner_params}) #0{subprogram} {{
entry:
{inner_body}
}}

attributes #0 = {{ {attrs} }}
{loop_metadata}{debug_metadata}"#,
            module_prefix = module_prefix,
            inner_params = inner_params.join(", "),
            inner_body = kernel.join("\n"),
            loop_metadata = loop_metadata.iter().map(|line| format!("{line}\n")).collect::<String>(),
        );

        tracing::trace!(generated_code = ir, "llvm codegen: final generated code");

        let mut result = RenderedKernel::new(ir, kernel_name.to_string());
        result.buffer_args = buffer_args;
        result.var_names = var_names;
        result.abi = abi_params
            .iter()
            .map(|param| {
                svod_device::device::AbiParamDescriptor::from_param(param)
                    .map_err(|error| Error::InvalidGraph { reason: error.to_string() })
            })
            .collect::<Result<Vec<_>>>()?;
        result.operations = operations;

        Ok(result)
    }

    fn backend_name(&self) -> &str {
        self.hooks.backend_name()
    }

    fn decompositor(&self) -> Option<TypedPatternMatcher<()>> {
        None
    }

    fn target_arch(&self) -> Option<String> {
        self.hooks.target_arch()
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        self.hooks.optimizer_spec()
    }
}

/// Whether `line` of a function body is an instruction by LLVM's grammar:
/// neither blank, nor a comment, nor a block label (a name and a colon, no
/// space, as every label the renderer writes). Only an instruction takes a
/// `!dbg` attachment.
pub(crate) fn is_instruction(line: &str) -> bool {
    let t = line.trim();
    let label = t.strip_suffix(':').is_some_and(|name| {
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-$._".contains(&b))
    });
    !(t.is_empty() || t.starts_with(';') || label)
}

/// `line` (several, from a custom body) with location `!{id}` attached to
/// each instruction.
fn attach_location(line: &str, id: usize) -> String {
    let located: Vec<String> =
        line.split('\n').map(|l| if is_instruction(l) { format!("{l}, !dbg !{id}") } else { l.to_string() }).collect();
    located.join("\n")
}

/// The debug metadata of a located render, numbered on from the renderer's
/// own nodes (its loop metadata, `!0` up), whose count is known once the
/// body is rendered, so neither can reach the other's ids: the compile
/// unit, `kernel.tk`, the subprogram, its type and the two module flags,
/// then one `!DILocation` per line and column, in order of first use.
struct DebugInfo {
    first: usize,
    locations: HashMap<Location, usize>,
}

impl DebugInfo {
    /// The nodes before the locations.
    const UNIT: usize = 6;

    fn new(first: usize) -> Self {
        Self { first, locations: HashMap::new() }
    }

    fn subprogram(&self) -> usize {
        self.first + 2
    }

    /// The id of the node locating `at`.
    fn location(&mut self, at: Location) -> usize {
        let next = self.first + Self::UNIT + self.locations.len();
        *self.locations.entry(at).or_insert(next)
    }

    /// The nodes: `listing` as `kernel.tk`'s source, the file named alone,
    /// with no directory, so the text is the same wherever it is rendered.
    fn metadata(&self, kernel_name: &str, listing: &str) -> String {
        use std::fmt::Write;
        let [cu, file, sp, ty, dwarf, version] = std::array::from_fn(|i| self.first + i);
        let mut out = format!(
            "!llvm.dbg.cu = !{{!{cu}}}\n\
             !llvm.module.flags = !{{!{dwarf}, !{version}}}\n\
             !{cu} = distinct !DICompileUnit(language: DW_LANG_C99, file: !{file}, producer: \"svod\", \
             isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)\n\
             !{file} = !DIFile(filename: \"kernel.tk\", directory: \"\", source: \"{source}\")\n\
             !{sp} = distinct !DISubprogram(name: \"{kernel_name}\", scope: !{file}, file: !{file}, line: 1, \
             type: !{ty}, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !{cu})\n\
             !{ty} = !DISubroutineType(types: !{{}})\n\
             !{dwarf} = !{{i32 7, !\"Dwarf Version\", i32 5}}\n\
             !{version} = !{{i32 2, !\"Debug Info Version\", i32 3}}\n",
            source = metadata_string(listing),
        );
        let mut nodes: Vec<(&Location, &usize)> = self.locations.iter().collect();
        nodes.sort_unstable_by_key(|&(_, id)| *id);
        for (at, id) in nodes {
            let _ = writeln!(out, "!{id} = !DILocation(line: {}, column: {}, scope: !{sp})", at.line, at.column);
        }
        out
    }
}

/// `text` as an LLVM string literal's contents: printable ASCII as is, every
/// other byte, `"` and `\` as `\XX`.
fn metadata_string(text: &str) -> String {
    use std::fmt::Write;
    text.bytes().fold(String::with_capacity(text.len()), |mut out, b| {
        match b {
            b' '..=b'~' if b != b'"' && b != b'\\' => out.push(b as char),
            _ => write!(out, "\\{b:02X}").expect("a string takes writes"),
        }
        out
    })
}

/// The first `@llvm.*` reference in a CUSTOM body that `hooks` cannot lower.
/// The typed builders (NVPTX, tk's gfx9 `asm`) are target-specific; on the
/// wrong target clang emits the name as an extern call that only the device
/// assembler rejects.
fn foreign_intrinsic(node: &Arc<UOp>, hooks: &dyn LlvmTargetHooks) -> Option<String> {
    let code = match node.op() {
        Op::Custom(ops::Custom { code, .. }) | Op::CustomI(ops::CustomI { code, .. }) => code,
        _ => return None,
    };
    code.match_indices("@llvm.")
        .map(|(at, _)| code[at + 1..].split(|c: char| c.is_whitespace() || c == '(').next().unwrap_or_default())
        .find(|name| hooks.is_foreign_intrinsic(name))
        .map(str::to_string)
}

fn mangle_type(llvm_type: &str) -> String {
    match llvm_type {
        "float" => "f32".to_string(),
        "double" => "f64".to_string(),
        "half" => "f16".to_string(),
        "bfloat" => "bf16".to_string(),
        "i8" => "i8".to_string(),
        "i16" => "i16".to_string(),
        "i32" => "i32".to_string(),
        "i64" => "i64".to_string(),
        _ if llvm_type.starts_with('<') && llvm_type.ends_with('>') => {
            let inner = &llvm_type[1..llvm_type.len() - 1];
            let parts: Vec<&str> = inner.split(" x ").collect();
            if parts.len() == 2 {
                let count = parts[0].trim();
                let base = mangle_type(parts[1].trim());
                format!("v{count}{base}")
            } else {
                llvm_type.to_string()
            }
        }
        _ => llvm_type.to_string(),
    }
}

/// Remove duplicate `declare ...` lines from an assembled module prefix,
/// keeping the first occurrence per **function name** (the `@name` token). Two
/// declares for the same intrinsic with different signatures — e.g. a wave64
/// and a wave32 `@llvm.amdgcn.wmma.*` call in the same kernel — are treated as
/// duplicates so the second is dropped, avoiding clang's "invalid redefinition"
/// error. Non-`declare` lines pass through unchanged.
fn dedup_declares(prefix: String) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<&str> = Vec::new();
    for line in prefix.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("declare ") {
            // Extract the function name: the token between `@` and `(`.
            let key = trimmed
                .find('@')
                .and_then(|at| trimmed[at + 1..].find('(').map(|p| &trimmed[at + 1..at + 1 + p]))
                .unwrap_or(trimmed);
            if !seen.insert(key.to_string()) {
                continue;
            }
        }
        out.push(line);
    }
    out.join("\n")
}

fn generate_intrinsic_declarations(kernel: &[String], hooks: &dyn LlvmTargetHooks) -> String {
    let mut decls = Vec::new();
    let kernel_str = kernel.join("\n");

    for intrinsic in &[
        "sqrt", "exp", "exp2", "log", "log2", "sin", "cos", "pow", "fabs", "floor", "ceil", "trunc", "round", "rint",
        "maxnum", "minnum", "fmuladd", "erf",
    ] {
        for llvm_type in &[
            "float",
            "double",
            "half",
            "bfloat",
            "<2 x float>",
            "<4 x float>",
            "<8 x float>",
            "<16 x float>",
            "<32 x float>",
            "<2 x double>",
            "<4 x double>",
            "<8 x double>",
            "<2 x half>",
            "<4 x half>",
            "<8 x half>",
            "<16 x half>",
            "<32 x half>",
            "<2 x bfloat>",
            "<4 x bfloat>",
            "<8 x bfloat>",
            "<16 x bfloat>",
            "<32 x bfloat>",
        ] {
            let mangled = mangle_type(llvm_type);
            let pattern = format!("@llvm.{intrinsic}.{mangled}(");
            if kernel_str.contains(&pattern) {
                let decl = match *intrinsic {
                    "fmuladd" => format!(
                        "declare {llvm_type} @llvm.{intrinsic}.{mangled}({llvm_type}, {llvm_type}, {llvm_type})"
                    ),
                    "pow" | "maxnum" | "minnum" => {
                        format!("declare {llvm_type} @llvm.{intrinsic}.{mangled}({llvm_type}, {llvm_type})")
                    }
                    _ => format!("declare {llvm_type} @llvm.{intrinsic}.{mangled}({llvm_type})"),
                };
                decls.push(decl);
            }
        }
    }

    for llvm_type in &[
        "i8", "i16", "i32", "i64", "<2 x i8>", "<4 x i8>", "<8 x i8>", "<16 x i8>", "<32 x i8>", "<64 x i8>",
        "<2 x i16>", "<4 x i16>", "<8 x i16>", "<16 x i16>", "<32 x i16>", "<2 x i32>", "<4 x i32>", "<8 x i32>",
        "<16 x i32>", "<2 x i64>", "<4 x i64>", "<8 x i64>",
    ] {
        let mangled = mangle_type(llvm_type);
        let pattern = format!("@llvm.abs.{mangled}(");
        if kernel_str.contains(&pattern) {
            decls.push(format!("declare {llvm_type} @llvm.abs.{mangled}({llvm_type}, i1)"));
        }
    }

    hooks.target_intrinsic_declarations(kernel, &kernel_str, &mut decls);

    decls.join("\n")
}

pub fn render(uop: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
    let renderer = LlvmTextRenderer::new();
    renderer.render(uop, name)
}

#[cfg(test)]
#[path = "../../test/unit/llvm_text.rs"]
pub(crate) mod tests;
