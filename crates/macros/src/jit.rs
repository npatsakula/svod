use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Error, Expr, Generics, Ident, LitInt, Result, Token, Type, braced, bracketed,
    parse::{Parse, ParseStream},
    token::{Brace, Comma, Paren},
};

pub(crate) struct JitWrapper {
    name: Ident,
    /// Optional wrapper generics (`RnntBlockJit<const W: usize>`): declared on
    /// the struct and its impl, and in scope inside `build`, so one wrapper can
    /// be instantiated at several compile-time shapes.
    generics: Generics,
    model_ty: Type,
    /// Host-written inputs, in `prepare` order. A bare `name: Tensor` line at
    /// the top level and an `inputs { .. }` entry produce the same slot.
    inputs: Vec<Slot>,
    /// Inputs that are also outputs: the build tuple carries a new value for
    /// each, and the macro assigns it back into the input's own storage.
    state: Vec<Slot>,
    /// Declared outputs. Empty (with no `state`) = the classic single-output
    /// form where `build` returns one `Tensor`.
    outputs: Vec<Slot>,
    vars: Vec<VarDecl>,
    /// Index into `vars` of the `batch_var` declaration, if any.
    batch_var: Option<usize>,
    build_args: Vec<Ident>,
    build_body: TokenStream,
}

/// One declared slot: a single `Tensor`, or `[Tensor; N]` — N buffers behind
/// one name, indexed by the generated accessors.
struct Slot {
    name: Ident,
    count: Option<usize>,
    /// `#[unbatched]`: opt out of the `batch_var` dim-0 shrink.
    unbatched: bool,
}

impl Slot {
    fn leaves(&self) -> usize {
        self.count.unwrap_or(1)
    }

    /// Unique identifier for leaf `i`; the bare name for a scalar slot.
    fn leaf(&self, i: usize) -> Ident {
        match self.count {
            Some(_) => format_ident!("{}_{}", self.name, i),
            None => self.name.clone(),
        }
    }

    fn label(&self, i: usize) -> String {
        match self.count {
            Some(_) => format!("{}[{i}]", self.name),
            None => self.name.to_string(),
        }
    }

    /// The `InputSpec` parameter type this slot contributes to `prepare`.
    fn spec_ty(&self, jit: &TokenStream) -> TokenStream {
        match self.count {
            Some(n) => quote! { [#jit::InputSpec; #n] },
            None => quote! { #jit::InputSpec },
        }
    }

    /// Local holding leaf `i`'s `InputSpec` inside `prepare_with_config`.
    fn spec_local(&self, i: usize) -> Ident {
        match self.count {
            Some(_) => format_ident!("__jit_spec_{}_{}", self.name, i),
            None => self.name.clone(),
        }
    }
}

#[cfg(test)]
mod test;

struct VarDecl {
    name: Ident,
    min: Expr,
    max: Expr,
}

fn parse_bounds(input: ParseStream) -> Result<(Expr, Expr)> {
    let bounds;
    syn::parenthesized!(bounds in input);
    let min: Expr = bounds.parse()?;
    bounds.parse::<Comma>()?;
    let max: Expr = bounds.parse()?;
    if !bounds.is_empty() {
        return Err(Error::new(bounds.span(), "expected bounds as (min, max)"));
    }
    Ok((min, max))
}

/// The `: Tensor` / `: [Tensor; N]` tail of a slot declaration. The element
/// type is informational — the macro allocates from the `InputSpec`.
fn parse_slot_tail(input: ParseStream, name: Ident, unbatched: bool) -> Result<Slot> {
    let mut count = None;
    if input.peek(Token![:]) {
        input.parse::<Token![:]>()?;
        if input.peek(syn::token::Bracket) {
            let elem;
            bracketed!(elem in input);
            let _: Type = elem.parse()?;
            elem.parse::<Token![;]>()?;
            let len: LitInt = elem.parse()?;
            let n = len.base10_parse::<usize>()?;
            if n == 0 {
                return Err(Error::new(len.span(), "array slot length must be greater than zero"));
            }
            count = Some(n);
        } else {
            let _: Type = input.parse()?;
        }
    }
    Ok(Slot { name, count, unbatched })
}

fn parse_slot(input: ParseStream) -> Result<Slot> {
    let mut unbatched = false;
    for attr in input.call(Attribute::parse_outer)? {
        if attr.path().is_ident("unbatched") {
            unbatched = true;
        } else {
            return Err(Error::new_spanned(attr, "unknown attribute; expected `#[unbatched]`"));
        }
    }
    let name: Ident = input.parse()?;
    parse_slot_tail(input, name, unbatched)
}

fn parse_slots(block: ParseStream) -> Result<Vec<Slot>> {
    let mut slots = Vec::new();
    while !block.is_empty() {
        slots.push(parse_slot(block)?);
        if block.peek(Comma) {
            block.parse::<Comma>()?;
        }
    }
    Ok(slots)
}

impl Parse for JitWrapper {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        let generics: Generics = input.parse()?;
        let content;
        syn::parenthesized!(content in input);
        let model_ty: Type = content.parse()?;

        let body;
        braced!(body in input);

        let mut inputs = Vec::new();
        let mut state = Vec::new();
        let mut outputs = Vec::new();
        let mut vars = Vec::new();
        let mut batch_var = None;
        let mut build_args = Vec::new();
        let mut build_body = None;

        // Every clause keyword is recognized only in its own shape, so a bare
        // input named `state`/`inputs`/`outputs` keeps parsing as an input.
        while !body.is_empty() {
            let first: Ident = body.parse()?;

            if first == "build" && body.peek(Paren) {
                let args;
                syn::parenthesized!(args in body);
                build_args = args.parse_terminated(Ident::parse, Comma)?.into_iter().collect();

                let block;
                braced!(block in body);
                build_body = Some(block.parse()?);
                continue;
            } else if first == "inputs" && body.peek(Brace) {
                let block;
                braced!(block in body);
                inputs.extend(parse_slots(&block)?);
            } else if first == "state" && body.peek(Brace) {
                let block;
                braced!(block in body);
                state.extend(parse_slots(&block)?);
            } else if first == "outputs" && body.peek(Brace) {
                let block;
                braced!(block in body);
                let parsed = parse_slots(&block)?;
                if parsed.is_empty() {
                    return Err(Error::new(first.span(), "an `outputs { .. }` block must declare at least one output"));
                }
                outputs.extend(parsed);
            } else if first == "vars" && body.peek(Brace) {
                let block;
                braced!(block in body);
                while !block.is_empty() {
                    let name: Ident = block.parse()?;
                    block.parse::<Token![:]>()?;
                    let (min, max) = parse_bounds(&block)?;
                    vars.push(VarDecl { name, min, max });
                    if block.peek(Comma) {
                        block.parse::<Comma>()?;
                    }
                }
            } else if first == "batch_var" && body.peek(Ident) {
                if batch_var.is_some() {
                    return Err(Error::new(first.span(), "duplicate `batch_var` declaration"));
                }
                let name: Ident = body.parse()?;
                body.parse::<Token![:]>()?;
                let (min, max) = parse_bounds(&body)?;
                batch_var = Some(vars.len());
                vars.push(VarDecl { name, min, max });
            } else {
                inputs.push(parse_slot_tail(&body, first, false)?);
            }

            // Every clause may be followed by a separating comma.
            if body.peek(Comma) {
                body.parse::<Comma>()?;
            }
        }

        let build_body = build_body.ok_or_else(|| Error::new(name.span(), "missing `build(...) { ... }` block"))?;

        Ok(JitWrapper { name, generics, model_ty, inputs, state, outputs, vars, batch_var, build_args, build_body })
    }
}

/// Fixed method names the generated impl always contains; a declared output
/// with one of these names would emit a duplicate definition.
const GENERATED_METHODS: &[&str] = &[
    "builder",
    "prepare",
    "prepare_with_config",
    "replicate",
    "reset",
    "output",
    "buffers",
    "output_buffers",
    "input_buffer_ids",
    "prepared_kernels",
    "execute",
    "execute_bound",
    "execute_profiled",
    "execute_profiled_static",
    "execute_with_vars",
    "execute_with_vars_profiled",
];

/// A single tensor behind a slot: what the generated code actually tracks.
struct Leaf {
    /// Unique local/field-name stem.
    ident: Ident,
    /// Human-readable slot name for error messages.
    label: String,
    /// The `InputSpec` local this leaf is allocated from (plan inputs only).
    spec: Ident,
    is_state: bool,
    batched: bool,
}

fn flatten(slots: &[Slot], is_state: bool, batched_default: bool) -> Vec<Leaf> {
    slots
        .iter()
        .flat_map(|slot| {
            (0..slot.leaves()).map(move |i| Leaf {
                ident: slot.leaf(i),
                label: slot.label(i),
                spec: slot.spec_local(i),
                is_state,
                batched: batched_default && !is_state && !slot.unbatched,
            })
        })
        .collect()
}

pub(crate) fn generate(jit: JitWrapper) -> Result<TokenStream> {
    use std::collections::HashMap;

    let tensor = quote! { ::svod_tensor };
    let jit_path = quote! { ::svod_tensor::jit };
    let rt = quote! { ::svod_tensor::jit::rt };

    let name = &jit.name;
    let (impl_generics, ty_generics, where_clause) = jit.generics.split_for_impl();
    let model_ty = &jit.model_ty;
    let builder_name = format_ident!("{}Builder", name);
    let name_str = name.to_string();

    // ---- validation ------------------------------------------------------
    let mut declared: HashMap<String, &'static str> = HashMap::new();
    for (slots, kind) in [(&jit.inputs, "input"), (&jit.state, "state slot"), (&jit.outputs, "output")] {
        for slot in slots {
            if let Some(prev) = declared.insert(slot.name.to_string(), kind) {
                return Err(Error::new(slot.name.span(), format!("name already declared as an {prev}")));
            }
        }
    }
    for var in &jit.vars {
        if let Some(prev) = declared.insert(var.name.to_string(), "variable") {
            return Err(Error::new(var.name.span(), format!("variable name already declared as an {prev}")));
        }
    }
    // Array slots expand to `name_0`, `name_1`, … locals and fields.
    for slot in jit.inputs.iter().chain(&jit.state).chain(&jit.outputs).filter(|s| s.count.is_some()) {
        for i in 0..slot.leaves() {
            if declared.contains_key(&slot.leaf(i).to_string()) {
                return Err(Error::new(
                    slot.name.span(),
                    format!("array slot expands to `{}`, which is already declared", slot.leaf(i)),
                ));
            }
        }
    }
    for out in &jit.outputs {
        if GENERATED_METHODS.contains(&out.name.to_string().as_str()) {
            return Err(Error::new(out.name.span(), "output name collides with a generated method"));
        }
    }
    for slot in jit.state.iter().chain(&jit.outputs) {
        if slot.unbatched {
            return Err(Error::new(slot.name.span(), "`#[unbatched]` applies to inputs only"));
        }
    }
    if jit.batch_var.is_none() && jit.inputs.iter().any(|s| s.unbatched) {
        return Err(Error::new(
            jit.inputs.iter().find(|s| s.unbatched).expect("checked").name.span(),
            "`#[unbatched]` requires a `batch_var` declaration",
        ));
    }
    if !jit.state.is_empty() && jit.outputs.is_empty() {
        return Err(Error::new(
            jit.state[0].name.span(),
            "a `state { .. }` block requires an `outputs { .. }` block: the build tuple is \
             (declared outputs.., state values..)",
        ));
    }
    for arg in &jit.build_args {
        let key = arg.to_string();
        if !matches!(declared.get(&key), Some(&"input") | Some(&"state slot") | Some(&"variable")) {
            return Err(Error::new(arg.span(), "build arg must match an input, a state slot or a declared variable"));
        }
    }

    // ---- flattened views -------------------------------------------------
    let batched = jit.batch_var.is_some();
    let input_leaves = flatten(&jit.inputs, false, batched);
    let state_leaves = flatten(&jit.state, true, batched);
    let out_leaves = flatten(&jit.outputs, false, false);
    // Inputs and state slots are both host-written plan inputs: allocated,
    // identity-checked, declared and replicated the same way.
    let plan_inputs: Vec<&Leaf> = input_leaves.iter().chain(&state_leaves).collect();
    let n_declared_outputs = out_leaves.len();
    let n_plan_outputs = n_declared_outputs + state_leaves.len();
    let multi_output = n_plan_outputs > 0;

    let idx_field = |leaf: &Leaf| format_ident!("{}_idx", leaf.ident);
    let buf_field = |leaf: &Leaf| format_ident!("{}_buffer_id", leaf.ident);
    let realized = |leaf: &Leaf| format_ident!("__jit_input_{}", leaf.ident);

    let idx_fields: Vec<Ident> = plan_inputs.iter().map(|l| idx_field(l)).collect();
    let buf_fields: Vec<Ident> = plan_inputs.iter().map(|l| buf_field(l)).collect();

    let var_names: Vec<&Ident> = jit.vars.iter().map(|v| &v.name).collect();
    let var_fields: Vec<Ident> = jit.vars.iter().map(|v| format_ident!("__var_{}", v.name)).collect();
    let n_vars = jit.vars.len();

    // ---- construction ----------------------------------------------------
    let var_inits = jit.vars.iter().zip(&var_fields).map(|(var, field)| {
        let (min, max) = (&var.min, &var.max);
        quote! {
            let #field: (i128, i128) = ((#min) as i128, (#max) as i128);
        }
    });

    // Per variable: override the upper bound, the lower bound, pin both, or
    // supply a pre-validated `VarBounds`. Validation runs at `prepare` time
    // and returns `JitError::InvalidVarBounds` instead of panicking.
    let with_var_bound_methods = jit.vars.iter().zip(&var_fields).flat_map(|(var, field)| {
        let var_name = &var.name;
        let (max_setter, min_setter, fixed_setter, bounds_setter) = (
            format_ident!("with_{}_bound", var_name),
            format_ident!("with_{}_min_bound", var_name),
            format_ident!("with_{}_fixed", var_name),
            format_ident!("with_{}_bounds", var_name),
        );
        let max_doc = format!("Override the upper bound for `{var_name}`.");
        let min_doc = format!("Override the lower bound for `{var_name}`.");
        let fixed_doc = format!("Pin both bounds for `{var_name}` to one value, making it a JIT-time constant.");
        let bounds_doc = format!("Override both bounds for `{var_name}` using a validated `VarBounds`.");
        [
            quote! {
                #[doc = #max_doc]
                pub fn #max_setter(mut self, max: ::std::num::NonZeroUsize) -> Self {
                    self.#field.1 = max.get() as i128;
                    self
                }
            },
            quote! {
                #[doc = #min_doc]
                pub fn #min_setter(mut self, min: ::std::num::NonZeroUsize) -> Self {
                    self.#field.0 = min.get() as i128;
                    self
                }
            },
            quote! {
                #[doc = #fixed_doc]
                pub fn #fixed_setter(mut self, value: ::std::num::NonZeroUsize) -> Self {
                    let v = value.get() as i128;
                    self.#field = (v, v);
                    self
                }
            },
            quote! {
                #[doc = #bounds_doc]
                pub fn #bounds_setter(mut self, bounds: #jit_path::VarBounds) -> Self {
                    self.#field = (bounds.min().get() as i128, bounds.max().get() as i128);
                    self
                }
            },
        ]
    });

    // ---- prepare body ----------------------------------------------------
    let prepare_params: Vec<TokenStream> = jit
        .inputs
        .iter()
        .chain(&jit.state)
        .map(|slot| {
            let (slot_name, ty) = (&slot.name, slot.spec_ty(&jit_path));
            quote! { #slot_name: #ty }
        })
        .collect();
    let prepare_args: Vec<&Ident> = jit.inputs.iter().chain(&jit.state).map(|s| &s.name).collect();

    // Array slots arrive as one `[InputSpec; N]`; split it into per-leaf specs.
    let spec_destructure = jit.inputs.iter().chain(&jit.state).filter(|s| s.count.is_some()).map(|slot| {
        let slot_name = &slot.name;
        let locals: Vec<Ident> = (0..slot.leaves()).map(|i| slot.spec_local(i)).collect();
        quote! { let [#(#locals),*] = #slot_name; }
    });

    // Placeholder inputs are allocated directly (`from_bytes_shaped_spec`
    // mints a unique-slot BUFFER UOp) rather than realized from
    // `Tensor::zeros`: a zeros graph is pure and hash-consed, so every
    // same-shape placeholder in the process would share ONE UOp identity —
    // and a concurrent prepare's `apply_map_to_tensors` could then rebind
    // this JIT's input to a foreign buffer. Per-tensor identity closes that
    // race at the source. Trade-off (accepted): allocation resolves through
    // the global device registry and panics on allocator failure, bypassing
    // `PrepareConfig`'s resolver.
    let input_realizations = plan_inputs.iter().map(|leaf| {
        let (local, spec) = (realized(leaf), &leaf.spec);
        // State lives on the device across executes; the host reaches it only
        // through `reset`/`copyin`, never through a mapping.
        let cpu_access = if leaf.is_state {
            quote! { false }
        } else {
            quote! { !#spec.device_local }
        };
        quote! {
            let #local = {
                let numel: usize = #spec.shape.iter().product();
                #tensor::Tensor::from_bytes_shaped_spec(
                    &vec![0u8; numel * #spec.dtype.bytes()],
                    &#spec.shape,
                    #spec.dtype.clone(),
                    #tensor::default_device::default_device(),
                    #rt::BufferSpec { cpu_access: #cpu_access, ..Default::default() },
                )
            };
        }
    });

    let ast_id_local = |leaf: &Leaf| format_ident!("{}_ast_id", leaf.ident);
    let buffer_id_extractions = plan_inputs.iter().map(|leaf| {
        let (local, buf, ast, label) = (realized(leaf), buf_field(leaf), ast_id_local(leaf), &leaf.label);
        quote! {
            let #buf = #local
                .buffer()
                .ok_or_else(|| #jit_path::JitError::InputBufferNotFound { name: ::std::string::String::from(#label) })?
                .id();
            let #ast = #local.uop().id;
        }
    });

    // Inputs must not share a buffer: the plan would collapse them into one
    // slot. State slots are inputs here too — the check never compares against
    // an OUTPUT, which for state deliberately IS the input's storage.
    let duplicate_input_checks = plan_inputs.iter().enumerate().flat_map(|(i, left)| {
        let (left_label, left_buf, jit_path) = (left.label.clone(), buf_field(left), jit_path.clone());
        plan_inputs.iter().skip(i + 1).map(move |right| {
            let (right_label, right_buf) = (&right.label, buf_field(right));
            let (left_label, left_buf) = (left_label.clone(), left_buf.clone());
            quote! {
                if #left_buf == #right_buf {
                    return Err(#jit_path::JitError::DuplicateInputBuffer {
                        name: #right_label,
                        duplicate_of: #left_label,
                        buffer_id: #right_buf,
                    });
                }
            }
        })
    });

    let prepare_var_bindings = jit.vars.iter().zip(&var_fields).map(|(var, field)| {
        let var_name = &var.name;
        quote! {
            let (__min, __max) = #jit_path::validate_var_bounds(stringify!(#var_name), self.#field.0, self.#field.1)?;
            let #var_name = #tensor::Variable::new(stringify!(#var_name), __min, __max).bind(__max)?;
        }
    });

    // `batch_var b` shrinks every batched input's dim 0 to `b` after
    // realization: the buffers stay allocated at the maximum, the graph sees
    // the live extent. State is never shrunk — it is carried whole.
    let batch_ident = jit.batch_var.map(|i| var_names[i]);
    let arg_local = |ident: &Ident| format_ident!("__jit_arg_{ident}");
    let input_arg_bindings = input_leaves.iter().chain(&state_leaves).map(|leaf| {
        let (local, arg) = (realized(leaf), arg_local(&leaf.ident));
        match (leaf.batched, batch_ident) {
            (true, Some(b)) => {
                let shrunk = format_ident!("__jit_shrunk_{}", leaf.ident);
                quote! {
                    let #shrunk = #jit_path::shrink_batch(&#local, &#b)?;
                    let #arg: &#tensor::Tensor = &#shrunk;
                }
            }
            _ => quote! { let #arg: &#tensor::Tensor = &#local; },
        }
    });
    // Bind each slot to the name the build closure uses: `&Tensor` for a
    // scalar slot, `[&Tensor; N]` for an array slot.
    let build_slot_bindings = jit.inputs.iter().chain(&jit.state).map(|slot| {
        let slot_name = &slot.name;
        let args: Vec<Ident> = (0..slot.leaves()).map(|i| arg_local(&slot.leaf(i))).collect();
        match slot.count {
            Some(n) => quote! { let #slot_name: [&#tensor::Tensor; #n] = [#(#args),*]; },
            None => {
                let arg = &args[0];
                quote! { let #slot_name = #arg; }
            }
        }
    });

    // The build closure runs once, at capture, on the caller's thread, so it
    // inherits the caller's origin scope; the wrapper's name roots every kernel
    // the plan ends up owning.
    let build_args = &jit.build_args;
    let build_body = &jit.build_body;
    // Variables are cloned into the closure: the wrapper still needs them
    // afterwards for the captured output shapes and the recorded bindings.
    let build_arg_sources: Vec<TokenStream> = build_args
        .iter()
        .map(|arg| {
            if var_names.contains(&arg) {
                quote! { #arg.clone() }
            } else {
                quote! { #arg }
            }
        })
        .collect();
    let build_closure = quote! {
        (|| {
            let __jit_origin = #rt::OriginScope::label(#name_str);
            let model: &#model_ty = &self.model;
            let (#(#build_args),*) = (#(#build_arg_sources),*);
            #build_body
        })()
    };

    let out_leaf_idents: Vec<&Ident> = out_leaves.iter().map(|l| &l.ident).collect();
    // Flattened once: a nested repetition inside the capture list would make
    // `quote!` bind `var_names` at the wrong level.
    let var_refs = quote! { &[#(&#var_names),*] };
    let state_value = |slot: &Slot| format_ident!("__jit_state_value_{}", slot.name);
    let state_new = |ident: &Ident| format_ident!("__jit_state_new_{ident}");
    let state_out = |ident: &Ident| format_ident!("__jit_state_out_{ident}");

    // Destructure the build tuple: declared outputs first, then one value per
    // state slot. Array slots arrive as one `[Tensor; N]` and are split here.
    let build_and_compile = if multi_output {
        let out_slot_names: Vec<&Ident> = jit.outputs.iter().map(|s| &s.name).collect();
        let state_values: Vec<Ident> = jit.state.iter().map(state_value).collect();
        let out_destructure = jit.outputs.iter().filter(|s| s.count.is_some()).map(|slot| {
            let slot_name = &slot.name;
            let leaves: Vec<Ident> = (0..slot.leaves()).map(|i| slot.leaf(i)).collect();
            quote! { let [#(#leaves),*] = #slot_name; }
        });
        let state_destructure = jit.state.iter().map(|slot| {
            let value = state_value(slot);
            let news: Vec<Ident> = (0..slot.leaves()).map(|i| state_new(&slot.leaf(i))).collect();
            match slot.count {
                Some(_) => quote! { let [#(#news),*] = #value; },
                None => {
                    let new = &news[0];
                    quote! { let #new = #value; }
                }
            }
        });
        // A state output is an in-place write into the input's own storage:
        // `AFTER(in_buf, STORE(in_buf, value))`. The plan stores the new value
        // where the next execute reads it, so state recycles on-device and the
        // host never copies output→input between executes.
        let state_assign_backs = state_leaves.iter().map(|leaf| {
            let (local, new, out) = (realized(leaf), state_new(&leaf.ident), state_out(&leaf.ident));
            quote! {
                let #out = {
                    let __jit_out = #tensor::Tensor::from_lazy(#local.uop());
                    __jit_out.try_assign(&#new)?;
                    __jit_out
                };
            }
        });
        let state_outs: Vec<Ident> = state_leaves.iter().map(|l| state_out(&l.ident)).collect();
        // The build tuple has one element per declared output slot and one per
        // state slot — and no tuple at all when there is exactly one of them.
        let bindings = if jit.outputs.len() + jit.state.len() == 1 {
            let single = match out_slot_names.first() {
                Some(out) => *out,
                None => &state_values[0],
            };
            quote! { let #single }
        } else {
            quote! { let (#(#out_slot_names,)* #(#state_values,)*) }
        };
        quote! {
            #bindings = #build_closure
                .map_err(|e| #jit_path::JitError::Build { source: Box::new(e) as _ })?;
            #(#out_destructure)*
            #(#state_destructure)*
            #(#state_assign_backs)*
            // Live output shapes, captured before `prepare_batch_with` rewrites
            // the tensors onto their plan buffers.
            let __jit_out_shapes: Vec<#jit_path::OutputShape> = vec![
                #(#jit_path::OutputShape::capture(&#out_leaf_idents, #var_refs)?,)*
            ];
            let __jit_outputs: [#tensor::Tensor; #n_plan_outputs] = [#(#out_leaf_idents,)* #(#state_outs,)*];
            let plan = #tensor::Tensor::prepare_batch_with(__jit_outputs.iter(), config)?;
            if plan.num_outputs() != #n_plan_outputs
                || !(0..#n_plan_outputs).all(|i| plan.output_buffer_at(i).is_some())
            {
                return Err(#jit_path::JitError::OutputCountMismatch {
                    declared: #n_plan_outputs,
                    actual: plan.num_outputs(),
                });
            }
        }
    } else {
        quote! {
            let output: #tensor::Tensor = #build_closure
                .map_err(|e| #jit_path::JitError::Build { source: Box::new(e) as _ })?;
            let __jit_out_shapes: Vec<#jit_path::OutputShape> = Vec::new();
            let plan = #tensor::Tensor::prepare_batch_with(std::iter::once(&output), config)?;
            if plan.num_outputs() != 1 || plan.output_buffer().is_none() {
                return Err(#jit_path::JitError::OutputCountMismatch {
                    declared: 1,
                    actual: plan.num_outputs(),
                });
            }
        }
    };

    // Eagerly resolve each input's plan buffer index at prepare time. A
    // missing input fails loud here (instead of at first accessor use), and
    // the stored plain `usize` survives replication, where buffer handle ids
    // are re-minted but indices are preserved.
    let index_resolution = plan_inputs.iter().map(|leaf| {
        let (idx, buf, ast, label) = (idx_field(leaf), buf_field(leaf), ast_id_local(leaf), &leaf.label);
        quote! {
            let #idx = plan
                .ast_to_buffer_map()
                .get(&#ast)
                .copied()
                .or_else(|| plan.buffers().iter().position(|b| b.id() == #buf))
                .ok_or(#jit_path::JitError::InputBufferNotFound { name: ::std::string::String::from(#label) })?;
        }
    });

    // Post-resolution identity checks: indices must be pairwise distinct and
    // must resolve back to the realized input buffers. This guards the uop
    // channel (`ast_to_buffer`) — the one cross-plan aliasing corrupts —
    // where the pre-plan `DuplicateInputBuffer` check only sees the local
    // buffer handles.
    let index_conflict_checks = plan_inputs.iter().enumerate().flat_map(|(i, left)| {
        let (left_label, left_idx, jit_path) = (left.label.clone(), idx_field(left), jit_path.clone());
        plan_inputs.iter().skip(i + 1).map(move |right| {
            let (right_label, right_idx, right_buf) = (&right.label, idx_field(right), buf_field(right));
            let (left_label, left_idx) = (left_label.clone(), left_idx.clone());
            quote! {
                if #left_idx == #right_idx {
                    return Err(#jit_path::JitError::DuplicateInputBuffer {
                        name: #right_label,
                        duplicate_of: #left_label,
                        buffer_id: #right_buf,
                    });
                }
            }
        })
    });
    let identity_checks = plan_inputs.iter().map(|leaf| {
        let (idx, buf, label) = (idx_field(leaf), buf_field(leaf), &leaf.label);
        quote! {
            {
                let resolved = plan.buffers()[#idx].id();
                if resolved != #buf {
                    return Err(#jit_path::JitError::InputAliased {
                        name: #label,
                        expected: #buf,
                        actual: resolved,
                    });
                }
            }
        }
    });

    // Declare each input on the plan: the plan's write analysis cannot see
    // host writes (`copyin`, the `copy_output_to_*` state recycling), and
    // `replicate` snapshot-forks declared inputs.
    let input_declarations = if plan_inputs.is_empty() {
        quote! {}
    } else {
        let declares = idx_fields.iter().map(|idx| {
            quote! { plan.declare_input(#idx).map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })?; }
        });
        quote! {
            let mut plan = plan;
            #(#declares)*
        }
    };

    // ---- prepared-plan API -----------------------------------------------
    let prepared_init = quote! {
        #name {
            plan,
            #(#idx_fields,)*
            #(#buf_fields,)*
            __jit_out_shapes,
            __jit_var_values: vec![#(#var_names.value(),)*],
            _marker: ::std::marker::PhantomData,
        }
    };

    // One `..._mut` per input/state slot (`(i)`-indexed for array slots) plus
    // a typed host write guard for host-visible inputs.
    let slot_index_arm = |slot: &Slot, leaf_ident: &dyn Fn(usize) -> Ident| -> TokenStream {
        match slot.count {
            Some(_) => {
                let n = slot.leaves();
                let arms = (0..n).map(|i| {
                    let field = leaf_ident(i);
                    quote! { #i => self.#field, }
                });
                let label = slot.name.to_string();
                quote! {
                    let __jit_idx = match index {
                        #(#arms)*
                        _ => return Err(#jit_path::JitError::SlotIndexOutOfRange { name: #label, index, len: #n }),
                    };
                }
            }
            None => {
                let field = leaf_ident(0);
                quote! { let __jit_idx = self.#field; }
            }
        }
    };

    let host_slots = || jit.inputs.iter().map(|s| (s, false)).chain(jit.state.iter().map(|s| (s, true)));
    let input_accessor_impls = host_slots().map(|(slot, is_state)| {
        let slot_name = &slot.name;
        let accessor = format_ident!("{}_mut", slot_name);
        let host_write = format_ident!("{}_host_write", slot_name);
        let resolve = slot_index_arm(slot, &|i| format_ident!("{}_idx", slot.leaf(i)));
        match slot.count {
            Some(_) => {
                let view = (!is_state).then(|| {
                    quote! {
                        pub fn #host_write<T: #rt::HasDType + Copy>(&mut self, index: usize) -> #jit_path::Result<#rt::HostWrite<'_, T>> {
                            #resolve
                            let buffer = self.plan.buffer_at_mut(__jit_idx).expect("verified at prepare");
                            #jit_path::host_write::<T>(buffer)
                        }
                    }
                });
                quote! {
                    pub fn #accessor(&mut self, index: usize) -> #jit_path::Result<&mut #rt::Buffer> {
                        #resolve
                        Ok(self.plan.buffer_at_mut(__jit_idx).expect("verified at prepare"))
                    }
                    #view
                }
            }
            None => {
                let view = (!is_state).then(|| {
                    quote! {
                        pub fn #host_write<T: #rt::HasDType + Copy>(&mut self) -> #jit_path::Result<#rt::HostWrite<'_, T>> {
                            #resolve
                            let buffer = self.plan.buffer_at_mut(__jit_idx).expect("verified at prepare");
                            #jit_path::host_write::<T>(buffer)
                        }
                    }
                });
                quote! {
                    pub fn #accessor(&mut self) -> &mut #rt::Buffer {
                        #resolve
                        self.plan.buffer_at_mut(__jit_idx).expect("verified at prepare")
                    }
                    #view
                }
            }
        }
    });

    // Per-input on-device copy helpers: copy a region of declared output
    // `out_pos` into the input's buffer with NO host round-trip (the plan owns
    // both buffers; the split borrow lives in the runtime).
    let copy_helper_impls = jit.inputs.iter().map(|slot| {
        let helper = format_ident!("copy_output_to_{}", slot.name);
        let params = if slot.count.is_some() {
            quote! { index: usize, }
        } else {
            quote! {}
        };
        let resolve = slot_index_arm(slot, &|i| format_ident!("{}_idx", slot.leaf(i)));
        quote! {
            pub fn #helper(
                &mut self,
                #params
                out_pos: usize,
                dst_off: usize,
                src_off: usize,
                len: usize,
            ) -> #jit_path::Result<()> {
                #resolve
                self.plan
                    .copy_output_region_to_buffer(out_pos, __jit_idx, dst_off, src_off, len)
                    .map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })
            }
        }
    });

    // One accessor group per declared output, backed by positional
    // `output_buffer_at(i)` (i = declared order = `prepare_batch_with` order).
    let mut out_pos = 0usize;
    let output_impls: Vec<TokenStream> = jit
        .outputs
        .iter()
        .map(|slot| {
            let base = out_pos;
            out_pos += slot.leaves();
            let slot_name = &slot.name;
            let shape_fn = format_ident!("{}_shape", slot_name);
            let view_fn = format_ident!("{}_view", slot_name);
            let to_vec_fn = format_ident!("{}_to_vec", slot_name);
            let label = slot.name.to_string();
            match slot.count {
                Some(n) => {
                    quote! {
                        pub fn #slot_name(&self, index: usize) -> #jit_path::Result<&#rt::Buffer> {
                            if index >= #n {
                                return Err(#jit_path::JitError::SlotIndexOutOfRange {
                                    name: #label,
                                    index,
                                    len: #n,
                                });
                            }
                            Ok(self.plan.output_buffer_at(#base + index).expect("verified at prepare"))
                        }

                        pub fn #shape_fn(&self, index: usize) -> #jit_path::Result<Vec<usize>> {
                            if index >= #n {
                                return Err(#jit_path::JitError::SlotIndexOutOfRange {
                                    name: #label,
                                    index,
                                    len: #n,
                                });
                            }
                            let layout = self.__jit_out_shapes[#base + index].layout(&self.__jit_var_values)?;
                            Ok(layout.live().to_vec())
                        }

                        pub fn #view_fn<T: #rt::HasDType>(&self, index: usize) -> #jit_path::Result<#rt::ArrayViewD<'_, T>> {
                            if index >= #n {
                                return Err(#jit_path::JitError::SlotIndexOutOfRange {
                                    name: #label,
                                    index,
                                    len: #n,
                                });
                            }
                            let layout = self.__jit_out_shapes[#base + index].layout(&self.__jit_var_values)?;
                            #jit_path::view_layout::<T>(self.#slot_name(index)?, &layout)
                        }

                        pub fn #to_vec_fn<T: #rt::HasDType + Default + Clone>(
                            &self,
                            index: usize,
                        ) -> #jit_path::Result<Vec<T>> {
                            if index >= #n {
                                return Err(#jit_path::JitError::SlotIndexOutOfRange {
                                    name: #label,
                                    index,
                                    len: #n,
                                });
                            }
                            let layout = self.__jit_out_shapes[#base + index].layout(&self.__jit_var_values)?;
                            #jit_path::to_vec_layout::<T>(self.#slot_name(index)?, &layout)
                        }
                    }
                }
                None => {
                    quote! {
                        pub fn #slot_name(&self) -> &#rt::Buffer {
                            self.plan.output_buffer_at(#base).expect("verified at prepare")
                        }

                        pub fn #shape_fn(&self) -> #jit_path::Result<Vec<usize>> {
                            let layout = self.__jit_out_shapes[#base].layout(&self.__jit_var_values)?;
                            Ok(layout.live().to_vec())
                        }

                        pub fn #view_fn<T: #rt::HasDType>(&self) -> #jit_path::Result<#rt::ArrayViewD<'_, T>> {
                            let layout = self.__jit_out_shapes[#base].layout(&self.__jit_var_values)?;
                            #jit_path::view_layout::<T>(self.#slot_name(), &layout)
                        }

                        pub fn #to_vec_fn<T: #rt::HasDType + Default + Clone>(&self) -> #jit_path::Result<Vec<T>> {
                            let layout = self.__jit_out_shapes[#base].layout(&self.__jit_var_values)?;
                            #jit_path::to_vec_layout::<T>(self.#slot_name(), &layout)
                        }
                    }
                }
            }
        })
        .collect();

    let reset_impl = (!state_leaves.is_empty()).then(|| {
        let zeros = state_leaves.iter().map(|leaf| {
            let idx = idx_field(leaf);
            quote! {
                let buffer = self.plan.buffer_at_mut(self.#idx).expect("verified at prepare");
                #jit_path::zero_fill(buffer)?;
            }
        });
        quote! {
            pub fn reset(&mut self) -> #jit_path::Result<()> {
                #(#zeros)*
                Ok(())
            }
        }
    });

    let execute_bound_impl = (n_vars > 0).then(|| {
        quote! {
            pub fn execute_bound(&mut self, #(#var_names: i64,)*) -> #jit_path::Result<()> {
                self.execute_with_vars(&[#((stringify!(#var_names), #var_names),)*])
            }
        }
    });

    // `replicate`: the plan itself knows every declared input, so replication
    // is a single argument-less call; only the replica's buffer ids need
    // re-resolving at the preserved indices.
    let replicate_copy_indices = idx_fields.iter().map(|idx| quote! { #idx: self.#idx, });
    let replicate_rebinds = idx_fields.iter().zip(&buf_fields).map(|(idx, buf)| {
        quote! { #buf: plan.buffers()[self.#idx].id(), }
    });

    // The pipeline-facing surface, as a trait every wrapper shares whatever
    // crate expands it: the inputs by name, and the run. Array inputs are
    // indexed rather than named, and stay off it.
    let named = jit.inputs.iter().filter(|slot| slot.count.is_none());
    let (input_names, input_accessors, input_host_writes): (Vec<_>, Vec<_>, Vec<_>) =
        named.fold((Vec::new(), Vec::new(), Vec::new()), |(mut n, mut a, mut w), slot| {
            n.push(slot.name.to_string());
            a.push(format_ident!("{}_mut", slot.name));
            w.push(format_ident!("{}_host_write", slot.name));
            (n, a, w)
        });
    let plan_impl = quote! {
        impl #impl_generics #jit_path::JitPlan for #name #ty_generics #where_clause {
            fn input_mut(&mut self, name: &str) -> #jit_path::Result<&mut #rt::Buffer> {
                match name {
                    #(#input_names => Ok(#name::#input_accessors(self)),)*
                    _ => Err(#jit_path::JitError::InputBufferNotFound { name: name.to_string() }),
                }
            }

            fn input_host_write<T: #rt::HasDType + Copy>(
                &mut self,
                name: &str,
            ) -> #jit_path::Result<#rt::HostWrite<'_, T>> {
                match name {
                    #(#input_names => #name::#input_host_writes::<T>(self),)*
                    _ => Err(#jit_path::JitError::InputBufferNotFound { name: name.to_string() }),
                }
            }

            fn execute(&mut self) -> #jit_path::Result<()> {
                #name::execute(self)
            }

            fn execute_profiled(&mut self) -> #jit_path::Result<Vec<#rt::KernelProfile>> {
                #name::execute_profiled(self)
            }
        }
    };

    let generics_decl = &jit.generics;
    let expanded = quote! {
        pub struct #builder_name #generics_decl #where_clause {
            model: #model_ty,
            #(#var_fields: (i128, i128),)*
        }

        impl #impl_generics #builder_name #ty_generics #where_clause {
            pub fn new(model: #model_ty) -> Self {
                #(#var_inits)*
                Self {
                    model,
                    #(#var_fields,)*
                }
            }

            #(#with_var_bound_methods)*

            // A wrapper with many slots legitimately has a wide `prepare`.
            #[allow(clippy::too_many_arguments)]
            pub fn prepare(self, #(#prepare_params),*) -> #jit_path::Result<#name #ty_generics> {
                let config = #tensor::PrepareConfig::from_env();
                self.prepare_with_config(#(#prepare_args,)* &config)
            }

            #[allow(clippy::too_many_arguments)]
            pub fn prepare_with_config(
                self,
                #(#prepare_params,)*
                config: &#tensor::PrepareConfig,
            ) -> #jit_path::Result<#name #ty_generics> {
                #(#spec_destructure)*
                #(#input_realizations)*
                #(#buffer_id_extractions)*
                #(#duplicate_input_checks)*

                #(#prepare_var_bindings)*
                #(#input_arg_bindings)*
                #(#build_slot_bindings)*

                #build_and_compile

                #(#index_resolution)*
                #(#index_conflict_checks)*
                #(#identity_checks)*

                #input_declarations

                Ok(#prepared_init)
            }
        }

        pub struct #name #generics_decl #where_clause {
            plan: #rt::ExecutionPlan,
            #(#idx_fields: usize,)*
            #(#buf_fields: #rt::BufferId,)*
            /// Per declared output, the shape captured at prepare with its
            /// symbolic dims resolved against `__jit_var_values`.
            __jit_out_shapes: Vec<#jit_path::OutputShape>,
            /// Last bound value per declared variable, positionally.
            __jit_var_values: Vec<i64>,
            _marker: ::std::marker::PhantomData<fn() -> #model_ty>,
        }

        impl #impl_generics #name #ty_generics #where_clause {
            pub const INPUTS: &'static [&'static str] = &[#(#input_names),*];

            pub fn builder(model: #model_ty) -> #builder_name #ty_generics {
                #builder_name::new(model)
            }

            #[allow(clippy::too_many_arguments)]
            pub fn prepare(model: #model_ty, #(#prepare_params),*) -> #jit_path::Result<Self> {
                Self::builder(model).prepare(#(#prepare_args),*)
            }

            #[allow(clippy::too_many_arguments)]
            pub fn prepare_with_config(
                model: #model_ty,
                #(#prepare_params,)*
                config: &#tensor::PrepareConfig,
            ) -> #jit_path::Result<Self> {
                Self::builder(model).prepare_with_config(#(#prepare_args,)* config)
            }

            #(#input_accessor_impls)*
            #(#copy_helper_impls)*
            #(#output_impls)*
            #reset_impl
            #execute_bound_impl

            /// Track the bindings the live output shapes are resolved against.
            fn __jit_record_var_values(&mut self, vars: &[(&str, i64)]) {
                const NAMES: [&str; #n_vars] = [#(stringify!(#var_names),)*];
                for &(name, value) in vars {
                    if let Some(i) = NAMES.iter().position(|n| *n == name) {
                        self.__jit_var_values[i] = value;
                    }
                }
            }

            pub fn output(&self) -> &#rt::Buffer {
                self.plan.output_buffer().expect("verified at prepare")
            }

            pub fn buffers(&self) -> &[#rt::Buffer] {
                self.plan.buffers()
            }

            pub fn output_buffers(&self) -> Vec<&#rt::Buffer> {
                self.plan.output_buffers()
            }

            pub fn input_buffer_ids(&self) -> Vec<#rt::BufferId> {
                vec![#(self.#buf_fields),*]
            }

            pub fn prepared_kernels(&self) -> Vec<&#rt::PreparedKernel> {
                self.plan.prepared_kernels()
            }

            pub fn execute(&mut self) -> #jit_path::Result<()> {
                self.plan.execute().map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })
            }

            pub fn execute_profiled(&mut self) -> #jit_path::Result<Vec<#rt::KernelProfile>> {
                self.plan.execute_profiled().map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })
            }

            pub fn execute_profiled_static(&mut self) -> #jit_path::Result<Vec<#rt::KernelProfile>> {
                self.plan.profile(&#rt::ProfileOptions::default())
                    .map(|mut profile| profile.stages.pop().map_or_else(Vec::new, |stage| stage.kernels))
                    .map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })
            }

            // Values are recorded only once the plan accepted them: a binding
            // the plan rejects (out of its declared bounds) must not move the
            // shapes the outputs still report for the last successful run.
            pub fn execute_with_vars(&mut self, vars: &[(&str, i64)]) -> #jit_path::Result<()> {
                self.plan.execute_with_vars(vars).map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })?;
                self.__jit_record_var_values(vars);
                Ok(())
            }

            pub fn execute_with_vars_profiled(
                &mut self,
                vars: &[(&str, i64)],
            ) -> #jit_path::Result<Vec<#rt::KernelProfile>> {
                let profiles = self
                    .plan
                    .execute_with_vars_profiled(vars)
                    .map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })?;
                self.__jit_record_var_values(vars);
                Ok(profiles)
            }

            /// Deep-copy the prepared JIT for concurrent execution: forks
            /// every written storage (bare) and the declared input buffers
            /// (with a snapshot of their current contents), shares the weights
            /// and compiled kernels, and gives the replica its own backend
            /// queue. Replicate only while the JIT is idle.
            pub fn replicate(&self) -> #jit_path::Result<Self> {
                let plan = self.plan.replicate().map_err(|e| #jit_path::JitError::Runtime { source: ::std::boxed::Box::new(e) })?;
                Ok(Self {
                    #(#replicate_copy_indices)*
                    #(#replicate_rebinds)*
                    __jit_out_shapes: self.__jit_out_shapes.clone(),
                    __jit_var_values: self.__jit_var_values.clone(),
                    plan,
                    _marker: ::std::marker::PhantomData,
                })
            }
        }

        #plan_impl
    };

    Ok(expanded)
}
