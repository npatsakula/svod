mod audio;
mod bgem3;
mod bounds;
mod diarizen;
mod encoder_head;
mod firered_vad;
mod firered_vad_stream;
mod gigaam;
mod gtcrn;
mod jit;
mod mel;
mod modernbert;
mod nemotron_diar;
mod qwen3;
mod qwen3_tts;
mod resnet;
mod silero_vad;
mod simd;
mod state;
mod wavlm;
mod wespeaker;
mod whisper;
mod xlm_roberta;
mod yolo;

use std::collections::BTreeSet;

use svod_ir::origin::{self, OriginFrame};
use svod_tensor::Tensor;

use crate::state::StateDict;

/// Largest `|a - b|`, NaN when any element is: `f32::max` drops a NaN, which
/// would read a broken output as a perfect match.
fn max_abs_delta(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared outputs differ in length");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, nan_max)
}

/// `f32::max` that keeps a NaN where `f32::max` drops it.
fn nan_max(max: f32, d: f32) -> f32 {
    if d.is_nan() || d > max { d } else { max }
}

/// A golden's `key`, realized and read out flat.
fn load_golden_vec<T: svod_dtype::ext::HasDType + Default + Clone>(sd: &StateDict, key: &str) -> Vec<T> {
    let t = sd.get(key).unwrap_or_else(|| panic!("golden key {key}")).clone();
    t.realize().expect("realize golden");
    t.as_vec::<T>().expect("golden readout")
}

/// Every module path reachable from the tensor's cone, including the partial
/// paths of the enclosing scopes. Call frames are dropped: they are the
/// file:line layer beneath the module path, not part of it.
fn module_paths(tensor: &Tensor) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    let leaves: BTreeSet<_> = tensor.uop().toposort().iter().filter_map(|node| node.origin()).collect();
    for leaf in leaves {
        let mut path = String::new();
        for frame in origin::chain(leaf).into_iter().filter_map(origin::get) {
            if let OriginFrame::Module { name } = frame.frame {
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(&name);
                paths.insert(path.clone());
            }
        }
    }
    paths
}

/// Every scope opened during a forward names a module that owns weights, and
/// every weight is built under the scope that owns it.
fn assert_paths_are_state_dict_prefixes(paths: &BTreeSet<String>, keys: &BTreeSet<String>) {
    assert!(!paths.is_empty(), "the forward opened no module scope");
    for path in paths {
        assert!(
            keys.iter().any(|key| key.starts_with(&format!("{path}."))),
            "scope {path} owns no state-dict key; scopes are {paths:?}"
        );
    }
    for key in keys {
        assert!(
            paths.iter().any(|path| key.starts_with(&format!("{path}."))),
            "weight {key} is built outside any module scope; scopes are {paths:?}"
        );
    }
}

fn keys(state_dict: &StateDict) -> BTreeSet<String> {
    state_dict.keys().cloned().collect()
}
