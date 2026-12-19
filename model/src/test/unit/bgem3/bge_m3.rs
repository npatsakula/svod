use crate::bgem3::{BgeM3, EncodeOpts};
use crate::test::unit::xlm_roberta::model::tiny_cfg;

#[test]
fn bgem3_encode_dense_shape() {
    let model = BgeM3::empty(tiny_cfg());
    let ids = svod_tensor::Tensor::from_slice([0i64, 10, 20, 2]).try_reshape([1isize, 4]).unwrap();
    let mask = svod_tensor::Tensor::from_slice([1i64, 1, 1, 1]).try_reshape([1isize, 4]).unwrap();
    let dense = model.encode_dense(&ids, &mask).unwrap();
    dense.realize().unwrap();
    let s = dense.dims().unwrap();
    assert_eq!(s[0], 1);
    assert_eq!(s[1], 32);
}

#[test]
fn bgem3_encode_all_modalities() {
    let model = BgeM3::empty(tiny_cfg());
    let ids = svod_tensor::Tensor::from_slice([0i64, 10, 20, 2]).try_reshape([1isize, 4]).unwrap();
    let mask = svod_tensor::Tensor::from_slice([1i64, 1, 1, 1]).try_reshape([1isize, 4]).unwrap();
    let out = model.encode(&ids, &mask, EncodeOpts::all()).unwrap();
    assert!(out.dense_vecs.is_some());
    assert!(out.sparse_vecs.is_some());
    assert!(out.colbert_vecs.is_some());
}

#[test]
fn sparse_head_symbolic_batch_and_seq_matches_static() {
    use crate::bgem3::SparseHead;
    use svod_dtype::DType;
    use svod_tensor::jit::{shrink_axis, shrink_batch};
    use svod_tensor::{Tensor, Variable};

    let (max_b, max_l, hidden_size, vocab_size) = (3usize, 6usize, 8usize, 32usize);
    let (cur_b, cur_l) = (2usize, 4usize);
    let head = SparseHead::empty(hidden_size, vocab_size, DType::Float32);

    let hidden_data: Vec<f32> = (0..max_b * max_l * hidden_size).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let ids_data: Vec<i64> = (0..max_b * max_l).map(|i| ((i * 5 + 1) % vocab_size) as i64).collect();
    let hidden_full = Tensor::from_slice(hidden_data.as_slice()).try_reshape([max_b, max_l, hidden_size]).unwrap();
    let ids_full = Tensor::from_slice(ids_data.as_slice()).try_reshape([max_b, max_l]).unwrap();

    let b_var = Variable::new("b", 1, max_b as i64).bind(cur_b as i64).unwrap();
    let l_var = Variable::new("l", 1, max_l as i64).bind(cur_l as i64).unwrap();
    let hidden_sym = shrink_axis(&shrink_batch(&hidden_full, &b_var).unwrap(), 1, &l_var).unwrap();
    let ids_sym = shrink_axis(&shrink_batch(&ids_full, &b_var).unwrap(), 1, &l_var).unwrap();

    let got = head.forward(&hidden_sym, &ids_sym).unwrap();
    assert!(got.shape().unwrap()[0].is_symbolic());
    assert_eq!(got.shape().unwrap()[1].as_const(), Some(vocab_size));
    let got_c = got.contiguous();
    let out_shape = svod_tensor::jit::OutputShape::capture(&got_c, &[&b_var]).unwrap();
    got_c.realize().unwrap();
    let layout = out_shape.layout(&[cur_b as i64]).unwrap();
    let got_v = svod_tensor::jit::to_vec_layout::<f32>(&got_c.buffer().unwrap(), &layout).unwrap();

    let hidden_static = hidden_full.narrow(0, 0, cur_b).unwrap().narrow(1, 0, cur_l).unwrap().contiguous();
    let ids_static = ids_full.narrow(0, 0, cur_b).unwrap().narrow(1, 0, cur_l).unwrap().contiguous();
    let want = head.forward(&hidden_static, &ids_static).unwrap();
    want.realize().unwrap();

    let want_v = want.as_vec::<f32>().unwrap();
    assert_eq!(got_v.len(), want_v.len());
    let max_err = got_v.iter().zip(&want_v).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "symbolic sparse head drifted by {max_err}");
}

#[test]
fn colbert_jit_rebinds_batch_and_sequence_length() {
    use crate::bgem3::BgeM3ColbertJit;
    use crate::jit::InputSpec;
    use crate::xlm_roberta::XlmRobertaConfig;
    use svod_tensor::Tensor;

    let cfg = XlmRobertaConfig { max_batch_size: 4, max_position_embeddings: 20, ..tiny_cfg() };
    let model = BgeM3::empty(cfg.clone());
    let (b_cap, l_cap, colbert_dim) = (4usize, 12usize, model.colbert_head.as_ref().expect("colbert_head").colbert_dim);
    let mut jit = BgeM3ColbertJit::builder(model.clone())
        .with_l_bound(std::num::NonZeroUsize::new(l_cap).unwrap())
        .prepare(InputSpec::i64(&[b_cap, l_cap]), InputSpec::i64(&[b_cap, l_cap]))
        .expect("prepare");

    let ids_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| ((i * 7 + 3) % cfg.vocab_size) as i64).collect();
    let mask_cap: Vec<i64> = (0..b_cap * l_cap).map(|i| if (i % l_cap) + 1 == 5 { 0 } else { 1 }).collect();

    for (b_live, l_live) in [(3usize, 10usize), (1, 2), (4, 12), (2, 7)] {
        jit.input_ids_host_write::<i64>().unwrap().copy_from(&ids_cap).unwrap();
        jit.attention_mask_host_write::<i64>().unwrap().copy_from(&mask_cap).unwrap();
        jit.execute_bound(b_live as i64, l_live as i64).expect("execute_bound");

        assert_eq!(jit.colbert_shape().unwrap(), vec![b_live, l_live - 1, colbert_dim]);
        let got = jit.colbert_to_vec::<f32>().unwrap();
        assert_eq!(got.len(), b_live * (l_live - 1) * colbert_dim);

        let mut ids_live = Vec::with_capacity(b_live * l_live);
        let mut mask_live = Vec::with_capacity(b_live * l_live);
        for row in 0..b_live {
            ids_live.extend_from_slice(&ids_cap[row * l_cap..row * l_cap + l_live]);
            mask_live.extend_from_slice(&mask_cap[row * l_cap..row * l_cap + l_live]);
        }
        let ids_t = Tensor::from_slice(&ids_live).try_reshape([b_live, l_live]).unwrap();
        let mask_t = Tensor::from_slice(&mask_live).try_reshape([b_live, l_live]).unwrap();
        let want_t = model.encode_colbert(&ids_t, &mask_t).unwrap();
        want_t.realize().unwrap();
        let want = want_t.as_vec::<f32>().unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "colbert ({b_live}, {l_live}): max abs diff {worst}");
    }
}
