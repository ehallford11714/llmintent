use llmintent_native::*;
#[test]
fn distribution_and_logits() {
    assert!((entropy(&[0.5, 0.5]).unwrap() - 2_f64.ln()).abs() < 1e-12);
    assert_eq!(kl_divergence(&[0., 1.], &[0., 1.]), Ok(0.));
    assert!((sso_score(-3., 1.).unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(cosine_intensity(&[0., 0.], &[1., 1.]), Ok(0.));
    assert_eq!(cosine_intensity(&[f64::MAX], &[-f64::MAX]), Ok(1.));
    let summary = summarize_logits(&[1e5, -1e5, 1e5]).unwrap();
    assert_eq!(summary.top_index, 0);
    assert_eq!(summary.probability, 0.5);
    assert!(summary.entropy.is_finite());
}

#[test]
fn causal_edit_preserves_input() {
    let x = [1., 2.];
    let w = [1., 0., 0., 1.];
    let top = |s: &[f64]| {
        summarize_logits(&readout(s, &w).unwrap())
            .unwrap()
            .top_index
    };
    assert_eq!(top(&x), 1);
    let edited = patch(&x, Some(&[4., 5.]), &[0]).unwrap();
    assert_eq!(top(&edited), 0);
    assert_eq!(x, [1., 2.]);
    assert_eq!(patch(&x, None, &[1, 1]).unwrap(), vec![1., 0.]);
    assert_eq!(steer(&x, &[1., 0.], -2.).unwrap(), vec![-1., 2.]);
    assert_eq!(project_out(&x, &[0., 2.]).unwrap(), vec![1., 0.]);
    assert_eq!(project_out(&x, &[0., 0.]).unwrap(), x);
}
#[test]
fn invalid_inputs() {
    assert_eq!(entropy(&[0.1]), Err(Error::Probability));
    assert_eq!(entropy(&[]), Err(Error::Shape));
    assert_eq!(entropy(&[f64::NAN]), Err(Error::NonFinite));
    assert_eq!(patch(&[0.], None, &[1]), Err(Error::Index));
    assert_eq!(patch(&[0.], Some(&[1., 1.]), &[]), Err(Error::Shape));
    assert_eq!(readout(&[1., 2.], &[1.]), Err(Error::Shape));
    assert!(call_tool("python", "invalid name", "{}").is_err());
}
