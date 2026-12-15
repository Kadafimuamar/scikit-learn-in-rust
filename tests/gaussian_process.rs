//! Reference values from scikit-learn 1.10.0 (NumPy 2.3.5, SciPy 1.18.1).
//! Optimized cases compare against scikit-learn's optimum after a second
//! L-BFGS-B pass with tight tolerances, so both solvers meet one target.
use sklearn_rust::{
    Matrix, Result, Vector, array,
    gaussian_process::{GaussianProcessRegressor, Kernel},
};

fn close(actual: impl IntoIterator<Item = f64>, expected: &[f64], tol: f64) {
    let actual: Vec<f64> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tol * e.abs().max(1.), "{a} vs {e}");
    }
}

fn sine() -> (Matrix, Vector) {
    let x = Matrix::from_shape_vec(
        (20, 1),
        vec![
            0.0,
            0.2631578947368421,
            0.5263157894736842,
            0.7894736842105263,
            1.0526315789473684,
            1.3157894736842104,
            1.5789473684210527,
            1.8421052631578947,
            2.1052631578947367,
            2.3684210526315788,
            2.631578947368421,
            2.894736842105263,
            3.1578947368421053,
            3.4210526315789473,
            3.6842105263157894,
            3.9473684210526314,
            4.2105263157894735,
            4.473684210526316,
            4.7368421052631575,
            5.0,
        ],
    )
    .unwrap();
    (
        x,
        Vector::from(vec![
            0.17886284734303187,
            0.3037820078558491,
            0.5120009014107134,
            0.5236334588084091,
            0.8409907977844295,
            0.9321856690732483,
            0.9916926322958831,
            0.9007208686854045,
            0.8561585214766512,
            0.6506868567142028,
            0.35680273353020764,
            0.33281853610808093,
            0.07183044302679792,
            -0.10487931083777555,
            -0.5113762352823424,
            -0.761835860646121,
            -0.9312240257974913,
            -1.1262927711622976,
            -0.9014642938136661,
            -1.069031037674286,
        ]),
    )
}

fn noisy_kernel() -> Kernel {
    Kernel::constant(1.) * Kernel::rbf(1.) + Kernel::white(0.1)
}

#[test]
fn fixed_kernel_posterior_matches_scikit_learn() -> Result<()> {
    let x = array![[0.], [0.5], [1.3], [2.], [3.1]];
    let y = array![0.1, 0.8, 0.95, 0.2, -0.6];
    let q = array![[0.25], [1.7], [4.]];
    let mut model =
        GaussianProcessRegressor::new((Kernel::constant(2.) * Kernel::rbf(0.7)).fixed());
    model.alpha = 1e-2;
    let fit = model.fit(&x, &y)?;
    close(
        fit.alpha.iter().copied(),
        &[
            -0.5079701085151929,
            0.669702615239606,
            0.2346494501700632,
            -0.012647069537690953,
            -0.30405050275539386,
        ],
        1e-12,
    );
    assert!((fit.log_marginal_likelihood - -5.710722636518145).abs() < 1e-12);
    let (mean, std) = fit.predict_std(&q)?;
    close(
        mean.iter().copied(),
        &[0.4545747121371599, 0.5481579455132656, -0.2662296601010313],
        1e-12,
    );
    close(
        std.iter().copied(),
        &[0.11861612967554559, 0.18400961881475392, 1.2563879347199447],
        1e-12,
    );
    let (same, cov) = fit.predict_cov(&q)?;
    assert_eq!(same, fit.predict(&q)?);
    close(
        cov.iter().copied(),
        &[
            0.014069786219205849,
            0.008006761351162656,
            0.005688910299507683,
            0.008006761351162656,
            0.03385953981635126,
            0.03956419304330974,
            0.005688910299507683,
            0.03956419304330974,
            1.5785106425098483,
        ],
        1e-12,
    );
    // Every free hyperparameter is fixed, so there is nothing to optimize.
    assert!(fit.kernel.theta().is_empty());
    Ok(())
}

#[test]
fn per_sample_noise_matches_scikit_learn() -> Result<()> {
    let x = array![[0.], [0.5], [1.3], [2.], [3.1]];
    let y = array![0.1, 0.8, 0.95, 0.2, -0.6];
    let noise = Vector::from(vec![0.01, 0.2, 0.01, 0.5, 0.05]);
    let model = GaussianProcessRegressor::new((Kernel::constant(1.5) * Kernel::rbf(0.9)).fixed());
    let fit = model.fit_targets(&x, &y.insert_axis(sklearn_rust::Axis(1)), Some(&noise))?;
    let (mean, std) = fit.predict_std(&array![[0.25], [1.7], [4.]])?;
    close(
        mean.iter().copied(),
        &[0.3794258623331305, 0.6311301890704928, -0.36983735335201207],
        1e-12,
    );
    close(
        std.iter().copied(),
        &[0.19655114194996925, 0.30489286699376406, 0.9534794526739669],
        1e-12,
    );
    assert!((fit.log_marginal_likelihood - -5.207098075575205).abs() < 1e-12);
    Ok(())
}

#[test]
fn fitted_noise_and_length_scale_match_scikit_learn() -> Result<()> {
    let (x, y) = sine();
    let fit = GaussianProcessRegressor::new(noisy_kernel()).fit(&x, &y)?;
    close(
        fit.kernel.theta(),
        &[-0.41916793173773065, 0.5461926899392469, -4.796786514437008],
        1e-7,
    );
    assert!((fit.log_marginal_likelihood - 8.126768736752368).abs() < 1e-9);
    let (mean, std) = fit.predict_std(&array![[0.3], [2.6], [5.5]])?;
    close(
        mean.iter().copied(),
        &[0.3472987629751901, 0.532493018211667, -0.9105283817385991],
        1e-7,
    );
    close(
        std.iter().copied(),
        &[
            0.10238601520856508,
            0.09927148380105343,
            0.18363374388493411,
        ],
        1e-7,
    );
    Ok(())
}

#[test]
fn likelihood_gradient_matches_scikit_learn_and_finite_differences() -> Result<()> {
    let (x, y) = sine();
    let mut model = GaussianProcessRegressor::new(noisy_kernel());
    model.optimize = false;
    let fit = model.fit(&x, &y)?;
    let theta = [-0.2231435513142097, -0.5108256237659907, -2.995732273553991];
    let (value, grad) = fit.log_marginal_likelihood_at(&theta)?;
    assert!((value - -4.988052800932229).abs() < 1e-10);
    close(
        grad.iter().copied(),
        &[-2.953441113378783, 9.389347519761637, -4.79389945615173],
        1e-10,
    );
    for i in 0..theta.len() {
        let h = 1e-6;
        let (mut up, mut down) = (theta, theta);
        up[i] += h;
        down[i] -= h;
        let slope = (fit.log_marginal_likelihood_at(&up)?.0
            - fit.log_marginal_likelihood_at(&down)?.0)
            / (2. * h);
        assert!((slope - grad[i]).abs() < 1e-6, "{slope} vs {}", grad[i]);
    }
    assert!(fit.log_marginal_likelihood_at(&theta[..2]).is_err());
    Ok(())
}

#[test]
fn anisotropic_length_scales_with_restarts_and_scaled_targets() -> Result<()> {
    let x = Matrix::from_shape_vec(
        (25, 2),
        vec![
            -1.2789212444929232,
            -1.9220990340495017,
            -0.14712589400662157,
            0.8997357167685913,
            -0.3191855816490903,
            -0.0582916073288704,
            -1.9488767416375654,
            -0.050513570720513545,
            1.7672266093734645,
            1.403180357507115,
            0.9198578808832742,
            -1.5650557125241003,
            1.5756166811403247,
            1.4286169882913184,
            -1.3396535296190915,
            0.5293360552939843,
            -1.9180655488350693,
            -1.533050924879935,
            -0.7345307535498384,
            -1.3683507733002522,
            1.0359183526420215,
            1.273101431456574,
            -0.6215020361631303,
            -0.7248048125502655,
            -1.5533550720213585,
            -1.6641874267117718,
            0.8509037427553716,
            0.39817358503062206,
            -1.7773052816596864,
            -0.08081087336227855,
            -0.3932940774773912,
            1.391915990187898,
            0.8713967173595152,
            0.40825620499529824,
            0.209535286021989,
            1.79640959098655,
            1.9466933214338744,
            -0.6477838014018888,
            -1.0405012837901064,
            1.1857430159517848,
            -1.7452542769013784,
            -0.5415374280158356,
            -1.7199087895019902,
            -0.72252917179636,
            -1.7184696195721725,
            -0.8389453314587518,
            1.1604044937351579,
            1.6216012832002873,
            1.1704855403197048,
            0.24727484057951354,
        ],
    )
    .unwrap();
    let y = Vector::from(vec![
        0.4656313873814435,
        2.8968980253964975,
        2.0492594878658865,
        2.4901319045160837,
        4.35491296208749,
        4.498701366351775,
        4.885914187279999,
        1.295096234790547,
        2.0281096995636614,
        0.8113444635922308,
        5.297438645896716,
        1.1173410779204163,
        1.0800249891932283,
        5.06815963784682,
        2.114336647472889,
        2.3316416968048674,
        5.073101144775804,
        4.163373500681804,
        3.305609156716712,
        1.313670488876943,
        1.8302493078633315,
        1.7372075463269008,
        1.60048870080226,
        5.523261214639459,
        5.000436721229052,
    ]);
    let mut model = GaussianProcessRegressor::new(
        Kernel::constant(1.) * Kernel::rbf_ard(&[1., 1.]) + Kernel::white(0.01),
    );
    model.normalize_y = true;
    model.n_restarts = 3;
    let fit = model.fit(&x, &y)?;
    close(
        fit.kernel.theta(),
        &[
            1.664893417443447,
            0.4893195901060334,
            2.983707171124562,
            -6.883072353418551,
        ],
        1e-6,
    );
    assert!((fit.log_marginal_likelihood - 22.11256986997145).abs() < 1e-8);
    let (mean, std) = fit.predict_std(&array![[0., 0.], [1., -1.5], [2.5, 2.]])?;
    close(
        mean.iter().copied(),
        &[3.0247246565025385, 4.540519734721451, 2.3272944323715676],
        1e-6,
    );
    close(
        std.iter().copied(),
        &[0.0640762933738241, 0.06826456468887034, 0.42564371021286007],
        1e-6,
    );
    Ok(())
}

#[test]
fn two_targets_share_one_kernel() -> Result<()> {
    let (x, _) = sine();
    let y = Matrix::from_shape_vec(
        (20, 2),
        vec![
            0.17886284734303187,
            1.0220613743442521,
            0.3037820078558491,
            0.9490298200063674,
            0.5120009014107134,
            0.9862022612996022,
            0.5236334588084091,
            0.6916144818127006,
            0.8409907977844295,
            0.5007671270159447,
            0.9321856690732483,
            0.3313760959852052,
            0.9916926322958831,
            -0.05361257161077401,
            0.9007208686854045,
            -0.2975745554995962,
            0.8561585214766512,
            -0.5000021372136435,
            0.6506868567142028,
            -0.7321926972639532,
            0.35680273353020764,
            -0.9323760471194499,
            0.33281853610808093,
            -0.9799293413536233,
            0.07183044302679792,
            -1.0178085713336564,
            -0.10487931083777555,
            -0.9310309561727861,
            -0.5113762352823424,
            -0.9395992277371601,
            -0.761835860646121,
            -0.7275607814409626,
            -0.9312240257974913,
            -0.4234897974641585,
            -1.1262927711622976,
            -0.14357777080716022,
            -0.9014642938136661,
            -0.051108289912428384,
            -1.069031037674286,
            0.3159045610078652,
        ],
    )
    .unwrap();
    let mut model = GaussianProcessRegressor::new(noisy_kernel());
    model.normalize_y = true;
    let fit = model.fit_targets(&x, &y, None)?;
    // The likelihood is flat to rounding error within a few 1e-7 of this optimum.
    close(
        fit.kernel.theta(),
        &[0.6216152347072561, 0.6041399655054032, -4.457952896244137],
        2e-6,
    );
    assert!((fit.log_marginal_likelihood - 6.6823584190560155).abs() < 1e-9);
    let q = array![[0.3], [2.6], [5.5]];
    let (mean, std) = fit.predict_std_targets(&q)?;
    close(
        mean.iter().copied(),
        &[
            0.34611484054809905,
            0.9777798427755254,
            0.5341929123659722,
            -0.8884494296566253,
            -0.8878972474143307,
            0.6453185085100513,
        ],
        1e-7,
    );
    close(
        std.iter().copied(),
        &[
            0.08653839768068237,
            0.08431839917614875,
            0.08390619045558961,
            0.08175371684474411,
            0.1678891133925055,
            0.16358219772676702,
        ],
        1e-7,
    );
    assert!(fit.predict(&q).is_err() && fit.predict_cov(&q).is_err());
    Ok(())
}

#[test]
fn each_covariance_uses_its_targets_original_units() -> Result<()> {
    let x = array![[0.], [0.5], [1.], [1.5]];
    let q = array![[-1.], [0.], [0.75]];
    let y = array![[1., 2., 3.], [-1., 8., 3.], [1., 2., 3.], [-1., 8., 3.]];
    let noise = array![0.4, 0.3, 0.2, 0.1];
    let kernel = Kernel::rbf(0.5) + Kernel::white(0.125);
    let config = GaussianProcessRegressor {
        kernel: Some(kernel.clone()),
        normalize_y: true,
        optimize: false,
        ..Default::default()
    };
    let fit = config.fit_targets(&x, &y, Some(&noise))?;
    let mut gram = kernel.covariance(&x)?;
    assert_eq!(gram.diag(), kernel.prior_variance(&x)?);
    assert_eq!(kernel.matrix(&x, &x)?.diag(), Vector::ones(x.nrows()));
    gram.diag_mut().scaled_add(1., &noise);
    let l = fit.cholesky_factor();
    assert!(l[[0, 1]] == 0. && l[[1, 0]] > 0.);
    assert!((l.dot(&l.t()) - &gram).iter().all(|e| e.abs() < 1e-12));
    assert_eq!(fit.training_inputs(), &x);
    assert!(
        (gram.dot(&fit.alpha) - fit.training_targets())
            .iter()
            .all(|e| e.abs() < 1e-12)
    );
    let (mean, cov) = fit.predict_cov_targets(&q)?;
    let (same, std) = fit.predict_std_targets(&q)?;
    assert_eq!(mean, same);
    assert_eq!(cov.dim(), (3, 3, 3));
    for ((i, j, t), &v) in cov.indexed_iter() {
        assert!((v - cov[[i, j, 0]] * [1., 9., 1.][t]).abs() < 1e-12);
        if i == j {
            assert!((v - std[[i, t]].powi(2)).abs() < 1e-12);
        }
    }
    let theta = [0., -1.];
    assert_eq!(
        fit.log_marginal_likelihood_value_at(&theta)?,
        fit.log_marginal_likelihood_at(&theta)?.0
    );
    Ok(())
}

#[test]
fn invalid_kernels_and_inputs_are_rejected() -> Result<()> {
    let x = array![[0.], [0.], [1.]];
    let y = array![1., 1., 0.];
    let mut model = GaussianProcessRegressor::new(Kernel::rbf(1.).fixed());
    model.alpha = 0.;
    assert!(model.fit(&x, &y).is_err());
    model.alpha = 1e-8;
    let fit = model.fit(&x, &y)?;
    assert!(fit.predict(&array![[0., 1.]]).is_err());
    let wide = array![[0., 1.], [1., 0.]];
    let ard = GaussianProcessRegressor::new(Kernel::rbf_ard(&[1., 1., 1.]));
    assert!(ard.fit(&wide, &array![0., 1.]).is_err());
    let bounded = GaussianProcessRegressor::new(Kernel::rbf(1.).with_bounds(2., 1.));
    assert!(bounded.fit(&x, &y).is_err());
    assert!(
        GaussianProcessRegressor::new(Kernel::rbf(-1.))
            .fit(&x, &y)
            .is_err()
    );
    assert!(model.fit(&x, &array![1., f64::NAN, 0.]).is_err());
    Ok(())
}

#[test]
fn default_regression_optimizes_both_parameters_unless_disabled() -> Result<()> {
    let (x, y) = sine();
    let mut cfg = GaussianProcessRegressor {
        alpha: 0.025,
        optimize: false,
        ..Default::default()
    };
    let initial = cfg.fit(&x, &y)?;
    let unit = Kernel::constant(1.) * Kernel::rbf(1.);
    assert_eq!(initial.kernel, unit);
    cfg.optimize = true;
    let learned = cfg.fit(&x, &y)?;
    assert!(learned.log_marginal_likelihood > initial.log_marginal_likelihood);
    assert!(learned.kernel.theta().iter().all(|p| p.abs() > 0.01));
    cfg.kernel = Some(unit.fixed());
    let fixed = cfg.fit(&x, &y)?;
    assert_eq!(fixed.alpha, initial.alpha);
    assert_eq!(
        fixed.log_marginal_likelihood,
        initial.log_marginal_likelihood
    );
    assert!(fixed.kernel.theta().is_empty());
    Ok(())
}

#[test]
fn seeded_restarts_reach_the_higher_of_two_likelihood_maxima() -> Result<()> {
    let x = Matrix::from_shape_vec(
        (24, 1),
        vec![
            0.155557390967348,
            0.39171902632126865,
            0.47787286205436597,
            0.5791854939636754,
            0.8074796720696014,
            1.1066391938814917,
            1.227891804227055,
            1.6009636506171998,
            1.7979280420471389,
            1.9820089260232447,
            2.522206812524934,
            2.568733965584337,
            2.6119343557096615,
            2.6159694128520226,
            2.965421024291567,
            3.0314765407302238,
            3.0814687275944785,
            3.1748525656622344,
            3.297974867272255,
            3.715625798103982,
            3.7268029966157696,
            4.712010886900041,
            5.079368912144808,
            5.123851755836933,
        ],
    )
    .unwrap();
    let y = Vector::from(vec![
        0.5101771923187944,
        0.4243272246352673,
        0.8254163554616623,
        0.9441012930575353,
        0.6951605196798964,
        -0.057494041046536715,
        -0.4449572668128697,
        -0.6673514807758596,
        -0.9177079361798117,
        0.23160729044005712,
        -0.8210948601633843,
        0.4458061305774588,
        0.6720507620160379,
        1.1273592226891345,
        1.4269466661934975,
        0.88559781920177,
        1.2968759977314297,
        1.5580889623446896,
        1.1132641527153027,
        0.8538151125566042,
        -0.36039852076676443,
        0.5424593420150836,
        1.3000602181554868,
        0.6021971040538742,
    ]);
    let q = array![[0.5], [3.3], [6.5]];
    let kernel = Kernel::constant(1.) * Kernel::rbf(5.).with_bounds(1e-2, 1e2)
        + Kernel::white(0.5).with_bounds(1e-4, 1e1);
    let mut model = GaussianProcessRegressor::new(kernel);
    // From the initial kernel alone, a long length scale explains the curve as noise.
    let local = model.fit(&x, &y)?;
    close(
        local.kernel.theta(),
        &[-1.3042807602174822, 1.9834678752786201, -0.6903953838408333],
        1e-6,
    );
    assert!((local.log_marginal_likelihood - -27.26697898803965).abs() < 1e-8);
    // Four restarts drawn as NumPy's RandomState(0) find the oscillation.
    model.n_restarts = 4;
    let best = model.fit(&x, &y)?;
    // Replay just the winner with a fixed kernel. Selection must keep that
    // start's factor, dual weights and evidence together.
    model.kernel = Some(best.kernel.clone());
    model.optimize = false;
    let replay = model.fit(&x, &y)?;
    assert_eq!(best.log_marginal_likelihood, replay.log_marginal_likelihood);
    assert_eq!(best.alpha, replay.alpha);
    assert_eq!(best.predict_cov(&q)?, replay.predict_cov(&q)?);
    close(
        best.kernel.theta(),
        &[
            -0.8465064481148116,
            -0.7185640554887266,
            -1.4713837491587525,
        ],
        1e-6,
    );
    assert!((best.log_marginal_likelihood - -23.396687058287267).abs() < 1e-8);
    let (mean, std) = best.predict_std(&q)?;
    close(
        mean.iter().copied(),
        &[0.6667473824919695, 1.0405528196446154, 0.009677705928762775],
        1e-6,
    );
    close(
        std.iter().copied(),
        &[0.5303580629520737, 0.5323110097430624, 0.811415019518563],
        1e-6,
    );
    Ok(())
}

// With white noise alone and alpha = 0 the likelihood peaks at the mean
// squared target, clipped to the bounds: an exact reference.
#[test]
fn starts_on_either_bound_move_inward_and_bound_optima_are_exact() -> Result<()> {
    let x = array![[0.], [1.]];
    let fit = |start: f64, y: Vector| -> Result<f64> {
        let mut model = GaussianProcessRegressor::new(Kernel::white(start).with_bounds(1., 10.));
        model.alpha = 0.;
        let fit = model.fit(&x, &y)?;
        let noise = fit.kernel.theta()[0].exp();
        let n = y.len() as f64;
        let lml = -0.5 * y.mapv(|v| v * v).sum() / noise
            - 0.5 * n * (noise.ln() + (2. * std::f64::consts::PI).ln());
        assert!((fit.log_marginal_likelihood - lml).abs() < 1e-12);
        Ok(noise)
    };
    // The optimum 4 is inside (1, 10): both bound starts must reach it.
    assert!((fit(1., array![2., 2.])? - 4.).abs() < 1e-7);
    assert!((fit(10., array![2., 2.])? - 4.).abs() < 1e-7);
    // Optima outside the box stop exactly on the nearer bound.
    assert_eq!(fit(4., array![0.5, 0.5])?, 1.);
    assert!((fit(4., array![5., 5.])? - 10.).abs() < 1e-12);
    Ok(())
}

#[test]
fn singular_restarts_are_skipped_and_no_valid_start_is_an_error() -> Result<()> {
    let x = Matrix::from_shape_fn((6, 1), |(i, _)| i as f64);
    let y = array![0., 1., 0., 1., 0., 1.];
    let mut model = GaussianProcessRegressor::new(Kernel::rbf(1.));
    model.alpha = 0.;
    let single = model.fit(&x, &y)?;
    // Seed 4 draws a restart whose kernel is not positive definite.
    model.seed = 4;
    model.n_restarts = 1;
    let restarted = model.fit(&x, &y)?;
    assert!(restarted.log_marginal_likelihood >= single.log_marginal_likelihood - 1e-9);
    // Duplicate rows with alpha = 0 leave no valid start at all.
    model.n_restarts = 3;
    assert!(
        model
            .fit(&array![[0.], [0.], [1.]], &array![1., 1., 0.])
            .is_err()
    );
    Ok(())
}
