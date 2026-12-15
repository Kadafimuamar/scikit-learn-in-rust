const $ = id => document.getElementById(id);
const gridRust = `let x = Matrix::from_shape_fn((64, 2), |(i,j)| {
    let k = if j == 0 { i % 8 } else { i / 8 };
    (k as f64 + 0.5) / 8.
});
let y = x.map_axis(Axis(1), |p| {
    let (u,v) = (p[0],p[1]);
    0.5 + 0.23*(6.*u).sin() + 0.19*(5.*v).sin()
        + 0.06*(7.*(u-v)).cos()
});`;
const gridPython = `x = np.array([[(i % 8 + .5)/8, (i // 8 + .5)/8]
              for i in range(64)])
u, v = x.T
y = (.5 + .23*np.sin(6*u) + .19*np.sin(5*v)
     + .06*np.cos(7*(u-v)))`;
const lessons = [
  {
    title: $("question").textContent, text: $("explanation").textContent,
    try: "Include 5 in the training set. Why does the same value now look less unusual?",
    imports: "preprocessing::StandardScaler",
    rust: `let scaler = StandardScaler::fit(&array![[1.], [3.]])?;
let test = scaler.transform(&array![[5.]])?;
println!("{test:?}"); // [[3.0]]`,
    python: `from sklearn_rust import StandardScaler

scaler = StandardScaler().fit([[1], [3]])
print(scaler.transform([[5]]))  # [[3.]]`
  },
  {
    title: "How far can a line take you?",
    text: "Training pairs follow y = 2x + 1. Least squares finds the line with the smallest sum of squared residuals. Set aside x = 4 to check an extrapolation against the known answer, 9.",
    try: "Change the last target to 20. Compare the prediction with the original and inspect why squared error amplifies outliers.",
    imports: "linear_model::LinearRegression",
    rust: `let x = array![[0.], [1.], [2.], [3.]];
let y = array![1., 3., 5., 7.];
let fit = LinearRegression.fit(&x, &y)?;
println!("{:?}", fit.predict(&array![[4.]])?);`,
    python: `from sklearn_rust import LinearRegression

x = [[0], [1], [2], [3]]
fit = LinearRegression().fit(x, [1, 3, 5, 7])
print(fit.predict([[4]]))  # [9.]`
  },
  {
    title: "Which class fits this measurement?",
    text: "Gaussian naive Bayes models each feature separately within each class. The first group sits near 1.5 and the second near 4.5. Inspect probabilities for a measurement near the boundary.",
    try: "Move 2.9 to 3.0. With equal class counts and spreads, the two posterior probabilities should tie.",
    imports: "naive_bayes::GaussianNB",
    rust: `let x = array![[1.], [2.], [4.], [5.]];
let fit = GaussianNB::fit(&x, &array![0, 0, 1, 1])?;
let p = fit.predict_proba(&array![[2.9]])?;
println!("{p:?}");`,
    python: `from sklearn_rust import GaussianNB

x = [[1], [2], [4], [5]]
fit = GaussianNB().fit(x, [0, 0, 1, 1])
print(fit.predict_proba([[2.9]]))`
  },
  {
    title: "What counts as a cluster?",
    text: "K-means assigns each row to its nearest center and updates each center to the group mean. Here the two centers should land at 1 and 9. The numeric IDs can swap between runs or libraries.",
    try: "Set k to 3. Inertia falls, but does another group make the result more useful? Check stability across seeds.",
    imports: "cluster::KMeans",
    rust: `let x = array![[0.], [2.], [8.], [10.]];
let fit = KMeans::new(2).fit(&x)?;
println!("{:?}", fit.centers);
println!("Inertia: {}", fit.inertia);`,
    python: `from sklearn_rust import KMeans

x = [[0], [2], [8], [10]]
fit = KMeans(2, random_state=0).fit(x)
print(fit.cluster_centers_)
print("Inertia:", fit.inertia_)`
  },
  {
    title: "Where is the data sparse?",
    text: "Kernel density estimation places a smooth bump over each observation. Score a point near a group and one between groups. A smaller log density indicates a less typical location under this model.",
    try: "Raise the bandwidth from 0.5 to 4. Compare the gap between scores. What detail did smoothing remove?",
    imports: "neighbors::KernelDensity",
    rust: `let x = array![[0.], [1.], [7.], [8.]];
let fit = KernelDensity::fit(&x, 0.5)?;
let log_p = fit.score_samples(&array![[0.5], [4.]])?;
println!("{log_p:?}");`,
    python: `from sklearn_rust import KernelDensity

x = [[0], [1], [7], [8]]
fit = KernelDensity(bandwidth=0.5).fit(x)
print(fit.score_samples([[0.5], [4]]))`
  },
  {
    title: "What if the rows do not fit in RAM?",
    text: "Ridge needs the means and centered cross-products. Merge these across batches instead of retaining every row. The state grows with the square of the feature count. This works best for tall, narrow tables.",
    try: "Compare with a single batch. Then run the million-row example in the repository and vary the batch size.",
    imports: "linear_model::RidgeStats",
    rust: `let mut stats = RidgeStats::from_batch(
    &array![[0.], [1.]], &array![1., 3.],
)?;
stats.partial_fit(&array![[2.], [3.]], &array![5., 7.])?;
let fit = stats.solve(1.0)?;
println!("{:?}", fit.predict(&array![[4.]])?); // 8.17`,
    python: `from sklearn_rust import Ridge

fit = Ridge(alpha=1.0)
fit.partial_fit([[0], [1]], [1, 3])
fit.partial_fit([[2], [3]], [5, 7])
print(fit.predict([[4]]))  # [8.16666667]`
  },
  {
    title: "Can one close point beat two votes?",
    text: "The nearest three points to 1 are 0, 5 and 6. Two vote for class 1. Inverse-distance weighting gives class 0 a weight of 1, more than the other two combined (¼ + ⅕). For regression the same weights average the target values.",
    try: "Switch to uniform weighting. Then query 5 exactly with distance weighting: only exact matches get a vote. For multiple inputs, scale the training features before measuring distances.",
    imports: "neighbors::{KNeighborsClassifier, Weights}",
    rust: `let x = array![[0.], [5.], [6.]];
let fit = KNeighborsClassifier::new()
    .with_n_neighbors(3)
    .with_weights(Weights::Distance)
    .fit(&x, &array![0, 1, 1])?;
println!("{:?}", fit.predict(&array![[1.]])?); // [0]`,
    python: `from sklearn_rust import KNeighborsClassifier

x = [[0], [5], [6]]
fit = KNeighborsClassifier(3, weights="distance")
fit.fit(x, [0, 1, 1])
print(fit.predict([[1]]))  # [0]`
  },
  {
    title: "Can a test row choose your features?",
    text: "Column two is always 8 in training. A test observation of 100 would make it look useful if we included it when selecting columns. Learn the median and the variance mask before looking at that row.",
    try: "Fit both steps again with the test row included. How many columns survive? Explain why this would leak information even without any test labels.",
    imports: "impute::{SimpleImputer, Strategy}, feature_selection::VarianceThreshold",
    rust: `let train = array![[1., 8.], [2., 8.], [12., 8.]];
let test = array![[f64::NAN, 100.]];
let fill = SimpleImputer::new(Strategy::Median).fit(&train)?;
let keep = VarianceThreshold(0.).fit(&fill.transform(&train)?)?;
let clean = keep.transform(&fill.transform(&test)?)?;
println!("{clean:?}"); // [[2.0]]`,
    python: `from sklearn_rust import SimpleImputer, VarianceThreshold

train = [[1, 8], [2, 8], [12, 8]]
test = [[float("nan"), 100]]
fill = SimpleImputer(strategy="median").fit(train)
keep = VarianceThreshold().fit(fill.transform(train))
print(keep.transform(fill.transform(test)))  # [[2.]]`
  },
  {
    title: "Would a constant prediction do as well?",
    text: "A baseline can ignore every feature and predict the training median, 7. The two unseen targets are 13 and 15, so the baseline misses by 7 on average. Compare ridge on those same rows. Lower mean absolute error (MAE) wins.",
    try: "Replace the unseen targets with 7 and 8. Which model wins now? A trend in the training set need not continue.",
    imports: "dummy::{DummyRegressor, Statistic}, linear_model::Ridge, metrics::native::mean_absolute_error",
    rust: `let x = array![[1.], [2.], [3.], [4.], [5.]];
let y = array![3., 5., 7., 9., 11.];
let test = array![[6.], [7.]];
let truth = array![13., 15.];
let base = DummyRegressor::fit(&x, &y, Statistic::Median)?;
let ridge = Ridge::new(1.).fit(&x, &y)?;
for pred in [base.predict(&test)?, ridge.predict(&test)?] {
    println!("{:.2}", mean_absolute_error(&truth, &pred)?);
}`,
    python: `from sklearn_rust import DummyRegressor, Ridge
from sklearn_rust.metrics import mean_absolute_error

x, y = [[1], [2], [3], [4], [5]], [3, 5, 7, 9, 11]
test, truth = [[6], [7]], [13, 15]
for model in [DummyRegressor(strategy="median"), Ridge()]:
    pred = model.fit(x, y).predict(test)
    print(round(mean_absolute_error(truth, pred), 2))`
  },
  {
    title: "Which words carry the prediction?",
    text: "TF-IDF discounts words that occur in many training documents. Multinomial naive Bayes learns word weights for each class. The words “bloom” and “kick” never appeared in training, so only “rose” and “goal” contribute to these predictions.",
    try: "Query “bloom kick” alone and inspect the probabilities. With no known words the model falls back to its class priors. For large corpora use transform_sparse in Rust or sparse_output=True with SciPy in Python.",
    imports: "feature_extraction::TfidfVectorizer, naive_bayes::MultinomialNB",
    rust: `let docs = ["rose soil", "garden rose", "score goal", "goal ball"];
let words = TfidfVectorizer::fit(&docs)?;
let x = words.transform_sparse(&docs)?;
let fit = MultinomialNB::default().fit(&x, &array![0, 0, 1, 1])?;
let test = words.transform_sparse(&["rose bloom", "goal kick"])?;
println!("{:?}", fit.predict(&test)?); // [0, 1]`,
    python: `from sklearn_rust import MultinomialNB, TfidfVectorizer

docs = ["rose soil", "garden rose", "score goal", "goal ball"]
words = TfidfVectorizer()
x = words.fit_transform(docs)
fit = MultinomialNB().fit(x, [0, 0, 1, 1])
test = words.transform(["rose bloom", "goal kick"])
print(fit.predict(test))  # [0 1]`
  },
  {
    title: "When does Lasso drop a feature?",
    text: "The line y = 3x + 1 fits these three rows exactly. Lasso penalizes the absolute slope. Here the centered input and target have a cross-product of 6, and the threshold is 3α. When α reaches 2, the slope becomes exactly zero.",
    try: "Compare the predictions for x = 4 at both penalties. The intercept remains 1. Try the same data with ridge and compare how the slope changes.",
    imports: "linear_model::Lasso",
    rust: `let x = array![[-1.], [0.], [1.]];
let y = array![-2., 1., 4.];
for alpha in [0.4, 2.0] {
    let fit = Lasso::new().with_alpha(alpha).fit(&x, &y)?;
    println!("{:.1}", fit.coef[0]); // 2.4, then 0.0
}`,
    python: `from sklearn_rust import Lasso

x, y = [[-1], [0], [1]], [-2, 1, 4]
for alpha in [0.4, 2.0]:
    fit = Lasso(alpha).fit(x, y)
    print(round(fit.coef_[0], 1))  # 2.4, then 0.0`
  },
  {
    title: "What does a logistic score mean?",
    text: "A binary model fits a line in log-odds. The sigmoid turns each score into a probability for the second class. Symmetric training data puts the boundary at zero. At x = 2, the probability of class 1 is about 0.88.",
    try: "Raise alpha to 10. How does stronger regularization change the confidence at x = 2? Try −2 and compare the two columns.",
    imports: "linear_model::LogisticRegression",
    rust: `let x = array![[-2.], [-1.], [1.], [2.]];
let y = array![0, 0, 1, 1];
let fit = LogisticRegression::new().with_alpha(1.).fit(&x, &y)?;
let p = fit.predict_proba(&array![[0.], [2.]])?;
println!("{:?}", p.column(1)); // 0.50, 0.88`,
    python: `from sklearn_rust import LogisticRegression

x, y = [[-2], [-1], [1], [2]], [0, 0, 1, 1]
fit = LogisticRegression(alpha=1).fit(x, y)
p = fit.predict_proba([[0], [2]])
print(p[:, 1].round(2))  # [0.50 0.88]`
  },
  {
    title: "Which points connect a cluster?",
    text: "DBSCAN counts each point and its neighbors within a radius. At radius 1, only 1 and 8 reach the minimum count of three. Each brings two border points into its cluster. The isolated point at 14 gets the noise label −1.",
    try: "Lower min_samples to 2, then increase the radius to 5. Which gap closes? Check whether 14 is still noise.",
    imports: "cluster::DBSCAN",
    rust: `let x = array![[0.], [1.], [2.], [7.], [8.], [9.], [14.]];
let labels = DBSCAN::new(1.).with_min_samples(3).fit_predict(&x)?;
println!("{labels:?}"); // [0, 0, 0, 1, 1, 1, -1]`,
    python: `from sklearn_rust import DBSCAN

x = [[0], [1], [2], [7], [8], [9], [14]]
fit = DBSCAN(eps=1, min_samples=3)
print(fit.fit_predict(x))  # [0 0 0 1 1 1 -1]`
  },
  {
    title: "What does a leaf predict?",
    text: "Fit eight observations arranged in two rows. At depth one the best cut divides the four columns into two halves. A new point at (0.8, 0.3) lands on the right, where the training targets average 0.76. Deeper splits shrink the region that supplies the mean.",
    try: "Predict at (0.5, 0.3). A value exactly on a threshold follows the left branch. Would you choose the deepest tree on a noisy dataset? Compare validation errors.",
    imports: "tree::DecisionTreeRegressor",
    rust: `let x = array![
    [0.125,0.25],[0.125,0.75],[0.375,0.25],[0.375,0.75],
    [0.625,0.25],[0.625,0.75],[0.875,0.25],[0.875,0.75],
];
let y = array![0.32,0.,0.48,0.16,0.84,0.52,1.,0.68];
for depth in 1..=3 {
    let fit = DecisionTreeRegressor::new()
        .with_max_depth(Some(depth)).fit(&x, &y)?;
    println!("{:.2}", fit.predict(&array![[0.8,0.3]])?[0]);
} // 0.76, 0.92, 1.00`,
    python: `from sklearn_rust import DecisionTreeRegressor

x = [[u, z] for u in [.125, .375, .625, .875]
     for z in [.25, .75]]
y = [.32, 0, .48, .16, .84, .52, 1, .68]
for depth in (1, 2, 3):
    fit = DecisionTreeRegressor(max_depth=depth).fit(x, y)
    print(fit.predict([[.8, .3]]))  # 0.76, 0.92, 1.00`
  },
  {
    title: "How does a forest smooth a prediction?",
    text: "Train on the same 8 × 8 grid used by the 3D forest. Each tree sees a different sample drawn with replacement. The forest averages their predictions. Fixing the seed lets you compare the first tree with the full ensemble.",
    try: "Compare 1, 16 and 32 trees at (0.8, 0.3). A smoother surface does not guarantee a lower error on unseen points. How would you test that?",
    imports: "Axis, Matrix, ensemble::{MaxFeatures, RandomForestRegressor}",
    rust: `${gridRust}
let fit = RandomForestRegressor::new()
    .with_n_estimators(16).with_max_depth(Some(5))
    .with_max_features(MaxFeatures::Count(1))
    .with_random_state(19).fit(&x, &y)?;
println!("{:.3}", fit.predict(&array![[0.8,0.3]])?[0]);`,
    python: `import numpy as np
from sklearn_rust import RandomForestRegressor

${gridPython}
fit = RandomForestRegressor(
    16, max_depth=5, max_features=1, random_state=19
).fit(x, y)
print(fit.predict([[.8, .3]]).round(3))`
  },
  {
    title: "Which errors does the next tree see?",
    text: "A residual is the target minus the current prediction. Each depth-two tree learns the mean residual in each leaf. Add 18% of its prediction, recalculate the residuals and repeat. The stage iterator lets you inspect every step after a single fit.",
    try: "Lower the learning rate to 0.05. How many stages does it take to reach the previous training error? Compare the error on held-out rows before choosing a stopping point.",
    imports: "Axis, Matrix, ensemble::GradientBoostingRegressor",
    rust: `${gridRust}
let fit = GradientBoostingRegressor::new()
    .with_n_estimators(32).with_max_depth(Some(2))
    .with_learning_rate(0.18).with_random_state(19)
    .fit(&x, &y)?;
let stages = fit.staged_predict(array![[0.8,0.3]])?;
for (p, mse) in stages.zip(&fit.train_score) {
    println!("{:.3}  {mse:.4}", p[0]);
}`,
    python: `import numpy as np
from sklearn_rust import GradientBoostingRegressor

${gridPython}
fit = GradientBoostingRegressor(
    n_estimators=32, max_depth=2,
    learning_rate=.18, random_state=19
).fit(x, y)
stages = fit.staged_predict([[.8, .3]])
for p, mse in zip(stages, fit.train_score_):
    print(f"{p[0]:.3f}  {mse:.4f}")`
  },
  {
    title: "What counts as unusual here?",
    text: "Fit on 15 observations, then score two new locations. Local Outlier Factor compares the density around a query to the densities around its neighbors. The API returns negative factors so higher scores mean more typical points. The lab shows positive factors.",
    try: "Change k from 4 to 5. Why does the first point stop being flagged? At five neighbors each training point must look beyond its own group of five, since it cannot count itself.",
    imports: "neighbors::LocalOutlierFactor",
    rust: `let x = array![
    [0.24,0.67],[0.29,0.56],[0.13,0.58],[0.13,0.71],[0.24,0.81],
    [0.61,0.29],[0.49,0.24],[0.64,0.17],[0.70,0.32],[0.57,0.40],
    [0.71,0.68],[0.81,0.59],[0.84,0.75],[0.72,0.80],[0.65,0.62]
];
let fit = LocalOutlierFactor::new().with_n_neighbors(4).fit(&x)?;
let q = array![[0.07,0.08],[0.22,0.66]];
println!("{:.2}", -fit.score_samples(&q)?); // [2.43, 0.96]
println!("{}", fit.predict(&q)?); // [-1, 1]`,
    python: `from sklearn_rust import LocalOutlierFactor

x = [
    [.24,.67],[.29,.56],[.13,.58],[.13,.71],[.24,.81],
    [.61,.29],[.49,.24],[.64,.17],[.70,.32],[.57,.40],
    [.71,.68],[.81,.59],[.84,.75],[.72,.80],[.65,.62],
]
fit = LocalOutlierFactor(n_neighbors=4, novelty=True).fit(x)
q = [[.07,.08], [.22,.66]]
print(-fit.score_samples(q).round(2))  # [2.43 0.96]
print(fit.predict(q))  # [-1  1]`
  },
  {
    title: "Which direction makes a point unusual?",
    text: "The training data varies more along the diagonal than across it. Mahalanobis distance accounts for this by weighting displacements with the inverse covariance. Both probes are equally far from the center (0.5, 0.5) in Euclidean distance.",
    try: "Set shrinkage to 0, then to 1. Watch the two squared distances become equal. Which entries of the covariance go to zero? Check that its diagonal still sums to 0.0782.",
    imports: "covariance::ShrunkCovariance",
    rust: `let x = array![
    [0.20,0.25],[0.28,0.21],[0.38,0.47],[0.48,0.39],
    [0.52,0.61],[0.62,0.53],[0.72,0.79],[0.80,0.75]
];
let model = ShrunkCovariance::new(0.25).fit(&x)?;
let q = array![[0.7,0.7],[0.7,0.3]];
println!("{}", model.covariance());
println!("{:.2}", model.mahalanobis(&q)?); // [1.21, 6.68]`,
    python: `from sklearn_rust import ShrunkCovariance

x = [
    [.20,.25],[.28,.21],[.38,.47],[.48,.39],
    [.52,.61],[.62,.53],[.72,.79],[.80,.75],
]
model = ShrunkCovariance(shrinkage=.25).fit(x)
q = [[.7,.7],[.7,.3]]
print(model.covariance_)
print(model.mahalanobis(q).round(2))  # [1.21 6.68]`
  },
  {
    title: "How much does class shape matter?",
    text: "Reflect the six observations across the horizontal midline to form a second class. Each group has the same center, size and marginal variances. Their correlations have opposite signs. Linear discriminant analysis pools those correlations, while QDA can use them to classify the two probes.",
    try: "Set reg_param to 1. Both classes now have identity covariance. What probability does each model assign to class 1? Rotate the 3D view overhead and try 0.01.",
    imports: "discriminant_analysis::{LinearDiscriminantAnalysis as Lda, QuadraticDiscriminantAnalysis as Qda}",
    rust: `let x = array![
    [0.125,0.75],[0.25,0.875],[0.375,0.5625],
    [0.625,0.4375],[0.75,0.125],[0.875,0.25],
    [0.125,0.25],[0.25,0.125],[0.375,0.4375],
    [0.625,0.5625],[0.75,0.875],[0.875,0.75]
];
let y = array![0,0,0,0,0,0,1,1,1,1,1,1];
let q = array![[0.7,0.7],[0.7,0.3]];
let mut qda = Qda::new();
qda.reg_param = 0.02;
for fit in [Lda::new().fit(&x,&y)?, qda.fit(&x,&y)?] {
    println!("{:.2}", fit.predict_proba(&q)?.column(1));
}`,
    python: `from sklearn_rust import LinearDiscriminantAnalysis as LDA
from sklearn_rust import QuadraticDiscriminantAnalysis as QDA

points = [[.125,.25],[.25,.125],[.375,.4375],
          [.625,.5625],[.75,.875],[.875,.75]]
x = [[a, 1-b] for a, b in points] + points
y = [0]*6 + [1]*6
q = [[.7,.7],[.7,.3]]
for model in [LDA(), QDA(reg_param=.02)]:
    p = model.fit(x, y).predict_proba(q)
    print(p[:, 1].round(2))  # [.50 .50], then [.78 .22]`
  },
  {
    title: "What happens between training points?",
    text: "Kernel ridge learns one coefficient per training row. At prediction time, multiply each coefficient by exp(−γ × squared distance) and add the results. The last training target is only 0.05. Compare its fitted value with the prediction at a location the model never saw.",
    try: "Change γ from 16 to 1 and then 40. Where does the prediction approach zero fastest? Keep α fixed so only the range of the kernel changes.",
    imports: "kernel_ridge::{Kernel, KernelRidge}",
    rust: `let x = array![[0.20,0.15],[0.75,0.20],[0.30,0.76],
               [0.79,0.68],[0.47,0.41]];
let y = array![0.8,0.3,0.6,0.9,0.05];
let fit = KernelRidge::new(0.05)
    .with_kernel(Kernel::Rbf(16.))
    .fit(&x, &y)?;
let q = array![[0.55,0.65],[0.47,0.41]];
println!("{:.3}", fit.predict(&q)?);`,
    python: `from sklearn_rust import KernelRidge

x = [[.20,.15],[.75,.20],[.30,.76],[.79,.68],[.47,.41]]
y = [.8,.3,.6,.9,.05]
fit = KernelRidge(alpha=.05, kernel="rbf", gamma=16).fit(x, y)
q = [[.55,.65],[.47,.41]]
print(fit.predict(q).round(3))  # [0.454 0.058]`
  },
  {
    title: "Can a projection discover rings without labels?",
    text: "Sample eight points on each ellipse. Center their kernel matrix and take its leading eigenvector, scaled by the square root of the eigenvalue. Compare the mean coordinate on each ring. Take the absolute gap because an eigenvector can flip sign.",
    try: "Try γ = 5, 10, 11 and 18. The leading component changes abruptly when two eigenvalues exchange order. In the 3D lab, rotate overhead to see which points share a height.",
    imports: "Matrix, decomposition::KernelPCA, metrics::pairwise::Kernel",
    rust: `let x = Matrix::from_shape_fn((16, 2), |(i,j)| {
    let t = (i%8) as f64 * std::f64::consts::FRAC_PI_4;
    let r = if i<8 { [0.14,0.12] } else { [0.42,0.38] };
    0.5 + r[j] * [t.cos(),t.sin()][j]
});
let fit = KernelPCA::new(1).with_kernel(Kernel::Rbf(18.)).fit(&x)?;
let z = fit.training_coordinates();
let gap: f64 = (0..8).map(|i| z[[i,0]] - z[[i+8,0]]).sum();
println!("{:.3}", gap.abs()/8.);
println!("{:.3}", fit.transform(&array![[0.5,0.5]])?);`,
    python: `import numpy as np
from sklearn_rust import KernelPCA

t = np.arange(8)*np.pi/4
unit = np.column_stack([np.cos(t), np.sin(t)])
x = .5 + np.vstack([unit*[.14,.12], unit*[.42,.38]])
fit = KernelPCA(1, kernel="rbf", gamma=18)
z = fit.fit_transform(x)[:, 0]
print(round(abs(z[:8].mean() - z[8:].mean()), 3))
print(fit.transform([[.5,.5]]).round(3))`
  },
  {
    title: "How do unlabeled points change a prediction?",
    text: "Give one point on each crescent a class. Every round, mix 80% of the graph’s normalized neighbor scores with 20% of the original labels. Transduction assigns classes to the training rows. For a new point, predict from a weighted average of their learned distributions.",
    try: "Compare γ = 5, 120 and 200. At which setting does the prediction at (0.61, 0.42) switch classes? Keep just the two seeds and fit again. The nearest seed didn’t move, but the paths through the data disappeared.",
    imports: "Matrix, Labels, semi_supervised::{Affinity, LabelSpreading, UNLABELED}",
    rust: `let x = Matrix::from_shape_fn((26,2), |(i,j)| {
    let t = (i%13) as f64 * std::f64::consts::PI / 12.;
    let v = [0.35-0.3*t.cos(), 0.4+0.4*t.sin()][j];
    if i < 13 { v } else { 1.-v }
});
let mut y = Labels::from_elem(26, UNLABELED);
y[0] = 0;
y[13] = 1;
let fit = LabelSpreading {
    kernel: Affinity::Rbf(200.), alpha: 0.8,
    tol: 1e-9, max_iter: 500
}.fit(&x, &y)?;
println!("{}", fit.transduction());
let p = fit.predict_proba(&array![[0.61,0.42]])?;
println!("{:.3}", p[[0,1]]); // 0.266`,
    python: `import numpy as np
from sklearn_rust import LabelSpreading

t = np.arange(13)*np.pi/12
arc = np.column_stack([.35-.3*np.cos(t), .4+.4*np.sin(t)])
x = np.vstack([arc, 1-arc])
y = np.full(26, -1)
y[[0,13]] = [0,1]
fit = LabelSpreading(gamma=200, alpha=.8, tol=1e-9, max_iter=500).fit(x,y)
print(fit.transduction_)
print(round(fit.predict_proba([[.61,.42]])[0,1], 3))  # 0.266`
  },
  {
    title: "Which words survive a multiple-testing correction?",
    text: "Each column counts a word in six training documents. Compare the totals in the two classes with a χ² test. At α = 0.05, Bonferroni tests each word against 0.05/3 to control the chance of any false discovery. Benjamini–Hochberg targets the expected fraction of false discoveries among selected words. Learn the mask before looking at the new document.",
    try: "Two p-values pass 0.05. Count again at (0.05 / 3) × 2. The second word’s p ≈ 0.0253 still passes, so keep both. Bonferroni keeps just one. Try α = 0.03. In cross-validation, fit the selector again inside each training fold.",
    imports: "feature_selection::{chi2, SelectFdr, SelectFwe}",
    rust: `let x = array![[1.,1.,4.], [2.,2.,5.], [1.,2.,3.],
               [11.,5.,3.], [12.,4.,4.], [13.,6.,5.]];
let y = array![0,0,0,1,1,1];
let test = array![[7.,3.,6.]];
let alpha = 0.05;
let strict = SelectFwe(alpha).fit(&x, &y, chi2)?;
let fdr = SelectFdr(alpha).fit(&x, &y, chi2)?;
println!("p-values: {}", fdr.pvalues);
println!("{}", strict.transform(&test)?); // [[7]]
println!("{}", fdr.transform(&test)?);    // [[7, 3]]`,
    python: `from sklearn_rust.feature_selection import chi2, SelectFdr, SelectFwe

x = [[1,1,4], [2,2,5], [1,2,3],
     [11,5,3], [12,4,4], [13,6,5]]
y = [0,0,0,1,1,1]
test = [[7,3,6]]
alpha = .05
strict = SelectFwe(chi2, alpha=alpha).fit(x, y)
fdr = SelectFdr(chi2, alpha=alpha).fit(x, y)
print("p-values:", fdr.pvalues_)
print(strict.transform(test))  # [[7.]]
print(fdr.transform(test))     # [[7. 3.]]`
  },
  {
    title: "How close is a partially observed row?",
    text: "Estimate a missing third measurement. Each donor’s distance uses only the coordinates you both observed. Multiply the sum of squared differences by the total number of columns divided by the number shared, then take the square root. An exact match takes priority over every positive distance.",
    try: "The second query shares only x with the last row, yet it gets exactly 0.10. Change 0.83 in that query to 0.02. Now remove the last training row and compare both results. What would happen if the query had no observed values?",
    imports: "impute::KNNImputer, neighbors::Weights",
    rust: `let na = f64::NAN;
let x = array![
    [0.14,0.18,0.83], [0.27,0.77,0.24], [0.48,0.37,0.60],
    [0.77,0.23,0.15], [0.83,0.79,0.95], [0.59,0.64,0.72],
    [0.35,na,0.10]
];
let fit = KNNImputer {
    weights: Weights::Distance, ..KNNImputer::new(4)
}.fit(&x)?;
let test = array![[0.72,0.69,na], [0.35,0.83,na]];
let z = fit.transform(&test)?;
println!("{:.3}", z.column(2));`,
    python: `import numpy as np
from sklearn_rust import KNNImputer

x = [[.14,.18,.83], [.27,.77,.24], [.48,.37,.60],
     [.77,.23,.15], [.83,.79,.95], [.59,.64,.72],
     [.35,np.nan,.10]]
fit = KNNImputer(n_neighbors=4, weights="distance").fit(x)
test = [[.72,.69,np.nan], [.35,.83,np.nan]]
print(fit.transform(test)[:,2].round(3))`
  },
  {
    title: "How much can you trust a prediction?",
    text: "Here x and z always move together. You can learn the sum of their slopes, but you have no evidence about the difference. Compare two queries equally far from the center. The second moves x and z in opposite directions. The standard deviation includes both uncertainty in the slopes and noise in a new observation.",
    try: "Add rows [0.3, 0.7] and [0.7, 0.3] with targets 0.46 and 0.54. Compare the standard deviations again. What happens at [0.5, 0.5], where both centered coordinates vanish?",
    imports: "linear_model::BayesianRidge",
    rust: `let x = array![
    [0.1,0.1], [0.2,0.2], [0.3,0.3], [0.4,0.4],
    [0.6,0.6], [0.7,0.7], [0.8,0.8], [0.9,0.9]
];
let y = array![-0.18,0.10,0.12,0.41,0.60,0.87,0.93,1.17];
let fit = BayesianRidge::default().fit(&x, &y)?;
let test = array![[0.25,0.25], [0.75,0.25]];
let (mean, std) = fit.predict_with_std(&test)?;
assert!(std[1] > std[0]);
println!("mean {mean:.3}, std {std:.3}");`,
    python: `from sklearn_rust import BayesianRidge

x = [[t, t] for t in [.1,.2,.3,.4,.6,.7,.8,.9]]
y = [-.18,.10,.12,.41,.60,.87,.93,1.17]
fit = BayesianRidge().fit(x, y)
test = [[.25,.25], [.75,.25]]
mean, std = fit.predict(test, return_std=True)
assert std[1] > std[0]
print(mean.round(3), std.round(3))`
  },
  {
    title: "Can you remove a distracting feature?",
    text: "Automatic relevance determination (ARD) learns a precision for each coefficient. High precision squeezes the coefficient toward zero. A feature drops out when its precision reaches the pruning threshold. Here the first feature predicts the target and the second alternates signs.",
    try: "Set the pruning threshold to 0.01. Inspect the active features and predict a new row. What value remains if every slope is zero?",
    imports: "linear_model::ARDRegression",
    rust: `let x = array![[-3.,1.],[-2.,-1.],[-1.,1.],
               [1.,1.],[2.,-1.],[3.,1.]];
let y = array![-6.1,-3.9,-2.,2.,3.9,6.1];
let fit = ARDRegression {
    threshold_lambda: 100., ..Default::default()
}.fit(&x, &y)?;
println!("precisions: {}", fit.lambda);
println!("active: {:?}", fit.active_features());
println!("{}", fit.predict(&array![[4., -1.]])?);`,
    python: `import numpy as np
from sklearn_rust import ARDRegression

x = [[-3,1],[-2,-1],[-1,1],[1,1],[2,-1],[3,1]]
y = [-6.1,-3.9,-2.,2.,3.9,6.1]
fit = ARDRegression(threshold_lambda=100).fit(x, y)
print("precisions:", fit.lambda_)
print("active:", np.flatnonzero(fit.lambda_ < fit.threshold_lambda))
print(fit.predict([[4, -1]]))`
  },
  {
    title: "Can a column predict a missing neighbor?",
    text: "The second reading is about twice the first plus one. Fill the gaps with training means, then fit one Bayesian regression per column using only known targets. Repeat until the fills stabilize. On new rows, replay those fitted models in the same order.",
    try: "Set skip_complete to true. No first readings were missing during training. Which test row now gets the training mean instead of a regression estimate?",
    imports: "impute::IterativeImputer",
    rust: `let na = f64::NAN;
let x = array![[0.,1.],[1.,3.],[2.,5.],[3.,na],[4.,9.]];
let fit = IterativeImputer {
    skip_complete: false, ..Default::default()
}.fit(&x)?;
let test = array![[na,13.], [5.,na]];
println!("rounds: {}", fit.n_iter);
println!("{:.2}", fit.transform(&test)?);`,
    python: `import numpy as np
from sklearn_rust import IterativeImputer

x = [[0,1],[1,3],[2,5],[3,np.nan],[4,9]]
fit = IterativeImputer(skip_complete=False).fit(x)
test = [[np.nan,13], [5,np.nan]]
print("rounds:", fit.n_iter_)
print(fit.transform(test).round(2))`
  },
  {
    title: "Does a larger count mean a higher rate?",
    text: "Compare quiet and busy shifts at two staffing levels. Divide incidents by shifts to get a rate, then use shifts as the sample weight. Ten shifts with one incident and a hundred with ten have the same rate, but the latter group contributes ten times as much evidence. The log link keeps every fitted rate positive.",
    try: "Change 10 shifts to 100 without changing the 12 incidents. Which fitted rate moves most? Multiply each fitted rate by its shifts and add them. Why does the total stay at 19?",
    imports: "linear_model::{GlmOptions, PoissonRegressor}",
    rust: `let x = array![[0.,0.], [1.,0.], [0.,1.], [1.,1.]];
let incidents = array![2., 12., 1., 4.];
let shifts = array![40., 10., 40., 40.];
let rates = &incidents / &shifts;
let model = PoissonRegressor(GlmOptions {
    alpha: 0., tol: 1e-10, ..Default::default()
});
let fit = model.fit_with_sample_weight(&x, &rates, &shifts)?;
let fitted = fit.predict(&x)?;
println!("{fitted:.3}, total {:.2}", fitted.dot(&shifts));`,
    python: `import numpy as np
from sklearn_rust import PoissonRegressor

x = [[0,0], [1,0], [0,1], [1,1]]
incidents = np.array([2, 12, 1, 4])
shifts = np.array([40, 10, 40, 40])
rates = incidents / shifts
model = PoissonRegressor(alpha=0, tol=1e-10)
fit = model.fit(x, rates, sample_weight=shifts)
fitted = fit.predict(x)
print(fitted.round(3), "total", round(fitted @ shifts, 2))`
  },
  {
    title: "How much does a random map distort distance?",
    text: "Four rows each have 16 entries of 0.25 in separate blocks. Their lengths are one and every squared distance is two. Project 256 columns to eight with a seeded sparse map. Compare the first and third rows: a ratio of 1 means their squared distance survived exactly.",
    try: "Try 32 and 128 dimensions with the same seed. Does the error always decrease for this pair? Compare the number of stored values with the original 64. A smaller width need not mean fewer stored values.",
    imports: "csr::CsrMatrix, random_projection::SparseRandomProjection",
    rust: `let x = CsrMatrix::new(
    (4, 256), vec![0, 16, 32, 48, 64],
    (0..64).collect(), vec![0.25; 64],
)?;
let fit = SparseRandomProjection::new(8).fit(&x)?;
let z = fit.transform_sparse(&x)?;
let rows = z.to_dense(); // only the small output
let d = &rows.row(0) - &rows.row(2);
println!("ratio {:.3}, stored {}", d.dot(&d)/2., z.nnz());`,
    python: `import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import SparseRandomProjection

x = csr_matrix((np.full(64, .25), np.arange(64),
                [0, 16, 32, 48, 64]), shape=(4, 256))
fit = SparseRandomProjection(n_components=8, random_state=0)
z = fit.fit_transform(x)
d = z[0] - z[2]
print("ratio", round(d.multiply(d).sum()/2, 3), "stored", z.nnz)`
  },
  {
    title: "Keep the offset or the variation?",
    text: "Each training row has a first coordinate of 10. PCA subtracts the mean and keeps the vertical spread. Truncated SVD keeps the larger horizontal offset instead. Reconstruct a held-out point after compressing it to one number.",
    try: "Change every 10 to 1, including in the query. Compare the two reconstructions, then move the slider in the projection lab.",
    imports: "decomposition::{PCA, TruncatedSVD}",
    rust: `let x = array![[10., -2.], [10., 0.], [10., 2.]];
let test = array![[10., 3.]];
let pca = PCA::new(1).fit_matrix(&x)?;
let svd = TruncatedSVD::new(1).fit_matrix(&x)?;
for fit in [pca, svd] {
    let z = fit.transform(&test)?;
    println!("{:?}", fit.inverse_transform(&z)?);
}`,
    python: `from sklearn_rust import PCA, TruncatedSVD

x = [[10, -2], [10, 0], [10, 2]]
test = [[10, 3]]
for model in [PCA(1), TruncatedSVD(1)]:
    z = model.fit(x).transform(test)
    print(model.inverse_transform(z))`
  },
  {
    title: "Why does a moving center lag behind?",
    text: "The first batch puts two rows in each cluster. The next one adds a single row per group. Each new row gets one third of the updated mean. The centers move from 3 and 13 to 4 and 14, even though the new observations were 6 and 16.",
    try: "Give the new rows weight 2 each. Predict how far the centers move. What happens if you repeat the same update ten times?",
    imports: "cluster::MiniBatchKMeans",
    rust: `let x = array![[2.], [4.], [12.], [14.]];
let mut fit = MiniBatchKMeans::new(2).partial_fit(&x)?;
let next = array![[6.], [16.]];
fit.partial_fit_with_sample_weight(&next, &array![1., 1.])?;
println!("Centers: {}", fit.centers());
println!("Weights: {}", fit.counts());`,
    python: `from sklearn_rust import MiniBatchKMeans

x = [[2], [4], [12], [14]]
fit = MiniBatchKMeans(2, random_state=0).partial_fit(x)
fit.partial_fit([[6], [16]], sample_weight=[1, 1])
print("Centers:", fit.cluster_centers_)
print("Weights:", fit._counts)`
  },
  {
    title: "Can a tree skip the closest center?",
    text: "The first split compares centers 2 and 20, with a boundary at 11. Later the left group splits into 0 and 4. The query 11.5 follows the right branch to 20, although the nearest final center is 4. The two predictions use different rules.",
    try: "Change the query to 10.5, then to 12.5. Between which two values do the tree and the flat search disagree?",
    imports: "cluster::BisectingKMeans",
    rust: `let x = array![[0.], [0.], [4.], [4.], [20.], [20.]];
let cfg = BisectingKMeans { n_init: 4,
    ..BisectingKMeans::new(3) };
let fit = cfg.fit(&x)?;
let q = array![[11.5]];
let tree = fit.predict(&q)?[0];
let flat = fit.leaves.predict(&q)?[0];
println!("{} vs {}", fit.centers[[tree, 0]],
    fit.centers[[flat, 0]]);`,
    python: `from sklearn_rust import BisectingKMeans

x = [[0], [0], [4], [4], [20], [20]]
fit = BisectingKMeans(3, n_init=4, random_state=0).fit(x)
q = [[11.5]]
tree = fit.predict(q)[0]
flat = fit.transform(q)[0].argmin()
print(fit.cluster_centers_[[tree, flat], 0])`
  },
  {
    title: "What if a seed starts outside the crowd?",
    text: "The seed at 0 sees 0 and 1. After moving to their mean, 0.5, it also sees 2, so it moves to 1. A second seed settles at 8.5. With cluster_all disabled, the training point 30 stays unassigned. Asking for a prediction still returns the nearest mode.",
    try: "Add a seed at 30. Does an isolated observation need any neighbors other than itself to become a mode?",
    imports: "cluster::MeanShift",
    rust: `let x = array![[0.], [1.], [2.], [8.], [9.], [30.]];
let cfg = MeanShift {
    seeds: Some(array![[0.], [9.]]),
    cluster_all: false, ..MeanShift::new(1.5)
};
let fit = cfg.fit(&x)?;
println!("Modes: {}", fit.centers());
println!("Training: {}", fit.labels);
println!("New: {}", fit.predict(&array![[30.]])?);`,
    python: `from sklearn_rust import MeanShift

x = [[0], [1], [2], [8], [9], [30]]
fit = MeanShift(bandwidth=1.5, seeds=[[0], [9]],
                cluster_all=False).fit(x)
print("Modes:", fit.cluster_centers_)
print("Training:", fit.labels_)
print("New:", fit.predict([[30]]))`
  },
  {
    title: "Could an actual row stand in for a group?",
    text: "Each row sends evidence for possible representatives, called exemplars. Similarity is negative squared distance. The diagonal holds a preference for representing yourself. With preference −9 the chosen rows are (1, 1) and (10, 1).",
    try: "Raise preference to −0.1. Compare the number of representatives and the number of message updates. How many similarities must be stored for 10,000 rows?",
    imports: "cluster::{AffinityPropagation, Preference}",
    rust: `let x = array![[0.,1.], [1.,1.], [2.,1.],
               [10.,0.], [10.,1.], [10.,2.]];
let cfg = AffinityPropagation {
    preference: Preference::Shared(-9.),
    seed: 3, ..Default::default()
};
let fit = cfg.fit(&x)?;
println!("Rows: {:?}", fit.center_indices);
println!("Steps: {}", fit.iterations);`,
    python: `from sklearn_rust import AffinityPropagation

x = [[0,1], [1,1], [2,1], [10,0], [10,1], [10,2]]
fit = AffinityPropagation(preference=-9, random_state=3).fit(x)
print("Rows:", fit.cluster_centers_indices_)
print("Steps:", fit.n_iter_)`
  },
  {
    title: "Can you change the number of groups without fitting again?",
    text: "Ward joins the pair that adds the least squared error. Here the first two merge heights are 2 and 3. A cut at exactly 3 admits only the first merge: 7 and 10 remain separate. A count cut at two groups admits both.",
    try: "Set the distance to 3.01. Inspect the last merge height. Half its square is the extra error from replacing two means with one.",
    imports: "cluster::{AgglomerativeClustering, TreeCut}",
    rust: `let x = array![[0.], [2.], [7.], [10.]];
let fit = AgglomerativeClustering::new(2).fit(&x)?;
let cut = fit.tree.cut(TreeCut::Distance(3.))?;
println!("Heights: {}", fit.tree.distances());
println!("Two groups: {}", fit.labels);
println!("Below 3: {cut}");`,
    python: `from sklearn_rust import AgglomerativeClustering

fit = AgglomerativeClustering(2, compute_distances=True)
fit.fit([[0], [2], [7], [10]])
print("Heights:", fit.distances_)
print("Two groups:", fit.labels_)
print("Below 3:", fit.cut(distance_threshold=3))`
  },
  {
    title: "Which sensors can share a column?",
    text: "Treat each sensor’s history as one observation. Sensors 1 and 3 move together, as do 2 and 4. The fitted groups reduce four readings to two means. The inverse repeats each mean in its original positions, giving 3, 12, 3, 12.",
    try: "Change the first new reading from 0 to 6. Which two reconstructed columns change? Compare the result with fitting three groups.",
    imports: "cluster::FeatureAgglomeration",
    rust: `let x = array![[0.,20.,1.,21.], [1.,22.,0.,23.],
               [0.,18.,1.,19.]];
let fit = FeatureAgglomeration::new(2).fit(&x)?;
let z = fit.transform(&array![[0.,11.,6.,13.]])?;
println!("Means: {z}");
println!("Restored: {}", fit.inverse_transform(&z)?);`,
    python: `from sklearn_rust import FeatureAgglomeration

x = [[0,20,1,21], [1,22,0,23], [0,18,1,19]]
fit = FeatureAgglomeration(2).fit(x)
z = fit.transform([[0,11,6,13]])
print("Means:", z)
print("Restored:", fit.inverse_transform(z))`
  },
  {
    title: "How many readings must you keep?",
    text: "BIRCH stores a count, a mean and a measure of spread for each small group. With radius limit 1, the pairs (0, 2), (8, 10) and (20, 22) fit exactly. The final Ward step sees just three centers. It groups 1 with 9 and leaves 21 separate.",
    try: "Lower the limit to 0.99. Look at the sizes before running Ward. Does the final partition change when the number of summaries doubles?",
    imports: "cluster::Birch",
    rust: `let cfg = Birch { n_clusters: None, ..Birch::new(1.) };
let mut fit = cfg.partial_fit(&array![[0.],[8.],[20.]])?;
fit.partial_fit(&array![[2.],[10.],[22.]])?;
println!("Sizes: {}", fit.subcluster_sizes());
fit.finalize(Some(2))?;
println!("Groups: {}", fit.subcluster_labels());`,
    python: `from sklearn_rust import Birch

fit = Birch(threshold=1, n_clusters=None)
fit.partial_fit([[0], [8], [20]])
fit.partial_fit([[2], [10], [22]])
print("Sizes:", fit.subcluster_sizes_)
fit.set_params(n_clusters=2).partial_fit()
print("Groups:", fit.subcluster_labels_)`
  },
  {
    title: "How can one ordering reveal two neighborhoods?",
    text: "The rows alternate between two streets. OPTICS visits 0, 1 and 2 before jumping to 10. An infinite reachability value starts each disconnected stretch. Xi reports inclusive spans in visit order; a fixed-radius cut returns labels in input order. The isolated 50 gets −1.",
    try: "Try cutting at 0.99 and then at 1. A point counts itself toward the two neighbors needed for a core point.",
    imports: "cluster::OPTICS",
    rust: `let x = array![[0.],[10.],[1.],[11.],[2.],[12.],[50.]];
let graph = OPTICS { max_eps: 2.,
    ..OPTICS::new(2) }.graph(&x)?;
println!("Visit IDs: {}", graph.ordering());
println!("Spans: {:?}", graph.xi(0.05, None, true)?.hierarchy);
println!("Groups: {}", graph.dbscan(1.)?);`,
    python: `from sklearn_rust import OPTICS

x = [[0], [10], [1], [11], [2], [12], [50]]
fit = OPTICS(min_samples=2, max_eps=2).fit(x)
print("Visit IDs:", fit.ordering_)
print("Spans:", fit.cluster_hierarchy_)
print("Groups:", fit.dbscan_clustering(1))`
  },
  {
    title: "Does every member belong equally?",
    text: "HDBSCAN follows groups as the density requirement rises. In the first group, 0 and 1 stay together down to distance 1. The point at 3 leaves at distance 2, so its relative strength is ½. The distant 47 leaves before either group forms.",
    try: "Compare tree cuts at 2 and 2.1. This version of DBSCAN uses a strict distance cut and leaves out border points.",
    imports: "cluster::HDBSCAN",
    rust: `let x = array![[0.],[1.],[3.],[13.],[15.],[16.],[47.]];
let fit = HDBSCAN::new(2).fit(&x)?;
println!("Groups: {}", fit.labels);
println!("Strengths: {}", fit.probabilities);
println!("Cut: {}", fit.dbscan_clustering(2., 2)?);`,
    python: `from sklearn_rust import HDBSCAN

x = [[0], [1], [3], [13], [15], [16], [47]]
fit = HDBSCAN(min_cluster_size=2).fit(x)
print("Groups:", fit.labels_)
print("Strengths:", fit.probabilities_)
print("Cut:", fit.dbscan_clustering(2, min_cluster_size=2))`
  },
  {
    title: "Can links tell you where a point belongs?",
    text: "Four stops form a path. A 1 marks a direct link and a 0 means no link. The first graph coordinate is constant, so spectral embedding drops it. The next coordinate orders the stops along the path, possibly in reverse. Its Laplacian eigenvalue is 0.5.",
    try: "Connect the two ends by setting the top-right and bottom-left entries to 1. Why is a circle harder to represent in a single coordinate?",
    imports: "manifold::{SpectralEmbedding, SpectralAffinity}, metrics::pairwise::Kernel",
    rust: `let links = array![[0.,1.,0.,0.], [1.,0.,1.,0.],
                   [0.,1.,0.,1.], [0.,0.,1.,0.]];
let cfg = SpectralEmbedding {
    affinity: SpectralAffinity::Kernel(Kernel::Precomputed),
    ..SpectralEmbedding::new(1)
};
let fit = cfg.fit(&links)?;
println!("Map: {}", fit.embedding);
println!("Eigenvalue: {}", fit.eigenvalues);`,
    python: `from sklearn_rust import SpectralEmbedding

links = [[0,1,0,0], [1,0,1,0], [0,1,0,1], [0,0,1,0]]
fit = SpectralEmbedding(1, affinity="precomputed").fit(links)
print("Map:", fit.embedding_)
print("Eigenvalue:", fit.eigenvalues_)`
  },
  {
    title: "What if two groups have the same center?",
    text: "Build two concentric rings, each with 20 points. The five nearest rows, including the point itself, stay on the same ring. The graph has two connected components. A pivoted QR factorization finds representative directions and separates the rings.",
    try: "Increase the neighbor count to 15. Compare the number of inner and outer points that keep the first point’s label.",
    imports: "Matrix, cluster::{AssignLabels, SpectralAffinity, SpectralClustering}",
    rust: `let x = Matrix::from_shape_fn((40, 2), |(i,j)| {
    let t = std::f64::consts::TAU * (i%20) as f64 / 20.;
    let r = if i < 20 { 0.3 } else { 1. };
    r * if j == 0 { t.cos() } else { t.sin() }
});
let cfg = SpectralClustering {
    affinity: SpectralAffinity::NearestNeighbors(5),
    assign_labels: AssignLabels::ClusterQr,
    ..SpectralClustering::new(2)
};
println!("Rings: {}", cfg.fit_predict(&x)?);`,
    python: `import numpy as np
from sklearn_rust import SpectralClustering

t = np.arange(20) * (2*np.pi/20)
circle = np.column_stack([np.cos(t), np.sin(t)])
x = np.vstack([.3*circle, circle])
cfg = SpectralClustering(2, affinity="nearest_neighbors",
                          n_neighbors=5, assign_labels="cluster_qr")
print("Rings:", cfg.fit_predict(x))`
  },
  {
    title: "Which readers and topics go together?",
    text: "Each row is a reader. Each column counts visits to a topic. The first two readers favor topics 1 and 3. Co-clustering gives those readers and those topics the same label by grouping both sides of one graph.",
    try: "Swap columns 1 and 2. Check which assignments move. For separate numbers of reader and topic groups, try SpectralBiclustering.",
    imports: "cluster::SpectralCoclustering",
    rust: `let visits = array![[9.,1.,8.,1.], [8.,1.,9.,1.],
                    [1.,8.,1.,9.], [1.,9.,1.,8.]];
let fit = SpectralCoclustering(2).fit(&visits)?;
println!("Readers: {}", fit.row_labels);
println!("Topics: {}", fit.column_labels);`,
    python: `from sklearn_rust import SpectralCoclustering

visits = [[9,1,8,1], [8,1,9,1], [1,8,1,9], [1,9,1,8]]
fit = SpectralCoclustering(2).fit(visits)
print("Readers:", fit.row_labels_)
print("Topics:", fit.column_labels_)`
  },
  {
    title: "Can distances alone recover a triangle?",
    text: "A surveyor reports side lengths of 3, 4 and 5. Classical multidimensional scaling squares the distances, subtracts row and column means, adds back the overall mean and multiplies by −½. That gives inner products for a centered map. Two eigenvectors recover the triangle.",
    try: "Compute the distance between the first and third rows. It should be 4. Request just one coordinate and check which lengths change.",
    imports: "manifold::ClassicalMDS",
    rust: `let d = array![[0.,3.,4.],[3.,0.,5.],[4.,5.,0.]];
let fit = ClassicalMDS(2).fit(&d)?;
let z = fit.embedding;
let side = &z.row(0) - &z.row(2);
println!("Coordinates: {z}");
println!("Side: {:.3}", side.dot(&side).sqrt());`,
    python: `import numpy as np
from sklearn_rust import ClassicalMDS

d = [[0,3,4],[3,0,5],[4,5,0]]
fit = ClassicalMDS(2, metric="precomputed").fit(d)
z = fit.embedding_
print("Coordinates:", z)
print("Side:", np.linalg.norm(z[0] - z[2]))`
  },
  {
    title: "How much distortion does a flat map introduce?",
    text: "Four landmarks are equally distant from one another. A regular tetrahedron fits them exactly in three dimensions. A plane cannot. Metric MDS repeatedly updates the coordinates to reduce stress: the sum of squared differences between requested and achieved distances over all pairs.",
    try: "Change the dimension from 2 to 3. Then use a random start and compare the number of iterations with a classical start.",
    imports: "manifold::{MDS, DistanceMetric}",
    rust: `let d = array![[0.,1.,1.,1.],[1.,0.,1.,1.],
               [1.,1.,0.,1.],[1.,1.,1.,0.]];
let cfg = MDS { metric: DistanceMetric::Precomputed,
    ..MDS::new(2) };
let fit = cfg.fit(&d)?;
println!("Stress: {:.5}", fit.stress);
println!("Steps: {}", fit.iterations);`,
    python: `from sklearn_rust import MDS

d = [[0,1,1,1],[1,0,1,1],[1,1,0,1],[1,1,1,0]]
fit = MDS(2, metric="precomputed").fit(d)
print("Stress:", fit.stress_)
print("Steps:", fit.n_iter_)`
  },
  {
    title: "Two stops are close on a map. How far apart is the walk?",
    text: "Follow a U-shaped path in unit steps. The straight line between the first and last stops measures 2, but walking the trail takes 6. Isomap links nearby stops and measures shortest paths through those links. A line can represent every walking distance here.",
    try: "Raise the radius to 2. What is the new shortest path from start to finish? Check whether one coordinate still captures all the distances.",
    imports: "manifold::{Isomap, IsomapNeighbors}",
    rust: `let x = array![[0.,0.],[1.,0.],[2.,0.],[2.,1.],
               [2.,2.],[1.,2.],[0.,2.]];
let cfg = Isomap {
    neighbors: IsomapNeighbors::Radius(1.),
    ..Isomap::new(1)
};
let fit = cfg.fit(&x)?;
println!("Walk: {}", fit.dist_matrix[[0,6]]);
println!("Error: {:.5}", fit.reconstruction_error());`,
    python: `from sklearn_rust import Isomap

x = [[0,0],[1,0],[2,0],[2,1],[2,2],[1,2],[0,2]]
cfg = Isomap(n_components=1, n_neighbors=None, radius=1)
fit = cfg.fit(x)
print("Walk:", fit.dist_matrix_[0,6])
print("Error:", fit.reconstruction_error())`
  },
  {
    title: "Where does a new stop belong on a learned route?",
    text: "Locally linear embedding represents each training stop as a weighted combination of neighbors. The weights sum to one. The map tries to preserve these combinations with one coordinate per stop. For a new stop, fit its weights in the original space and reuse them on the map.",
    try: "The new stop is halfway between the first two. Compare its coordinate with the mean of their coordinates. What changes with three neighbors?",
    imports: "manifold::LocallyLinearEmbedding",
    rust: `let x = array![[0.,0.],[1.,0.],[2.,0.],
               [3.,0.5],[4.,1.5],[5.,3.]];
let cfg = LocallyLinearEmbedding {
    n_neighbors: 2, ..LocallyLinearEmbedding::new(1)
};
let fit = cfg.fit(&x)?;
let z = fit.transform(&array![[0.5,0.]])?;
println!("Training: {}", fit.embedding);
println!("Midpoint: {z}");`,
    python: `from sklearn_rust import LocallyLinearEmbedding

x = [[0,0],[1,0],[2,0],[3,.5],[4,1.5],[5,3]]
cfg = LocallyLinearEmbedding(n_neighbors=2, n_components=1)
fit = cfg.fit(x)
print("Training:", fit.embedding_)
print("Midpoint:", fit.transform([[.5,0]]))`
  },
  {
    title: "Can you trust the nearest neighbors in a t-SNE plot?",
    text: "Map a three-dimensional helix to a plane. Perplexity controls the scale at which t-SNE measures similarity. Trustworthiness asks a separate question: were the five closest neighbors on the map also close in the original features? A score of 1 means no intrusions at that scale.",
    try: "Compare perplexities 4 and 20, holding the scoring neighborhood at five. A wide gap between two islands need not mean that they were far apart in the original space.",
    imports: "Matrix, manifold::{TSNE, DistanceMetric, trustworthiness}",
    rust: `let x = Matrix::from_shape_fn((60,3), |(i,j)| {
    let t = 0.18*i as f64;
    [t.cos(), t.sin(), t/4.][j]
});
let cfg = TSNE { perplexity: 8., max_iter: 500,
    ..TSNE::new(2) };
let z = cfg.fit_transform(&x)?;
let t = trustworthiness(&x, &z, 5, DistanceMetric::Euclidean)?;
println!("Trustworthiness: {t:.3}");`,
    python: `import numpy as np
from sklearn_rust.manifold import TSNE, trustworthiness

t = .18 * np.arange(60)
x = np.column_stack([np.cos(t), np.sin(t), t/4])
z = TSNE(2, perplexity=8, max_iter=500).fit_transform(x)
print("Trustworthiness:", trustworthiness(x, z, n_neighbors=5))`
  },
  {
    title: "Which pair of readings moves together the most?",
    text: "Two instruments record two signals each. Their first channels agree perfectly. The second channels agree less closely, but have a larger range. With scaling off, PLSSVD picks the pair of unit directions with the largest sample covariance.",
    try: "Set scale to true. Dividing each channel by its own standard deviation changes which signal comes first. In the 3D lab, find the gain where the leading pair switches.",
    imports: "cross_decomposition::PLSSVD",
    rust: `let x = array![[1.,2.], [1.,-2.], [-1.,2.], [-1.,-2.]];
let y = array![[1.,3.], [1.,-3.], [-1.,-1.], [-1.,1.]];
let fit = PLSSVD { n_components: 2, scale: false }.fit(&x,&y)?;
let a = fit.transform(&x)?;
let b = fit.transform_targets(&y)?;
println!("Covariances: {}", a.t().dot(&b) / 3.);`,
    python: `from sklearn_rust import PLSSVD

x = [[1,2], [1,-2], [-1,2], [-1,-2]]
y = [[1,3], [1,-3], [-1,-1], [-1,1]]
a, b = PLSSVD(2, scale=False).fit_transform(x, y)
print("Covariances:", a.T @ b / 3)`
  },
  {
    title: "Which signals agree after correcting for scale?",
    text: "Use the same four observations as in the covariance lesson. Canonical correlation analysis (CCA) scores each pair relative to its own variation. The two identical channels have a correlation of 1, even though their covariance is smaller.",
    try: "Multiply the second column of both instruments by 10. Compare the leading correlation with the covariance in the previous lesson. Test on fresh pairs before treating a high training correlation as evidence.",
    imports: "cross_decomposition::CCA",
    rust: `let x = array![[1.,2.], [1.,-2.], [-1.,2.], [-1.,-2.]];
let y = array![[1.,3.], [1.,-3.], [-1.,-1.], [-1.,1.]];
let mut cfg = CCA::new(2);
cfg.options.scale = false;
let fit = cfg.fit(&x,&y)?;
let a = fit.x.scores.column(0);
let b = fit.y.scores.column(0);
let r = a.dot(&b) / (a.dot(&a)*b.dot(&b)).sqrt();
println!("First correlation: {r:.3}");`,
    python: `import numpy as np
from sklearn_rust import CCA

x = [[1,2], [1,-2], [-1,2], [-1,-2]]
y = [[1,3], [1,-3], [-1,-1], [-1,1]]
a, b = CCA(2, scale=False).fit_transform(x, y)
print("First correlation:", np.corrcoef(a[:,0], b[:,0])[0,1])`
  },
  {
    title: "Can two sensor readings predict two lab measurements?",
    text: "Each input row describes a liquid sample. PLS regression finds a predictor score and subtracts what it explains from both the sensor readings and the lab results. The next score learns from the residuals. Only sensor readings are needed at prediction time.",
    try: "Fit one component and compare the prediction with the two-component answer of 2.75 and 3.5. PLSCanonical uses a separate target score when removing the first component.",
    imports: "cross_decomposition::PLSRegression",
    rust: `let x = array![[0.,0.], [1.,0.], [0.,1.], [1.,1.]];
let y = array![[1.,2.], [3.,3.], [2.,5.], [4.,6.]];
let fit = PLSRegression::new(2).fit(&x,&y)?;
println!("{}", fit.predict(&array![[0.75,0.25]])?);`,
    python: `from sklearn_rust import PLSRegression

x = [[0,0], [1,0], [0,1], [1,1]]
y = [[1,2], [3,3], [2,5], [4,6]]
fit = PLSRegression(2).fit(x, y)
print(fit.predict([[.75,.25]]))`
  },
  {
    title: "Can two weak slopes keep a feature?",
    text: "These targets have slopes 3 and 4. Two separate Lasso fits at α = 4 would erase both. Multi-task Lasso looks at their length, √(3² + 4²) = 5. Shrinking by 4 leaves length 1 in the original direction, with slopes 0.6 and 0.8.",
    try: "Raise α to 5, then double the second target. Because the two tasks share a penalty, changing the units of one target can affect both slopes.",
    imports: "linear_model::MultiTaskLasso",
    rust: `let x = array![[-1.], [1.]];
let y = array![[-3.,-4.], [3.,4.]];
let fit = MultiTaskLasso::new().with_alpha(4.).fit(&x,&y)?;
println!("Slopes: {}", fit.coef.column(0));`,
    python: `from sklearn_rust import MultiTaskLasso

x = [[-1], [1]]
y = [[-3,-4], [3,4]]
fit = MultiTaskLasso(alpha=4).fit(x, y)
print("Slopes:", fit.coef_[:,0])`
  },
  {
    title: "Which penalty predicts held-out rows best?",
    text: "Reserve two rows at a time, fit on the remaining six and record the mean squared prediction error. Each row of the error table tests one penalty across four folds. The model with the lowest mean error is refit on all eight rows.",
    try: "Change the two largest targets and compare the chosen penalty. Keep a separate test set if you need an unbiased estimate of the selected model’s performance.",
    imports: "linear_model::{LassoCV, PathOptions, AlphaGrid}",
    rust: `let x = array![[-1.],[1.],[-2.],[2.],[-1.],[1.],[-2.],[2.]];
let y = array![-1.,2.,-4.,3.,-1.,1.,-3.,5.];
let options = PathOptions {
    cv: 4, alphas: AlphaGrid::Fixed(vec![1.,0.2,0.01]),
    ..Default::default()
};
let fit = LassoCV { options, positive: false }.fit(&x,&y)?;
println!("α = {}\\n{}", fit.alpha, fit.paths[0].mse);`,
    python: `from sklearn_rust import LassoCV

x = [[-1],[1],[-2],[2],[-1],[1],[-2],[2]]
y = [-1,2,-4,3,-1,1,-3,5]
fit = LassoCV(cv=4, alphas=[1.,.2,.01]).fit(x, y)
print("α =", fit.alpha_)
print(fit.mse_path_)`
  },
  {
    title: "Can a model explain all the variation and still be wrong?",
    text: "The model overpredicts every value by one. The residuals have zero variance, so explained variance is 1. R² also counts the constant error. Its value is 1 − 3/8 = 0.625.",
    try: "Replace the predictions with [1, 2, 3]. Now the residuals average zero, so the scores agree. For streaming data, merge the summaries before computing either score.",
    imports: "metrics::native::{RegressionMetric, RegressionStats}",
    rust: `let y = array![0., 2., 4.];
let pred = array![1., 3., 5.];
let stats = RegressionStats::from_vectors(&y, &pred)?;
println!("{}", stats.score(RegressionMetric::ExplainedVariance)?);
println!("{}", stats.score(RegressionMetric::R2)?);`,
    python: `from sklearn_rust.metrics import explained_variance_score, r2_score

y, pred = [0, 2, 4], [1, 3, 5]
print(explained_variance_score(y, pred))
print(r2_score(y, pred))`
  },
  {
    title: "What if you can measure only two features?",
    text: "Each column stands for a sensor. Orthogonal matching pursuit picks the sensor most correlated with the current error, then refits all selected slopes together. These three sensor columns are orthogonal. A budget of two recovers columns 0 and 2, counting from zero.",
    try: "Set the budget to one. Then multiply column 2 by ten without changing the target. The order can change because the search uses raw inner products. Scale features first when their units are arbitrary.",
    imports: "linear_model::OrthogonalMatchingPursuit",
    rust: `let x = array![[1.,1.,1.], [1.,-1.,-1.],
               [-1.,1.,-1.], [-1.,-1.,1.]];
let y = array![2.,4.,0.,-2.];
let fit = OrthogonalMatchingPursuit::new()
    .with_n_nonzero_coefs(2).fit(&x,&y)?;
println!("Order: {:?}, slopes: {}", fit.active, fit.coef);`,
    python: `from sklearn_rust import OrthogonalMatchingPursuit

x = [[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]]
fit = OrthogonalMatchingPursuit(n_nonzero_coefs=2)
fit.fit(x, [2,4,0,-2])
print("Slopes:", fit.coef_)`
  },
  {
    title: "Can a selected feature leave and come back?",
    text: "The columns move together, so they compete to explain the same variation. Least-angle Lasso traces a sequence of turning points called knots. The first slope starts positive, drops to zero at α = 0.6, then re-enters with a negative sign below 0.2.",
    try: "Read the coefficient matrix from left to right. Refit at α = 0.1, between the last two knots. The slopes should be −0.3 and 1.3. Try a positivity constraint to prevent the sign change.",
    imports: "linear_model::LassoLars",
    rust: `let x = array![[-3.,-1.], [-1.,-1.], [1.,1.], [3.,1.]];
let y = array![-0.2,-1.4,1.4,0.2];
let path = LassoLars::new().with_alpha(0.).fit(&x,&y)?;
println!("Penalties: {}", path.alphas);
println!("Slopes: {}", path.coefficients());`,
    python: `from sklearn_rust import LassoLars

x = [[-3,-1], [-1,-1], [1,1], [3,1]]
fit = LassoLars(alpha=0).fit(x, [-.2,-1.4,1.4,.2])
print("Penalties:", fit.alphas_)
print("Slopes:", fit.coef_path_)`
  },
  {
    title: "How far can one reading pull the line?",
    text: "Six readings rise by about two units per step. A seventh jumps to 60. Squared error gives that large residual a strong pull. Huber regression estimates a noise scale and caps the pull of each residual once its absolute value exceeds ε times the scale.",
    try: "Change 60 to 600. Compare how much each slope moves. The Huber flag describes a large residual under this model; it does not establish that a reading is wrong.",
    imports: "linear_model::{LinearRegression, HuberRegressor}",
    rust: `let x = array![[0.],[1.],[2.],[3.],[4.],[5.],[6.]];
let y = array![1.,3.2,4.8,7.1,8.9,11.,60.];
let ols = LinearRegression.fit(&x,&y)?;
let fit = HuberRegressor::default().fit(&x,&y)?;
println!("Slopes: {} vs {}", ols.coef[0], fit.coef[0]);
println!("Clipped: {:?}", fit.outliers);`,
    python: `from sklearn_rust import LinearRegression, HuberRegressor

x = [[i] for i in range(7)]
y = [1,3.2,4.8,7.1,8.9,11,60]
fit = HuberRegressor().fit(x, y)
print("Slopes:", LinearRegression().fit(x,y).coef_, fit.coef_)
print("Clipped:", fit.outliers_)`
  },
  {
    title: "How many readings support the same line?",
    text: "Two readings determine a candidate line. RANSAC counts all readings within half a unit of it, then refits on the largest group it found. The reported mask records that group before the refit. Compare it with the residual flags in the Huber lesson.",
    try: "Lower the error limit to 0.05. How many points remain? A threshold smaller than the normal sensor noise can exclude useful observations.",
    imports: "linear_model::RANSACRegressor",
    rust: `let x = array![[0.],[1.],[2.],[3.],[4.],[5.],[6.]];
let y = array![1.,3.2,4.8,7.1,8.9,11.,60.];
let fit = RANSACRegressor::new().with_random_state(7)
    .with_residual_threshold(0.5).fit(&x,&y)?;
println!("Inliers: {:?}", fit.inlier_mask);
println!("Slope: {}", fit.coef[0]);`,
    python: `from sklearn_rust import RANSACRegressor

x = [[i] for i in range(7)]
y = [1,3.2,4.8,7.1,8.9,11,60]
fit = RANSACRegressor(random_state=7, residual_threshold=.5).fit(x, y)
print("Inliers:", fit.inlier_mask_)
print("Slope:", fit.estimator_.coef_[0])`
  },
  {
    title: "What is the middle of 21 different lines?",
    text: "Seven readings give 21 pairs. Theil–Sen fits each pair and treats its intercept and slope as a point. It finds the point with the smallest total Euclidean distance to these estimates. Only six of the 21 pairs include the final, unusually high reading.",
    try: "Replace 60 with 600, then compare the slope to the ordinary least-squares fit from the Huber example. With more predictors, check how many rows are needed per subset before counting the combinations.",
    imports: "linear_model::{TheilSenRegressor, TheilSenOptions}",
    rust: `let x = array![[0.],[1.],[2.],[3.],[4.],[5.],[6.]];
let y = array![1.,3.2,4.8,7.1,8.9,11.,60.];
let fit = TheilSenRegressor::default()
    .fit_with_options(&x,&y,TheilSenOptions::default())?;
println!("{} lines, slope {}", fit.n_subpopulation, fit.coef[0]);`,
    python: `from sklearn_rust import TheilSenRegressor

x = [[i] for i in range(7)]
y = [1,3.2,4.8,7.1,8.9,11,60]
fit = TheilSenRegressor(tol=1e-9).fit(x, y)
print(fit.n_subpopulation_, "lines, slope", fit.coef_[0])`
  },
  {
    title: "How well would we predict a row we never saw?",
    text: "The fifth reading looks high. RidgeCV estimates its squared prediction error as if we had left it out of training. Each column represents a penalty. The winning penalty minimizes the average error over all omitted rows. The fit reuses a single matrix decomposition.",
    try: "Change 12 to 5. Compare the fifth row’s errors and the selected penalty. For ordered time series, reserve future observations instead of leaving out individual rows.",
    imports: "linear_model::RidgeCV",
    rust: `let x = array![[0.],[1.],[2.],[3.],[4.],[5.]];
let y = array![1.,2.,3.,4.,12.,6.];
let mut grid = RidgeCV::new([0.1,1.,10.,100.]);
grid.store_cv_results = true;
let fit = grid.fit(&x,&y)?;
let errors = fit.cv_results.as_ref().unwrap();
println!("α = {}, row 5: {}", fit.alpha[0], errors.index_axis(sklearn_rust::Axis(0),4));`,
    python: `from sklearn_rust import RidgeCV

x = [[i] for i in range(6)]
y = [1,2,3,4,12,6]
fit = RidgeCV(alphas=[.1,1,10,100], store_cv_results=True).fit(x, y)
print("α =", fit.alpha_, "row 5:", fit.cv_results_[4])`
  },
  {
    title: "Can a linear classifier draw a circle?",
    text: "Use squared distance from the center as the only feature. Ridge fits targets −1 and +1. A positive score chooses the second class. A single threshold on squared distance becomes a circle in the original plane. The signed score is not a probability.",
    try: "Replace the first three weights by 1. Compare the scores, especially the one at squared distance 0.65. Can you find the boundary by solving intercept + slope × distance² = 0?",
    imports: "linear_model::RidgeClassifier",
    rust: `let x = array![[0.],[0.2],[0.4],[0.8],[1.],[1.5]];
let y = array![1,1,1,0,0,0];
let w = array![3.,3.,3.,1.,1.,1.];
let fit = RidgeClassifier::new(0.5)
    .fit_with_sample_weight(&x,&y,&w)?;
let test = array![[0.1],[0.65],[1.2]];
println!("{}", fit.decision_function(&test)?);`,
    python: `from sklearn_rust import RidgeClassifier

x = [[0],[.2],[.4],[.8],[1],[1.5]]
y = [1,1,1,0,0,0]
w = [3,3,3,1,1,1]
fit = RidgeClassifier(alpha=.5).fit(x, y, sample_weight=w)
print(fit.decision_function([[.1],[.65],[1.2]]))`
  },
  {
    title: "Does a correct label mean a good probability?",
    text: "Predicting 51% or 99% gives the same class. Log loss distinguishes them and charges more for confident errors. Here we compare three penalties on two stratified folds. The largest mean negative log loss wins.",
    try: "Flip the first label. Inspect the score in each fold, then compare the selected penalty and the two probabilities. Try accuracy as the scoring rule.",
    imports: "linear_model::{LogisticRegressionCV, LogisticScore}",
    rust: `let x = array![[-4.],[-2.],[-1.],[-0.5],[0.5],[1.],[2.],[4.]];
let y = array![0,0,0,1,0,1,1,1];
let cfg = LogisticRegressionCV {
    cv: 2, scoring: LogisticScore::NegLogLoss,
    ..LogisticRegressionCV::new([10.,1.,0.1])
};
let fit = cfg.fit(&x,&y)?;
println!("α = {}, scores {}", fit.alpha, fit.scores);
println!("{}", fit.predict_proba(&array![[-2.],[2.]])?);`,
    python: `from sklearn_rust import LogisticRegressionCV

x = [[v] for v in [-4,-2,-1,-.5,.5,1,2,4]]
y = [0,0,0,1,0,1,1,1]
fit = LogisticRegressionCV(alphas=[10,1,.1], cv=2, scoring="neg_log_loss").fit(x, y)
print("α =", fit.alpha_, "scores", fit.scores_)
print(fit.predict_proba([[-2],[2]]))`
  },
  {
    title: "How many minutes should you allow for a trip?",
    text: "Three trips at each distance take different times. A median forecast balances the two directions of error. At the 90th percentile a minute of underprediction costs 0.9 and a minute of overprediction costs 0.1. The fitted line moves up to allow for delays.",
    try: "Compare the two predictions for a 3 km trip. Add a long delay at 4 km and refit. Evaluate both forecasts on new trips using the same pinball loss before deciding which one to use.",
    imports: "linear_model::QuantileRegressor, metrics::native::mean_pinball_loss",
    rust: `let x = array![[1.],[1.],[1.],[2.],[2.],[2.],[4.],[4.],[4.]];
let y = array![6.,7.,9.,8.,10.,14.,12.,16.,24.];
for q in [0.5,0.9] {
    let fit = QuantileRegressor::new().with_alpha(0.)
        .with_quantile(q).fit(&x,&y)?;
    let loss = mean_pinball_loss(&y,&fit.predict(&x)?,0.9)?;
    println!("q {q}, minutes {}, loss {loss}", fit.predict(&array![[3.]])?[0]);
}`,
    python: `from sklearn_rust import QuantileRegressor
from sklearn_rust.metrics import mean_pinball_loss

x = [[d] for d in [1,1,1,2,2,2,4,4,4]]
y = [6,7,9,8,10,14,12,16,24]
for q in [.5,.9]:
    fit = QuantileRegressor(quantile=q, alpha=0).fit(x, y)
    loss = mean_pinball_loss(y, fit.predict(x), alpha=.9)
    print("q", q, "minutes", fit.predict([[3]])[0], "loss", loss)`
  },
  {
    title: "How quickly can an online forecast change direction?",
    text: "Wind sensors first report a positive slope. Then the wind reverses. A partial fit visits each new reading once, starting from the previous weights. Keeping a constant learning rate lets recent readings move the forecast even after a long stream.",
    try: "Change the step from 0.2 to 0.02. How many batches does the forecast need to change sign? What if a single reading is wrong?",
    imports: "linear_model::{SGDRegressor, SgdRate}",
    rust: `let x = array![[-1.],[1.],[-1.],[1.]];
let y = array![-1.,1.,-1.,1.];
let mut cfg = SGDRegressor::default();
cfg.options.learning_rate = SgdRate::Constant(0.2);
cfg.options.shuffle = false;
let mut fit = cfg.partial_fit(&x, &y, None)?;
for _ in 0..4 {
    println!("{} rows: {}", fit.samples_seen(), fit.coef[0]);
    fit.partial_fit(&x, &(-&y), None)?;
}`,
    python: `import numpy as np
from sklearn_rust import SGDRegressor

x = [[-1],[1],[-1],[1]]
y = np.array([-1.,1.,-1.,1.])
fit = SGDRegressor(learning_rate="constant", eta0=.2, shuffle=False)
fit.partial_fit(x, y)
for _ in range(4):
    print(int(fit.t_ - 1), "rows:", fit.coef_[0])
    fit.partial_fit(x, -y)`
  },
  {
    title: "What if the first batch contains only dry days?",
    text: "A streaming classifier needs to know the possible labels before seeing them all. Declare dry (0) and wet (1) at the start. Log loss produces probabilities. Averaging keeps a running mean of successive models for predictions while training continues with the latest weights.",
    try: "Move the averaging start from the first reading to the fourth. Compare the wet-day probability for a reading of 1.",
    imports: "linear_model::{SGDClassifier, SgdLoss, SgdRate}",
    rust: `let mut cfg = SGDClassifier {
    loss: SgdLoss::LogLoss, ..Default::default()
};
cfg.options.learning_rate = SgdRate::Constant(0.4);
cfg.options.average = Some(1);
cfg.options.shuffle = false;
let mut fit = cfg.partial_fit(&array![[-2.],[-1.]],
    &array![0,0], &[0,1], None)?;
fit.partial_fit(&array![[1.],[2.]], &array![1,1], None)?;
println!("{}", fit.predict_proba(&array![[1.]])?);`,
    python: `from sklearn_rust import SGDClassifier

fit = SGDClassifier(loss="log_loss", learning_rate="constant",
                    eta0=.4, average=1, shuffle=False)
fit.partial_fit([[-2],[-1]], [0,0], classes=[0,1])
fit.partial_fit([[1],[2]], [1,1])
print(fit.predict_proba([[1]]))`
  },
  {
    title: "Can normal readings alone reveal an anomaly?",
    text: "Fit a one-class model to readings from a healthy machine. It learns a direction and an offset. Subtracting the offset from a raw score produces the decision value. A negative value flags an outlier, even though the model has never seen a failure label.",
    try: "Add a reading near zero and raise ν from 0.2 to 0.6. Compare the decisions and check whether a negative value still maps to −1.",
    imports: "linear_model::SGDOneClassSVM",
    rust: `let healthy = array![[1.1],[1.2],[0.9],[1.],[1.05]];
let cfg = SGDOneClassSVM { nu: 0.2, ..Default::default() };
let fit = cfg.fit(&healthy)?;
let test = array![[1.2],[-0.2]];
println!("Offset {}", fit.offset());
println!("Decisions {}", fit.decision_function(&test)?);
println!("Labels {}", fit.predict(&test)?);`,
    python: `from sklearn_rust import SGDOneClassSVM

healthy = [[1.1],[1.2],[.9],[1.],[1.05]]
fit = SGDOneClassSVM(nu=.2, random_state=0).fit(healthy)
test = [[1.2],[-.2]]
print("Offset", fit.offset_)
print("Decisions", fit.decision_function(test))
print("Labels", fit.predict(test))`
  },
  {
    title: "Can two microphones recover two tracks?",
    text: "Each microphone records a different mixture of the same two sources. FastICA first removes correlation, then rotates the data to separate independent signals. A recovered track may swap places or flip sign. Check the reconstruction and compare each track with a known source.",
    try: "Replace the second microphone with a copy of the first. Why can’t two identical recordings reveal both tracks? Try fitting one component instead.",
    imports: "decomposition::FastICA",
    rust: `let s = array![[-3.,-1.],[-1.,-1.],[1.,-1.],[3.,-1.],
               [-3.,1.],[-1.,1.],[1.,1.],[3.,1.]];
let x = s.dot(&array![[1.,0.35],[0.88,1.2]]);
let fit = FastICA::new(2).fit(&x)?;
let tracks = fit.transform(&x)?;
let error = fit.inverse_transform(&tracks)? - &x;
println!("Tracks {tracks}");
println!("Absolute error {}", error.mapv(f64::abs).sum());`,
    python: `import numpy as np
from sklearn_rust import FastICA

s = np.array([[a,b] for b in [-1,1] for a in [-3,-1,1,3]])
x = s @ [[1,.35],[.88,1.2]]
fit = FastICA(2, random_state=0).fit(x)
tracks = fit.transform(x)
print("Tracks", tracks)
print("Absolute error", np.abs(fit.inverse_transform(tracks) - x).sum())`
  },
  {
    title: "How surprising is a disagreement between sensors?",
    text: "Two instruments tend to move together because they share one hidden signal. Factor analysis estimates each sensor’s noise separately. Score two new pairs. A lower log likelihood means the pair is less typical under the fitted Gaussian model.",
    try: "Set the factor count to zero. That model ignores the correlation. Which of the test pairs changes most in log likelihood?",
    imports: "decomposition::FactorAnalysis",
    rust: `let x = array![[-2.,-1.7],[-1.,-1.3],[0.,0.2],
               [0.,-0.2],[1.,1.3],[2.,1.7]];
let fit = FactorAnalysis::new(1).fit(&x)?;
let test = array![[1.,1.],[1.,-1.]];
println!("Noise {}", fit.noise_variance());
println!("Log likelihoods {}", fit.score_samples(&test)?);`,
    python: `from sklearn_rust import FactorAnalysis

x = [[-2,-1.7],[-1,-1.3],[0,.2],[0,-.2],[1,1.3],[2,1.7]]
fit = FactorAnalysis(1).fit(x)
test = [[1,1],[1,-1]]
print("Noise", fit.noise_variance_)
print("Log likelihoods", fit.score_samples(test))`
  },
  {
    title: "Can two parts explain four recordings?",
    text: "Each row records the intensity in three frequency bands at one instant. The first two bands rise and fall together. Nonnegative matrix factorization learns a short list of sound profiles and a volume for each one at each instant. Multiply the volumes by the profiles and compare the result with the original recording.",
    try: "Compare one part with two. Then add a recording where only the middle band is active. Does the two-part model still reconstruct every row?",
    imports: "decomposition::NMF",
    rust: `let x = array![[2.,1.,0.],[4.,2.,0.],
               [0.,0.,3.],[2.,1.,3.]];
for k in 1..=2 {
    let (fit, volumes) = NMF::new(k).fit_transform(&x)?;
    let rebuilt = fit.inverse_transform(&volumes)?;
    println!("Parts {k}, error {:.4}", fit.reconstruction_err);
    println!("Last frame {}", rebuilt.row(3));
}`,
    python: `from sklearn_rust import NMF

x = [[2,1,0],[4,2,0],[0,0,3],[2,1,3]]
for k in [1,2]:
    fit = NMF(k, random_state=0)
    volumes = fit.fit_transform(x)
    rebuilt = fit.inverse_transform(volumes)
    print("Parts", k, "error", round(fit.reconstruction_err_, 4))
    print("Last frame", rebuilt[3])`
  },
  {
    title: "How much should last week influence tomorrow?",
    text: "Two bike docks share ten pickups per day. For eight days the station is busiest, then campus takes the lead. A one-component model learns how to split the total between docks. KL loss fits count data. Each update discounts earlier observations by the memory factor.",
    try: "Set the memory factor to 1, then to 0. Which estimate follows the latest day exactly? Which would you choose if the shift was caused by a one-day event?",
    imports: "decomposition::MiniBatchNMF",
    rust: `let old = array![[9.,1.]];
let recent = array![[1.,9.]];
let mut cfg = MiniBatchNMF::new(1);
cfg.options.beta_loss = 1.;
cfg.forget_factor = 0.8;
let mut fit = cfg.partial_fit(&old)?;
for _ in 1..8 { fit.partial_fit(&old)?; }
for _ in 0..2 { fit.partial_fit(&recent)?; }
let volume = fit.transform(&recent)?;
println!("Station, campus: {}", fit.inverse_transform(&volume)?);`,
    python: `from sklearn_rust import MiniBatchNMF

old, recent = [[9,1]], [[1,9]]
fit = MiniBatchNMF(1, beta_loss="kullback-leibler",
                   forget_factor=.8, random_state=0)
for day in [old]*8 + [recent]*2:
    fit.partial_fit(day)
volume = fit.transform(recent)
print("Station, campus:", fit.inverse_transform(volume))`
  },
  {
    title: "What happens when a note contains only unfamiliar words?",
    text: "Count words using a vocabulary learned from six notes. Latent Dirichlet allocation groups words that often appear together. Each new note gets a share of each topic. The word “violin” never appeared during training, so its count vector is empty and the symmetric prior gives both topics equal weight.",
    try: "Compare “guitar”, “moon” and “guitar moon”. Which column represents music? Repeat “guitar” five times. How does the estimated share change?",
    imports: "decomposition::LatentDirichletAllocation, feature_extraction::CountVectorizer",
    rust: `let docs = ["guitar bass drums", "moon orbit stars",
    "stars moon moon", "bass guitar drums",
    "guitar guitar bass", "moon orbit moon"];
let words = CountVectorizer::fit(&docs)?;
let counts = words.transform_sparse(&docs)?;
let cfg = LatentDirichletAllocation {
    doc_topic_prior: Some(0.35), topic_word_prior: Some(0.15),
    seed: 3, ..LatentDirichletAllocation::new(2)
};
let fit = cfg.fit(&counts)?;
let notes = ["guitar", "moon", "guitar moon", "violin"];
println!("{}", fit.transform(&words.transform_sparse(&notes)?)?);`,
    python: `from sklearn_rust import CountVectorizer, LatentDirichletAllocation

docs = ["guitar bass drums", "moon orbit stars",
        "stars moon moon", "bass guitar drums",
        "guitar guitar bass", "moon orbit moon"]
words = CountVectorizer()
counts = words.fit_transform(docs)
fit = LatentDirichletAllocation(2, doc_topic_prior=.35,
    topic_word_prior=.15, random_state=3).fit(counts)
notes = ["guitar", "moon", "guitar moon", "violin"]
print(fit.transform(words.transform(notes)))`
  },
  {
    title: "Can one pattern explain both halves of an image?",
    text: "Each row is a four-pixel strip. Training strips light up on the left or on the right. Dictionary learning finds two reusable patterns. The test strip contains both, but the encoder can choose only one. Compare the reconstructed pixels with the original.",
    try: "Change the budget from one to two. What happens to the dimmer half? Try a strip with just one bright pixel. Can two patterns reproduce that?",
    imports: "decomposition::{DictionaryLearning, SparseCoding}",
    rust: `let strips = array![[2.,2.,0.,0.], [3.,3.,0.,0.],
    [0.,0.,1.,1.], [0.,0.,2.,2.]];
let cfg = DictionaryLearning {
    alpha: 0.2,
    coding: SparseCoding { n_nonzero_coefs: Some(1),
        ..Default::default() },
    ..DictionaryLearning::new(2)
};
let fit = cfg.fit(&strips)?;
let z = fit.transform(&array![[3.,3.,1.,1.]])?;
println!("Pixels: {}", fit.inverse_transform(&z)?);`,
    python: `from sklearn_rust import DictionaryLearning

strips = [[2,2,0,0], [3,3,0,0], [0,0,1,1], [0,0,2,2]]
fit = DictionaryLearning(2, alpha=.2,
    transform_n_nonzero_coefs=1, random_state=0).fit(strips)
z = fit.transform([[3,3,1,1]])
print("Pixels:", fit.inverse_transform(z))`
  },
  {
    title: "Which sensor can you leave out?",
    text: "Three thermometers follow the same cycle, but the last one barely changes. Sparse PCA subtracts each sensor’s mean and learns an axis with a penalty on its loadings. A zero loading removes that sensor from the shared pattern. Its reconstruction then stays at its own mean.",
    try: "Change alpha from 0.5 to 0.05. Does the last loading come back? Compare its reconstructed temperature with 18.1 °C.",
    imports: "decomposition::SparsePCA",
    rust: `let x = array![[16.,17.,17.9], [18.,18.,18.],
    [20.,19.,18.1], [18.,18.,18.]];
let cfg = SparsePCA { alpha: 0.5, ..SparsePCA::new(1) };
let fit = cfg.fit(&x)?;
let z = fit.transform(&x)?;
println!("Loadings: {}", fit.components());
println!("Warm reading: {}", fit.inverse_transform(&z)?.row(2));`,
    python: `from sklearn_rust import SparsePCA

x = [[16,17,17.9], [18,18,18], [20,19,18.1], [18,18,18]]
fit = SparsePCA(1, alpha=.5, random_state=0).fit(x)
z = fit.transform(x)
print("Loadings:", fit.components_)
print("Warm reading:", fit.inverse_transform(z)[2])`
  },
  {
    title: "What happens to a package heavier than every training example?",
    text: "Fit weight and distance ranks separately on five deliveries. The third test package weighs 20 kg, twice the largest training weight. Its rank stops at one. Inverting that rank can only recover the training maximum.",
    try: "Reduce the landmark count to two. Does the middle delivery still have rank 0.5 on both axes?",
    imports: "preprocessing::QuantileTransformer",
    rust: `let trips = array![[0.,0.],[1.,8.],[2.,22.],[5.,40.],[10.,60.]];
let fit = QuantileTransformer::new(5).fit(&trips)?;
let test = array![[6.,12.],[2.,22.],[20.,12.]];
let z = fit.transform(&test)?;
println!("Ranks: {z}");
println!("Recovered: {}", fit.inverse_transform(&z)?);`,
    python: `from sklearn_rust import QuantileTransformer

trips = [[0,0],[1,8],[2,22],[5,40],[10,60]]
fit = QuantileTransformer(n_quantiles=5).fit(trips)
z = fit.transform([[6,12],[2,22],[20,12]])
print("Ranks:", z)
print("Recovered:", fit.inverse_transform(z))`
  },
  {
    title: "How can a power transform make light rain easier to see?",
    text: "Box–Cox learns an exponent from positive rainfall readings. Near zero, the exponent gives a logarithm. Turn off standardization to see the power transform itself. Compare the gaps between the two lightest readings and the two heaviest.",
    try: "Add a dry observation of 0 mm. Switch to Yeo–Johnson, which accepts zero. How does the fitted exponent change?",
    imports: "preprocessing::{PowerMethod, PowerTransformer}",
    rust: `let rain = array![[1.],[2.],[3.],[4.],[8.],[40.]];
let cfg = PowerTransformer {
    method: PowerMethod::BoxCox, standardize: false
};
let fit = cfg.fit(&rain)?;
println!("Exponent: {}", fit.lambdas()[0]);
println!("Transformed: {}", fit.transform(&rain)?);`,
    python: `from sklearn_rust import PowerTransformer

rain = [[1],[2],[3],[4],[8],[40]]
fit = PowerTransformer("box-cox", standardize=False).fit(rain)
print("Exponent:", fit.lambdas_[0])
print("Transformed:", fit.transform(rain))`
  },
  {
    title: "Can you recover the original elevation from its band?",
    text: "Six heights fall into three groups. K-means places a boundary halfway between each pair of neighboring centers. The inverse transform returns the midpoint of each interval, so readings in the same band are indistinguishable.",
    try: "Replace k-means with uniform spacing. Which heights change bands? Compare the midpoints returned by each method.",
    imports: "preprocessing::{BinStrategy, KBinsDiscretizer}",
    rust: `let heights = array![[0.],[10.],[45.],[50.],[80.],[100.]];
let cfg = KBinsDiscretizer {
    strategy: BinStrategy::KMeans, ..KBinsDiscretizer::new(3)
};
let fit = cfg.fit(&heights)?;
let codes = fit.transform(&heights)?;
println!("Edges: {:?}", fit.bin_edges());
println!("Recovered: {}", fit.inverse_transform(&codes)?);`,
    python: `from sklearn_rust import KBinsDiscretizer

heights = [[0],[10],[45],[50],[80],[100]]
fit = KBinsDiscretizer(3, strategy="kmeans", encode="ordinal").fit(heights)
codes = fit.transform(heights)
print("Edges:", fit.bin_edges_)
print("Recovered:", fit.inverse_transform(codes))`
  },
  {
    title: "How far apart are 23:00 and 01:00?",
    text: "A clock wraps around. A periodic spline represents 23:00 and −01:00 with the same weights, and midnight matches 24:00. Each input activates only a few neighboring features. A linear model can combine these features to learn a smooth daily cycle.",
    try: "Change the extrapolation to constant. Compare the first and last rows again. What happened to the midnight boundary?",
    imports: "preprocessing::{SplineExtrapolation, SplineTransformer}",
    rust: `let cfg = SplineTransformer {
    extrapolation: SplineExtrapolation::Periodic,
    ..SplineTransformer::new(7, 3)
};
let fit = cfg.fit(&array![[0.],[24.]])?;
let times = array![[-1.],[0.],[1.],[24.],[23.]];
println!("Clock weights: {}", fit.transform(&times)?);`,
    python: `from sklearn_rust import SplineTransformer

fit = SplineTransformer(7, 3, extrapolation="periodic").fit([[0],[24]])
times = [[-1],[0],[1],[24],[23]]
print("Clock weights:", fit.transform(times))`
  },
  {
    title: "Can a café’s first review predict itself?",
    text: "If you train a predictor using the café’s average score, a single review can reveal its own target. Cross-fitting holds out a group of reviews at a time. A café absent from the other folds gets their overall mean. The fitted map uses all reviews for future visits.",
    try: "Compare the first row in both outputs. Increase smooth from 0 to 4. Which number changes, and why?",
    imports: "preprocessing::{TargetEncoder, TargetType}",
    rust: `let cafe = array![["A"],["B"],["B"],["B"],["C"],["C"]];
let stars = array![5.,4.,2.,4.,3.,3.];
let cfg = TargetEncoder {
    target_type: TargetType::Continuous, smooth: Some(0.),
    cv: 3, shuffle: false, ..Default::default()
};
let (fit, train) = cfg.fit_transform(&cafe, &stars)?;
println!("Training: {train}");
println!("Future visits: {}", fit.transform(&cafe)?);`,
    python: `from sklearn_rust import TargetEncoder

cafe = [["A"],["B"],["B"],["B"],["C"],["C"]]
stars = [5,4,2,4,3,3]
fit = TargetEncoder(target_type="continuous", smooth=0, cv=3, shuffle=False)
print("Training:", fit.fit_transform(cafe, stars))
print("Future visits:", fit.transform(cafe))`
  },
  {
    title: "Can a model learn from two other models?",
    text: "Two ridge regressors fit the same sensors with different penalties. To teach the final model, each regressor predicts one row at a time using only the other five. After training, transform shows the two predictions from models refitted on all six rows. Predict passes them to the final model.",
    try: "Replace 12 with 5 and run again. Which base prediction moves more? Try the exercise on a new row before drawing conclusions about future errors.",
    imports: "ensemble::{StackingRegressor, Trainer}, linear_model::Ridge",
    rust: `let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
let y = array![1., 2., 3., 4., 12., 6.];
let ridge = |alpha| -> Trainer<f64> {
    Box::new(move |x, y| {
        let model = Ridge::new(alpha).fit(x, y)?;
        Ok(Box::new(move |q| model.predict(q)))
    })
};
let fit = StackingRegressor {
    folds: 6, base: vec![ridge(1.), ridge(50.)],
    final_estimator: ridge(1.),
}.fit(&x, &y)?;
let q = array![[4.]];
println!("Refits: {}", fit.transform(&q)?);
println!("Stack: {}", fit.predict(&q)?);`,
    python: `from sklearn_rust import Ridge, StackingRegressor

x = [[i] for i in range(6)]
y = [1, 2, 3, 4, 12, 6]
base = [("light", Ridge(alpha=1)), ("heavy", Ridge(alpha=50))]
fit = StackingRegressor(base, final_estimator=Ridge(alpha=1), cv=6).fit(x, y)
print("Refits:", fit.transform([[4]]))
print("Stack:", fit.predict([[4]]))`
  },
  {
    title: "Why is the scale one when the variance is positive?",
    text: "Two sensors fluctuate by a quarter of a unit. One reads around zero, the other around a quadrillion. The second sensor’s spread is small enough to fall within the variance calculation’s error bound. StandardScaler still subtracts its mean, but divides by one. The original spread still counts when new readings arrive.",
    try: "Predict which sensor will score a half-unit rise as 2. Then lower the offset to 1e12 and try again. What changed about the variance? What changed about the divisor?",
    imports: "preprocessing::StandardScaler",
    rust: `let m = 1e15;
let batch = |d: f64| array![
    [-0.25, m-d], [0.25, m+d],
    [-0.25, m-d], [0.25, m+d],
];
let mut fit = StandardScaler::fit(&batch(0.25))?;
println!("Variance: {}", fit.variance());
println!("Divisor: {}", fit.scale());
println!("Scores: {}", fit.transform_one(&[0.5, m+0.5])?);
fit.partial_fit(&batch(4.))?;
println!("New divisor: {}", fit.scale());`,
    python: `from sklearn_rust import StandardScaler

m = 1e15
def batch(d):
    return [[-0.25, m-d], [0.25, m+d]] * 2

fit = StandardScaler().fit(batch(0.25))
print("Variance:", fit.var_)
print("Divisor:", fit.scale_)
print("Scores:", fit.transform([[0.5, m+0.5]])[0])
fit.partial_fit(batch(4))
print("New divisor:", fit.scale_)`
  },
  {
    title: "Does a score of two always mean 14 °C?",
    text: "Two readings, 8 and 12 °C, give a mean of 10 and a scale of 2. A reading of 14 °C scores 2. To recover the temperature, multiply the score by the scale and add the mean. Now the sensor moves to a warmer room. Decoding yesterday’s score with the updated scaler answers a different question.",
    try: "Before running the update, predict the two decoded temperatures. Try a score of zero instead. What do the two answers tell you about the rooms?",
    imports: "preprocessing::StandardScaler",
    rust: `let mut live = StandardScaler::fit(&array![[8.], [12.]])?;
let saved = live.clone();
let score = saved.transform(&array![[14.]])?;
live.partial_fit(&array![[18.], [22.]])?;
for fit in [&saved, &live] {
    let degrees = fit.inverse_transform(&score)?;
    println!("{} readings: {:.2} °C", fit.count(), degrees[[0, 0]]);
}`,
    python: `from sklearn_rust import StandardScaler

saved = StandardScaler().fit([[8.], [12.]])
score = saved.transform([[14.]])
live = StandardScaler().fit([[8.], [12.]])
live.partial_fit([[18.], [22.]])
for fit in (saved, live):
    degrees = fit.inverse_transform(score)[0, 0]
    print(f"{fit.n_samples_seen_} readings: {degrees:.2f} °C")`
  },
  {
    title: "How can a variance of 100 show up as 20?",
    text: "A sensor reads −10 and 10. The average squared deviation is 100, but the distance between the readings is 20. At a zero cutoff, VarianceThreshold reports the smaller number. That rule also removes constant sensors whose mean picked up a rounding error. Positive cutoffs use the variance directly.",
    try: "The second sensor has variance 0.25. Predict which columns survive a cutoff of exactly 0.25, then try 20. Can the new reading of 99 bring the third sensor back?",
    imports: "feature_selection::VarianceThreshold",
    rust: `let train = array![[-10., 1., 7.], [10., 2., 7.]];
let test = array![[3., 4., 99.]];
for cutoff in [0., 0.25, 20.] {
    let mask = VarianceThreshold(cutoff).fit(&train)?;
    println!("{cutoff}: {}", mask.variances());
    println!("Keep {:?}: {}", mask.indices(), mask.transform(&test)?);
}`,
    python: `from sklearn_rust import VarianceThreshold

train = [[-10, 1, 7], [10, 2, 7]]
test = [[3, 4, 99]]
for cutoff in (0, 0.25, 20):
    mask = VarianceThreshold(cutoff).fit(train)
    print(cutoff, mask.variances_)
    print("Keep", mask.get_support(indices=True), mask.transform(test))`
  },
  {
    title: "Can two very different readings point the same way?",
    text: "Compare each velocity with (3, 4). Cosine divides the dot product by both lengths. Changing speed alone leaves the direction unchanged. But squaring a tiny speed can round to zero, and squaring a huge one can overflow. Rust rescales extreme rows before multiplying. A stationary object has no direction, so this kernel returns zero.",
    try: "Predict the four similarities, then replace the stationary row with (−4, 3). Why does the new row also score zero? Try the ordinary speeds 0.5 and 2 to check that the units cancel.",
    imports: "metrics::pairwise::Kernel",
    rust: `let reference = array![[3., 4.]];
let velocities = array![[3e-170, 4e-170], [3e160, 4e160],
                        [-3., -4.], [0., 0.]];
let k = Kernel::Cosine.matrix(&velocities, &reference)?;
println!("{:.2}", k.column(0)); // [1, 1, -1, 0]`,
    python: `from sklearn_rust.metrics import pairwise_kernels

reference = [[3, 4]]
velocities = [[3e-170, 4e-170], [3e160, 4e160],
              [-3, -4], [0, 0]]
k = pairwise_kernels(velocities, reference, metric="cosine")
print(k[:, 0].round(2))  # [1, 1, -1, 0]`
  },
  {
    title: "Are the best two sensors the top 40%?",
    text: "Five sensors have scores from training. Three tie for first place. The two rules used here break that tie differently. Top-k takes the end of a stable ascending sort, so later columns win. The percentile rule fills open slots with the earliest columns at the cutoff. Both return columns in input order.",
    try: "Predict which readings survive before running the code. Raise the first score from 4 to 5. Which sensor is now guaranteed a place? A tie-breaking rule says nothing about which sensor will work better on future data.",
    imports: "Vector, feature_selection::GenericUnivariateSelect",
    rust: `let scores = array![4., 4., 1., 4., 0.];
let test = array![[10., 20., 30., 40., 50.]];
for rule in [GenericUnivariateSelect::KBest(2),
             GenericUnivariateSelect::Percentile(40.)] {
    // Neither rule uses p-values.
    let fit = rule.select(scores.clone(), Vector::ones(5))?;
    println!("{:?}: {}", fit.indices, fit.transform(&test)?);
} // [1, 3]: [[20, 40]] then [0, 1]: [[10, 20]]`,
    python: `import numpy as np
from sklearn_rust.feature_selection import SelectKBest, SelectPercentile

def scores(x, y):
    return np.array([4., 4., 1., 4., 0.])

test = [[10, 20, 30, 40, 50]]
for rule in (SelectKBest(scores, k=2), SelectPercentile(scores, percentile=40)):
    fit = rule.fit([[0, 0, 0, 0, 0]])
    print(fit.get_support(indices=True), fit.transform(test))
# [1 3] [[20. 40.]] then [0 1] [[10. 20.]]`
  },
  {
    title: "Did the sensor count zero, or did it go offline?",
    text: "The first sensor reports 10, then goes quiet. A sparse count table treats the empty slot as zero. With readings 10 and 0, the sensor varies. A dense NaN means no observation, so only the 10 remains. The second sensor varies in both tables. The third was constant during training.",
    try: "Which columns will each mask keep? Compare the restored rows. The last sensor now reads 99, yet both answers end in zero. Why can’t inverse selection recover that reading?",
    imports: "csr::Features, feature_selection::VarianceThreshold",
    rust: `let counts = array![[10., 1., 7.], [0., 2., 7.]];
let sparse = Features::from(&counts).to_csr()?;
let mut offline = counts;
offline[[1, 0]] = f64::NAN;
let test = Features::from(&array![[5., 4., 99.]]).to_csr()?;
let rule = VarianceThreshold(0.);
for fit in [rule.fit(&sparse)?, rule.fit(&offline)?] {
    let z = fit.transform_sparse(&test)?;
    let row = fit.inverse_transform_sparse(&z)?;
    println!("{:?}: {}", fit.indices(), row.to_dense());
} // [0, 1]: [[5, 4, 0]] then [1]: [[0, 4, 0]]`,
    python: `from scipy.sparse import csr_matrix
from sklearn_rust.feature_selection import VarianceThreshold

counts = csr_matrix([[10., 1., 7.], [0., 2., 7.]])
offline = [[10., 1., 7.], [float("nan"), 2., 7.]]
test = csr_matrix([[5., 4., 99.]])
for train in (counts, offline):
    fit = VarianceThreshold().fit(train)
    z = fit.transform(test)
    row = fit.inverse_transform(z)
    print(fit.get_support(indices=True), row.toarray())
# [0 1] [[5. 4. 0.]] then [1] [[0. 4. 0.]]`
  },
  {
    title: "Do two stored entries mean two observations?",
    text: "Two sensors each store two entries. A third row is empty, so both record zero there. The first sensor stored a NaN and a 4. Its two observations, 4 and 0, have variance 4. The second stored a zero and a 4. Its three observations, 0, 4 and 0, have variance 32/9. Only the first clears 3.75.",
    try: "Change the cutoff to 3. Which columns survive? Now replace the stored zero with a NaN. Does the number of stored entries change?",
    imports: "csr::CsrMatrix, feature_selection::VarianceThreshold",
    rust: `// Row offsets repeat for the empty last row.
let x = CsrMatrix::with_missing(
    (3, 2), vec![0, 2, 4, 4], vec![0, 1, 0, 1],
    vec![f64::NAN, 0., 4., 4.],
)?;
let fit = VarianceThreshold(3.75).fit_sparse(&x)?;
println!("{} stored, keep {:?}", x.nnz(), fit.indices());
// 4 stored, keep [0]`,
    python: `from scipy.sparse import csr_matrix
from sklearn_rust.feature_selection import VarianceThreshold

# Supply the entries directly so the stored zero stays.
values = [float("nan"), 0., 4., 4.]
x = csr_matrix((values, [0, 1, 0, 1], [0, 2, 4, 4]), shape=(3, 2))
fit = VarianceThreshold(3.75).fit(x)
print(x.nnz, "stored, keep", fit.get_support(indices=True))
# 4 stored, keep [0]`
  },
  {
    title: "Which readings did the model see?",
    text: "A mean predictor ignores its input and averages the readings it trained on. With seven readings and three folds, the first fold holds out 1, 2 and 3. That leaves 4, 5, 6 and 7, so the first three predictions are all 5.5. The final model learns from these held-out predictions. After the refit, the mean is 4.",
    try: "Change the last reading from 7 to 70. Which two held-out predictions stay the same? Work out the new refit mean before you run it.",
    imports: "Matrix, dummy::{DummyRegressor, Statistic}, ensemble::StackingRegressor, linear_model::Ridge",
    rust: `let x = Matrix::zeros((7, 1));
let y = array![1., 2., 3., 4., 5., 6., 7.];
let fit = StackingRegressor {
    folds: 3,
    base: vec![Box::new(|x, y| {
        let mean = DummyRegressor::fit(x, y, Statistic::Mean)?;
        Ok(Box::new(move |q| mean.predict(q)))
    })],
    final_estimator: Box::new(|z, y| {
        println!("Held out: {}", z.column(0));
        let ridge = Ridge::new(1.).fit(z, y)?;
        Ok(Box::new(move |q| ridge.predict(q)))
    }),
}.fit(&x, &y)?;
println!("Refit: {}", fit.transform(&x)?.column(0));`,
    python: `from sklearn_rust import DummyRegressor, Ridge, StackingRegressor

class Trace(Ridge):
    def fit(self, X, y):
        print("Held out:", X[:, 0])
        return super().fit(X, y)

x = [[0.]] * 7
y = [1, 2, 3, 4, 5, 6, 7]
base = [("mean", DummyRegressor())]
fit = StackingRegressor(base, final_estimator=Trace(), cv=3).fit(x, y)
print("Refit:", fit.transform(x)[:, 0])`
  },
  {
    title: "Can weights that sum to zero form a cluster?",
    text: "DBSCAN adds weights within a radius, including the point itself. The first two points are exactly one unit apart. Each sees 2 + 1 = 3, enough to become a core point. The negative weight at 5 is too far away to count. The three weights sum to zero, but their local sums tell a different story.",
    try: "Move the last point from 5 to 2. Which point loses core status but keeps its cluster label? Move it to 1. Why is every point now noise?",
    imports: "cluster::DBSCAN",
    rust: `let x = array![[0.], [1.], [5.]];
let w = array![2., 1., -3.];
let fit = DBSCAN::new(1.).with_min_samples(3)
    .fit_with_sample_weight(&x, &w)?;
println!("Core rows: {:?}", fit.core_sample_indices);
println!("Labels: {}", fit.labels);
// Core rows: [0, 1]  Labels: [0, 0, -1]`,
    python: `from sklearn_rust.cluster import DBSCAN

x = [[0.], [1.], [5.]]
w = [2., 1., -3.]
fit = DBSCAN(eps=1, min_samples=3).fit(x, sample_weight=w)
print("Core rows:", fit.core_sample_indices_)
print("Labels:", fit.labels_)
# Core rows: [0 1]  Labels: [0 0 -1]`
  },
  {
    title: "Should the solver take the whole step?",
    text: "A one-class SVM learns from examples without labels. Here two rows share one unit of weight. Move a fraction t from A to B. The change in cost is bend × t² / 2 − gap × t. The starting gap is positive, so moving helps. If the bend is zero or negative, every larger step helps more. Give B the whole unit.",
    try: "Set d to 0.8, then 2. Both curves bend up. Which one reaches its lowest point before the end? Compare the weights with the 3D fit.",
    imports: "svm::Kernel",
    rust: `let d = 0.;
let x = array![[2., 0.], [1., d]];
let k = Kernel::Sigmoid { gamma: 0.5, coef0: 0. }.gram(&x)?;
let gap = k[[0, 0]] - k[[0, 1]];
let bend = k[[0, 0]] + k[[1, 1]] - 2. * k[[0, 1]];
let t = if bend > 0. { (gap / bend).min(1.) } else { 1. };
println!("Bend {bend:.3}, A {:.3}, B {t:.3}", 1. - t);
// Bend -0.097, A 0.000, B 1.000`,
    python: `from sklearn_rust.metrics import pairwise_kernels

d = 0.
x = [[2., 0.], [1., d]]
k = pairwise_kernels(x, metric="sigmoid", gamma=.5, coef0=0.)
gap = k[0, 0] - k[0, 1]
bend = k[0, 0] + k[1, 1] - 2 * k[0, 1]
t = min(gap / bend, 1.) if bend > 0 else 1.
print(f"Bend {bend:.3f}, A {1-t:.3f}, B {t:.3f}")
# Bend -0.097, A 0.000, B 1.000`
  },
  {
    title: "Whose units does a prediction use?",
    text: "Predict flow, pressure and a constant set point from two sensors. The second sensor always reads 5 in training, so the pipeline drops it. Each output gets its own center, divisor and fitted line. An internal score of zero means 1.25 for flow, 1010 for pressure and 42 for the set point.",
    try: "Replace 500 in the query with −50000. Does any prediction move? Now change the first reading from 5 to 0. Which output stays at 42, and why does its divisor equal one?",
    imports: "compose::{StandardTargetScaler, TransformedTargetRegressor}, feature_selection::VarianceThreshold, linear_model::LinearRegression, multioutput::MultiOutputRegressor, pipeline::Pipeline",
    rust: `let x = array![[1., 5.], [2., 5.], [3., 5.], [4., 5.]];
let y = array![[0.5, 980., 42.], [1., 1000., 42.],
               [1.5, 1020., 42.], [2., 1040., 42.]];
let line = TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);
let fit = Pipeline::new(VarianceThreshold(0.), MultiOutputRegressor::new(line))
    .fit(&x, &y)?;
for output in fit.estimator.estimators() {
    let units = &output.transformer;
    println!("Center {}, divisor {:.3}", units.mean, units.scale);
}
let out = fit.predict(&array![[5., 500.]])?;
println!("{:.1}", out.row(0)); // [2.5, 1060.0, 42.0]`,
    python: `from sklearn_rust import (LinearRegression, MultiOutputRegressor, Pipeline,
    StandardScaler, TransformedTargetRegressor, VarianceThreshold)

x = [[1., 5.], [2., 5.], [3., 5.], [4., 5.]]
y = [[0.5, 980., 42.], [1., 1000., 42.],
     [1.5, 1020., 42.], [2., 1040., 42.]]
line = TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler())
fit = Pipeline([("keep", VarianceThreshold()),
                ("lines", MultiOutputRegressor(line))]).fit(x, y)
units = [model.transformer_ for model in fit.named_steps["lines"].estimators_]
means = [u.mean_[0] for u in units]
scales = [u.scale_[0] for u in units]
for m, s in zip(means, scales):
    print(f"Center {m}, divisor {s:.3f}")
out = fit.predict([[5., 500.0]])
print(out[0].round(1).tolist())  # [2.5, 1060.0, 42.0]`
  },
  {
    title: "Can a copy change which sensor survives?",
    text: "The first sensor alternates between a trillion and a trillion plus one. Its exact variance is 0.25. Adding those readings one at a time loses part of the signal, so the mean drifts and the squared distances grow. A column-major copy lets the selector add readings in balanced pairs. The values and row order stay the same.",
    try: "Set the offset to zero. Do the two masks agree now? Restore the offset and try a cutoff of 0.25. Why does a sensor exactly at the cutoff drop out?",
    imports: "Matrix, feature_selection::VarianceThreshold",
    rust: `let offset = 1e12;
let rows = Matrix::from_shape_fn((100_000, 2), |(i, j)| {
    let bit = (i % 2) as f64;
    if j == 0 { offset + bit } else { 2. * bit }
});
let columns = rows.t().as_standard_layout().into_owned().reversed_axes();
assert_eq!(rows, columns);
for x in [&rows, &columns] {
    let fit = VarianceThreshold(0.4).fit(x)?;
    println!("{:.3} {:?}", fit.variances()[0], fit.indices());
}
// 0.457 [0, 1]
// 0.250 [1]`,
    python: `import numpy as np
from sklearn_rust import VarianceThreshold

offset = 1e12
bit = np.arange(100_000, dtype=float) % 2
rows = np.column_stack((offset + bit, 2 * bit))
columns = np.asfortranarray(rows)
assert np.array_equal(rows, columns)
for x in (rows, columns):
    fit = VarianceThreshold(0.4).fit(x)
    print(f"{fit.variances_[0]:.3f}", fit.get_support(True).tolist())
# 0.457 [0, 1]
# 0.250 [1]`
  },
  {
    title: "Which predictions go into the loss curve?",
    text: "A network sees three zero inputs, so it learns just one number. A unit step moves it to the mean of each batch. In epoch two it predicts 5 for targets 1 and 3, updates to 2, then predicts 2 for target 5. Each row contributes half its squared error. The last row gets one vote out of three.",
    try: "Average the two batch losses with equal weights. Why do you get 4.75 instead of 4.83? Now reverse the targets. Compare the two orders at a smaller learning rate in 3D.",
    imports: "Matrix, neural_network::{MLPRegressor, MlpOptions}",
    rust: `let x = Matrix::zeros((3, 1));
let y = array![1., 3., 5.];
let fit = MLPRegressor { options: MlpOptions {
    hidden_layer_sizes: vec![], alpha: 0., learning_rate: 1.,
    batch_size: 2, shuffle: false, max_iter: 2, tol: None,
    ..Default::default()
}}.fit(&x, &y)?;
let errors = fit.predict(&x)? - &y;
let rescored = errors.dot(&errors) / 6.;
println!("Epoch 2: {:.3}, rescored: {rescored:.3}", fit.loss_curve()[1]);
// Epoch 2: 4.833, rescored: 3.333`,
    python: `from sklearn_rust.metrics import mean_squared_error

# Replay the two unit steps: each ends at that batch's mean.
y = [1., 3., 5.]
bias = y[-1]  # end of epoch 1
seen = []
for batch in (y[:2], y[2:]):
    seen.extend([bias] * len(batch))
    bias = sum(batch) / len(batch)
during = mean_squared_error(y, seen) / 2
rescored = mean_squared_error(y, [bias] * len(y)) / 2
print(f"Epoch 2: {during:.3f}, rescored: {rescored:.3f}")
# Epoch 2: 4.833, rescored: 3.333`
  },
  {
    title: "Can a classifier learn from half the rows?",
    text: "The first four samples are dry, the next four wet. Splitting the table in half leaves just one class for training. Instead, hold out two dry and two wet samples at a time. Sensor 0 separates the classes. Sensor 1 alternates within each class. One sensor scores as well as two, so recursive elimination keeps just one.",
    try: "Replace sensor 0 with zeros. What accuracy can you reach? If both sensors have zero weight, which one is removed first?",
    imports: "feature_selection::RFECV, linear_model::LogisticRegression, metrics::native::accuracy_score",
    rust: `let x = array![
    [-1., -1.], [-1., 1.], [-1., -1.], [-1., 1.],
    [ 1., -1.], [ 1., 1.], [ 1., -1.], [ 1., 1.],
];
let y = array![0, 0, 0, 0, 1, 1, 1, 1];
let selector = RFECV { folds: 2, ..Default::default() };
let fit = selector.fit_classification(
    &x, &y,
    |x, y| LogisticRegression::new().fit(x, y),
    |m| Ok(m.weight_matrix().row(0).to_owned()),
    |m, x, y| accuracy_score(y, &m.predict(x)?),
)?;
println!("{:?} → keep {:?}", fit.cv_scores, fit.indices);
// [1.0, 1.0] → keep [0]`,
    python: `from sklearn_rust import LogisticRegression, RFECV

x = [[-1., -1.], [-1., 1.]] * 2 + [[1., -1.], [1., 1.]] * 2
y = [0] * 4 + [1] * 4
fit = RFECV(LogisticRegression(), cv=2).fit(x, y)
scores = fit.cv_results_["mean_test_score"]
print(scores.tolist(), "→ keep", fit.get_support(True).tolist())
# [1.0, 1.0] → keep [0]`
  },
  {
    title: "Can you drop two sensors at once?",
    text: "Four days contain the same eight switch settings. The third switch reverses every day. Train on three days and score on the fourth. Two sensors work best, but dropping two at once jumps straight from three to one. The shortcut ends up keeping all three.",
    try: "Triple the reversing signal. Does the shortcut now keep one sensor or three? Compare the validation scores with the sensor notebook.",
    imports: "Matrix, Vector, feature_selection::RFECV, linear_model::Ridge, metrics::native::r2_score",
    rust: `let x = Matrix::from_shape_fn((32, 3), |(i, j)| {
    if i & (4 >> j) == 0 { -1. } else { 1. }
});
let y = Vector::from_shape_fn(32, |i| {
    let sign = if i / 8 % 2 == 0 { -1. } else { 1. };
    3. * x[[i, 0]] + 2. * x[[i, 1]] + sign * x[[i, 2]]
});
for step in [1, 2] {
    let fit = RFECV { folds: 4, min_features: 1, step }.fit(
        &x, &y, |x, y| Ridge::new(1.).fit(x, y),
        |m| Ok(m.coef.clone()),
        |m, x, y| r2_score(y, &m.predict(x)?),
    )?;
    println!("Step {step}: {:.3?}", fit.cv_scores);
}
// Step 1: [0.642, 0.927, 0.874]
// Step 2: [0.642, 0.874]`,
    python: `from itertools import product
import numpy as np
from sklearn_rust import RFECV, Ridge

x = np.array(list(product([-1., 1.], repeat=3)) * 4)
sign = np.repeat([-1., 1., -1., 1.], 8)
y = 3 * x[:, 0] + 2 * x[:, 1] + sign * x[:, 2]
for step in [1, 2]:
    fit = RFECV(Ridge(), step=step, cv=4).fit(x, y)
    scores = fit.cv_results_["mean_test_score"]
    print(f"Step {step}:", scores.round(3).tolist())
# Step 1: [0.642, 0.927, 0.874]
# Step 2: [0.642, 0.874]`
  },
  {
    title: "Can changing units move the nearest pair?",
    text: "Three marks sit at 0, 3 and 4. Single linkage joins the two closest marks first. If a unit is tiny enough, squaring a gap gives zero. If it is huge, the square overflows. Rust retries those lengths with hypot. Even with an empty first row in sparse storage, the marks at 3 and 4 stay together.",
    try: "Change the middle mark from 3 to 1. Predict the first pair before you run. Why must you divide the merge heights by the unit to compare them?",
    imports: "cluster::{AgglomerativeClustering, Linkage}, csr::Features",
    rust: `let model = AgglomerativeClustering {
    linkage: Linkage::Single, ..Default::default()
};
for unit in [1e-200, 1., 1e200] {
    let marks = array![[0.], [3. * unit], [4. * unit]];
    let rows = Features::from(&marks).to_csr()?;
    let fit = model.fit(&rows)?;
    let first = fit.tree.children().row(0);
    let gap = fit.tree.distances()[0] / unit;
    println!("Rows {first}, gap {gap:.2}");
}
// Rows [1, 2], gap 1.00 at every scale`,
    python: `from scipy.sparse import csr_matrix
from sklearn_rust import AgglomerativeClustering

model = AgglomerativeClustering(linkage="single", compute_distances=True)
for unit in [1e-200, 1., 1e200]:
    rows = csr_matrix([[0.], [3 * unit], [4 * unit]])
    fit = model.fit(rows)
    first = fit.children_[0].tolist()
    gap = fit.distances_[0] / unit
    print(f"Rows {first}, gap {gap:.2f}")
# Rows [1, 2], gap 1.00 at every scale`
  },
  {
    title: "Did the neighbors change, or just the drawing?",
    text: "Give each of 48 observations a value in one of three columns. CSR storage skips the other two zeros. Check the probabilities that pull observations together, then compare the two maps from a common start. Both comparisons should give true.",
    try: "Change the seed for the second map only. Which comparison changes? Use trustworthiness from lesson 47 to check both maps even if the coordinates disagree.",
    imports: "Matrix, csr::Features, manifold::{TSNE, TsneInit}",
    rust: `let x = Matrix::from_shape_fn((48, 3), |(i, j)|
    if i % 3 == j { 1. + i as f64 / 48. } else { 0. });
let csr = Features::from(&x).to_csr()?;
let a = TSNE { init: TsneInit::Random, seed: 5,
    perplexity: 4., max_iter: 300, ..TSNE::new(2) };
let b = TSNE { seed: 5, ..a.clone() };
let p = a.joint_probabilities(&x)?.to_dense();
let q = b.joint_probabilities(&csr)?.to_dense();
println!("Same probabilities? {}", p == q);
let z = a.fit_transform(&x)?;
println!("Same map? {}", z == b.fit_transform(&csr)?);`,
    python: `import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import TSNE

i = np.arange(48)
x = np.eye(3)[i % 3] * (1 + i[:, None] / 48)
csr = csr_matrix(x)
opts = dict(init="random", perplexity=4, max_iter=300)
a = TSNE(random_state=5, **opts)
b = TSNE(random_state=5, **opts)
p = a.joint_probabilities(x).toarray()
q = b.joint_probabilities(csr).toarray()
print("Same probabilities?", np.array_equal(p, q))
print("Same map?", np.array_equal(a.fit_transform(x), b.fit_transform(csr)))`
  },
  {
    title: "Why does a note with zero counts score −0.70?",
    text: "Count two words: sun and rain. One training note says sun four times, another says rain three times. A new note says wind. Its sparse row stores nothing, but PCA measures from the training mean (2, 1.5). Projecting (−2, −1.5) onto (0.8, −0.6) gives −0.70.",
    try: "Add two [0, 0] rows to training. Predict the new mean, then check how closely one number can reconstruct a blank note. Compare it with a note containing four suns and three rains.",
    imports: "csr::Features, decomposition::PCA",
    rust: `let train = array![[4., 0.], [0., 3.]];
let rows = Features::from(&train).to_csr()?;
let blank = Features::from(&array![[0., 0.]]).to_csr()?;
let fit = PCA::new(1).fit_matrix(&rows)?;
let score = fit.transform(&blank)?;
let counts = fit.inverse_transform(&score)?;
println!("Mean: {:.2}", fit.mean());
println!("Score: {:.2}", score[[0, 0]]);
println!("Rebuilt: {:.2}", counts.row(0));
// Rebuilt: [1.44, 1.92]`,
    python: `from scipy.sparse import csr_matrix
from sklearn_rust import PCA

train = csr_matrix([[4., 0.], [0., 3.]])
blank = csr_matrix((1, 2))
fit = PCA(1).fit(train)
score = fit.transform(blank)
counts = fit.inverse_transform(score)
print("Mean:", fit.mean_)
print(f"Score: {score[0, 0]:.2f}")
print("Rebuilt:", counts[0].round(2))
# Rebuilt: [1.44 1.92]`
  },
  {
    title: "How many readings halve the uncertainty?",
    text: "Start with a signal of mean zero and variance one. A sensor at position zero reads +1 with noise variance one. Each independent reading adds one unit of precision. The signal’s standard deviation here is 1/√(1+n). It takes seven readings to halve the width we saw after one.",
    try: "Change all the readings to −1. Which numbers change? Compare the uncertainty at the sensor with the uncertainty two length scales away.",
    imports: "Matrix, Vector, gaussian_process::GaussianProcessRegressor",
    rust: `let model = GaussianProcessRegressor {
    alpha: 1., optimize: false, ..Default::default()
};
let query = array![[0.], [2.]];
for n in [1, 2, 7] {
    let x = Matrix::zeros((n, 1));
    let fit = model.fit(&x, &Vector::ones(n))?;
    let (mean, std) = fit.predict_std(&query)?;
    println!("{n}: {:.3} ± {:.3} here, std {:.3} away",
        mean[0], std[0], std[1]);
}`,
    python: `import numpy as np
from sklearn_rust import GaussianProcessRegressor

model = GaussianProcessRegressor(alpha=1., optimizer=None)
query = [[0.], [2.]]
for n in [1, 2, 7]:
    model.fit(np.zeros((n, 1)), np.ones(n))
    mean, std = model.predict(query, return_std=True)
    print(f"{n}: {mean[0]:.3f} ± {std[0]:.3f} here, "
          f"std {std[1]:.3f} away")`
  },
  {
    title: "Can one reading have two labels?",
    text: "Each parcel has a route (7 or 42) and a bin (2 or 8). Fit a separate pipeline for each answer. Both learn to drop a sensor stuck at 5 in training. When the sensor starts swinging wildly, each pipeline still chooses the nearest parcel using the first reading alone.",
    try: "Swap the two label columns and fit again. Does the nearest parcel change? Now change the first query from 0.9 to 2.1.",
    imports: "feature_selection::VarianceThreshold, multioutput::MultiOutputClassifier, neighbors::KNeighborsClassifier, pipeline::Pipeline",
    rust: `let x = array![[0., 5.], [1., 5.], [2., 5.], [3., 5.]];
let y = array![[7, 2], [7, 8], [42, 2], [42, 8]];
let vote = KNeighborsClassifier::new().with_n_neighbors(1);
let step = Pipeline::new(VarianceThreshold(0.), vote);
let fit = MultiOutputClassifier::new(step).fit(&x, &y)?;
let q = array![[0.9, 1e6], [2.2, -1e6]];
println!("{}", fit.predict(&q)?);
// [[7, 8], [42, 2]]`,
    python: `from sklearn_rust import (KNeighborsClassifier, MultiOutputClassifier,
                          Pipeline, VarianceThreshold)

x = [[0., 5.], [1., 5.], [2., 5.], [3., 5.]]
y = [[7, 2], [7, 8], [42, 2], [42, 8]]
step = Pipeline([("keep", VarianceThreshold()),
                 ("vote", KNeighborsClassifier(1))])
fit = MultiOutputClassifier(step).fit(x, y)
print(fit.predict([[0.9, 1e6], [2.2, -1e6]]).tolist())
# [[7, 8], [42, 2]]`
  },
  {
    title: "What can a tie teach us?",
    text: "At the same location, half the observations say yes and half say no. The next answer stays a coin flip. But the evidence for an even split grows stronger. In the Laplace approximation, each observation adds ¼ to the precision of the underlying log odds. Their variance falls from ⅔ after two observations to 1/19 after 72.",
    try: "Move the query from 0 to 2. Which stays the same: the probability, the variance, or both? Then give yes a one-vote lead.",
    imports: "Labels, Matrix, gaussian_process::GaussianProcessClassifier",
    rust: `let model = GaussianProcessClassifier::default();
let q = array![[0.]];
for n in [2, 24, 72] {
    let x = Matrix::zeros((n, 1));
    let y = Labels::from_shape_fn(n, |i| i % 2);
    let fit = model.fit(&x, &y)?;
    let p = fit.predict_proba(&q)?;
    let (_, var) = fit.latent_mean_and_variance(&q)?;
    println!("{n}: yes {:.2}, variance {:.4}",
        p[[0, 1]], var[[0, 0]]);
}`,
    python: `import numpy as np
from sklearn_rust import GaussianProcessClassifier

model = GaussianProcessClassifier()
q = [[0.]]
for n in [2, 24, 72]:
    model.fit(np.zeros((n, 1)), np.arange(n) % 2)
    p = model.predict_proba(q)
    _, var = model.latent_mean_and_variance(q)
    print(f"{n}: yes {p[0, 1]:.2f}, variance {var[0]:.4f}")`
  },
  {
    title: "Can a class win without a vote?",
    text: "A parcel sorter always chooses bin 7. A tree chooses 12 for one parcel and 41 for the other. Their votes count against those bins with weights −1 and −2. The first tally stops at 12, so 7 wins. The second reaches 41, leaving 12 in the middle at zero. Zero beats both negative scores.",
    try: "Give the tree zero weight, then remove its column. Do you get the same answer? Look at the highest code on each row.",
    imports: "ensemble::hard_vote_indices",
    rust: `let bins = [7, 12, 41];
// Each row holds the two models' bin indices.
let votes = array![[0, 1], [0, 2]];
let weights = [-1., -2.];
let codes = hard_vote_indices(&votes, bins.len(), &weights)?;
println!("{}", codes.mapv(|i| bins[i]));
// [7, 12]`,
    python: `from sklearn_rust import (DecisionTreeClassifier,
                          DummyClassifier, VotingClassifier)

x = [[0.], [1.], [2.], [3.], [4.]]
y = [7, 7, 7, 12, 41]
members = [("prior", DummyClassifier()),
           ("tree", DecisionTreeClassifier())]
vote = VotingClassifier(members, weights=[-1., -2.])
vote.fit(x, y)
q = [[3.1], [4.1]]
print(vote.transform(q).tolist())  # [[0, 1], [0, 2]]
print(vote.predict(q).tolist())    # [7, 12]`
  },
  {
    title: "Can a class with zero training weight win?",
    text: "Two readings at +1 have labels 7 and 103. A third reading introduces label 29 but has weight zero. Logistic regression still learns three scores. With no intercept, the first two labels gain at +1, so their scores fall at −1. There, label 29 wins. At zero all three scores tie.",
    try: "Move the zero-weight reading from 50 to −50, then remove it entirely. Which change affects the number of probability columns?",
    imports: "linear_model::LogisticRegression",
    rust: `let x = array![[1.], [1.], [50.]];
let y = array![7, 103, 29];
let w = array![1., 1., 0.];
let fit = LogisticRegression::new()
    .with_fit_intercept(false)
    .fit_with_sample_weight(&x, &y, &w)?;
let q = array![[-1.], [0.]];
assert_eq!(fit.classes(), &[7, 29, 103]);
assert_eq!(fit.predict(&q)?, array![29, 7]);
println!("{}", fit.predict_proba(&q)?);`,
    python: `from sklearn_rust import LogisticRegression

x = [[1.], [1.], [50.]]
fit = LogisticRegression(fit_intercept=False)
fit.fit(x, [7, 103, 29], sample_weight=[1., 1., 0.])
q = [[-1.], [0.]]
print(fit.classes_.tolist())   # [7, 29, 103]
print(fit.predict(q).tolist()) # [29, 7]
print(fit.predict_proba(q))`
  },
  {
    title: "Why do two blank fields get different codes?",
    text: "The first column of a form has a blank in the training data. The second has only numbers. A new row leaves both blank. The first blank matches a learned missing value (−2). The second is new to its column, so it gets the unknown code (−1).",
    try: "Replace the 8 in the training table with a blank. Predict the new codes before fitting again. Which values could you recover if both codes were −1?",
    imports: "preprocessing::OrdinalEncoder",
    rust: `let blank = f64::NAN;
let forms = array![[4., 7.], [blank, 8.]];
let enc = OrdinalEncoder::fit_with_missing(
    &forms, |v| v.is_nan(), -2.,
)?.with_unknown_value(-1.)?;
let z = enc.transform(&array![[blank, blank]])?;
assert_eq!(z, array![[-2., -1.]]);
let back = enc.inverse_transform(&z)?;
assert!(back[[0, 0]].is_some_and(f64::is_nan));
assert_eq!(back[[0, 1]], None);
println!("{z}");`,
    python: `import numpy as np
from sklearn_rust import OrdinalEncoder

forms = [[4., 7.], [np.nan, 8.]]
enc = OrdinalEncoder(
    encoded_missing_value=-2,
    handle_unknown="use_encoded_value", unknown_value=-1,
).fit(forms)
z = enc.transform([[np.nan, np.nan]])
print(z.tolist())  # [[-2.0, -1.0]]
print(enc.inverse_transform(z).tolist())  # [[nan, None]]`
  },
  {
    title: "Can a row with zero weight unlock a split?",
    text: "Two readings at 0 have value 0. A reading at 1 has value 9. A fourth reading at 2 has zero weight. The tree learns one possible cut, halfway between 0 and 1. It needs at least two rows on each side. The fourth row makes the split possible, but only the 9 contributes to the right-hand mean.",
    try: "Move the fourth reading to exactly 0.5. That puts three rows on the left. Why do both predictions become 3? Now change its target from −100 to +100.",
    imports: "ensemble::HistGradientBoostingRegressor",
    rust: `let x = array![[0.], [0.], [1.], [2.]];
let y = array![0., 0., 9., -100.];
let w = array![1., 1., 1., 0.];
let fit = HistGradientBoostingRegressor::new()
    .with_max_iter(1)
    .with_learning_rate(1.)
    .with_min_samples_leaf(2)
    .fit_with_sample_weight(&x, &y, &w)?;
let q = array![[0.5], [0.51]];
println!("Cuts: {:?}", fit.bin_thresholds());
println!("{}", fit.predict(&q)?); // [0, 9]`,
    python: `from sklearn_rust import HistGradientBoostingRegressor

x = [[0.], [0.], [1.], [2.]]
y = [0., 0., 9., -100.]
fit = HistGradientBoostingRegressor(
    max_iter=1, learning_rate=1., min_samples_leaf=2,
).fit(x, y, sample_weight=[1., 1., 1., 0.])
print(fit.predict([[.5], [.51]]).tolist())  # [0.0, 9.0]`
  },
  {
    title: "Should moving the zero change a slope?",
    text: "Three sensor readings are 0, 2 and 2. Move the zero to 2⁵³ and the readings still fit in a double, but their average does not. Subtract the first reading before finding the mean. Lasso then sees the same three deviations and learns the same slope. The intercept absorbs the change of origin.",
    try: "Replace both 2s with 1s. At 2⁵³ the next larger number is two units away. Inspect the stored readings before fitting. Which information has already gone missing?",
    imports: "linear_model::Lasso",
    rust: `let x = array![[0.], [2.], [2.]];
let y = array![0., 3., 3.];
let model = Lasso::new().with_alpha(4. / 9.);
for zero in [0., 2_f64.powi(53)] {
    let fit = model.fit(&(&x + zero), &y)?;
    println!("{:.3}", fit.coef[0]); // 1.000 both times
}`,
    python: `import numpy as np
from sklearn_rust import Lasso

x = np.array([[0.], [2.], [2.]])
for zero in [0., 2.**53]:
    fit = Lasso(alpha=4/9).fit(x + zero, [0., 3., 3.])
    print(f"{fit.coef_[0]:.3f}")  # 1.000 both times`
  },
  {
    title: "Which sensor reported zero?",
    text: "A rain gauge reports zero. The next record contains only wind, a name the training data never mentioned. The last record is empty. All three rows look identical as a dense table. In compressed storage, only the first row contains an entry. Two equal offsets tell you that the row between them has no stored values.",
    try: "Add wind to the training record. Predict the four offsets before running again. Does the empty record still occupy a row?",
    imports: "feature_extraction::{DictVectorizer, Record}",
    rust: `let train = Record::from([("rain".into(), 3.)]);
let model = DictVectorizer::fit(&[train]);
let rows = [
    Record::from([("rain".into(), 0.)]),
    Record::from([("wind".into(), 5.)]),
    Record::new(),
];
let x = model.transform_sparse(&rows)?;
let (offsets, _, values) = x.into_parts();
println!("{offsets:?} {values:?}"); // [0, 1, 1, 1] [0.0]`,
    python: `from sklearn_rust import DictVectorizer

model = DictVectorizer().fit([{"rain": 3.}])
x = model.transform([{"rain": 0.}, {"wind": 5.}, {}])
print(x.indptr.tolist(), x.data.tolist())  # [0, 1, 1, 1] [0.0]`
  },
  {
    title: "Does a new cutoff rewrite yesterday?",
    text: "A sensor reads 1 on a wet day and 0 on a dry day. Count readings above zero as hits. Raise the cutoff to 2 for the next wet and dry days, which read 1 and 2. Neither qualifies. The first hit still counts, so a new signal of 3 favors rain. Recounting all four days at 2 would give both classes zero hits.",
    try: "Try 2 as the test signal. A hit must be strictly above the cutoff. Can you explain why the probability of rain falls to 37.5%?",
    imports: "naive_bayes::BernoulliNB",
    rust: `let days = array![1, 0]; // wet, dry
let mut fit = BernoulliNB::default()
    .fit(&array![[1.], [0.]], &days)?;
let next = BernoulliNB {
    binarize: Some(2.), ..BernoulliNB::new(0.5)
};
fit.partial_fit_with_config(&array![[1.], [2.]], &days, next)?;
let p = fit.predict_proba(&array![[3.]])?;
println!("{:.1}% rain", 100. * p[[0, 1]]); // 75.0%`,
    python: `from sklearn_rust import BernoulliNB

days = [1, 0]  # wet, dry
fit = BernoulliNB().partial_fit([[1.], [0.]], days, classes=[0, 1])
fit.set_params(binarize=2., alpha=.5).partial_fit([[1.], [2.]], days)
print(f"{fit.predict_proba([[3.]])[0, 1]:.1%} rain")  # 75.0%`
  }
];

let current = 0, language = "rust";
const steps = [...document.querySelectorAll(".lessons button")];
function showLesson() {
  const lesson = lessons[current];
  const imports = lesson.rust.includes("array!") ? `array, ${lesson.imports}` : lesson.imports;
  const sample = language === "python" ? lesson.python :
    `use sklearn_rust::{${imports}};\n\nfn main() -> sklearn_rust::Result<()> {\n    ${lesson.rust.replaceAll("\n", "\n    ")}\n    Ok(())\n}`;
  $("question").textContent = lesson.title;
  $("explanation").textContent = lesson.text;
  $("challenge").textContent = lesson.try;
  $("lessonModel").hidden = !steps[current].dataset.model || $("modelsLink").hidden;
  $("next").textContent = current === lessons.length - 1 ? "Open projection lab ↓" : "Next lesson →";
  steps.forEach((button,i) => button.setAttribute("aria-pressed", i === current));
  const button = steps[current], list = button.parentElement;
  const top = button.getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (top < 0) list.scrollTop += top;
  else if (top + button.offsetHeight > list.clientHeight)
    list.scrollTop += top + button.offsetHeight - list.clientHeight;
  for (const lang of ["rust","python"]) $(lang).setAttribute("aria-pressed", lang === language);
  const code = $("sample");
  code.textContent = sample;
  highlight(code);
  $("copy").textContent = "Copy code";
}
steps.forEach((button,i) => button.onclick = () => {
  current = i;
  showLesson();
  if (matchMedia("(max-width:820px)").matches) $("lesson").scrollIntoView();
});
for (const lang of ["rust","python"]) $(lang).onclick = () => { language = lang; showLesson(); };
$("next").onclick = () => {
  if (current === lessons.length - 1) { location.hash = "projection"; return; }
  current++;
  showLesson();
  $("lesson").scrollIntoView({block:"start"});
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("sample").textContent);
    $("copy").textContent = "Copied ✓";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("sample"));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    $("copy").textContent = "Selected";
  }
};
showLesson();

const y = [1,4,3,7,6,10];
const meanX = (y.length - 1)/2;
const meanY = y.reduce((a,b) => a+b) / y.length;
const xy = y.reduce((s,v,i) => s + (i-meanX)*(v-meanY),0);
const xx = y.reduce((s,_,i) => s + (i-meanX)**2,0);
const ordinate = value => 220 - 17*value;
$("pivot").setAttribute("cx",35+meanX*60);
$("pivot").setAttribute("cy",ordinate(meanY));
y.forEach((v,i) => {
  const point = document.createElementNS("http://www.w3.org/2000/svg","circle");
  point.setAttribute("cx",35 + i*60);
  point.setAttribute("cy",ordinate(v));
  point.setAttribute("r",6);
  $("points").append(point);
});
function draw() {
  const alpha = Number($("alpha").value);
  const slope = xy / (xx + alpha);
  const intercept = meanY - slope*meanX;
  $("penalty").value = alpha;
  $("fit").setAttribute("y1",ordinate(intercept));
  $("fit").setAttribute("y2",ordinate(intercept + 6*slope));
  const errors = y.map((v,i)=>v-intercept-slope*i);
  $("errors").setAttribute("d",errors.map((e,i)=>`M${35+60*i} ${ordinate(y[i])}v${17*e}`).join(""));
  const rmse = Math.hypot(...errors)/Math.sqrt(y.length);
  $("equation").value = `ŷ = ${slope.toFixed(3)}x + ${intercept.toFixed(3)} · Training RMSE ${rmse.toFixed(2)}`;
}
$("alpha").oninput = draw;
draw();

function project(center) {
  const a = Number($("offset").value);
  const horizontal = !center && 3*a*a > 8;
  const x = center || horizontal ? a : 0;
  const y = horizontal ? 0 : 3;
  const px = 50 + 29*x, py = 133 - 29*y;
  $("shift").value = a;
  $("pca").setAttribute("aria-pressed", center);
  $("svd").setAttribute("aria-pressed", !center);
  const line = horizontal ? [20,133,395,133] : [px,14,px,222];
  ["x1","y1","x2","y2"].forEach((attr,i) => $("axis").setAttribute(attr,line[i]));
  $("trainLine").setAttribute("transform", `translate(${50 + 29*a} 0)`);
  $("residual").setAttribute("x1", 50 + 29*a);
  $("residual").setAttribute("x2", px);
  $("residual").setAttribute("y2", py);
  $("reconstruction").setAttribute("transform", `translate(${px} ${py})`);
  $("projectionResult").value = `(${a}, 3) → (${x}, ${y}) · error ${Math.hypot(a-x,3-y).toFixed(2)}`;
  $("projectionHint").textContent = center ?
    "PCA subtracts the training mean. All variation is vertical, regardless of the shift." :
    `Truncated SVD keeps the ${horizontal ? "horizontal" : "vertical"} axis. Squared column lengths: ${(3*a*a).toFixed(2)} versus 8. Its axis must pass through the origin.`;
}
$("pca").onclick = () => project(true);
$("svd").onclick = () => project(false);
$("offset").oninput = () => project($("pca").getAttribute("aria-pressed") === "true");
project(true);

const names = {core:"Rust core", ferrolearn:"FerroLearn"};
let inventory = [], page = 0;
const pageSize = 8;
const inGroup = (row, source) => !source || (source === "python" ? row.python : row.source === source);
function display() {
  const query = $("search").value.trim().toLowerCase();
  const source = $("source").value;
  const matches = inventory.filter(r =>
    `${r.module}::${r.name}`.toLowerCase().includes(query) &&
    inGroup(r, source)
  );
  const first = page*pageSize;
  $("matches").textContent = matches.length ?
    `${first+1}–${Math.min(first+pageSize,matches.length)} of ${matches.length} estimators` :
    "No matches. Try a different name or filter.";
  $("results").replaceChildren();
  matches.slice(first,first+pageSize).forEach(r => {
    const link = document.createElement("a");
    const kind = r.name === "GenericUnivariateSelect" ? "enum" : "struct";
    link.href = `api/sklearn_rust/${r.module}/${kind}.${r.name}.html`;
    for (const [tag,label] of [["strong",r.name],["span",r.module],["small",`${names[r.source]} ↗`]]) {
      const part = document.createElement(tag);
      part.textContent = label;
      link.append(part);
    }
    $("results").append(link);
  });
  $("prevPage").disabled = page === 0;
  $("nextPage").disabled = first+pageSize >= matches.length;
}
$("prevPage").onclick = () => { page--; display(); };
$("nextPage").onclick = () => { page++; display(); };
$("search").oninput = $("source").onchange = () => { page = 0; display(); };
function showPython() {
  $("search").value = "";
  $("source").value = "python";
  $("source").onchange();
}
$("showPython").onclick = showPython;
window.addEventListener("hashchange", () => {
  if (location.hash === "#python-api") showPython();
});
if (location.hash === "#python-api") showPython();
display();
fetch("estimators.json").then(response => response.json()).then(rows => {
  inventory = rows;
  for (const option of $("source").options) {
    const count = rows.filter(r => inGroup(r, option.value)).length;
    option.textContent += ` · ${count}`;
    if (option.value === "python") $("boundCount").textContent = String(count).padStart(2, "0");
  }
  display();
}).catch(() => { $("matches").textContent = "Unable to load the index. Use the Rust API link above."; });
