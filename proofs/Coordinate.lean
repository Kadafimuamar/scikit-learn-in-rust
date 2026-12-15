import Std

namespace Coordinate

-- Twice the part of the ElasticNet objective depending on one coefficient.
-- a is the squared column norm plus L2 penalty, b the partial correlation,
-- and t the L1 threshold. Use integer units with denominators cleared.
def magnitude (x : Int) := if x < 0 then -x else x
def loss (a b t x : Int) := a*x*x - 2*b*x + 2*t*magnitude x

private theorem support_bound (t g x : Int) (lo : -t ≤ g) (hi : g ≤ t) :
    g*x ≤ t*magnitude x := by
  unfold magnitude
  split
  · have := Int.mul_le_mul_of_nonneg_right lo (show 0 ≤ -x by omega)
    grind
  · exact Int.mul_le_mul_of_nonneg_right hi (by omega)

-- A soft-thresholded coordinate minimizes the objective over all replacements.
-- The residual correlation b-a*w is +t or -t for active coefficients, and
-- anywhere in [-t,t] at zero.
theorem coordinate_minimum (a b t w x : Int) (ha : 0 ≤ a)
    (lo : -t ≤ b-a*w) (hi : b-a*w ≤ t)
    (active : (b-a*w)*w = t*magnitude w) :
    loss a b t w ≤ loss a b t x := by
  have h := support_bound t (b-a*w) x lo hi
  have sq : 0 ≤ (x-w)*(x-w) := by
    by_cases side : 0 ≤ x-w
    · exact Int.mul_nonneg side side
    · have neg : 0 ≤ -(x-w) := by omega
      have := Int.mul_nonneg neg neg
      grind
  have penalty := Int.mul_nonneg ha sq
  unfold loss
  grind

theorem zero_below_threshold (a b t x : Int)
    (ha : 0 ≤ a) (lo : -t ≤ b) (hi : b ≤ t) :
    loss a b t 0 ≤ loss a b t x := by
  apply coordinate_minimum a b t 0 x ha
  · simpa using lo
  · simpa using hi
  · simp [magnitude]

-- Dictionary learning: for a unit-ball atom w, a ≥ 0 is its code
-- energy and b its partial correlation. Projection gives b=(a+t)w
-- with t≥0 only on the boundary. Compare any feasible replacement v.
-- ww and vv are squared lengths, vw the inner product, bw and bv
-- the two pairings with b. Clear common positive denominators.
theorem dictionary_atom (a t ww vv vw bw bv : Int)
    (energy : 0 ≤ a) (multiplier : 0 ≤ t) (distance : 0 ≤ vv - 2*vw + ww)
    (feasible : vv ≤ 1) (boundary : t*(1-ww) = 0)
    (at_w : bw = (a+t)*ww) (at_v : bv = (a+t)*vw) :
    a*ww - 2*bw ≤ a*vv - 2*bv := by
  have := Int.mul_nonneg (show 0 ≤ a+t by omega) distance
  have := Int.mul_nonneg multiplier (show 0 ≤ 1-vv by omega)
  grind

-- One NMF coordinate with curvature a and partial correlation b net
-- of the L1 penalty. Its projected derivative is zero iff the gradient
-- is nonnegative and complementary to the current nonnegative weight.
theorem nmf_minimum (a b w x : Int) (ha : 0 ≤ a) (hx : 0 ≤ x)
    (gradient : 0 ≤ a*w-b) (active : (a*w-b)*w = 0) :
    a*w^2 - 2*b*w ≤ a*x^2 - 2*b*x := by
  have sq : 0 ≤ (x-w)*(x-w) := by
    by_cases side : 0 ≤ x-w
    · exact Int.mul_nonneg side side
    · have neg : 0 ≤ w-x := by omega
      have := Int.mul_nonneg neg neg
      grind
  have := Int.mul_nonneg ha sq
  have := Int.mul_nonneg gradient hx
  grind

-- Per prediction in a CSR row, start with its full squared energy.
-- Only stored entries need the correction (x-y)²-y², zero for x=0.
theorem nmf_sparse_energy (stored : List (Int × Int)) (implicit : Int) :
    implicit + (stored.map (fun (_,y) => y^2)).sum +
      (stored.map (fun (x,y) => x^2 - 2*x*y)).sum =
    implicit + (stored.map (fun (x,y) => (x-y)^2)).sum := by
  induction stored with
  | nil => simp
  | cons head tail ih =>
    rcases head with ⟨x,y⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Online NMF blends old and batch ratios with denominator weights.
-- The displacement of the blend from the old value, after clearing
-- the new denominator, equals the weighted batch displacement.
theorem nmf_discount (a b c d rho old batch next : Int)
    (prior : b*old = a) (incoming : d*batch = c)
    (update : (rho*b+d)*next = rho*a+c) :
    (rho*b+d)*(next-old) = d*(batch-old) := by
  rw [Int.mul_sub, update, Int.add_mul, Int.mul_assoc, prior, Int.mul_sub, incoming]
  omega

-- Graphical lasso: solve W[-i,-i] β = W[-i,i] in each column.
-- With θ[-i,i] = −β θ[i,i], off-diagonal entries of Wθ vanish.
-- Each pair contains an entry of a row and the matching entry of β.
theorem inverse_off_diagonal (pairs : List (Int × Int)) (w theta : Int)
    (solve : (pairs.map (fun p => p.1*p.2)).sum = w) :
    w*theta + (pairs.map (fun p => p.1*(-p.2*theta))).sum = 0 := by
  subst w
  induction pairs with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- The diagonal requires the reciprocal Schur complement. Clear a
-- common denominator so all three quantities can be exact integers.
theorem inverse_diagonal (variance cross theta scale : Int)
    (reciprocal : (variance-cross)*theta = scale) :
    variance*theta - cross*theta = scale := by
  rw [← Int.sub_mul, reciprocal]

-- Sparse PCA scores in a singular direction. A solution of the ridge
-- equation minimizes squared reconstruction error plus λ times score².
-- This includes a zero singular value and the unregularized limit.
theorem sparse_score_gap (s y l z t : Int) (solve : (s*s+l)*z = s*y) :
    (y-s*t)^2 + l*t^2 - ((y-s*z)^2 + l*z^2) = (s*s+l)*(t-z)^2 := by
  have := congrArg (fun a => 2*(t-z)*a) solve
  grind

-- Bayesian ridge in one singular direction: the fitted response
-- alpha*s²*y/(lambda+alpha*s²) and residual lambda*y/(lambda+alpha*s²)
-- are orthogonal-coordinate contributions. Clear the common denominator.
theorem ridge_spectral_residual (a l s y : Int) :
    ((l + a*s*s)*y - a*s*s*y)^2 = (l*y)^2 := by
  grind

-- The prior variance minus the wide-design correction equals the
-- posterior variance. A direction with zero energy loses no variance.
theorem posterior_variance (a l energy : Nat) :
    (l + a*energy) - a*energy = l := by
  omega

-- The two probes in the uncertainty lab differ only in the sign of one
-- coordinate. Noise and marginal variances cancel in their variance gap.
def predictive (noise a b c x z : Int) :=
  noise + a*x*x + 2*b*x*z + c*z*z

theorem diagonal_gap (noise a b c d : Int) :
    predictive noise a b c d (-d) - predictive noise a b c d d = -4*b*d*d := by
  unfold predictive
  grind

-- Let the binary probabilities be a/(a+b) and b/(a+b). Clearing this
-- denominator shows why we can use -p₀ for a positive observation instead
-- of subtracting one from p₁. The small tail survives even when p₁ rounds
-- to one. `wx` includes the sample weight and the current feature value.
theorem logistic_tail_gradient (a b y wx : Int) (label : y = 0 ∨ y = 1) :
    wx * (b - y*(a+b)) = wx * (if y = 1 then -a else b) := by
  rcases label with rfl | rfl <;> grind

-- L1 optimality: a zero slope is optimal for this coordinate if its
-- smooth gradient is in [-penalty, penalty]. An active slope balances
-- the signed penalty. In either case the tangent plus penalty cannot fall.
theorem l1_stationarity (gradient penalty w x : Int)
    (lo : -penalty ≤ -gradient) (hi : -gradient ≤ penalty)
    (active : -gradient*w = penalty*magnitude w) :
    0 ≤ gradient*(x-w) + penalty*(magnitude x - magnitude w) := by
  have := support_bound penalty (-gradient) x lo hi
  grind

-- At Tweedie power 3/2 and positive mean m², half the deviance is
-- 2*(sqrt(y)-m)^2/m. Clear m to avoid both division and cancellation.
theorem tweedie_square (r m : Int) :
    -4*r*m + 2*r*r + 2*m*m = 2*(r-m)^2 := by
  grind

-- One PLS deflation step for an arbitrary column. Each pair contains
-- (score, observation). Clear the denominator ‖score‖² of the least-squares
-- loading: the residual is orthogonal to the score used to deflate it.
theorem deflated_score (rows : List (Int × Int)) (energy cross : Int)
    (e : (rows.map (fun r => r.1*r.1)).sum = energy)
    (c : (rows.map (fun r => r.1*r.2)).sum = cross) :
    (rows.map (fun r => r.1*(energy*r.2 - cross*r.1))).sum = 0 := by
  suffices (rows.map (fun r => r.1*(energy*r.2 - cross*r.1))).sum =
      energy*(rows.map (fun r => r.1*r.2)).sum -
      cross*(rows.map (fun r => r.1*r.1)).sum by grind
  clear e c
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- The residual sum of squares at any alternate loading differs from
-- that at the least-squares loading by a squared displacement.
theorem deflation_gap (energy cross loading total : Int) :
    energy * ((total - 2*cross*loading + energy*loading^2) - total) + cross^2 =
      (energy*loading-cross)^2 := by
  grind

-- CCA: removing the weight component from a least-squares solution
-- subtracts a multiple of t = A w. Projecting the fitted response off t
-- cancels that change. Here norm = tᵀt and dot = tᵀ A x.
theorem deflated_pseudoinverse (a t norm dot shift : Int) :
    norm*(a - shift*t) - t*(dot - shift*norm) = norm*a - t*dot := by
  grind

-- For one feature across all tasks, write the partial correlations as
-- a*w + g where g is in the Euclidean ball of radius lambda, supporting
-- the norm at w. Compare to any candidate v. ww, vv and vw are the
-- three inner products; the remaining hypotheses are the squared
-- distance and the supporting inequality from Cauchy-Schwarz.
theorem block_minimum (a ww vv vw corrW corrV lambda normW normV : Int)
    (curvature : 0 ≤ a) (distance : 0 ≤ vv - 2*vw + ww)
    (active : corrW - a*ww = lambda*normW)
    (support : corrV - a*vw ≤ lambda*normV) :
    a*ww - 2*corrW + 2*lambda*normW ≤ a*vv - 2*corrV + 2*lambda*normV := by
  have := Int.mul_nonneg curvature distance
  grind

-- Each observation is (weight, reading). Changing the origin before
-- accumulating deviations leaves the centered coordinate unchanged.
-- Multiply through by the total mass to avoid rounding a fractional mean.
theorem centered_coordinate (rows : List (Int × Int)) (x origin : Int) :
    (rows.map Prod.fst).sum * (x-origin) -
        (rows.map (fun r => r.1*(r.2-origin))).sum =
      (rows.map Prod.fst).sum * x - (rows.map (fun r => r.1*r.2)).sum := by
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- CSR centering can be implicit. The new weighted residual sum after a
-- coefficient change delta uses just the old sum and the column mean.
theorem sparse_residual_update (rows : List (Int × Int)) (delta mean mass : Int)
    (column : (rows.map Prod.snd).sum = mass*mean) :
    (rows.map (fun r => r.1+delta*r.2)).sum =
      (rows.map Prod.fst).sum + delta*mass*mean := by
  suffices (rows.map (fun r => r.1+delta*r.2)).sum =
      (rows.map Prod.fst).sum + delta * (rows.map Prod.snd).sum by grind
  clear column
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- OMP appends a new orthogonal direction q. With the denominator
-- cleared, taking the projection step reduces residual energy by the
-- squared correlation divided by the energy of q. Each pair is (q,r).
theorem pursuit_energy (rows : List (Int × Int)) (energy cross : Int)
    (e : (rows.map (fun r => r.1^2)).sum = energy)
    (c : (rows.map (fun r => r.1*r.2)).sum = cross) :
    (rows.map (fun r => (energy*r.2 - cross*r.1)^2)).sum =
      energy^2 * (rows.map (fun r => r.2^2)).sum - energy*cross^2 := by
  suffices (rows.map (fun r => (energy*r.2 - cross*r.1)^2)).sum =
      energy^2 * (rows.map (fun r => r.2^2)).sum -
      2*energy*cross * (rows.map (fun r => r.1*r.2)).sum +
      cross^2 * (rows.map (fun r => r.1^2)).sum by grind
  clear e c
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- The signed correlation of a candidate meets the decreasing active
-- level at t = (level-corr)/(1-rate). Denominators are cleared.
theorem equiangular_join (level corr rate t : Int)
    (step : t*(1-rate) = level-corr) :
    level-t = corr-rate*t := by grind

-- Removing a column from the thin QR basis uses a rotation of every
-- remaining pair of entries. The two columns keep their inner product.
theorem qr_rotation (c s scale x y u v : Int) (unit : c^2+s^2 = scale^2) :
    (c*x+s*y)*(c*u+s*v) + (c*y-s*x)*(c*v-s*u) = scale^2*(x*u+y*v) := by
  rw [← unit]
  grind

-- At any point t/d between adjacent knots, squared residuals depend
-- only on the endpoint squares and squared displacement. Sum over the
-- validation rows to store just these three numbers per path segment.
theorem validation_interpolation (a b t d : Int) :
    ((d-t)*a+t*b)^2 = d*((d-t)*a^2+t*b^2)-t*(d-t)*(a-b)^2 := by grind

-- The Huber contribution 2*z*r - s*z² maximizes over |z| ≤ epsilon.
-- The clip condition says the remaining residual r-s*z points outward,
-- so replacing z by any feasible u cannot increase the value.
theorem huber_clipped (s r z u : Int) (scale : 0 ≤ s)
    (clip : (r-s*z)*(u-z) ≤ 0) :
    2*u*r-s*u^2 ≤ 2*z*r-s*z^2 := by
  have sq : 0 ≤ (u-z)*(u-z) := by
    by_cases h : 0 ≤ u-z
    · exact Int.mul_nonneg h h
    · have neg : 0 ≤ z-u := by omega
      have := Int.mul_nonneg neg neg
      grind
  have := Int.mul_nonneg scale sq
  grind

-- With a fixed clipping set the scale-dependent terms are a*s + b/s,
-- where a = total mass - epsilon² * clipped mass, b = inlier SSE.
-- At b = a*s² the excess at t, multiplied by t, is an exact square.
theorem huber_scale_excess (a b s t : Int) (stationary : b = a*s^2) :
    a*t^2 + b - 2*a*s*t = a*(t-s)^2 := by grind

-- In a sparse centered design the two matrix-vector products must be
-- adjoints. For one feature, push the common offset outside the dot
-- product and through the row scaling (the square root of the weight).
theorem lsqr_adjoint (rows : List (Int × Int × Int)) (mean v : Int) :
    (rows.map (fun r => r.2.2 * (r.2.1 * ((r.1-mean)*v)))).sum =
    v * ((rows.map (fun r => r.1 * r.2.1 * r.2.2)).sum -
         mean * (rows.map (fun r => r.2.1 * r.2.2)).sum) := by
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- A RANSAC trial can be abandoned only when even classifying every
-- remaining row as an inlier would leave it strictly behind the best.
theorem consensus_pruning (found remaining best more : Nat)
    (behind : found + remaining < best) (bound : more ≤ remaining) :
    found + more < best := by omega

-- For q successes out of d equiprobable draws, one additional independent
-- trial transfers exactly q/d of the remaining failure mass to success.
theorem consensus_trials (q d : Int) (k : Nat) :
    d^(k+1) - (d-q)^(k+1) =
      d * (d^k - (d-q)^k) + q * (d-q)^k := by
  rw [Int.pow_succ', Int.pow_succ']
  grind

-- In a singular direction with value s, adding the implicit damping
-- row d changes the curvature to s²+d². The gap to the optimum is a
-- squared displacement, even with repeated or zero singular values.
theorem damped_ridge_gap (s d y x w : Int)
    (normal : (s*s+d*d)*w = s*y) :
    ((s*x-y)^2 + (d*x)^2) - ((s*w-y)^2 + (d*w)^2) =
      (s*s+d*d)*(x-w)^2 := by
  have := congrArg (fun a => a*(x-w)) normal
  grind

-- A linear smoother reproduces the fit with a row deleted if that
-- observation is replaced by its deleted prediction. Only h_ii times
-- the change in observation can affect the ith fitted value. This gives
-- the PRESS formula after clearing the leverage denominator.
theorem ridge_deleted_residual (y fitted deleted h scale : Int)
    (linear : scale*(fitted-deleted) = h*(y-deleted)) :
    (scale-h)*(y-deleted) = scale*(y-fitted) := by grind

-- In the sample-space inverse both the residual and 1-h_ii
-- contain a factor lambda, which cancels from their ratio.
theorem ridge_dual_deletion (residual diagonal lambda : Int) :
    (lambda*residual)*diagonal = residual*(lambda*diagonal) := by grind

-- Logistic validation masks a held-out row by setting its weight to
-- zero. The same identity applies to each gradient coordinate.
theorem masked_fold (left right : List (Int × Int)) (loss : Int) :
    ((left ++ (0,loss)::right).map (fun x => x.1*x.2)).sum =
    ((left ++ right).map (fun x => x.1*x.2)).sum := by
  simp

-- For a binary label y with n held-out examples of its class, Platt's
-- target is (n*y+1)/(n+2). Compute the hard-label loss and a signed
-- correction instead. With z=1 and base=p this also gives the gradient.
theorem platt_signed_offset (n y z base : Int) :
    (n+2)*(base-y*z) + (2*y-1)*z = (n+2)*base - (n*y+1)*z := by grind

-- A row carries its class, nonnegative weight, and loss (or one gradient
-- coordinate) at fixed logits. Zero mass permits skipping these rows in
-- the sum. It does not permit changing the number of logits.
theorem masked_class (rows : List (Nat × Nat × Int)) (label : Nat)
    (zero : ((rows.filter (fun r => r.1 == label)).map (fun r => r.2.1)).sum = 0) :
    (rows.map (fun r => (r.2.1 : Int) * r.2.2)).sum =
      ((rows.filter (fun r => r.1 != label)).map (fun r => (r.2.1 : Int) * r.2.2)).sum := by
  induction rows with
  | nil => simp
  | cons r rows ih =>
    by_cases h : r.1 = label
    · simp [h] at zero
      simp [h, zero.1, ih zero.2]
    · simp [h] at zero
      simp [h, ih zero]

-- With denominators cleared, averaging parameter vectors before
-- computing a logit gives the same value as averaging the fold logits.
theorem mean_logit (models : List (Int × Int)) (x : Int) :
    (models.map (fun m => m.1*x+m.2)).sum =
    (models.map Prod.fst).sum*x+(models.map Prod.snd).sum := by
  induction models with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons,List.sum_cons]
    grind

-- A weighted pinball term is the support function of the interval
-- [w*(q-1), w*q]. Here `lo` and `hi` include weight and scale.
def pinball (lo hi r : Int) := if r < 0 then lo*r else hi*r

theorem pinball_support (lo hi u r : Int) (left : lo ≤ u) (right : u ≤ hi) :
    u*r ≤ pinball lo hi r := by
  unfold pinball
  split
  · have := Int.mul_le_mul_of_nonneg_right left (show 0 ≤ -r by omega)
    grind
  · exact Int.mul_le_mul_of_nonneg_right right (by omega)

-- Scalar dual lower bound: summing these inequalities over residuals
-- and slopes cancels the design terms via g = Xᵀu. The intercept has
-- penalty zero, hence its correlation must vanish.
theorem quantile_bound (lo hi u r t g b : Int)
    (left : lo ≤ u) (right : u ≤ hi) (neg : -t ≤ g) (pos : g ≤ t) :
    u*r + g*b ≤ pinball lo hi r + t*magnitude b :=
  Int.add_le_add (pinball_support lo hi u r left right) (support_bound t g b neg pos)

-- Sparse averaged SGD keeps a correction and an unmaterialized sum
-- of scales. Updating one raw coordinate preserves the preceding sum
-- and includes the new, shrunken coordinate exactly once.
theorem sparse_average_update (sum pending raw delta scale : Int) :
    (sum - pending * delta) + (pending + scale) * (raw + delta) =
    (sum + pending * raw) + scale * (raw + delta) := by grind

-- Correcting only the gradient, as in scikit-learn 1.10, also charges
-- the signed L1 change to every scale still pending since the last flush.
theorem lazy_truncation_gap (sum pending raw gradient shrink scale : Int) :
    (sum - pending * gradient) + (pending + scale) * (raw + gradient + shrink) -
      ((sum + pending * raw) + scale * (raw + gradient + shrink)) =
    pending * shrink := by grind

-- Squared-error SGD without an intercept, clipping or decay truncation.
-- On the same row, m = sample weight * squared row norm. Clear the
-- denominator d of the step size eta/d. The prediction error relative
-- to the penalized fixed point scales by 1 - eta*(lambda+m)/d.
theorem sgd_prediction_step (score next optimum y m lambda eta d : Int)
    (stationary : (lambda+m)*optimum = m*y)
    (update : d*next = (d-eta*lambda)*score + eta*m*(y-score)) :
    d*(next-optimum) = (d-eta*(lambda+m))*(score-optimum) := by
  have := congrArg (fun a => eta*a) stationary
  grind

-- A CSR prediction skips implicit zeros. Removing zero-valued terms
-- preserves each binary classifier's dot product in exact arithmetic.
theorem sparse_topic_score (terms : List (Int × Int)) :
    ((terms.filter (fun t => t.1 != 0)).map (fun t => t.1 * t.2)).sum =
    (terms.map (fun t => t.1 * t.2)).sum := by
  induction terms with
  | nil => rfl
  | cons head tail ih =>
    by_cases h : head.1 = 0 <;> simp [h, ih]

-- Criteo: all signed unit features sharing one bucket use the same
-- weight. Coalescing them first, even if they cancel, preserves the logit.
theorem signed_bucket (signs : List Int) (weight : Int) :
    signs.sum * weight = (signs.map (fun s => s * weight)).sum := by
  induction signs with
  | nil => simp
  | cons head tail ih => simp [Int.add_mul, ih]

-- For an unregularized passive-aggressive I step with no intercept,
-- an uncapped update reaches the unit margin in a single step.
theorem passive_margin (score label norm step : Int)
    (sign : label*label = 1) (move : step*norm = 1 - label*score) :
    label*(score + label*step*norm) = 1 := by grind

-- Ridge lab: s and t are training SSE, u and v squared slope norms.
-- Each fit beats the other under its own penalty. Clear denominators
-- in the two objective comparisons; the intercept is outside the norm.
theorem ridge_tradeoff (a b s t u v : Int) (ha : 0 ≤ a) (hab : a < b)
    (first : s + a*u ≤ t + a*v) (second : t + b*v ≤ s + b*u) :
    v ≤ u ∧ s ≤ t := by
  have smaller : v ≤ u := by
    by_cases h : v ≤ u
    · exact h
    · have := Int.mul_pos (show 0 < b-a by omega) (show 0 < v-u by omega)
      grind
  have := Int.mul_le_mul_of_nonneg_left smaller ha
  exact ⟨smaller, by omega⟩

end Coordinate
