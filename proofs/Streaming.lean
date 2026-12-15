import Std

/- Exact-arithmetic specifications. Cross multiplication avoids division and
   rounding. The same identities apply to each entry of XᵀX and Xᵀy. -/
namespace Streaming

private theorem square_nonneg (x : Int) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -x := by omega
    have same : x*x = -x * -x := by grind
    rw [same]
    exact Int.mul_nonneg h' h'

-- A weighted mean lies between the two shard means.
theorem mean_bounds (a b x y : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) (h : x ≤ y) :
    (a+b)*x ≤ a*x+b*y ∧ a*x+b*y ≤ (a+b)*y := by
  constructor
  · have := Int.mul_le_mul_of_nonneg_left h hb
    grind
  · have := Int.mul_le_mul_of_nonneg_left h ha
    grind

-- Re-centering the two shards contributes n₁ n₂ / (n₁+n₂) times
-- the product of their differences in means (denominators cleared).
theorem centered_merge (a b x y u v : Int) :
    (a+b)*(a*x*u+b*y*v) - (a*x+b*y)*(a*u+b*v) =
      a*b*(y-x)*(v-u) := by
  grind

-- For GaussianNB, append x to n earlier observations with sum s and
-- sum of squares q. The centered sum of squares was (n*q-s*s)/n.
-- Updating it adds n/(n+1) times the squared gap to the old mean.
-- This applies separately to the whole population and the chosen class.
theorem gaussian_append (n s q x : Int) :
    n * ((n+1)*(q+x*x) - (s+x)*(s+x)) =
      (n+1)*(n*q - s*s) + (n*x-s)*(n*x-s) := by
  grind

-- Equal priors, likelihoods a > b > 0. Counting the same observation
-- twice under conditional independence increases a/(a+b) to a²/(a²+b²).
-- We clear the positive denominators; neither class gained any information.
theorem duplicate_likelihood (a b : Int) (pos : 0 < b) (larger : b < a) :
    a * (a*a+b*b) < a*a * (a+b) := by
  have gap := Int.mul_pos (Int.mul_pos (Int.lt_trans pos larger) pos)
    (Int.sub_pos_of_lt larger)
  grind

-- A sensor with the same likelihood c in every class changes neither
-- the normalized probability for one class nor the ordering. Here a
-- is its unnormalized weight and b is the sum over the other classes.
theorem common_sensor_likelihood (a b c : Int)
    (mass : 0 < a + b) (factor : 0 < c) :
    0 < c*a + c*b ∧ (c*a)*(a+b) = a*(c*a+c*b) ∧ (c*a < c*b ↔ a < b) := by
  have total := Int.mul_pos factor mass
  rw [Int.mul_add] at total
  exact ⟨total, by grind, Int.mul_lt_mul_left factor⟩

-- Two constant segments, one scored row each. A perfectly predicted
-- target can still have arbitrarily large scatter. Checking only the
-- residual sum of squares cannot protect a multi-metric checkpoint.
theorem perfect_segment_scatter (x limit : Int) (large : limit < 2*x*x) :
    (x-x)*(x-x) + (-x - -x)*(-x - -x) = 0 ∧
    2*limit < 2*(x*x+(-x)*(-x)) - (x + -x)*(x + -x) := by
  constructor
  · simp
  · have twice := Int.mul_lt_mul_of_pos_left large (by decide : (0 : Int) < 2)
    grind

-- With the same shard means throughout, we can form XᵀX and Xᵀy from
-- independent blocks of centered rows without another mean correction.
theorem centered_blocks (xs ys : List (Int × Int)) (mx my : Int) :
    let product := fun (p : Int × Int) => (p.1-mx)*(p.2-my)
    ((xs ++ ys).map product).sum = (xs.map product).sum + (ys.map product).sum := by
  simp [List.sum_append]

-- Splitting a row stream at any boundary preserves the centered sufficient
-- statistic: each side can be accumulated independently and then merged.
theorem centered_split (rows : List (Int × Int)) (k : Nat) (mx my : Int) :
    let product := fun (p : Int × Int) => (p.1-mx)*(p.2-my)
    ((rows.take k).map product).sum + ((rows.drop k).map product).sum =
      (rows.map product).sum := by
  simpa [List.take_append_drop] using
    (centered_blocks (rows.take k) (rows.drop k) mx my).symm

-- Interpolate a feature value x between two distinct quantile landmarks
-- a and b, with reference ranks lo and hi. Interpolation on the inverse
-- map recovers x after clearing both spans.
theorem quantile_roundtrip (a b lo hi x : Int) :
    let rank := (b-x)*lo + (x-a)*hi
    ((b-a)*hi-rank)*a + (rank-(b-a)*lo)*b = (b-a)*(hi-lo)*x := by
  dsimp
  grind

-- For repeated landmarks, reversing the rank order reflects the
-- midpoint about one half, expressed here in double-rank units.
theorem quantile_tie (lo hi last : Nat) (h : lo ≤ hi) (top : hi ≤ last) :
    (lo+hi) + ((last-hi)+(last-lo)) = 2*last := by
  omega

-- Power transformation: T is the fitted feature and D its derivative
-- in λ. Rescaling T by a factor a(λ) adds b/a to the ratio
-- Cov(T,D)/Var(T), b=a'. This is the term removed by the log Jacobian.
-- Here v=Var(T), c=Cov(T,D). Clear a²*v in the identity.
theorem power_score_shift (a b v c jacobian : Int) :
    (a*a*c + a*b*v) - (a*a*jacobian + a*b)*v = a*a*(c-jacobian*v) := by
  grind

-- A k-means bin split at the midpoint between two sorted centers
-- assigns the right half to a center at least as close as the left.
theorem bin_midpoint (a b x : Int) (sorted : a ≤ b) (right : a+b ≤ 2*x) :
    (x-b)*(x-b) ≤ (x-a)*(x-a) := by
  have h := Int.mul_nonneg (show 0 ≤ b-a by omega) (show 0 ≤ 2*x-a-b by omega)
  grind

-- Adjacent one-hot feature blocks cannot encode the same coordinate.
theorem bin_disjoint (base width i j : Nat) (hi : i < width) :
    base + i < base + width + j := by omega

-- One Cox–de Boor update distributes each lower-degree weight across
-- adjacent basis functions without changing its mass (clear b-a).
theorem spline_split (a b x w : Int) :
    (b-x)*w + (x-a)*w = (b-a)*w := by grind

-- Evaluating the final split at x + d*dx adds the two opposite boundary
-- derivative terms for linear extrapolation, with denominator b-a cleared.
theorem spline_tangent (a b x w d dx : Int) :
    (b-(x+d*dx))*w = (b-x)*w - dx*(d*w) ∧
    (x+d*dx-a)*w = (x-a)*w + dx*(d*w) := by grind

-- The moments on either side of a held-out fold combine independently
-- of that fold. Cross multiply the variance numerator n * sum(x²) - sum(x)².
theorem target_exclude (n held l h r ll hh rr : Int) :
    ((n+held)-held)*((ll+hh+rr)-hh) - ((l+h+r)-h)*((l+h+r)-h) =
      n*(ll+rr) - (l+r)*(l+r) := by grind

-- Encoding with prior count s shrinks the gap to the global mean g
-- by a factor n/(n+s). Clear the denominator n+s.
theorem target_shrink (n s localMean g : Int) :
    n*localMean + s*g - (n+s)*g = n*(localMean-g) := by grind

-- The correction to a diagonal (variance) cannot be negative.
theorem variance_correction (a b x y : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ a*b*(y-x)*(y-x) := by
  rw [Int.mul_assoc]
  exact Int.mul_nonneg (Int.mul_nonneg ha hb) (square_nonneg _)

-- Lloyd's in-place reassignment records whether any (old, new) label pair
-- differs. Reducing those flags detects the same fixed point as retaining
-- both label vectors and comparing them after the pass.
theorem labels_stable (pairs : List (Nat × Nat)) :
    pairs.any (fun p => p.1 != p.2) = false ↔
      pairs.map Prod.fst = pairs.map Prod.snd := by
  induction pairs with
  | nil => simp
  | cons pair pairs ih => simp [ih]

-- In one coordinate, replacing a center by the sample mean cannot increase SSE.
def sse (n total squares center : Int) :=
  squares - 2*center*total + n*center*center

theorem centroid_step (n total squares old mean : Int)
    (hn : 0 ≤ n) (hm : total = n*mean) :
    sse n total squares mean ≤ sse n total squares old := by
  have diff : sse n total squares old - sse n total squares mean =
      n*((old-mean)*(old-mean)) := by
    unfold sse
    grind
  have nonneg : 0 ≤ n*((old-mean)*(old-mean)) := Int.mul_nonneg hn (square_nonneg _)
  omega

-- The online centroid update minimizes the prior mass times the movement
-- cost plus the new batch's SSE, for fixed assignments. No old rows needed.
theorem mini_batch_step (a b old total squares next candidate : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a*old + total = (a+b)*next) :
    a*(next-old)^2 + sse b total squares next ≤
    a*(candidate-old)^2 + sse b total squares candidate := by
  have bound := centroid_step (a+b) (a*old+total) (squares+a*old*old)
    candidate next (by omega) h
  unfold sse at *
  grind

-- With fixed child memberships, fitting separate weighted means never
-- increases the parent loss. The same inequality sums across coordinates.
theorem bisect_sse (a b left right u v old x y : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hx : left = a*x) (hy : right = b*y) :
    sse a left u x + sse b right v y ≤
    sse (a+b) (left+right) (u+v) old := by
  have hl := centroid_step a left u old x ha hx
  have hr := centroid_step b right v old y hb hy
  have split : sse (a+b) (left+right) (u+v) old =
      sse a left u old + sse b right v old := by
    unfold sse
    grind
  omega

-- Mean shift maximizes a sum of positive parts max(0, h² - distance²).
-- On the old neighborhood, taking its mean increases the unclipped sum;
-- dropping newly negative terms and adding new neighbors can only help.
theorem shift_step (n total squares old mean radius adjusted : Int)
    (hn : 0 ≤ n) (hm : total = n*mean)
    (h : n*radius^2 - sse n total squares mean ≤ adjusted) :
    n*radius^2 - sse n total squares old ≤ adjusted := by
  have bound := centroid_step n total squares old mean hn hm
  omega

-- Affinity propagation: the support column includes the diagonal self-vote
-- and positive votes. Excluding one row recovers the off-diagonal message.
theorem availability (self vote other : Int) :
    min 0 (self + max 0 vote + other - max 0 vote) = min 0 (self + other) := by
  omega

-- Ward's merge cost for one coordinate, clearing the common denominator.
-- Its linkage height is the square root of twice this increase in SSE.
theorem ward_merge (a b x y m : Int) (h : a*x + b*y = (a+b)*m) :
    (a+b) * (a*(x-m)^2 + b*(y-m)^2) = a*b*(x-y)^2 := by
  have zero : (a*(x-m)+b*(y-m))^2 = 0 := by
    have t : a*(x-m)+b*(y-m) = 0 := by grind
    rw [t]
    decide
  grind

-- BIRCH tests the mean squared radius of a prospective subcluster.
-- The alternative centered form avoids subtracting large uncentered terms.
theorem birch_radius (n total squares mean : Int) (h : total = n*mean) :
    n * sse n total squares mean = n*squares - total^2 := by
  rw [h]
  unfold sse
  grind

-- Relaxing an OPTICS reachability key admits a row at radius r precisely
-- when it was already reachable, or the proposed edge is short enough and
-- its source is a core point at that radius.
theorem reachability_cut (old core distance r : Int) :
    min old (max core distance) ≤ r ↔
      old ≤ r ∨ (core ≤ r ∧ distance ≤ r) := by
  omega

-- A strict cut in mutual reachability connects exactly the close pairs
-- whose endpoints both satisfy the core test (DBSCAN without borders).
theorem mutual_reachability_cut (a b distance r : Int) :
    max (max a b) distance < r ↔ a < r ∧ b < r ∧ distance < r := by
  omega

-- The excess-of-mass objective for two disjoint child subtrees separates.
-- A branch beats every descendant combination iff it beats the two optima.
theorem stability_selection (parent left right : Int) :
    left + right ≤ parent ↔
      ∀ a b : Int, a ≤ left → b ≤ right → a + b ≤ parent := by
  constructor
  · intro h a b ha hb
    omega
  · intro h
    exact h left right (by omega) (by omega)

-- One undirected edge contributes a squared difference to the Laplacian
-- energy. Consequently a constant signal has energy zero on each component.
theorem laplacian_edge (w x y : Int) (hw : 0 ≤ w) :
    0 ≤ w*x*x + w*y*y - 2*w*x*y ∧
    w*x*x + w*y*y - 2*w*x*y = w*((x-y)*(x-y)) := by
  have h := Int.mul_nonneg hw (square_nonneg (x-y))
  grind

-- Squared distance is nonnegative and exactly zero only for equal coordinates.
theorem squared_distance (x y : Int) :
    0 ≤ (x-y)*(x-y) ∧ ((x-y)*(x-y) = 0 ↔ x = y) := by
  constructor
  · exact square_nonneg _
  · rw [Int.mul_eq_zero]
    omega

-- A sparse row can be projected before centering. Each triple contains
-- a value, its training mean and the corresponding component loading.
theorem center_after_projection (xs : List (Int × Int × Int)) :
    (xs.map (fun p => (p.1 - p.2.1) * p.2.2)).sum =
    (xs.map (fun p => p.1 * p.2.2)).sum - (xs.map (fun p => p.2.1 * p.2.2)).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rw [Int.sub_mul]
    omega

-- Split centering between the row and its projected offset. A large
-- training mean may be removed immediately, even when the new reading
-- is an implicit zero. Smaller means share one offset per component.
theorem split_projection_center (xs : List (Int × Int × Int × Bool)) :
    (xs.map (fun (x, m, w, _) => (x - m) * w)).sum =
    (xs.map (fun (x, m, w, early) => (if early then x - m else x) * w)).sum -
    (xs.map (fun (_, m, w, early) => if early then 0 else m * w)).sum := by
  induction xs with
  | nil => simp
  | cons entry xs ih =>
    rcases entry with ⟨x, m, w, early⟩
    cases early <;> simp only [List.map_cons, List.sum_cons, ih] <;> simp <;> grind

-- The Reuters check never expands a sparse query. Start with the energy
-- of the training mean, then add x(x-2m) at each stored coordinate.
-- The second summand vanishes for every implicit zero.
theorem sparse_centered_energy (xs : List (Int × Int)) :
    (xs.map (fun (x, m) => (x - m)^2)).sum =
      (xs.map (fun (_, m) => m^2)).sum +
      (xs.map (fun (x, m) => x * (x - 2*m))).sum := by
  induction xs with
  | nil => simp
  | cons entry xs ih =>
    rcases entry with ⟨x, m⟩
    simp only [List.map_cons, List.sum_cons, ih]
    grind

-- The blank query lies 12/5 units from the line through (4,0) and
-- (0,3). For any point on 3x + 4y = 12, the excess squared distance
-- above 144/25 is the squared displacement along the line.
theorem blank_note_error (x y scale : Int) (line : 3*x + 4*y = 12*scale) :
    25 * (x^2 + y^2) = 144 * scale^2 + (4*x - 3*y)^2 := by
  have h := congrArg (fun v : Int => v^2) line
  grind

-- The projection lab uses rows (a,−2), (a,0), (a,2). For direction (u,v),
-- the sum of squared scores is bounded by the larger column energy times
-- the squared direction length. The two coordinate axes attain the bound
-- in their respective regimes. Centering is the special case a = 0.
def energy (a u v : Int) :=
  (a*u-2*v)*(a*u-2*v) + (a*u)*(a*u) + (a*u+2*v)*(a*u+2*v)

theorem lab_horizontal (a u v : Int) (h : 8 ≤ 3*a*a) :
    energy a u v ≤ energy a 1 0 * (u*u + v*v) := by
  have bound := Int.mul_le_mul_of_nonneg_right h (square_nonneg v)
  unfold energy
  grind

theorem lab_vertical (a u v : Int) (h : 3*a*a ≤ 8) :
    energy a u v ≤ energy a 0 1 * (u*u + v*v) := by
  have bound := Int.mul_le_mul_of_nonneg_right h (square_nonneg u)
  unfold energy
  grind

-- For a residual z shifted by d, put r=‖z‖², s=‖d‖² and t=z·d.
-- Summing over centered residuals eliminates terms linear in z or t.
-- The remaining terms are exactly the contractions used by CovarianceStats.
theorem fourth_moment_shift (r s t : Int) :
    (r + 2*t + s)^2 = r^2 + 4*r*t + 2*s*r + 4*t^2 + s^2 + 4*s*t := by
  grind

theorem third_moment_shift (r s t z d : Int) :
    (r + 2*t + s)*(z+d) = r*z + 2*t*z + (r+s)*d + s*z + 2*t*d := by
  grind

-- Shrinking a covariance toward trace/p times I preserves the total
-- variance. a/b is the shrinkage fraction; clear b*p on both sides.
theorem shrinkage_trace (a b p trace : Int) :
    (b-a)*trace*p + p*a*trace = b*p*trace := by
  grind

-- A residual e with weight w contributes w(e-b)^2 to centered error.
-- If b is the weighted mean residual, centering removes exactly the
-- squared bias times the mass. This is the gap between the numerators
-- of R² and explained variance.
theorem residual_bias (rows : List (Int × Int)) (b : Int)
    (mean : (rows.map (fun r => r.1*r.2)).sum = (rows.map Prod.fst).sum*b) :
    (rows.map (fun r => r.1*r.2^2)).sum =
      (rows.map (fun r => r.1*(r.2-b)^2)).sum + (rows.map Prod.fst).sum*b^2 := by
  suffices (rows.map (fun r => r.1*(r.2-b)^2)).sum =
      (rows.map (fun r => r.1*r.2^2)).sum - 2*b*(rows.map (fun r => r.1*r.2)).sum +
        (rows.map Prod.fst).sum*b^2 by grind
  clear mean
  induction rows with
  | nil => simp
  | cons head tail ih =>
    simp only [List.map_cons, List.sum_cons]
    grind

-- A forecast formed by folding only the available training prefix is
-- independent of any later labels, even if the suffix changes length.
theorem forecast_prefix {Row State Output : Type}
    (step : State → Row → State) (predict : State → Output) (init : State)
    (seen future : List Row) :
    predict (((seen ++ future).take seen.length).foldl step init) =
    predict (seen.foldl step init) := by
  simp

-- A post clock records just the start of a second. A statement about
-- ordering must hold for every possible instant in that half-open range.
-- A measurement exactly at its end is strictly later than the post.
theorem posted_second (start event : Int) :
    (start + 1000 ≤ event ↔
      ∀ post : Int, start ≤ post → post < start + 1000 → post < event) ∧
    (event < start ↔
      ∀ post : Int, start ≤ post → post < start + 1000 → event < post) := by
  constructor
  · constructor
    · intros; omega
    · intro all
      have := all (start + 999) (by omega) (by omega)
      omega
  · constructor
    · intros; omega
    · intro all
      exact all start (by omega) (by omega)

-- Predicting the change d instead of repeating the last reading. The
-- difference is negative precisely when the new forecast has lower SSE.
theorem forecast_excess (last d target : Int) :
    (last + d - target)^2 - (last - target)^2 = d * (d - 2 * (target - last)) := by
  grind

-- One unpenalized least-squares SGD step at rate 1/20, intercept included.
-- For row (x,y), let e = label - prediction. A later query (u,v) changes
-- by e times the augmented dot product divided by 20, clearing denominators.
theorem online_sgd_response (a b c x y e u v : Int) :
    (20*a + e*x)*u + (20*b + e*y)*v + (20*c + e) - 20*(a*u + b*v + c) =
    e*(1 + x*u + y*v) := by
  grind

-- The split is inclusive of the last prefix receipt. An already issued
-- forecast whose label arrives later belongs to neither evaluation set.
theorem forecast_partition (issued received cutoff : Nat) (causal : issued ≤ received) :
    (if received ≤ cutoff then 1 else 0) +
    (if issued ≤ cutoff ∧ cutoff < received then 1 else 0) +
    (if cutoff < issued then 1 else 0) = 1 := by
  grind

-- On the same targets, comparing absolute-error totals is enough to
-- minimize the prefix MAE. No statement here orders future errors.
theorem prefix_selection (slow fast : List Int)
    (same : slow.length = fast.length) (positive : 0 < slow.length) :
    let chosen := if fast.sum < slow.sum then fast.sum else slow.sum
    chosen * (slow.length : Int) ≤ slow.sum * (fast.length : Int) ∧
    chosen * (fast.length : Int) ≤ fast.sum * (slow.length : Int) := by
  dsimp
  rw [← same]
  split <;> constructor <;> apply Int.mul_le_mul_of_nonneg_right <;> omega

-- Dropped work has no response time. Late completions remain in the
-- completed population, so the three disjoint counts exhaust the offer.
theorem scheduled_accounting (offered done late dropped : Nat)
    (accounted : done + dropped = offered) (h : late ≤ done) :
    (done - late) + late + dropped = offered := by
  omega

-- A target is grouped only after its value is known. Both sums have the
-- same denominator (the entire later set) when contributing to overall MAE.
theorem forecast_group_cost {Row : Type} (rows : List Row)
    (last observed predict : Row → Int) :
    let miss := fun r => (predict r - observed r).natAbs
    ((rows.filter (fun r => last r == observed r)).map miss).sum +
    ((rows.filter (fun r => last r != observed r)).map miss).sum =
    (rows.map miss).sum := by
  dsimp
  induction rows with
  | nil => simp
  | cons r rows ih =>
    by_cases h : last r = observed r <;> simp [h] <;> omega

-- Scores refer to fixed forecasts. Removing an issue block removes exactly
-- its paired losses; it does not replay training without those observations.
theorem omission_total {Row : Type} (rows : List Row) (inside : Row → Bool)
    (delta : Row → Int) :
    ((rows.filter fun r => !(inside r)).map delta).sum =
      (rows.map delta).sum - ((rows.filter inside).map delta).sum := by
  induction rows with
  | nil => simp
  | cons r rows ih =>
    cases h : inside r <;> simp [h] <;> omega

-- Both means have positive denominators. A tie on either side is not
-- a reversal. The block must exceed the entire margin in its direction.
theorem omission_reversal (total block : Int) :
    ((total < 0 ∧ 0 < total - block) ∨ (0 < total ∧ total - block < 0)) ↔
    ((block < total ∧ total < 0) ∨ (0 < total ∧ total < block)) := by omega

-- Pruning history at the oldest admissible traffic reading (300 + 90
-- seconds ago) preserves every later candidate, including its order.
theorem lookback_pruning (times : List Int) (now next : Int) (advances : now ≤ next) :
    let eligible := fun t => decide (210 ≤ next - t ∧ next - t ≤ 390)
    ((times.filter (fun t => decide (now - 390 ≤ t))).filter eligible) =
      times.filter eligible := by
  dsimp
  rw [List.filter_filter]
  congr 1
  funext t
  by_cases h : now - 390 ≤ t
  · simp [h]
  · have old : ¬ (next - t ≤ 390) := by omega
    simp [old]

-- Late completions stay in these lists; dropped work contributes no row.
-- Carrying the learner across window boundaries, even through an empty
-- window, is equivalent to processing the completed rows uninterrupted.
theorem load_window_folding {Row State : Type} (step : State → Row → State)
    (init : State) (windows : List (List Row)) :
    windows.foldl (fun s rows => rows.foldl step s) init =
      windows.flatten.foldl step init := by
  induction windows generalizing init with
  | nil => simp
  | cons head tail ih => simp [ih]

-- Each row records durations from issuance to measurement and to receipt.
-- Requiring more warning can only remove rows. Treating the receipt as the
-- measurement can only inflate how many forecasts appear to qualify.
theorem warning_counts (rows : List (Nat × Nat)) (short long : Nat)
    (ordered : ∀ r ∈ rows, r.1 ≤ r.2) (h : short ≤ long) :
    (rows.filter (fun r => decide (long ≤ r.1))).length ≤
      (rows.filter (fun r => decide (short ≤ r.1))).length ∧
    (rows.filter (fun r => decide (short ≤ r.1))).length ≤
      (rows.filter (fun r => decide (short ≤ r.2))).length := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    simp only [List.forall_mem_cons] at ordered
    have rest := ih ordered.2
    simp only [List.filter_cons, decide_eq_true_eq]
    split <;> split <;> split <;> grind

-- An approximate center m leaves a residual sum that need not be zero.
private theorem residual_sums (xs : List Int) (m : Int) :
    (xs.map (fun x => x-m)).sum = xs.sum - xs.length*m ∧
    (xs.map (fun x => (x-m)*(x-m))).sum =
      (xs.map (fun x => x*x)).sum - 2*m*xs.sum + xs.length*m*m := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    grind

-- Subtracting (sum of residuals)^2 / n makes the scatter independent
-- of the chosen center. Multiply through by n to avoid division.
theorem corrected_scatter (xs : List Int) (m : Int) :
    let residuals := xs.map (fun x => x-m)
    (xs.length : Int)*(residuals.map (fun d => d*d)).sum - residuals.sum*residuals.sum =
      (xs.length : Int)*(xs.map (fun x => x*x)).sum - xs.sum*xs.sum := by
  obtain ⟨h₁, h₂⟩ := residual_sums xs m
  simp only [List.map_map, Function.comp_def, h₁, h₂]
  grind

-- A row-major reduction may assign columns to different workers, but
-- each column must visit the training rows in order. This applies to
-- both passes, even for a rounded update that is not associative.
theorem ordered_column_fold {α σ : Type} {width : Nat}
    (rows : List (Fin width → α)) (start : Fin width → σ)
    (step : Fin width → σ → α → σ) (j : Fin width) :
    (rows.foldl (fun acc row k => step k (acc k) (row k)) start) j =
      (rows.map (fun row => row j)).foldl (step j) (start j) := by
  induction rows generalizing start with
  | nil => rfl
  | cons row rows ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih (fun k => step k (start k) (row k))

-- Reuse an accumulator for a group of rows, then carry it into the
-- next group. The final group need not have the same length.
theorem ordered_row_groups {α σ : Type} (groups : List (List α))
    (start : σ) (step : σ → α → σ) :
    groups.foldl (fun s rows => rows.foldl step s) start =
      groups.flatten.foldl step start := by
  induction groups generalizing start with
  | nil => rfl
  | cons group groups ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.foldl_append]
    exact ih (group.foldl step start)

-- In an MLP epoch the parameters can change between batches. Each pair
-- contains the row losses at that step and its own regularization cost.
-- Use common exact units and clear the denominator of each batch mean.
theorem mlp_epoch_weighting (batches : List (List Int × Int))
    (mean : List Int × Int → Int)
    (measured : ∀ b ∈ batches, (b.1.length : Int) * mean b = b.1.sum + b.2) :
    (batches.map (fun b => (b.1.length : Int) * mean b)).sum =
      (batches.map Prod.fst).flatten.sum + (batches.map Prod.snd).sum := by
  induction batches with
  | nil => simp
  | cons b bs ih =>
    have first := measured b (by simp)
    have rest := ih (fun c hc => measured c (by simp [hc]))
    simp only [List.map_cons, List.sum_cons, List.flatten_cons, List.sum_append]
    grind

-- Start just after an improvement. The next k observations all equal
-- the best loss. At zero tolerance each tie resets the counter.
theorem mlp_plateau (best tol : Int) (k patience : Nat) :
    let observe := fun (stale : Nat) (loss : Int) =>
      if loss > best - tol then stale + 1 else 0
    patience < (List.replicate k best).foldl observe 0 ↔ 0 < tol ∧ patience < k := by
  dsimp
  by_cases h : 0 < tol
  · have stall : best - tol < best := by omega
    have count : ∀ start : Nat,
        (List.replicate k best).foldl
          (fun n loss => if best - tol < loss then n + 1 else 0) start = start + k := by
      induction k with
      | zero => simp
      | succ k ih =>
        intro start
        rw [List.replicate_succ, List.foldl_cons, ih, ite_eq_left stall]
        omega
    simp [h, count]
  · have reset : ¬best - tol < best := by omega
    simp [h]
    induction k with
    | zero => simp
    | succ k ih => simpa [List.replicate_succ, reset] using ih

-- Composing the shuffles preserves every row, including duplicates.
-- Resuming with the previous order gives the uninterrupted order.
theorem mlp_shuffle_resume {α : Type} (rows : List α)
    (before after : List (List α → List α))
    (valid : ∀ f ∈ before ++ after, ∀ xs, (f xs).Perm xs) :
    let apply := fun xs (f : List α → List α) => f xs
    after.foldl apply (before.foldl apply rows) = (before ++ after).foldl apply rows ∧
      ((before ++ after).foldl apply rows).Perm rows := by
  refine ⟨(List.foldl_append ..).symm, ?_⟩
  generalize before ++ after = steps at *
  induction steps generalizing rows with
  | nil => exact List.Perm.refl _
  | cons f fs ih =>
    have rest := ih (f rows) (fun g hg => valid g (by simp [hg]))
    exact rest.trans (valid f (by simp) rows)

-- Corrupting one visible bit changes each hidden logit by one scaled
-- column entry. All other visible terms and the hidden bias cancel.
theorem rbm_flip_logit (rest bias x w : Int) :
    rest + (1-x)*w + bias = (rest + x*w + bias) + (1-2*x)*w := by
  grind

-- With momentum a/b the extra displacement in a Nesterov step due
-- to retaining the previous velocity v is (a/b)^2 v. Multiply by b².
theorem mlp_nesterov_restart (a b v step : Int) :
    (a*(a*v-b*step)-b*b*step) - (a*(-b*step)-b*b*step) = a*a*v := by
  grind

-- A sorted class list has exactly one slot for the observed label.
-- Read its score directly and subtract one unit only at that slot.
-- Scores may be clipped log probabilities; the delta uses raw p.
theorem mlp_class_target (left right : List Nat) (label : Nat)
    (unique : label ∉ left ++ right) (score p : Nat → Int) (unit : Int) :
    let columns := left ++ label :: right
    (columns.map (fun j => if j = label then score j else 0)).sum = score label ∧
      columns.map (fun j => p j - if j = label then unit else 0) =
        left.map p ++ (p label - unit) :: right.map p := by
  have skip (xs : List Nat) (absent : label ∉ xs) :
      (xs.map (fun j => if j = label then score j else 0)).sum = 0 ∧
        xs.map (fun j => p j - if j = label then unit else 0) = xs.map p := by
    induction xs with
    | nil => simp
    | cons j js ih =>
      have different : j ≠ label := by grind
      obtain ⟨s, d⟩ := ih (by grind)
      simp [different, s, d]
  obtain ⟨sl, dl⟩ := skip left (by simp_all)
  obtain ⟨sr, dr⟩ := skip right (by simp_all)
  simp [List.sum_append, sl, dl, sr, dr]

-- CSR stores only xs. Each of z implicit zeros contributes -m to
-- the residual sum and m² to the sum of squares. Include them without
-- materializing the column. Multiplication by n clears the denominator.
theorem sparse_corrected_scatter (xs : List Int) (z : Nat) (m : Int) :
    let n := (xs.length : Int) + z
    let residual := (xs.map (fun x => x-m)).sum - z*m
    let squares := (xs.map (fun x => (x-m)*(x-m))).sum + z*m*m
    n*squares - residual*residual =
      n*(xs.map (fun x => x*x)).sum - xs.sum*xs.sum := by
  obtain ⟨h₁, h₂⟩ := residual_sums xs m
  dsimp
  rw [h₁, h₂]
  grind

-- Missing dense inputs are not the implicit zeros of a sparse column.
-- Accumulating zero for a missing summand and for its squared deviation
-- agrees with removing the missing observations, provided the divisor
-- counts only present values. The center m may already be rounded.
theorem observed_scatter (xs : List (Option Int)) (m : Int) :
    let seen := xs.filterMap id
    xs.countP Option.isSome = seen.length ∧
    (xs.map (fun x => x.getD 0)).sum = seen.sum ∧
    (xs.map (fun x => (x.getD m - m)*(x.getD m - m))).sum =
      (seen.map (fun x => (x-m)*(x-m))).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    cases x <;> simp at * <;> grind

-- One CSR column holds stored observations (including explicit zeros)
-- and stored missing readings. Only the second group is removed from
-- the population. The remaining rows are implicit, observed zeros.
theorem sparse_observation_count (stored : List (Option Int)) (rows : Nat)
    (valid : stored.length ≤ rows) :
    let missing := stored.countP Option.isNone
    let zeros := rows - stored.length
    let seen := (stored.filterMap id).length
    rows - missing = seen + zeros ∧
    (rows - missing = 0 ↔ stored.length = rows ∧ seen = 0) := by
  have parts : stored.length =
      stored.countP Option.isNone + (stored.filterMap id).length := by
    induction stored with
    | nil => simp
    | cons x xs ih =>
      cases x <;> simp at * <;> omega
  dsimp
  omega

-- At cutoff zero, the measured variance must be positive AND the
-- training column must contain distinct values. Even if the calculated
-- variance of a constant is positive, its observed range is zero.
theorem variance_zero_support (xs : List Int) (lo hi v : Int)
    (hlo : lo ∈ xs) (hhi : hi ∈ xs)
    (bounds : ∀ x ∈ xs, lo ≤ x ∧ x ≤ hi) :
    0 < min v (hi - lo) ↔ 0 < v ∧ ∃ a ∈ xs, ∃ b ∈ xs, a ≠ b := by
  constructor
  · intro h
    exact ⟨by omega, lo, hlo, hi, hhi, by omega⟩
  · rintro ⟨hv, a, ha, b, hb, different⟩
    have := bounds a ha
    have := bounds b hb
    omega

-- A prefix can certify that the cap will have no effect. The full
-- minimum can only fall, and the full maximum can only rise.
theorem variance_range_prefix (v a b lo hi : Int)
    (left : lo ≤ a) (right : b ≤ hi) (covered : v ≤ b-a) :
    min v (hi-lo) = v := by omega

-- A fitted mask is a list of training-column indices. Collecting disjoint
-- row blocks in order preserves row and column order, even for an empty
-- mask or repeated indices. Each row supplies a value at every valid index.
theorem projection_blocks {α : Type} {width : Nat}
    (blocks : List (List (Fin width → α))) (indices : List (Fin width)) :
    (blocks.map (fun rows => rows.map (fun row => indices.map row))).flatten =
      blocks.flatten.map (fun row => indices.map row) := by
  rw [List.map_flatten]

-- A selected column j is sent back to its original position by `source`.
-- For sparse rows, stored zeros remain present and discarded entries
-- vanish, even for empty rows. Order and multiplicity are unchanged.
theorem sparse_projection_inverse {α : Type} (row : List (Nat × α))
    (keep : Nat → Bool) (target source : Nat → Nat)
    (roundtrip : ∀ j, keep j → source (target j) = j) :
    let selected := (row.filter (fun e => keep e.1)).map (fun e => (target e.1, e.2))
    selected.map (fun e => (source e.1, e.2)) = row.filter (fun e => keep e.1) := by
  dsimp only
  rw [List.map_map]
  refine Eq.trans ?_ (List.map_id (row.filter (fun e => keep e.1)))
  apply List.map_congr_left
  intro e he
  exact Prod.ext (roundtrip e.1 (List.mem_filter.mp he).2) rfl

-- Benjamini–Hochberg: rank r passes if at least r p-values are at or
-- below its threshold. The count need not change by just one at a tie.
-- Use integer ranks of the values; cut may be any nondecreasing rule.
def fdrCount (p : List Nat) (cut : Nat → Nat) (r : Nat) :=
  p.countP (fun x => decide (x ≤ cut r))

-- Start with k = family size, including tests with undefined p-values,
-- and list only defined values in p. Each recount lowers the upper bound
-- or stops. No qualifying rank is lost, so a fixed point is the maximum.
theorem fdr_tighten (p : List Nat) (cut : Nat → Nat) (k : Nat)
    (grows : ∀ i j, i ≤ j → cut i ≤ cut j)
    (covers : ∀ r, r ≤ fdrCount p cut r → r ≤ k) :
    fdrCount p cut k ≤ k ∧
    (∀ r, r ≤ fdrCount p cut r → r ≤ fdrCount p cut k) := by
  have mono (i j : Nat) (le : i ≤ j) : fdrCount p cut i ≤ fdrCount p cut j := by
    apply List.countP_mono_left
    intro x _ hx
    exact decide_eq_true (Nat.le_trans (of_decide_eq_true hx) (grows i j le))
  constructor
  · by_cases h : k ≤ fdrCount p cut k
    · exact covers _ (mono _ _ h)
    · omega
  · intro r hr
    exact Nat.le_trans hr (mono _ _ (covers r hr))

-- In the discovery surface, replace each p-value by the right endpoint
-- of its bin. No cutoff lies between the value and that endpoint, so
-- every rank gets the same count. Use ordered integer keys as above.
theorem fdr_bin_counts (p : List Nat) (cut endpoint : Nat → Nat) (r : Nat)
    (up : ∀ x ∈ p, x ≤ endpoint x)
    (first : ∀ x ∈ p, x ≤ cut r → endpoint x ≤ cut r) :
    fdrCount (p.map endpoint) cut r = fdrCount p cut r := by
  unfold fdrCount
  rw [List.countP_map]
  apply List.countP_congr
  intro x hx
  simp only [Function.comp_apply, decide_eq_true_eq]
  exact ⟨Nat.le_trans (up x hx), first x hx⟩

-- Exact form of the near-constant test for epsilon = 1/D, after clearing
-- D². A change of measurement units multiplies the mean by k and the
-- variance by k²; it cannot change the decision in exact arithmetic.
def within_variance_bound (D n m v : Int) : Prop :=
  D*D*v ≤ n*D*v + (n*m)*(n*m)

theorem variance_bound_units (D n m v k : Int) (hk : k ≠ 0) :
    within_variance_bound D n (k*m) (k*k*v) ↔ within_variance_bound D n m v := by
  have pos : 0 < k*k := by
    have nn := square_nonneg k
    have nz := Int.mul_ne_zero hk hk
    omega
  unfold within_variance_bound
  rw [show D*D*(k*k*v) = k*k*(D*D*v) by grind,
      show n*D*(k*k*v) + n*(k*m)*(n*(k*m)) = k*k*(n*D*v + n*m*(n*m)) by grind]
  exact Int.mul_le_mul_left pos

-- Work in eighths. Initially m=10^15 and v=1/16 in the original units.
-- Four more rows, two at each of m ± 4, bring v to 257/32. Retaining the
-- first block's nonzero scatter matters even though its divisor was one.
theorem variance_bound_sensor :
    within_variance_bound (2^52) 4 8000000000000000 4 ∧
    ¬within_variance_bound (2^52) 4 0 4 ∧
    ¬within_variance_bound (2^52) 8 8000000000000000 514 := by
  unfold within_variance_bound
  decide

-- A score is the rational p/q. Decoding with a new snapshot (n,t)
-- rather than (m,s) introduces a shift and a scale-dependent error.
theorem scaler_snapshot_error (x y m n s t p q : Int)
    (encode : p*s = q*(x-m)) (decode : q*y = p*t + q*n) :
    q*(y-x) = q*(n-m) + p*(t-s) := by grind

-- With the same snapshot, every decoded score gives the original value.
-- This includes s = 1 for a numerically constant feature.
theorem scaler_round_trip (x y m s p q : Int) (denom : q ≠ 0)
    (encode : p*s = q*(x-m)) (decode : q*y = p*s + q*m) :
    y = x := by
  have h := scaler_snapshot_error x y m m s s p q encode decode
  by_cases eq : y = x
  · exact eq
  · have nz := Int.mul_ne_zero denom (show y - x ≠ 0 by omega)
    grind

-- Re-express a linear prediction after changing the scaler. Before:
-- w * (x-m)/s + b. After: v * (x-n)/t + c. Clear the denominators.
theorem rebase_coordinate (w v b c m n s t x : Int)
    (slope : s*v = t*w) (bias : s*(c-b) = w*(n-m)) :
    t*(w*(x-m)+s*b) = s*(v*(x-n)+t*c) := by
  have h := congrArg (fun k : Int => k*(x-n)) slope
  have g := congrArg (fun k : Int => t*k) bias
  grind

-- A truth and a prediction cannot both contribute to this label's
-- off-diagonal counts on the same mistake. Necessary for a checkpoint.
theorem one_label_errors (rows : List (Nat × Nat)) (label : Nat) :
    (rows.filter (fun r => r.1 == label && r.2 != label)).length +
    (rows.filter (fun r => r.2 == label && r.1 != label)).length ≤
    (rows.filter (fun r => r.1 != r.2)).length := by
  induction rows with
  | nil => simp
  | cons r rs ih =>
    simp only [List.filter_cons]
    split <;> split <;> split <;> grind

-- With k changes in n answers and a constant probability p/d, multiplying
-- the total Brier loss by n*d² isolates a squared distance from k/n.
theorem binary_brier (n k p d : Int) :
    n*(k*(d-p)*(d-p) + (n-k)*p*p) =
      k*(n-k)*d*d + (n*p-k*d)*(n*p-k*d) := by grind

-- Add one example of each outcome. The running fraction (k+1)/(n+2)
-- minimizes this augmented *past* loss, not the loss on future labels.
theorem smoothed_brier (n k p d : Int) :
    (k+1)*(n+1-k)*d*d ≤ (n+2)*((k+1)*(d-p)*(d-p) + (n+1-k)*p*p) := by
  have h := binary_brier (n+2) (k+1) p d
  have := square_nonneg ((n+2)*p-(k+1)*d)
  grind

-- Two forecasts can be in the same probability bin but have different
-- labels. Replacing them by their mean need not preserve the true loss.
-- Double the sum of (p - y)^2 to avoid division by two.
theorem brier_bin_pair (p q a b : Int) :
    2*((p-a)*(p-a) + (q-b)*(q-b)) =
    (p+q-a-b)*(p+q-a-b) + (p-q-a+b)*(p-q-a+b) := by grind

-- With a common answer y, the average of the two losses exceeds the
-- loss of the average by (p-q)²/4. Either input alone can still win.
theorem equal_blend (p q y : Int) :
    2*((p-y)*(p-y) + (q-y)*(q-y)) - (p+q-2*y)*(p+q-2*y) = (p-q)*(p-q) := by
  grind

-- Each row holds (recent, Gaussian, answer) with a common scale. Twice
-- the Ridge cross product is the advantage of recent in squared loss.
-- This gives a second way to reconstruct the numerator at a pause.
theorem blend_loss_gap (rows : List (Int × Int × Int)) :
    (rows.map fun (r,g,y) => (r-g)*(2*y-r-g)).sum =
    (rows.map fun (_,g,y) => (g-y)*(g-y)).sum -
      (rows.map fun (r,_,y) => (r-y)*(r-y)).sum := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    obtain ⟨r,g,y⟩ := row
    simp only [List.map_cons, List.sum_cons]
    grind

-- Adding a suffix to a saved pair of sums is enough to recover the fit.
-- Include the unit penalty once, not again at each process boundary.
theorem blend_resume (past future : List (Int × Int)) (penalty : Int) :
    let extend := fun (s : Int × Int) (rows : List (Int × Int)) =>
      (s.1 + (rows.map fun (d,z) => d*z).sum, s.2 + (rows.map fun (d,_) => d*d).sum)
    extend (extend (0, penalty) past) future = extend (0, penalty) (past ++ future) := by
  simp [List.sum_append, Int.add_assoc]

-- Shift the weight by 1/2. For each earlier answer, d is the difference
-- of the forecasts and z the answer minus their midpoint. With denominators
-- cleared, two sums determine the quadratic apart from a constant.
theorem blend_quadratic (rows : List (Int × Int)) (x penalty : Int) :
    penalty*x*x + (rows.map fun (d,z) => (d*x-z)*(d*x-z)).sum =
    (penalty + (rows.map fun (d,_) => d*d).sum)*x*x -
      2*(rows.map fun (d,z) => d*z).sum*x + (rows.map fun (_,z) => z*z).sum := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    obtain ⟨d,z⟩ := row
    simp only [List.map_cons, List.sum_cons]
    grind

-- A is the positive quadratic coefficient and B the cross-product sum.
-- Clipping B/A to [-u,u] minimizes the regularized loss on those rows.
-- The three cases specify the clipped point without integer division.
theorem blend_minimum (A B u best x : Int) (positive : 0 < A)
    (feasible : -u ≤ x ∧ x ≤ u)
    (clip : (best = -u ∧ B ≤ A*best) ∨ (A*best = B) ∨ (best = u ∧ A*best ≤ B)) :
    A*best*best - 2*B*best ≤ A*x*x - 2*B*x := by
  have slope : 0 ≤ (A*best-B)*(x-best) := by
    rcases clip with h | h | h
    · exact Int.mul_nonneg (by omega) (by omega)
    · rw [h]; simp
    · have h₁ : 0 ≤ -(A*best-B) := by omega
      have h₂ : 0 ≤ -(x-best) := by omega
      simpa only [Int.neg_mul_neg] using Int.mul_nonneg h₁ h₂
  have curve := Int.mul_nonneg (Int.le_of_lt positive) (square_nonneg (x-best))
  grind

-- Scale probabilities and outcomes by d. In a bin of n rows, k outcomes
-- equal d. Substituting the bin mean forecast m gives uncertainty around
-- the global fraction g, minus resolution, plus reliability. Sum over bins.
theorem brier_group (n k d m f g : Int) (frequency : n*f = k*d) :
    k*(d-m)*(d-m) + (n-k)*m*m =
    k*(d-g)*(d-g) + (n-k)*g*g - n*(f-g)*(f-g) + n*(m-f)*(m-f) := by
  grind

-- Keep p and y paired. The difference from the grouped score contains
-- the within-bin variance of p AND minus twice its covariance with y.
private theorem brier_shift (rows : List (Int × Int)) (m f : Int) :
    (rows.map fun (p,y) => (p-y)*(p-y)).sum -
      (rows.map fun (_,y) => (m-y)*(m-y)).sum =
    (rows.map fun (p,y) => (p-m)*(p-m) - 2*(p-m)*(y-f)).sum +
      2*(m-f)*(rows.map fun (p,_) => p-m).sum := by
  induction rows with
  | nil => simp
  | cons r rs ih =>
    obtain ⟨p, y⟩ := r
    simp only [List.map_cons, List.sum_cons]
    grind

theorem brier_within (rows : List (Int × Int)) (m f : Int)
    (centered : (rows.map fun (p,_) => p-m).sum = 0) :
    (rows.map fun (p,y) => (p-y)*(p-y)).sum -
      (rows.map fun (_,y) => (m-y)*(m-y)).sum =
    (rows.map fun (p,y) => (p-m)*(p-m) - 2*(p-m)*(y-f)).sum := by
  rw [brier_shift rows m f, centered, Int.mul_zero, Int.add_zero]

-- After n readings, exactly one question remains open. The earlier
-- resolved questions come first, even across a restart. Of the answers
-- after the cutoff, only those beyond the initial warm-up are scored.
theorem change_answer_partition (n before dropped earlyDrops warm : Nat)
    (pending : 1 ≤ n) (cut : before ≤ n-1)
    (early : earlyDrops ≤ before) (subset : earlyDrops ≤ dropped)
    (later : dropped-earlyDrops ≤ n-1-before) :
    let trained := n-1-dropped
    let prior := before-earlyDrops
    let scored := trained - max warm prior
    let warmAfter := min trained warm - min prior warm
    prior + warmAfter + scored = trained ∧
      before + (dropped-earlyDrops) + warmAfter + scored + 1 = n := by
  dsimp
  omega

-- Two methods score the same answers. The paired sum can be recovered
-- from the two totals: issue order matters for training, but the
-- accumulator need not store individual errors to compare the methods.
theorem paired_loss_totals (losses : List (Int × Int)) :
    (losses.map (fun r => r.1 - r.2)).sum =
      (losses.map Prod.fst).sum - (losses.map Prod.snd).sum := by
  induction losses with
  | nil => simp
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

-- After computing the individual losses, combine the sums and counts.
-- For shards of sizes m,n and sums s,t this is the difference between
-- the pooled mean and the mean of the means, scaled by 2*m*n*(m+n).
theorem shard_mean_gap (m n s t : Int) :
    2*m*n*(s+t) - (m+n)*(n*s+m*t) = (m-n)*(n*s-m*t) := by
  grind

-- Average precision with equal scores grouped together, in descending
-- score order. Each pair gives the numbers of positives and negatives in
-- a group. Add k * precision AFTER accepting the entire tied group.
-- Keep a numerator and denominator; divide once more by all positives.
def precisionMass (hits seen : Nat) : List (Nat × Nat) → Nat × Nat
  | [] => (0, 1)
  | (k, m) :: tail =>
    let n := seen + k + m
    let rest := precisionMass (hits+k) n tail
    (k * (hits+k) * rest.2 + rest.1 * n, n * rest.2)

-- Every positive receives at most one unit of credit. Nonempty groups
-- keep the denominator positive, even if the first group has no hits.
theorem precision_mass_bounds (groups : List (Nat × Nat)) (hits seen : Nat)
    (valid : hits ≤ seen) (nonempty : ∀ p ∈ groups, 0 < p.1 + p.2) :
    let q := precisionMass hits seen groups
    0 < q.2 ∧ q.1 ≤ (groups.map Prod.fst).sum * q.2 := by
  induction groups generalizing hits seen with
  | nil => simp [precisionMass]
  | cons p tail ih =>
    obtain ⟨k,m⟩ := p
    have h : 0 < k+m := nonempty (k,m) (by simp)
    have inside : hits+k ≤ seen+k+m := by omega
    obtain ⟨pos, bound⟩ := ih (hits+k) (seen+k+m) inside
      (fun g hg => nonempty g (List.mem_cons_of_mem _ hg))
    simp only [precisionMass, List.map_cons, List.sum_cons]
    refine ⟨Nat.mul_pos (by omega) pos, ?_⟩
    have credit := Nat.mul_le_mul_right (precisionMass (hits+k) (seen+k+m) tail).2
      (Nat.mul_le_mul_left k inside)
    have total := Nat.add_le_add credit (Nat.mul_le_mul_right (seen+k+m) bound)
    exact Nat.le_trans total (Nat.le_of_eq (by grind))

-- A constant score admits everyone at one threshold. The reported mass
-- divided by k is k/(k+m), the prevalence, for k > 0.
theorem constant_score_precision (k m : Nat) (positive : 0 < k) :
    let q := precisionMass 0 0 [(k, m)]
    0 < q.2*k ∧ q.1 * (k+m) = k * (q.2*k) := by
  simp only [precisionMass]
  exact ⟨Nat.mul_pos (by simp; omega) positive, by grind⟩

-- For an ordered discrete score one count per (level, label) suffices.
-- Combining shards retains the same counts even if a tie spans shards.
def levelCount (rows : List (Nat × Bool)) (level : Nat) (label : Bool) :=
  rows.countP (fun row => row.1 == level && row.2 == label)

theorem level_count_merge (xs ys : List (Nat × Bool)) (level : Nat) (label : Bool) :
    levelCount (xs ++ ys) level label =
      levelCount xs level label + levelCount ys level label := by
  simp [levelCount, List.countP_append]

-- Lowering the inclusive threshold by one admits exactly the tied block,
-- separately for true positives (label = true) and false positives.
def admitted (rows : List (Nat × Bool)) (cut : Nat) (label : Bool) :=
  rows.countP (fun row => decide (cut ≤ row.1) && row.2 == label)

theorem threshold_step (rows : List (Nat × Bool)) (cut : Nat) (label : Bool) :
    admitted rows cut label = admitted rows (cut+1) label + levelCount rows cut label := by
  unfold admitted levelCount
  induction rows with
  | nil => simp
  | cons row rows ih =>
    obtain ⟨score, y⟩ := row
    by_cases a : y = label
    · by_cases b : score = cut
      · simp [a, b] at * <;> omega
      · by_cases c : cut < score
        · simp [a, b, Nat.le_of_lt c, Nat.succ_le_of_lt c] <;> omega
        · have lt : score < cut := by omega
          simp [a, b, Nat.not_le_of_gt lt, Nat.not_le_of_gt (Nat.lt_succ_of_lt lt)] <;> omega
    · simp [a] <;> omega

-- A false alarm costs one, a missed change costs `price`. Compare expected
-- costs using the forecast n/d as the change probability. Ties keep silence.
theorem alert_cost (n d price : Nat) (valid : n ≤ d) :
    d - n < price * n ↔ d < (price + 1) * n := by
  rw [Nat.add_mul, Nat.one_mul]
  omega

theorem recent_alert_cuts (k : Nat) :
    (34 < 2 * (k+1) ↔ 17 ≤ k) ∧ (34 < 4 * (k+1) ↔ 8 ≤ k) ∧
    (34 = 2 * (k+1) ↔ k = 16) ∧ (34 ≠ 4 * (k+1)) := by omega

-- Scan levels from low to high. Each positive beats all negatives
-- already seen and gets half credit for each negative at its level.
-- Counts and credits here are exact; multiply by two to handle ties.
def levelWins (below : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (p,n) :: tail => p*(2*below+n) + levelWins (below+n) tail

def levelLosses : List (Nat × Nat) → Nat
  | [] => 0
  | (p,n) :: tail => p*(2*(tail.map Prod.snd).sum+n) + levelLosses tail

-- With below = 0 this exhausts every positive/negative pair exactly
-- once, including ties and empty levels. AUC is defined only when
-- both totals are positive.
theorem level_pair_partition (levels : List (Nat × Nat)) (below : Nat) :
    levelWins below levels + levelLosses levels =
      2 * (levels.map Prod.fst).sum * (below + (levels.map Prod.snd).sum) := by
  induction levels generalizing below with
  | nil => simp [levelWins, levelLosses]
  | cons row tail ih =>
    obtain ⟨p, n⟩ := row
    have rest := ih (below+n)
    simp only [levelWins, levelLosses, List.map_cons, List.sum_cons]
    grind

-- Full 32-answer windows give exactly 33 ordered probability levels:
-- the common denominator is 34 and the numerator is changes + 1.
theorem recent_level_order (a b : Nat) :
    (a+1)*34 < (b+1)*34 ↔ a < b := by omega

-- Boolean observations here are threshold decisions on *completed*
-- non-overlapping windows. Count from zero until the second high window.
def firstAlarm (previous : Bool) : List Bool → Option Nat
  | [] => none
  | high :: tail =>
      if previous && high then some 1
      else (firstAlarm high tail).map Nat.succ

-- Once the signal is visible, appending any future outcomes cannot
-- change either its existence or its time.
theorem alarm_prefix (past future : List Bool) (previous : Bool) (atWindow : Nat)
    (h : firstAlarm previous past = some atWindow) :
    firstAlarm previous (past ++ future) = some atWindow := by
  induction past generalizing previous atWindow with
  | nil => simp [firstAlarm] at h
  | cons high tail ih =>
    simp only [List.cons_append, firstAlarm] at h ⊢
    by_cases triggered : (previous && high) = true
    · simp only [ite_eq_left triggered] at h ⊢
      exact h
    · simp only [ite_eq_right triggered] at h ⊢
      cases found : firstAlarm high tail with
      | none => simp [found] at h
      | some pos =>
        rw [ih high pos found]
        rwa [found] at h

-- With 512 warm-up answers, window k (one-based) ends at row 512+16k.
-- A model discarded after the alarm cannot use either triggering
-- window to train its replacement. For the first subsequent prediction
-- there are no post-alarm labels at all.
theorem post_alarm_labels (k row : Nat) (later : 512 + 16*k < row) :
    let alarm := 512 + 16*k
    (List.range (row - 1) |>.drop alarm).length = row - 1 - alarm ∧
    (row - 1 - alarm = 0 ↔ row = alarm + 1) := by
  dsimp
  constructor
  · simp only [List.length_drop, List.length_range]
  · omega

-- Keep errors in order of receipt. No sorting or deduplication occurs in
-- the queue: even an error tied with the one being evicted is a new answer.
def recentErrors (window : Nat) (errors : List Int) :=
  errors.drop (errors.length - window)

-- Starting with just the retained queue and appending any new answers
-- gives precisely the suffix obtained from the full history.
theorem rolling_retention (window : Nat) (past more : List Int) :
    recentErrors window (recentErrors window past ++ more) =
      recentErrors window (past ++ more) := by
  have le : past.length - window ≤ past.length := by omega
  unfold recentErrors
  simp only [List.length_append, List.length_drop]
  rw [← List.drop_append_of_le_length le, List.drop_drop]
  congr 1
  omega

-- Even if we know the answers later, restricting a replay to what was
-- in hand at issue recovers the same ordered queue and hence the same rank.
theorem rolling_at_issue (window : Nat) (past future : List Int) (rank : List Int → Int) :
    rank (recentErrors window ((past ++ future).take past.length)) =
      rank (recentErrors window past) ∧
    (recentErrors window past).length = min window past.length := by
  constructor
  · rw [List.take_left]
  · simp only [recentErrors, List.length_drop]
    omega

-- Updating the sum of a full window of change indicators: only the
-- oldest answer leaves. Equal outgoing and incoming values still count.
theorem recent_change_update (outgoing incoming : Int) (middle : List Int)
    (full : middle.length = 31) :
    (recentErrors 32 ((outgoing :: middle) ++ [incoming])).sum =
       (outgoing :: middle).sum - outgoing + incoming := by
  simp [recentErrors, full]
  omega

-- With one question per row and a delay h, at most h-1 earlier answers
-- can still be outstanding when the k-th comparable question is asked.
-- This also bounds how many warm-up bands may be missing across a restart.
theorem band_history_bounds (k h available : Nat) (answered : available < k)
    (pending : k - 1 - available < h) :
    (k ≤ 19 → available < 19) ∧ (19 + h ≤ k → 19 ≤ available) := by
  omega

-- CSV scaling workload. Consecutive rows normally advance one tick.
-- Every 4096th step crosses a gap; a different step gives zero warning.
theorem csv_tick (i : Nat) :
    let measured := fun j : Nat => j + 3 * (j / 4096)
    let issued := measured i + if i % 4096 = 2047 then 1 else 0
    (measured i + 2 < measured (i+1) ↔ i % 4096 = 4095) ∧
    (measured (i+1) ≤ issued ↔ i % 4096 = 2047) := by
  dsimp
  split <;> omega

-- Of n complete periods, the last ends with a question still open.
-- Each period has one zero-lead question, but only n-1 cross a gap.
theorem csv_eligibility (n : Nat) (periods : 0 < n) :
    let updates := 4096*n - 1 - n - (n-1)
    let scored := updates - 32
    updates = 4094*n ∧
      scored + 12 + 20 + n + (n-1) + 1 = 4096*n := by
  dsimp
  omega

-- Symmetric 90% band: pay for width and for distance outside the band.
-- Use the same integer millionths as for the rounded absolute errors.
def bandScore (r : Int) (errors : List Int) :=
  (errors.map (fun e => 2*r + 20 * max 0 (e-r))).sum

-- The target is the signed residual y, in integer millionths. Predict
-- -r at the 5th percentile and r at the 95th. Multiply both pinball
-- losses by 20 to stay in exact units. This also covers y = ±r and r=0.
theorem band_endpoint_losses (y r : Int) (radius : 0 ≤ r) :
    (max 0 (y+r) + 19 * max 0 (-r-y)) +
      (19 * max 0 (y-r) + max 0 (r-y)) =
        2*r + 20 * max 0 (max y (-y) - r) := by
  omega

-- The penalty for a miss can fall by at most 20 times the increase in
-- radius. At a tie either slope gives a lower bound on the new score.
private theorem band_support (r s : Int) (errors : List Int) (miss : Int → Bool)
    (valid : ∀ e ∈ errors, (miss e = true → r ≤ e) ∧ (miss e = false → e ≤ r)) :
    bandScore r errors + 2 * (errors.length : Int) * (s-r) ≤
      bandScore s errors + 20 * ((errors.filter miss).length : Int) * (s-r) := by
  unfold bandScore
  induction errors with
  | nil => simp
  | cons e es ih =>
    simp only [List.forall_mem_cons] at valid
    have rest := ih valid.2
    simp only [List.map_cons, List.sum_cons, List.filter_cons, List.length_cons, Int.natCast_add,
      Int.natCast_one]
    split
    · simp only [List.length_cons, Int.natCast_add, Int.natCast_one]
      grind
    · grind

-- Rank 18 out of 19: at most one error strictly above r, at least two
-- at or above r. This minimizes *calibration* cost, not future cost.
theorem band_rank_optimal (r s : Int) (errors : List Int) (n : errors.length = 19)
    (above : (errors.filter (fun e => decide (r < e))).length ≤ 1)
    (atLeast : 2 ≤ (errors.filter (fun e => decide (r ≤ e))).length) :
    bandScore r errors ≤ bandScore s errors := by
  by_cases wider : r ≤ s
  · have bound := band_support r s errors (fun e => decide (r < e)) (by simp; omega)
    have k : ((errors.filter (fun e => decide (r < e))).length : Int) ≤ 1 := by omega
    have := Int.mul_le_mul_of_nonneg_right k (by omega : 0 ≤ s-r)
    rw [n] at bound
    grind
  · have bound := band_support r s errors (fun e => decide (r ≤ e)) (by simp; omega)
    have k : 2 ≤ ((errors.filter (fun e => decide (r ≤ e))).length : Int) := by omega
    have := Int.mul_le_mul_of_nonneg_right k (by omega : 0 ≤ r-s)
    rw [n] at bound
    grind

-- Apply a single unpenalized step to the stored coordinates of a row.
-- A coordinate absent from the row keeps its old value. This permits
-- committing a validated sparse step without copying the dense vector.
theorem sparse_untouched (row : List (Nat × Int)) (step : Int)
    (w : Nat → Int) (j : Nat) (absent : ∀ r ∈ row, r.1 ≠ j) :
    (row.foldl (fun weights r k =>
      if r.1 = k then weights k + step * r.2 else weights k) w) j = w j := by
  induction row generalizing w with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.forall_mem_cons] at absent
    rw [List.foldl_cons, ih _ absent.2]
    simp [absent.1]

-- If a row uses each column at most once and the gradient step is fixed
-- before writing, updating in place gives the same value as using the
-- original weights at every stored position. Applies to dense rows too.
theorem row_step_at (row : List (Nat × Int)) (step : Int)
    (w : Nat → Int) (j : Nat) (v : Int)
    (unique : (row.map Prod.fst).Nodup) (present : (j,v) ∈ row) :
    (row.foldl (fun weights r k =>
      if r.1 = k then weights k + step * r.2 else weights k) w) j = w j + step * v := by
  induction row generalizing w with
  | nil => simp at present
  | cons head tail ih =>
    simp only [List.map_cons, List.nodup_cons] at unique
    rw [List.foldl_cons]
    rcases List.mem_cons.mp present with here | later
    · subst head
      have absent : ∀ r ∈ tail, r.1 ≠ j := by
        intro r hr eq
        exact unique.1 (List.mem_map.mpr ⟨r, hr, eq⟩)
      rw [sparse_untouched tail step _ j absent]
      simp
    · have other : head.1 ≠ j := by
        intro eq
        exact unique.1 (List.mem_map.mpr ⟨(j,v), later, eq.symm⟩)
      rw [ih _ unique.2 later]
      simp [other]

-- For a flow measurement covering the previous 300 seconds, a target
-- measured 300–390 seconds after issuance has its whole measurement
-- interval at or after issue. Delay in publication cannot change this.
theorem future_flow_window (issued measured received : Int)
    (early : 300000 ≤ measured - issued)
    (late : measured - issued ≤ 390000)
    (arrival : measured ≤ received) :
    issued ≤ measured - 300000 ∧ measured - 300000 ≤ issued + 90000 ∧
    measured - issued ≤ received - issued := by
  omega

-- The queue is ordered by issue time, with ties allowed. If a measurement
-- is too early for its head, it is too early for every remaining issue.
-- Conversely, an expired head cannot become eligible as time advances.
theorem ordered_issue_queue (head measured low high : Int) (rest : List Int)
    (ordered : ∀ t ∈ rest, head ≤ t) :
    (measured - head < low → ∀ t ∈ head :: rest, measured - t < low) ∧
    (high < measured - head → ∀ next ≥ measured, high < next - head) := by
  constructor
  · intro early t ht
    rcases List.mem_cons.mp ht with rfl | later
    · exact early
    · have := ordered t later
      omega
  · intro expired next advances
    omega

-- With one iterate per observation and a one-based averaging threshold,
-- a saved count plus the eligible iterates in the next batch equals
-- the count for the uninterrupted stream. PA-I can skip zero-norm rows.
theorem averaging_clock (seen start n : Nat) (positive : 0 < start) :
    seen - (start - 1) +
      ((List.range n).filter (fun i => decide (start ≤ seen + i + 1))).length =
    seen + n - (start - 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    by_cases h : start ≤ seen + n + 1 <;> simp [h] <;> omega

-- Includes pending questions and scoring state, not just fitted weights.
-- A lossless checkpoint at any row boundary preserves the final state
-- under the same ordered updates. Rust tests check the serialization premise.
theorem forecast_restart {State Row Bytes : Type} (step : State → Row → State)
    (save : State → Bytes) (restore : Bytes → State) (initial : State)
    (rows : List Row) (k : Nat)
    (lossless : ∀ s, restore (save s) = s) :
    (rows.drop k).foldl step (restore (save ((rows.take k).foldl step initial))) =
      rows.foldl step initial := by
  rw [lossless, ← List.foldl_append, List.take_append_drop]

-- Subtract opposite bin endpoints. A smaller reported upper bound
-- alone does not certify a smaller measured duration.
theorem p99_difference (aLo a aHi bLo b bHi : Int)
    (ha : aLo ≤ a ∧ a ≤ aHi) (hb : bLo ≤ b ∧ b ≤ bHi) :
    bLo - aHi ≤ b - a ∧ b - a ≤ bHi - aLo ∧
    (bHi - aLo < 0 → b < a) ∧ (0 < bLo - aHi → a < b) := by
  omega

-- At rank k (one based), strictly fewer than k values are below x
-- and at least k are at or below it. This includes repeated values.
def atRank {Row : Type} (rows : List Row) (f : Row → Int) (k : Nat) (x : Int) : Prop :=
  (rows.filter (fun r => decide (f r < x))).length < k ∧
  k ≤ (rows.filter (fun r => decide (f r ≤ x))).length

-- The root of the lower heap belongs at rank k. The two heaps can
-- contain equal keys on either side and need not be internally sorted.
-- A permutation accounts for every live observation exactly once.
theorem partition_rank (rows lo hi : List Int) (x : Int) (k : Nat)
    (live : rows.Perm ((x :: lo) ++ hi)) (size : lo.length + 1 = k)
    (lower : ∀ a ∈ lo, a ≤ x) (upper : ∀ b ∈ hi, x ≤ b) :
    atRank rows id k x := by
  have left : lo.filter (fun a => decide (a ≤ x)) = lo :=
    List.filter_eq_self.mpr (by simpa using lower)
  have right : hi.filter (fun b => decide (b < x)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro b hb
    simpa using Int.not_lt.mpr (upper b hb)
  unfold atRank
  rw [(live.filter (fun a => decide (id a < x))).length_eq,
      (live.filter (fun a => decide (id a ≤ x))).length_eq]
  have bound := List.length_filter_le (fun a => decide (a < x)) lo
  simp [List.filter_append, left, right]
  omega

-- A top-k partition puts k-1 entries above the pivot side, but ties may
-- straddle both sides. Among all scores >= pivot, skipping as many tied
-- entries as the lower partition contains leaves exactly k selections.
theorem top_k_ties (rows lo hi : List Int) (pivot : Int) (k : Nat)
    (live : rows.Perm ((pivot :: lo) ++ hi)) (size : hi.length + 1 = k)
    (lower : ∀ x ∈ lo, x ≤ pivot) (upper : ∀ x ∈ hi, pivot ≤ x) :
    (rows.filter (fun x => decide (pivot ≤ x))).length =
      (lo.filter (fun x => decide (x = pivot))).length + k := by
  have low : lo.filter (fun x => decide (pivot ≤ x)) =
      lo.filter (fun x => decide (x = pivot)) := by
    apply List.filter_congr
    intro x hx
    have := lower x hx
    simp only [decide_eq_decide]
    omega
  have high : hi.filter (fun x => decide (pivot ≤ x)) = hi :=
    List.filter_eq_self.mpr (by simpa using upper)
  rw [(live.filter (fun x => decide (pivot ≤ x))).length_eq]
  simp [List.filter_append, low, high]
  omega

-- A right-to-left scan already holds k later features at least as
-- strong as the bound. All k outrank an earlier candidate at or below
-- that bound, including exact ties under the stable top-k rule.
theorem top_k_prune (later : List (Int × Nat)) (score bound : Int) (i k : Nat)
    (size : later.length = k) (weak : score ≤ bound)
    (known : ∀ r ∈ later, bound ≤ r.1 ∧ i < r.2) :
    (later.filter (fun r => decide (score < r.1 ∨ (score = r.1 ∧ i < r.2)))).length = k := by
  rw [← size]
  apply List.length_filter_eq_length_iff.mpr
  intro r hr
  have := known r hr
  apply decide_eq_true
  omega

-- The pairs need not have the same order after sorting on each endpoint.
theorem rank_mono {Row : Type} (rows : List Row) (f g : Row → Int) (k : Nat)
    (le : ∀ r ∈ rows, f r ≤ g r) (x y : Int)
    (hx : atRank rows f k x) (hy : atRank rows g k y) : x ≤ y := by
  by_cases h : x ≤ y
  · exact h
  have counts : (rows.filter (fun r => decide (g r ≤ y))).length ≤
      (rows.filter (fun r => decide (f r < x))).length := by
    clear hx hy
    induction rows with
    | nil => simp
    | cons row rows ih =>
      simp only [List.forall_mem_cons] at le
      have rest := ih le.2
      simp only [List.filter_cons, decide_eq_true_eq]
      split <;> split <;> grind
  exact False.elim (by have := hx.1; have := hy.2; omega)

-- Apply to (lower, actual) and (actual, upper) separately. The sum is
-- twice the median, preserving half-nanoseconds without division.
theorem paired_middle_bound {Row : Type} (rows : List Row) (f g : Row → Int) (k : Nat)
    (le : ∀ r ∈ rows, f r ≤ g r) (x x' y y' : Int)
    (hx : atRank rows f k x) (hx' : atRank rows f (k+1) x')
    (hy : atRank rows g k y) (hy' : atRank rows g (k+1) y') :
    x + x' ≤ y + y' := by
  have left := rank_mono rows f g k le x y hx hy
  have right := rank_mono rows f g (k+1) le x' y' hx' hy'
  omega

-- Two equal-length windows offset by at most half a window share at
-- least half their span. The same offset persists across all pairs.
theorem common_window_span (a b span : Int) (h : 2 * (a-b).natAbs ≤ span) :
    let shared := min (a+span) (b+span) - max a b
    shared + (a-b).natAbs = span ∧ span ≤ 2 * shared := by
  dsimp
  omega

-- Compare the same number of offers on both sides. A dropped row has
-- no measured latency, but costs exactly as much as a late completion
-- in the count of on-time results.
theorem paired_deadline_delta (doneA lateA droppedA doneB lateB droppedB : Int)
    (equal : doneA + droppedA = doneB + droppedB) :
    (lateB + droppedB) - (lateA + droppedA) =
      (doneA - lateA) - (doneB - lateB) := by
  omega

-- Three schedules of equal-length windows have a common intersection
-- whenever the latest start is less than one window after the earliest.
-- A shared offset (e.g. 22 windows later) leaves this duration unchanged.
theorem three_way_overlap (a b c span offset : Int)
    (skew : max a (max b c) - min a (min b c) < span) :
    let shared := min (a+offset+span) (min (b+offset+span) (c+offset+span)) -
      max (a+offset) (max (b+offset) (c+offset))
    0 < shared ∧ shared + (max a (max b c) - min a (min b c)) = span := by
  dsimp
  omega

-- The control shares B with the comparison. Adding their total changes
-- cancels B exactly; treating the two as independent would be misleading.
theorem shared_candidate_totals (xs : List (Int × Int × Int)) :
    (xs.map (fun x => x.2.2 - x.2.1)).sum + (xs.map (fun x => x.2.1 - x.1)).sum =
      (xs.map (fun x => x.2.2 - x.1)).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rcases x with ⟨a,b,c⟩
    simp only [List.map_cons, List.sum_cons]
    omega

-- Before a 32-answer history fills, the smoothed probabilities can
-- have different denominators. Even the closest distinct fractions
-- a/b and c/d differ by at least 1/(b*d). Thus the integer encoding
-- at scale 34*34 separates every such pair without rounding the loss.
theorem fraction_level_lt (a b c d scale : Nat) (hb : 0 < b) (hd : 0 < d)
    (room : b*d ≤ scale) (lt : a*d < c*b) :
    a*scale / b < c*scale / d := by
  apply (Nat.le_div_iff_mul_le hd).mpr
  apply Nat.le_of_mul_le_mul_right _ hb
  calc
    (a*scale / b + 1) * d * b = (a*scale / b * b + b) * d := by grind
    _ ≤ (a*scale + b) * d :=
      Nat.mul_le_mul_right d (Nat.add_le_add_right (Nat.div_mul_le_self _ _) b)
    _ = a*d*scale + b*d := by grind
    _ ≤ a*d*scale + scale := Nat.add_le_add_left room _
    _ = (a*d+1)*scale := by grind
    _ ≤ c*b*scale := Nat.mul_le_mul_right scale lt
    _ = c*scale*b := by grind

theorem fraction_level_tie (a b c d scale : Nat) (hb : 0 < b) (hd : 0 < d)
    (tie : a*d = c*b) : a*scale / b = c*scale / d := by
  have num : a*scale*d = c*scale*b := by grind
  rw [← Nat.mul_div_mul_right (a*scale) b hd, num, Nat.mul_comm b d,
      Nat.mul_div_mul_right _ _ hb]

-- One-based CSV rows, with no gaps. At issue i there have been i-h
-- updates. The snapshot must exist then; its eventual availability when
-- the label arrives is insufficient. The first scored answer is w+2h.
theorem horizon_warmup (n i h w : Nat) (delay : 0 < h) (warm : 0 < w) :
    (w ≤ i - h ∧ i + h ≤ n ↔ w + h ≤ i ∧ i ≤ n - h) ∧
    min n h + min (n - h) (w + h - 1) + (n + 1 - (w + 2*h)) = n := by
  omega

-- A group of n predictions is made before any of its labels arrive.
-- Zero, one, ..., n-1 previous answers are missing. Clearing the
-- denominator, twice the total plus n is exactly n², even for n = 0.
theorem batch_missing_labels (n : Nat) :
    2 * (List.range n).sum + n = n*n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.sum_append, List.sum_singleton]
    grind

-- Change units before a reduction. After clearing denominators,
-- absolute errors scale once, squared errors twice. Using nonnegative
-- magnitudes also covers residuals with opposite signs.
theorem error_units (magnitudes : List Nat) (scale : Nat) :
    (magnitudes.map (fun x => scale*x)).sum = scale*magnitudes.sum ∧
    (magnitudes.map (fun x => (scale*x)*(scale*x))).sum =
      scale*scale*(magnitudes.map (fun x => x*x)).sum := by
  induction magnitudes with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih.1, ih.2, Nat.mul_add]
    grind

-- A nonnegative root of a mean square in scaled units gives a root
-- in original units after multiplying once. No unscaled square root
-- or division is needed to state the identity.
theorem rms_units (n scale root squares : Nat)
    (measured : n * (root*root) = squares) :
    n * ((scale*root)*(scale*root)) = scale*scale*squares := by
  rw [← measured]
  grind

-- Equal and opposite offsets cancel in the mean residual. They do not
-- cancel in the mean square, even if both residuals round to the limit.
theorem rms_at_ceiling (limit d : Int) (positive : 0 < d) :
    (limit-d) + (limit+d) = 2*limit ∧
    2*limit*limit < (limit-d)*(limit-d) + (limit+d)*(limit+d) := by
  have : 0 < d*d := Int.mul_pos positive positive
  grind

-- A window contributes a lower bound on the number strictly below a
-- proposed pooled rank value and an upper bound on the number through it.
-- Add the counts, not percentiles. Windows may be empty or unequal.
theorem pooled_rank_bounds (windows : List (List Int)) (k : Nat) (x : Int)
    (lower upper : List Int → Nat) (at_k : atRank windows.flatten id k x)
    (bounds : ∀ w ∈ windows,
      lower w ≤ (w.filter (fun v => decide (v < x))).length ∧
      (w.filter (fun v => decide (v ≤ x))).length ≤ upper w) :
    (windows.map lower).sum < k ∧ k ≤ (windows.map upper).sum := by
  have counts :
      (windows.map lower).sum ≤
        (windows.flatten.filter (fun v => decide (v < x))).length ∧
      (windows.flatten.filter (fun v => decide (v ≤ x))).length ≤
        (windows.map upper).sum := by
    clear at_k
    induction windows with
    | nil => simp
    | cons w ws ih =>
      simp only [List.forall_mem_cons] at bounds
      have rest := ih bounds.2
      simp only [List.map_cons, List.sum_cons, List.flatten_cons,
        List.filter_append, List.length_append]
      exact ⟨Nat.add_le_add bounds.1.1 rest.1, Nat.add_le_add bounds.1.2 rest.2⟩
  exact ⟨Nat.lt_of_le_of_lt counts.1 at_k.1, Nat.le_trans at_k.2 counts.2⟩

end Streaming
