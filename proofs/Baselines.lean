import Std

namespace Baselines

-- The one-based nearest rank for a nonempty P95 sample covers at least
-- 19/20 of the data, and a rank one smaller would miss that threshold.
theorem p95_rank (n : Nat) (positive : n > 0) :
    19 * n ≤ 20 * (n - n / 20) ∧ 20 * (n - n / 20 - 1) < 19 * n := by
  omega

-- MovieLens: only the two bias columns are nonzero. Scoring a residual
-- target instead of restoring the global training mean gives the same
-- signed error, hence the same absolute and squared errors.
theorem rating_residual (stars mean user movie : Int) :
    (stars - mean) - (user + movie) = stars - (mean + user + movie) := by
  omega

-- Completing the square for a constant predictor: n times its squared error
-- exceeds the optimum by (n*c - total)^2. No division or integral mean needed.
theorem mean_excess (n total squares c : Int) :
    n * (squares - 2*c*total + n*c*c) - (n*squares - total*total) =
      (n*c-total)*(n*c-total) := by
  grind

-- A CART split with positive child masses a and b removes the same
-- nonnegative term from squared loss (l,r are target sums) and each
-- Gini contribution (l,r are class masses). Clear the factor a*b*(a+b).
def splitGain (a b l r : Int) : Int :=
  (a+b)*(b*l*l + a*r*r) - a*b*(l+r)*(l+r)

theorem split_gain_square (a b l r : Int) :
    splitGain a b l r = (b*l-a*r)*(b*l-a*r) := by
  unfold splitGain
  grind

private theorem square_nonneg (v : Int) : 0 ≤ v*v := by
  by_cases h : 0 ≤ v
  · exact Int.mul_nonneg h h
  · have neg : 0 ≤ -v := by omega
    have := Int.mul_nonneg neg neg
    grind

theorem split_gain_nonneg (a b l r : Int) : 0 ≤ splitGain a b l r := by
  rw [split_gain_square]
  exact square_nonneg _

theorem gini_gain_nonneg (a b : Int) (bins : List (Int × Int)) :
    0 ≤ (bins.map (fun p => splitGain a b p.1 p.2)).sum := by
  induction bins with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_nonneg (split_gain_nonneg _ _ _ _) ih

-- Adding a tree increases n·Σe² − (Σe)² by the sum of squared
-- differences between its error and those of the earlier trees.
private theorem disagreement (x : Int) (es : List Int) :
    0 ≤ (es.length : Int)*x*x - 2*x*es.sum + (es.map (fun e => e*e)).sum := by
  induction es with
  | nil => simp
  | cons y ys ih =>
    have := square_nonneg (x-y)
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, List.sum_cons, List.map_cons]
    grind

-- The forest's squared error is at most the mean of the individual
-- squared errors, pointwise. Multiply through by n² to avoid division.
theorem forest_mean_bound (errors : List Int) :
    errors.sum*errors.sum ≤ (errors.length : Int)*(errors.map (fun e => e*e)).sum := by
  induction errors with
  | nil => simp
  | cons x xs ih =>
    have := disagreement x xs
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, List.sum_cons, List.map_cons]
    grind

-- One least-squares boosting leaf. n is total weight, s and q are the
-- weighted sums of residuals and squared residuals. Subtracting p/d times
-- the leaf mean from each residual cannot increase training SSE for
-- 0 ≤ p/d ≤ 2. Multiply every residual by n*d to clear denominators.
def leafLoss (n s q scale shift : Int) :=
  scale*scale*q - 2*scale*shift*s + n*shift*shift

theorem residual_shrinkage (n s q p d : Int) (hn : 0 < n)
    (lo : 0 ≤ p) (hi : p ≤ 2*d) :
    leafLoss n s q (n*d) (p*s) ≤ leafLoss n s q (n*d) 0 := by
  have gain : leafLoss n s q (n*d) 0 - leafLoss n s q (n*d) (p*s) =
      n*(p*(2*d-p))*(s*s) := by
    unfold leafLoss
    grind
  have pos : 0 ≤ n*(p*(2*d-p))*(s*s) :=
    Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.mul_nonneg lo (by omega))) (square_nonneg s)
  omega

-- Histogram Newton leaf: G and H are gradient and Hessian sums, λ is
-- the L2 penalty. For D = H + λ > 0 the quadratic 2Gv + Dv² is minimized
-- by v = -G/D with value -G²/D (the negative split score). Clear D and
-- the squared denominator of any competing rational step p/q.
theorem histogram_newton_bound (g h penalty p q : Int) :
    -(g*g)*q*q ≤ (h+penalty)*(2*g*p*q + (h+penalty)*p*p) := by
  have := square_nonneg (g*q + (h+penalty)*p)
  grind

-- For positive regularized child Hessians a,b the parent denominator
-- is a+b-λ, not a+b. Clearing all three denominators in the split gain
-- exposes the penalty that can make a proposed split unprofitable.
theorem histogram_split_gain (a b l r penalty : Int) :
    (a+b-penalty)*(b*l*l + a*r*r) - a*b*(l+r)*(l+r) =
      (b*l-a*r)*(b*l-a*r) - penalty*(b*l*l + a*r*r) := by
  grind

-- A pair of rows has one active column per tree, in disjoint blocks.
-- Reading the second row at the first row's active indices counts
-- exactly the trees in which they share a leaf.
theorem shared_leaf_count (leaves : List (Nat × Nat)) :
    (leaves.map (fun p => if p.1 = p.2 then 1 else 0)).sum =
      leaves.countP (fun p => decide (p.1 = p.2)) := by
  induction leaves with
  | nil => simp
  | cons p ps ih =>
    by_cases h : p.1 = p.2 <;> simp [h, ih, Nat.add_comm]

-- Pair the smallest target with the largest, and so on. Any median m
-- lies in every resulting interval, including for an even number of rows.
def pairCost (p : Int × Int) (c : Int) : Nat :=
  (p.1 - c).natAbs + (p.2 - c).natAbs

theorem median_minimizes_pairs (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum := by
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    have bounds := straddle p (by simp)
    have head : pairCost p m ≤ pairCost p c := by
      unfold pairCost
      omega
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add head (ih (fun q h => straddle q (List.mem_cons_of_mem _ h)))

-- With odd sample count, the unpaired middle observation is the median.
theorem median_minimizes_odd (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum + (m-c).natAbs := by
  have := median_minimizes_pairs pairs m c straddle
  omega

-- ANOVA: each class contributes its within-class sum of squares plus
-- n times the squared distance between its mean and the global mean.
-- Variables can be scaled by a common denominator to represent rational means.
theorem anova_group (n total squares groupMean globalMean : Int)
    (center : total = n*groupMean) :
    leafLoss n total squares 1 globalMean =
    leafLoss n total squares 1 groupMean + n*(groupMean-globalMean)^2 := by
  unfold leafLoss
  grind

-- For a sparse feature, the cross moment about the full target mean
-- equals the stored-row cross moment plus a mean-shift correction.
theorem sparse_cross (xy xSum count localX localY fullY : Int)
    (mean : xSum = count*localX) :
    xy - xSum*fullY = xy - xSum*localY + count*localX*(localY-fullY) := by
  grind

-- PAVA replaces a downward step by the pooled value c. The residuals
-- balance at c: a*(l-c) = b*(c-r) = t. No feasible u ≤ v improves it.
theorem pool_violation (a b l r c t u v : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (ht : 0 ≤ t)
    (left : a*(l-c) = t) (right : b*(c-r) = t) (ordered : u ≤ v) :
    a*(l-c)^2 + b*(r-c)^2 ≤ a*(l-u)^2 + b*(r-v)^2 := by
  have identity : a*(l-u)^2 + b*(r-v)^2 - (a*(l-c)^2 + b*(r-c)^2) =
      a*((u-c)*(u-c)) + b*((v-c)*(v-c)) + 2*t*(v-u) := by
    have := congrArg (fun x => x*(u-c)) left
    have := congrArg (fun x => x*(v-c)) right
    grind
  have := Int.mul_nonneg ha (square_nonneg (u-c))
  have := Int.mul_nonneg hb (square_nonneg (v-c))
  have := Int.mul_nonneg (show 0 ≤ 2*t by omega) (show 0 ≤ v-u by omega)
  omega

-- With valid physical bounds, clipping a missing-value prediction cannot
-- increase squared error against any possible true value in the interval.
theorem imputation_bounds (lo hi y pred : Int) (hl : lo ≤ y) (hh : y ≤ hi) :
    (max lo (min hi pred) - y)^2 ≤ (pred - y)^2 := by
  by_cases below : pred < lo
  · rw [Int.min_eq_right (by omega : pred ≤ hi), Int.max_eq_left (by omega : pred ≤ lo)]
    have := Int.mul_nonneg (show 0 ≤ lo-pred by omega) (show 0 ≤ 2*y-lo-pred by omega)
    grind
  by_cases above : hi < pred
  · rw [Int.min_eq_left (by omega : hi ≤ pred), Int.max_eq_right (by omega : lo ≤ hi)]
    have := Int.mul_nonneg (show 0 ≤ pred-hi by omega) (show 0 ≤ pred+hi-2*y by omega)
    grind
  rw [Int.min_eq_right (by omega : pred ≤ hi), Int.max_eq_right (by omega : lo ≤ pred)]
  exact Int.le_refl _

-- Adjusted Rand index for two partitions on the same observations.
-- For each unordered pair, count whether it is grouped in both partitions
-- (joint), only the first (left), or only the second (right).
-- Multiply numerator and denominator by 2 * total to clear the expected
-- agreement and the mean. Their difference counts discordant pairs.
def randNumerator (total joint left right : Int) :=
  2 * (total*joint - (joint+left)*(joint+right))

def randDenominator (total joint left right : Int) :=
  total * ((joint+left) + (joint+right)) - 2*(joint+left)*(joint+right)

theorem rand_gap (total joint left right : Int) :
    randDenominator total joint left right - randNumerator total joint left right =
    total * (left+right) := by
  unfold randDenominator randNumerator
  grind

-- For a nonzero denominator, ARI = 1 exactly when the two partitions
-- agree on every pair, regardless of the names assigned to the clusters.
theorem rand_perfect (total joint left right : Int) (ht : 0 < total)
    (hl : 0 ≤ left) (hr : 0 ≤ right) :
    randDenominator total joint left right = randNumerator total joint left right ↔
    left = 0 ∧ right = 0 := by
  have gap := rand_gap total joint left right
  constructor
  · intro equal
    by_cases same : left + right = 0
    · omega
    have := Int.mul_pos ht (show 0 < left + right by omega)
    omega
  · rintro ⟨rfl, rfl⟩
    simp at gap
    omega

-- Given a training mode, no other constant label makes fewer *training*
-- mistakes. There is no assumption about which class dominates future rows.
theorem majority_errors (ys : List Nat) (mode other : Nat)
    (most : ∀ k, ys.count k ≤ ys.count mode) :
    ys.countP (fun y => decide (y ≠ mode)) ≤ ys.countP (fun y => decide (y ≠ other)) := by
  have complement (k : Nat) (rows : List Nat) :
      rows.countP (fun y => decide (y ≠ k)) + rows.count k = rows.length := by
    induction rows with
    | nil => simp
    | cons y rest ih =>
      by_cases same : y = k <;> simp [same] at ih ⊢ <;> omega
  have := most other
  have hm := complement mode ys
  have ho := complement other ys
  omega

-- For one class the denominator of F1 is actual + predicted. The three
-- sufficient counts (actual, predicted and correct) add across batches.
def classCounts (rows : List (Nat × Nat)) (k : Nat) : Nat × Nat × Nat :=
  (rows.countP (fun r => r.1 == k), rows.countP (fun r => r.2 == k),
    rows.countP (fun r => r.1 == k && r.2 == k))

theorem class_counts_merge (a b : List (Nat × Nat)) (k : Nat) :
    classCounts (a ++ b) k =
      ((classCounts a k).1 + (classCounts b k).1,
       (classCounts a k).2.1 + (classCounts b k).2.1,
       (classCounts a k).2.2 + (classCounts b k).2.2) := by
  simp [classCounts, List.countP_append]

-- ROC AUC counts one win per positive/negative pair, half for a tie.
-- With scores reversed, the pairs below and above swap; ties stay tied.
-- Clearing halves, the two contributions sum to twice the number of pairs.
theorem auc_reverse_block (positives below tied above : Nat) :
    positives * (2 * below + tied) + positives * (2 * above + tied) =
      2 * positives * (below + tied + above) := by
  grind

-- Stacking writes prediction i of fold f to row f + i*k.  The row is
-- excluded by that fit's training predicate `row % k != f`.  The inverse
-- works for a short last block as well: no divisibility assumption on n.
theorem stack_fold_index (k f i : Nat) (hf : f < k) :
    (f + i * k) % k = f ∧ (f + i * k) / k = i := by
  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hf,
      Nat.add_mul_div_right _ _ (show 0 < k by omega), Nat.div_eq_of_lt hf, Nat.zero_add]
  exact ⟨rfl, rfl⟩

theorem stack_fold_cover (k row : Nat) (hk : 0 < k) :
    row % k < k ∧ row % k + row / k * k = row ∧
    ∀ f i, f < k → f + i * k = row → f = row % k ∧ i = row / k := by
  refine ⟨Nat.mod_lt row hk, Nat.mod_add_div' row k, ?_⟩
  rintro f i hf rfl
  have inv := stack_fold_index k f i hf
  exact ⟨inv.1.symm, inv.2.symm⟩

-- With one omission per group, slot f of the compact training block used
-- to contain original row f+1. Advancing the omission puts row f there.
theorem stack_swap_slot (k f i : Nat) (hf : f + 1 < k) :
    f < k - 1 ∧
    f + i * (k - 1) + i = f + i * k ∧
    f + i * (k - 1) + (i + 1) = f + 1 + i * k := by
  have size : k = k - 1 + 1 := by omega
  have offset : i * k = i * (k - 1) + i := by
    calc
      i * k = i * (k - 1 + 1) := congrArg (i * ·) size
      _ = _ := Nat.mul_succ _ _
  omega

end Baselines
