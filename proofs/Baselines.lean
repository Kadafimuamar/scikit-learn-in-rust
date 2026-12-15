import Std

namespace Baselines

-- Encoding consults the training vocabulary, not the numeric value.
-- Looking up names again recovers precisely the known entries, including
-- an explicit zero (or any other value), in the original record order.
theorem dictionary_known_entries {Key Value : Type} (row : List (Key × Value))
    (index : Key → Option Nat) (name : Nat → Key)
    (trained : ∀ k j, index k = some j → name j = k) :
    let packed := row.filterMap (fun e => (index e.1).map (fun j => (j, e.2)))
    packed.map (fun e => (name e.1, e.2)) =
      row.filter (fun e => (index e.1).isSome) := by
  dsimp only
  induction row with
  | nil => rfl
  | cons e rest ih =>
    cases h : index e.1 with
    | none => simp [h, ih]
    | some j => simp [h, trained e.1 j h, ih]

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

-- One column of training pairs (x, z) in standardized target units.
-- The intercept has no penalty; set alpha to zero for ordinary least squares.
def lineCost (rows : List (Int × Int)) (w b alpha : Int) : Int :=
  (rows.map (fun r => (r.2 - (w*r.1 + b))^2)).sum + alpha*w^2

-- Restoring y = m + s*z changes the slope and intercept, but multiplies
-- every candidate's objective by the same s². A comparison of predictions
-- after decoding can therefore miss a mistake in the fitted target units.
theorem target_line_units (rows : List (Int × Int)) (m s w b alpha : Int) :
    lineCost (rows.map (fun r => (r.1, m + s*r.2))) (s*w) (m + s*b) alpha =
      s^2 * lineCost rows w b alpha := by
  induction rows with
  | nil => simp [lineCost]; grind
  | cons r rs ih =>
    simp only [lineCost, List.map_cons, List.sum_cons] at *
    grind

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

-- A row may count for leaf eligibility without changing any weighted
-- sum. Apply this equality separately to gradients and curvatures.
theorem histogram_masked_rows (rows : List (Int × Int)) :
    (rows.map (fun p => p.1 * p.2)).sum =
      ((rows.filter (fun p => p.1 != 0)).map (fun p => p.1 * p.2)).sum ∧
    rows.length = (rows.filter (fun p => p.1 != 0)).length +
      (rows.filter (fun p => p.1 == 0)).length := by
  induction rows with
  | nil => simp
  | cons p rows ih =>
    by_cases h : p.1 = 0 <;> simp [h, ih.1, ih.2] <;> omega

-- For a positive rank numerator r = n*j and b bins, the first
-- zero-based index whose cumulative count reaches r/b is (r-1)/b.
-- Equality on the right is the case that averages adjacent values.
theorem histogram_cut_rank (r b : Nat) (hr : 0 < r) (hb : 0 < b) :
    b * ((r-1) / b) < r ∧ r ≤ b * (((r-1) / b) + 1) := by
  have := Nat.mod_add_div (r-1) b
  have := Nat.mod_lt (r-1) hb
  rw [Nat.mul_add, Nat.mul_one]
  omega

-- A split mask records the outcome of the comparison for 64 queries,
-- including the learned direction for missing features. Compare following
-- one path with propagating all active rows down both branches.
inductive MaskTree where
  | leaf (id : Nat)
  | split (mask : BitVec 64) (left right : MaskTree)

def MaskTree.walk (row : Nat) : MaskTree → Nat
  | .leaf id => id
  | .split mask l r => if mask.getLsbD row then l.walk row else r.walk row

def MaskTree.visits (row : Nat) (active : BitVec 64) : MaskTree → List Nat
  | .leaf id => if active.getLsbD row then [id] else []
  | .split mask l r =>
      l.visits row (active &&& mask) ++ r.visits row (active &&& ~~~mask)

theorem histogram_mask_walk (t : MaskTree) (active : BitVec 64) (row : Nat) (h : row < 64) :
    t.visits row active = if active.getLsbD row then [t.walk row] else [] := by
  induction t generalizing active with
  | leaf => rfl
  | split mask l r hl hr =>
    simp only [MaskTree.visits, MaskTree.walk, hl, hr, BitVec.getLsbD_and, BitVec.getLsbD_not]
    cases active.getLsbD row <;> cases mask.getLsbD row <;> simp [h]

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

-- In a column with n ordinary levels and a learned NaN at index n,
-- restore the missing index before checking for an unknown. The input
-- uses none for the NaN token; the output uses none for an unknown.
def ordinalIndex (n : Nat) (missing unknown code : Option Int) : Option Int :=
  let idx := if code = missing then some (n : Int) else code
  if idx = unknown then none else idx

-- Reserving codes outside 0..n-1 protects every ordinary index. For the
-- two exceptional events to *both* round-trip, the unknown token must
-- also differ from the restored index n, not just from the missing code.
theorem ordinal_roundtrip (n : Nat) (missing unknown : Option Int)
    (reserved : ∀ k : Nat, k < n → some (k : Int) ≠ missing ∧ some (k : Int) ≠ unknown) :
    (∀ k : Nat, k < n → ordinalIndex n missing unknown (some k) = some k) ∧
    ((ordinalIndex n missing unknown missing = some n ∧
      ordinalIndex n missing unknown unknown = none) ↔
      unknown ≠ missing ∧ some (n : Int) ≠ unknown) := by
  constructor
  · intro k hk
    obtain ⟨hm, hu⟩ := reserved k hk
    simp [ordinalIndex, hm, hu]
  · by_cases clash : some (n : Int) = unknown
    · subst unknown
      simp [ordinalIndex]
    · by_cases shared : unknown = missing <;> simp [ordinalIndex, shared, clash] at *

-- A pairwise vote lead survives even the worst confidence corrections.
-- Clear denominators in b + y/(3*dy) < a + x/(3*dx). For margin x/u
-- with positive unit u, dx = |x| + u; likewise for y. The weaker inclusive
-- bounds also cover corrections that reach either endpoint.
theorem pairwise_vote_lead (a b x y dx dy : Int) (lead : b < a)
    (px : 0 < dx) (py : 0 < dy) (lo : -dx ≤ x) (hi : y ≤ dy) :
    (3*b*dy + y)*dx < (3*a*dx + x)*dy := by
  have := Int.mul_pos (show 0 < 3*(a-b)-2 by omega) (Int.mul_pos px py)
  have lower := Int.mul_nonneg (show 0 ≤ x+dx by omega) (Int.le_of_lt py)
  have upper := Int.mul_nonneg (show 0 ≤ dy-y by omega) (Int.le_of_lt px)
  grind

-- A signed hard vote is a class code and an integer number of weight units.
-- A code with no votes scores zero, including gaps between observed codes.
def voteScore (votes : List (Nat × Int)) (code : Nat) :=
  (votes.map (fun (k, w) => if k = code then w else 0)).sum

theorem unvoted_score (votes : List (Nat × Int)) (code : Nat)
    (missing : code ∉ votes.map Prod.fst) : voteScore votes code = 0 := by
  induction votes with
  | nil => simp [voteScore]
  | cons pair tail ih =>
    rcases pair with ⟨k,w⟩
    simp only [List.map_cons, List.mem_cons, not_or] at missing
    simpa [voteScore, Ne.symm missing.1] using ih missing.2

-- If the best visited bin is positive, checking the visited bins suffices.
-- Otherwise the first zero wins, if one exists within this row's range.
-- If every eligible bin was visited, there are no missing bins to check.
theorem signed_vote_winner (votes : List (Nat × Int)) (best last : Nat)
    (visited : ∀ k ∈ votes.map Prod.fst, voteScore votes k ≤ voteScore votes best ∧
      (voteScore votes k = voteScore votes best → best ≤ k))
    (choice : 0 < voteScore votes best ∨
      (voteScore votes best = 0 ∧ ∀ j < best, voteScore votes j ≠ 0) ∨
      (∀ j ≤ last, j ∈ votes.map Prod.fst)) :
    ∀ k ≤ last, voteScore votes k ≤ voteScore votes best ∧
      (voteScore votes k = voteScore votes best → best ≤ k) := by
  intro k hk
  by_cases seen : k ∈ votes.map Prod.fst
  · exact visited k seen
  have zero := unvoted_score votes k seen
  rcases choice with positive | ⟨wins, first⟩ | full
  · omega
  · by_cases earlier : k < best
    · exact False.elim (first k earlier zero)
    · omega
  · exact False.elim (seen (full k hk))

-- Clear the denominator of a weighted average. Shifting every member by
-- the same amount shifts the prediction by that amount for any nonzero
-- total, including when some members have negative weights.
theorem voting_shift (members : List (Int × Int)) (shift : Int) :
    (members.map (fun (w, y) => w * (y + shift))).sum =
      (members.map (fun (w, y) => w * y)).sum + (members.map Prod.fst).sum * shift := by
  induction members with
  | nil => simp
  | cons pair tail ih =>
    rcases pair with ⟨w, y⟩
    simp only [List.map_cons, List.sum_cons, ih]
    grind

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

-- Unshuffled KFold gives one extra row to each of the first n % k folds.
def foldStart (n k f : Nat) := f * (n / k) + min f (n % k)

theorem fold_boundaries (n k : Nat) (hk : 0 < k) :
    foldStart n k 0 = 0 ∧ foldStart n k k = n ∧
    ∀ f, foldStart n k (f + 1) =
      foldStart n k f + n / k + (if f < n % k then 1 else 0) := by
  refine ⟨by simp [foldStart], ?_, ?_⟩
  · unfold foldStart
    rw [Nat.min_eq_right (Nat.le_of_lt (Nat.mod_lt n hk)), Nat.add_comm]
    exact Nat.mod_add_div n k
  · intro f
    unfold foldStart
    rw [Nat.succ_mul]
    split <;> omega

-- Every row belongs to exactly one half-open validation interval.
theorem fold_block_cover (n k row : Nat) (hk : 0 < k) (hr : row < n) :
    ∃ f, f < k ∧ foldStart n k f ≤ row ∧ row < foldStart n k (f + 1) ∧
      ∀ g, foldStart n k g ≤ row → row < foldStart n k (g + 1) → g = f := by
  obtain ⟨first, last, _⟩ := fold_boundaries n k hk
  have mono : ∀ a b, a ≤ b → foldStart n k a ≤ foldStart n k b := by
    intro a b h
    exact Nat.add_le_add (Nat.mul_le_mul_right _ h) (by omega)
  have find (t : Nat) (h : row < foldStart n k t) :
      ∃ f, f < t ∧ foldStart n k f ≤ row ∧ row < foldStart n k (f + 1) := by
    induction t with
    | zero => omega
    | succ t ih =>
      by_cases before : row < foldStart n k t
      · obtain ⟨f, hf, lo, hi⟩ := ih before
        exact ⟨f, by omega, lo, hi⟩
      · exact ⟨t, by omega, by omega, h⟩
  obtain ⟨f, hf, lo, hi⟩ := find k (by omega)
  refine ⟨f, hf, lo, hi, ?_⟩
  intro g left right
  by_cases h : f < g
  · have := mono (f + 1) g h
    omega
  · by_cases h' : g < f
    · have := mono (g + 1) f h'
      omega
    · omega

-- The held-out row is absent from the two training slices. Indexing the
-- validation block at its local offset puts the prediction back at that row.
theorem fold_scatter (start stop n row : Nat)
    (lo : start ≤ row) (hi : row < stop) (bound : stop ≤ n) :
    let test := List.range' start (stop - start)
    let train := List.range start ++ List.range' stop (n - stop)
    row < n ∧ row ∉ train ∧ test[row - start]? = some row := by
  refine ⟨by omega, ?_, ?_⟩
  · simp [List.mem_range] <;> omega
  · rw [List.getElem?_range' (by omega)]
    simp [Nat.add_sub_of_le lo]

-- A fixed candidate sees just the two ordered lists. Changing a gap or
-- future row cannot change this fold's score. This says nothing about a
-- candidate grid derived from all observations, or the final full refit.
theorem fold_gap_invariance {α β γ : Type} (train test : List Nat)
    (before after : Nat → α) (fit : List α → β) (score : β → List α → γ)
    (same : ∀ i ∈ train ++ test, before i = after i) :
    score (fit (train.map before)) (test.map before) =
      score (fit (train.map after)) (test.map after) := by
  have tr : train.map before = train.map after := by
    apply List.map_congr_left
    exact fun i hi => same i (List.mem_append_left _ hi)
  have te : test.map before = test.map after := by
    apply List.map_congr_left
    exact fun i hi => same i (List.mem_append_right _ hi)
  rw [tr, te]

-- One pair of scores per fold, in exact common units. Both candidates
-- have the same denominator, so the sign of this margin decides the winner.
-- This is an arithmetic specification, not a statement about f64 rounding.
theorem fold_order_margin (before after : List (Int × Int)) (h : before.Perm after) :
    (before.map Prod.fst).sum - (before.map Prod.snd).sum =
    (after.map Prod.fst).sum - (after.map Prod.snd).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons, List.sum_cons]; omega
  | swap => simp only [List.map_cons, List.sum_cons]; omega
  | trans _ _ left right => exact left.trans right

-- The current training array is prefix ++ b ++ suffix, with a held out.
-- Swapping the equal-sized blocks restores a and holds out exactly b.
theorem fold_exchange {α : Type} (front a b back : List α)
    (same : a.length = b.length) :
    let train := front ++ (b ++ back)
    (train.take front.length ++ a ++ train.drop (front.length + a.length) =
      front ++ a ++ back) ∧
    (train.drop front.length).take a.length = b := by
  dsimp
  rw [same, ← List.drop_drop, List.take_left, List.drop_left,
      List.drop_left, List.take_left]
  exact ⟨rfl, rfl⟩

-- Stratified splits use one valid fold ID per row. Partitioning by that
-- ID puts a row in precisely one test set and all other training sets.
theorem fold_partition (n k row : Nat) (ids : Nat → Nat)
    (valid : ∀ i, i < n → ids i < k) (hr : row < n) :
    ids row < k ∧ ∀ f,
      let split := (List.range n).partition (fun i => ids i != f)
      (row ∈ split.1 ↔ ids row ≠ f) ∧ (row ∈ split.2 ↔ ids row = f) := by
  refine ⟨valid row hr, ?_⟩
  intro f
  simp [hr]

-- Capacity of fold f when n rows have been dealt round-robin from fold 0.
def foldQuota (n k f : Nat) := n / k + if f < n % k then 1 else 0

-- A class of size m starts where the previous n rows left off. Its first
-- m % k folds get an extra row, even if those folds wrap around zero.
-- The resulting total is exactly the ordinary KFold allocation.
theorem stratified_quota (n m k f : Nat) (hf : f < k) :
    foldQuota n k f + foldQuota m k ((f + k - n % k) % k) =
      foldQuota (n + m) k f := by
  have hk : 0 < k := by omega
  have hn := Nat.mod_lt n hk
  have hm := Nat.mod_lt m hk
  have wrap (x : Nat) (hx : x < k + k) :
      x % k = if x < k then x else x - k := by
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  unfold foldQuota
  rw [Nat.add_div hk, Nat.add_mod n m k,
      wrap (n % k + m % k) (by omega), wrap (f + k - n % k) (by omega)]
  grind

-- On the eight sign triples, opposite corners have the same squared
-- residual. Four representatives therefore suffice to compare models.
def cornerErrors (a b c : Int) :=
  (a+b+c)^2 + (a+b-c)^2 + (a-b+c)^2 + (a-b-c)^2

-- RFECV notebook, alpha = 1. Express the slopes in integer units and
-- multiply residuals by 25. Ridge shrinks A and B by 24/25; C's slope
-- on the training days has the opposite sign and a third of the size.
-- Relative to keeping A and B, skipping that width costs the smaller
-- of two penalties: dropping B or keeping the reversed C.
theorem rfecv_skipped_width (a b d : Int) :
    let one := cornerErrors a (25*b) (25*d)
    let two := cornerErrors a b (25*d)
    let three := cornerErrors a b (33*d)
    min one three - two = 4 * min (624 * b^2) (464 * d^2) := by
  dsimp [cornerErrors]
  have hb : cornerErrors a (25*b) (25*d) - cornerErrors a b (25*d) = 4 * (624 * b^2) := by
    unfold cornerErrors
    grind
  have hd : cornerErrors a b (33*d) - cornerErrors a b (25*d) = 4 * (464 * d^2) := by
    unfold cornerErrors
    grind
  unfold cornerErrors at hb hd
  omega

end Baselines
