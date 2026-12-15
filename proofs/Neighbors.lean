import Std

/- A neighbor is a (distance, training row) pair. Only comparisons matter,
   so distances can be represented by their ranks, with ties assigned equal ranks. -/
namespace Neighbors

-- None is an implicit zero. Some 0 is an explicitly stored zero.
-- Removing only jointly absent columns preserves a left-to-right fold.
-- This argument applies to either accumulator (squares or hypot) and
-- needs no associativity, even if each update rounds.
theorem sparse_distance_fold {α β : Type} [Zero α]
    (pairs : List (Option α × Option α)) (step : β → α → α → β)
    (skip : ∀ s, step s 0 0 = s) (init : β) :
    let visit := fun s (p : Option α × Option α) => step s (p.1.getD 0) (p.2.getD 0)
    (pairs.filter (fun p => p.1.isSome || p.2.isSome)).foldl visit init =
      pairs.foldl visit init := by
  induction pairs generalizing init with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨a, b⟩
    cases a <;> cases b <;> simp [skip, ih]

-- The panel scan updates one accumulator for each query. Reading any lane
-- gives the same left fold as scanning that query alone. This does not use
-- associativity or rearrange additions, even for rounded arithmetic.
theorem panel_distance {n : Nat} {α : Type} [Add α] [Mul α]
    (deltas : List (Fin n → α)) (sums : Fin n → α) (lane : Fin n) :
    (deltas.foldl (fun acc d i => acc i + d i * d i) sums) lane =
      (deltas.map (fun d => d lane)).foldl (fun acc d => acc + d*d) (sums lane) := by
  induction deltas generalizing sums with
  | nil => rfl
  | cons d ds ih =>
    simp only [List.foldl_cons, List.map_cons]
    exact ih (fun i => sums i + d i * d i)

def before (query candidate : Nat × Nat) : Bool :=
  decide (candidate.1 < query.1 ∨
    (candidate.1 = query.1 ∧ candidate.2 < query.2))

-- After partitioning, k retained rows are at or below the cutoff.
-- A later row at the cutoff loses the tie, even if more rows arrive.
theorem cutoff_safe (kept rest : List (Nat × Nat)) (k cutoff d i : Nat)
    (size : kept.length = k)
    (kept_bound : ∀ p ∈ kept, p.1 ≤ cutoff ∧ p.2 < i)
    (skip : cutoff ≤ d) :
    k ≤ (kept ++ rest).countP (before (d, i)) := by
  have all : kept.countP (before (d, i)) = kept.length := by
    apply List.countP_eq_length.mpr
    intro p hp
    have h := kept_bound p hp
    simp only [before, decide_eq_true_eq]
    omega
  rw [List.countP_append, all, size]
  omega

-- Common-denominator integer weights encode exact rational votes. Multiplying
-- each by the same positive factor preserves both winners and ties.
theorem vote_order (a b scale : Nat) (positive : 0 < scale) :
    scale * a ≤ scale * b ↔ a ≤ b :=
  Nat.mul_le_mul_left_iff positive

-- Pixel differences are signed. Changing the common unit of every pixel
-- multiplies the squared distance by the square of that unit. In particular
-- scaling normalized pixels back by 255 preserves exact distance order.
theorem pixel_units (deltas : List Int) (unit : Int) :
    (deltas.map (fun d => (unit*d) * (unit*d))).sum =
      (unit*unit) * (deltas.map (fun d => d*d)).sum := by
  induction deltas with
  | nil => simp
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    grind

-- Factor out a common unit before taking powers. With nonnegative
-- magnitudes and integer p this identity is exact, including for p > 2.
-- It says nothing about how a floating-point root is rounded.
theorem minkowski_units (gaps : List Nat) (unit p : Nat) :
    (gaps.map (fun d => (unit * d) ^ p)).sum =
      unit ^ p * (gaps.map (fun d => d ^ p)).sum := by
  induction gaps with
  | nil => simp
  | cons d ds ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rw [Nat.mul_pow, Nat.mul_add]

-- Every nonzero-distance neighbor has zero influence when an exact match exists.
def exactVotes (pairs : List (Nat × Nat)) (label : Nat) : Nat :=
  pairs.countP (fun p => decide (p.1 = 0 ∧ p.2 = label))

theorem ignore_distant (near rest : List (Nat × Nat)) (label : Nat)
    (positive : ∀ p ∈ rest, 0 < p.1) :
    exactVotes (near ++ rest) label = exactVotes near label := by
  induction rest with
  | nil => simp
  | cons p ps ih =>
    have hp : p.1 ≠ 0 := Nat.ne_of_gt (positive p (by simp))
    have tail := ih (by
      intro q hq
      exact positive q (List.mem_cons_of_mem _ hq))
    simpa [exactVotes, List.countP_cons, hp] using tail

-- DBSCAN sorts rows by one coordinate. If a row is within the full radius,
-- its signed displacement d cannot fall outside the inclusive search window.
theorem radius_window (d radius rest : Int) (hr : 0 ≤ radius) (hs : 0 ≤ rest)
    (inside : d*d + rest ≤ radius*radius) :
    -radius ≤ d ∧ d ≤ radius := by
  constructor
  · by_cases h : -radius ≤ d
    · exact h
    have := Int.mul_pos (show 0 < -d-radius by omega) (show 0 < -d+radius by omega)
    grind
  · by_cases h : d ≤ radius
    · exact h
    have := Int.mul_pos (show 0 < d-radius by omega) (show 0 < d+radius by omega)
    grind

-- A KD-tree can prune the entire opposite branch only when the split
-- plane is strictly farther than the current radius. Equality can be a tie.
theorem prune_far_branch (query pivot point r rest : Int) (hr : 0 ≤ r) (hs : 0 ≤ rest)
    (far : (query + r < pivot ∧ pivot ≤ point) ∨ (pivot < query - r ∧ point ≤ pivot)) :
    r*r < (point-query)*(point-query) + rest := by
  by_cases inside : (point-query)*(point-query) + rest ≤ r*r
  · have := radius_window (point-query) r rest hr hs inside
    omega
  · omega

-- At total mass zero a DBSCAN neighborhood may still reach the core
-- threshold. Its complement then carries at least as much negative mass.
-- Each flag says whether the corresponding row is in the closed ball.
theorem neighborhood_balance (rows : List (Bool × Int)) (minimum : Int)
    (cancel : (rows.map Prod.snd).sum = 0) :
    minimum ≤ ((rows.filter Prod.fst).map Prod.snd).sum ↔
      ((rows.filter (fun p => !p.1)).map Prod.snd).sum ≤ -minimum := by
  have partition : ((rows.filter Prod.fst).map Prod.snd).sum +
      ((rows.filter (fun p => !p.1)).map Prod.snd).sum = (rows.map Prod.snd).sum := by
    clear cancel
    induction rows with
    | nil => simp
    | cons p rest ih =>
      rcases p with ⟨flag, w⟩
      cases flag <;> simp <;> omega
  omega

-- LOF compares the mean density of neighbors to the query's own density.
-- In common-denominator units this inequality says that when all neighbors
-- are at least as dense, the ratio is at least one (for positive denominator).
theorem density_ratio (neighbors : List Nat) (localDensity : Nat)
    (denser : ∀ d ∈ neighbors, localDensity ≤ d) :
    neighbors.length * localDensity ≤ neighbors.sum := by
  induction neighbors with
  | nil => simp
  | cons d ds ih =>
    have h := denser d (by simp)
    have tail := ih (fun v hv => denser v (List.mem_cons_of_mem _ hv))
    simp only [List.length_cons, List.sum_cons, Nat.add_mul, Nat.one_mul]
    omega

-- In label propagation, dividing all neighbor contributions by k
-- cancels when the class scores are normalized to a distribution.
theorem normalized_vote (votes total k : Nat) :
    (k * votes) * total = votes * (k * total) := by
  grind

-- One spreading step mixes a neighbor score with a fixed seed.
-- For two different starting states at the same node, only the
-- propagated part of their difference survives the update.
theorem soft_clamp_delta (left right seed a unit : Int) :
    (a*left + (unit-a)*seed) - (a*right + (unit-a)*seed) =
    a*(left-right) := by
  grind

-- In a missing-data distance, the total number of features p is common
-- to every donor. After clearing the positive overlap counts m and n,
-- only the observed sums of squares per shared coordinate decide order.
theorem shared_distance_order (a b m n p : Nat) (hp : 0 < p) :
    (p*a)*n ≤ (p*b)*m ↔ a*n ≤ b*m := by
  rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_le_mul_left_iff hp]

end Neighbors
