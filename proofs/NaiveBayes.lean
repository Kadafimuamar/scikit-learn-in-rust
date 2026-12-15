import Std

namespace NaiveBayes

-- The two declarations may arrive in different orders. Given any sorted
-- permutations, adding a later batch in those slots gives the same counts
-- as training on the concatenated labels, even for initially absent classes.
theorem declared_class_counts (a b left right first later : List Nat)
    (same : a.Perm b) (l : left.Perm a) (r : right.Perm b)
    (ls : left.Pairwise (· ≤ ·)) (rs : right.Pairwise (· ≤ ·)) :
    left.map (fun k => first.count k + later.count k) =
      right.map (fun k => (first ++ later).count k) := by
  have order : left = right :=
    List.Perm.eq_of_pairwise (fun _ _ _ _ => Nat.le_antisymm) ls rs
      ((l.trans same).trans r.symm)
  simp [order, List.count_append]

-- Adding alpha to each count increases the multinomial denominator by
-- exactly alpha times the vocabulary size, including terms with count zero.
theorem smoothed_total (counts : List Nat) (alpha : Nat) :
    (counts.map (· + alpha)).sum = counts.sum + counts.length * alpha := by
  induction counts with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.add_mul, Nat.one_mul]
    omega

-- A changed cutoff applies only to the second batch. If the cutoff
-- increases, replaying both batches would lose exactly the old hits in
-- (low, high]. Smoothing adds a single pseudocount to either numerator.
theorem retained_hits (early later : List Nat) (low high alpha : Nat)
    (ordered : low ≤ high) :
    (early.filter (low < ·)).length + (later.filter (high < ·)).length + alpha =
    ((early ++ later).filter (high < ·)).length + alpha +
      (early.filter (fun x => decide (low < x ∧ x ≤ high))).length := by
  induction early with
  | nil => simp
  | cons x xs ih =>
    simp at ih
    by_cases a : low < x
    · by_cases b : high < x
      · simp [a, b, Nat.not_le.mpr b]
        omega
      · simp [a, b, Nat.le_of_not_lt b]
        omega
    · have b : ¬high < x := by omega
      simp [a, b, ih]

-- For one class, store the Bernoulli present/absent likelihood numerators.
-- The denominator is common to both outcomes of the same feature.
structure Term where
  seen : Bool
  yes : Nat
  no : Nat

def dense (t : Term) := if t.seen then t.yes else t.no
def numerator (t : Term) := if t.seen then t.yes else 1
def denominator (t : Term) := if t.seen then t.no else 1

-- Multiply the absent baseline by yes/no odds only for observed terms.
-- Clearing the denominators proves equality to visiting every feature.
theorem sparse_bernoulli (terms : List Term) :
    (terms.map dense).prod * (terms.map denominator).prod =
      (terms.map Term.no).prod * (terms.map numerator).prod := by
  induction terms with
  | nil => simp
  | cons t ts ih =>
    have term : dense t * denominator t = t.no * numerator t := by
      cases h : t.seen <;> simp [dense, denominator, numerator, h, Nat.mul_comm]
    simp only [List.map_cons, List.prod_cons]
    rw [Nat.mul_mul_mul_comm, term, ih]
    ac_rfl

end NaiveBayes

namespace TopicModels

-- A term occurring c times distributes that count over topics in
-- proportion to the products u*v of document and word expectations.
-- Clear their common normalizer. No rounding of token counts is needed.
theorem assignment_mass (products : List (Nat × Nat)) (c : Nat) :
    (products.map (fun (u,v) => c*u*v)).sum =
      c * (products.map (fun (u,v) => u*v)).sum := by
  induction products with
  | nil => simp
  | cons head tail ih =>
    rcases head with ⟨u,v⟩
    simp only [List.map_cons, List.sum_cons] at ih ⊢
    grind

-- Online learning at rate r/d retains a full copy of the symmetric
-- prior. Only the excess counts are discounted and rescaled.
theorem online_prior (d r old prior scale batch : Int) :
    (d-r)*(prior+old) + r*(prior+scale*batch) - d*prior =
      (d-r)*old + r*scale*batch := by
  grind

end TopicModels

namespace Discriminant

-- Each term is (observation, mean₀, mean₁) in whitened coordinates.
-- The common squared term cancels, so the difference of Gaussian
-- squared distances is affine when the classes share a covariance.
theorem shared_covariance (coordinates : List (Int × Int × Int)) :
    (coordinates.map (fun (x,a,_) => (x-a)^2)).sum -
      (coordinates.map (fun (x,_,b) => (x-b)^2)).sum =
    (coordinates.map (fun (x,a,b) => 2*x*(b-a) + a^2 - b^2)).sum := by
  induction coordinates with
  | nil => simp
  | cons p tail ih =>
    rcases p with ⟨x,a,b⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- The QDA lab uses covariances with opposite off-diagonals ±b.
-- After clearing the common determinant, the cross term alone survives.
def quadratic (a b c x z : Int) := c*x*x - 2*b*x*z + a*z*z

theorem opposite_slopes (a b c x z : Int) :
    quadratic a (-b) c x z - quadratic a b c x z = 4*b*x*z := by
  unfold quadratic
  grind

end Discriminant
