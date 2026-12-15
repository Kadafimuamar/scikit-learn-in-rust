import Std

namespace Kernels

-- For row i of (S K S + alpha I) z = S y, t is the dot product
-- K[i,:] (S z). The returned coefficient is s*z and weight is s².
-- No division by a weight is needed, even for an excluded observation.
theorem weighted_dual (s t alpha z y : Int)
    (solve : s*t + alpha*z = s*y) :
    alpha*(s*z) = s^2*(y-t) := by
  have := congrArg (fun v => s*v) solve
  grind

-- For nonnegative weights we can test the sum instead of scanning a
-- second time for a contributor. Signed neighborhood weights need not
-- satisfy the hypothesis. This statement uses exact integer arithmetic.
theorem zero_mass_iff (weights : List Int) (valid : ∀ w ∈ weights, 0 ≤ w) :
    weights.sum = 0 ↔ ∀ w ∈ weights, w = 0 := by
  suffices 0 ≤ weights.sum ∧ (weights.sum = 0 ↔ ∀ w ∈ weights, w = 0) from this.2
  induction weights with
  | nil => simp
  | cons w ws ih =>
    simp only [List.forall_mem_cons] at valid
    obtain ⟨hs, hz⟩ := ih valid.2
    simp only [List.sum_cons, List.forall_mem_cons, ← hz]
    omega

-- For positive unit changes a,b, lengths u,v become a*u,b*v.
-- Cross-multiplying the cosines eliminates the two denominators.
theorem cosine_scale (pairs : List (Int × Int)) (a b u v : Int) :
    (pairs.map (fun p => (a*p.1)*(b*p.2))).sum * (u*v) =
      (pairs.map (fun p => p.1*p.2)).sum * ((a*u)*(b*v)) := by
  induction pairs with
  | nil => simp
  | cons pair rest ih =>
    simp only [List.map_cons, List.sum_cons, Int.add_mul, ih]
    grind

-- Unlike squared distance, the dot product needs only the intersection
-- of the two supports, even if the sparse inputs store explicit zeros.
theorem dot_intersection (pairs : List (Int × Int)) :
    ((pairs.filter (fun p => p.1 != 0 && p.2 != 0)).map (fun p => p.1*p.2)).sum =
      (pairs.map (fun p => p.1*p.2)).sum := by
  induction pairs with
  | nil => rfl
  | cons pair rest ih =>
    by_cases hx : pair.1 = 0 <;> by_cases hy : pair.2 = 0 <;> simp [hx, hy, ih]

-- Centering a linear kernel equals taking an inner product after subtracting
-- the training mean, including for a test row x not used to fit that mean.
theorem centered_linear (coords : List (Int × Int × Int)) :
    (coords.map (fun (x,y,_) => x*y)).sum -
    (coords.map (fun (x,_,m) => x*m)).sum -
    (coords.map (fun (_,y,m) => m*y)).sum +
    (coords.map (fun (_,_,m) => m*m)).sum =
    (coords.map (fun (x,y,m) => (x-m)*(y-m))).sum := by
  induction coords with
  | nil => simp
  | cons p rest ih =>
    rcases p with ⟨x,y,m⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Move row centering through a projection: the centered dot product
-- can use a centered coefficient vector instead of a centered kernel row.
theorem centered_projection (pairs : List (Int × Int)) (a b : Int)
    (ha : (pairs.map Prod.fst).sum = pairs.length * a)
    (hb : (pairs.map Prod.snd).sum = pairs.length * b) :
    (pairs.map (fun (x,w) => (x-a)*w)).sum =
    (pairs.map (fun (x,w) => x*(w-b))).sum := by
  suffices (pairs.map (fun (x,w) => (x-a)*w)).sum + a*(pairs.map Prod.snd).sum =
      (pairs.map (fun (x,w) => x*(w-b))).sum + b*(pairs.map Prod.fst).sum by
    grind
  clear ha hb
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    rcases p with ⟨x,w⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Degree-two CSR polynomial expansion. The complement rank for (i,j)
-- equals the number of entries in the preceding rows of the upper
-- triangle plus the displacement j-i within row i. Clear a factor 2.
theorem quadratic_column_rank (p i j : Int) :
    p*(p+1) - 2 - (p-i)*(p-i-1) - 2*(p-1-j) =
    2*p*i - i*(i-1) + 2*(j-i) := by
  grind

-- A signed sparse projection adds +x or -x with equal probability when
-- the coordinate is kept. Out of 2*d equally likely choices, 2*k keep it.
-- The cross term with the accumulated projection cancels exactly.
theorem sparse_sign_energy (d k acc x : Int) :
    k*(acc+x)^2 + k*(acc-x)^2 + 2*(d-k)*acc^2 =
      2*d*acc^2 + 2*k*x^2 := by
  grind

-- After scaling by 1/sqrt(density * number of axes), the expected
-- squared norm equals the input norm. Clear the common denominators.
theorem projection_energy (axes d k input moment : Int)
    (per_axis : d*moment = k*input) :
    d*(axes*moment) = (axes*k)*input := by
  have := congrArg (fun v => axes*v) per_axis
  grind

-- Double-centering a squared Euclidean dissimilarity yields -2 times
-- the centered inner product. m and q are the first and second moments.
theorem classical_scaling (x y m q : Int) :
    (x-y)^2 - (x^2 - 2*x*m + q) - (y^2 - 2*y*m + q) + 2*(q-m^2) =
      -2*(x-m)*(y-m) := by
  grind

-- For one SMACOF edge, p is the separation projected on the previous
-- unit direction. It cannot exceed the new distance d. The quadratic
-- majorizer touches the stress at p = d and dominates it elsewhere.
theorem stress_bound (d p delta : Int) (hp : p ≤ d) (h : 0 ≤ delta) :
    (d-delta)^2 ≤ d^2 + delta^2 - 2*p*delta := by
  have := Int.mul_le_mul_of_nonneg_right hp h
  grind

-- Attaching a query through neighbor i cannot make a training distance
-- smaller when the query is that training row. The self route attains it.
theorem shortest_path_extension (direct to_i through_i : Int)
    (triangle : direct ≤ to_i + through_i) :
    min (0 + direct) (to_i + through_i) = direct := by
  omega

-- The affine reconstruction residual does not depend on the origin.
-- With cleared denominators the total weight is the common scale.
theorem local_translation (pairs : List (Int × Int)) (shift x : Int) :
    (pairs.map Prod.snd).sum * (x + shift) -
      (pairs.map (fun (y,w) => (y + shift)*w)).sum =
    (pairs.map Prod.snd).sum * x - (pairs.map (fun (y,w) => y*w)).sum := by
  induction pairs with
  | nil => simp
  | cons pair rest ih =>
    rcases pair with ⟨y,w⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Symmetrizing two directed affinities contributes equal and opposite
-- forces. Clear the common normalization by 2n and the Student denominator.
theorem tsne_pair_balance (p q w x y : Int) :
    (p+q)*w*(x-y) + (q+p)*w*(y-x) = 0 := by
  grind

-- At a common interaction strength, replacing a group of points by its
-- center of mass and count gives exactly the sum of their forces.
theorem barnes_hut_center (xs : List Int) (x center weight : Int)
    (h : xs.sum = xs.length * center) :
    (xs.map (fun y => weight * (x-y))).sum =
      xs.length * weight * (x-center) := by
  suffices (xs.map (fun y => weight * (x-y))).sum =
      weight * (xs.length*x - xs.sum) by grind
  clear h
  induction xs with
  | nil => simp
  | cons a xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one]
    grind

-- In a whitened plane, rotating the two sources and then applying the
-- transposed rotation recovers both coordinates. Use a common scale
-- for the sine and cosine, allowing exact rational rotations.
theorem ica_remix (a b d x y : Int) (orthogonal : a^2+b^2 = d^2) :
    (a*(a*x+b*y)-b*(-b*x+a*y), b*(a*x+b*y)+a*(-b*x+a*y)) =
    (d^2*x, d^2*y) := by
  have := congrArg (fun v => v*x) orthogonal
  have := congrArg (fun v => v*y) orthogonal
  grind

-- For a centered observation x, the posterior factor z satisfies
-- z = W Ψ⁻¹(x − Wᵀz). Write h = Wᵀz and clear the denominators in
-- the diagonal precisions d. The residual form avoids subtracting two
-- large nearly equal terms when evaluating the Gaussian quadratic.
theorem factor_energy (rows : List (Int × Int × Int)) (zSq : Int)
    (posterior : zSq = (rows.map (fun (x,h,d) => h*d*(x-h))).sum) :
    zSq + (rows.map (fun (x,h,d) => (x-h)^2*d)).sum =
    (rows.map (fun (x,h,d) => x*d*(x-h))).sum := by
  subst zSq
  induction rows with
  | nil => simp
  | cons head rest ih =>
    rcases head with ⟨x,h,d⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- A signed SMO step increases one coordinate and decreases the other.
-- The conserved sum enforces the equality for an unregularized bias.
theorem smo_feasible (a b loA hiA loB hiB t : Int)
    (ha : loA ≤ a) (hb : b ≤ hiB) (ht : 0 ≤ t)
    (room : t ≤ hiA-a) (available : t ≤ b-loB) :
    loA ≤ a+t ∧ a+t ≤ hiA ∧ loB ≤ b-t ∧ b-t ≤ hiB ∧
      (a+t)+(b-t) = a+b := by
  omega

-- Twice the change in the quadratic dual objective, holding other
-- coordinates fixed. The linear terms include the other rows' scores.
theorem smo_change (a b t kaa kab kbb p q : Int) :
    let f := fun x y => kaa*x^2 + 2*kab*x*y + kbb*y^2 - 2*(p*x + q*y)
    let gap := (p-kaa*a-kab*b) - (q-kab*a-kbb*b)
    f (a+t) (b-t) - f a b = (kaa+kbb-2*kab)*t^2 - 2*gap*t := by
  dsimp
  grind

-- On a flat or concave pair segment with a positive gap, every larger
-- feasible step gives a strictly smaller objective. The endpoint is best.
theorem smo_downhill_endpoint (curvature gap s t : Int)
    (flat : curvature ≤ 0) (descent : 0 < gap) (start : 0 ≤ s) (later : s < t) :
    curvature*t^2 - 2*gap*t < curvature*s^2 - 2*gap*s := by
  have squares := Int.mul_self_le_mul_self start (Int.le_of_lt later)
  have bend := Int.mul_le_mul_of_nonpos_left flat squares
  have slope := Int.mul_lt_mul_of_pos_left later descent
  grind

-- For a symmetric training kernel, earlier rows contribute to score i
-- before its diagonal. Finish with the suffix of row i instead of the
-- suffix of column i. No reassociation of additions is needed.
theorem smo_triangle_score {α : Type} [Add α] [Mul α]
    (k : Nat → Nat → α) (symmetric : ∀ i j, k i j = k j i)
    (weight : Nat → α) (i : Nat) (earlier later : List Nat) (init : α) :
    let partialScore := earlier.foldl (fun s j => s + weight j * k j i) init
    later.foldl (fun s j => s + weight j * k i j) (partialScore + weight i * k i i) =
      (earlier ++ i :: later).foldl (fun s j => s + weight j * k j i) init := by
  have same : (fun s j => s + weight j * k i j) = (fun s j => s + weight j * k j i) := by
    funext s j
    rw [symmetric i j]
  simp only [List.foldl_append, List.foldl_cons, same]

-- One coordinate of (I + S K S) z = S K b, S = sqrt(W) diagonal.
-- Here q = (K S z)ᵢ and t = (K b)ᵢ. Substituting a = b - S z
-- recovers the Newton equation (I + W K) a = b without inverting K.
theorem laplace_newton_row (b s z q t : Int) (solve : z + s*q = s*t) :
    (b - s*z) + s^2*(t-q) = b := by
  have := congrArg (fun v => s*v) solve
  grind

-- Each coefficient of L contributes once to aᵀ(Lv) and once to
-- (Lᵀa)ᵀv. Peel off one row at a time, keeping column sums in acc.
private theorem gp_adjoint (rows cols : List Nat) (L : Nat → Nat → Int)
    (a v acc : Nat → Int) :
    (rows.map (fun i => a i * (cols.map (fun j => L i j * v j)).sum)).sum +
      (cols.map (fun j => acc j * v j)).sum =
    (cols.map (fun j => (acc j + (rows.map (fun i => L i j * a i)).sum) * v j)).sum := by
  induction rows generalizing acc with
  | nil => simp
  | cons r rows ih =>
    have step : a r * (cols.map (fun j => L r j * v j)).sum +
        (cols.map (fun j => acc j * v j)).sum =
        (cols.map (fun j => (acc j + L r j * a r) * v j)).sum := by
      clear ih
      induction cols with
      | nil => simp
      | cons c cols h =>
        simp only [List.map_cons, List.sum_cons]
        grind
    specialize ih (fun j => acc j + L r j * a r)
    simp only [List.map_cons, List.sum_cons, ← Int.add_assoc]
    rw [Int.add_comm (a r * _), Int.add_assoc, step]
    exact ih

-- For a target y, solve L v = y and Lᵀ a = v. Its likelihood penalty
-- yᵀ a is the squared length of v, using the same solve as prediction.
theorem gp_factor_energy (idx : List Nat) (L : Nat → Nat → Int) (a v y : Nat → Int)
    (forward : ∀ i, y i = (idx.map (fun j => L i j * v j)).sum)
    (backward : ∀ j, (idx.map (fun i => L i j * a i)).sum = v j) :
    (idx.map (fun i => a i * y i)).sum = (idx.map (fun j => (v j)^2)).sum := by
  have h := gp_adjoint idx idx L a v (fun _ => 0)
  have zeros : (idx.map (fun _ => (0 : Int))).sum = 0 := by
    clear forward backward h
    induction idx with
    | nil => rfl
    | cons i idx ih => simp [ih]
  have square (x : Int) : x^2 = x*x := by grind
  simpa [forward, backward, zeros, square] using h

-- At one site J is all ones. Sum the rows of (d I + J) w = k 𝟙.
-- Integer inputs can represent a scaled right-hand side and solution.
private theorem gp_repeat_solve (ws : List Int) (d k : Int)
    (solve : ∀ w ∈ ws, d*w + ws.sum = k) :
    (ws.length + d : Int) * ws.sum = ws.length * k := by
  have sum (xs : List Int) (h : ∀ w ∈ xs, d*w + ws.sum = k) :
      d * xs.sum = xs.length * (k - ws.sum) := by
    induction xs with
    | nil => simp
    | cons w xs ih =>
      simp only [List.forall_mem_cons] at h
      simp only [List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one]
      have := ih h.2
      grind
  have := sum ws solve
  grind

-- Independent readings with unit noise give d = 1. Clear the
-- denominator in the posterior variance.
theorem gp_repeat_variance (ws : List Int) (prior k : Int)
    (solve : ∀ w ∈ ws, w + ws.sum = k) :
    (ws.length + 1 : Int) * (prior - k * ws.sum) =
      (ws.length + 1 : Int) * prior - ws.length * k^2 := by
  have sum := gp_repeat_solve ws 1 k (by simpa using solve)
  have := congrArg (fun a => k * a) sum
  grind

-- Equally many positive and negative labels at one site give mode zero,
-- so W = I/4. For a unit prior the Laplace variance is 4/(n+4).
-- Scale the solve and the variance by `scale` to avoid fractions.
theorem laplace_balanced_variance (ws : List Int) (scale : Int)
    (solve : ∀ w ∈ ws, 4*w + ws.sum = scale) :
    (ws.length + 4 : Int) * (scale - ws.sum) = 4 * scale := by
  have := gp_repeat_solve ws 4 scale solve
  grind

-- For training covariance L Lᵀ and cross covariance k, let v solve
-- L v = k and w = Lᵀ u. Completing the joint covariance's quadratic
-- form at (u,z) isolates the conditional variance prior - vᵀ v.
theorem gp_variance_square (wv : List (Int × Int)) (prior z : Int) :
    (wv.map (fun (w,v) => w^2 + 2*z*w*v)).sum + prior*z^2 =
    (wv.map (fun (w,v) => (w+z*v)^2)).sum +
      (prior - (wv.map (fun (_,v) => v^2)).sum)*z^2 := by
  induction wv with
  | nil => simp
  | cons p rest ih =>
    rcases p with ⟨w,v⟩
    simp only [List.map_cons, List.sum_cons]
    grind

end Kernels
