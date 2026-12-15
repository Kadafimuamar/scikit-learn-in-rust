//! Leading eigenpairs of S = D^(-1/2) W D^(-1/2) are the lowest modes
//! of I-S. Ignore self-loops when computing both W and the degrees.
use crate::{Matrix, Result, Vector, covariance::symmetric_eigen, csr::Features, krylov};

pub(super) fn leading(
    graph: Features<'_>,
    scale: &Vector,
    k: usize,
    seed: u32,
) -> Result<(Vector, Matrix)> {
    let n = scale.len();
    if let Features::Sparse(a) = graph
        && n > 256
        && k < n / 4
    {
        return krylov::leading(n, k, seed, 1e-8, |x, mut out| {
            for (r, y) in out.iter_mut().enumerate() {
                *y = a
                    .row(r)
                    .filter(|&(c, _)| r != c)
                    .map(|(c, w)| w * scale[r] * scale[c] * x[c])
                    .sum();
            }
        });
    }
    let mut normalized = Matrix::zeros((n, n));
    for i in 0..n {
        graph.visit(i, |j, w| {
            if j != i {
                normalized[[i, j]] = w * scale[i] * scale[j]
            }
        });
    }
    symmetric_eigen(&normalized)
}
