#[derive(Clone)]
pub(crate) struct Patience {
    best: f64,
    stale: usize,
    tol: f64,
}

impl Patience {
    pub(crate) fn new(tol: f64) -> Self {
        Self {
            best: f64::INFINITY,
            stale: 0,
            tol,
        }
    }

    pub(crate) fn observe(&mut self, loss: f64) -> usize {
        self.stale = if loss > self.best - self.tol {
            self.stale + 1
        } else {
            0
        };
        self.best = self.best.min(loss);
        self.stale
    }

    pub(crate) fn reset(&mut self) {
        self.stale = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::Patience;

    #[test]
    fn improvement_of_exactly_tol_resets_the_count() {
        let mut p = Patience::new(0.);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(2.), 1);
        let mut p = Patience::new(0.5);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(0.75), 1);
        assert_eq!(p.observe(0.25), 0);
    }
}
