use crate::error::PersistenceError;
use crate::point_cloud::PointCloud;
use serde::{Deserialize, Serialize};

/// A Vietoris-Rips simplicial complex built from a point cloud.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VRComplex {
    /// Each simplex is a sorted list of vertex indices.
    pub simplices: Vec<Vec<usize>>,
    /// Filtration value at which each simplex first appears.
    pub filtration_values: Vec<f64>,
}

/// Most simplices a complex may hold.
pub const MAX_SIMPLICES: usize = 200_000;

impl VRComplex {
    /// Every simplex of dimension at most `max_dim` whose points are pairwise
    /// within `eps`, ordered by (value, dimension, vertices).
    pub fn build(cloud: &PointCloud, eps: f64, max_dim: usize) -> Result<Self, PersistenceError> {
        cloud.validate()?;
        if eps.is_nan() {
            return Err(PersistenceError::BadInput("eps is not a number"));
        }
        let n = cloud.points.len();
        if n > MAX_SIMPLICES {
            return Err(PersistenceError::TooLarge);
        }
        let mut all: Vec<(Vec<usize>, f64)> = (0..n).map(|i| (vec![i], 0.0)).collect();
        if max_dim > 0 {
            // Every pair becomes an edge in the full filtration.
            if eps == f64::INFINITY && n.saturating_mul(n.saturating_sub(1)) / 2 > MAX_SIMPLICES {
                return Err(PersistenceError::TooLarge);
            }
            let mut previous = all.clone();
            for _ in 1..=max_dim.min(n.saturating_sub(1)) {
                let mut next = Vec::new();
                for (simplex, value) in &previous {
                    let last = simplex[simplex.len() - 1];
                    for v in last + 1..n {
                        let longest = simplex
                            .iter()
                            .map(|&u| cloud.distance(u, v))
                            .fold(*value, f64::max);
                        if !longest.is_finite() {
                            return Err(PersistenceError::BadInput("distances overflow"));
                        }
                        if longest <= eps {
                            let mut grown = simplex.clone();
                            grown.push(v);
                            next.push((grown, longest));
                            if all.len() + next.len() > MAX_SIMPLICES {
                                return Err(PersistenceError::TooLarge);
                            }
                        }
                    }
                }
                all.extend(next.iter().cloned());
                previous = next;
            }
        }
        all.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| a.0.len().cmp(&b.0.len()))
                .then_with(|| a.0.cmp(&b.0))
        });
        let (simplices, filtration_values) = all.into_iter().unzip();
        Ok(Self {
            simplices,
            filtration_values,
        })
    }

    /// The complete filtration up to `max_dim`.
    pub fn build_filtration(cloud: &PointCloud, max_dim: usize) -> Result<Self, PersistenceError> {
        Self::build(cloud, f64::INFINITY, max_dim)
    }

    pub fn simplices_of_dim(&self, dim: usize) -> Vec<(Vec<usize>, f64)> {
        self.simplices
            .iter()
            .zip(self.filtration_values.iter())
            .filter(|(s, _)| s.len() == dim + 1)
            .map(|(s, f)| (s.clone(), *f))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point_cloud::{ActionPoint, Metric, PointCloud};

    #[test]
    fn test_vr_eps_zero_vertices_only() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
                ActionPoint::new("c", 2.0, vec![3.0]),
            ],
            Metric::Euclidean,
        );
        let vr = VRComplex::build(&pc, 0.0, 2).unwrap();
        assert_eq!(vr.simplices.len(), 3);
        assert!(vr.simplices.iter().all(|s| s.len() == 1));
    }

    #[test]
    fn test_vr_large_eps_fully_connected() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
                ActionPoint::new("c", 2.0, vec![2.0]),
            ],
            Metric::Euclidean,
        );
        let vr = VRComplex::build(&pc, 100.0, 2).unwrap();
        // 3 vertices + 3 edges + 1 triangle = 7
        assert_eq!(vr.simplices.len(), 7);
        assert!(vr.simplices.iter().any(|s| s.len() == 3));
    }

    #[test]
    fn test_vr_filtration_triangle() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
                ActionPoint::new("c", 2.0, vec![3.0]),
            ],
            Metric::Euclidean,
        );
        let vr = VRComplex::build_filtration(&pc, 2).unwrap();
        // Should have 3 vertices + 3 edges + 1 triangle = 7
        assert_eq!(vr.simplices.len(), 7);
        let triangle_fv = vr
            .simplices
            .iter()
            .zip(vr.filtration_values.iter())
            .find(|(s, _)| s.len() == 3)
            .map(|(_, f)| *f)
            .unwrap();
        // Max pairwise distance in triangle: d(0,2) = 3.0
        assert!((triangle_fv - 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_vr_partial_eps() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
                ActionPoint::new("c", 2.0, vec![10.0]),
            ],
            Metric::Euclidean,
        );
        // eps = 5: should connect a-b but not c
        let vr = VRComplex::build(&pc, 5.0, 2).unwrap();
        // 3 vertices + 1 edge = 4
        assert_eq!(vr.simplices.len(), 4);
        assert_eq!(vr.simplices.iter().filter(|s| s.len() == 2).count(), 1);
    }
}
