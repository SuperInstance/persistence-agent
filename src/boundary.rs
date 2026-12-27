use std::collections::HashMap;

use crate::error::PersistenceError;
use crate::vietoris_rips::VRComplex;

/// The boundary operator over Z2, stored sparsely.
#[derive(Debug, Clone)]
pub struct BoundaryMatrix {
    /// `columns[j]` holds the indices of the faces of simplex `j`, ascending.
    pub(crate) columns: Vec<Vec<usize>>,
    /// Largest simplex dimension present.
    pub dim: usize,
}

impl BoundaryMatrix {
    /// An error if a face is missing or comes after its simplex.
    pub fn from_vr_complex(complex: &VRComplex) -> Result<Self, PersistenceError> {
        let index: HashMap<&[usize], usize> = complex
            .simplices
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_slice(), i))
            .collect();
        let mut columns = Vec::with_capacity(complex.simplices.len());
        for (j, sigma) in complex.simplices.iter().enumerate() {
            let mut column = Vec::new();
            if sigma.len() > 1 {
                for skip in 0..sigma.len() {
                    let mut face = sigma.clone();
                    face.remove(skip);
                    match index.get(face.as_slice()) {
                        Some(&i) if i < j => column.push(i),
                        _ => return Err(PersistenceError::BadInput("not a filtration")),
                    }
                }
                column.sort_unstable();
            }
            columns.push(column);
        }
        let dim = complex
            .simplices
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(1)
            .saturating_sub(1);
        Ok(BoundaryMatrix { columns, dim })
    }

    /// Number of simplices (rows and columns).
    pub fn size(&self) -> usize {
        self.columns.len()
    }

    /// The faces of simplex `j`, or `None` if there is no such simplex.
    pub fn column(&self, j: usize) -> Option<&[usize]> {
        self.columns.get(j).map(Vec::as_slice)
    }

    /// Whether every face of a face appears an even number of times.
    pub fn verify_boundary_squared_zero(&self) -> bool {
        self.columns.iter().all(|column| {
            let mut odd = std::collections::HashSet::new();
            for &face in column {
                for &below in &self.columns[face] {
                    if !odd.remove(&below) {
                        odd.insert(below);
                    }
                }
            }
            odd.is_empty()
        })
    }

    /// Largest face index of column `j`.
    pub fn low(&self, j: usize) -> Option<usize> {
        self.columns.get(j)?.last().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point_cloud::{ActionPoint, Metric, PointCloud};

    #[test]
    fn boundary_of_a_triangle_squares_to_zero() {
        let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .iter()
            .map(|p| ActionPoint::new("a", 0.0, p.to_vec()))
            .collect();
        let cloud = PointCloud::new(points, Metric::Euclidean);
        let complex = VRComplex::build_filtration(&cloud, 2).unwrap();
        let matrix = BoundaryMatrix::from_vr_complex(&complex).unwrap();
        assert_eq!(matrix.size(), 7);
        assert!(matrix.verify_boundary_squared_zero());
        assert_eq!(matrix.column(6).map(<[usize]>::len), Some(3));
    }
}
