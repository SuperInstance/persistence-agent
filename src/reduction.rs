use crate::barcode::Barcode;
use crate::boundary::BoundaryMatrix;
use crate::vietoris_rips::VRComplex;

/// Result of the reduction algorithm: reduced matrix + birth-death pairs.
#[derive(Debug, Clone)]
pub struct ReductionResult {
    pub reduced: Vec<Vec<usize>>,
    /// (birth_simplex_idx, death_simplex_idx) pairs
    pub pairs: Vec<(usize, Option<usize>)>,
}

/// Perform standard column reduction on the boundary matrix over Z₂.
///
/// Returns birth-death pairs indexed by simplex position.
/// A pair `(birth, Some(death))` means a feature born at simplex `birth`
/// and died at simplex `death`. `(birth, None)` means the feature persists.
pub fn reduce(bm: &BoundaryMatrix) -> ReductionResult {
    let n = bm.size();
    let mut reduced = bm.columns.clone();
    let mut low_to_col: Vec<Option<usize>> = vec![None; n];

    for j in 0..n {
        let mut column = std::mem::take(&mut reduced[j]);
        while let Some(&low) = column.last() {
            let Some(k) = low_to_col[low] else {
                low_to_col[low] = Some(j);
                break;
            };
            column = add(&column, &reduced[k]);
        }
        reduced[j] = column;
    }

    let mut pairs = Vec::new();
    for (j, column) in reduced.iter().enumerate() {
        if let Some(&low) = column.last() {
            pairs.push((low, Some(j)));
        } else if low_to_col[j].is_none() {
            pairs.push((j, None));
        }
    }

    ReductionResult { reduced, pairs }
}

/// Sum over Z2 of two ascending index lists.
fn add(a: &[usize], b: &[usize]) -> Vec<usize> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Convert reduction result to barcodes using filtration values from the VR complex.
pub fn pairs_to_barcodes(
    result: &ReductionResult,
    complex: &VRComplex,
    max_dim: usize,
) -> Vec<Barcode> {
    let mut barcodes = Vec::new();

    for dim in 0..=max_dim {
        let mut bars = Vec::new();
        for &(birth_idx, death_idx) in &result.pairs {
            let birth_dim = match complex.simplices.get(birth_idx) {
                Some(s) => s.len().saturating_sub(1),
                None => continue,
            };
            if birth_dim != dim {
                continue;
            }
            let birth_val = complex.filtration_values[birth_idx];
            let death_val = death_idx.map(|d| complex.filtration_values[d]);
            match death_val {
                Some(dv) => {
                    if dv > birth_val {
                        bars.push((birth_val, dv));
                    }
                }
                None => {
                    bars.push((birth_val, f64::INFINITY));
                }
            }
        }
        bars.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        barcodes.push(Barcode {
            dimension: dim,
            bars,
        });
    }

    barcodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point_cloud::{ActionPoint, Metric, PointCloud};
    use crate::vietoris_rips::VRComplex;

    #[test]
    fn test_reduce_single_point() {
        let pc = PointCloud::new(
            vec![ActionPoint::new("a", 0.0, vec![0.0])],
            Metric::Euclidean,
        );
        let vr = VRComplex::build_filtration(&pc, 0).unwrap();
        let bm = BoundaryMatrix::from_vr_complex(&vr).unwrap();
        let result = reduce(&bm);
        let barcodes = pairs_to_barcodes(&result, &vr, 0);
        // Single point: H₀ has one bar [0, ∞)
        assert_eq!(barcodes.len(), 1);
        assert_eq!(barcodes[0].dimension, 0);
        assert_eq!(barcodes[0].bars.len(), 1);
        assert!((barcodes[0].bars[0].0 - 0.0).abs() < 1e-9);
        assert!(barcodes[0].bars[0].1.is_infinite());
    }

    #[test]
    fn test_reduce_two_points_merge() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
            ],
            Metric::Euclidean,
        );
        let vr = VRComplex::build_filtration(&pc, 1).unwrap();
        let bm = BoundaryMatrix::from_vr_complex(&vr).unwrap();
        let result = reduce(&bm);
        let barcodes = pairs_to_barcodes(&result, &vr, 1);
        // Two points: H₀ has one bar [0, ∞) and one bar [0, 1.0)
        let h0 = &barcodes[0];
        assert_eq!(h0.bars.len(), 2);
        let inf_bars: Vec<_> = h0.bars.iter().filter(|b| b.1.is_infinite()).collect();
        assert_eq!(inf_bars.len(), 1);
        let finite_bars: Vec<_> = h0.bars.iter().filter(|b| !b.1.is_infinite()).collect();
        assert_eq!(finite_bars.len(), 1);
        assert!((finite_bars[0].1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_reduce_three_points_triangle() {
        let pc = PointCloud::new(
            vec![
                ActionPoint::new("a", 0.0, vec![0.0]),
                ActionPoint::new("b", 1.0, vec![1.0]),
                ActionPoint::new("c", 2.0, vec![0.5]),
            ],
            Metric::Euclidean,
        );
        let vr = VRComplex::build_filtration(&pc, 2).unwrap();
        let bm = BoundaryMatrix::from_vr_complex(&vr).unwrap();
        let result = reduce(&bm);
        assert!(bm.verify_boundary_squared_zero());
        // Should have valid pairs
        assert!(!result.pairs.is_empty());
    }
}
