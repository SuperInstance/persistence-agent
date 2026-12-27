use persistence_agent::*;

fn cloud(seed: &mut u64, n: usize, dim: usize) -> Vec<ActionPoint> {
    (0..n)
        .map(|_| {
            let f = (0..dim)
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (*seed >> 40) as f64 / (1u64 << 24) as f64
                })
                .collect();
            ActionPoint::new("a", 0.0, f)
        })
        .collect()
}

/// Rank over Z2 of the boundary map from k-simplices, by plain elimination.
fn rank(points: &PointCloud, eps: f64, k: usize) -> usize {
    let n = points.points.len();
    if k == 0 {
        return 0;
    }
    let of = |size: usize| -> Vec<u32> {
        (1u32..1 << n)
            .filter(|m| m.count_ones() as usize == size)
            .filter(|m| {
                (0..n).all(|i| {
                    (i + 1..n)
                        .all(|j| m >> i & 1 == 0 || m >> j & 1 == 0 || points.distance(i, j) <= eps)
                })
            })
            .collect()
    };
    let faces = of(k);
    let mut basis: Vec<u128> = Vec::new();
    for s in of(k + 1) {
        let mut v = faces
            .iter()
            .enumerate()
            .filter(|(_, &f)| f & s == f)
            .fold(0u128, |v, (i, _)| v | 1 << i);
        for &b in &basis {
            v = v.min(v ^ b);
        }
        if v > 0 {
            basis.push(v);
        }
    }
    basis.len()
}

#[test]
fn betti_numbers_match_brute_force() {
    let mut seed = 5;
    for _ in 0..40 {
        let points = cloud(&mut seed, 8, 3);
        let c = PointCloud::new(points.clone(), Metric::Euclidean);
        let (barcodes, _) = analyze(points, Metric::Euclidean, 2).into_result();
        for eps in [0.2, 0.4, 0.6, 0.8, 1.1] {
            for k in 0..=2 {
                let simplices = VRComplex::build(&c, eps, k)
                    .into_built()
                    .simplices_of_dim(k)
                    .len();
                let want = simplices - rank(&c, eps, k) - rank(&c, eps, k + 1);
                let got = barcodes.dimension(k).map_or(0, |b| b.betti_at(eps));
                assert_eq!(got, want, "eps {eps} k {k}");
            }
        }
    }
}

#[test]
fn saved_barcodes_load_again() {
    let mut seed = 1;
    let (b, _) = analyze(cloud(&mut seed, 4, 2), Metric::Euclidean, 1).into_result();
    let text = serde_json::to_string(&b).unwrap();
    let again: Result<BarcodeCollection, _> = serde_json::from_str(&text);
    assert!(again.is_ok(), "{text}");
}

#[test]
fn many_points_are_an_error_not_a_hang() {
    let mut seed = 2;
    let points = cloud(&mut seed, 3000, 2);
    assert!(analyze(points, Metric::Euclidean, 1).is_err());
}

trait New {
    fn into_result(self) -> (BarcodeCollection, AgentFeatures);
    fn into_built(self) -> VRComplex;
}

impl New for Result<(BarcodeCollection, AgentFeatures), PersistenceError> {
    fn into_result(self) -> (BarcodeCollection, AgentFeatures) {
        self.unwrap()
    }
    fn into_built(self) -> VRComplex {
        unreachable!()
    }
}

impl New for Result<VRComplex, PersistenceError> {
    fn into_result(self) -> (BarcodeCollection, AgentFeatures) {
        unreachable!()
    }
    fn into_built(self) -> VRComplex {
        self.unwrap()
    }
}
