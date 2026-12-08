// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package stat

import (
	"math"
	"math/rand"
	"sort"
	"testing"
)

// adversarialWeights constructs sorted data with positive weights whose
// magnitude spans many orders of magnitude. Different summation orders
// (in-order vs. the SIMD assembly order) round the total differently for
// these data, so they reproduce the p == 1 failure that occurred when the
// total weight rounded above the in-order cumulative sum.
func adversarialWeightedData(n int, rng *rand.Rand) (x, weights []float64) {
	x = make([]float64, n)
	weights = make([]float64, n)
	for i := range x {
		x[i] = float64(i)
		u := rng.Float64()
		switch {
		case u < 0.25:
			weights[i] = rng.Float64()*1e6 + 1e-3
		case u < 0.5:
			weights[i] = rng.Float64()*1e9 + 1
		case u < 0.75:
			weights[i] = rng.Float64()*10 + 1e-9
		default:
			if rng.Float64() < 0.01 {
				weights[i] = rng.Float64()*1e12 + 1
			} else {
				weights[i] = rng.Float64() + 1e-6
			}
		}
	}
	return x, weights
}

func TestQuantileWeightedEndpoints(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, n := range []int{1, 2, 7, 100, 1000, 1000000} {
		x, weights := adversarialWeightedData(n, rng)
		for _, kind := range []CumulantKind{Empirical, LinInterp} {
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Errorf("n=%d kind=%d panicked at endpoint: %v", n, kind, r)
					}
				}()
				lo := Quantile(0, kind, x, weights)
				hi := Quantile(1, kind, x, weights)
				if lo != x[0] {
					t.Errorf("n=%d kind=%d Quantile(0) = %v, want %v", n, kind, lo, x[0])
				}
				if hi != x[n-1] {
					t.Errorf("n=%d kind=%d Quantile(1) = %v, want %v", n, kind, hi, x[n-1])
				}
			}()
		}
	}
}

func TestQuantileWeightedMonotonic(t *testing.T) {
	const n = 200000
	rng := rand.New(rand.NewSource(11))
	x, weights := adversarialWeightedData(n, rng)

	// Dense, sorted grid of probabilities, concentrating points near 1 where
	// the cumulative sum rounding is tightest.
	var ps []float64
	for k := 0; k <= 500; k++ {
		ps = append(ps, float64(k)/500)
	}
	for k := 1; k <= 16; k++ {
		ps = append(ps, 1-math.Pow(10, -float64(k)))
	}
	ps = append(ps, 1)
	sort.Float64s(ps)

	for _, kind := range []CumulantKind{Empirical, LinInterp} {
		prev := math.Inf(-1)
		for _, p := range ps {
			q := Quantile(p, kind, x, weights)
			if q < prev {
				t.Fatalf("kind=%d non-monotonic at p=%.17g: previous %v > %v", kind, p, prev, q)
			}
			prev = q
		}
	}
}

func TestQuantileWeightedMonotonicRandomized(t *testing.T) {
	// Small samples with duplicate values and weights spanning many orders of
	// magnitude. This is the regime where bin-boundary rounding used to
	// produce sub-ULP decreases in the interpolated quantile.
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 200; trial++ {
		n := 1 + rng.Intn(500)
		x := make([]float64, n)
		weights := make([]float64, n)
		for i := range x {
			x[i] = float64(rng.Intn(n/2 + 1))
			switch rng.Intn(3) {
			case 0:
				weights[i] = rng.Float64() + 1e-300
			case 1:
				weights[i] = rng.Float64()*1e15 + 1e-10
			default:
				weights[i] = rng.Float64() * 10
			}
			if weights[i] <= 0 {
				weights[i] = math.SmallestNonzeroFloat64
			}
		}
		SortWeighted(x, weights)
		for _, kind := range []CumulantKind{Empirical, LinInterp} {
			prev := math.Inf(-1)
			for k := 0; k <= 250; k++ {
				p := float64(k) / 250
				q := Quantile(p, kind, x, weights)
				if math.IsNaN(q) || math.IsInf(q, 0) {
					t.Fatalf("trial=%d kind=%d p=%v non-finite %v", trial, kind, p, q)
				}
				if q < prev {
					t.Fatalf("trial=%d kind=%d non-monotonic at p=%.17g: %v > %v", trial, kind, p, prev, q)
				}
				prev = q
			}
		}
	}
}

func TestQuantileWeightedLinInterpInBins(t *testing.T) {
	// The interpolated quantile must always lie between the two bracketing
	// samples. Check a range of probabilities on modest-sized data where the
	// interpolated value can be validated directly against the bin definition.
	const n = 1000
	rng := rand.New(rand.NewSource(3))
	x, weights := adversarialWeightedData(n, rng)
	sumWeights := totalWeights(weights)

	for k := 1; k < 1000; k++ {
		p := float64(k) / 1000
		q := Quantile(p, LinInterp, x, weights)
		if q < x[0] || q > x[n-1] {
			t.Fatalf("p=%v quantile %v outside sample range [%v, %v]", p, q, x[0], x[n-1])
		}
		// Locate the bin containing the target weight and check the value
		// against an independently computed interpolation.
		fidx := p * sumWeights
		var cumsum float64
		for i := range x {
			cumsum += weights[i]
			if cumsum >= fidx {
				if i == 0 {
					if q != x[0] {
						t.Fatalf("p=%v got %v, want first sample %v", p, q, x[0])
					}
					break
				}
				tt := (cumsum - fidx) / weights[i]
				if tt < 0 {
					tt = 0
				} else if tt > 1 {
					tt = 1
				}
				want := tt*x[i-1] + (1-tt)*x[i]
				if q != want {
					t.Fatalf("p=%v got %v, want bin interpolation %v", p, q, want)
				}
				break
			}
		}
	}
}

func TestCDFWeightedRange(t *testing.T) {
	const n = 200000
	rng := rand.New(rand.NewSource(23))
	x, weights := adversarialWeightedData(n, rng)
	// Sample a subset of the data plus both outside-range regions; checking
	// every sample would be O(n^2) in CDF calls.
	probe := []float64{x[0] - 1, x[0], x[n/4], x[n/2], x[3*n/4], x[n-1], x[n-1] + 1}
	for _, q := range probe {
		c := CDF(q, Empirical, x, weights)
		if math.IsNaN(c) || c < 0 || c > 1 {
			t.Fatalf("CDF(%v) = %v not in [0, 1]", q, c)
		}
	}
	if c := CDF(x[n-1], Empirical, x, weights); c != 1 {
		t.Errorf("CDF at largest sample = %v, want 1", c)
	}
	if c := CDF(x[0]-1, Empirical, x, weights); c != 0 {
		t.Errorf("CDF below smallest sample = %v, want 0", c)
	}
}

// CDF and the empirical quantile are discrete step functions. The package
// documentation notes they need not be exact inverses at jump points, so this
// test asserts the invariants that always hold for the weighted empirical
// definitions:
//   - CDF is non-decreasing and bounded by [0, 1],
//   - Quantile is non-decreasing in p,
//   - CDF evaluated at Quantile(p) is at least p.
func TestCDFQuantileConsistency(t *testing.T) {
	const n = 5000
	rng := rand.New(rand.NewSource(5))
	x, weights := adversarialWeightedData(n, rng)

	var prevCDF float64
	for i, q := range x {
		c := CDF(q, Empirical, x, weights)
		if c < prevCDF {
			t.Fatalf("sample %d: CDF decreased from %v to %v", i, prevCDF, c)
		}
		prevCDF = c
	}

	prevQ := math.Inf(-1)
	for k := 1; k <= 100; k++ {
		p := float64(k) / 100
		q := Quantile(p, Empirical, x, weights)
		if q < prevQ {
			t.Fatalf("p=%v: quantile decreased from %v to %v", p, prevQ, q)
		}
		prevQ = q
		c := CDF(q, Empirical, x, weights)
		if c < p {
			t.Fatalf("p=%v: CDF(Quantile(p)) = %v < p", p, c)
		}
	}
}

func TestQuantileWeightedFinite(t *testing.T) {
	// Quantile must return a finite value for every probability in [0, 1].
	const n = 200000
	rng := rand.New(rand.NewSource(31))
	x, weights := adversarialWeightedData(n, rng)
	for _, kind := range []CumulantKind{Empirical, LinInterp} {
		for k := 0; k <= 100; k++ {
			p := float64(k) / 100
			if q := Quantile(p, kind, x, weights); math.IsNaN(q) || math.IsInf(q, 0) {
				t.Fatalf("kind=%d p=%v returned non-finite %v", kind, p, q)
			}
		}
	}
}

func TestQuantileWeightedUnweightedAgreement(t *testing.T) {
	// Explicit unit weights must give the same answers as the unweighted path.
	x := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	weights := []float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	ps := []float64{0, 0.05, 0.1, 0.15, 0.45, 0.5, 0.55, 0.85, 0.9, 0.95, 1}
	for _, kind := range []CumulantKind{Empirical, LinInterp} {
		for _, p := range ps {
			got := Quantile(p, kind, x, weights)
			want := Quantile(p, kind, x, nil)
			if got != want {
				t.Errorf("kind=%d p=%v weighted %v != unweighted %v", kind, p, got, want)
			}
		}
	}
}

func TestTotalWeights(t *testing.T) {
	for _, test := range []struct {
		weights []float64
		want    float64
	}{
		{nil, 0},
		{[]float64{}, 0},
		{[]float64{42}, 42},
		{[]float64{1, 2, 3, 4}, 10},
		{[]float64{1, 2, 3, 4, 5}, 15},
		{[]float64{1, 2, 3, 4, 5, 6, 7}, 28},
	} {
		if got := totalWeights(test.weights); got != test.want {
			t.Errorf("totalWeights(%v) = %v, want %v", test.weights, got, test.want)
		}
	}

	// totalWeights is pure Go with a fixed accumulation order, so its value
	// for a fixed slice is deterministic across builds (in particular under
	// the noasm tag), alignments, and tail offsets.
	rng := rand.New(rand.NewSource(99))
	w := make([]float64, 100003)
	for i := range w {
		w[i] = rng.Float64()*10 + 0.1
	}
	first := totalWeights(w)
	for k := 0; k < 5; k++ {
		if got := totalWeights(w); got != first {
			t.Fatalf("totalWeights not deterministic: %v vs %v", got, first)
		}
	}
	for n := 0; n <= 20; n++ {
		got := totalWeights(w[:n])
		var s0, s1, s2, s3, tail float64
		i := 0
		for ; i+4 <= n; i += 4 {
			s0 += w[i]
			s1 += w[i+1]
			s2 += w[i+2]
			s3 += w[i+3]
		}
		for ; i < n; i++ {
			tail += w[i]
		}
		want := (s0 + s1) + (s2 + s3) + tail
		if got != want {
			t.Fatalf("n=%d totalWeights = %v, want %v", n, got, want)
		}
	}
}
