// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package stat

import (
	"math/rand"
	"testing"
)

func makeWeightedQuantileData(n int) (x, w []float64) {
	rng := rand.New(rand.NewSource(1))
	x = make([]float64, n)
	w = make([]float64, n)
	for i := range x {
		x[i] = float64(i)
		w[i] = rng.Float64()*100 + 1
	}
	return x, w
}

func BenchmarkQuantileEmpiricalWeighted(b *testing.B) {
	x, w := makeWeightedQuantileData(1e6)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Quantile(0.5, Empirical, x, w)
	}
}

func BenchmarkQuantileLinInterpWeighted(b *testing.B) {
	x, w := makeWeightedQuantileData(1e6)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Quantile(0.5, LinInterp, x, w)
	}
}

func BenchmarkQuantileEmpiricalWeightedP1(b *testing.B) {
	x, w := makeWeightedQuantileData(1e6)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Quantile(1, Empirical, x, w)
	}
}

func BenchmarkQuantileLinInterpWeightedP1(b *testing.B) {
	x, w := makeWeightedQuantileData(1e6)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Quantile(1, LinInterp, x, w)
	}
}

func BenchmarkCDFEmpiricalWeighted(b *testing.B) {
	x, w := makeWeightedQuantileData(1e6)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		CDF(5e5, Empirical, x, w)
	}
}
