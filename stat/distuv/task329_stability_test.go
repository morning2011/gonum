// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package distuv

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/floats/scalar"
)

// TestTask329LogisticLocationScale checks that LogProb accounts for the
// location and scale parameters and stays consistent with Prob.
func TestTask329LogisticLocationScale(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		mu, s, want float64
	}{
		{0, 1, -math.Log(4)},
		{0, 3, -2.4849066497880004},   // -log(12)
		{2, 0.5, -0.6931471805599453}, // -log(2)
		{-5, 0.125, -math.Log(0.5)},   // -log(4*0.125)
	} {
		l := Logistic{Mu: tc.mu, S: tc.s}
		got := l.LogProb(l.Mu)
		if !scalar.EqualWithinAbsOrRel(got, tc.want, 1e-14, 1e-14) {
			t.Errorf("Logistic{%g,%g}.LogProb(mean) = %v, want %v", tc.mu, tc.s, got, tc.want)
		}
		if got := l.Prob(l.Mu); !scalar.EqualWithinRel(got, 1/(4*tc.s), 1e-12) {
			t.Errorf("Logistic{%g,%g}.Prob(mean) = %v, want %v", tc.mu, tc.s, got, 1/(4*tc.s))
		}
	}

	// LogProb must agree with the logarithm of Prob throughout the ordinary
	// range for non-standard location and scale.
	for _, l := range []Logistic{
		{Mu: 0, S: 1},
		{Mu: 2, S: 1},
		{Mu: 0, S: 3},
		{Mu: 3, S: 630},
		{Mu: -5, S: 0.125},
	} {
		for _, x := range []float64{-8, -1, 0, 0.5, 2, 10} {
			got := l.LogProb(x)
			want := math.Log(l.Prob(x))
			if !scalar.EqualWithinAbsOrRel(got, want, 1e-14, 1e-14) {
				t.Errorf("LogProb/Prob mismatch for Logistic{%g,%g} at %g: %v vs %v", l.Mu, l.S, x, got, want)
			}
		}
	}

	// At 1000 scale units the log density is -1000-log(S) to float64
	// precision, including through the underflow fallback.
	for _, l := range []Logistic{{Mu: 0, S: 1}, {Mu: 2, S: 3}, {Mu: -5, S: 0.125}} {
		for _, z := range []float64{-1000, 1000} {
			x := l.Mu + l.S*z
			want := -1000 - math.Log(l.S)
			if got := l.LogProb(x); !scalar.EqualWithinAbsOrRel(got, want, 1e-14, 1e-14) {
				t.Errorf("deep-tail LogProb for Logistic{%g,%g} z=%g: got %v want %v", l.Mu, l.S, z, got, want)
			}
		}
		for _, x := range []float64{math.Inf(-1), math.Inf(1)} {
			if got := l.LogProb(x); !math.IsInf(got, -1) {
				t.Errorf("LogProb(%v) = %v, want -Inf", x, got)
			}
		}
	}
}

// TestTask329LogisticTailCDF checks that CDF and Survival retain
// representable tail values instead of cancelling to zero.
func TestTask329LogisticTailCDF(t *testing.T) {
	t.Parallel()

	l := Logistic{Mu: 0, S: 1}
	if got, want := l.Survival(40), 4.248354255291589e-18; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("Survival(40) = %v, want %v", got, want)
	}
	if got, want := l.CDF(-40), 4.248354255291589e-18; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("CDF(-40) = %v, want %v", got, want)
	}
	if got := l.CDF(0); got != 0.5 {
		t.Errorf("CDF(0) = %v, want 0.5", got)
	}
	if got := l.Survival(0); got != 0.5 {
		t.Errorf("Survival(0) = %v, want 0.5", got)
	}
	// The tail at z=745 is at the subnormal floor but still representable.
	if got := l.CDF(-745); got == 0 || math.Float64bits(got) > math.Float64bits(math.SmallestNonzeroFloat64) {
		t.Errorf("CDF(-745) lost subnormal tail: %v", got)
	}
	if got := l.Survival(745); got == 0 || math.Float64bits(got) > math.Float64bits(math.SmallestNonzeroFloat64) {
		t.Errorf("Survival(745) lost subnormal tail: %v", got)
	}
}

// TestTask329FBoundaries checks support boundaries and extreme tails of the
// F distribution.
func TestTask329FBoundaries(t *testing.T) {
	t.Parallel()

	for _, f := range []F{{D1: 1, D2: 1}, {D1: 2, D2: 5}, {D1: 4, D2: 6}, {D1: 100, D2: 3}} {
		for _, x := range []float64{math.Inf(-1), -1, -math.SmallestNonzeroFloat64} {
			if got := f.CDF(x); got != 0 {
				t.Errorf("F{%g,%g}.CDF(%v) = %v, want 0", f.D1, f.D2, x, got)
			}
			if got := f.Survival(x); got != 1 {
				t.Errorf("F{%g,%g}.Survival(%v) = %v, want 1", f.D1, f.D2, x, got)
			}
			if got := f.LogProb(x); !math.IsInf(got, -1) {
				t.Errorf("F{%g,%g}.LogProb(%v) = %v, want -Inf", f.D1, f.D2, x, got)
			}
			if got := f.Prob(x); got != 0 {
				t.Errorf("F{%g,%g}.Prob(%v) = %v, want 0", f.D1, f.D2, x, got)
			}
		}
	}

	// Density at the origin has the mathematically correct boundary limit.
	if got := (F{D1: 1, D2: 5}).Prob(0); !math.IsInf(got, 1) {
		t.Errorf("F{1,5}.Prob(0) = %v, want +Inf", got)
	}
	if got := (F{D1: 2, D2: 5}).Prob(0); got != 1 {
		t.Errorf("F{2,5}.Prob(0) = %v, want 1", got)
	}
	if got := (F{D1: 4, D2: 6}).Prob(0); got != 0 {
		t.Errorf("F{4,6}.Prob(0) = %v, want 0", got)
	}
	if got := (F{D1: 2, D2: 5}).CDF(0); got != 0 {
		t.Errorf("F.CDF(0) = %v, want 0", got)
	}
	if got := (F{D1: 2, D2: 5}).Survival(0); got != 1 {
		t.Errorf("F.Survival(0) = %v, want 1", got)
	}

	// Extreme tails that the naive 1-CDF / rounded-beta path loses.
	f11 := F{D1: 1, D2: 1}
	if got, want := f11.Survival(1e20), 6.366197723675813e-11; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("F(1,1).Survival(1e20) = %v, want %v", got, want)
	}
	if got, want := f11.CDF(1e20), 0.999999999936338; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("F(1,1).CDF(1e20) = %v, want %v", got, want)
	}
	f205 := F{D1: 2, D2: 0.5}
	if got, want := f205.CDF(1e20), 0.9999929289321882; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("F(2,0.5).CDF(1e20) = %v, want %v", got, want)
	}
	if got, want := f205.Survival(1e20), 7.0710678118654756e-6; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("F(2,0.5).Survival(1e20) = %v, want %v", got, want)
	}

	// Prob and LogProb stay consistent on a regular grid.
	for _, f := range []F{{D1: 4, D2: 6}, {D1: 11, D2: 7}, {D1: 20, D2: 15}} {
		for _, x := range []float64{0.1, 0.5, 1, 2, 5} {
			got := f.LogProb(x)
			want := math.Log(f.Prob(x))
			if !scalar.EqualWithinAbsOrRel(got, want, 1e-12, 1e-12) {
				t.Errorf("F LogProb/Prob mismatch for %+v at %g: %v vs %v", f, x, got, want)
			}
		}
	}
}

// TestTask329ChiBoundaries covers the Chi family support boundary and the
// tiny-x CDF path where x^2/2 would underflow.
func TestTask329ChiBoundaries(t *testing.T) {
	t.Parallel()

	if got := (Chi{K: 1}).Prob(0); !scalar.EqualWithinAbsOrRel(got, math.Sqrt(2/math.Pi), 1e-15, 1e-15) {
		t.Errorf("Chi{K:1}.Prob(0) = %v, want %v", got, math.Sqrt(2/math.Pi))
	}
	if got := (Chi{K: 1}).LogProb(0); !scalar.EqualWithinAbsOrRel(got, math.Log(math.Sqrt(2/math.Pi)), 1e-15, 1e-15) {
		t.Errorf("Chi{K:1}.LogProb(0) = %v", got)
	}
	if got := (Chi{K: 0.2}).LogProb(0); !math.IsInf(got, 1) {
		t.Errorf("Chi{K:0.2}.LogProb(0) = %v, want +Inf", got)
	}
	if got := (Chi{K: 3}).LogProb(0); !math.IsInf(got, -1) {
		t.Errorf("Chi{K:3}.LogProb(0) = %v, want -Inf", got)
	}
	// K=0.2, x=1e-300: x*x/2 underflows, but CDF ~= 9.807e-61 is
	// representable and must not be lost.
	if got, want := (Chi{K: 0.2}).CDF(1e-300), 9.80745505327508e-61; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("Chi{K:0.2}.CDF(1e-300) = %v, want %v", got, want)
	}
	for _, x := range []float64{math.Inf(-1), -1, -math.SmallestNonzeroFloat64} {
		c := Chi{K: 3}
		if got := c.CDF(x); got != 0 {
			t.Errorf("Chi.CDF(%v) = %v, want 0", x, got)
		}
		if got := c.Survival(x); got != 1 {
			t.Errorf("Chi.Survival(%v) = %v, want 1", x, got)
		}
		if got := c.LogProb(x); !math.IsInf(got, -1) {
			t.Errorf("Chi.LogProb(%v) = %v, want -Inf", x, got)
		}
	}

	if got := (ChiSquared{K: 2}).Prob(0); got != 0.5 {
		t.Errorf("ChiSquared{K:2}.Prob(0) = %v, want 0.5", got)
	}
	if got := (ChiSquared{K: 1}).LogProb(0); !math.IsInf(got, 1) {
		t.Errorf("ChiSquared{K:1}.LogProb(0) = %v, want +Inf", got)
	}
	if got := (ChiSquared{K: 3}).LogProb(0); !math.IsInf(got, -1) {
		t.Errorf("ChiSquared{K:3}.LogProb(0) = %v, want -Inf", got)
	}
}

// TestTask329LogNormalBoundaries covers the support boundary and the
// cancellation-free upper tail.
func TestTask329LogNormalBoundaries(t *testing.T) {
	t.Parallel()

	l := LogNormal{Mu: 0, Sigma: 1}
	if got := l.LogProb(0); !math.IsInf(got, -1) {
		t.Errorf("LogNormal.LogProb(0) = %v, want -Inf", got)
	}
	if got := l.Prob(0); got != 0 {
		t.Errorf("LogNormal.Prob(0) = %v, want 0", got)
	}
	if got := l.CDF(0); got != 0 {
		t.Errorf("LogNormal.CDF(0) = %v, want 0", got)
	}
	if got := l.Survival(0); got != 1 {
		t.Errorf("LogNormal.Survival(0) = %v, want 1", got)
	}
	for _, x := range []float64{math.Inf(-1), -1, -math.SmallestNonzeroFloat64} {
		if got := l.CDF(x); got != 0 {
			t.Errorf("LogNormal.CDF(%v) = %v, want 0", x, got)
		}
		if got := l.Survival(x); got != 1 {
			t.Errorf("LogNormal.Survival(%v) = %v, want 1", x, got)
		}
		if got := l.LogProb(x); !math.IsInf(got, -1) {
			t.Errorf("LogNormal.LogProb(%v) = %v, want -Inf", x, got)
		}
	}
	// Deep upper tail must survive the Erf cancellation of 1-Erf.
	if got, want := l.Survival(1e10), 1.2841756306435298e-117; !scalar.EqualWithinRel(got, want, 1e-12) {
		t.Errorf("LogNormal.Survival(1e10) = %v, want %v", got, want)
	}
	// Issue #577: the lower tail at 1e-16 is a small positive CDF.
	if cdf := l.CDF(1e-16); cdf <= 0 || cdf > 1e-295 {
		t.Errorf("LogNormal.CDF(1e-16) = %v, want a positive value below 1e-295", cdf)
	}
}

// TestTask329BinomialDegenerate covers P = 0 and P = 1, where the zero
// exponent terms must be treated as 0^0 = 1 rather than 0*-Inf.
func TestTask329BinomialDegenerate(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		n, p, k, want float64
	}{
		{10, 0, 0, 1},
		{10, 0, 1, 0},
		{10, 0, 10, 0},
		{10, 1, 0, 0},
		{10, 1, 9, 0},
		{10, 1, 10, 1},
		{25, 0, 0, 1},
		{25, 1, 25, 1},
	} {
		b := Binomial{N: tc.n, P: tc.p}
		if got := b.Prob(tc.k); got != tc.want {
			t.Errorf("Binomial{N:%g,P:%g}.Prob(%g) = %v, want %v", tc.n, tc.p, tc.k, got, tc.want)
		}
		if tc.want == 1 {
			if got := b.LogProb(tc.k); got != 0 {
				t.Errorf("Binomial degenerate LogProb = %v, want 0", got)
			}
		} else {
			if got := b.LogProb(tc.k); !math.IsInf(got, -1) {
				t.Errorf("Binomial degenerate LogProb = %v, want -Inf", got)
			}
		}
	}
	// Non-integer and out-of-support arguments are impossible outcomes.
	b := Binomial{N: 25, P: 0.5}
	for _, k := range []float64{0.5, 1.5, -1, 26} {
		if got := b.LogProb(k); !math.IsInf(got, -1) {
			t.Errorf("Binomial.LogProb(%g) = %v, want -Inf", k, got)
		}
		if got := b.Prob(k); got != 0 {
			t.Errorf("Binomial.Prob(%g) = %v, want 0", k, got)
		}
	}
}
