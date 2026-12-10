// Copyright ©2025 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package stat

import (
	"math"

	"gonum.org/v1/gonum/floats"
)

// This file contains scale-robust implementations of the moment statistics.
//
// The routines in stat.go evaluate the moments with the classical corrected
// two-pass algorithm (Chan, Golub and LeVeque). That algorithm is accurate and
// fast for data at ordinary scale, and the unweighted Mean uses the
// SIMD/assembly Sum fast path. When the data are scaled by an extreme factor
// (for example 1e±300), intermediate products such as (x-mean)^2 can overflow
// or underflow even though the requested statistic remains representable:
//
//   - scaling up makes squared deviations overflow to +Inf and the corrected
//     variance becomes NaN or +Inf;
//   - scaling down makes squared deviations underflow to zero, so the standard
//     deviation collapses to zero and skewness/kurtosis become NaN or Inf;
//   - for correlation the product sxx*syy can overflow (giving correlation 0)
//     or underflow (giving ±Inf).
//
// The implementations below remove the scale from the arithmetic by dividing
// every data vector by a positive scale equal to the largest absolute value
// present. All quantities computed in normalized coordinates are O(1), so no
// overflow or underflow can occur in the moment products. Results are then
// transformed back to the original units. Because the normalization uses a
// positive scale, the scale-invariant statistics (skewness, excess kurtosis,
// correlation) are returned unchanged while the mean and standard deviation
// are multiplied by the scale.

// stableSSSuspectThreshold is an upper bound on an unnormalised corrected sum
// of squared deviations that indicates the squared terms may have entered the
// subnormal/underflow regime. Such results are checked against the data scale
// and recomputed through the scale-normalized engine when the scale is
// extreme. Ordinary data have an unnormalised sum of squared deviations many
// orders of magnitude larger (it grows with the sample size and the variance),
// so the fast path is unaffected.
const stableSSSuspectThreshold = 1e-200

// stableSmallScaleLimit bounds the data/weight scale below which the legacy
// squared products are no longer guaranteed to stay in the normal float64
// range. The actual subnormal boundary for a squared deviation is around
// |d| ~ 1.5e-154, so 1e-120 leaves a wide safety margin.
const stableSmallScaleLimit = 1e-120

// stableFiniteFloat reports whether f is a finite float64 value.
func stableFiniteFloat(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

// stableCoreHealthy decides whether the original corrected two-pass
// computation produced a trustworthy result. The element loops themselves
// are never instrumented, so ordinary data pay no extra per-element cost.
func stableCoreHealthy(mean, unnormVar, sumWeights float64, x, weights []float64) bool {
	if !stableFiniteFloat(mean) || !stableFiniteFloat(unnormVar) || !stableFiniteFloat(sumWeights) {
		// Overflow (or NaN propagation) already corrupted the result.
		return false
	}
	if unnormVar >= stableSSSuspectThreshold {
		// The sum of squared deviations is far above the underflow regime;
		// scale-dependent rounding cannot have distorted it.
		return true
	}
	if unnormVar < 0 {
		// A negative corrected sum is a cancellation artifact.
		return false
	}
	// The corrected sum of squares is tiny. Either the data are constant (or
	// nearly so) at an ordinary scale, in which case the fast result is
	// authoritative and its degenerate semantics must be preserved, or the
	// data/weights are at an extreme small scale where squared products have
	// underflowed or entered the subnormal range.
	if stableMaxAbs(x) < stableSmallScaleLimit {
		return false
	}
	if weights != nil && stableMaxAbs(weights) < stableSmallScaleLimit {
		return false
	}
	return true
}

// stableMaxAbs returns the maximum of |x[i]|. It returns 0 for an empty slice.
// Callers must have already handled NaN elements.
func stableMaxAbs(x []float64) float64 {
	var m float64
	for _, v := range x {
		if a := math.Abs(v); a > m {
			m = a
		}
	}
	return m
}

// stableWeightedMean computes the weighted mean of z with normalized weights q
// whose sum is Q. A compensated summation is used so that the normalized mean
// retains full accuracy even for large samples.
func stableWeightedMean(z, q []float64, Q float64) float64 {
	var sum, comp float64
	for i, v := range z {
		x := q[i] * v
		// Neumaier compensated summation.
		t := sum + x
		if math.Abs(sum) >= math.Abs(x) {
			comp += (sum - t) + x
		} else {
			comp += (x - t) + sum
		}
		sum = t
	}
	return (sum + comp) / Q
}

// stableMoments computes the scale-robust mean, variance and standard
// deviation of x with optional weights.
//
// If biased is true the population (biased) variance estimator with
// denominator sum(weights) is used, matching PopMeanVariance. Otherwise the
// sample (unbiased) estimator with denominator sum(weights)-1 is used,
// matching MeanVariance.
//
// The returned std is computed as scale*sqrt(normalized variance), rather
// than sqrt(transformed variance), so it stays representable when the squared
// variance itself overflows or underflows. The returned variance is expressed
// in the units of x and may be +Inf or 0 when the true variance is outside the
// representable float64 range.
func stableMoments(x, weights []float64, biased bool) (mean, variance, std float64) {
	if len(x) == 0 {
		return math.NaN(), math.NaN(), math.NaN()
	}
	if floats.HasNaN(x) || (weights != nil && floats.HasNaN(weights)) {
		return math.NaN(), math.NaN(), math.NaN()
	}

	sx := stableMaxAbs(x)

	// Normalize the weights by their largest absolute value so that weight
	// products stay bounded. The weight normalization is carried through the
	// estimator denominator so that the gonum weighted definitions, including
	// the sum(weights)-1 correction, are preserved exactly in algebra.
	sw := 1.0
	if weights != nil {
		sw = stableMaxAbs(weights)
		if sw == 0 {
			// All weights are zero, so the weighted mean is 0/0, matching the
			// behavior of the legacy weighted implementation.
			return math.NaN(), math.NaN(), math.NaN()
		}
	}

	n := len(x)
	z := make([]float64, n)
	q := make([]float64, n)
	Q := 0.0
	for i := range x {
		if sx == 0 {
			// Every x is zero (or negative zero); avoid 0/0 in normalization.
			z[i] = 0
		} else {
			z[i] = x[i] / sx
		}
		if weights == nil {
			q[i] = 1
		} else {
			q[i] = weights[i] / sw
		}
		Q += q[i]
	}

	muZ := stableWeightedMean(z, q, Q)

	// Corrected two-pass sum of squared deviations with the Chan et al.
	// compensation term, evaluated entirely in normalized coordinates.
	var ss, comp float64
	for i := range z {
		d := z[i] - muZ
		qd := q[i] * d
		ss += qd * d
		comp += qd
	}
	unnormVarZ := ss - comp*comp/Q
	if unnormVarZ < 0 {
		// A negative corrected sum can only be a rounding artifact in the
		// normalized (well-conditioned) coordinates; the true sum of squares
		// is non-negative.
		unnormVarZ = 0
	}

	// Variance in normalized coordinates under the selected estimator.
	var varZ float64
	if biased {
		varZ = unnormVarZ / Q
	} else {
		// The raw total weight is W = sw*Q and the sample denominator is
		// W-1 = sw*(Q-1/sw).
		varZ = unnormVarZ / (Q - 1/sw)
	}
	if varZ < 0 {
		varZ = 0
	}

	mean = sx * muZ
	variance = (varZ * sx) * sx
	std = sx * math.Sqrt(varZ)
	return mean, variance, std
}

// stableMean is the scale-robust weighted or unweighted mean used when the
// fast summation path produces a non-finite result.
func stableMean(x, weights []float64) float64 {
	if len(x) == 0 {
		return math.NaN()
	}
	if floats.HasNaN(x) || (weights != nil && floats.HasNaN(weights)) {
		return math.NaN()
	}
	sx := stableMaxAbs(x)
	if sx == 0 {
		return 0
	}
	if weights == nil {
		z := make([]float64, len(x))
		for i, v := range x {
			z[i] = v / sx
		}
		return sx * (floats.Sum(z) / float64(len(z)))
	}

	sw := stableMaxAbs(weights)
	if sw == 0 {
		return math.NaN()
	}
	z := make([]float64, len(x))
	q := make([]float64, len(x))
	var Q float64
	for i := range x {
		z[i] = x[i] / sx
		q[i] = weights[i] / sw
		Q += q[i]
	}
	muZ := stableWeightedMean(z, q, Q)
	return sx * muZ
}

// stableCorrelation returns the scale-robust weighted or unweighted
// correlation of x and y. Correlation is invariant to positive scaling of
// either vector, so the normalized-coordinate result is returned directly.
func stableCorrelation(x, y, weights []float64) float64 {
	if len(x) == 0 || len(y) == 0 {
		return math.NaN()
	}
	if floats.HasNaN(x) || floats.HasNaN(y) || (weights != nil && floats.HasNaN(weights)) {
		return math.NaN()
	}

	sx := stableMaxAbs(x)
	sy := stableMaxAbs(y)
	if sx == 0 || sy == 0 {
		// A constant vector has zero variance and correlation is undefined,
		// matching the legacy implementation's 0/0 result.
		return math.NaN()
	}

	sw := 1.0
	if weights != nil {
		// A weight slice shorter than x panics on indexing below, matching
		// the behavior of the fast path.
		sw = stableMaxAbs(weights)
		if sw == 0 {
			return math.NaN()
		}
	}

	n := len(x)
	zx := make([]float64, n)
	zy := make([]float64, n)
	q := make([]float64, n)
	Q := 0.0
	for i := range x {
		zx[i] = x[i] / sx
		zy[i] = y[i] / sy
		if weights == nil {
			q[i] = 1
		} else {
			q[i] = weights[i] / sw
		}
		Q += q[i]
	}

	muX := stableWeightedMean(zx, q, Q)
	muY := stableWeightedMean(zy, q, Q)

	var (
		sxx, syy, sxy float64
		compX, compY  float64
	)
	for i := range zx {
		dx := zx[i] - muX
		dy := zy[i] - muY
		qdx := q[i] * dx
		qdy := q[i] * dy
		sxx += qdx * dx
		syy += qdy * dy
		sxy += qdx * dy
		compX += qdx
		compY += qdy
	}

	// Chan et al. compensation terms, identical in form to the fast path.
	uxx := sxx - compX*compX/Q
	uyy := syy - compY*compY/Q
	uxy := sxy - compX*compY/Q
	if uxx <= 0 || uyy <= 0 {
		return math.NaN()
	}
	return uxy / math.Sqrt(uxx*uyy)
}
