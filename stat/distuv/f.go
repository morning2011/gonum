// Copyright ©2017 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package distuv

import (
	"math"
	"math/rand/v2"

	"gonum.org/v1/gonum/mathext"
)

// F implements the F-distribution, a two-parameter continuous distribution
// with support over the positive real numbers.
//
// The F-distribution has density function
//
//	sqrt(((d1*x)^d1) * d2^d2 / ((d1*x+d2)^(d1+d2))) / (x * B(d1/2,d2/2))
//
// where B is the beta function.
//
// For more information, see https://en.wikipedia.org/wiki/F-distribution
type F struct {
	D1  float64 // Degrees of freedom for the numerator
	D2  float64 // Degrees of freedom for the denominator
	Src rand.Source
}

// CDF computes the value of the cumulative density function at x.
func (f F) CDF(x float64) float64 {
	if x < 0 {
		return 0
	}
	if math.IsInf(x, 1) {
		return 1
	}
	a := f.D1 / 2
	b := f.D2 / 2
	z, q := f.fBetaCoordinates(x)
	if z <= 0.5 {
		return mathext.RegIncBeta(a, b, z)
	}
	// Evaluate the complementary tail directly. When z rounds to 1 the
	// direct beta call would return 1 and lose a tail that may still be
	// appreciable for small D2.
	return 1 - mathext.RegIncBeta(b, a, q)
}

// ExKurtosis returns the excess kurtosis of the distribution.
//
// ExKurtosis returns NaN if the D2 parameter is less or equal to 8.
func (f F) ExKurtosis() float64 {
	if f.D2 <= 8 {
		return math.NaN()
	}
	return (12 / (f.D2 - 6)) * ((5*f.D2-22)/(f.D2-8) + ((f.D2-4)/f.D1)*((f.D2-2)/(f.D2-8))*((f.D2-2)/(f.D1+f.D2-2)))
}

// LogProb computes the natural logarithm of the value of the probability
// density function at x.
func (f F) LogProb(x float64) float64 {
	if x < 0 {
		return math.Inf(-1)
	}
	if math.IsInf(x, 1) {
		return math.Inf(-1)
	}
	if x == 0 {
		// Limit of the density at the origin: it vanishes for D1 > 2,
		// equals 1 for D1 == 2, and diverges for D1 < 2.
		switch {
		case f.D1 < 2:
			return math.Inf(1)
		case f.D1 == 2:
			return 0
		default:
			return math.Inf(-1)
		}
	}
	// Fast path: the direct log-density expression is accurate for all
	// regular parameters and evaluation points.
	lp := 0.5*(f.D1*math.Log(f.D1*x)+f.D2*math.Log(f.D2)-(f.D1+f.D2)*math.Log(f.D1*x+f.D2)) - math.Log(x) - mathext.Lbeta(f.D1/2, f.D2/2)
	if math.IsNaN(lp) || math.IsInf(lp, 0) {
		// Extreme parameters or tails can overflow the intermediate
		// products; evaluate the equivalent beta-coordinate form in log
		// space instead.
		return f.logProbStable(x)
	}
	return lp
}

// logProbStable evaluates the F log-density through the beta coordinate
// z = D1*x/(D1*x+D2):
//
//	log f = (a-1)*log z + (b+1)*log(1-z) - log B(a,b) + log(D1/D2),
//
// with a = D1/2 and b = D2/2. Let r = log(D1*x/D2); the small-coordinate
// logarithm is obtained with Log1p(Exp(+/-r)) so subtracting two near-equal
// large logarithms cannot cancel the tail correction.
func (f F) logProbStable(x float64) float64 {
	a := f.D1 / 2
	b := f.D2 / 2
	ld1 := logPositive(f.D1)
	ld2 := logPositive(f.D2)
	r := ld1 + logPositive(x) - ld2
	var logZ, logQ float64
	if r <= 0 {
		l1p := math.Log1p(math.Exp(r))
		logQ = -l1p
		logZ = r - l1p
	} else {
		l1p := math.Log1p(math.Exp(-r))
		logZ = -l1p
		logQ = -r - l1p
	}
	return (a-1)*logZ + (b+1)*logQ - mathext.Lbeta(a, b) + ld1 - ld2
}

// fBetaCoordinates returns z = D1*x/(D1*x+D2) and q = D2/(D1*x+D2) = 1-z
// for x > 0. The ratios are formed directly so q remains available even
// when z rounds to 1; a log-space path handles products or sums that
// overflow float64.
func (f F) fBetaCoordinates(x float64) (z, q float64) {
	t := f.D1 * x
	if !math.IsInf(t, 0) {
		den := t + f.D2
		if !math.IsInf(den, 0) {
			z = t / den
			q = f.D2 / den
			return z, q
		}
	}
	ld1 := logPositive(f.D1)
	ld2 := logPositive(f.D2)
	logU := ld1 + logPositive(x)
	logDen := logAddExp(logU, ld2)
	return math.Exp(logU - logDen), math.Exp(ld2 - logDen)
}

// Mean returns the mean of the probability distribution.
//
// Mean returns NaN if the D2 parameter is less than or equal to 2.
func (f F) Mean() float64 {
	if f.D2 <= 2 {
		return math.NaN()
	}
	return f.D2 / (f.D2 - 2)
}

// Mode returns the mode of the distribution.
//
// Mode returns NaN if the D1 parameter is less than or equal to 2.
func (f F) Mode() float64 {
	if f.D1 <= 2 {
		return math.NaN()
	}
	return ((f.D1 - 2) / f.D1) * (f.D2 / (f.D2 + 2))
}

// NumParameters returns the number of parameters in the distribution.
func (f F) NumParameters() int {
	return 2
}

// Prob computes the value of the probability density function at x.
func (f F) Prob(x float64) float64 {
	return math.Exp(f.LogProb(x))
}

// Quantile returns the inverse of the cumulative distribution function.
func (f F) Quantile(p float64) float64 {
	if p < 0 || p > 1 {
		panic(badPercentile)
	}
	y := mathext.InvRegIncBeta(0.5*f.D1, 0.5*f.D2, p)
	return f.D2 * y / (f.D1 * (1 - y))
}

// Rand returns a random sample drawn from the distribution.
func (f F) Rand() float64 {
	u1 := ChiSquared{f.D1, f.Src}.Rand()
	u2 := ChiSquared{f.D2, f.Src}.Rand()
	return (u1 / f.D1) / (u2 / f.D2)
}

// Skewness returns the skewness of the distribution.
//
// Skewness returns NaN if the D2 parameter is less than or equal to 6.
func (f F) Skewness() float64 {
	if f.D2 <= 6 {
		return math.NaN()
	}
	num := (2*f.D1 + f.D2 - 2) * math.Sqrt(8*(f.D2-4))
	den := (f.D2 - 6) * math.Sqrt(f.D1*(f.D1+f.D2-2))
	return num / den
}

// StdDev returns the standard deviation of the probability distribution.
//
// StdDev returns NaN if the D2 parameter is less than or equal to 4.
func (f F) StdDev() float64 {
	if f.D2 <= 4 {
		return math.NaN()
	}
	return math.Sqrt(f.Variance())
}

// Survival returns the survival function (complementary CDF) at x.
func (f F) Survival(x float64) float64 {
	if x < 0 {
		return 1
	}
	if math.IsInf(x, 1) {
		return 0
	}
	a := f.D1 / 2
	b := f.D2 / 2
	z, q := f.fBetaCoordinates(x)
	if q <= 0.5 {
		// The upper tail is the small coordinate; I_q(b,a) is the
		// survival function and is evaluated directly.
		return mathext.RegIncBeta(b, a, q)
	}
	// Here z < 0.5: evaluate the small lower-tail CDF directly (q is
	// close to 1 and passing it to the beta routine would make it
	// recover 1-q by cancellation) and take its complement.
	return 1 - mathext.RegIncBeta(a, b, z)
}

// Variance returns the variance of the probability distribution.
//
// Variance returns NaN if the D2 parameter is less than or equal to 4.
func (f F) Variance() float64 {
	if f.D2 <= 4 {
		return math.NaN()
	}
	num := 2 * f.D2 * f.D2 * (f.D1 + f.D2 - 2)
	den := f.D1 * (f.D2 - 2) * (f.D2 - 2) * (f.D2 - 4)
	return num / den
}
