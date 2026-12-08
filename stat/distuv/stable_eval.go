// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package distuv

import "math"

// logPositive returns the natural logarithm of v for v > 0.
//
// The amd64 assembly implementation of math.Log in some Go toolchains
// returns an inaccurate result for subnormal arguments (for example
// math.Log(math.SmallestNonzeroFloat64) is about -709.09 instead of
// -744.44). Subnormal arguments are normalized by an exact power of two
// before taking the logarithm and the scale factor is removed afterwards.
func logPositive(v float64) float64 {
	if v > 0 && v < 0x1p-1022 {
		return math.Log(v*0x1p52) - 52*math.Ln2
	}
	return math.Log(v)
}

// logAddExp returns log(exp(a) + exp(b)) without overflowing.
func logAddExp(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	// Here a >= b, so b-a <= 0 and Exp(b-a) cannot overflow.
	return a + math.Log1p(math.Exp(b-a))
}
