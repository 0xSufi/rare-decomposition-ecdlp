"""Small constant-size resultant evaluator for the fifth Semaev polynomial.

This is an exact field-level reference, not a P-256 search backend.  It uses
the recursive definition S4 = Res(S3,S3), S5 = Res(S3,S4), evaluating S4's
degree-four polynomial in its first argument by interpolation over F_p.
"""

def _determinant(matrix, p):
    """Determinant by modular Gaussian elimination."""
    rows = [list(row) for row in matrix]
    n = len(rows)
    if any(len(row) != n for row in rows):
        raise ValueError("determinant requires a square matrix")
    result = 1
    for col in range(n):
        pivot = next((row for row in range(col, n) if rows[row][col] % p), None)
        if pivot is None:
            return 0
        if pivot != col:
            rows[col], rows[pivot] = rows[pivot], rows[col]
            result = -result
        value = rows[col][col] % p
        result = result * value % p
        inverse = pow(value, -1, p)
        for row in range(col+1, n):
            scale = rows[row][col] * inverse % p
            if scale:
                for j in range(col+1, n):
                    rows[row][j] = (rows[row][j] - scale*rows[col][j]) % p
            rows[row][col] = 0
    return result % p


def _resultant(left, right, p):
    """Resultant of low-to-high coefficient arrays with fixed degrees."""
    m, n = len(left)-1, len(right)-1
    a, b = list(reversed(left)), list(reversed(right))
    matrix = []
    for shift in range(n):
        matrix.append([0]*shift + a + [0]*(n-1-shift))
    for shift in range(m):
        matrix.append([0]*shift + b + [0]*(m-1-shift))
    return _determinant(matrix, p)


def _s3_coefficients(x, y, curve):
    """Coefficients [c0,c1,c2] of S3(x,y,Z) over F_p."""
    p, a, b = curve.p, curve.a, curve.b
    x, y = x % p, y % p
    c0 = (x*y-a)**2 - 4*b*(x+y)
    c1 = -2*((x+y)*(x*y+a)+2*b)
    c2 = (x-y)**2
    return [c0 % p, c1 % p, c2 % p]


def _s4_at(first, second, third, fourth, curve):
    """Evaluate S4(first, second, third, fourth) by its defining resultant."""
    p = curve.p
    return _resultant(_s3_coefficients(first, second, curve),
                      _s3_coefficients(third, fourth, curve), p)


def _interpolate_degree_four(values, p):
    """Return monomial coefficients for a degree-at-most-four polynomial."""
    vandermonde = [[pow(x, degree, p) for degree in range(5)] for x in range(5)]
    # Solve V*c=values by modular elimination.
    rows = [vandermonde[i] + [values[i] % p] for i in range(5)]
    for col in range(5):
        pivot = next(row for row in range(col, 5) if rows[row][col] % p)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse = pow(rows[col][col], -1, p)
        rows[col] = [value*inverse % p for value in rows[col]]
        for row in range(5):
            if row == col:
                continue
            scale = rows[row][col]
            if scale:
                rows[row] = [(x-scale*y) % p for x, y in zip(rows[row], rows[col])]
    return [rows[i][5] for i in range(5)]


def s5(curve, x1, x2, x3, x4, x5):
    """Evaluate S5(x1,...,x5) in F_p by exact resultant recursion."""
    p = curve.p
    if p <= 5:
        raise ValueError("the interpolation nodes require p > 5")
    s4_coefficients = _interpolate_degree_four(
        [_s4_at(t, x3, x4, x5, curve) for t in range(5)], p)
    return _resultant(_s3_coefficients(x1, x2, curve), s4_coefficients, p)
