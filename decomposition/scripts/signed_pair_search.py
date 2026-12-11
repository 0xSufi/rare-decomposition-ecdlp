"""Exact intersection of two stored, adjacent proper signed-power blocks.

The norm backend computes gcd(h_A(X), product_y S3(X,y,x(R))). The point-scan
control uses the same records and full target. Windows must come from the
signed-power tree builder; their combined span must be a proper block. Its
injective signed sums imply zero or one model, so a nonconstant gcd is linear.
No discrete-log search or enumeration of the field is hidden in root extraction.
"""

import hashlib
import json
import time

if __package__:
    from .relation_oracle import s3
    from .split_elimination_oracle import roots_polynomial
else:
    from relation_oracle import s3
    from split_elimination_oracle import roots_polynomial


def quadratic_coefficients(curve, y, z):
    """Ascending coefficients of S3(X,y,z), including its possible linear case."""
    a, b, p = curve.a, curve.b, curve.p
    return [((y*z-a)**2-4*b*(y+z)) % p,
            (-2*y*z*(y+z)-2*a*(y+z)-4*b) % p,
            (y-z)**2 % p]


class SignedPairSearch:
    def __init__(self, curve, left, right, backend='norm'):
        if backend not in ('norm', 'scan'):
            raise ValueError('unsupported signed-pair backend')
        digits = (curve.order-1).bit_length()
        if (left['upper'] != right['lower'] or not 0 <= left['lower'] < right['upper'] <= digits
                or right['upper']-left['lower'] >= digits):
            raise ValueError('two adjacent windows with a proper combined span are required')
        if any(not window['records'] for window in (left, right)):
            raise ValueError('empty signed window')
        # Use fewer factors for the norm, and scan the smaller point set in the control.
        if len(left['records']) < len(right['records']):
            left, right = right, left
        self.curve, self.left, self.right, self.backend = curve, left, right, backend
        self.membership = roots_polynomial(left['records'], curve.p) if backend == 'norm' else None
        description = dict(p=curve.p, a=curve.a, b=curve.b,
                           left=sorted(left['records']), right=sorted(right['records']))
        self.input_hash = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
        self.metadata = dict(backend=backend, left_records=len(left['records']),
                             right_records=len(right['records']),
                             membership_degree=len(left['records']) if backend == 'norm' else 0,
                             input_sha256=self.input_hash,
                             budget_kind='cooperative checkpoints; a native polynomial operation is not interrupted')

    def query(self, arithmetic, target, timeout_seconds):
        if target is None or not self.curve.contains(target):
            raise ValueError('a finite curve target is required for pair search')
        start = time.perf_counter()
        deadline = start+timeout_seconds
        report = dict(status='unknown', reason='wall_timeout',
                      engine='norm-gcd' if self.backend == 'norm' else 'point-scan',
                      parametrization=None, models=[], quadratic_factors=0,
                      product_multiplications=0, gcd_calls=0, point_trials=0,
                      norm_degree=None, gcd_degree=None, input_sha256=self.input_hash,
                      target=target, budget_kind='cooperative')

        def expired():
            return time.perf_counter() >= deadline

        def finish():
            report['seconds'] = time.perf_counter()-start
            return report

        def model(x, y):
            if s3(self.curve, x, y, target[0]):
                raise AssertionError('pair witness violates the original S3 equation')
            values = {}
            for window, value in ((self.left, x), (self.right, y)):
                if value not in window['records']:
                    raise AssertionError('pair witness violates membership')
                if isinstance(window['value'], str):
                    values[window['value']] = value
                elif window['value'] != value:
                    raise AssertionError('pair witness violates a constant leaf')
            return values

        if self.backend == 'scan':
            for point, _coefficient in self.right['records'].values():
                for signed in (point, arithmetic.neg(point)):
                    if expired():
                        return finish()
                    needed = arithmetic.add(target, arithmetic.neg(signed))
                    report['point_trials'] += 1
                    if needed is not None:
                        arithmetic.tick('membership_probes')
                        if needed[0] in self.left['records']:
                            report['models'] = [model(needed[0], point[0])]
                            report.update(status='solved', reason='')
                            return finish()
            report.update(status='solved', reason='')
            return finish()

        from flint import nmod_poly
        factors = []
        for y in self.right['records']:
            if expired():
                return finish()
            factor = nmod_poly(quadratic_coefficients(self.curve, y, target[0]), self.curve.p)
            if factor.degree() not in (1, 2):
                raise AssertionError('S3 factor is degenerate outside the odd-order domain')
            factors.append(factor)
            report['quadratic_factors'] += 1
        while len(factors) > 1:
            level = []
            for i in range(0, len(factors), 2):
                if expired():
                    return finish()
                if i+1 < len(factors):
                    level.append(factors[i]*factors[i+1])
                    report['product_multiplications'] += 1
                else:
                    level.append(factors[i])
            factors = level
        if expired():
            return finish()
        norm = factors[0]
        common = self.membership.gcd(norm)
        report.update(norm_degree=norm.degree(), gcd_degree=common.degree(), gcd_calls=1)
        if expired():
            return finish()
        if common.degree() not in (0, 1):
            raise AssertionError('norm contradicts injectivity of a proper signed block')
        if common.degree() == 1:
            # gcd is monic: its unique root is the negative constant coefficient.
            x = -int(common[0]) % self.curve.p
            point = self.left['records'][x][0]
            for signed in (point, arithmetic.neg(point)):
                needed = arithmetic.add(target, arithmetic.neg(signed))
                report['point_trials'] += 1
                if needed is not None:
                    arithmetic.tick('membership_probes')
                    if needed[0] in self.right['records']:
                        report['models'].append(model(x, needed[0]))
            if len(report['models']) != 1:
                raise AssertionError('norm root does not give a unique full-point pair')
        report.update(status='solved', reason='')
        return finish()
