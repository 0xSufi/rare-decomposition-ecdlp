#!/usr/bin/env python3
"""Zero-preserving interval relations via square-root elliptic polynomials.

This is a charged square-root baseline, not a sub-square-root ECDLP result.
The index-system identity follows Bernstein--De Feo--Leroux--Smith (2020),
Lemma 4.9. A linear gcd identifies a stored giant point; full point arithmetic
then yields a checked V=1 certificate. No target logarithm is an input.
"""

import argparse
from dataclasses import asdict
import json
from math import isfinite,isqrt
from pathlib import Path
import time

from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain
from signed_pair_search import quadratic_coefficients


class BudgetExpired(Exception):
    pass


def index_shape(roots,baby_width=None):
    if type(roots) is not int or roots<0:
        raise ValueError('nonnegative integer root count required')
    if roots<2:
        if baby_width is not None:
            raise ValueError('a width requires at least two roots')
        return 0,0,roots
    b = max(1,isqrt(roots//2)) if baby_width is None else baby_width
    if type(b) is not int or not 1<=b<=roots//2:
        raise ValueError('baby width must lie in [1,floor(roots/2)]')
    a = roots//(2*b)
    return a,b,roots-2*a*b


class IntervalNorm:
    def __init__(self,curve,lower,upper,baby_width=None,deadline=None):
        from flint import fmpz_mod_poly_ctx
        started = time.perf_counter()
        if any(type(v) is not int for v in (lower,upper)) or not 1<=upper-lower+1<=curve.order:
            raise ValueError('integer interval length must lie in [1,r]')
        self.curve,self.lower,self.upper = curve,lower,upper
        self.length = upper-lower+1
        self.even_length = self.length-self.length % 2
        self.roots = self.even_length//2
        self.a,self.b,self.c = index_shape(self.roots,baby_width)
        self.deadline,self.ready = deadline,False
        self.arithmetic = Arithmetic(curve)
        self.ctx = fmpz_mod_poly_ctx(curve.p)
        self.giants,self.babies,self.tail = {},{},{}
        self.setup_product_multiplications = 0
        try:
            self.check_budget()
            validate_curve_domain(curve,self.arithmetic)
            self.check_budget()
            self.half = (curve.order+1)//2
            self.endpoint = self.arithmetic.mul(upper % curve.order,curve.generator) if self.length % 2 else None
            if self.roots:
                self.center_scalar = (2*lower+self.even_length-1)*self.half % curve.order
                self.center = self.arithmetic.mul(self.center_scalar,curve.generator)
                H = self.arithmetic.mul(self.half,curve.generator)
                self.babies = self.progression(H,curve.generator,1,2,self.b)
                if self.a:
                    first = self.arithmetic.mul(self.b,curve.generator)
                    step = self.arithmetic.add(first,first)
                    self.giants = self.progression(first,step,2*self.b,4*self.b,self.a)
                if self.c:
                    first = self.arithmetic.add(self.arithmetic.mul(2*self.a*self.b,curve.generator),H)
                    self.tail = self.progression(first,curve.generator,4*self.a*self.b+1,2,self.c)
            self.membership = self.product([self.ctx([-x,1]) for x in self.giants],setup=True)
            self.check_budget()
            self.ready = True
        except BudgetExpired:
            pass
        self.setup_seconds = time.perf_counter()-started
        self.setup_group_additions = self.arithmetic.total_group_additions()

    def check_budget(self):
        if self.deadline is not None and time.perf_counter()>=self.deadline:
            raise BudgetExpired()

    def progression(self,first,step,label,label_step,count):
        records,point = {},first
        for i in range(count):
            self.check_budget()
            if point is None or point[0] in records:
                raise AssertionError('index system contains identity or repeated abscissa')
            records[point[0]] = (label+i*label_step,point)
            if i+1<count:
                point = self.arithmetic.add(point,step)
        return records

    def product(self,factors,setup=False,report=None):
        while len(factors)>1:
            level = []
            for i in range(0,len(factors),2):
                self.check_budget()
                if i+1<len(factors):
                    level.append(factors[i]*factors[i+1])
                    if setup:
                        self.setup_product_multiplications += 1
                    else:
                        report['query_product_multiplications'] += 1
                else:
                    level.append(factors[i])
            factors = level
        return factors[0] if factors else self.ctx([1])

    def metadata(self):
        return dict(lower=self.lower,upper=self.upper,interval_size=self.length,
                    polynomial_roots=self.roots,giant_records=len(self.giants),
                    baby_records=len(self.babies),tail_records=len(self.tail),
                    index_records=len(self.giants)+len(self.babies)+len(self.tail),
                    membership_degree=self.membership.degree() if self.ready else None,
                    setup_product_multiplications=self.setup_product_multiplications,
                    setup_seconds=self.setup_seconds,setup_group_additions=self.setup_group_additions,
                    setup_complete=self.ready,budget_kind='cooperative; native operations are not interrupted')

    def query(self,target):
        started = time.perf_counter()
        curve,r = self.curve,self.curve.order
        arithmetic = Arithmetic(curve)
        report = dict(self.metadata(),status='unknown',interval_membership=None,certificate=None,
                      reason='budget_exhausted',quadratic_factors=0,query_product_multiplications=0,
                      norm_degree=None,gcd_degree=None,gcd_calls=0,witness_point_trials=0,
                      witness=None)

        def finish():
            report.update(query_seconds=time.perf_counter()-started,
                          query_group_additions=arithmetic.total_group_additions())
            report['group_additions'] = report['setup_group_additions']+report['query_group_additions']
            return report

        def recovered(scalar,witness):
            scalar %= r
            if (scalar-self.lower) % r>=self.length:
                raise AssertionError('candidate lies outside the requested interval')
            certificate = dict(columns=[],U=-scalar % r,V=1,scalar=scalar,
                               terms=[dict(weight=1,u=-scalar % r,v=1,row=[])])
            verify_certificate(curve,target,certificate,arithmetic)
            self.check_budget()
            report.update(status='recovered',interval_membership=True,certificate=certificate,
                          reason='',witness=witness)
            return finish()

        def absent():
            self.check_budget()
            report.update(status='absent',interval_membership=False,reason='')
            return finish()

        if not self.ready:
            return finish()
        try:
            self.check_budget()
            if not curve.contains(target) or arithmetic.mul(r,target) is not None:
                raise ValueError('invalid target')
            self.check_budget()
            if self.length % 2 and target==self.endpoint:
                return recovered(self.upper,dict(kind='odd_endpoint'))
            if not self.roots:
                return absent()
            shifted = arithmetic.add(target,arithmetic.neg(self.center))
            if shifted is None:
                # The sole pole is the center, which is outside the even interval.
                return absent()
            tail = self.tail.get(shifted[0])
            if tail is not None:
                n,point = tail
                sign = 1 if shifted==point else -1
                return recovered(self.center_scalar+sign*n*self.half,
                                 dict(kind='tail',index=n,sign=sign))
            if not self.giants:
                return absent()
            factors = []
            for y in self.babies:
                self.check_budget()
                factor = self.ctx(quadratic_coefficients(curve,y,shifted[0]))
                if factor.degree() not in (1,2):
                    raise AssertionError('unexpected degenerate S3 factor')
                factors.append(factor)
                report['quadratic_factors'] += 1
            norm = self.product(factors,report=report)
            self.check_budget()
            common = self.membership.gcd(norm)
            report.update(norm_degree=norm.degree(),gcd_degree=common.degree(),gcd_calls=1)
            self.check_budget()
            if common.degree()==0:
                return absent()
            if common.degree()!=1:
                raise AssertionError('interval injectivity requires a linear gcd')
            x = -int(common[0])*pow(int(common[1]),-1,curve.p) % curve.p
            i,point = self.giants[x]
            for sign_i in (1,-1):
                self.check_budget()
                signed = point if sign_i==1 else arithmetic.neg(point)
                needed = arithmetic.add(shifted,arithmetic.neg(signed))
                report['witness_point_trials'] += 1
                if needed is not None and needed[0] in self.babies:
                    j,baby = self.babies[needed[0]]
                    sign_j = 1 if needed==baby else -1
                    return recovered(self.center_scalar+(sign_i*i+sign_j*j)*self.half,
                                     dict(kind='norm_gcd',giant_index=i,baby_index=j,
                                          giant_sign=sign_i,baby_sign=sign_j,shifted_target=shifted))
            raise AssertionError('linear gcd failed full-point lifting')
        except BudgetExpired:
            return finish()


def solve_interval_norm(curve,target,lower=0,upper=None,baby_width=None,max_seconds=None):
    if max_seconds is not None and (type(max_seconds) not in (int,float) or
                                    not isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('positive time budget required')
    started = time.perf_counter()
    deadline = None if max_seconds is None else started+max_seconds
    engine = IntervalNorm(curve,lower,curve.order-1 if upper is None else upper,baby_width,deadline)
    result = engine.query(target)
    result['seconds'] = time.perf_counter()-started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--lower',type=int,default=0)
    parser.add_argument('--upper',type=int)
    parser.add_argument('--baby-width',type=int)
    parser.add_argument('--search-ms',type=int,default=2000)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    curve,target = read_instance(json.loads(args.instance.read_text()))
    result = solve_interval_norm(curve,target,args.lower,args.upper,args.baby_width,args.search_ms/1000)
    result.update(curve=asdict(curve),target=target)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 2 if result['status']=='unknown' else 0


if __name__=='__main__':
    raise SystemExit(main())
