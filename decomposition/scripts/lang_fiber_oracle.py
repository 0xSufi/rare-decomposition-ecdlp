#!/usr/bin/env python3
"""Public ECDLP recovery via a Frobenius orbit in an explicit Lang fiber.

This is a charged diagnostic, not a cheap oracle: the field has degree r,
its dense modulus already has r+1 coefficient slots, and the search below
scans the Frobenius orbit. No reference target logarithm is supplied.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
import time

from interval_norm_oracle import BudgetExpired
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain


def new_stats():
    return dict(modular_powers=0,field_inversions=0,field_translations=0,gcd_calls=0)


class LangFiber:
    def __init__(self,curve,deadline=None,max_field_degree=4096):
        from flint import fmpz_mod_poly_ctx
        if type(max_field_degree) is not int or max_field_degree<1:
            raise ValueError('a positive integer field-degree limit is required')
        if curve.order>max_field_degree:
            raise ValueError('the explicit extension exceeds the field-degree limit')
        started = time.perf_counter()
        self.curve,self.deadline = curve,deadline
        self.ready = False
        self.stats = new_stats()
        self.arithmetic = Arithmetic(curve)
        self.ctx = fmpz_mod_poly_ctx(curve.p)
        self.raw = self.quadratic_part = self.modulus = self.base = None
        try:
            self.check_budget()
            validate_curve_domain(curve,self.arithmetic)
            self.check_budget()
            p = curve.p
            X = self.ctx([0,1])
            xp = X**p
            g,y = curve.generator
            # S3(X,x(G),X^p) contains the pi-1 and pi+1 fibers. The latter
            # lies over F_(p^2); removing it isolates the degree-r field.
            self.raw = (X*g+X*xp+g*xp-curve.a)**2-4*(X+g+xp)*(X*g*xp+curve.b)
            self.check_budget()
            frobenius_two = X.powmod(p*p,self.raw)
            self.stats['modular_powers'] += 1
            self.check_budget()
            self.quadratic_part = self.raw.gcd(frobenius_two-X)
            self.stats['gcd_calls'] += 1
            self.modulus,remainder = divmod(self.raw,self.quadratic_part)
            if remainder or self.modulus.degree()!=curve.order:
                raise AssertionError('Lang fiber has the wrong degree')
            self.check_budget()
            alpha = X % self.modulus
            beta = ((X**3+curve.a*X+curve.b+y*y-(X-g)**2*(xp+X+g))*pow(2*y,-1,p)) % self.modulus
            self.base = alpha,beta
            if (beta*beta-alpha**3-curve.a*alpha-curve.b) % self.modulus:
                raise AssertionError('the reconstructed Lang point is off the curve')
            if self.frobenius(self.base,self.stats)!=self.translate(self.base,curve.generator,self.stats):
                raise AssertionError('the reconstructed point is on the wrong signed fiber')
            self.check_budget()
            self.ready = True
        except BudgetExpired:
            pass
        self.setup_seconds = time.perf_counter()-started

    def check_budget(self):
        if self.deadline is not None and time.perf_counter()>=self.deadline:
            raise BudgetExpired()

    def translate(self,point,shift,stats):
        if shift is None:
            return point
        self.check_budget()
        x,y = point
        X,Y = shift
        inverse = (x-X).inverse_mod(self.modulus)
        stats['field_inversions'] += 1
        self.check_budget()
        slope = ((y-Y)*inverse) % self.modulus
        z = (slope*slope-x-X) % self.modulus
        result = z,(slope*(x-z)-y) % self.modulus
        stats['field_translations'] += 1
        self.check_budget()
        return result

    def frobenius(self,point,stats):
        result = []
        for coordinate in point:
            self.check_budget()
            result.append(coordinate.powmod(self.curve.p,self.modulus))
            stats['modular_powers'] += 1
        self.check_budget()
        return tuple(result)

    def metadata(self):
        return dict(required_extension_degree=self.curve.order,
                    extension_degree=self.modulus.degree() if self.modulus is not None else None,
                    raw_polynomial_degree=self.raw.degree() if self.raw is not None else None,
                    raw_coefficient_slots=self.raw.degree()+1 if self.raw is not None else 0,
                    quadratic_fiber_degree=self.quadratic_part.degree() if self.quadratic_part is not None else None,
                    modulus_coefficient_slots=self.modulus.degree()+1 if self.modulus is not None else 0,
                    base_coordinate_slots=sum(q.degree()+1 for q in self.base) if self.base is not None else 0,
                    setup_complete=self.ready,setup_seconds=self.setup_seconds,
                    setup_group_additions=self.arithmetic.total_group_additions(),
                    setup_field_operations=dict(self.stats),
                    operation_counter_scope='Selected native powers, inversions, translations and gcds; '
                                            'polynomial multiplication and allocation are included in time.',
                    budget_kind='cooperative; native polynomial operations are not interrupted')

    def query(self,target):
        started = time.perf_counter()
        arithmetic = Arithmetic(self.curve)
        stats = new_stats()
        report = dict(self.metadata(),status='unknown',reason='budget_exhausted',certificate=None,
                      frobenius_steps=0,query_field_operations=stats)
        try:
            self.check_budget()
            if not self.ready:
                raise BudgetExpired()
            if not self.curve.contains(target) or arithmetic.mul(self.curve.order,target) is not None:
                raise ValueError('target must be in the stated subgroup')
            translated = self.translate(self.base,target,stats)
            current = self.base
            for index in range(self.curve.order):
                self.check_budget()
                if current==translated:
                    certificate = dict(columns=[],U=-index % self.curve.order,V=1,scalar=index,
                                       terms=[dict(weight=1,u=-index % self.curve.order,v=1,row=[])])
                    verify_certificate(self.curve,target,certificate,arithmetic)
                    self.check_budget()
                    report.update(status='recovered',reason='',certificate=certificate)
                    break
                if index+1<self.curve.order:
                    current = self.frobenius(current,stats)
                    report['frobenius_steps'] += 1
            else:
                raise AssertionError('the complete Lang orbit did not contain the translated point')
        except BudgetExpired:
            pass
        report.update(query_seconds=time.perf_counter()-started,
                      query_group_additions=arithmetic.total_group_additions())
        return report


def solve_lang_fiber(curve,target,max_seconds=5.0,max_field_degree=4096):
    if max_seconds is not None and (type(max_seconds) not in (int,float) or
                                    not isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('a positive finite time budget is required')
    if type(max_field_degree) is not int or max_field_degree<1:
        raise ValueError('a positive integer field-degree limit is required')
    started = time.perf_counter()
    if curve.order>max_field_degree:
        return dict(status='unknown',reason='field_degree_limit',certificate=None,
                    required_extension_degree=curve.order,extension_degree=None,
                    max_field_degree=max_field_degree,setup_complete=False,
                    modulus_coefficient_slots=0,seconds=time.perf_counter()-started)
    deadline = None if max_seconds is None else started+max_seconds
    engine = LangFiber(curve,deadline,max_field_degree)
    result = engine.query(target)
    result.update(seconds=time.perf_counter()-started,max_field_degree=max_field_degree,
                  cost_scope='Includes fresh validation, explicit degree-r field construction, '
                             'Frobenius orbit scan, and full point-certificate verification. '
                             'This representation alone has linear coefficient storage.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--search-ms',type=int,default=5000)
    parser.add_argument('--max-field-degree',type=int,default=4096)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = solve_lang_fiber(curve,target,args.search_ms/1000,args.max_field_degree)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
