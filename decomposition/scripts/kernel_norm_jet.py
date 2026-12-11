#!/usr/bin/env python3
"""Evaluate the actual half-label generator jet with square-root index sets.

This computes H, H_X, H_epsilon for H=prod_{n=1}^{(r-1)/2}(X-x(nG_epsilon))
on the fixed curve, with invariant tangent one at G. All setup is charged.
The explicit index records still impose square-root cost: this is not the
requested below-square-root oracle. No reference discrete logarithm is used.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
import time

from interval_norm_oracle import BudgetExpired,index_shape
from kernel_jet_audit import recover_from_supplied_jet
from relation_oracle import Arithmetic,read_instance
from s3_common import validate_curve_domain
from signed_pair_search import quadratic_coefficients


def multiply_jets(left,right):
    """Products in F[dx,de]/(dx,de)^2, for scalars or native polynomials."""
    a,ax,ae = left
    b,bx,be = right
    return a*b,ax*b+a*bx,ae*b+a*be


def resultant_jet(f,fe,g,gx,ge,p,stats=None):
    """Resultant and two derivatives, including a simple common root.

    f is monic and squarefree, fe has smaller degree, and f has no X
    dependence. g may drop degree at the evaluation point. Inputs here have
    at most one common root. No division by a zero resultant is performed.
    """
    if f.degree()<1 or int(f.leading_coefficient())!=1 or fe.degree()>=f.degree():
        raise ValueError('a positive-degree monic first polynomial is required')
    common,_,inverse = f.xgcd(g)
    if stats is not None:
        stats['extended_gcd_calls'] += 1
    degree = common.degree()
    fp,gp = f.derivative(),g.derivative()
    if degree==0:
        value = int(f.resultant(g))
        # For monic squarefree f, Tr(h)=[Z^(deg(f)-1)](h*f' mod f).
        # The roots of f move by -fe/f'. The f' factors cancel in this trace.
        dx = ((gx*fp*inverse) % f)[f.degree()-1]
        de = (((ge*fp-gp*fe)*inverse) % f)[f.degree()-1]
        result = value,value*int(dx) % p,value*int(de) % p
    elif degree==1:
        alpha = -int(common[0])*pow(int(common[1]),-1,p) % p
        fbar,fr = divmod(f,common)
        gbar,gr = divmod(g,common)
        if fr or gr:
            raise AssertionError('inexact common-root quotient')
        slope = int(fp(alpha))
        if not slope:
            raise ValueError('the first polynomial must have simple roots')
        scale = (-1)**(f.degree()-1)*int(fbar.resultant(gbar)) % p
        result = (0,scale*slope*int(gx(alpha)) % p,
                  scale*(slope*int(ge(alpha))-int(gp(alpha))*int(fe(alpha))) % p)
    else:
        raise ValueError('this evaluator requires at most one common root')
    if stats is not None:
        stats['resultant_calls'] += 1
        stats['common_root_degrees'].append(degree)
    return result


def new_stats():
    return dict(polynomial_jet_products=0,resultant_calls=0,extended_gcd_calls=0,
                common_root_degrees=[])


class KernelNormJet:
    def __init__(self,curve,baby_width=None,deadline=None):
        from flint import fmpz_mod_poly_ctx
        started = time.perf_counter()
        self.curve,self.deadline = curve,deadline
        self.ready = False
        self.arithmetic = Arithmetic(curve)
        self.ctx = fmpz_mod_poly_ctx(curve.p)
        self.stats = new_stats()
        self.roots = (curve.order-1)//2
        self.u,self.v,self.w = index_shape(self.roots,baby_width)
        self.giants,self.babies,self.tail = [],[],[]
        try:
            self.check_budget()
            validate_curve_domain(curve,self.arithmetic)
            self.check_budget()
            # H=[1/2 mod r]G, but its invariant tangent is 1/2 mod p.
            # Thus 2H_epsilon=G_epsilon. Reducing the tangent modulo r here
            # would silently change the generator family.
            H = self.arithmetic.mul((curve.order+1)//2,curve.generator)
            if self.u:
                first = self.arithmetic.add(H,self.arithmetic.mul(self.v,curve.generator))
                step = self.arithmetic.mul(2*self.v,curve.generator)
                self.giants = self.progression(first,step,2*self.v+1,4*self.v,self.u)
                self.babies = self.progression(H,curve.generator,1,2,self.v)
            if self.w:
                first = self.arithmetic.mul(2*self.u*self.v+1,curve.generator)
                self.tail = self.progression(first,curve.generator,4*self.u*self.v+2,2,self.w)
            zero = self.ctx([])
            f,_,fe = self.product([(self.ctx([-P[0],1]),zero,self.ctx([-n*P[1]]))
                                  for n,P in self.giants],self.stats)
            self.membership,self.membership_epsilon = f,fe
            if self.giants:
                j,_,je = self.product([(self.ctx([-P[0],1]),zero,self.ctx([-n*P[1]]))
                                       for n,P in self.babies],self.stats)
                base,_,linear = resultant_jet(f,fe,j,zero,je,curve.p,self.stats)
                if not base:
                    raise AssertionError('the index-system denominator must be a unit')
                self.denominator = base*base % curve.p
                self.denominator_epsilon = 2*base*linear % curve.p
            else:
                self.denominator,self.denominator_epsilon = 1,0
            self.check_budget()
            self.ready = True
        except BudgetExpired:
            pass
        self.setup_seconds = time.perf_counter()-started

    def check_budget(self):
        if self.deadline is not None and time.perf_counter()>=self.deadline:
            raise BudgetExpired()

    def progression(self,first,step,label,label_step,count):
        records,point = [],first
        seen = set()
        for index in range(count):
            self.check_budget()
            if point is None or point[0] in seen:
                raise AssertionError('invalid or repeated index-system point')
            seen.add(point[0])
            records.append((label+index*label_step,point))
            if index+1<count:
                point = self.arithmetic.add(point,step)
        return records

    def product(self,factors,stats):
        while len(factors)>1:
            level = []
            for index in range(0,len(factors),2):
                self.check_budget()
                if index+1<len(factors):
                    level.append(multiply_jets(factors[index],factors[index+1]))
                    stats['polynomial_jet_products'] += 1
                else:
                    level.append(factors[index])
            factors = level
        return factors[0] if factors else (self.ctx([1]),self.ctx([]),self.ctx([]))

    def metadata(self):
        return dict(polynomial_roots=self.roots,giant_records=len(self.giants),
                    baby_records=len(self.babies),tail_records=len(self.tail),
                    index_records=len(self.giants)+len(self.babies)+len(self.tail),
                    membership_degree=self.membership.degree() if self.ready else None,
                    setup_seconds=self.setup_seconds,setup_complete=self.ready,
                    setup_group_additions=self.arithmetic.total_group_additions(),
                    setup_polynomials=dict(self.stats),
                    budget_kind='cooperative; native operations are not interrupted')

    def evaluate(self,X):
        """Evaluate at any field abscissa, including nonroots and degree drops."""
        if type(X) is not int:
            raise ValueError('an integer field coordinate is required')
        if not self.ready:
            raise BudgetExpired()
        started = time.perf_counter()
        self.check_budget()
        p,a,b = self.curve.p,self.curve.a,self.curve.b
        X %= p
        stats,factors = new_stats(),[]
        for n,P in self.babies:
            self.check_budget()
            y,ydot = P[0],n*P[1] % p
            gx = [2*y*(y*X-a)-4*b,-2*y*(y+2*X)-2*a,2*(X-y)]
            gy = [2*X*(y*X-a)-4*b,-2*X*(2*y+X)-2*a,2*(y-X)]
            factors.append((self.ctx(quadratic_coefficients(self.curve,y,X)),
                            self.ctx(gx),self.ctx([ydot*c for c in gy])))
        norm,norm_x,norm_e = self.product(factors,stats)
        if self.giants:
            result = resultant_jet(self.membership,self.membership_epsilon,
                                   norm,norm_x,norm_e,p,stats)
        else:
            result = 1,0,0
        self.check_budget()
        tail = 1,0,0
        for n,P in self.tail:
            self.check_budget()
            tail = tuple(c % p for c in multiply_jets(tail,((X-P[0]) % p,1,-n*P[1] % p)))
        result = multiply_jets(result,tail)
        inverse = pow(self.denominator,-1,p)
        value = result[0]*inverse % p
        dx = result[1]*inverse % p
        de = (result[2]-value*self.denominator_epsilon)*inverse % p
        self.check_budget()
        return dict(value=value,x_derivative=dx,generator_derivative=de,labels='half',
                    norm_degree=norm.degree(),query_polynomials=stats,
                    query_seconds=time.perf_counter()-started,
                    cost_scope='Exact fixed-curve half-label jet; explicit square-root index records.')


def solve_kernel_norm_jet(curve,target,baby_width=None,max_seconds=None):
    if max_seconds is not None and (type(max_seconds) not in (int,float) or
                                    not isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('positive finite time budget required')
    started = time.perf_counter()
    deadline = None if max_seconds is None else started+max_seconds
    engine = KernelNormJet(curve,baby_width,deadline)
    report = dict(engine.metadata(),status='unknown',certificate=None,jet=None,reason='budget_exhausted')
    try:
        engine.check_budget()
        if not engine.ready:
            raise BudgetExpired()
        arithmetic = Arithmetic(curve)
        if target is None or not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('finite subgroup target required')
        report['target_validation_group_additions'] = arithmetic.total_group_additions()
        report['jet'] = engine.evaluate(target[0])
        recovered = recover_from_supplied_jet(curve,target,report['jet'])
        engine.check_budget()
        report.update(recovered,status='recovered',reason='')
        report['conditional_on'] = 'The specified jet was computed in this run; every setup cost is included.'
    except BudgetExpired:
        pass
    report['seconds'] = time.perf_counter()-started
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--baby-width',type=int)
    parser.add_argument('--search-ms',type=int,default=2000)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = solve_kernel_norm_jet(curve,target,args.baby_width,args.search_ms/1000)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
