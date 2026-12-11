#!/usr/bin/env python3
"""Construct the elliptic trace dual from a compact residue, without a matrix.

The kernel and residue circuits have logarithmically many field operations on
validated input. The implemented additive integration still visits r conjugates
in a degree-r extension. All of that work is charged; this is not a cheap oracle.
"""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from math import gcd
from pathlib import Path
import time
from types import SimpleNamespace

from compact_interval_trace import (evaluate_recipe,interval_recipe,
                                    recover_from_half_bits,seed_normalization)
from eds_public_audit import DivisionValues
from kernel_jet_audit import DualCurve,lift_point
from lang_fiber_oracle import LangFiber,new_stats
from relation_oracle import Arithmetic,read_instance
from s3_common import validate_curve_domain
from trace_weight_circuit_audit import normalized_miller


SOURCE_URL = 'https://arxiv.org/abs/2503.15428v3'
SOURCE_SHA256 = '3f03382637bcd0b625ed0c1c1c087456765adff7375245dded529063a4d1a296'


def kernel_constants(curve):
    """Known-index constants; the prime, cofactor-one curve is already checked."""
    p,r = curve.p,curve.order
    if r<5 or r==p or gcd(r,p-1)!=1:
        raise ValueError('requires r >= 5, r != p, and gcd(r,p-1)=1')
    jet = DivisionValues(DualCurve(curve),lift_point(curve,curve.generator))
    derivative = jet.value(r).linear
    C = pow(derivative*pow(r,-1,p) % p,pow(r,-1,p-1),p)
    if not C:
        raise AssertionError('the separable kernel root must be simple')
    trace = p+1-r
    nu = -pow(C,-1,p) % p
    values = DivisionValues(curve,curve.generator)
    B0 = pow(nu,1-trace,p)*values.value(2-trace) % p
    if not B0:
        raise AssertionError('the dual-isogeny value cannot vanish in this domain')
    u = pow(r,-1,p-1)
    v = (1-u*r)//(p-1)
    if u*r+v*(p-1)!=1:
        raise AssertionError('incorrect Bezout exponents')
    return dict(C=C,dual_isogeny_value=B0,nu=nu,frobenius_trace=trace,
                bezout_r=u,bezout_p_minus_one=v,
                division_derivative=derivative,jet_recurrence_nodes=jet.steps,
                scalar_recurrence_nodes=values.steps)


def describe_kernel(curve):
    """Extension-free description; does not return a scalar or membership bit."""
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    validate_curve_domain(curve,arithmetic)
    recipe = kernel_constants(curve)
    return dict(status='kernel_described',certificate=None,recipe=recipe,
                group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started,
                cost_scope='Validation and known-index base-field recurrences are charged. '
                           'No extension, target logarithm, or subgroup product is constructed.')


class LangDivisionValues:
    """The ordinary division recurrence over the explicit Lang field."""
    def __init__(self,field):
        self.field = field
        self.steps = 0
        curve,L,ctx = field.curve,field.modulus,field.ctx
        X,Y = field.base
        a,b = curve.a,curve.b
        self.initial = (ctx(0),ctx(1),2*Y % L,
                        (3*X**4+6*a*X*X+12*b*X-a*a) % L,
                        4*Y*(X**6+5*a*X**4+20*b*X**3-5*a*a*X*X
                             -4*a*b*X-8*b*b-a**3) % L)
        self.inverse_two_y = (2*Y).inverse_mod(L)
        self.value = lru_cache(maxsize=None)(self._value)

    def _value(self,n):
        if type(n) is not int:
            raise ValueError('division-polynomial indices must be integers')
        L = self.field.modulus
        if n<0:
            return -self.value(-n) % L
        if n<=4:
            return self.initial[n]
        self.steps += 1
        j = n//2
        if n % 2:
            return (self.value(j+2)*self.value(j).powmod(3,L)
                    -self.value(j-1)*self.value(j+1).powmod(3,L)) % L
        return (self.value(j)*self.inverse_two_y
                *(self.value(j+2)*self.value(j-1).powmod(2,L)
                  -self.value(j-2)*self.value(j+1).powmod(2,L))) % L


def signed_power(value,exponent,modulus):
    if exponent<0:
        value,exponent = value.inverse_mod(modulus),-exponent
    return value.powmod(exponent,modulus)


def residue_circuit(field,recipe=None):
    """Return H(x(R)) and a_theta*(sigma(xi)-xi), using short field circuits."""
    curve,L,ctx = field.curve,field.modulus,field.ctx
    recipe = kernel_constants(curve) if recipe is None else recipe
    r,p = curve.order,curve.p
    values = LangDivisionValues(field)
    psi_r = values.value(r)
    opposite = replace(curve,generator=Arithmetic(curve).neg(curve.generator))
    wrapper = SimpleNamespace(curve=opposite,modulus=L,ctx=ctx,base=field.base)
    miller,miller_steps = normalized_miller(wrapper,r)
    A = recipe['C']*miller.inverse_mod(L) % L
    B = psi_r*pow(recipe['dual_isogeny_value'],-1,p) % L
    H = (signed_power(B,recipe['bezout_r'],L)
         *signed_power(A,recipe['bezout_p_minus_one'],L)) % L
    rho = -H*H*values.value(r-1)*psi_r.inverse_mod(L) % L
    return H,rho,dict(recipe=recipe,extension_recurrence_nodes=values.steps,
                      cached_division_values=values.value.cache_info().currsize,
                      miller_steps=miller_steps,
                      bezout_power_bits=sum(abs(recipe[key]).bit_length()
                                           for key in ('bezout_r','bezout_p_minus_one')))


def integrate_residue(field,residue,scale=1):
    """Charged additive integration, streaming all r Frobenius conjugates."""
    curve,L,ctx = field.curve,field.modulus,field.ctx
    p,r = curve.p,curve.order
    if r % p==0 or scale % p==0:
        raise ValueError('the order and seed scale must be invertible')
    current,total,weighted = residue % L,ctx(0),ctx(0)
    for j in range(r):
        total += current
        weighted += (j % p)*current
        current = current.powmod(p,L)
    if current!=residue % L or total:
        raise ValueError('the supplied residue must have trace zero')
    dual = (1+weighted*pow(scale,-1,p))*pow(r,-1,p) % L
    if (dual.powmod(p,L)-dual) % L!=residue*pow(scale,-1,p) % L:
        raise AssertionError('additive integration failed')
    if int((dual*L.derivative() % L)[r-1])!=1:
        raise AssertionError('trace-one normalization failed')
    return dual,dict(integration_frobenius_steps=r,integration_conjugates=r,
                     integration_check_frobenius_steps=1,
                     dense_matrix_entries=0,
                     integration_scope='The weighted sum streams r full degree-r field '
                                       'elements. No dense orbit matrix or linear solve is used.')


class ResidueIntervalTrace:
    def __init__(self,curve,max_degree=2113):
        if type(max_degree) is not int or max_degree<1:
            raise ValueError('a positive integer field-degree limit is required')
        if curve.order>max_degree:
            raise ValueError('explicit field-degree limit exceeded')
        started = time.perf_counter()
        self.curve = curve
        arithmetic = Arithmetic(curve)
        validate_curve_domain(curve,arithmetic)
        recipe = kernel_constants(curve)
        self.field = LangFiber(curve,max_field_degree=max_degree)
        self.normalization = seed_normalization(curve,arithmetic)
        self.half_recipe = interval_recipe(curve,(curve.order-1)//2,
                                           self.normalization,arithmetic)
        self.kernel,self.residue,self.circuit_stats = residue_circuit(self.field,recipe)
        self.dual,self.integration_stats = integrate_residue(
            self.field,self.residue,self.normalization['a'])
        self.query_count = 0
        self.setup_seconds = time.perf_counter()-started

    def trace(self,value):
        L = self.field.modulus
        return int((value*L.derivative() % L)[self.curve.order-1])

    def bit(self,target,length=None):
        if not self.curve.contains(target):
            raise ValueError('invalid curve point')
        recipe = self.half_recipe
        if length is not None:
            recipe = interval_recipe(self.curve,length,self.normalization,Arithmetic(self.curve))
        opposite = None if target is None else (target[0],-target[1] % self.curve.p)
        shifted = self.field.translate(self.field.base,opposite,new_stats())
        value = evaluate_recipe(self.field,recipe,shifted)
        bit = self.trace(self.dual*value % self.field.modulus)
        if bit not in (0,1):
            raise AssertionError('the trace-dual result must be a membership bit')
        self.query_count += 1
        return bit

    def metadata(self):
        return dict(extension_degree=self.curve.order,
                    modulus_coefficient_slots=self.curve.order+1,
                    circuit=self.circuit_stats,integration=self.integration_stats,
                    normalization=self.normalization,setup_seconds=self.setup_seconds,
                    cost_scope='Fresh curve validation, Lang field, compact residue circuit, '
                               'r-conjugate additive integration, and all degree-r trace '
                               'arithmetic are charged. The dense matrix is removed; total '
                               'work remains above the below-square-root target.')

    def query(self,target):
        before = self.query_count
        result = recover_from_half_bits(self.curve,target,self.bit)
        result.update(self.metadata(),query_seconds=result['seconds'],
                      trace_queries=self.query_count-before)
        return result


def solve(curve,target,max_degree=2113):
    if type(max_degree) is not int or max_degree<1:
        raise ValueError('a positive integer field-degree limit is required')
    started = time.perf_counter()
    if curve.order>max_degree:
        return dict(status='unknown',reason='explicit_representation_limit',certificate=None,
                    required_extension_degree=curve.order,max_degree=max_degree,
                    seconds=time.perf_counter()-started)
    if curve.order==curve.p or curve.order<5 or gcd(curve.order,curve.p-1)!=1:
        return dict(status='unknown',reason='unsupported_residue_domain',certificate=None,
                    seconds=time.perf_counter()-started)
    result = ResidueIntervalTrace(curve,max_degree).query(target)
    result.update(seconds=time.perf_counter()-started,max_degree=max_degree)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--max-degree',type=int,default=2113)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    curve,target = read_instance(instance)
    result = solve(curve,target,args.max_degree)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
