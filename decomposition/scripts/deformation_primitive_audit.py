#!/usr/bin/env python3
"""Audit torsion-preserving derivatives and a short primitive of the seed.

The public normalization uses the unit exponent p*(p-1) of the dual-number
ring. Lang-field probes charge their full degree-r representation and test
only the explicitly listed numerator/denominator spaces. No recovery oracle
or general circuit lower bound is claimed.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import gcd
from pathlib import Path
import time
from types import SimpleNamespace

from compact_dual_residue import ResidueIntervalTrace,residue_circuit
from compact_interval_trace import CompactIntervalTrace,evaluate_recipe,interval_recipe
from eds_public_audit import DivisionValues,SOURCE_SHA256,perfect_value
from frobenius_label_audit import SMALL
from kernel_jet_audit import Dual
from miller_correlation import first_coefficient
from relation_oracle import Arithmetic,Curve,read_instance
from torsion_lift_audit import TorsionLift,encode_point,known_multiple
from trace_weight_circuit_audit import rational_fit
from trace_weight_degree import at_lang,rr_basis


class BiJet:
    """K[e,d]/(e^2,d^2), in the order 1,e,d,e*d; K is explicit."""
    def __init__(self,field,coefficients):
        if len(coefficients)!=4:
            raise ValueError('four coefficients required')
        self.field = field
        self.c = tuple(field.ctx(x) % field.modulus for x in coefficients)

    def coerce(self,other):
        if isinstance(other,BiJet):
            if other.field is not self.field:
                raise ValueError('different coefficient fields')
            return other
        return BiJet(self.field,(other,0,0,0))

    def __eq__(self,other):
        return self.c==self.coerce(other).c

    def __bool__(self):
        return any(self.c)

    def __add__(self,other):
        other = self.coerce(other)
        return BiJet(self.field,[a+b for a,b in zip(self.c,other.c)])

    __radd__ = __add__

    def __neg__(self):
        return BiJet(self.field,[-a for a in self.c])

    def __sub__(self,other):
        return self+-self.coerce(other)

    def __rsub__(self,other):
        return self.coerce(other)+-self

    def __mul__(self,other):
        other = self.coerce(other)
        a,b,c,d = self.c
        A,B,C,D = other.c
        return BiJet(self.field,(a*A,a*B+b*A,a*C+c*A,a*D+b*C+c*B+d*A))

    __rmul__ = __mul__

    def __mod__(self,modulus):
        if modulus!=self.field.modulus:
            raise ValueError('matching modulus required')
        return self

    def __pow__(self,n,modulus=None):
        if type(n) is not int or (modulus is not None and modulus!=self.field.modulus):
            raise ValueError('integer exponent and matching modulus required')
        if n<0:
            a,b,c,d = self.c
            if not a:
                raise ZeroDivisionError('a jet with zero constant term is not a unit')
            z = a.inverse_mod(self.field.modulus)
            return BiJet(self.field,(z,-b*z*z,-c*z*z,2*b*c*z**3-d*z*z))**(-n)
        result,base = self.coerce(1),self
        while n:
            if n & 1:
                result = result*base
            n //= 2
            if n:
                base = base*base
        return result

    def __truediv__(self,other):
        return self*self.coerce(other)**-1

    def __rtruediv__(self,other):
        return self.coerce(other)*self**-1


def lifted_perfect_value(engine,point):
    """Normalize a checked r-torsion lift using the dual ring's unit exponent."""
    p,r = engine.curve.p,engine.curve.order
    if r<5 or gcd(r,p*(p-1))!=1:
        raise ValueError('requires r >= 5 and gcd(r,p*(p-1))=1')
    if point is None:
        return Dual(0,0,p),dict(unit_exponent=p*(p-1),division_recurrence_nodes=0)
    values = DivisionValues(engine.deformed,point)
    if values.value(r)!=0:
        raise ValueError('the lifted point must remain r-torsion')
    M = p*(p-1)
    ratio = values.value(M)/values.value(M+r)
    value = ratio**pow(r*r,-1,M)
    return value,dict(unit_exponent=M,root_exponent=pow(r*r,-1,M),
                      division_recurrence_nodes=values.steps)


def describe_modular_jet(curve,target,a1,b1):
    """Public-input base-field computation; no scalar labels or Lang field."""
    started = time.perf_counter()
    engine = TorsionLift(curve,a1,b1)
    lifted,lift_stats = engine.lift(target)
    if lifted is None:
        raise ValueError('a finite target is required for a logarithmic derivative')
    value,stats = lifted_perfect_value(engine,lifted)
    return dict(status='modular_jet_evaluated',certificate=None,
                direction=[engine.a_linear,engine.b_linear],lifted_point=encode_point(lifted),
                value=value.value,derivative=value.linear,
                logarithmic_derivative=value.linear*pow(value.value,-1,curve.p) % curve.p,
                lift=lift_stats,normalization=stats,seconds=time.perf_counter()-started,
                cost_scope='Fresh curve/target validation, torsion lift, and known-index '
                           'division recurrences. No extension field or unknown-index value. '
                           'Arithmetic is logarithmic on validated inputs; primality validation '
                           'in this prototype uses trial division.')


def torsion_log_jet(field,order,a1,b1):
    """Return h=-d_e log(D psi_order)/order^2 and the torsion tangent."""
    curve,L = field.curve,field.modulus
    if type(order) is not int or order<5 or gcd(order,curve.p)!=1:
        raise ValueError('prime-to-characteristic torsion index >= 5 required')
    if any(type(v) is not int for v in (a1,b1)):
        raise ValueError('integer curve directions required')
    X,Y = field.base
    a,b = BiJet(field,(curve.a,a1,0,0)),BiJet(field,(curve.b,b1,0,0))
    adapter = SimpleNamespace(p=L,a=a,b=b,
        contains=lambda P:not(P[1]**2-P[0]**3-a*P[0]-b))
    forcing = (a1*X+b1)*(2*Y).inverse_mod(L) % L

    def point(v):
        xe = 2*Y*v % L
        ye = ((3*X*X+curve.a)*v+forcing) % L
        return (BiJet(field,(X,xe,2*Y,2*ye)),
                BiJet(field,(Y,ye,3*X*X+curve.a,6*X*xe+a1)))

    initial = DivisionValues(adapter,point(0))
    first = initial.value(order)
    if first.c[0] or not first.c[2]:
        raise ValueError('the point must be a simple root of the division polynomial')
    tangent = -first.c[1]*first.c[2].inverse_mod(L) % L
    corrected = DivisionValues(adapter,point(tangent))
    last = corrected.value(order)
    if last.c[0] or last.c[1]:
        raise AssertionError('torsion correction failed')
    h = -last.c[3]*(order*order*last.c[2]).inverse_mod(L) % L
    return h,tangent,dict(torsion_order=order,
                          division_recurrence_nodes=initial.steps+corrected.steps,
                          root_derivative=[int(c) for c in last.c[2]],
                          mixed_derivative=[int(c) for c in last.c[3]])


def primitive_features(engine):
    """Sixteen named seeds; all computations are in the explicit Lang field."""
    field = engine.field
    curve,L,ctx = field.curve,field.modulus,field.ctx
    X,Y = field.base
    _,rho,residue_stats = residue_circuit(field)
    seeds = [('one',ctx(1)),('rho',rho)]
    directions = []
    seed = evaluate_recipe(field,interval_recipe(curve,1,engine.normalization,Arithmetic(curve)))
    primitive_base = None
    for a1,b1,name in ((1,0,'a'),(0,1,'b')):
        h,v,jet_stats = torsion_log_jet(field,curve.order**2,a1,b1)
        lift = TorsionLift(curve,a1,b1)
        G,g_stats = lift.lift(curve.generator)
        adapter = SimpleNamespace(p=L,a=BiJet(field,(curve.a,a1,0,0)),
                                  b=BiJet(field,(curve.b,b1,0,0)))
        dx = 2*Y*v % L
        dy = ((3*X*X+curve.a)*v+(a1*X+b1)*(2*Y).inverse_mod(L)) % L
        R = BiJet(field,(X,dx,0,0)),BiJet(field,(Y,dy,0,0))
        negative_G = (BiJet(field,(G[0].value,G[0].linear,0,0)),
                      BiJet(field,(-G[1].value,-G[1].linear,0,0)))
        arithmetic = Arithmetic(adapter)
        point = arithmetic.add(R,negative_G)
        coefficient,endpoint,steps = first_coefficient(adapter,point,curve.order**2,arithmetic)
        if endpoint is not None:
            raise AssertionError('the order-r^2 Miller endpoint must be infinity')
        primitive = coefficient/(curve.order**2)
        cg,endpoint,_ = first_coefficient(lift.deformed,G,curve.order,Arithmetic(lift.deformed))
        if endpoint is not None:
            raise AssertionError('the lifted generator must be r-torsion')
        inverse = (X-curve.generator[0]).inverse_mod(L)
        dtheta = ((dy+G[1].linear)*inverse
                  -(Y+curve.generator[1])*(dx-G[0].linear)*inverse*inverse
                  +cg.linear*pow(curve.order,-1,curve.p)) % L
        # sigma fixes epsilon: apply p-power only to its coefficient in K.
        if (primitive.c[0].powmod(curve.p,L)-primitive.c[0]) % L!=(seed-pow(curve.order,-1,curve.p)) % L:
            raise AssertionError('the seed primitive identity failed')
        if (primitive.c[1].powmod(curve.p,L)-primitive.c[1]) % L!=dtheta:
            raise AssertionError('the differentiated primitive identity failed')
        if primitive_base is None:
            primitive_base = primitive.c[0]
            seeds.append(('miller_primitive',primitive_base))
        elif primitive_base!=primitive.c[0]:
            raise AssertionError('the base primitive cannot depend on deformation direction')
        seeds.extend([(name+'_phi_jet',h),(name+'_torsion_tangent',v),
                      (name+'_primitive_jet',primitive.c[1])])
        directions.append(dict(name=name,jet=jet_stats,generator_lift=g_stats,
                               miller_steps=sum(steps.values()),
                               theta_derivative=[int(c) for c in dtheta],
                               seed_identity_checked=True,derivative_identity_checked=True))
    seeds += [(name+'_times_residue',value*rho % L)
              for name,value in seeds if name not in ('one','rho')]
    return seeds,dict(directions=directions,residue=residue_stats,
                     grammar='Span over F_p of 1,rho,b,h_a,v_a,db_a,h_b,v_b,db_b, '
                             'and rho times the seven seeds other than 1,rho; multiply each '
                             'by the coordinate basis of L(d O). Numerator and denominator '
                             'both belong to this span. b=c_(r^2)(R-G)/r^2.')


def audit_lang(curve,bounds=(1,2,4,8)):
    started = time.perf_counter()
    engine = (CompactIntervalTrace(curve) if curve.order<=541 else
              ResidueIntervalTrace(curve,max_degree=2113))
    seeds,metadata = primitive_features(engine)
    field,L = engine.field,engine.field.modulus
    fits = []
    for d in bounds:
        if d>=curve.order:
            continue
        features = [(name+':'+str(i),value*at_lang(field,pair) % L)
                    for name,value in seeds for i,pair in enumerate(rr_basis(field.ctx,d))]
        fits.append(dict(coordinate_pole_bound=d,**rational_fit(field,engine.dual,features)))
    return dict(curve=asdict(curve),extension_degree=curve.order,
                modulus=[int(c) for c in L],dual=[int(c) for c in engine.dual],
                seeds=[dict(name=name,value=[int(c) for c in value]) for name,value in seeds],
                metadata=metadata,fits=fits,seconds=time.perf_counter()-started,
                dual_construction='dense' if curve.order<=541 else 'r_conjugate_integration',
                cost_scope='Full Lang field, dual construction, jets, and exact rank checks '
                           'are charged. A positive fit forced by dimension is not evidence '
                           'of a uniform short formula. Exclusions concern this finite family only.')


def normalization_census(curve,direction):
    a1,b1 = direction
    engine = TorsionLift(curve,a1,b1)
    G,_ = engine.lift(curve.generator)
    phi_G,_ = lifted_perfect_value(engine,G)
    values = DivisionValues(engine.deformed,G)
    naive_exponent = pow(curve.order**2,-1,curve.p-1)
    naive_G = (values.value(curve.p-1)/values.value(curve.p-1+curve.order))**naive_exponent
    rows = []
    arithmetic = Arithmetic(curve)
    for k in range(1,curve.order):
        point = arithmetic.mul(k,curve.generator)
        lifted,_ = engine.lift(point)
        if lifted!=known_multiple(engine.deformed,G,k):
            raise AssertionError('the independent torsion lift did not preserve the relation')
        phi,stats = lifted_perfect_value(engine,lifted)
        ordinary = values.value(k)
        if phi!=phi_G**(k*k)*ordinary or phi.value!=perfect_value(curve,point):
            raise AssertionError('the lifted normalization identity failed')
        local = DivisionValues(engine.deformed,lifted)
        naive = (local.value(curve.p-1)/local.value(curve.p-1+curve.order))**naive_exponent
        rows.append(dict(reference_scalar=k,target=point,value=phi.value,derivative=phi.linear,
                         logarithmic_derivative=phi.linear*pow(phi.value,-1,curve.p) % curve.p,
                         ordinary_value=ordinary.value if isinstance(ordinary,Dual) else ordinary,
                         ordinary_derivative=ordinary.linear if isinstance(ordinary,Dual) else 0,
                         naive_identity_holds=naive==naive_G**(k*k)*ordinary,
                         recurrence_nodes=stats['division_recurrence_nodes']))
    return dict(curve=asdict(curve),direction=[a1 % curve.p,b1 % curve.p],
                generator_value=phi_G.value,generator_derivative=phi_G.linear,
                unit_exponent=curve.p*(curve.p-1),rows=rows,
                naive_identity_failures=sum(not row['naive_identity_holds'] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/deformation_primitive_audit.json'))
    args = parser.parse_args()
    fixture = Path('data/interval_norm_instances.json')
    instances = json.loads(fixture.read_text())
    cases = SMALL+(Curve(19,2,10,17,(3,9)),)
    normalizations = [normalization_census(c,d) for c in cases
                      for d in ((0,0),(1,0),(0,1),(4*c.a,6*c.b))]
    public = []
    for instance in instances:
        curve,target = read_instance(instance)
        reports = [describe_modular_jet(curve,target,*d) for d in ((1,0),(0,1))]
        public.append(dict(instance=instance,directions=reports))
    lang = []
    public_curves = tuple(read_instance(instances[i])[0] for i in (0,2))
    for curve in cases+public_curves:
        result = audit_lang(curve)
        lang.append(result)
        print(f"r={curve.order}: "+', '.join(f"d={f['coordinate_pole_bound']} {f['status']} "
              f"rank={f['quotient_matrix_rank']}" for f in result['fits']),flush=True)
    source = Path('build/sources/lauter-stange-0803.0728.pdf')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('the normalization source differs from the pinned version')
    scripts = ('deformation_primitive_audit.py','eds_public_audit.py','torsion_lift_audit.py',
               'miller_correlation.py','compact_dual_residue.py','trace_weight_circuit_audit.py')
    report = dict(complete=True,status='valid_seed_primitive_not_trace_dual',certificate=None,
                  normalizations=normalizations,public=public,lang=lang,
                  source_url='https://arxiv.org/abs/0803.0728v2',source_sha256=SOURCE_SHA256,
                  fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  script_sha256={name:hashlib.sha256((Path('scripts')/name).read_bytes()).hexdigest()
                                 for name in scripts},
                  conclusion='The corrected dual-number normalization and short seed primitive '
                             'are exact. The specified deformation-circuit family does not contain '
                             'the trace dual on the larger tested fields. Neither this finite '
                             'exclusion nor short extension circuits settle the cheap-oracle goal.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
