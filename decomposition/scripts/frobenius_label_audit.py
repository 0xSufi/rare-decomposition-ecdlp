#!/usr/bin/env python3
"""Exact scalar labels from a charged Frobenius trace functional.

This diagnostic constructs the entire r by r orbit matrix. Its query has
no orbit scan, but setup and explicit field storage preclude a cheap oracle.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from lang_fiber_oracle import LangFiber,new_stats
from relation_oracle import Arithmetic,Curve,read_instance,verify_certificate
from toy_experiment import mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
SOURCE_URL = 'https://www.math.u-bordeaux.fr/~jcouveig/publi/ellbasisrev.pdf'
SOURCE_SHA256 = '56db33adae92ad142679a6db35144aceb3c62dc74bfcfd060fc667afc3848979'


def label_rank_formula(p,r,centered=False):
    """Rank of ((j-i mod r) mod p), for odd primes p,r."""
    if r==p:
        return 2
    if centered:
        return r-1
    return r-int((r-1) % p==0)


def interval_rank_formula(p,r,length):
    """Rank of a nonempty proper cyclic interval's indicator, for prime r."""
    if type(length) is not int or not 0<length<r:
        raise ValueError('a nonempty proper cyclic interval is required')
    return r-int(length % p==0)


class FrobeniusLabels:
    def __init__(self,curve,max_degree=541,offset=0):
        if type(max_degree) is not int or max_degree<1:
            raise ValueError('a positive integer degree limit is required')
        if curve.order>max_degree or curve.p>=2**64:
            raise ValueError('explicit field or word-modulus backend limit exceeded')
        if type(offset) is not int:
            raise ValueError('an integer seed offset is required')
        from flint import nmod_mat
        started = time.perf_counter()
        self.curve,self.offset = curve,offset % curve.p
        self.field = LangFiber(curve,max_field_degree=max_degree)
        self.ready = False
        self.functional = self.weight = None
        self.setup_frobenius_steps = 0
        r,p = curve.order,curve.p
        current = self.field.base[0]+self.offset
        rows = []
        for _ in range(r):
            rows.append([int(current[j]) for j in range(r)])
            current = current.powmod(p,self.field.modulus)
            self.setup_frobenius_steps += 1
        if current!=self.field.base[0]+self.offset:
            raise AssertionError('the Frobenius orbit did not close')
        matrix = nmod_mat(rows,p)
        self.orbit_rank = matrix.rank()
        if self.orbit_rank==r:
            values = nmod_mat([[i % p] for i in range(r)],p)
            solution = matrix.solve(values)
            if matrix*solution!=values:
                raise AssertionError('the scalar-label linear system failed')
            self.functional = [int(solution[i,0]) for i in range(r)]
            # If L is monic, Tr(h)=coeff_(r-1)(h L' mod L). Convert the
            # power-basis functional into a trace weight using its dual basis.
            L = self.field.modulus
            product = self.field.ctx(list(reversed(self.functional)))*L
            numerator = self.field.ctx([int(product[r+j]) for j in range(r)])
            self.weight = numerator*L.derivative().inverse_mod(L) % L
            self.ready = True
        self.setup_seconds = time.perf_counter()-started

    def trace(self,value):
        L = self.field.modulus
        return int((value*L.derivative() % L)[self.curve.order-1])

    def metadata(self):
        r = self.curve.order
        return dict(setup_complete=self.ready,extension_degree=r,orbit_rank=self.orbit_rank,
                    orbit_matrix_entries=r*r,orbit_coefficient_visits=r*r,
                    setup_frobenius_steps=self.setup_frobenius_steps,
                    modulus_coefficient_slots=r+1,seed_offset=self.offset,
                    functional_coefficients=r if self.functional is not None else 0,
                    trace_weight_slots=self.weight.degree()+1 if self.weight is not None else 0,
                    setup_seconds=self.setup_seconds,
                    cost_scope='Fresh Lang field, all r Frobenius conjugates, dense r by r '
                               'linear system, trace weight, target evaluation, and certificate checks. '
                               'Matrix entries exclude native solver workspace and Python/native copies.')

    def query(self,target):
        started = time.perf_counter()
        arithmetic = Arithmetic(self.curve)
        if not self.curve.contains(target) or arithmetic.mul(self.curve.order,target) is not None:
            raise ValueError('target must belong to the stated subgroup')
        report = dict(self.metadata(),status='unknown',reason='seed_not_normal',certificate=None,
                      scalar_candidates=[],label_residue=None,query_frobenius_steps=0,
                      query_coefficient_visits=0)
        if self.ready:
            translated = self.field.translate(self.field.base,target,new_stats())[0]+self.offset
            residue = self.trace(self.weight*translated % self.field.modulus)
            # This check uses the independently stored coordinate functional.
            if residue!=sum(c*int(translated[j]) for j,c in enumerate(self.functional)) % self.curve.p:
                raise AssertionError('trace weight disagrees with its power-basis functional')
            candidates = list(range(residue,self.curve.order,self.curve.p))
            report.update(label_residue=residue,scalar_candidates=candidates,
                          query_coefficient_visits=self.curve.order)
            for scalar in candidates:
                if arithmetic.mul(scalar,self.curve.generator)==target:
                    certificate = dict(columns=[],U=-scalar % self.curve.order,V=1,scalar=scalar,
                                       terms=[dict(weight=1,u=-scalar % self.curve.order,v=1,row=[])])
                    verify_certificate(self.curve,target,certificate,arithmetic)
                    report.update(status='recovered',reason='',certificate=certificate)
                    break
            else:
                raise AssertionError('the exact label residue produced no valid scalar')
        report.update(query_seconds=time.perf_counter()-started,
                      query_group_additions=arithmetic.total_group_additions())
        return report


def recover_with_labels(curve,target,max_degree=541):
    if type(max_degree) is not int or max_degree<1:
        raise ValueError('a positive integer degree limit is required')
    started = time.perf_counter()
    if curve.order>max_degree or curve.p>=2**64:
        return dict(status='unknown',reason='explicit_representation_limit',certificate=None,
                    required_extension_degree=curve.order,required_matrix_entries=curve.order**2,
                    max_degree=max_degree,seconds=time.perf_counter()-started)
    report = FrobeniusLabels(curve,max_degree).query(target)
    report.update(seconds=time.perf_counter()-started,max_degree=max_degree)
    return report


def small_audit(curve):
    from flint import nmod_mat
    r,p = curve.order,curve.p
    engine = FrobeniusLabels(curve)
    assert engine.ready
    matrix = nmod_mat([[(j-i) % r % p for j in range(r)] for i in range(r)],p)
    rank = matrix.rank()
    assert rank==label_rank_formula(p,r)
    centered = [(k if k<=(r-1)//2 else k-r) % p for k in range(r)]
    centered_rank = nmod_mat([[centered[(j-i) % r] for j in range(r)] for i in range(r)],p).rank()
    assert centered_rank==label_rank_formula(p,r,centered=True)
    half_rank = nmod_mat([[int((j-i) % r<(r-1)//2) for j in range(r)] for i in range(r)],p).rank()
    assert half_rank==interval_rank_formula(p,r,(r-1)//2)
    rows = []
    for k in range(r):
        target = mul(k,curve.generator,p,curve.a)
        result = engine.query(target)
        assert result['status']=='recovered' and result['certificate']['scalar']==k
        rows.append(dict(reference_scalar=k,target=target,result=result))
    current = engine.weight
    weight_rows = []
    for _ in range(r):
        weight_rows.append([int(current[j]) for j in range(r)])
        current = current.powmod(p,engine.field.modulus)
    weight_rank = nmod_mat(weight_rows,p).rank()
    assert weight_rank==rank
    return dict(curve=asdict(curve),label_matrix_rank=rank,centered_label_matrix_rank=centered_rank,
                half_interval_matrix_rank=half_rank,
                trace_weight_orbit_rank=weight_rank,
                functional=engine.functional,trace_weight=[int(c) for c in engine.weight],
                metadata=engine.metadata(),rows=rows,
                timing_scope='One setup reused only for the exhaustive correctness diagnostic.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/frobenius_label_audit.json'))
    args = parser.parse_args()
    censuses = [small_audit(c) for c in SMALL+(Curve(7,0,5,7,(3,2)),)]
    fixtures = Path('data/interval_norm_instances.json')
    public,last_success = [],None
    for instance in json.loads(fixtures.read_text()):
        curve,target = read_instance(instance)
        result = recover_with_labels(curve,target)
        public.append(dict(instance=instance,result=result))
        if result['status']=='recovered':
            last_success = dict(result,curve=instance['curve'],target=target)
        print(f"r={curve.order}: {result['status']} {result['reason']}, "
              f"{result['seconds']:.3f}s",flush=True)
    source = Path('build/sources/couveignes-lercier-elliptic-periods.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from the inspected copy')
    report = dict(audit_complete=True,status='exact_labels_with_charged_dense_setup',
                  censuses=censuses,public_trials=public,
                  fixtures_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Introduction and Sections 4.3.3--4.3.4: Frobenius shifts and '
                                    'degree-sized vector arithmetic in elliptic normal bases. '
                                    'The scalar-label rank proof and diagnostic are supplied here.'),
                  conclusion='The unsigned scalar-label circulant has full rank r in the nonanomalous '
                             'cofactor-one domain; centered labels have rank r-1, and the proper '
                             'half-interval indicator has rank r. A trace correlation '
                             'giving the unsigned labels '
                             'therefore requires normal Frobenius orbits for both factors. The '
                             'implementation constructs an r by r matrix and an explicit degree-r '
                             'field; its query returns a checked relation with at most two scalar '
                             'candidates but is not a below-square-root total-work oracle. The rank '
                             'statement is not a general arithmetic-circuit lower bound.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if last_success is not None:
        args.output.with_name('frobenius_label_certificate.json').write_text(json.dumps(last_success,indent=2)+'\n')
    print(f"Verified {sum(len(c['rows']) for c in censuses)} exhaustive label extractions.",flush=True)


if __name__=='__main__':
    main()
