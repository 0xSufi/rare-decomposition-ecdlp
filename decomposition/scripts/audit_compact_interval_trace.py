#!/usr/bin/env python3
"""Check compact normal-basis interval weights and charge their dual traces."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from compact_interval_trace import (CompactIntervalTrace,describe_interval,evaluate_recipe,
                                    interval_recipe,recipe_polynomials,solve)
from frobenius_label_audit import SMALL,SOURCE_URL,SOURCE_SHA256
from relation_oracle import Arithmetic,Curve,read_instance
from toy_experiment import mul
from trace_weight_degree import certify_weight,pole_degree


def census(curve,all_lengths=True):
    from flint import nmod_mat
    engine = CompactIntervalTrace(curve)
    field,L = engine.field,engine.field.modulus
    r,p = curve.order,curve.p
    lengths = list(range(r+1)) if all_lengths else [(r-1)//2]
    partials = [field.ctx(0)]
    current = engine.seed
    for _ in range(r):
        partials.append((partials[-1]+current) % L)
        current = current.powmod(p,L)
    intervals = []
    for length in lengths:
        recipe = interval_recipe(curve,length,engine.normalization,Arithmetic(curve))
        actual = evaluate_recipe(field,recipe)
        if actual!=partials[length]:
            raise AssertionError('compact recipe disagrees with the explicit partial orbit sum')
        numerator,denominator = recipe_polynomials(curve,recipe)
        degree = pole_degree(curve,numerator,denominator)[0]
        if degree!=recipe['expected_pole_degree']:
            raise AssertionError('the compact recipe has an unexpected rational-map degree')
        bits = []
        for k in range(r):
            Q = mul(k,curve.generator,p,curve.a)
            bit = engine.bit(Q,length)
            if bit!=int(k<length):
                raise AssertionError('a trace-dual interval bit is wrong')
            bits.append(bit)
        intervals.append(dict(length=length,recipe=recipe,pole_degree=degree,bits=bits))
    values,current = [],evaluate_recipe(field,engine.half_recipe)
    for _ in range(r):
        values.append([int(current[j]) for j in range(r)])
        current = current.powmod(p,L)
    half_rank = nmod_mat(values,p).rank()
    if half_rank!=r:
        raise AssertionError('the half-interval orbit must have full rank')
    recoveries = []
    if all_lengths:
        for k in range(r):
            Q = mul(k,curve.generator,p,curve.a)
            result = engine.query(Q)
            if result['status']!='recovered' or result['certificate']['scalar']!=k:
                raise AssertionError('half-bit recovery failed')
            recoveries.append(dict(reference_scalar=k,target=Q,result=result))
    return dict(curve=asdict(curve),metadata=engine.metadata(),
                intervals=intervals,membership_checks=r*len(lengths),recoveries=recoveries,
                half_weight_orbit_rank=half_rank,dual_weight=[int(c) for c in engine.dual],
                dual_degree_certificate=certify_weight(field,engine.dual),
                scope='A single setup is reused only for this correctness census. '
                      'Reference scalar multiplication supplies expected answers, never oracle inputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/compact_interval_trace_audit.json'))
    args = parser.parse_args()
    censuses = [census(c) for c in SMALL+(Curve(7,0,5,7,(3,2)),)]
    fixtures = Path('data/interval_norm_instances.json')
    instances = json.loads(fixtures.read_text())
    larger,_ = read_instance(instances[0])
    larger_census = census(larger,all_lengths=False)
    public,last = [],None
    for instance in instances:
        curve,target = read_instance(instance)
        recipe = describe_interval(curve,(curve.order-1)//2)
        result = solve(curve,target)
        public.append(dict(instance=instance,compact_weight=recipe,result=result))
        if result['status']=='recovered':
            last = dict(result,curve=instance['curve'],target=target)
        print(f'r={curve.order}: recipe {recipe["miller_steps"]} Miller steps; '
              f'recovery {result["status"]} in {result["seconds"]:.4f}s',flush=True)
    source = Path('build/sources/couveignes-lercier-elliptic-periods.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('normal-basis source differs from the inspected copy')
    report = dict(audit_complete=True,censuses=censuses,larger_census=larger_census,
                  public_trials=public,
                  implementation_sha256=hashlib.sha256(Path('scripts/compact_interval_trace.py').read_bytes()).hexdigest(),
                  audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Section 4.1, Lemmas 4 and 5: normalized simple-pole normal basis. '
                                    'The finite-sum Miller-coefficient recipe and bit reduction are '
                                    'derived and checked here.'),
                  conclusion='The interval weight has a degree-two, logarithmic-size description '
                             'in a suitable normal basis, even though its Frobenius orbit has full '
                             'rank. Exact half-bit recovery is verified, but the implementation '
                             'still constructs a dense trace-dual functional and performs degree-r '
                             'field arithmetic. This does not supply a below-square-root oracle.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if last:
        args.output.with_name('compact_interval_trace_certificate.json').write_text(json.dumps(last,indent=2)+'\n')
    print('Verified',sum(c['membership_checks'] for c in censuses)+larger_census['membership_checks'],
          'interval bits and',sum(len(c['recoveries']) for c in censuses)+sum(x['result']['status']=='recovered' for x in public),
          'point-checked recoveries.',flush=True)


if __name__=='__main__':
    main()
