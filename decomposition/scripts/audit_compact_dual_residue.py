#!/usr/bin/env python3
"""Audit compact kernel/residue circuits and matrix-free trace-dual recovery."""

import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path

from compact_dual_residue import (SOURCE_SHA256,SOURCE_URL,ResidueIntervalTrace,
                                  describe_kernel,kernel_constants,solve)
from compact_interval_trace import CompactIntervalTrace
from frobenius_label_audit import SMALL
from relation_oracle import Curve,read_instance
from toy_experiment import mul


def explicit_kernel(curve,ctx):
    X,H = ctx([0,1]),ctx(1)
    for i in range(1,(curve.order+1)//2):
        H *= X-mul(i,curve.generator,curve.p,curve.a)[0]
    return H


def census(curve,all_lengths=True):
    engine = ResidueIntervalTrace(curve)
    dense = CompactIntervalTrace(curve)
    field,L = engine.field,engine.field.modulus
    H = explicit_kernel(curve,field.ctx)
    if engine.kernel!=H % L or engine.dual!=dense.dual:
        raise AssertionError('the compact kernel or integrated dual is incorrect')
    if engine.residue!=(dense.dual.powmod(curve.p,L)-dense.dual) % L:
        raise AssertionError('the residue does not give the dual difference')
    constants = []
    if all_lengths:
        for k in range(1,curve.order):
            Q = mul(k,curve.generator,curve.p,curve.a)
            C = kernel_constants(replace(curve,generator=Q))['C']
            actual = 2*Q[1]*int(H.derivative()(Q[0])) % curve.p
            if C!=actual:
                raise AssertionError('division jets do not match the explicit kernel derivative')
            constants.append(dict(target=Q,C=C))
    intervals = []
    lengths = range(curve.order+1) if all_lengths else [(curve.order-1)//2]
    for length in lengths:
        bits = []
        for k in range(curve.order):
            Q = mul(k,curve.generator,curve.p,curve.a)
            bit = engine.bit(Q,length)
            if bit!=int(k<length):
                raise AssertionError('incorrect interval bit')
            bits.append(bit)
        intervals.append(dict(length=length,bits=bits))
    recoveries = []
    if all_lengths:
        for k in range(curve.order):
            Q = mul(k,curve.generator,curve.p,curve.a)
            result = engine.query(Q)
            if result['status']!='recovered' or result['certificate']['scalar']!=k:
                raise AssertionError('incorrect scalar recovery')
            recoveries.append(dict(reference_scalar=k,target=Q,result=result))
    return dict(curve=asdict(curve),metadata=engine.metadata(),
                kernel_value=[int(c) for c in engine.kernel],
                residue=[int(c) for c in engine.residue],dual=[int(c) for c in engine.dual],
                independent_dense_dual_matched=True,independent_kernel_product_matched=True,
                derivative_constants=constants,intervals=intervals,recoveries=recoveries,
                membership_checks=curve.order*len(intervals),
                scope='The dense solve and subgroup product are independent diagnostic checks. '
                      'They are not called by the public residue-based recovery. This census '
                      'reuses one setup; every public trial below constructs a fresh setup.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/compact_dual_residue_audit.json'))
    args = parser.parse_args()
    cases = SMALL+(Curve(19,2,10,17,(3,9)),)
    censuses = [census(curve) for curve in cases]
    fixtures = Path('data/interval_norm_instances.json')
    instances = json.loads(fixtures.read_text())
    larger,_ = read_instance(instances[0])
    larger_census = census(larger,all_lengths=False)
    public,last = [],None
    for instance in instances:
        curve,target = read_instance(instance)
        description = describe_kernel(curve)
        result = solve(curve,target)
        public.append(dict(instance=instance,kernel_description=description,result=result))
        if result['status']=='recovered':
            last = dict(result,curve=instance['curve'],target=target)
        print(f'r={curve.order}: {result["status"]} in {result["seconds"]:.4f}s',flush=True)
    source = Path('build/sources/stange-isogeny-division-v3.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('the inspected isogeny-division source has changed')
    report = dict(audit_complete=True,censuses=censuses,larger_census=larger_census,
                  public_trials=public,
                  implementation_sha256=hashlib.sha256(Path('scripts/compact_dual_residue.py').read_bytes()).hexdigest(),
                  audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Isogeny division functions: normalization, Theorem 3.3 '
                                    'chain rule, and Theorem 5.1 relation to x. The source '
                                    'uses the opposite sign for even classical indices. '
                                    'The kernel constants, Lang evaluation, and residue '
                                    'integration here are derived and checked separately; '
                                    'the nondegenerate specialization theorem is not used.'),
                  conclusion='A logarithmic field-operation circuit computes the full kernel '
                             'value on the Lang fiber and the Frobenius difference of the '
                             'trace dual. Streaming additive integration removes the dense '
                             'matrix and yields verified recovery. It still visits r '
                             'conjugates and performs degree-r arithmetic; this does not '
                             'meet the below-square-root total-work goal.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if last:
        args.output.with_name('compact_dual_residue_certificate.json').write_text(json.dumps(last,indent=2)+'\n')
    print('Verified',sum(c['membership_checks'] for c in censuses)+larger_census['membership_checks'],
          'interval bits and',sum(len(c['recoveries']) for c in censuses)
          +sum(t['result']['status']=='recovered' for t in public),'point-checked recoveries.',flush=True)


if __name__=='__main__':
    main()
