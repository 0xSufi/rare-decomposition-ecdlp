#!/usr/bin/env python3
"""Bounded public-character-guided halving; a heuristic, not a cheap bit oracle.

No reference scalar, ordinary unknown-index residue, or labelled point table
enters this search. The character ranks the two branches but excludes neither.
"""

import argparse
from dataclasses import asdict
import heapq
import hashlib
import json
from pathlib import Path
import time

from eds_public_audit import character,perfect_value
from eds_coordinate_character import character_from_half
from relation_oracle import Arithmetic,Curve,verify_certificate
from s3_common import validate_curve_domain


def solve_parity_search(curve,target,max_nodes=1000,preference='eds',character_backend='coordinate'):
    if type(max_nodes) is not int or max_nodes<1:
        raise ValueError('max_nodes must be a positive integer')
    if preference not in ('eds','zero'):
        raise ValueError('preference must be eds or zero')
    if character_backend not in ('coordinate','division'):
        raise ValueError('character_backend must be coordinate or division')
    started = time.perf_counter()
    arithmetic = Arithmetic(curve)
    with arithmetic.phase('validation'):
        validate_curve_domain(curve,arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid target')
    r = curve.order
    depth_limit = (r-1).bit_length()
    inverse_two = pow(2,-1,r)
    phi_calls,character_calls = 0,0
    # Multiplication by eta is exactly the character change from the public
    # coordinate normalization. No nonsquare search or coordinate map is needed.
    eta = 1
    with arithmetic.phase('setup'):
        half_base = arithmetic.mul(inverse_two,curve.generator)
        minus_half_base = arithmetic.neg(half_base)
    if preference=='eds' and target is not None:
        if character_backend=='coordinate':
            eta = -character_from_half(curve,half_base)
        else:
            eta = -character(perfect_value(curve,curve.generator),curve.p)
            phi_calls += 1
        character_calls += 1
    setup_seconds = time.perf_counter()-started
    # Heap ordering: fewest disagreements, then greatest depth, then insertion
    # order. Store exact prefixes below r; never reduce a candidate prefix.
    frontier = [(0,0,0,0,target)]
    serial,nodes,peak = 0,0,1
    cache = {}
    decisions = hashlib.sha256()
    certificate = None
    while frontier and nodes<max_nodes:
        errors,negative_depth,_,prefix,point = heapq.heappop(frontier)
        depth = -negative_depth
        nodes += 1
        if point is None:
            certificate = dict(columns=[],U=(-prefix) % r,V=1,scalar=prefix,
                               terms=[dict(weight=1,u=(-prefix) % r,v=1,row=[])])
            verify_certificate(curve,target,certificate,arithmetic)
            break
        if depth==depth_limit:
            continue
        if point not in cache:
            with arithmetic.phase('search'):
                half = arithmetic.mul(inverse_two,point)
                other = arithmetic.add(half,minus_half_base)
            bit = 0
            if preference=='eds':
                if character_backend=='coordinate':
                    symbol = character_from_half(curve,half)
                else:
                    symbol = character(perfect_value(curve,point),curve.p)
                    phi_calls += 1
                character_calls += 1
                bit = (1-eta*symbol)//2
            cache[point] = bit,(half,other)
        bit,children = cache[point]
        decisions.update(f'{depth}:{prefix}:{point[0]}:{point[1]}:{bit};'.encode('ascii'))
        for chosen in (bit,1-bit):
            candidate = prefix+(chosen << depth)
            if candidate>=r:
                continue
            serial += 1
            heapq.heappush(frontier,(errors+(chosen!=bit),-depth-1,serial,
                                     candidate,children[chosen]))
        peak = max(peak,len(frontier))
    return dict(status='recovered' if certificate else 'incomplete',certificate=certificate,
                seconds=time.perf_counter()-started,setup_seconds=setup_seconds,
                preference=preference,character_backend=character_backend,
                max_nodes=max_nodes,nodes=nodes,phi_calls=phi_calls,character_calls=character_calls,
                decision_sha256=decisions.hexdigest(),
                cached_points=len(cache),peak_frontier=peak,frontier_remaining=len(frontier),
                group_additions=arithmetic.total_group_additions(),counts=dict(arithmetic.counts),
                depth_limit=depth_limit,
                cost_scope='Validation, normalization character, halving, all failed branches, '
                           'caches, and final certificate verification are included. Node limit '
                           'counts popped states, including rejected terminal states; it is not '
                           'a group-operation or wall-time budget.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--max-nodes',type=int,default=1000)
    parser.add_argument('--preference',choices=('eds','zero'),default='eds')
    parser.add_argument('--character-backend',choices=('coordinate','division'),default='coordinate')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    instance = json.loads(args.instance.read_text())
    fields = dict(instance['curve']);fields['generator'] = tuple(fields['generator'])
    curve = Curve(**fields)
    target = None if instance['target'] is None else tuple(instance['target'])
    result = solve_parity_search(curve,target,args.max_nodes,args.preference,args.character_backend)
    result.update(curve=asdict(curve),target=target)
    encoded = json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded,end='')
    return 0 if result['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
