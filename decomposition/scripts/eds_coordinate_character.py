"""Coordinate formulas for EDS characters on a validated odd-order subgroup.

The index supplied to division_character is known and remains an integer.
This does not evaluate psi_k(G) for an unknown logarithm k. Callers validate
the curve and subgroup; these helpers check their point and index arguments.
"""

from math import gcd

from eds_public_audit import character
from relation_oracle import Arithmetic


def character_from_half(curve,half):
    """chi(2*y(H)), where the caller has already obtained H=P/2."""
    if half is None:
        return 0
    if not curve.contains(half) or not half[1]:
        raise ValueError('a finite half must be a curve point with nonzero ordinate')
    return character(2*half[1],curve.p)


def coordinate_character(curve,point,arithmetic=None):
    """h(P)=chi(2*y(P/2)); subgroup membership must already be validated."""
    if type(curve.order) is not int or curve.order<5 or curve.order % 2==0:
        raise ValueError('an odd subgroup order at least five is required')
    if not curve.contains(point):
        raise ValueError('point is not on the curve')
    arithmetic = arithmetic or Arithmetic(curve)
    return character_from_half(curve,arithmetic.mul(pow(2,-1,curve.order),point))


def phi_character(curve,point,arithmetic=None):
    """Character of the existing perfect normalizer, without evaluating it."""
    if gcd(curve.order,curve.p-1)!=1:
        raise ValueError('the perfect normalizer requires gcd(r,p-1)=1')
    return coordinate_character(curve,point,arithmetic)


def division_character(curve,point,index,arithmetic=None):
    """chi(psi_n(P)) from coordinates, including signed, unreduced known n.

    Multiplication composition proves this formula without requiring
    gcd(r,p-1)=1. Even n needs one known multiple; odd n uses P/2 and n(P/2).
    """
    if type(index) is not int:
        raise ValueError('the known division index must be an integer')
    if type(curve.order) is not int or curve.order<5 or curve.order % 2==0:
        raise ValueError('an odd subgroup order at least five is required')
    if point is None or not curve.contains(point) or not point[1]:
        raise ValueError('a finite subgroup point with nonzero ordinate is required')
    if index % curve.order==0:
        return 0
    arithmetic = arithmetic or Arithmetic(curve)
    if index % 2==0:
        image = arithmetic.mul((index//2) % curve.order,point)
        return character_from_half(curve,image)
    half = arithmetic.mul(pow(2,-1,curve.order),point)
    image = arithmetic.mul(index % curve.order,half)
    return character_from_half(curve,image)*character_from_half(curve,half)
