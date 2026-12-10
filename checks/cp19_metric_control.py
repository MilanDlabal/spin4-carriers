"""Reproduce the tetrahedral shape and gain checks in CP16 and CP19.

Run with Python 3.8 or later: python3 cp19_metric_control.py
Only the Python standard library is needed.

For a tetrahedral sign vector s, the off-diagonal entries of 3D are
s_i s_j and its diagonal entries vanish. On m slots, 3 times the shape
generator is the sum of these matrices acting on the individual slots.
Averaging its square over the four sign vectors gives 9 times L.

The triple tested below is paired with an extremal spinor, so the positive
primary ray contains the input. On a shape eigenvector with eigenvalue ell,
the scalar minimization has the form (w-r)^2 + b*ell*w^2, for w >= 0.
The code computes ell from the tetrahedron. It tests the resulting radial
return on this invariant ray; it does not sample the full mixed-state space.

Prepared with assistance from OpenAI's ChatGPT.
"""

from fractions import Fraction
from math import asinh, isclose

TETRAHEDRON = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
GAIN = Fraction(6, 5)


def scaled_generator(vector, signs):
    """Apply 3 times one collective generator to a sparse tensor."""
    result = {}
    for index, coefficient in vector.items():
        for slot, old in enumerate(index):
            for new in range(3):
                if new == old:
                    continue
                target = index[:slot] + (new,) + index[slot + 1:]
                result[target] = result.get(target, 0) + signs[new] * signs[old] * coefficient
    return result


def shape_operator(vector):
    """Apply L exactly, including the factor 1/4 for the four records."""
    total = {}
    for signs in TETRAHEDRON:
        squared = scaled_generator(scaled_generator(vector, signs), signs)
        for index, value in squared.items():
            total[index] = total.get(index, 0) + value
    return {index: Fraction(value, 36) for index, value in total.items() if value}


def eigenvalue_on(vector):
    result = shape_operator(vector)
    first = next(iter(vector))
    eigenvalue = result.get(first, 0) / vector[first]
    scaled = {index: eigenvalue * value for index, value in vector.items() if eigenvalue * value}
    if result != scaled:
        raise ValueError("The chosen tensor is not a shape eigenvector.")
    return eigenvalue


def radial_return(radius, weight, eigenvalue):
    raw_radius = radius / (1 + float(weight * eigenvalue))
    return min(1.0, float(GAIN) * asinh(raw_radius))


def main():
    directions = [{(axis,): 1} for axis in range(3)]
    slot_eigenvalues = [eigenvalue_on(direction) for direction in directions]
    if slot_eigenvalues != [Fraction(2, 9)] * 3:
        raise ValueError("The ordinary-slot shape operator differs from (2/9) I.")
    print("Ordinary slot, L on the three coordinate directions:", ", ".join(map(str, slot_eigenvalues)))

    # An unnormalized multiple of e1 tensor (e1 wedge e2) + e3 tensor
    # (e2 wedge e3). Tensor indices start at zero.
    witness = {(0, 0, 1): 1, (0, 1, 0): -1, (2, 1, 2): 1, (2, 2, 1): -1}
    eigenvalue = eigenvalue_on(witness)
    # The alternating basis tensor has support only on triples of distinct indices.
    if any(len(set(index)) == 3 for index in witness) or eigenvalue != Fraction(2, 9):
        raise ValueError("The pure nonsinglet triple failed its shape check.")
    print("Pure nonsinglet triple, L eigenvalue:", eigenvalue)

    for weight, expected in ((Fraction(1), Fraction(54, 55)), (Fraction(9, 16), Fraction(16, 15))):
        slope = GAIN / (1 + weight * eigenvalue)
        if slope != expected:
            raise ValueError(f"Unexpected linear gain at b={weight}: {slope}")
        print(f"\nb = {weight}, exact slope = {slope} ({float(slope):.9f})")
        for radius in (1e-1, 1e-3, 1e-5):
            ratio = radial_return(radius, weight, eigenvalue) / radius
            print(f"  input radius {radius:.0e}, returned radius / input = {ratio:.9f}")
        if not isclose(ratio, float(slope), rel_tol=1e-9):
            raise ValueError("The small-radius return disagrees with the analytic slope.")


if __name__ == "__main__":
    main()
