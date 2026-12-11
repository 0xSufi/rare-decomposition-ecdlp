#!/usr/bin/env python3
"""Hash-consed arithmetic DAG for compact decomposition expressions."""

from dataclasses import dataclass


CONST = "const"
VAR = "var"
ADD = "add"
SUB = "sub"
MUL = "mul"
POW = "pow"
POW_VAR = "pow_var"
REDUCE = "reduce"
LT = "lt"
SELECT = "select"
S3 = "s3"
HASH_ORBIT = "hash_orbit"


@dataclass(frozen=True)
class Node:
    kind: str
    operands: tuple
    payload: int = 0
    name: str = ""


class HashConsedDag:
    """Interned expression graph evaluated over Z/pZ."""

    def __init__(self, modulus):
        if modulus < 2:
            raise ValueError("modulus must be at least two")
        self.modulus = modulus
        self.nodes = []
        self.index = {}

    def add(self, kind, operands=(), payload=0, name=""):
        if kind not in (CONST, VAR, ADD, SUB, MUL, POW, POW_VAR, REDUCE, LT,
                        SELECT, S3, HASH_ORBIT):
            raise ValueError(f"unknown node kind {kind}")
        operands = tuple(operands)
        expected = {
            CONST: 0, VAR: 0, ADD: 2, SUB: 2, MUL: 2, POW: 2, POW_VAR: 2,
            REDUCE: 1, LT: 2, SELECT: 3, S3: 3, HASH_ORBIT: 1,
        }[kind]
        if len(operands) != expected:
            raise ValueError(f"{kind} expects {expected} operands")
        for operand in operands:
            if not isinstance(operand, Node):
                raise TypeError("operands must be Node")
        if kind in (CONST, POW) and payload < 0:
            raise ValueError("constant/payload exponent must be nonnegative")
        if kind == VAR and not name:
            raise ValueError("variable nodes require a name")
        key = (kind, tuple(self.nodes.index(op) for op in operands), payload, name)
        existing = self.index.get(key)
        if existing is not None:
            return self.nodes[existing]
        node = Node(kind, operands, payload, name)
        self.index[key] = len(self.nodes)
        self.nodes.append(node)
        return node

    def constant(self, value):
        return self.add(CONST, (), int(value) % self.modulus)

    def variable(self, name):
        return self.add(VAR, (), 0, name)

    def add_op(self, left, right):
        return self.add(REDUCE, (self.add(ADD, (left, right)),))

    def mul_op(self, left, right):
        return self.add(REDUCE, (self.add(MUL, (left, right)),))

    def pow_op(self, base, exponent):
        return self.add(REDUCE, (self.add(POW, (base, self.constant(exponent)),
                                          int(exponent)),))

    def s3(self, x, y, z, curve_a=0, curve_b=0):
        # (xy+xz+yz-a)^2 - 4(x+y+z)(xyz+b)
        pair = self.add_op(self.add_op(self.mul_op(x, y), self.mul_op(x, z)),
                           self.add_op(self.mul_op(y, z), self.constant(-curve_a)))
        cubic = self.add_op(self.mul_op(self.mul_op(x, y), z), self.constant(curve_b))
        right = self.mul_op(self.add_op(self.add_op(x, y), z), cubic)
        left = self.mul_op(pair, pair)
        twice = self.add_op(right, right)
        four = self.add_op(twice, twice)
        return self.add(REDUCE, (self.add(SUB, (left, four)),))

    def compile_plan(self, node):
        order = []
        visiting = set()
        visited = set()
        def visit(current):
            key = id(current)
            if key in visited:
                return
            if key in visiting:
                raise ValueError("expression graph contains a cycle")
            visiting.add(key)
            for operand in current.operands:
                visit(operand)
            visiting.remove(key)
            visited.add(key)
            order.append(current)
        visit(node)
        positions = {id(current): index for index, current in enumerate(order)}
        kinds = [current.kind for current in order]
        operands = [tuple(positions[id(operand)] for operand in current.operands)
                    for current in order]
        payloads = [current.payload for current in order]
        names = [current.name for current in order]
        return kinds, operands, payloads, names, len(order) - 1

    def evaluate_plan(self, plan, environment):
        kinds, operands, payloads, names, root = plan
        values = [0] * len(kinds)
        modulus = self.modulus
        for index in range(len(kinds)):
            kind = kinds[index]
            if kind == CONST:
                value = payloads[index] % modulus
            elif kind == VAR:
                value = int(environment[names[index]]) % modulus
            elif kind == ADD:
                left, right = operands[index]
                value = values[left] + values[right]
            elif kind == SUB:
                left, right = operands[index]
                value = values[left] - values[right]
            elif kind == MUL:
                left, right = operands[index]
                value = values[left] * values[right]
            elif kind == POW:
                left, _ = operands[index]
                value = pow(values[left], payloads[index], modulus)
            elif kind == POW_VAR:
                left, right = operands[index]
                value = pow(values[left], values[right], modulus)
            elif kind == REDUCE:
                left = operands[index][0]
                value = values[left] % modulus
            elif kind == LT:
                left, right = operands[index]
                value = int(values[left] < values[right])
            elif kind == SELECT:
                condition, true, false = operands[index]
                value = values[true if values[condition] else false]
            elif kind == S3:
                x, y, z = operands[index]
                value = (values[x] * values[y] + values[x] * values[z] +
                         values[y] * values[z] - payloads[index]) % modulus
            else:
                raise RuntimeError("unreachable")
            values[index] = value
        return values[root] % modulus

    def compile_callable(self, node):
        order = []
        visiting = set()
        visited = set()
        def visit(current):
            key = id(current)
            if key in visited:
                return
            if key in visiting:
                raise ValueError("expression graph contains a cycle")
            visiting.add(key)
            for operand in current.operands:
                visit(operand)
            visiting.remove(key)
            visited.add(key)
            order.append(current)
        visit(node)

        variables = sorted({current.name for current in order if current.kind == VAR})
        if any(not name.isidentifier() or name in ("pow", "int", "len")
               for name in variables):
            raise ValueError("variable names must be safe Python identifiers")

        def expression(current):
            if current.kind == CONST:
                return str(current.payload % self.modulus)
            if current.kind == VAR:
                return current.name
            if current.kind == ADD:
                return "(" + " + ".join(expression(operand)
                                        for operand in current.operands) + ")"
            if current.kind == SUB:
                return "(" + " - ".join(expression(operand)
                                        for operand in current.operands) + ")"
            if current.kind == MUL:
                return "(" + " * ".join(expression(operand)
                                        for operand in current.operands) + ")"
            if current.kind == POW:
                return f"pow({expression(current.operands[0])}, {current.payload}, {self.modulus})"
            if current.kind == POW_VAR:
                return f"pow({expression(current.operands[0])}, {expression(current.operands[1])}, {self.modulus})"
            if current.kind == REDUCE:
                return f"({expression(current.operands[0])} % {self.modulus})"
            if current.kind == LT:
                return f"(1 if {expression(current.operands[0])} < {expression(current.operands[1])} else 0)"
            if current.kind == SELECT:
                condition = expression(current.operands[0])
                return f"({expression(current.operands[1])} if {condition} else {expression(current.operands[2])})"
            if current.kind == S3:
                x = expression(current.operands[0])
                y = expression(current.operands[1])
                z = expression(current.operands[2])
                return (f"(({x}*{y} + {x}*{z} + {y}*{z} - {current.payload}) % {self.modulus})")
            if current.kind == HASH_ORBIT:
                return f"({expression(current.operands[0])} % {self.modulus})"
            raise RuntimeError("unreachable")

        source = "lambda " + ", ".join(variables) + ": " + expression(node)
        restricted = {"pow": pow, "int": int}
        return eval(compile(source, "<dag>", "eval"), restricted)

    def eval(self, node, environment):
        cache = {}
        def evaluate(current):
            cached = cache.get(id(current))
            if cached is not None:
                return cached
            if current.kind == CONST:
                value = current.payload % self.modulus
            elif current.kind == VAR:
                value = int(environment[current.name]) % self.modulus
            elif current.kind == ADD:
                value = evaluate(current.operands[0]) + evaluate(current.operands[1])
            elif current.kind == SUB:
                value = evaluate(current.operands[0]) - evaluate(current.operands[1])
            elif current.kind == MUL:
                value = evaluate(current.operands[0]) * evaluate(current.operands[1])
            elif current.kind == POW:
                value = pow(evaluate(current.operands[0]), current.payload, self.modulus)
            elif current.kind == POW_VAR:
                base = evaluate(current.operands[0])
                exponent = evaluate(current.operands[1])
                value = pow(base, exponent, self.modulus)
            elif current.kind == REDUCE:
                value = evaluate(current.operands[0]) % self.modulus
            elif current.kind == LT:
                value = int(evaluate(current.operands[0]) < evaluate(current.operands[1]))
            elif current.kind == SELECT:
                condition = evaluate(current.operands[0])
                value = evaluate(current.operands[1] if condition else current.operands[2])
            elif current.kind == S3:
                x = evaluate(current.operands[0])
                y = evaluate(current.operands[1])
                z = evaluate(current.operands[2])
                value = (x*y + x*z + y*z - current.payload) % self.modulus
            else:
                raise RuntimeError("unreachable")
            cache[id(current)] = value
            return value
        return evaluate(node)

    def stats(self):
        return {
            "nodes": len(self.nodes),
            "unique_nodes": len(self.nodes),
            "interned": len(self.index),
            "modulus": self.modulus,
        }


def self_check():
    dag = HashConsedDag(2311)
    a = dag.variable("a")
    b = dag.variable("b")
    expression = dag.add_op(dag.mul_op(a, b), dag.constant(7))
    duplicate = dag.add_op(dag.mul_op(a, b), dag.constant(7))
    assert expression is duplicate
    assert len(dag.nodes) == 7
    value = dag.eval(expression, {"a": 11, "b": 13})
    assert value == (11 * 13 + 7) % 2311

    g = dag.constant(3)
    h = dag.constant(1142)
    exponent_a = dag.variable("a")
    exponent_b = dag.variable("b")
    candidate = dag.add(REDUCE, (dag.add(MUL, (
        dag.add(POW_VAR, (g, exponent_a)),
        dag.add(POW_VAR, (h, exponent_b)))),))
    duplicate_candidate = dag.add(REDUCE, (dag.add(MUL, (
        dag.add(POW_VAR, (g, exponent_a)),
        dag.add(POW_VAR, (h, exponent_b)))),))
    assert candidate is duplicate_candidate
    expected = (pow(3, 17, 2311) * pow(1142, 29, 2311)) % 2311
    assert dag.eval(candidate, {"a": 17, "b": 29}) == expected
    return {"status": "passed", "value": value, "candidate_value": expected,
           "stats": dag.stats()}


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
