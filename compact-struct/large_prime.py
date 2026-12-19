"""Bounded one/two-large-prime assembly and exact graph-cycle closure."""

from collections import deque
import math
import sys

from binary_format import relation_int


MAX_LARGE_PRIME = (1 << 32) - 1
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
_PREFILTER_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
                     47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
                     107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163,
                     167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227,
                     229, 233, 239, 241, 251)


def is_prime_64(value):
    """Deterministic Miller-Rabin over the bounded unsigned 64-bit domain."""
    value = int(value)
    if value < 2:
        return False
    for prime in _PREFILTER_PRIMES:
        if value % prime == 0:
            return value == prime
    odd = value - 1
    shifts = 0
    while odd % 2 == 0:
        shifts += 1
        odd //= 2
    for base in _MR_BASES:
        if base % value == 0:
            continue
        residue = pow(base, odd, value)
        if residue in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            residue = residue * residue % value
            if residue == value - 1:
                break
        else:
            return False
    return True


def _pollard_rho_bounded(value, max_steps):
    steps = 0
    for attempt in range(8):
        x = y = 2 + attempt
        constant = 1 + 2 * attempt
        while steps < max_steps:
            x = (x * x + constant) % value
            y = (y * y + constant) % value
            y = (y * y + constant) % value
            steps += 1
            divisor = math.gcd(abs(x - y), value)
            if divisor == 1:
                continue
            if divisor != value:
                return divisor, steps
            break
    return None, steps


def classify_residual(residual, large_prime_bound, smooth_bound,
                      max_factor_steps=100000):
    """Return (factors, reason, factor_steps); factors is empty for smooth rows."""
    residual = int(residual)
    if residual == 1:
        return (), "smooth", 0
    if (residual < 2 or large_prime_bound < 2 or
            large_prime_bound > MAX_LARGE_PRIME or
            residual > large_prime_bound * large_prime_bound):
        return None, "outside_large_prime_bound", 0
    if residual <= large_prime_bound and residual > smooth_bound and is_prime_64(residual):
        return (residual,), "single", 0
    if is_prime_64(residual):
        return None, "prime_above_large_prime_bound", 0

    steps = 0
    divisor = None
    for prime in _PREFILTER_PRIMES:
        if prime * prime > residual:
            break
        steps += 1
        if steps > max_factor_steps:
            return None, "factor_work_exhausted", steps - 1
        if residual % prime == 0:
            divisor = prime
            break
    if divisor is None:
        root = math.isqrt(residual)
        if root * root == residual:
            if (root > smooth_bound and root <= large_prime_bound and
                    is_prime_64(root)):
                return (root, root), "single_power", steps
            return None, "repeated_large_prime", steps
        divisor, rho_steps = _pollard_rho_bounded(
            residual, max(0, max_factor_steps - steps))
        steps += rho_steps
        if divisor is None:
            return None, "factor_work_exhausted", steps
    other = residual // divisor
    if (divisor <= smooth_bound or other <= smooth_bound or
            divisor > large_prime_bound or other > large_prime_bound or
            not is_prime_64(divisor) or not is_prime_64(other)):
        return None, "not_two_large_primes", steps
    reason = "single_power" if divisor == other else "double"
    return (min(divisor, other), max(divisor, other)), reason, steps


def decode_record(relation, factor_base):
    """Decode and exactly divide a packed record into core and residual parts."""
    value = relation_int(relation["value"])
    residual = relation_int(relation["cofactor"])
    count = int(relation["count"])
    if value < 1 or residual < 1 or count > len(relation["cols"]):
        return None
    coefficients = {}
    remaining = value
    for column, exponent in zip(relation["cols"][:count], relation["exps"][:count]):
        column, exponent = int(column), int(exponent)
        if column >= len(factor_base) or exponent < 0:
            return None
        divisor = pow(factor_base[column], exponent)
        if divisor == 0 or remaining % divisor:
            return None
        remaining //= divisor
        coefficients[column] = coefficients.get(column, 0) + exponent
    if remaining != residual:
        return None
    return (relation_int(relation["a"]), relation_int(relation["b"]),
            coefficients, residual)


def coefficient_list(coefficients):
    return [{"column": int(column), "exponent": int(exponent)}
            for column, exponent in sorted(coefficients.items()) if exponent]


def row_key(row):
    a, b, coefficients = row
    return a, b, tuple(sorted((column, exponent)
                              for column, exponent in coefficients.items() if exponent))


def verify_closed_row(row, p, g, h, factor_base, verification_modulus=None):
    """Independently verify a closed relation as a field-element identity."""
    a, b, coefficients = row
    modulus = verification_modulus or p - 1
    left = 1
    for column, exponent in coefficients.items():
        left = left * pow(factor_base[column], exponent % modulus, p) % p
    left = left * pow(h, (-b) % modulus, p) % p
    return left == pow(g, a % modulus, p)


class LargePrimeClosure:
    """Incremental spanning-forest closure with bounded partial and full state."""

    def __init__(self, factor_base, large_prime_bound, max_edges=65536,
                 max_vertices=65537, max_relations=256000, max_cycle_length=4096,
                 max_factor_steps=100000):
        self.factor_base = tuple(int(value) for value in factor_base)
        self.smooth_bound = max(self.factor_base, default=1)
        self.large_prime_bound = int(large_prime_bound)
        self.max_edges = int(max_edges)
        self.max_vertices = int(max_vertices)
        self.max_relations = int(max_relations)
        self.max_cycle_length = int(max_cycle_length)
        self.max_factor_steps = int(max_factor_steps)
        if min(self.max_edges, self.max_vertices, self.max_relations,
               self.max_cycle_length, self.max_factor_steps) < 1:
            raise ValueError("large-prime budgets must be positive")
        if not 2 <= self.large_prime_bound <= MAX_LARGE_PRIME:
            raise ValueError("large-prime bound must be between 2 and 2^32-1")
        self.rows = []
        self.edges = []
        self.adjacency = [[]]
        self.vertices = {1: 0}
        self.parent = [0]
        self.partial_keys = set()
        self.full_keys = set()
        self.cycle_edges = set()
        self.latest_cycle = None
        self.stats = {
            "records": 0, "smooth": 0, "single_large_prime": 0,
            "double_large_prime": 0, "closed_relations": 0,
            "cycle_relations": 0, "tree_edges": 0, "partial_edges": 0,
            "vertices": 1, "invalid_records": 0, "duplicates": 0,
            "duplicate_partials": 0, "duplicate_full_relations": 0,
            "zero_relations": 0, "odd_cycles": 0, "uncancelled_cycles": 0,
            "long_cycles": 0,
            "discarded_edges": 0, "discarded_vertices": 0,
            "discarded_relations": 0, "factor_work_exhausted": 0,
            "repeated_large_primes": 0, "rejected_residuals": 0,
            "factor_steps": 0, "max_factor_steps_observed": 0,
            "max_cycle_observed": 0,
        }

    def _vertex(self, prime):
        index = self.vertices.get(prime)
        if index is not None:
            return index
        if len(self.vertices) >= self.max_vertices:
            return None
        index = len(self.vertices)
        self.vertices[prime] = index
        self.parent.append(index)
        self.adjacency.append([])
        self.stats["vertices"] = len(self.vertices)
        return index

    def _find(self, vertex):
        while self.parent[vertex] != vertex:
            self.parent[vertex] = self.parent[self.parent[vertex]]
            vertex = self.parent[vertex]
        return vertex

    def _path(self, start, end):
        queue = deque([start])
        previous = {start: None}
        while queue:
            current = queue.popleft()
            if current == end:
                break
            for neighbor, edge_index in self.adjacency[current]:
                if neighbor not in previous:
                    previous[neighbor] = (current, edge_index)
                    queue.append(neighbor)
        if end not in previous:
            raise RuntimeError("connected large-prime vertices have no graph path")
        vertices = [end]
        edge_indices = []
        current = end
        while current != start:
            parent, edge_index = previous[current]
            vertices.append(parent)
            edge_indices.append(edge_index)
            current = parent
        vertices.reverse()
        edge_indices.reverse()
        return vertices, edge_indices

    @staticmethod
    def _cycle_signs(vertices):
        """Solve signed incidence equations; root log(1) needs no equation."""
        count = len(vertices) - 1
        signs = [0] * count
        try:
            root = vertices.index(0)
        except ValueError:
            root = None
        if root is None:
            signs[0] = -1
            for index in range(1, count):
                signs[index] = -signs[index - 1]
            if signs[-1] != -1:
                return None
            return signs
        if root > 0:
            signs[0] = -1
            for index in range(1, root):
                signs[index] = -signs[index - 1]
        if root < count:
            signs[-1] = -1
            for index in range(count - 2, root - 1, -1):
                signs[index] = -signs[index + 1]
        return signs

    def _close_cycle(self, edge, vertices, edge_indices):
        signs = self._cycle_signs(vertices)
        if signs is None:
            self.stats["odd_cycles"] += 1
            return {"closed": False, "reason": "odd-cycle"}
        a, b, coefficients, _ = edge
        incidence = {}
        for prime in edge[3]:
            incidence[prime] = incidence.get(prime, 0) + 1
        for sign, (left, right), edge_index in zip(
                signs, zip(vertices, vertices[1:]), edge_indices):
            old_a, old_b, old_coefficients, primes = self.edges[edge_index][2:]
            a += sign * old_a
            b += sign * old_b
            for column, exponent in old_coefficients.items():
                coefficients[column] = coefficients.get(column, 0) + sign * exponent
            for prime in primes:
                incidence[prime] = incidence.get(prime, 0) + sign
        if any(prime != 1 and exponent for prime, exponent in incidence.items()):
            self.stats["uncancelled_cycles"] += 1
            return {"closed": False, "reason": "uncancelled", "a": str(a), "b": str(b),
                    "coefficients": coefficient_list(coefficients),
                    "remaining_incidence": {str(prime): exponent
                                            for prime, exponent in incidence.items()
                                            if prime != 1 and exponent}}
        emitted = self._emit((a, b, coefficients), cycle=True)
        return {"closed": emitted, "reason": "closed" if emitted else "not-emitted",
                "a": str(a), "b": str(b), "coefficients": coefficient_list(coefficients)}

    def _emit(self, row, cycle=False):
        if not any(row[2].values()) and row[0] == 0 and row[1] == 0:
            self.stats["zero_relations"] += 1
            return False
        key = row_key(row)
        if key in self.full_keys:
            self.stats["duplicates"] += 1
            self.stats["duplicate_full_relations"] += 1
            return False
        if len(self.rows) >= self.max_relations:
            self.stats["discarded_relations"] += 1
            return False
        self.full_keys.add(key)
        self.rows.append((row[0], row[1],
                          {column: exponent for column, exponent in row[2].items()
                           if exponent}))
        self.stats["closed_relations"] += 1
        if cycle:
            self.stats["cycle_relations"] += 1
        return True

    def add_edge(self, edge):
        a, b, coefficients, primes = edge
        key = (a, b, tuple(sorted(coefficients.items())), tuple(sorted(primes)))
        if key in self.partial_keys:
            self.stats["duplicates"] += 1
            self.stats["duplicate_partials"] += 1
            return
        if len(self.edges) >= self.max_edges:
            self.stats["discarded_edges"] += 1
            return
        new_vertices = len(set(primes).difference(self.vertices))
        if len(self.vertices) + new_vertices > self.max_vertices:
            self.stats["discarded_vertices"] += 1
            return
        indices = []
        for prime in dict.fromkeys(primes):
            index = self._vertex(prime)
            if index is None:
                self.stats["discarded_vertices"] += 1
                return
            indices.append(index)
        if len(indices) == 1:
            indices = [0, indices[0]]
        self.partial_keys.add(key)
        edge_index = len(self.edges)
        stored = (indices[0], indices[1], a, b, dict(coefficients), tuple(primes))
        cycle = None
        if self._find(indices[0]) == self._find(indices[1]):
            vertices, path = self._path(indices[0], indices[1])
            cycle_length = len(path) + 1
            self.stats["max_cycle_observed"] = max(
                self.stats["max_cycle_observed"], cycle_length)
            if cycle_length > self.max_cycle_length:
                self.stats["long_cycles"] += 1
            else:
                cycle = (vertices, path)
        else:
            self.parent[self._find(indices[1])] = self._find(indices[0])
            self.stats["tree_edges"] += 1
        self.edges.append(stored)
        self.adjacency[indices[0]].append((indices[1], edge_index))
        self.adjacency[indices[1]].append((indices[0], edge_index))
        self.stats["partial_edges"] = len(self.edges)
        if cycle is not None:
            result = self._close_cycle((a, b, dict(coefficients), tuple(primes)), *cycle)
            closed = result.pop("closed")
            self.cycle_edges.add(edge_index)
            self.cycle_edges.update(cycle[1])
            signs = self._cycle_signs(cycle[0])
            terms = ([{"edge": edge, "sign": sign}
                      for edge, sign in zip(cycle[1], signs)] if signs else [])
            terms.append({"edge": edge_index, "sign": 1})
            self.latest_cycle = {
                "vertices": cycle[0], "edges": cycle[1] + [edge_index],
                "closed": closed, "terms": terms, **result,
            }

    def graph_snapshot(self, max_edges=4096):
        selected = set(self.latest_cycle["edges"] if self.latest_cycle else ())
        for index in range(len(self.edges) - 1, -1, -1):
            if len(selected) >= max_edges:
                break
            selected.add(index)
        prime_by_index = {index: prime for prime, index in self.vertices.items()}
        vertex_ids = {0}
        edges = []
        for index in sorted(selected):
            left, right, a, b, coefficients, primes = self.edges[index]
            vertex_ids.update((left, right))
            kind = ("repeated" if len(set(primes)) < len(primes) else
                    "root" if left == 0 else "double")
            edges.append({
                "id": index, "left": left, "right": right,
                "a": str(a), "b": str(b),
                "coefficients": coefficient_list(coefficients),
                "primes": [str(prime) for prime in primes], "kind": kind,
                "cycle": index in self.cycle_edges,
            })
        vertices = [{"id": index, "prime": str(prime_by_index[index])}
                    for index in sorted(vertex_ids)]
        latest_cycle = None
        if self.latest_cycle is not None:
            latest_cycle = {
                **self.latest_cycle,
                "vertices": list(self.latest_cycle["vertices"]),
                "edges": list(self.latest_cycle["edges"]),
                "terms": [dict(term) for term in self.latest_cycle["terms"]],
            }
        return {
            "schema": "compact-struct/relation-graph-v1",
            "factor_base": [str(value) for value in self.factor_base],
            "vertices": vertices, "edges": edges, "latest_cycle": latest_cycle,
            "total_vertices": len(self.vertices), "total_edges": len(self.edges),
            "visible_edges": len(edges), "truncated_edges": len(self.edges) - len(edges),
            "cycle_edges": len(self.cycle_edges),
        }

    def add_decoded(self, a, b, coefficients, residual):
        self.stats["records"] += 1
        factors, reason, steps = classify_residual(
            residual, self.large_prime_bound, self.smooth_bound,
            self.max_factor_steps)
        self.stats["factor_steps"] += steps
        self.stats["max_factor_steps_observed"] = max(
            self.stats["max_factor_steps_observed"], steps)
        if factors is None:
            if reason == "factor_work_exhausted":
                self.stats["factor_work_exhausted"] += 1
            elif reason == "repeated_large_prime":
                self.stats["repeated_large_primes"] += 1
            else:
                self.stats["rejected_residuals"] += 1
            return factors, reason
        if not factors:
            self.stats["smooth"] += 1
            self._emit((a, b, coefficients))
            return factors, reason
        self.stats["single_large_prime" if len(set(factors)) == 1
                   else "double_large_prime"] += 1
        if reason == "single_power":
            self.stats["repeated_large_primes"] += 1
        self.add_edge((a, b, coefficients, factors))
        return factors, reason

    def add_batch(self, data):
        if tuple(int(value) for value in data["factor_base"]) != self.factor_base:
            raise ValueError("factor base changed between large-prime batches")
        for relation in data["relations"]:
            decoded = decode_record(relation, self.factor_base)
            if decoded is None:
                self.stats["invalid_records"] += 1
                continue
            self.add_decoded(*decoded)
        return self.rows, self.stats

    def retained_bytes(self):
        total = sys.getsizeof(self.rows) + sys.getsizeof(self.edges)
        total += sys.getsizeof(self.partial_keys) + sys.getsizeof(self.full_keys)
        total += sys.getsizeof(self.vertices) + sys.getsizeof(self.adjacency)
        for row in self.rows:
            total += sys.getsizeof(row) + sys.getsizeof(row[2])
            total += sum(sys.getsizeof(column) + sys.getsizeof(exponent)
                         for column, exponent in row[2].items())
        for edge in self.edges:
            total += sys.getsizeof(edge) + sys.getsizeof(edge[4])
            total += sum(sys.getsizeof(column) + sys.getsizeof(exponent)
                         for column, exponent in edge[4].items())
        total += sum(sys.getsizeof(neighbors) for neighbors in self.adjacency)
        return total


class PromotingLargePrimeClosure:
    """Bounded deferred-residual retry with large-prime factor-base promotion."""

    def __init__(self, factor_base, large_prime_bound, max_records=262144,
                 max_deferred=65536, max_promotions=4096, **budgets):
        self.initial_factor_base = tuple(int(value) for value in factor_base)
        self.factor_base = self.initial_factor_base
        self.large_prime_bound = int(large_prime_bound)
        self.budgets = budgets
        self.max_records = int(max_records)
        self.max_deferred = int(max_deferred)
        self.max_promotions = int(max_promotions)
        if min(self.max_records, self.max_deferred, self.max_promotions) < 1:
            raise ValueError("promotion budgets must be positive")
        self.closure = LargePrimeClosure(self.factor_base, self.large_prime_bound, **budgets)
        self.records = []
        self.deferred = []
        self.invalid_records = 0
        self.overflow_records = 0
        self.promotions = 0
        self.promotion_passes = 0
        self.promoted = False

    @property
    def rows(self):
        return self.closure.rows

    @property
    def stats(self):
        result = dict(self.closure.stats)
        result.update({
            "invalid_records": self.invalid_records + self.closure.stats["invalid_records"],
            "promotions": self.promotions,
            "promotion_passes": self.promotion_passes,
            "deferred_records": len(self.deferred),
            "overflow_records": self.overflow_records,
        })
        return result

    def add_batch(self, data):
        if tuple(int(value) for value in data["factor_base"]) != self.initial_factor_base:
            raise ValueError("factor base changed between large-prime batches")
        for relation in data["relations"]:
            decoded = decode_record(relation, self.initial_factor_base)
            if decoded is None:
                self.invalid_records += 1
                continue
            a, b, coefficients, residual = decoded
            record = (a, b, dict(coefficients), residual)
            if len(self.records) < self.max_records:
                self.records.append(record)
            else:
                self.overflow_records += 1
            factors, _ = self.closure.add_decoded(a, b, coefficients, residual)
            if factors is None and len(self.deferred) < self.max_deferred:
                self.deferred.append(record)
        self.promoted = False
        return self.rows, self.stats

    def promote(self):
        if self.promoted:
            return self.rows, self.stats
        self.promoted = True
        if not self.deferred:
            return self.rows, self.stats
        factor_base = list(self.initial_factor_base)
        promotions = {}
        while len(promotions) < self.max_promotions:
            known = set(self.closure.vertices).difference({1}, set(promotions))
            added = []
            for _, _, _, residual in self.deferred:
                for prime in sorted(known):
                    if residual % prime == 0:
                        if prime not in promotions:
                            promotions[prime] = len(factor_base)
                            factor_base.append(prime)
                            added.append(prime)
                        break
                if len(promotions) >= self.max_promotions:
                    break
            if not added:
                break
            self.promotion_passes += 1
            closure = LargePrimeClosure(factor_base, self.large_prime_bound, **self.budgets)
            for a, b, original, original_residual in self.records:
                coefficients = dict(original)
                residual = original_residual
                for prime, column in promotions.items():
                    while residual % prime == 0:
                        coefficients[column] = coefficients.get(column, 0) + 1
                        residual //= prime
                closure.add_decoded(a, b, coefficients, residual)
            self.closure = closure
        self.factor_base = tuple(factor_base)
        self.promotions = len(promotions)
        return self.rows, self.stats

    def graph_snapshot(self, max_edges=4096):
        return self.closure.graph_snapshot(max_edges)

    def retained_bytes(self):
        total = self.closure.retained_bytes()
        total += sys.getsizeof(self.records) + sys.getsizeof(self.deferred)
        for a, b, coefficients, residual in self.records:
            total += sys.getsizeof(a) + sys.getsizeof(b) + sys.getsizeof(residual)
            total += sys.getsizeof(coefficients)
            total += sum(sys.getsizeof(column) + sys.getsizeof(exponent)
                         for column, exponent in coefficients.items())
        return total
