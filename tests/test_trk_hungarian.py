"""hungarian 纯标准库实现的标准库 unittest 测试。"""

import itertools
import math
import random
import unittest

from neurocu.tracking.hungarian import linear_sum_assignment_pure


def _total_cost(matrix, rows, cols):
    return sum(matrix[i][j] for i, j in zip(rows, cols))


def _bruteforce_min_cost(matrix):
    m = len(matrix)
    if m == 0:
        return 0.0
    n = len(matrix[0])
    if n == 0:
        return 0.0
    if m <= n:
        return min(
            sum(matrix[i][perm[i]] for i in range(m))
            for perm in itertools.permutations(range(n), m)
        )
    return min(
        sum(matrix[rows[j]][j] for j in range(n))
        for rows in itertools.permutations(range(m), n)
    )


class TestHungarian(unittest.TestCase):
    def test_empty_matrices(self):
        self.assertEqual(linear_sum_assignment_pure([]), ([], []))
        self.assertEqual(linear_sum_assignment_pure([[]]), ([], []))
        self.assertEqual(linear_sum_assignment_pure([[], []]), ([], []))

    def test_single_element_positive_and_negative(self):
        self.assertEqual(linear_sum_assignment_pure([[5.5]]), ([0], [0]))
        self.assertEqual(linear_sum_assignment_pure([[-3]]), ([0], [0]))

    def test_simple_square_known_optimum(self):
        matrix = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(rows, [0, 1, 2])
        self.assertEqual(len(set(cols)), 3)
        self.assertEqual(_total_cost(matrix, rows, cols), 5)

    def test_rectangular_more_cols(self):
        matrix = [[10, 1, 8, 2], [3, 9, 4, 7]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(rows, [0, 1])
        self.assertEqual(len(cols), 2)
        self.assertEqual(len(set(cols)), 2)
        self.assertEqual(_total_cost(matrix, rows, cols), 4)

    def test_rectangular_more_rows_returns_sorted_rows_and_min_length(self):
        matrix = [[9, 8], [1, 7], [6, 2], [3, 4]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(cols), 2)
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(rows, [1, 2])
        self.assertEqual(len(set(cols)), 2)
        self.assertEqual(_total_cost(matrix, rows, cols), 3)

    def test_negative_costs_shift_invariance(self):
        matrix = [
            [3.5, -1.2, 4.0, 2.0],
            [0.5, 2.5, -3.0, 1.0],
            [4.0, 0.0, 2.0, 5.0],
            [-2.0, 3.0, 1.0, 0.0],
        ]
        shift = 100.0
        shifted = [[value + shift for value in row] for row in matrix]
        r1, c1 = linear_sum_assignment_pure(matrix)
        r2, c2 = linear_sum_assignment_pure(shifted)
        self.assertAlmostEqual(
            _total_cost(shifted, r2, c2) - 4 * shift,
            _total_cost(matrix, r1, c1),
            places=9,
        )

    def test_all_negative_costs(self):
        matrix = [[-5, -2], [-3, -4]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(_total_cost(matrix, rows, cols), -9)

    def test_float_costs(self):
        matrix = [[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [0.2, 0.3, 0.1]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertAlmostEqual(_total_cost(matrix, rows, cols), 0.3, places=9)

    def test_all_zero_ties(self):
        matrix = [[0.0] * 5 for _ in range(5)]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(rows, [0, 1, 2, 3, 4])
        self.assertEqual(sorted(cols), [0, 1, 2, 3, 4])
        self.assertEqual(_total_cost(matrix, rows, cols), 0.0)

    def test_rectangular_all_tied_costs(self):
        matrix = [[7.0] * 4 for _ in range(3)]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(rows, [0, 1, 2])
        self.assertEqual(len(set(cols)), 3)
        self.assertEqual(_total_cost(matrix, rows, cols), 21.0)

    def test_twenty_random_square_matrices_match_bruteforce(self):
        rng = random.Random(2027)
        for case_index in range(20):
            n = 1 + case_index % 5
            mode = case_index % 4
            if mode == 0:
                matrix = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(n)]
            elif mode == 1:
                matrix = [
                    [round(rng.uniform(-5.0, 5.0), 3) for _ in range(n)]
                    for _ in range(n)
                ]
            elif mode == 2:
                matrix = [[rng.randint(-20, -1) for _ in range(n)] for _ in range(n)]
            else:
                choices = [0, 1, 2, 5]
                matrix = [[rng.choice(choices) for _ in range(n)] for _ in range(n)]

            with self.subTest(case=case_index, n=n, mode=mode):
                rows, cols = linear_sum_assignment_pure(matrix)
                expected = _bruteforce_min_cost(matrix)
                actual = _total_cost(matrix, rows, cols)
                self.assertEqual(rows, list(range(n)))
                self.assertEqual(sorted(cols), list(range(n)))
                self.assertTrue(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9))

    def test_random_rectangular_matrices_match_bruteforce(self):
        rng = random.Random(77)
        for case_index in range(12):
            m = 1 + case_index % 4
            n = 1 + (case_index * 3) % 4
            matrix = [
                [round(rng.uniform(-8.0, 8.0), 2) for _ in range(n)]
                for _ in range(m)
            ]
            with self.subTest(case=case_index, m=m, n=n):
                rows, cols = linear_sum_assignment_pure(matrix)
                expected = _bruteforce_min_cost(matrix)
                actual = _total_cost(matrix, rows, cols)
                self.assertEqual(len(rows), min(m, n))
                self.assertEqual(len(cols), min(m, n))
                self.assertEqual(rows, sorted(rows))
                self.assertEqual(len(set(cols)), min(m, n))
                self.assertTrue(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9))

    def test_more_cols_row_indices_sorted(self):
        matrix = [[5, 9, 2, 8, 1], [4, 3, 7, 6, 10], [8, 2, 1, 9, 3]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(rows, [0, 1, 2])
        self.assertEqual(len(set(cols)), 3)
        self.assertEqual(_total_cost(matrix, rows, cols), _bruteforce_min_cost(matrix))

    def test_more_rows_generic_sorted_and_valid(self):
        matrix = [[4, 1, 8], [2, 7, 3], [9, 2, 6], [1, 5, 4], [7, 3, 2]]
        rows, cols = linear_sum_assignment_pure(matrix)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(cols), 3)
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(len(set(cols)), 3)
        self.assertEqual(_total_cost(matrix, rows, cols), _bruteforce_min_cost(matrix))

    def test_ragged_matrix_raises_value_error(self):
        with self.assertRaises(ValueError):
            linear_sum_assignment_pure([[1, 2], [3]])

    def test_nonfinite_values_raise_value_error(self):
        for matrix in ([[1.0, float("nan")]], [[float("inf")]], [[-float("inf")]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                linear_sum_assignment_pure(matrix)

    def test_non_numeric_value_raises_type_error(self):
        with self.assertRaises(TypeError):
            linear_sum_assignment_pure([["not-a-number"]])

    def test_input_matrix_is_not_mutated(self):
        matrix = [[3, 1, 2], [4, 0, 5]]
        snapshot = [row[:] for row in matrix]
        linear_sum_assignment_pure(matrix)
        self.assertEqual(matrix, snapshot)


if __name__ == "__main__":
    unittest.main()
