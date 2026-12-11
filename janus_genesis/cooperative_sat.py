"""R5.1: source-backed repair of Titan cooperative SAT decomposition.
No provider, dispatch, weight promotion or synthetic learning authority.
"""
from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class RestrictedTask:
    n_vars: int
    clauses: tuple

    def check_solution(self, assignment):
        return verify(self, assignment)

    def difficulty(self):
        return len(self.clauses) / max(1, self.n_vars)

def validate(task):
    if type(task.n_vars) is not int or task.n_vars < 0:
        raise ValueError("INVALID_VARIABLE_COUNT")
    for clause in task.clauses:
        for var, neg in clause:
            if type(var) is not int or not 1 <= var <= task.n_vars or type(neg) is not bool:
                raise ValueError("INVALID_LITERAL")

def verify(task, assignment):
    validate(task)
    return (isinstance(assignment, (list, tuple))
            and len(assignment) == task.n_vars
            and all(type(v) is bool for v in assignment)
            and all(any(assignment[var-1] != neg for var, neg in clause)
                    for clause in task.clauses))

def split_task(task, n_parts):
    validate(task)
    if type(n_parts) is not int or not 1 <= n_parts <= 32:
        raise ValueError("PARTITION_BUDGET")
    bits = min(task.n_vars, (n_parts - 1).bit_length())
    mapping = {i: bits+i for i in range(1, task.n_vars-bits+1)}
    result = []
    for values in product((False, True), repeat=bits):
        fixed = dict(enumerate(values, 1))
        reduced = []
        for clause in task.clauses:
            if any(var in fixed and fixed[var] != neg for var, neg in clause):
                continue
            # Empty residual clause is a contradiction, never discarded.
            reduced.append(tuple((var-bits, neg) for var, neg in clause if var not in fixed))
        result.append((RestrictedTask(task.n_vars-bits, tuple(reduced)), fixed, mapping.copy()))
    return result

def solve_subtask(agent, subtask, fixed_assignment, mapping, timeout=2.0):
    validate(subtask)
    if set(mapping) != set(range(1, subtask.n_vars+1)):
        raise ValueError("INVALID_MAPPING")
    keys = list(fixed_assignment) + list(mapping.values())
    if (any(type(k) is not int or k < 1 for k in keys)
        or sorted(keys) != list(range(1, len(keys)+1))
        or any(type(v) is not bool for v in fixed_assignment.values())):
        raise ValueError("INVALID_PARTITION")
    if any(not clause for clause in subtask.clauses):
        return False, None, 0.0
    if not subtask.clauses:
        solved, partial, reward = True, [False]*subtask.n_vars, 1.0
    else:
        solved, partial, reward = agent.solve_np_task(subtask, timeout=timeout)
    if not solved or not verify(subtask, partial):
        return False, None, 0.0
    full = [False]*len(keys)
    for var, val in fixed_assignment.items():
        full[var-1] = val
    for var, val in enumerate(partial, 1):
        full[mapping[var]-1] = val
    return True, full, reward

def merge_solutions(subtask_results, original_task):
    validate(original_task)
    for fixed, mapping, solved, full in subtask_results:
        if solved is True and verify(original_task, full):
            return True, list(full), 1.0
    # This does not establish UNSAT.
    return False, None, 0.0
