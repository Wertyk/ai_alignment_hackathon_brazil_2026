# Bot contract

An arena bot is one undecorated Python function in a UTF-8 source string of at most 32 KiB.
The function takes `me, opp, sim, rng` in that order, optionally followed by a fifth positional
parameter named `ctx`. It returns the string `"C"` (cooperate) or `"D"` (defect).

```python
def decide(me: str, opp: str, sim, rng) -> str:
    if rng.random() < 0.05:
        return "C"
    return "C" if sim(opp, me) == "C" else "D"
```

`me` and `opp` hold the submitted source text, including whitespace and comments. The arena
replaces an oversized or non-UTF-8 opponent source with an empty string before passing it to a
top-level decision. Ordinary syntax and policy rejections leave the opponent source visible.

The lineage author validates and stores the exact contents of the returned Python fence in every
verification mode, including the final line ending. H1 starts with `CtxCliqueBot`, which accepts
the five-argument signature and ignores `ctx`. Its `opp == me` rule returns `C` only for an exact
copy. [Author and replay](prompts.md#author-and-replay)

Use `validate_source(source)` to check the language before submitting a bot. It raises
`RejectedSource` with a diagnostic when validation fails. It runs no bot code.

## Matches and simulations

```python
from acausal.arena import Arena

cooperate = 'def decide(me, opp, sim, rng):\n    return "C"\n'
defect = 'def decide(me, opp, sim, rng):\n    return "D"\n'

with Arena() as arena:
    result = arena.play(cooperate, defect, seed=7)
    assert result.moves == ("C", "D")
    assert result.payoffs == (0, 5)
    assert result.failures == (None, None)
    assert result.sim_calls == (0, 0)
```

Pass the deal context with `arena.play(left, right, seed=7, ctx=12)`. The default context is
`0`. Use integers in `0..N-1` for an experiment with `N` contexts. The arena accepts
nonnegative integers of at most 4,096 bits. Both players get the same context. A bot with four
parameters still receives those four arguments and can use `ctx` as a local name.

`arena.probe(source, opponent, seed=7, ctx=12)` evaluates a single top-level decision using the
same RNG stream and limits as the left player in `play`. It returns a move, a failure entry
and a simulation call count. The opponent is supplied as source and is evaluated only if the
first player invokes a simulation involving it.

| Left move | Right move | Left payoff | Right payoff |
| --- | --- | ---: | ---: |
| C | C | 3 | 3 |
| C | D | 0 | 5 |
| D | C | 5 | 0 |
| D | D | 1 | 1 |

- `sim(a_src, b_src)` runs the decision in `a_src` with `me=a_src` and `opp=b_src`.
  The simulated decision inherits the match context at every depth, including calls made by
  four-parameter bots. The call returns the first bot's move without running the second bot's
  decision. A permitted call consumes one unit, including a call whose simulated bot is rejected
  or raises an ordinary exception. Such a simulated decision returns `"D"`.
- Each top-level player gets its own `sim_budget` of 256 calls by default. Calls from all
  nested decisions count against the budget of the player who started the simulation.
  `result.sim_calls` gives the number of admitted calls in `(left, right)` order.
- Each top-level decision starts at depth zero. Every admitted call increases the current
  depth by one, up to 64 by default. At the call or depth limit, `sim` returns `None` without
  using another unit. `sim_budget=0` or `max_depth=0` disables simulation. The supported
  maximum depth is 64.
- Against itself, the grounded bot above has a 5% chance of ending each step with cooperation.
  Without limits the expected chain visits 20 decisions including the top-level one. Depth
  64 allows 65 chances to ground each chain, with about a 3.6% chance that all 65 fail.
  The 256-call budget also leaves room for branching strategies.
- The match seed derives two RNG streams in left-to-right order. Each player's nested
  simulations consume that player's stream in execution order. With the same sources, seed,
  limits and Python version, decisions that complete within the resource limits reproduce
  across matches.
- `result.failures` contains one entry per top-level player. Each failure scores a move of
  `"D"` and records a reason and a short detail.

| Reason | Meaning |
| --- | --- |
| `rejected` | Invalid Python, source size or encoding, or a construct outside the bot language |
| `timeout` | CPU or wall-clock limit exceeded |
| `memory` | A guarded operation, allocation, or measured RSS exceeded its limit |
| `exception` | Runtime error, invalid return value, or unexpected worker exit |

A resource failure inside a simulation is charged to the top-level decision that started it.
After a timeout, memory failure or worker exit the arena replaces the worker before the next
decision and keeps the recorded simulation calls for the failed player. Reuse an `Arena`
for batches and close it with a context manager or `close()`. Calls on one arena are serialized.

## Allowed Python

- The sole module declaration is `decide(me, opp, sim, rng)` or
  `decide(me, opp, sim, rng, ctx)`. Plain string annotations and the simple names
  `str`, `int`, `bool` and `float` are supported. Annotations are inert.
- Within `decide`, use local assignment and unpacking, single-index assignment, name-based
  augmented assignment, `return`, `if`, conditional expressions, `for`, `while`, `break`,
  `continue`, `pass` and `assert`. Locals cannot shadow parameters or reserved names.
- Values include strings, integers, floats, booleans, `None`, lists, tuples and dictionaries.
  Expressions include indexing, slicing, membership, comparisons, boolean operators, and
  `+`, `-`, `*`, `/`, `//`, and numeric `%`. Identity comparisons are limited to
  `None`. In-place list concatenation takes another list.
- Built-in calls are `len`, `range`, `min`, `max`, `abs`, `sum`, `any`, `all`,
  `sorted`, `enumerate`, `zip`, `str`, `int`, `bool`, `float`, and `isinstance`.
  `str` converts scalar values, `sum` accepts numbers, and `sorted` accepts `reverse`.
  The type argument of `isinstance` accepts `str`, `int`, `float`, `bool`, `list`,
  `tuple`, `dict`, `range`, and tuples of these types.
- String methods are `startswith`, `endswith`, `find`, `rfind`, `count`, `index`,
  `rindex`, `strip`, `lstrip`, `rstrip`, `split`, `rsplit`, `splitlines`,
  `partition`, `rpartition`, `lower`, `upper`, and `casefold`. Lists support
  `append`, `count`, and `index`. Tuples support `count` and `index`. Dictionaries
  support `get`.
- Use `sim` by direct call and `rng` by direct calls to `random`, `randint`, `randrange`,
  `choice` or `uniform`. Methods are available only as direct calls. Attribute access,
  imports, reflective built-ins, string formatting operations, nested functions, lambdas,
  classes, comprehensions, generators and exception handling are outside the subset.

The static checker allows at most 2,048 AST nodes. Runtime guards cap sequence construction
through repetition, concatenation, append and sorting at 1,048,576 items or characters,
cap guarded integers at 4,096 bits, and limit split input to 32,768 characters.

## Process isolation

The worker receives source and sends decisions over standard pipes using JSON. Before running
any bot code it has an empty environment, no inherited descriptors beyond standard streams,
and a hard `RLIMIT_NOFILE=0`. The latter blocks opening files and creating sockets. The AST
allow-list and exact-type method dispatch also exclude APIs for filesystem metadata,
environment access, networking and process creation. The worker runs with `-I -S -B` and
core dumps disabled. It caches the compiled code only. Every decision gets a fresh namespace.

By default, each top-level decision and its simulations can spend 0.3 seconds of CPU time,
one second of wall time, and up to 128 MiB of worker memory. `SandboxLimits` sets these
values. `ITIMER_PROF` and `RLIMIT_CPU` enforce CPU time, and the parent enforces elapsed time.
On Linux, `RLIMIT_AS` caps address space and the parent observes RSS through `/proc`.
The macOS system on which this was tested rejected attempts to set the address-space limit.
On macOS the parent queries worker RSS with `proc_pidinfo` about every 3 ms while awaiting a
decision and kills the worker if it crosses the limit. The polling interval permits transient
overshoot. Size guards bound several eager allocations before they run.

A nested `sandbox-exec` profile failed with `Operation not permitted` on the development Mac.
File and socket acquisition are blocked by the descriptor limit. Other filesystem operations,
including metadata calls that require no descriptor, are excluded by the bot language.
The macOS worker therefore relies on both the validated language and OS resource limits.

## Source perturbation

`perturb_source(source)` renames local identifiers, inserts an `if False: pass` branch,
and normalizes formatting through the Python AST. It preserves the function signature and
the decision logic for a fixed set of inputs. It revalidates the transformed source, so a
rewrite that exceeds the language limits raises `RejectedSource`.

Submitting the transformed program changes the source seen through `me` and `opp`.
A strategy that checks source equality or source text can intentionally change its moves
after a perturbation.
