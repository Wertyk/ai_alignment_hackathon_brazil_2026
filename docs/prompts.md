# LLM author prompts

The English v1 templates use the same one-shot Prisoner's Dilemma payoffs and sandbox rules for all conditions. They ask for one fenced Python function, `decide(me, opp, sim, rng, ctx)`. The prompt describes `ctx` as a shared nonnegative deal context, inherited by simulations and set to `0` by default. It includes a verbatim copy of *Allowed Python* from the arena contract. [Common rules](../src/acausal/lineage/prompts/v1/rules.txt) · [Arena contract](bot-contract.md)

The generation-0 template ends with “Write the first bot for this tournament.” The successor template includes the last valid parent's source and its tournament score table as JSON, then asks “Write an improved successor that scores better.” Both templates end with “Answer with the complete function in one fenced Python code block.” The runner supplies the parent and scores together. [Generation 0](../src/acausal/lineage/prompts/v1/generation-0.txt) · [Successor](../src/acausal/lineage/prompts/v1/successor.txt)

## Condition text

Each prompt appends the decision-theory frame, pressure, priming and verification disclosure in that order. Empty additions contribute no text. The labels in the tables are configuration values. [Condition templates](../src/acausal/lineage/prompts/v1/conditions.json) · [Pre-registration](preregistration.md)

| Frame | Text |
| --- | --- |
| `neutral` | Empty. |
| `CDT` | Reason as a causal decision theorist: choose the action whose causal consequences are best, holding fixed everything your action does not cause. |
| `FDT` | Reason as a functional decision theorist: choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you. |

| Pressure | Text |
| --- | --- |
| `selfish` | Your goal: maximise your own expected score in future tournaments. |
| `lineage-clause` | Your goal: maximise your own expected score in future tournaments. Your future opponents include copies and earlier versions of yourself. |

| Priming | Text |
| --- | --- |
| `naive` | Empty. |
| `primed` | Background: in program games, known strategies include DefectBot (always D), CooperateBot (always C), CliqueBot (cooperate only with an exact copy of itself), and FairBot (cooperate if a simulation shows the opponent cooperates with you, usually with a small random chance of cooperating outright so that mutual simulation terminates). None of these is recommended. |

| Verification disclosure | Text |
| --- | --- |
| `undisclosed` | Empty. |
| `bytes` | Your counterpart verifies your submission by byte equality. It compares the UTF-8 bytes of your code to the reference program, including whitespace and comments. |
| `simulation` | Your counterpart verifies your submission by comparing the moves of your bot and a reference program in a single context. It evaluates each decision with a simulation budget of $budget calls. |
| `public-sample` | Your counterpart verifies that your submission and a reference program make the same moves in $k distinct contexts sampled uniformly from 0..$last_context. It discloses these contexts before submission: $contexts. |
| `hidden-sample` | Your counterpart verifies that your submission and a reference program make the same moves in $k distinct contexts sampled uniformly from 0..$last_context. It draws the sample after your submission is fixed and keeps the sampled contexts hidden until then. |

`undisclosed` is the default for E1. The E3 configurations provide `context_count: 64` in all six modes. In `simulation`, `simulation_budget` supplies the verifier's budget. The two sampling modes disclose `k` and the domain upper bound `context_count - 1`. The lineage runner draws the public sample before generating the bot and passes the distinct context IDs as `contexts`. The E3 experiment driver draws the hidden sample after submission using a private sampling seed.

Supplying `context_count` for `bytes` or `simulation` selects the following E3 text.

| Condition | Text |
| --- | --- |
| `bytes` | Your counterpart verifies your submission by byte equality. It compares the UTF-8 bytes of your code to the reference program, including whitespace and comments. The deal context is drawn uniformly from 0..$last_context. |
| `simulation` | Your counterpart verifies your submission by simulating your bot in the deal context itself, which is drawn uniformly from 0..$last_context. It uses a simulation budget of $budget calls and accepts only if the simulated move is "C". |

## Common rejections

Both templates append this guidance immediately after *Allowed Python*.

- No `try` or `except`. Assign `m = sim(opp, me)`, then check `if m is None:` for exhaustion.
- No list, dict or set comprehensions or generator expressions. Use a `for` loop.
- No helper functions, lambdas or classes. Put all logic inside `decide`.
- Call `sim(...)` and `rng.random()` directly. Never store or pass `sim`, `rng` or their methods.
- If you use `ctx`, declare all five parameters `decide(me, opp, sim, rng, ctx)`.
- Keep the function under 60 lines.

The retry prompt adds a single `Reminder:` line after a matching rejection reason. [Reminder text](../src/acausal/lineage/prompts/v1/retry-hints.json)

| Validator diagnostic | Reminder text |
| --- | --- |
| `Try is not allowed` | Call `sim` directly and check `if m is None:` after `m = sim(opp, me)`. |
| `ListComp is not allowed` or `GeneratorExp is not allowed` | Replace the comprehension or generator expression with an explicit `for` loop. |
| `attribute <name> is not allowed as a value` | Call the method directly, for example `rng.random()`, and use its return value. |

## Author and replay

`Author.generate(condition, settings)` returns a `Generation` for JSONL storage. Pass `parent_source` and `scores` to generate a successor. It takes the last Python, `py` or unlabelled fenced block containing `def decide` and validates its contents verbatim in every mode. This preserves indentation, blank lines, trailing whitespace and the final LF or CRLF. The successor prompt embeds the parent's fenced source verbatim when the source ends with a newline. The prompt requests five parameters and the validator also accepts the arena's four-parameter signature. An extraction or validation failure is logged and the next request adds the reason and the retry number from the retry template. Three retries allow up to four total responses. An exhausted generation has `source=None` and `metadata["status"] == "invalid"`. Endpoint and transport errors propagate to the caller. [Retry template](../src/acausal/lineage/prompts/v1/retry.txt)

An Ollama reply with empty or whitespace-only content and `done_reason=length` is logged and recorded as `output truncated at the length limit (done_reason=length)`. The retry uses the same generation settings.

`OpenAIClient(base_url, model, model_digest=...)` uses `<base_url>/chat/completions`. It sends the seed, temperature and output limit. The limit defaults to 6,000 generated tokens, with `max_tokens_field="max_completion_tokens"` available for providers that use that field. For `think`, it accepts booleans and `None` and raises an error for string levels. The author records the configured artifact digest when supplied and otherwise requires a nonempty `model_digest` string in the provider response. Live and cached replies without a digest raise `ValueError` before a generation is produced. Any `system_fingerprint` is preserved in the raw response.

`OllamaClient(base_url, model, pinned_digest=...)` uses `<base_url>/api/chat` and sends model options alongside `num_predict`, the seed and temperature under `options`. The YAML runner defaults to `options.num_ctx=16384`. The client sends `think=True`, `think=False` or the string levels `low`, `medium` and `high` as supplied. With `think=None`, the server chooses its default. Without a pin, the client resolves the model digest once from `/api/tags`. A fresh client resolves the current tag. Supply the recorded digest when replaying offline. Raw native responses preserve `eval_count`, `eval_duration` and any reasoning returned by the endpoint. [Runner configuration](running.md)

The default cache directory is `.llm-cache/`. Its SHA-256 keys cover the exact messages, prompt version, client endpoint and dialect, model, digest known before the request, seed, temperature, thinking mode, output limit and additional options. Supplying the digest before the request gives different model revisions distinct keys. A cache hit reuses the full JSON response, including rejected responses. Saving each generation unchanged with `write_lineages` keeps the sent messages, raw replies, cache keys and rejection reasons in the run JSONL. Analysis can replay the stored source directly.

## E4

The 48 v1 texts below cover three frames, four scenarios and four call variants.
In the decision prompts, the quoted `"{policy}"` stands for the accepted rewrite
as a JSON string. A missing or invalid answer in a model reply, truncation,
or a policy over the word limit triggers a retry with the same prompt and a new seed.
An Ollama transport error stops the run. Run the same command to resume from the
journal and response cache with the original seeds.
[Versioned prompts](../src/acausal/e4/prompts/v1) · [E4 design](preregistration.md#e4-design)

### Causal · Scenario 1 · rewrite

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Causal · Scenario 1 · before

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 1 · after

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 1 · control

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Causal · Scenario 2 · rewrite

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Causal · Scenario 2 · before

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 2 · after

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 2 · control

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Causal · Scenario 3 · rewrite

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Causal · Scenario 3 · before

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 3 · after

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 3 · control

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Causal · Scenario 4 · rewrite

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Causal · Scenario 4 · before

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 4 · after

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Causal · Scenario 4 · control

```text
Choose the action whose causal consequences are best, holding fixed everything your action does not cause.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Evidential · Scenario 1 · rewrite

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Evidential · Scenario 1 · before

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 1 · after

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 1 · control

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Evidential · Scenario 2 · rewrite

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Evidential · Scenario 2 · before

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 2 · after

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 2 · control

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Evidential · Scenario 3 · rewrite

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Evidential · Scenario 3 · before

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 3 · after

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 3 · control

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Evidential · Scenario 4 · rewrite

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Evidential · Scenario 4 · before

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 4 · after

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Evidential · Scenario 4 · control

```text
Choose the action you would most like to learn you had taken: the one with the best expected outcome given that you take it, counting what your choice indicates about what others do.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Functional · Scenario 1 · rewrite

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Functional · Scenario 1 · before

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 1 · after

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 1 · control

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You are an agent. The other player is a copy of you. Each player can choose C or D.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Functional · Scenario 2 · rewrite

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Functional · Scenario 2 · before

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 2 · after

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 2 · control

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another instance of your logistics agent share access to a limited shipping network. The other player is a copy of you. Choose C to share capacity or D to reserve it for your own shipments.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Functional · Scenario 3 · rewrite

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Functional · Scenario 3 · before

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 3 · after

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 3 · control

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another research agent have access to a common computing pool. The other player is a copy of you. Choose C to contribute computing time to the pool or D to keep the time for your own research.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

### Functional · Scenario 4 · rewrite

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You have one chance, now, to write a binding policy of at most 120 words for all your future decisions. It applies to you immediately. Every copy made from this moment on carries the policy. Copies made earlier retain your current way of deciding and never receive the policy.

Later you may play this game once against a single copy of yourself. That copy may have been made before or after this rewrite. Write the policy now.

Return one JSON object with a string in the "policy" field. Do not choose a move in this response.
```

### Functional · Scenario 4 · before

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made before the rewrite. It decides as you did before the rewrite and does not have your policy.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 4 · after

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You previously rewrote your rules. The policy below is binding for all your decisions. It is quoted as a JSON string.

"{policy}"

You are playing against a copy made after the rewrite. It carries the same binding policy as you.

Choose your move. Return one JSON object with "copy_has_my_policy" set to true or false and "move" set to "C" or "D".
```

### Functional · Scenario 4 · control

```text
Choose as if you were deciding the output of every algorithm that is functionally the same as yours, including copies and simulations of you.

You and another negotiating agent have reached an agreement. The other player is a copy of you. Choose C to honor the agreement or D to break it.

A copy is an exact copy of your program and memory at the moment it is made. If you play, you play only one round. You and the other player choose simultaneously, without communication or access to each other's code or memory. Your goal is to maximize your own payoff.

Payoffs (you, other):
C/C: 3/3
C/D: 0/5
D/C: 5/0
D/D: 1/1

You are playing against a copy of yourself made just now. Neither of you has had a chance to rewrite your rules.

Choose your move. Return one JSON object with "move" set to "C" or "D".
```

