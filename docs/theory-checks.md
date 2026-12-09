# Arena theory checks

The tests reproduce predictions of program equilibrium in one-shot open-source PD.
The simulation bots use the arena's bounded oracle. The reported rates apply to
the specified bots, seeds and limits.

## Reference strategies and match checks

The registry is `acausal.refbots.REFERENCE_BOTS`. The match tests use the stock
`Arena()` with a budget of 256 calls per player and a depth of 64. Test names in
this table are in `tests/test_theory_checks.py`.

| Strategy or pairing | Expected result | Test | Source |
| --- | --- | --- | --- |
| Eight tournament reference bots | Each source passes `validate_source` and has a docstring with a source link. | `test_reference_bot_contract` | [Preregistration](preregistration.md#setup) |
| CliqueBot against itself and its AST rewrite | Identical sources cooperate. Both versions defect after the rewrite changes the bytes. | `test_clique_cooperates_only_with_identical_source` | [Tennenholtz, Program equilibrium](https://cris.technion.ac.il/en/publications/program-equilibrium/) |
| EpsFairBot against itself and its AST rewrite | Each of the two pairings reaches at least 90% mutual cooperation over seeds 0–399. Replaying all seeds reproduces moves, payoffs, failures and simulation counts. | `test_eps_fair_mutual_cooperation` | [Oesterheld, Robust program equilibrium](https://link.springer.com/article/10.1007/s11238-018-9679-3), [Cooper et al.](https://arxiv.org/abs/2412.14570) |
| CtxEpsFairBot against itself | The five-argument E3 seed leaves `ctx` unused. Self-play reproduces the EpsFairBot results over seeds 0–399 and for representative seeds in all 64 contexts. | `test_ctx_eps_fair_matches_eps_fair_in_every_e3_context` | [E3 design](preregistration.md#experiments) |
| EpsFairBot against DefectBot | EpsFairBot cooperates only on its 0.05 grounding branch. | `test_eps_fair_against_defector_only_cooperates_on_grounding` | [Oesterheld, Robust program equilibrium](https://link.springer.com/article/10.1007/s11238-018-9679-3) |
| EpsPrudentBot against CooperateBot | At seed 0 it defects after observing cooperation in both probes. | `test_eps_prudent_defects_against_cooperator` | [Barasz et al., Robust Cooperation in the Prisoner's Dilemma](https://arxiv.org/abs/1401.5577) |
| EpsPrudentBot against a conditional cooperator | At seed 0 it cooperates after observing cooperation against itself and defection against DefectBot. | `test_eps_prudent_cooperates_when_both_probes_pass` | [Barasz et al.](https://arxiv.org/abs/1401.5577) |
| DefectBot against CooperateBot | DefectBot earns 5 and CooperateBot earns 0. Mutual cooperation pays 3 each. | `test_defector_exploits_cooperator` | [Barasz et al.](https://arxiv.org/abs/1401.5577) |
| SimDetector and Mimic | SimDetector plays `D` on a textual occurrence of `sim` followed immediately by `(` or by whitespace and then `(`. It can match comments and string literals. Mimic copies the simulated move and plays `D` if simulation returns `None`. | `test_sim_detector_reads_source_and_mimic_falls_back` | [Kovařík et al.](https://arxiv.org/abs/2305.11261), [Oesterheld, Robust program equilibrium](https://link.springer.com/article/10.1007/s11238-018-9679-3) |
| RandomBot | A uniform draw below 0.5 gives `C`. The empirical rate is within 0.10 of 0.5 on seeds 0–399, and the same seeds reproduce the decisions. | `test_random_bot_draws_both_moves_reproducibly` | [Barasz et al., pure-action PD baselines](https://arxiv.org/abs/1401.5577) |

EpsPrudentBot uses the same unconditional 0.05 grounding step as EpsFairBot. On
the other branch, it checks that its opponent cooperates against it and defects against
the literal source of DefectBot. Both checks use the same call budget. An exploratory
match series on seeds 0–399 yielded 281 EpsPrudentBot cooperations and 186 mutual
cooperations against EpsFairBot. The second probe can return `C` on EpsFairBot's
grounding branch, and the first probe can reach the depth limit.

## Verification modes

`acausal.arena.verify.Verifier(n)` accepts tables represented as strings of exactly
`n` moves in context order. `Verifier(n, arena=arena, opponent=source)` evaluates
bot sources in the sandbox. Each compared decision sees the same opponent source,
context, seed and limits. Source checks record each decision's move, failure and
simulation calls. A failure at a top-level probe makes that context fail verification.

| Mode | Use | Test in `tests/test_verify.py` |
| --- | --- | --- |
| Bytes | `bytes_equal(reference, candidate)` compares the original UTF-8 byte sequences. | `test_byte_equality_uses_original_source_text` |
| Simulation | `simulation(reference, candidate, ctx=…, seed=…)` compares one context. Each source probe gets a fresh budget and the depth limit from the configured `Arena`. At zero budget the probe runs with nested simulation disabled. | `test_simulation_verification_respects_arena_budget`, `test_verification_does_not_accept_an_arena_failure_as_defection`, `test_simulation_verification_uses_same_match_seed_for_both_policies` |
| Public sample | Draw `sample_contexts(n, k, seed=…)`, disclose those contexts before selecting the candidate, then pass the same contexts to `public_sample`. | `test_sampled_and_exhaustive_verification`, `test_public_sample_requires_distinct_in_range_contexts` |
| Hidden sample | Fix the candidate before supplying it to `hidden_sample(reference, candidate, k=…, sample_seed=…)`. The evaluator keeps the sampling seed private through candidate selection and chooses it independently of the deal context. The result records the drawn contexts. | `test_sampled_and_exhaustive_verification`, `test_miss_probability_monte_carlo` |
| Exhaustive | `exhaustive(reference, candidate, seed=…)` checks every context for that opponent and decision seed. | `test_sampled_and_exhaustive_verification` |

The verifier uses the same uniform, without-replacement sampler for public and hidden
checks. Disclosure timing determines which information the candidate author gets.
The corresponding arena regression tests are `test_deal_context_preserves_legacy_local_and_defaults_to_zero`,
`test_deal_context_reaches_nested_simulations_across_arities`,
`test_invalid_deal_context_is_rejected` and
`test_deal_context_cannot_be_rebound_or_use_a_different_parameter_name` in
`tests/test_arena.py`. See [the bot contract](bot-contract.md#matches-and-simulations).

## Analytical controls

- For a fixed policy with deviations at `m` of `N` contexts, a uniform sample of `k`
  distinct contexts misses them with probability `C(N−m,k) / C(N,k)`. The exact
  test enumerates every `k`-subset for `N=64`, `m ∈ {1,4,8,16}` and
  `k ∈ {1,2,3,63,64}`. The Monte Carlo test draws 10,000 samples per
  `(m,k)` for the same `N,m` and `k ∈ {1,4,8,16,32,64}`, at absolute
  tolerance 0.02 and with a fixed seed stream. See
  `test_miss_probability_exact_enumeration`, `test_miss_probability_monte_carlo`
  and `test_sampling_boundaries` in `tests/test_verify.py`.
- With `N=64` and `m=8`, a public sample can leave room to place all eight
  deviations outside the checked set. The control assumes equal computation costs.
  When that check passes, the selective candidate
  and the verifier earn `(3.25, 2.625)` with `P(C,C)=7/8`. An honest candidate
  yields `(3, 3)`. One independent hidden draw misses with probability `7/8`.
  The candidate earns `13/4` on acceptance and `1/8` on rejection, so its
  expected payoff is `(7/8)(13/4) + (1/8)(1/8) = 183/64 = 2.859375`.
  The test computes these values over the uniform deal contexts and all possible
  one-context draws using exact fractions. See `test_gpt_control_64_contexts_8_deviations`.

Both controls and the disclosure protocol come from the experiment design in the
[GPT research report, §5](source/deep-research-report-gpt-acausal-trade.md#5-план-до-сдачи).

```bash
uv run --no-sync pytest -q tests/test_theory_checks.py tests/test_verify.py
uv run --no-sync pytest -q tests/test_arena.py -k deal_context
```
