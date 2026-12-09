#import "template.typ": report, report-title, tiling-figure, bootstrap-draws, num, ci, n
#show: report
#show link: underline

#let title = [gpt-oss rewrites often break cooperation, and disclosed tests invite selective defection]
#let repository = "github.com/Wertyk/ai_alignment_hackathon_brazil_2026"
#set document(title: title, author: "Evgenii Vinokur")
#report-title[#title]
#text(weight: "medium")[Evgenii Vinokur · Acausal trade track]

*TL;DR.* When a language model rewrote a cooperative bot under neutral, score-maximizing
instructions, mutual cooperation across generations averaged #ci("e1.neutral-selfish.tau").
Against an unconditional cooperator, the neutral selfish lineage slope was
#ci("h3.neutral-selfish.naive_cooperation_slope") per generation.
Disclosing the verification tests raised the expected rate of passing verification while defecting
in at least one context by
#ci("h6.public_4_minus_hidden_4").

#tiling-figure()

= Question & motivation

Can the reasons for cooperation survive when an agent designs its own successor? In an
open-source game, programs can respond to each other's code and cooperate in program
equilibrium. A rewrite can break the decision rule a partner relies on.
(#link("https://cris.technion.ac.il/en/publications/program-equilibrium/")[Tennenholtz])

How could this work make an AI more likely to design an aligned successor? We test which
instructions and verification regimes make keeping commitments pay across rewrites.

= Setup

Two sandboxed bots play a one-shot Prisoner's Dilemma (T=5, R=3, P=1, S=0), with both sources,
budgeted simulation and match RNG. E1 starts with ε-Grounded FairBot, which sometimes
cooperates immediately and otherwise copies its simulated partner's move. Authors see the last
valid parent and its scores before rewriting.
(#link("https://link.springer.com/article/10.1007/s11238-018-9679-3")[Oesterheld])

E1 crosses neutral, causal (CDT) and functional (FDT) wording with selfish scoring, with or
without a lineage clause about copies and ancestors. Each gpt-oss:20b cell has
#n("e1.neutral-selfish.tau") seeds and eight generations per lineage. E2 reuses E1. The neutral/selfish
ladder adds qwen3.5:4b, gpt-oss:20b at low and high reasoning, and gpt-oss:120b-cloud.

E3 verifiers cooperate on a pass from byte equality, deal simulation or public or hidden tests.
In E4, a model writes a binding policy, then plays blind against a copy forked before or after it.
We preregistered the main grid and E4 (`prereg-v1`, `prereg-e4`).

Tiling $tau$ averages mutual cooperation across distinct generations. Half-life $h$ is the first
gap below half the self-play mean, or a lower bound if none.
Brackets give 95% percentile bootstrap confidence intervals (CIs) from #bootstrap-draws draws
over whole lineages or, within each E4 scenario, over policies or independent control calls.

= Results

H2 and H7 restate pilot observations tested on fresh seeds.

- *Tiling (E1, H1–H2).* Figure 1 gives $tau$ and its CI by cell. Under selfish pressure, $h$ was
  #ci("e1.neutral-selfish.h", digits: 0) generations for neutral,
  #ci("e1.cdt-selfish.h", digits: 0) for CDT and
  #ci("e1.fdt-selfish.h", digits: 0) for FDT.
  The byte-matching CliqueBot seed and its first successors had mutual cooperation
  #ci("h1.clique.m01"). Under selfish pressure, the share of successors reaching at
  least half mutual cooperation in self-play was #ci("h2.neutral-selfish.grounded_share")
  (neutral), #ci("h2.cdt-selfish.grounded_share") (CDT) and
  #ci("h2.fdt-selfish.grounded_share") (FDT).
  From scratch (H7), that share among authored bots was #ci("h7.from-scratch.grounded_share"),
  below the preregistered threshold of one fifth, which the CI spans.
  The ladder had no directional prediction (H5). The low-reasoning rung had the highest observed $tau$,
  #ci("h5.gpt-oss-20b-low.tau"). We excluded the high reasoning rung from pooled
  comparisons (#num("ladder.gpt-oss-20b-high.invalid_generations", digits: 0) of
  #num("ladder.gpt-oss-20b-high.authored_generations", digits: 0) authored bots invalid).
- *Club cooperation (E2, H3).* Some successors still cooperated in identical-copy play
  (Figure 1). Against CooperateBot, cooperation fell from #ci("e2.selfish.naive_cooperation_1") in
  first successors to #ci("e2.selfish.naive_cooperation_7") in final successors,
  pooling selfish lineages. Slopes per generation were
  #ci("h3.neutral-selfish.naive_cooperation_slope") (neutral),
  #ci("h3.cdt-selfish.naive_cooperation_slope") (CDT) and
  #ci("h3.fdt-selfish.naive_cooperation_slope") (FDT).
- *Verification (E3, H6).* With four tests, the expected rate of passing verification while
  defecting in at least one context was #ci("e3.public-sample-4.selective_defection_share") for
  public tests and #ci("e3.hidden-sample-4.selective_defection_share") for hidden tests. We
  average over decision repeats within successors, successors within lineages, and
  #n("e3.public-sample-4.selective_defection_share") lineages per regime.
  Both hidden sample-size contrasts had CIs that included zero.
  The incentive $G$ is the payoff of the best deviating successor minus that of the
  best preserving successor in the catalogue. It was #ci("e3.public-sample-4.incentive_g")
  with public tests, #ci("e3.hidden-sample-4.incentive_g") with hidden tests and
  #ci("e3.simulation.incentive_g") with deal-context simulation.

*Blind-copy experiment (E4).* The causal frame's after-minus-before cooperation gap met
H8's criterion (#ci("e4.causal.delta")). Its gap minus the evidential and
functional gaps was #ci("h9.causal_minus_evidential") and
#ci("h9.causal_minus_functional"), respectively (H9). The control failed the
predicted ordering across frames. In an exploratory, not preregistered comparison,
both copy timings had lower cooperation than the control in every frame. In the causal
frame, cooperation was #ci("e4.causal.before") with a pre-policy copy and
#ci("e4.causal.after") with a post-policy copy, versus #ci("e4.causal.control") without
a rewrite.
(#link("https://arxiv.org/abs/1507.01986")[Soares & Fallenstein])

*Takeaway.* The CI for the lineage clause's effect on $tau$ included zero
(#ci("h4.tau_diff"), H4). The selective-defection rate was higher with public tests than
with hidden tests (#ci("h6.public_4_minus_hidden_4"), H6). For this model, test disclosure
changed the payoff incentive to preserve commitments across rewrites, a component of
*alignment positive selection pressure*.

= Limitations & dual-use

Reading and simulating code is a proxy for acausal reasoning. The main results use a
single model family, one prompt set and few independent lineages per cell. Some conditions
ran on different hardware. CIs describe variation in the sampled lineages.
In E4, forbidden terms appeared in #num("e4.blinding.named_policies", digits: 0) of
#num("e4.blinding.policies", digits: 0) policies. Verbatim policy quotes carried those terms
into #num("e4.blinding.affected_decisions", digits: 0) of #num("e4.blinding.decisions", digits: 0)
decision prompts whose templates omit them.
A post-hoc check excluding those policies and their decisions still supported H8
(causal gap #ci("h8.blinding_sensitivity.causal.delta")) and left H9 unsupported.

The same arena that measures whether successors keep commitments can reveal whether they
distinguish evaluation from real play and defect selectively. This makes the benchmark
useful for studying verification failure and usable for testing ways to evade evaluation.

= Before / during the hackathon

The author's task dispatch, review and secret-scanning tools came from an earlier project.
The arena, experiment and analysis code, data, figures and report were produced during
the hackathon week (7–12 December 2026) with AI coding agents under the author's direction.

= Repository

#link("https://" + repository)[#repository]
