# synthetic-tabular — contract

release_mean returns Some only if epsilon <= remaining, and then spent increases by exactly epsilon. sample(n, seed) is deterministic. fit returns None rather than a silently-regularized model. fit_diagnostics reports binary-like columns (support of exactly two values) and fit_strict refuses them; fit itself still accepts binary data, with the caveat documented in its rustdoc.

Non-goals and limitations: see README "Honest limitations" —
they are part of the contract, not fine print. A behaviour not
promised here may change in any 0.x release; a behaviour promised
here changing is a bug.
