"""DyCon_Umbra1: UMBRA-lite on the DyCon map / radio machinery (user, 2026-12-11; design docs/UMBRA_IMPLEMENTATION.md, V0).

Agents agree on a scalar **price** per contested entity (resources and the invader) instead of an assignment, and
best-respond at the option level: ``u~_i(e) = Q_i(e) - lambda_i(e)`` over 12 candidate targets (home, 6 resources,
invader, 4 scout anchors). A scripted navigator turns the chosen target into one of the 5 forces; a one-round claim
protocol resolves duplicate choices. Prices: Price-Student per agent (softplus), averaged over K radio rounds per entity;
Price-Teacher on the global state (training only), fitted to hindsight LP duals and distilled into the student.
The COPA A-QMIX mixer is unchanged and mixes the price-adjusted utilities. Patch layer over :mod:`dycon5` (nothing
else edited); results in ``results_umbra1/``. Main arm (V0) only; ablations and the U0 scripted gate are deferred.
"""
