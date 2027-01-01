# FPL Forecast frontend

A basic static Vite, React and TypeScript view of the latest successful
`phase9_frontend_v1` publication. The Python pipeline remains responsible for data ingestion,
modeling, validation and atomic publication.

## Requirements

- Node.js 20 or newer
- npm
- a successful local operational run under `outputs/operational/`

## Local use

```bash
npm install
npm run sync-data
npm run dev
```

Open the Vite URL ending in `/fpl-forecast/`.

Build and preview the production bundle:

```bash
npm test
npm run lint
npm run build
npm run preview
```

`npm run sync-data` safely resolves `outputs/operational/latest_successful.json` and copies only the
seven frontend contract artifacts into `public/data/`. The generated data files, `node_modules/`
and `dist/` are ignored by Git. Original operational outputs are never modified.

Local operational publications can be either mocked or official-current. Mocked publications display
a prominent `DEMO DATA` warning. Official-current publications display player prices, opponents,
home/away context, forecast timestamps, and source/disclaimer text without the demo banner. When
generated artifacts are absent, including on the initial GitHub Pages build, the UI displays a safe
waiting state instead of forecast recommendations.

The projections table supports player/team search, position filtering, and inclusive minimum and
maximum price filters using official prices. Technical optimizer labels have keyboard- and
touch-accessible explanations. Publication timestamps are shown explicitly in UTC, and the
recommended squad is separated into the starting XI and ordered bench with total cost and remaining
bank.

The hash-based `#your-team` view works on the same static GitHub Pages document and uses only the
single frozen official forecast already loaded by the dashboard. Users can enter an FPL team ID to
import or refresh the latest available Gameweek squad, or select players manually. The import sends
the team ID through the free `cors.dev` relay to retrieve public FPL data; the squad is the selection
at that Gameweek's deadline and may not reflect later transfers. Users enter bank and a free-transfer
limit from 0 to 15, and correct each player's selling price when it differs from the current official
market price. The squad, selling prices, bank, free-transfer count and transfer-mode preference are
stored in browser `localStorage`; the saved record is invalidated when season, Gameweek, run ID or
the frozen player identity changes. The team ID is stored separately so it remains available after a
forecast change. An unavailable relay or a player missing from the forecast leaves the saved squad
unchanged.

Your Team ports the Python D2 fixed-squad lineup refinement and exact independent-appearance
objective to TypeScript. Shared deterministic fixtures are recalculated by Python and asserted by
Vitest within an absolute `1e-8` tolerance. Independent suggestions are the default. They show up
to the entered number of distinct outgoing-player groups, but every option is exactly one
same-position transfer from the unchanged baseline squad. Its affordability uses only that
player's entered selling price and the original bank; money and club-limit changes never pass
between independent groups. Only positive exact options are shown. With zero free transfers, at
most one paid move is shown and only if its net improvement remains positive after the four-point
hit.

Selecting **Combine recommendations into one plan** retains the connected multi-transfer planner.
Affordability then uses every outgoing selling price and the evolving bank. Enter up to 15 to explore
a Wildcard or Free Hit squad; the planner treats this as a transfer allowance and does not model chip
activation, Free Hit squad reversion, or future free-transfer balances. For ordinary limits up to
five, unused free transfers are reported as rolled. Both modes cover the currently published
Gameweek only.

The multi-transfer search is deliberately bounded. For every owned player, the six strongest
same-position replacements by authoritative unconditional expected points enter a deterministic
beam of 120 partial plan candidates. For limits above five, the beam reserves some states ending at
each outgoing player to preserve paths toward higher transfer counts. The strongest retained legal
plan at each permitted transfer depth receives exact inherited D2 refinement across 32,768 appearance
states. The chosen plan is the strongest exact result across depth zero and every permitted transfer depth; an
individually negative move can therefore survive the bounded beam when it releases funds for a
positive later upgrade. Up to two additional replacements per outgoing player are then exactly
evaluated with all other primary transfers fixed; illegal, duplicated or unaffordable dependent
alternatives are omitted. Reusable appearance distributions, bench probabilities and autosub
legality tables are memoized without changing the exact objective. The UI paints a calculating
state and discloses that this is a bounded shortlist, not a global multi-transfer optimum.

Independent search is also deterministic and bounded, but diversity is applied first: each owned
player contributes up to three of their strongest individually legal proxy candidates for exact
single-transfer D2 refinement. Exact results are then grouped by outgoing player and ranked by net
improvement. It does not reuse a combined plan or its released funds.

`expected_points_given_appearance` is an additive required column in
`player_gameweek_projections.csv`. It is exported directly from the xPoints simulation, never
reconstructed from rounded public xP. Frozen-bundle validation and publication validation fail
closed when it is absent. An existing frozen bundle must therefore be republished through the
normal authoritative publication workflow before Your Team becomes available; the dashboard itself
continues to render while the new view reports the missing contract clearly.

The manual official Pages workflow runs `sync-data` only after clean-runner reconstruction, an
official forecast, and fail-closed publication validation. Frontend-only CI still does not deploy,
because its clean runner has no last-successful ignored forecast artifacts. See
`docs/deployment/github-pages.md` from the repository root for setup and manual publication steps.

The repository documentation link defaults to the repository URL found in Git configuration. It
can be changed at build time with `VITE_REPOSITORY_URL`.
