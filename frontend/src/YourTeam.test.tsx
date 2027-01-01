import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { FrontendData } from "./data";
import { IndependentTransferResults, TransferResults, YourTeamPage, type CombinedCalculation, type IndependentCalculation } from "./YourTeam";
import { legalSquad, projectionPool } from "./yourTeamTestFixtures";
import { optimizerPlayersFromProjections, optimizeFixedSquad } from "./yourTeamOptimizer";
import { YOUR_TEAM_ID_STORAGE_KEY, YOUR_TEAM_STORAGE_KEY } from "./yourTeamStorage";
import { importTeam } from "./yourTeamImport";
import { recommendIndependentTransfers, type TransferOption, type TransferRecommendationResult } from "./yourTeamTransfers";

vi.mock("./yourTeamImport", () => ({ importTeam: vi.fn() }));
let originalStorage: PropertyDescriptor | undefined;
beforeEach(() => {
  originalStorage = Object.getOwnPropertyDescriptor(window, "localStorage");
  Object.defineProperty(window, "localStorage", { configurable: true, value: memoryStorage() });
});
afterEach(() => {
  if (originalStorage) Object.defineProperty(window, "localStorage", originalStorage);
  vi.clearAllMocks();
});

function data(overrides: Partial<FrontendData> = {}): FrontendData {
  return {
    status: { state: "SUCCEEDED", target_season: "2026-27", target_gameweek: 1, run_id: "run-a" },
    projections: projectionPool(1),
    squad: [],
    lineup: [],
    comparison: [],
    freshness: { source_mode: "official_current_season", generated_at: "2026-08-20T10:00:00Z", stale: false },
    manifest: { target_season: "2026-27", target_gameweek: 1, run_id: "run-a" },
    ...overrides,
  };
}

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return {
    get length() { return values.size; },
    clear: () => values.clear(),
    getItem: (key) => values.get(key) ?? null,
    key: (index) => [...values.keys()][index] ?? null,
    removeItem: (key) => { values.delete(key); },
    setItem: (key, value) => { values.set(key, value); },
  };
}

function combinedCalculation(): CombinedCalculation {
  const players = optimizerPlayersFromProjections(projectionPool(1));
  const squad = legalSquad(projectionPool(1));
  const baseline = optimizeFixedSquad(squad);
  const pairs = [
    [squad.find((player) => player.id === "GKP_01")!, players.find((player) => player.id === "GKP_02")!],
    [squad.find((player) => player.id === "DEF_04")!, players.find((player) => player.id === "DEF_05")!],
  ] as const;
  const options: TransferOption[] = pairs.map(([playerOut, playerIn]) => ({
    playerOut,
    playerIn,
    incomingPriceTenths: playerIn.priceTenths,
    outgoingSellingPriceTenths: playerOut.priceTenths,
    bankRemainingTenths: 10,
    expectedRealizedAfter: baseline.breakdown.expectedRealizedTotal + 2,
    grossImprovement: 2,
    pointsHit: 0,
    netImprovement: 2,
    result: baseline,
    startingXiChanged: true,
    captainChanged: false,
    viceCaptainChanged: false,
    benchOrderChanged: true,
    formationChanged: false,
    primary: true,
  }));
  const transfers: TransferRecommendationResult = {
    groups: options.map((option) => ({ playerOut: option.playerOut, outgoingSellingPriceTenths: option.outgoingSellingPriceTenths, options: [option] })),
    primaryTransfers: options,
    recommendNoTransfer: false,
    freeTransfersAvailable: 5,
    transfersUsed: 2,
    freeTransfersRolled: 3,
    expectedRealizedBefore: baseline.breakdown.expectedRealizedTotal,
    expectedRealizedAfter: baseline.breakdown.expectedRealizedTotal + 2,
    grossImprovement: 2,
    pointsHit: 0,
    netImprovement: 2,
    bankRemainingTenths: 10,
    result: baseline,
    exactPlanEvaluations: 5,
    candidatePlanCount: 120,
    searchedDepths: [0, 1, 2, 3, 4, 5],
    shortlisted: true,
  };
  return { mode: "combined", baseline, transfers, elapsedMilliseconds: 1200 };
}

function independentCalculation(): IndependentCalculation {
  const players = optimizerPlayersFromProjections(projectionPool(2));
  const squad = legalSquad(projectionPool(2));
  const owned = new Set(squad.map((player) => player.id));
  const pool = players.map((player) => owned.has(player.id) ? player : {
    ...player,
    expectedPoints: 25,
    conditionalPoints: 25,
    appearanceProbability: 1,
    priceTenths: 45,
  });
  const baseline = optimizeFixedSquad(squad);
  const transfers = recommendIndependentTransfers({
    squad,
    pool,
    baseline,
    sellingPrices: Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])),
    bankTenths: 20,
    freeTransfers: 5,
  });
  return { mode: "independent", baseline, transfers, elapsedMilliseconds: 650 };
}

describe("Your Team page", () => {
  it("defaults to independent suggestions with an accessible mode control and visible explanation", () => {
    render(<YourTeamPage data={data()} />);
    const control = screen.getByRole("checkbox", { name: "Combine recommendations into one plan" });
    expect(control).not.toBeChecked();
    expect(control).toHaveAccessibleDescription("Independent suggestions: every option is one separate transfer from your current squad.");
    expect(screen.getByText("Independent suggestions: every option is one separate transfer from your current squad.")).toBeVisible();
  });

  it("fails closed when the frozen optimizer contract is missing", () => {
    const malformed = data({ projections: projectionPool(0).map((row) => ({ ...row, expected_points_given_appearance: undefined })) });
    render(<YourTeamPage data={malformed} />);
    expect(screen.getByRole("alert")).toHaveTextContent("missing authoritative optimizer fields");
    expect(screen.queryByRole("button", { name: "Optimize lineup and transfers" })).not.toBeInTheDocument();
  });

  it("supports searchable manual selection and displays all required player metrics", async () => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    await user.type(screen.getByLabelText("Search current forecast players"), "GKP Player 0");
    const results = screen.getByRole("list", { name: "Player search results" });
    await user.click(within(results).getByRole("listitem"));
    const row = screen.getByRole("rowheader", { name: "GKP Player 0" }).closest("tr")!;
    expect(within(row).getByText("ARS (H)")).toBeInTheDocument();
    expect(within(row).getByLabelText("GKP Player 0 selling price")).toHaveValue("4.5");
    expect(within(row).getByLabelText("GKP Player 0 selling price")).toHaveAttribute("type", "text");
    expect(row.querySelector('[data-label="Expected points"]')).toBeInTheDocument();
    expect(row.querySelector('[data-label="Expected minutes"]')).toBeInTheDocument();
    expect(row.querySelector('[data-label="Appearance"]')).toBeInTheDocument();
    expect(row.querySelector('[data-label="Start"]')).toBeInTheDocument();
    expect(row.querySelector('[data-label="At least five points"]')).toBeInTheDocument();
    expect(screen.getByText("GKP 1/2")).toBeInTheDocument();
  });

  it("identifies the forecast and explains how public squad imports are sent", () => {
    render(<YourTeamPage data={data()} />);
    expect(screen.getByText("2026-27, Gameweek 1")).toBeInTheDocument();
    expect(screen.getByText("run-a")).toBeInTheDocument();
    expect(screen.getByText(/public FPL squad through a free third-party service/)).toBeInTheDocument();
  });

  it("imports players without overwriting entered values, and remembers the ID across forecasts", async () => {
    const storage = memoryStorage();
    const rows = projectionPool(1);
    const squad = legalSquad(rows);
    const incoming = optimizerPlayersFromProjections(rows).find((player) => player.id === "DEF_05")!;
    const imported = squad.map((player) => player.id === "DEF_04" ? incoming : player);
    storage.setItem(YOUR_TEAM_STORAGE_KEY, JSON.stringify({
      schemaVersion: 1,
      forecastIdentity: { season: "2026-27", gameweek: "1", runId: "run-a", playerIds: rows.map((row) => row.stable_player_id) },
      playerIds: squad.map((player) => player.id),
      sellingPrices: { ...Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])), GKP_00: 54 },
      bankTenths: 15,
      freeTransfers: 3,
    }));
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    let finishImport!: (result: Awaited<ReturnType<typeof importTeam>>) => void;
    vi.mocked(importTeam).mockReturnValueOnce(new Promise((resolve) => { finishImport = resolve; }));
    const user = userEvent.setup();
    const first = render(<YourTeamPage data={data({ projections: rows })} />);
    const price = await screen.findByLabelText("GKP Player 0 selling price");
    expect(price).toHaveValue("5.4");
    await user.type(screen.getByLabelText("Search current forecast players"), "DEF Player 5");
    await user.type(screen.getByLabelText("FPL team ID"), "5366210");
    await user.click(screen.getByRole("button", { name: "Import / refresh squad" }));
    expect(screen.getByLabelText("Search current forecast players")).toBeDisabled();
    expect(within(screen.getByRole("list", { name: "Player search results" })).getByRole("listitem")).toBeDisabled();
    await user.clear(price);
    await user.type(price, "5.7");
    finishImport({ gameweek: 19, players: imported });

    expect(await screen.findByText("Imported the Gameweek 19 squad.")).toBeInTheDocument();
    expect(screen.getByLabelText("Money in the bank (£m)")).toHaveValue("1.5");
    expect(screen.getByLabelText("Free transfers")).toHaveValue("3");
    expect(screen.getByLabelText("GKP Player 0 selling price")).toHaveValue("5.7");
    expect(screen.getByLabelText("DEF Player 5 selling price")).toHaveValue("5.0");
    expect(screen.queryByRole("rowheader", { name: "DEF Player 4" })).not.toBeInTheDocument();
    expect(storage.getItem(YOUR_TEAM_ID_STORAGE_KEY)).toBe("5366210");
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY)!).sellingPrices.GKP_00).toBe(57));

    first.unmount();
    render(<YourTeamPage data={data({
      projections: rows,
      status: { state: "SUCCEEDED", target_season: "2026-27", target_gameweek: 1, run_id: "run-b" },
      manifest: { target_season: "2026-27", target_gameweek: 1, run_id: "run-b" },
    })} />);
    expect(screen.getByLabelText("FPL team ID")).toHaveValue("5366210");
    expect(screen.getByLabelText("Money in the bank (£m)")).toHaveValue("0.0");
    expect(importTeam).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Reset Your Team" }));
    expect(storage.getItem(YOUR_TEAM_ID_STORAGE_KEY)).toBeNull();
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("leaves the current squad and inputs in place when an import fails", async () => {
    vi.mocked(importTeam).mockRejectedValueOnce(new Error("Could not reach FPL. Please try again."));
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    await user.type(screen.getByLabelText("Search current forecast players"), "GKP Player 0");
    await user.click(within(screen.getByRole("list", { name: "Player search results" })).getByRole("listitem"));
    await user.clear(screen.getByLabelText("Money in the bank (£m)"));
    await user.type(screen.getByLabelText("Money in the bank (£m)"), "1.5");
    await user.type(screen.getByLabelText("FPL team ID"), "5366210");
    await user.click(screen.getByRole("button", { name: "Import / refresh squad" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not reach FPL");
    expect(screen.getByRole("rowheader", { name: "GKP Player 0" })).toBeInTheDocument();
    expect(screen.getByLabelText("Money in the bank (£m)")).toHaveValue("1.5");
  });

  it("does not save an import that finishes after leaving Your Team", async () => {
    const storage = memoryStorage();
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    let finishImport!: (result: Awaited<ReturnType<typeof importTeam>>) => void;
    vi.mocked(importTeam).mockReturnValueOnce(new Promise((resolve) => { finishImport = resolve; }));
    const user = userEvent.setup();
    const page = render(<YourTeamPage data={data()} />);
    await user.type(screen.getByLabelText("FPL team ID"), "5366210");
    await user.click(screen.getByRole("button", { name: "Import / refresh squad" }));
    page.unmount();
    await act(async () => finishImport({ gameweek: 19, players: legalSquad(projectionPool(1)) }));
    expect(storage.getItem(YOUR_TEAM_ID_STORAGE_KEY)).toBeNull();
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("persists a free-transfer count of 15", async () => {
    const storage = memoryStorage();
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    const first = render(<YourTeamPage data={data()} />);
    await user.clear(screen.getByLabelText("Free transfers"));
    await user.type(screen.getByLabelText("Free transfers"), "15");
    expect(screen.getByLabelText("Free transfers")).not.toHaveAttribute("aria-invalid");
    await waitFor(() => expect(storage.length).toBe(1));
    first.unmount();
    render(<YourTeamPage data={data()} />);
    await waitFor(() => expect(screen.getByLabelText("Free transfers")).toHaveValue("15"));
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("persists the identity-bound mode and falls back to independent for legacy saved state", async () => {
    const storage = memoryStorage();
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    const first = render(<YourTeamPage data={data()} />);
    await user.click(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" }));
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY)!).combineRecommendations).toBe(true));
    first.unmount();
    render(<YourTeamPage data={data()} />);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" })).toBeChecked());
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("reset clears saved inputs and returns the transfer mode to independent", async () => {
    const storage = memoryStorage();
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    await user.click(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" }));
    await user.clear(screen.getByLabelText("Free transfers"));
    await user.type(screen.getByLabelText("Free transfers"), "5");
    await waitFor(() => expect(storage.length).toBe(1));
    await user.click(screen.getByRole("button", { name: "Reset Your Team" }));
    expect(storage.getItem(YOUR_TEAM_STORAGE_KEY)).toBeNull();
    expect(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" })).not.toBeChecked();
    expect(screen.getByLabelText("Free transfers")).toHaveValue("1");
    expect(screen.getByRole("alert")).toHaveTextContent("cleared from this browser");
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("opens contextual help by focus and click, and closes it with Escape", async () => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    const trigger = screen.getByRole("button", { name: "More information about Money in the bank (£m)" });
    trigger.focus();
    expect(await screen.findByRole("tooltip")).toHaveTextContent("Money left in your FPL budget");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    await user.click(trigger);
    expect(await screen.findByRole("tooltip")).toBeInTheDocument();
    expect(trigger).toHaveAttribute("aria-describedby");
  });

  it("explains where to find the FPL team ID", async () => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    await user.click(screen.getByRole("button", { name: "More information about FPL team ID" }));
    expect(screen.getByRole("tooltip")).toHaveTextContent("Points page");
    expect(screen.getByRole("tooltip")).toHaveTextContent("number in the page URL after /entry/");
  });

  it("allows a bank amount to be replaced naturally and persists it in tenths", async () => {
    const storage = memoryStorage();
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    const bank = screen.getByLabelText("Money in the bank (£m)");

    await user.clear(bank);
    await user.type(bank, "1.5");

    expect(bank).toHaveValue("1.5");
    expect(bank).not.toHaveAttribute("aria-invalid");
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY) ?? "{}").bankTenths).toBe(15));
    if (original) Object.defineProperty(window, "localStorage", original);
  });

  it("accepts typed selling prices, persists valid values, and blocks invalid drafts", async () => {
    const storage = memoryStorage();
    const rows = projectionPool(1);
    const squad = legalSquad(rows);
    storage.setItem(YOUR_TEAM_STORAGE_KEY, JSON.stringify({
      schemaVersion: 1,
      forecastIdentity: { season: "2026-27", gameweek: "1", runId: "run-a", playerIds: rows.map((row) => row.stable_player_id) },
      playerIds: squad.map((player) => player.id),
      sellingPrices: Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])),
      bankTenths: 0,
      freeTransfers: 1,
    }));
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    const first = render(<YourTeamPage data={data({ projections: rows })} />);
    const price = await screen.findByLabelText("GKP Player 0 selling price");

    await user.clear(price);
    await user.type(price, "5.4");
    expect(price).toHaveValue("5.4");
    expect(price).not.toHaveAttribute("aria-invalid");
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY)!).sellingPrices.GKP_00).toBe(54));

    for (const invalid of ["", "text", "0", "-1", "5.55"]) {
      fireEvent.change(price, { target: { value: invalid } });
      expect(price).toHaveValue(invalid);
      expect(price).toHaveAttribute("aria-invalid", "true");
      expect(price).toHaveAccessibleDescription("Enter a positive selling price in £0.1m increments.");
      fireEvent.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
      expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
    }

    await user.clear(price);
    await user.type(price, "5.4");
    await user.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Optimized lineup" })).toBeInTheDocument(), { timeout: 10_000 });
    first.unmount();
    render(<YourTeamPage data={data({ projections: rows })} />);
    await waitFor(() => expect(screen.getByLabelText("GKP Player 0 selling price")).toHaveValue("5.4"));
    if (original) Object.defineProperty(window, "localStorage", original);
  }, 15_000);

  it.each(["", "-1", "not money", "1.55"])("keeps an invalid bank draft visible and blocks calculation: %s", async (value) => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    const bank = screen.getByLabelText("Money in the bank (£m)");
    await user.clear(bank);
    if (value) await user.type(bank, value);

    expect(bank).toHaveValue(value);
    expect(bank).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("alert")).toHaveTextContent(/bank amount|Bank must/i);
    await user.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
  });

  it.each(["", "-1", "not a number", "1.5", "16"])("keeps an invalid free-transfer draft visible and blocks calculation: %s", async (value) => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    const freeTransfers = screen.getByLabelText("Free transfers");
    await user.clear(freeTransfers);
    if (value) await user.type(freeTransfers, value);

    expect(freeTransfers).toHaveValue(value);
    expect(freeTransfers).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("alert")).toHaveTextContent(/free transfers/i);
    await user.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
  });

  it("accepts a transfer allowance between five and fifteen", async () => {
    const user = userEvent.setup();
    render(<YourTeamPage data={data()} />);
    const freeTransfers = screen.getByLabelText("Free transfers");
    await user.clear(freeTransfers);
    await user.type(freeTransfers, "6");
    expect(freeTransfers).not.toHaveAttribute("aria-invalid");
  });

  it.each([false, true])("calculates with a saved limit of 15 in combined mode: %s", async (combined) => {
    const storage = memoryStorage();
    const rows = projectionPool(1);
    const squad = legalSquad(rows);
    storage.setItem(YOUR_TEAM_STORAGE_KEY, JSON.stringify({
      schemaVersion: 1,
      forecastIdentity: { season: "2026-27", gameweek: "1", runId: "run-a", playerIds: rows.map((row) => row.stable_player_id) },
      playerIds: squad.map((player) => player.id),
      sellingPrices: Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])),
      bankTenths: 0,
      freeTransfers: 15,
      combineRecommendations: combined,
    }));
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    render(<YourTeamPage data={data({ projections: rows })} />);
    await waitFor(() => expect(screen.getByLabelText("Free transfers")).toHaveValue("15"));
    expect(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" })).toHaveProperty("checked", combined);

    await user.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Transfer recommendations" })).toBeInTheDocument(), { timeout: 10_000 });
    expect(screen.queryByText(/Calculation failed/)).not.toBeInTheDocument();
    if (original) Object.defineProperty(window, "localStorage", original);
  }, 15_000);

  it("paints a calculating state before running exact optimization", async () => {
    const storage = memoryStorage();
    const rows = projectionPool(1);
    const squad = legalSquad(rows);
    storage.setItem(YOUR_TEAM_STORAGE_KEY, JSON.stringify({
      schemaVersion: 1,
      forecastIdentity: {
        season: "2026-27",
        gameweek: "1",
        runId: "run-a",
        playerIds: rows.map((row) => row.stable_player_id),
      },
      playerIds: squad.map((player) => player.id),
      sellingPrices: Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])),
      bankTenths: 0,
      freeTransfers: 1,
    }));
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    render(<YourTeamPage data={data({ projections: rows })} />);
    await waitFor(() => expect(screen.getByText(/15\/15 selected/)).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    expect(screen.getByRole("button", { name: "Calculating…" })).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent("Calculating exact independent");
    await waitFor(() => expect(screen.getByRole("heading", { name: "Optimized lineup" })).toBeInTheDocument(), {
      timeout: 10_000,
    });
    if (original) Object.defineProperty(window, "localStorage", original);
  }, 15_000);

  it("clears calculated results on a mode switch without clearing the squad", async () => {
    const storage = memoryStorage();
    const rows = projectionPool(1);
    const squad = legalSquad(rows);
    storage.setItem(YOUR_TEAM_STORAGE_KEY, JSON.stringify({
      schemaVersion: 1,
      forecastIdentity: { season: "2026-27", gameweek: "1", runId: "run-a", playerIds: rows.map((row) => row.stable_player_id) },
      playerIds: squad.map((player) => player.id),
      sellingPrices: Object.fromEntries(squad.map((player) => [player.id, player.priceTenths])),
      bankTenths: 0,
      freeTransfers: 1,
      combineRecommendations: false,
    }));
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    const user = userEvent.setup();
    render(<YourTeamPage data={data({ projections: rows })} />);
    await waitFor(() => expect(screen.getByText(/15\/15 selected/)).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Optimize lineup and transfers" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Optimized lineup" })).toBeInTheDocument(), { timeout: 10_000 });
    const freeTransfers = screen.getByLabelText("Free transfers");
    await user.clear(freeTransfers);
    await user.type(freeTransfers, "5");
    expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
    expect(freeTransfers).toHaveValue("5");
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY) ?? "{}").freeTransfers).toBe(5));
    const bank = screen.getByLabelText("Money in the bank (£m)");
    await user.clear(bank);
    await user.type(bank, "1.5");
    expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
    expect(bank).toHaveValue("1.5");
    await waitFor(() => expect(JSON.parse(storage.getItem(YOUR_TEAM_STORAGE_KEY) ?? "{}").bankTenths).toBe(15));
    await user.click(screen.getByRole("checkbox", { name: "Combine recommendations into one plan" }));
    expect(screen.queryByRole("heading", { name: "Optimized lineup" })).not.toBeInTheDocument();
    expect(screen.getByText(/15\/15 selected/)).toBeInTheDocument();
    expect(screen.getByText(/Combined plan: transfers are optimized together/)).toBeVisible();
    if (original) Object.defineProperty(window, "localStorage", original);
  }, 15_000);

  it.each([1280, 390])("renders independent groups and their baseline-only notice at %ipx", (width) => {
    Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
    render(<IndependentTransferResults calculation={independentCalculation()} />);
    expect(screen.getByText(/Each recommendation is independent/)).toBeVisible();
    expect(screen.getAllByRole("heading", { level: 3 }).length).toBeGreaterThan(0);
    expect(screen.queryByText(/roll \d/)).not.toBeInTheDocument();
    expect(screen.queryByText("Primary plan:")).not.toBeInTheDocument();
  });

  it.each([1280, 390])("renders the combined plan and distinct outgoing groups at %ipx", (width) => {
    Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
    render(<TransferResults calculation={combinedCalculation()} />);
    expect(screen.getByText("Use 2 of 5 free transfers and roll 3.")).toBeInTheDocument();
    expect(screen.getAllByText("Primary option")).toHaveLength(2);
    expect(screen.getByRole("heading", { name: "GKP Player 1 out" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "DEF Player 4 out" })).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent("bounded-shortlist plan");
  });

  it("describes unused chip-planning allowance without claiming it will roll over", () => {
    const calculation = combinedCalculation();
    calculation.transfers.freeTransfersAvailable = 15;
    calculation.transfers.freeTransfersRolled = 13;
    const { rerender } = render(<TransferResults calculation={calculation} />);
    expect(screen.getByText("Use 2 of 15 allowed transfers; 13 unused.")).toBeInTheDocument();
    expect(screen.queryByText(/roll 13/i)).not.toBeInTheDocument();

    calculation.transfers.recommendNoTransfer = true;
    calculation.transfers.transfersUsed = 0;
    calculation.transfers.freeTransfersRolled = 15;
    rerender(<TransferResults calculation={calculation} />);
    expect(screen.getByText("Use 0 of 15 allowed transfers; 15 unused.")).toBeInTheDocument();
    expect(screen.queryByText(/roll 15/i)).not.toBeInTheDocument();
  });
});
