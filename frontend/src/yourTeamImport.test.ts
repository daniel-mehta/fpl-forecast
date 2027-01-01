import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { importTeam } from "./yourTeamImport";
import { optimizerPlayersFromProjections } from "./yourTeamOptimizer";
import { projectionPool } from "./yourTeamTestFixtures";

const players = optimizerPlayersFromProjections(projectionPool(0).map((row, index) => ({
  ...row,
  stable_player_id: `player_code_${1000 + index}`,
})));
const elements = players.map((player, index) => ({ id: index + 1, code: 1000 + index, web_name: player.name }));
const bootstrap = { events: [{ id: 1, deadline_time: "2026-08-15T10:00:00Z" }], elements };
const picks = { picks: elements.map((element) => ({ element: element.id })) };
const fetchMock = vi.fn();

function response(body: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body } as Response;
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => vi.unstubAllGlobals());

describe("FPL team import", () => {
  it("loads the latest available Gameweek and maps FPL element IDs to forecast players", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith("entry/5366210/history/")) return response({ current: [{ event: 18 }, { event: 19 }] });
      if (url.endsWith("entry/5366210/event/19/picks/")) return response(picks);
      if (url.endsWith("bootstrap-static/")) return response(bootstrap);
      throw new Error(`Unexpected request: ${url}`);
    });

    const result = await importTeam("5366210", "2026-27", players);

    expect(result.gameweek).toBe(19);
    expect(result.players.map((player) => player.id)).toEqual(players.map((player) => player.id));
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(fetchMock.mock.calls.every(([url, options]) =>
      url.startsWith("https://proxy.cors.dev/https://fantasy.premierleague.com/api/") && options.credentials === "omit",
    )).toBe(true);
  });

  it("rejects invalid IDs before making a request", async () => {
    await expect(importTeam("5366x", "2026-27", players)).rejects.toThrow("valid FPL team ID");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("explains when an ID is not found or the relay is unavailable", async () => {
    fetchMock.mockResolvedValueOnce(response({}, 404));
    await expect(importTeam("5366210", "2026-27", players)).rejects.toThrow("not found");
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await expect(importTeam("5366210", "2026-27", players)).rejects.toThrow("Could not reach FPL");
  });

  it("does not return an incomplete squad when a player is absent from the forecast", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith("history/")) return response({ current: [{ event: 19 }] });
      return response(url.endsWith("bootstrap-static/") ? bootstrap : picks);
    });
    await expect(importTeam("5366210", "2026-27", players.slice(0, 14)))
      .rejects.toThrow(`Not in the published forecast: ${players[14].name}`);
  });

  it("rejects duplicate picks and a forecast from another season", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith("history/")) return response({ current: [{ event: 19 }] });
      if (url.endsWith("bootstrap-static/")) return response(bootstrap);
      return response({ picks: [...picks.picks.slice(0, 14), picks.picks[0]] });
    });
    await expect(importTeam("5366210", "2026-27", players)).rejects.toThrow("complete squad");
    await expect(importTeam("5366210", "2025-26", players)).rejects.toThrow("does not match");
  });
});
