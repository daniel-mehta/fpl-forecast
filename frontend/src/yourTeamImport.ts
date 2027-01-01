import { validateSquad, type OptimizerPlayer } from "./yourTeamOptimizer";

const FPL_API = "https://proxy.cors.dev/https://fantasy.premierleague.com/api/";

interface FplHistory {
  current?: Array<{ event: number }>;
}

interface FplPicks {
  picks?: Array<{ element: number }>;
}

interface FplBootstrap {
  events?: Array<{ id: number; deadline_time: string }>;
  elements?: Array<{ id: number; code: number; web_name: string }>;
}

async function fplJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${FPL_API}${path}`, { credentials: "omit" });
  } catch {
    throw new Error("Could not reach FPL. Please try again.");
  }
  if (!response.ok) {
    throw new Error(response.status === 404
      ? "Team or Gameweek not found. Check the team ID and try again."
      : "Could not load the FPL squad. Please try again.");
  }
  try {
    return await response.json() as T;
  } catch {
    throw new Error("FPL returned an unreadable response. Please try again.");
  }
}

export async function importTeam(
  teamId: string,
  season: string,
  forecastPlayers: readonly OptimizerPlayer[],
): Promise<{ gameweek: number; players: OptimizerPlayer[] }> {
  if (!/^[1-9]\d*$/.test(teamId) || !Number.isSafeInteger(Number(teamId))) {
    throw new Error("Enter a valid FPL team ID using numbers only.");
  }

  const history = await fplJson<FplHistory>(`entry/${teamId}/history/`);
  const gameweeks = Array.isArray(history?.current)
    ? history.current.map((item) => item?.event).filter((event) => Number.isInteger(event) && event > 0 && event <= 38)
    : [];
  if (gameweeks.length === 0) throw new Error("No Gameweek squad is available for this team yet.");
  const gameweek = Math.max(...gameweeks);

  const [picks, bootstrap] = await Promise.all([
    fplJson<FplPicks>(`entry/${teamId}/event/${gameweek}/picks/`),
    fplJson<FplBootstrap>("bootstrap-static/"),
  ]);
  const firstDeadline = Array.isArray(bootstrap?.events)
    ? bootstrap.events.find((event) => event?.id === 1)?.deadline_time
    : undefined;
  if (typeof firstDeadline !== "string" || firstDeadline.slice(0, 4) !== season.slice(0, 4)) {
    throw new Error("The current FPL season does not match the published forecast.");
  }

  const elementIds = Array.isArray(picks?.picks) ? picks.picks.map((pick) => pick?.element) : [];
  if (elementIds.length !== 15 || elementIds.some((id) => !Number.isInteger(id) || id <= 0) || new Set(elementIds).size !== 15) {
    throw new Error(`FPL did not return a complete squad for Gameweek ${gameweek}.`);
  }

  const elements = new Map((Array.isArray(bootstrap?.elements) ? bootstrap.elements : []).map((element) => [element.id, element]));
  const playersById = new Map(forecastPlayers.map((player) => [player.id, player]));
  const players: OptimizerPlayer[] = [];
  const missing: string[] = [];
  for (const id of elementIds) {
    const element = elements.get(id);
    const player = element && playersById.get(`player_code_${element.code}`);
    if (player) players.push(player);
    else missing.push(element?.web_name || `player ${id}`);
  }
  if (missing.length) throw new Error(`Not in the published forecast: ${missing.join(", ")}.`);
  if (validateSquad(players).length) {
    throw new Error("This squad is not valid for the published forecast. Please check the players manually.");
  }
  return { gameweek, players };
}
