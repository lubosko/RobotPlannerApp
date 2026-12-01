// Actions of a path point: validation, conversion and summary helpers.
//
// The rules are in docs/PATH_ACTIONS.md, section "Data": a point carries an
// ordered list of set_do, wait_ms and wait_di actions. The numeric fields are
// kept as text while the operator edits them, as the path parameters are, so an
// invalid value can be shown next to its field instead of being swallowed.

import type { PathAction, PathActionType, PathPoint } from "./types";

export const ACTIONS_MAX_PER_POINT = 8;
export const ACTIONS_MAX_PER_PATH = 200;
export const ACTION_PORT_MIN = 1;
export const ACTION_PORT_MAX = 64;
/** SetDO8421 accepts DO 9..256 only (ESTUN Editor instruction table). */
export const DO_PORT_MIN = 9;
/** DO 10 is the Pick vacuum (RPP_PICK_VACUUM) and is refused for path actions. */
export const RESERVED_DO_PORT = 10;
export const WAIT_MS_MIN = 1;
export const WAIT_MS_MAX = 60000;
export const WAIT_DI_TIMEOUT_MIN = 100;
export const WAIT_DI_TIMEOUT_MAX = 60000;

const INTEGER_TEXT = /^\d+$/;
let actionKeyCounter = 0;

function newActionKey(): string {
  actionKeyCounter += 1;
  return `action-${actionKeyCounter}`;
}

/** A whole number from digits only; null for empty, decimal, signed or text. */
export function parseActionInteger(text: string): number | null {
  const trimmed = text.trim();
  if (!INTEGER_TEXT.test(trimmed)) return null;
  const value = Number(trimmed);
  return Number.isSafeInteger(value) ? value : null;
}

/** A whole number already present in a saved profile. Booleans are not ints. */
function profileInteger(
  value: unknown,
  min: number,
  max: number,
): number | null {
  if (typeof value !== "number" || !Number.isInteger(value)) return null;
  if (value < min || value > max) return null;
  return value;
}

/** A new action of the chosen type, valid where it can be and empty where not. */
export function newPathAction(
  type: PathActionType,
  key: string = newActionKey(),
): PathAction {
  if (type === "set_do") return { key, type, port: "", value: 1 };
  if (type === "wait_ms") return { key, type, ms: "100" };
  return { key, type, port: "", value: 1, timeout_ms: "5000" };
}

/** Copies actions with new local keys; the fields stay as they are. */
export function cloneActions(actions: PathAction[]): PathAction[] {
  return actions.map((action) => {
    if (action.type === "set_do") {
      return {
        key: newActionKey(),
        type: "set_do" as const,
        port: action.port,
        value: action.value,
      };
    }
    if (action.type === "wait_ms") {
      return {
        key: newActionKey(),
        type: "wait_ms" as const,
        ms: action.ms,
      };
    }
    return {
      key: newActionKey(),
      type: "wait_di" as const,
      port: action.port,
      value: action.value,
      timeout_ms: action.timeout_ms,
    };
  });
}

/** The stored actions of a point; old paths have none. */
export function actionsFromProfile(raw: unknown): PathAction[] {
  if (!Array.isArray(raw)) return [];
  const actions: PathAction[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const value = entry as Record<string, unknown>;
    if (value.type === "set_do") {
      const port = profileInteger(value.port, DO_PORT_MIN, ACTION_PORT_MAX);
      const level = profileInteger(value.value, 0, 1);
      if (port === null || level === null) continue;
      actions.push({
        key: newActionKey(),
        type: "set_do",
        port: String(port),
        value: level === 1 ? 1 : 0,
      });
    } else if (value.type === "wait_ms") {
      const ms = profileInteger(value.ms, WAIT_MS_MIN, WAIT_MS_MAX);
      if (ms === null) continue;
      actions.push({ key: newActionKey(), type: "wait_ms", ms: String(ms) });
    } else if (value.type === "wait_di") {
      const port = profileInteger(value.port, ACTION_PORT_MIN, ACTION_PORT_MAX);
      const level = profileInteger(value.value, 0, 1);
      const timeout = profileInteger(
        value.timeout_ms,
        WAIT_DI_TIMEOUT_MIN,
        WAIT_DI_TIMEOUT_MAX,
      );
      if (port === null || level === null || timeout === null) continue;
      actions.push({
        key: newActionKey(),
        type: "wait_di",
        port: String(port),
        value: level === 1 ? 1 : 0,
        timeout_ms: String(timeout),
      });
    }
  }
  return actions;
}

export type ActionFieldErrors = {
  port?: string;
  ms?: string;
  timeout_ms?: string;
};

/** Field problems as translation keys, for the message next to the field. */
export function actionFieldErrors(action: PathAction): ActionFieldErrors {
  if (action.type === "set_do") {
    const port = parseActionInteger(action.port);
    if (port === null || port < DO_PORT_MIN || port > ACTION_PORT_MAX) {
      return { port: "pathActionDoPortRange" };
    }
    if (port === RESERVED_DO_PORT) {
      return { port: "PATH_ACTION_PORT_RESERVED" };
    }
    return {};
  }
  if (action.type === "wait_ms") {
    const ms = parseActionInteger(action.ms);
    if (ms === null || ms < WAIT_MS_MIN || ms > WAIT_MS_MAX) {
      return { ms: "pathActionMsRange" };
    }
    return {};
  }
  const errors: ActionFieldErrors = {};
  const port = parseActionInteger(action.port);
  if (port === null || port < ACTION_PORT_MIN || port > ACTION_PORT_MAX) {
    errors.port = "pathActionPortRange";
  }
  const timeout = parseActionInteger(action.timeout_ms);
  if (
    timeout === null ||
    timeout < WAIT_DI_TIMEOUT_MIN ||
    timeout > WAIT_DI_TIMEOUT_MAX
  ) {
    errors.timeout_ms = "pathActionTimeoutRange";
  }
  return errors;
}

/** The first field problem of an action as a translation key, if any. */
export function actionError(action: PathAction): string | null {
  const errors = actionFieldErrors(action);
  return errors.port ?? errors.ms ?? errors.timeout_ms ?? null;
}

export type PathActionBody =
  | { type: "set_do"; port: number; value: number }
  | { type: "wait_ms"; ms: number }
  | { type: "wait_di"; port: number; value: number; timeout_ms: number };

/** The action as `paths.preview` / `paths.save` take it; null when invalid. */
export function actionBody(action: PathAction): PathActionBody | null {
  if (actionError(action)) return null;
  if (action.type === "set_do") {
    const port = parseActionInteger(action.port);
    if (port === null) return null;
    return { type: "set_do", port, value: action.value };
  }
  if (action.type === "wait_ms") {
    const ms = parseActionInteger(action.ms);
    if (ms === null) return null;
    return { type: "wait_ms", ms };
  }
  const port = parseActionInteger(action.port);
  const timeout = parseActionInteger(action.timeout_ms);
  if (port === null || timeout === null) return null;
  return {
    type: "wait_di",
    port,
    value: action.value,
    timeout_ms: timeout,
  };
}

/** The action body of a point; invalid actions are left out, never sent. */
export function pointActionsBody(actions: PathAction[]): PathActionBody[] {
  const body: PathActionBody[] = [];
  for (const action of actions) {
    const converted = actionBody(action);
    if (converted) body.push(converted);
  }
  return body;
}

/** The first problem of the whole path as a translation key, if any. */
export function pathActionsError(points: PathPoint[]): string | null {
  let total = 0;
  for (const point of points) {
    if (point.actions.length > ACTIONS_MAX_PER_POINT) {
      return "PATH_ACTIONS_TOO_MANY";
    }
    total += point.actions.length;
  }
  if (total > ACTIONS_MAX_PER_PATH) return "PATH_ACTIONS_TOO_MANY";
  for (const point of points) {
    for (const action of point.actions) {
      const error = actionError(action);
      if (error) return error;
    }
  }
  return null;
}

/** The number of actions over all points, invalid ones included. */
export function actionsTotal(points: PathPoint[]): number {
  return points.reduce((total, point) => total + point.actions.length, 0);
}

/** The digital outputs the path switches, sorted and without duplicates. */
export function doPorts(points: PathPoint[]): number[] {
  const ports = new Set<number>();
  for (const point of points) {
    for (const action of point.actions) {
      if (action.type !== "set_do") continue;
      const port = parseActionInteger(action.port);
      if (port !== null) ports.add(port);
    }
  }
  return [...ports].sort((left, right) => left - right);
}

/** The sum of the fixed waits of the path, in milliseconds. */
export function totalWaitMs(points: PathPoint[]): number {
  let total = 0;
  for (const point of points) {
    for (const action of point.actions) {
      if (action.type !== "wait_ms") continue;
      const ms = parseActionInteger(action.ms);
      if (ms !== null) total += ms;
    }
  }
  return total;
}
