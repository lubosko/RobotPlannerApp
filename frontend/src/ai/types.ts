/**
 * Shared shapes of the AI vision page.
 *
 * `RunCommand` is the page's own command sender: the sections report a refusal
 * in their own area with a translated code, so they send the command through
 * `api("/commands", ...)` and read the revision back, the way the settings tabs
 * do. `ctx.command` would show only the raw code in the global message.
 */
export type RunCommand = (action: string, params?: any) => Promise<any>;

/**
 * A refusal as the operator sees it: the translated text when the code has one,
 * and the code itself otherwise, so an unknown refusal is never hidden.
 */
export function refusalText(t: any, error: unknown): string {
  const code = (error as Error)?.message || String(error);
  return t(code, { defaultValue: `${t("error")} ${code}` });
}

export type AiItem = {
  id: string;
  image: string;
  label: string;
  confirmed: boolean;
  size_px: [number, number];
  region: number[];
  source: any;
  proposals: any[];
  boxes?: number[][][];
  created_ns: number;
  proposal_note?: string | null;
};

export type AiDataset = {
  schema: string;
  classes: any[];
  mount: string;
  items: AiItem[];
};

export type AiModel = {
  id: string;
  name: string;
  object_id: string;
  mount: string;
  images?: number;
  metrics?: Record<string, number>;
  created_ns?: number;
};

export type AiModelsState = {
  models: AiModel[];
  active: Record<string, string>;
  mount: string;
};
