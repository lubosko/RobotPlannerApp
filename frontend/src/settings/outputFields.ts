// Stage 4 outputs (docs/VISION_TOOLS.md, "B. OPC UA server"): the form state of
// Settings -> Outputs and the validation the server repeats in
// robot_planner/opcua_service.py. The password never comes back from the server,
// so an empty field means "keep the stored one" while `password_set` is true.

export type OpcuaDraft = {
  enabled: boolean;
  host: string;
  port: string;
  username: string;
  password: string;
};

export const OPCUA_LIMITS = {
  portMin: 1024,
  portMax: 65535,
  usernameMax: 40,
  passwordMin: 8,
  passwordMax: 80,
} as const;

export function emptyOpcuaDraft(): OpcuaDraft {
  return {
    enabled: false,
    host: "0.0.0.0",
    port: "4840",
    username: "",
    password: "",
  };
}

/** The saved `opcua_settings` as the form shows them; the password stays empty. */
export function opcuaDraftFromSettings(value: any): OpcuaDraft {
  return {
    enabled: value?.enabled === true,
    host: typeof value?.host === "string" ? value.host : "0.0.0.0",
    port: typeof value?.port === "number" ? String(value.port) : "4840",
    username: typeof value?.username === "string" ? value.username : "",
    password: "",
  };
}

// A dotted IPv4 address as `ipaddress.ip_address(host).version == 4` reads it;
// leading zeros are rejected because Python's parser may reject them too.
export function ipv4Valid(value: string): boolean {
  const parts = value.trim().split(".");
  if (parts.length !== 4) return false;
  return parts.every(
    (part) => /^(0|[1-9][0-9]{0,2})$/.test(part) && Number(part) <= 255,
  );
}

export function opcuaPortValid(value: string): boolean {
  const port = Number(value.trim());
  return (
    Number.isInteger(port) &&
    port >= OPCUA_LIMITS.portMin &&
    port <= OPCUA_LIMITS.portMax
  );
}

/** An empty username means anonymous access, which the server stores as null. */
export function opcuaUsernameValid(value: string): boolean {
  return value.trim().length <= OPCUA_LIMITS.usernameMax;
}
