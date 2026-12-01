// Units shown to the operator and the SI units the server keeps.
//
// The server stores lengths in metres and angles in radians (robot_planner and
// estun_platform). The interface shows lengths in millimetres, because that is
// what the operator measures, and keeps angles as they are. Every conversion
// goes through this module so the rounding is the same everywhere: a length is
// shown with at most three decimals in millimetres and sent back as
// `millimetres / 1000` without further rounding.

/** A number rounded for display only. */
export const roundTo = (value: number, digits: number) => Number(value.toFixed(digits));

/** Metres as the number of millimetres, rounded to three decimals. */
export const mmValue = (metres: number) => roundTo(metres * 1000, 3);

/**
 * Metres as the text of a millimetre field, e.g. 0.025 becomes "25". The value
 * is rounded for display; the caller decides whether an untouched field sends
 * the original number back or this converted one.
 */
export const mmText = (metres: number) => String(mmValue(metres));

/** Millimetres typed by the operator as the metres the server expects. */
export const metresFromMm = (millimetres: number) => millimetres / 1000;
