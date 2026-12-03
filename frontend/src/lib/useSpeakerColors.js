import { useMemo } from "react";
import { SPEAKER_COLORS, speakerList } from "./format";

// Stable colour per speaker, in order of first appearance.
export function useSpeakerColors(result) {
  const speakers = useMemo(() => (result ? speakerList(result) : []), [result]);
  const colorFor = (name) =>
    SPEAKER_COLORS[Math.max(0, speakers.indexOf(name)) % SPEAKER_COLORS.length];
  return { speakers, colorFor };
}
