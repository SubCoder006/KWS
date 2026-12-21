/** Turn microphone/network errors into something a person can act on. */
export function errorMessage(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError") return "Microphone permission was denied. Allow it in the browser's address bar and try again.";
    if (err.name === "NotFoundError") return "No microphone was found on this device.";
  }
  return err instanceof Error ? err.message : "Something went wrong.";
}
