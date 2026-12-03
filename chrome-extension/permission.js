// One-time microphone permission for the extension origin. Offscreen documents
// cannot show the permission prompt themselves, so it is requested here.
const result = document.getElementById("result");
const button = document.getElementById("allowBtn");

function show(message, ok) {
  result.hidden = false;
  result.className = `alert ${ok ? "alertSuccess" : "alertError"}`;
  result.textContent = message;
}

button.addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((track) => track.stop());
    button.hidden = true;
    show("Microphone allowed ✓ Go back to your meeting tab and press Start recording again. This tab will close.", true);
    setTimeout(() => window.close(), 2500);
  } catch (error) {
    show(
      error.name === "NotAllowedError"
        ? "Permission was blocked. Click the icon at the left of the address bar, allow the microphone, then try again."
        : error.message || "Could not access the microphone.",
      false
    );
  }
});
