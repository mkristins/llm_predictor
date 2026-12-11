const text = document.querySelector("#text");
const bits = document.querySelector("#bits");
const encodeButton = document.querySelector("#encode-button");
const decodeButton = document.querySelector("#decode-button");
const copyButton = document.querySelector("#copy-button");
const ratio = document.querySelector("#ratio");
const lz77Ratio = document.querySelector("#lz77-ratio");
const gzipRatio = document.querySelector("#gzip-ratio");
const sizeDetail = document.querySelector("#size-detail");
const status = document.querySelector("#status");

function showStatus(message, isError = false) {
  status.dataset.error = isError;
  status.textContent = message;
}

function updateButtons(busy = false) {
  encodeButton.disabled = busy;
  decodeButton.disabled = busy;
  copyButton.disabled = busy || bits.value.trim() === "";
  text.readOnly = busy;
  bits.readOnly = busy;
}

function clearRatios() {
  ratio.textContent = "—";
  lz77Ratio.textContent = "—";
  gzipRatio.textContent = "—";
  sizeDetail.textContent = "Original bytes ÷ compressed bytes";
}

function handleInput() {
  showStatus("");
  updateButtons();
}

async function request(mode, payload, button, workingText) {
  const label = button.textContent;
  button.textContent = workingText;
  updateButtons(true);
  showStatus(workingText);
  try {
    const response = await fetch("/api/" + mode, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      showStatus(result.error || "The request could not be completed.", true);
      return null;
    }
    return result;
  } catch {
    showStatus("The local compressor could not be reached. Check the server and try again.", true);
    return null;
  } finally {
    button.textContent = label;
    updateButtons();
  }
}

document.querySelector("#encode-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  clearRatios();
  const result = await request("encode", {text: text.value}, encodeButton, "Encoding…");
  if (result) {
    bits.value = result.bits;
    ratio.textContent = result.ratio.toFixed(3) + "×";
    lz77Ratio.textContent = result.lz77_ratio === null ? "—" : result.lz77_ratio.toFixed(3) + "×";
    gzipRatio.textContent = result.gzip_ratio.toFixed(3) + "×";
    sizeDetail.textContent =
      result.original_bytes + " input bytes · " + result.packed_bytes + " packed bytes";
    showStatus("Bitstream ready in Decode.");
    updateButtons();
  }
});

document.querySelector("#decode-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (bits.value.trim() === "") {
    bits.focus();
    showStatus("Paste a bitstream into Decode first.", true);
    return;
  }
  const result = await request("decode", {bits: bits.value}, decodeButton, "Decoding…");
  if (result) {
    text.value = result.text;
    showStatus("Text restored in Encode.");
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(bits.value);
    showStatus("Bitstream copied.");
  } catch {
    bits.focus();
    bits.select();
    showStatus("Bitstream selected. Use your keyboard to copy it.");
  }
});

text.addEventListener("input", handleInput);
bits.addEventListener("input", handleInput);
